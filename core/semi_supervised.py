import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from core.common.preprocessing import make_preprocessor
from core.common.random_state import read_random_state
from core.result_schema import common_result, failed_result, run_result
from core.discovery import load_algorithm
from core.parameter_validation import validate_algorithm_parameters


def run_semi_supervised(frame, config):
    algorithms = config.get("algorithms") or []
    if not algorithms:
        raise ValueError("Select at least one semi-supervised algorithm.")
    roles = config.get("roles") or {}
    target_column = next((column for column, role in roles.items()
                          if role in ("target", "target_clf")), None)
    if not target_column:
        raise ValueError("Assign exactly one classification target column.")
    feature_columns = [column for column, role in roles.items()
                       if role in ("num", "cat", "feature")]
    if not feature_columns:
        feature_columns = [column for column in frame.columns if column != target_column]
    data = frame[feature_columns + [target_column]].copy()
    X = data[feature_columns]
    y = data[target_column]
    labeled_positions = np.flatnonzero(y.notna().to_numpy())
    natural_unlabeled_positions = np.flatnonzero(y.isna().to_numpy())
    labeled_y = y.iloc[labeled_positions]
    if len(labeled_positions) < 4:
        raise ValueError("Semi-supervised classification requires at least 4 labeled rows.")
    if labeled_y.nunique() < 2:
        raise ValueError("The target must contain at least two labeled classes.")

    seed = read_random_state(config)
    test_size = float(config.get("evaluation_test_size", 0.2))
    if not np.isfinite(test_size) or not 0.1 <= test_size <= 0.5:
        raise ValueError("Evaluation test size must be between 10% and 50%.")
    train_labeled_idx, test_idx = train_test_split(
        labeled_positions, test_size=test_size, random_state=seed,
        stratify=labeled_y if labeled_y.value_counts().min() >= 2 else None
    )
    y_train_known = y.iloc[train_labeled_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

    labeled_ratio = float(config.get("labeled_ratio", 0.3))
    if not np.isfinite(labeled_ratio) or not 0.05 <= labeled_ratio <= 0.95:
        raise ValueError("Labeled ratio must be between 5% and 95%.")
    labeled_idx, hidden_idx = train_test_split(
        train_labeled_idx, train_size=labeled_ratio,
        random_state=seed,
        stratify=y_train_known if y_train_known.value_counts().min() >= 2 else None
    )
    train_positions = np.concatenate([train_labeled_idx, natural_unlabeled_positions])
    X_train = X.iloc[train_positions]
    y_train = y.iloc[train_positions]
    hidden_mask = np.isin(train_positions, hidden_idx) | pd.isna(y_train.to_numpy())
    label_encoder = LabelEncoder()
    label_encoder.fit(labeled_y)
    y_semi = np.full(len(y_train), -1, dtype=int)
    known_mask = ~pd.isna(y_train.to_numpy()) & ~hidden_mask
    y_semi[known_mask] = label_encoder.transform(y_train.to_numpy()[known_mask])
    numeric = [column for column in feature_columns if pd.api.types.is_numeric_dtype(X_train[column])]
    categorical = [column for column in feature_columns if column not in numeric]
    preprocessor = make_preprocessor(numeric, categorical, scale=True)
    X_train_matrix = preprocessor.fit_transform(X_train)
    X_test_matrix = preprocessor.transform(X_test)
    all_unlabeled_count = int(np.sum(hidden_mask))

    params_by_id = config.get("algorithm_params") or {}
    models = []
    for algorithm_id in algorithms:
        params = dict(params_by_id.get(algorithm_id) or {})
        started = time.perf_counter()
        try:
            metadata, module = load_algorithm(algorithm_id)
            if metadata["learning_paradigm"] != "semi_supervised":
                raise ValueError("Selected module is not a semi-supervised algorithm.")
            if metadata["task_type"] != "classification":
                raise ValueError("The semi-supervised execution adapter currently supports classification algorithms only.")
            params = validate_algorithm_parameters(
                metadata,
                params,
                {"samples": len(X_train_matrix), "features": X_train_matrix.shape[1]},
            )
            params.setdefault("random_state", seed)
            estimator = module.create_estimator(params)
            estimator.fit(X_train_matrix, y_semi)
            encoded_predictions = np.asarray(estimator.predict(X_test_matrix), dtype=int)
            covered = encoded_predictions >= 0
            if not np.any(covered):
                raise ValueError("The algorithm did not assign labels to any evaluation samples.")
            predictions = np.empty(len(encoded_predictions), dtype=object)
            predictions[:] = None
            predictions[covered] = label_encoder.inverse_transform(encoded_predictions[covered])
            actual_evaluated = y_test.to_numpy()[covered]
            predictions_evaluated = predictions[covered]
            metrics = {
                "accuracy": float(accuracy_score(actual_evaluated, predictions_evaluated)),
                "precision": float(precision_score(actual_evaluated, predictions_evaluated, average="weighted", zero_division=0)),
                "recall": float(recall_score(actual_evaluated, predictions_evaluated, average="weighted", zero_division=0)),
                "f1_score": float(f1_score(actual_evaluated, predictions_evaluated, average="weighted", zero_division=0)),
                "labeled_sample_count": int(len(labeled_idx)),
                "unlabeled_sample_count": all_unlabeled_count,
                "predicted_label_coverage": float(np.mean(covered)),
                "evaluated_samples": int(np.sum(covered)),
            }
            labels = sorted(pd.unique(actual_evaluated).tolist(), key=str)
            details = {
                "confusion_matrix": confusion_matrix(actual_evaluated, predictions_evaluated, labels=labels).tolist(),
                "labels": labels,
                "predictions": predictions.tolist(),
                "actual": y_test.tolist(),
                "training_labeled_rows": int(len(labeled_idx)),
                "training_unlabeled_rows": all_unlabeled_count,
            }
            models.append(common_result("semi_supervised", "classification",
                                        algorithm_id, metadata["name"],
                                        "success", time.perf_counter() - started,
                                        {"labeled_ratio": labeled_ratio, "random_state": seed},
                                        metrics, details))
        except Exception as exc:
            models.append(failed_result(
                "semi_supervised", "classification", algorithm_id,
                time.perf_counter() - started, {"labeled_ratio": labeled_ratio}, exc,
            ))
    return run_result(
        "semi_supervised", "classification", config, models,
        labeled_sample_count=int(len(labeled_idx)),
        unlabeled_sample_count=all_unlabeled_count,
    )
