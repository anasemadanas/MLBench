import time
import uuid

from core.common.resource_limits import bound_estimator_jobs
from core.common.optimization import validate_non_supervised_resource_work
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from core.common.preprocessing import make_preprocessor
from core.common.random_state import read_random_state
from core.result_schema import common_result, dataframe_fingerprint, failed_result, run_result
from core.configuration_instances import annotate_configuration, configuration_plan
from core.discovery import discover, load_algorithm
from core.parameter_validation import validate_algorithm_parameters
from core.model_inspection import retain_fitted
from core.background_jobs import progress as job_progress


def run_semi_supervised(frame, config, artifact_owner=None):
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
    expected_labeled_rows = int(np.floor(len(train_labeled_idx) * labeled_ratio))
    training_class_count = int(y_train_known.nunique())
    if expected_labeled_rows < training_class_count:
        raise ValueError("The labeled ratio must leave at least one labeled training sample per class.")
    labeled_idx, hidden_idx = train_test_split(
        train_labeled_idx, train_size=labeled_ratio,
        random_state=seed,
        stratify=y_train_known if y_train_known.value_counts().min() >= 2 else None
    )
    revealed_labels = y.iloc[labeled_idx]
    if revealed_labels.nunique() < 2:
        raise ValueError("The labeled ratio must leave at least two classes labeled for training.")
    revealed_classes = set(pd.unique(revealed_labels))
    uncovered_evaluation_classes = [label for label in pd.unique(y_test) if label not in revealed_classes]
    if uncovered_evaluation_classes:
        raise ValueError("The labeled training subset must include every class present in the independent evaluation split.")

    train_positions = np.concatenate([train_labeled_idx, natural_unlabeled_positions])
    X_train = X.iloc[train_positions]
    y_train = y.iloc[train_positions]
    hidden_mask = np.isin(train_positions, hidden_idx) | pd.isna(y_train.to_numpy())
    label_encoder = LabelEncoder()
    label_encoder.fit(revealed_labels)
    y_semi = np.full(len(y_train), -1, dtype=int)
    known_mask = ~pd.isna(y_train.to_numpy()) & ~hidden_mask
    y_semi[known_mask] = label_encoder.transform(y_train.to_numpy()[known_mask])
    numeric = [column for column in feature_columns if pd.api.types.is_numeric_dtype(X_train[column])]
    categorical = [column for column in feature_columns if column not in numeric]
    preprocessing_options = config.get("preprocessing") or {}
    if not isinstance(preprocessing_options, dict):
        raise ValueError("preprocessing must be an object.")
    preprocessor = make_preprocessor(
        numeric, categorical, scale=True, options=preprocessing_options,
        target_available=False,
    )
    X_train_matrix = preprocessor.fit_transform(X_train)
    X_test_matrix = preprocessor.transform(X_test)
    metadata_by_id = {item["id"]: item for item in discover()["algorithms"]}
    plan = configuration_plan(config, algorithms)
    workload_metadata = dict(metadata_by_id)
    workload_parameters = {}
    for item in plan:
        if item["algorithm_id"] in metadata_by_id:
            workload_metadata[item["instance_id"]] = metadata_by_id[item["algorithm_id"]]
            workload_parameters[item["instance_id"]] = item["parameters"]
    planned_supported = [item for item in plan if item["algorithm_id"] in metadata_by_id]
    validate_non_supervised_resource_work(
        [item["instance_id"] for item in planned_supported], workload_metadata, workload_parameters,
        X_train_matrix.shape[0], X_train_matrix.shape[1], "semi_supervised",
    )
    all_unlabeled_count = int(np.sum(hidden_mask))

    models = []
    run_id = uuid.uuid4().hex
    for algorithm_index, item in enumerate(plan, 1):
        algorithm_id = item["algorithm_id"]
        job_progress(f"Preparing {algorithm_id}", algorithm_index - 1, len(plan))
        params = dict(item["parameters"])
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
            bound_estimator_jobs(estimator)
            job_progress(f"Fitting {algorithm_id}")
            estimator.fit(X_train_matrix, y_semi)
            job_progress(f"Fit complete for {algorithm_id}")
            retain_fitted(run_id, item["instance_id"], estimator, owner=artifact_owner,
                          provenance=metadata.get("implementation_metadata"),
                          source="semi-supervised fitted estimator")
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
            labels = sorted(pd.unique(np.concatenate((actual_evaluated, predictions_evaluated))).tolist(), key=str)
            transduction = getattr(estimator, "transduction_", None)
            transduction = np.asarray(transduction) if transduction is not None else None
            aligned_count = len(train_positions)
            sample_positions = (
                np.linspace(0, aligned_count - 1, 300, dtype=int)
                if aligned_count > 300 else np.arange(aligned_count, dtype=int)
            )
            training_samples = []
            train_original = y_train.to_numpy()
            for local_position in sample_positions:
                is_used_label = bool(known_mask[local_position])
                inferred = None
                if (not is_used_label and transduction is not None
                        and transduction.ndim == 1 and len(transduction) == aligned_count):
                    encoded = int(transduction[local_position])
                    if 0 <= encoded < len(label_encoder.classes_):
                        inferred = label_encoder.inverse_transform([encoded])[0]
                original = train_original[local_position] if is_used_label else None
                if isinstance(original, np.generic):
                    original = original.item()
                if isinstance(inferred, np.generic):
                    inferred = inferred.item()
                training_samples.append({
                    "row_index": int(train_positions[local_position]),
                    "input_labeled": bool(not pd.isna(train_original[local_position])),
                    "used_as_training_label": is_used_label,
                    "label_withheld": bool(hidden_mask[local_position] and not pd.isna(train_original[local_position])),
                    "naturally_unlabeled": bool(pd.isna(train_original[local_position])),
                    "original_label": original,
                    "inferred_label": inferred,
                })
            evaluation_samples = []
            for local_position, row_index in enumerate(test_idx):
                if local_position % max(1, int(np.ceil(len(test_idx) / 300))) != 0:
                    continue
                predicted = predictions[local_position]
                if isinstance(predicted, np.generic):
                    predicted = predicted.item()
                actual = y_test.iloc[local_position]
                if isinstance(actual, np.generic):
                    actual = actual.item()
                evaluation_samples.append({
                    "row_index": int(row_index),
                    "evaluation_label": actual,
                    "inferred_label": predicted,
                    "prediction_covered": bool(covered[local_position]),
                })
            details = {
                "confusion_matrix": confusion_matrix(actual_evaluated, predictions_evaluated, labels=labels).tolist(),
                "labels": labels,
                "predictions": predictions.tolist(),
                "actual": y_test.tolist(),
                "training_labeled_rows": int(len(labeled_idx)),
                "training_unlabeled_rows": all_unlabeled_count,
                "training_samples": training_samples,
                "training_samples_source_count": int(aligned_count),
                "training_samples_sampled": aligned_count > len(training_samples),
                "evaluation_samples": evaluation_samples,
                "evaluation_samples_source_count": int(len(test_idx)),
                "evaluation_samples_sampled": len(test_idx) > len(evaluation_samples),
            }
            models.append(annotate_configuration(common_result("semi_supervised", "classification",
                                        algorithm_id, metadata["name"],
                                        "success", time.perf_counter() - started,
                                        {"labeled_ratio": labeled_ratio, "random_state": seed},
                                        metrics, details), item, metadata["name"]))
            job_progress(f"Completed {algorithm_id}", algorithm_index, len(plan))
        except Exception as exc:
            models.append(annotate_configuration(failed_result(
                "semi_supervised", "classification", algorithm_id,
                time.perf_counter() - started, {"labeled_ratio": labeled_ratio}, exc,
            ), item, metadata_by_id.get(algorithm_id, {}).get("name", algorithm_id)))
    return run_result(
        "semi_supervised", "classification", config, models,
        run_id=run_id,
        labeled_sample_count=int(len(labeled_idx)),
        unlabeled_sample_count=all_unlabeled_count,
        data_fingerprint=dataframe_fingerprint(frame),
    )
