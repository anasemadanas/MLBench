import numpy as np
from scipy import sparse
import time
import uuid
import logging
import traceback
from datetime import datetime, timezone
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
    r2_score, mean_squared_error, mean_absolute_error, matthews_corrcoef,
    roc_auc_score
)
from sklearn.model_selection import (
    train_test_split, KFold, StratifiedKFold, RepeatedKFold,
    RepeatedStratifiedKFold
)
from sklearn.base import clone
from core.common.preprocessing import make_preprocessor
from core.common.random_state import read_random_state
from core.parameter_validation import validate_algorithm_parameters

from algorithms.supervised.classification import get_classifier
from algorithms.supervised.regression import get_regressor
from core.discovery import discover, load_algorithm
import tree_visualization


GAUSSIAN_NB_DENSE_LIMIT_BYTES = 512 * 1024 * 1024
logger = logging.getLogger(__name__)
_BUILTIN_ALGORITHMS = discover()["algorithms"]
CLASSIFICATION = [
    item["id"] for item in _BUILTIN_ALGORITHMS
    if item["learning_paradigm"] == "supervised"
    and item["task_type"] == "classification"
    and item["origin"] == "built-in"
]
REGRESSION = [
    item["id"] for item in _BUILTIN_ALGORITHMS
    if item["learning_paradigm"] == "supervised"
    and item["task_type"] == "regression"
    and item["origin"] == "built-in"
]


def _json_compatible(value):
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, int, str)):
        return True, value
    if isinstance(value, float):
        return (True, value) if np.isfinite(value) else (False, None)
    if isinstance(value, (list, tuple)):
        items = [_json_compatible(item) for item in value]
        if all(ok for ok, _ in items):
            return True, [item for _, item in items]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        items = {key: _json_compatible(item) for key, item in value.items()}
        if all(ok for ok, _ in items.values()):
            return True, {key: item for key, (_, item) in items.items()}
    return False, None


def _estimator_configuration(estimator):
    try:
        raw_parameters = estimator.get_params(deep=False)
    except Exception as exc:
        logger.warning("Could not capture fitted estimator configuration: %s", exc, exc_info=True)
        return {"available": False, "reason": "Estimator parameters could not be inspected."}

    parameters = {}
    omitted = []
    for name, value in raw_parameters.items():
        compatible, safe_value = _json_compatible(value)
        if compatible:
            parameters[name] = safe_value
        else:
            omitted.append(name)
    result = {"available": True, "parameters": parameters}
    if omitted:
        result["omitted_parameters"] = omitted
    return result


def _gaussian_nb_inputs(train_matrix, test_matrix):
    """Return GaussianNB-compatible arrays, bounding sparse densification."""
    sparse_matrices = [matrix for matrix in (train_matrix, test_matrix) if sparse.issparse(matrix)]
    if not sparse_matrices:
        return train_matrix, test_matrix

    estimated_bytes = sum(
        int(matrix.shape[0]) * int(matrix.shape[1]) * np.dtype(matrix.dtype).itemsize
        for matrix in sparse_matrices
    )
    if estimated_bytes > GAUSSIAN_NB_DENSE_LIMIT_BYTES:
        estimated_mib = estimated_bytes / (1024 * 1024)
        limit_mib = GAUSSIAN_NB_DENSE_LIMIT_BYTES / (1024 * 1024)
        raise ValueError(
            "Naive Bayes uses GaussianNB, which requires dense feature data. "
            f"Converting the preprocessed training and testing matrices would require about {estimated_mib:.1f} MiB, "
            f"above the {limit_mib:.0f} MiB safety limit. Reduce the dataset or categorical feature cardinality."
        )

    dense_train = train_matrix.toarray() if sparse.issparse(train_matrix) else train_matrix
    dense_test = test_matrix.toarray() if sparse.issparse(test_matrix) else test_matrix
    return np.asarray(dense_train), np.asarray(dense_test)


def _finite_metric_values(repeat_models, metric_name):
    values = []
    for model in repeat_models:
        value = (model.get("metrics") or {}).get(metric_name)
        if isinstance(value, (int, float, np.number)) and np.isfinite(value):
            values.append(float(value))
    return values


def _run_repeated_benchmark(config, X, y, target, task, features,
                            original_rows, evaluation_method, n_splits,
                            auc_aggregation, random_state, include_debug_details,
                            visualization_run_id):
    repeat_count_raw = config.get("repeats", 10)
    try:
        repeat_count = int(repeat_count_raw)
    except (TypeError, ValueError):
        raise ValueError("Repeats must be an integer from 2 to 100.")
    if isinstance(repeat_count_raw, bool) or str(repeat_count_raw).strip() != str(repeat_count) or not 2 <= repeat_count <= 100:
        raise ValueError("Repeats must be an integer from 2 to 100.")
    if evaluation_method == "repeated_random_split":
        raw_training_size = config.get("training_size", 70)
        try:
            training_size = float(raw_training_size)
        except (TypeError, ValueError):
            raise ValueError("Training Size must be a percentage from 10 to 90.")
        if not np.isfinite(training_size) or not 10 <= training_size <= 90:
            raise ValueError("Training Size must be a percentage from 10 to 90.")
        train_rows = int(np.floor(len(X) * training_size / 100.0))
        test_rows = len(X) - train_rows
        # Keep the child holdout on the intended integer test count despite float rounding.
        test_size = max(np.nextafter(test_rows / len(X), 0.0), (test_rows - 1e-9) / len(X))
        if train_rows < 1 or test_rows < 1:
            raise ValueError("Training Size must leave at least one training row and one testing row.")
        if task == "classification":
            counts = y.value_counts()
            if counts.min() < 2:
                raise ValueError("Repeated Random Split requires at least 2 rows in every class for stratified train/test splits.")
            if train_rows < len(counts) or test_rows < len(counts):
                raise ValueError(f"Training Size creates {train_rows} training and {test_rows} testing rows, but {len(counts)} classes need representation in both partitions.")
        child_method = "holdout"
    else:
        if len(X) < n_splits:
            raise ValueError(f"Repeated K-Fold with {n_splits} folds requires at least {n_splits} rows; found {len(X)}.")
        if task == "classification":
            smallest = int(y.value_counts().min())
            if smallest < n_splits:
                raise ValueError(f"Repeated Stratified K-Fold with {n_splits} folds requires at least {n_splits} rows in every class; smallest class has {smallest}.")
        child_method = "stratified_kfold" if task == "classification" else "kfold"
        test_size = None
        training_size = None

    selected = X.copy()
    selected[target] = y
    child_config = dict(config)
    child_config["max_rows"] = "All rows"
    child_config["evaluation_method"] = child_method
    child_config["auc_aggregation"] = auc_aggregation
    # Internal row indices are needed to reject accidental duplicate repeat splits.
    # These diagnostics are stripped from the response when the user disables them.
    child_config["debug_details"] = True
    child_config["_visualization_run_id"] = visualization_run_id
    child_config.pop("training_size", None)
    child_config.pop("repeats", None)

    repeat_results_by_algorithm = {algorithm: [] for algorithm in config.get("algorithms", [])}
    fold_distribution = []
    repeat_seeds = []
    seen_splits = set()
    repeated_fold_splits = None
    splitter_seed = None
    if evaluation_method == "repeated_kfold":
        splitter_type = RepeatedStratifiedKFold if task == "classification" else RepeatedKFold
        repeated_fold_splits = None
        for attempt in range(100):
            splitter_seed = int(np.random.SeedSequence([random_state, 8001, attempt]).generate_state(1, dtype=np.uint32)[0])
            splitter = splitter_type(n_splits=n_splits, n_repeats=repeat_count,
                                     random_state=splitter_seed)
            all_splits = list(splitter.split(X, y) if task == "classification" else splitter.split(X))
            candidate_groups = [all_splits[index * n_splits:(index + 1) * n_splits]
                                for index in range(repeat_count)]
            candidate_signatures = [tuple(tuple(np.sort(test_idx).tolist()) for _, test_idx in group)
                                    for group in candidate_groups]
            if len(set(candidate_signatures)) == repeat_count:
                repeated_fold_splits = candidate_groups
                seen_splits.update(candidate_signatures)
                break
        if repeated_fold_splits is None:
            raise ValueError(f"Unable to generate {repeat_count} distinct fold arrangements for this dataset and configuration.")
    for repeat_index in range(repeat_count):
        child_result = None
        repeat_seed = splitter_seed if repeated_fold_splits is not None else None
        signature = None
        for attempt in range(1000 if repeated_fold_splits is None else 1):
            if repeated_fold_splits is None:
                repeat_seed = int(np.random.SeedSequence([random_state, repeat_index, attempt]).generate_state(1, dtype=np.uint32)[0])
            repeat_config = dict(child_config)
            repeat_config["random_state"] = repeat_seed
            repeat_config["_visualization_repeat"] = repeat_index + 1
            if child_method == "holdout":
                repeat_config["test_size"] = test_size
            else:
                repeat_config["n_splits"] = n_splits
            if repeated_fold_splits is not None:
                repeat_config["_split_override"] = repeated_fold_splits[repeat_index]
            candidate = run_benchmark(selected, repeat_config)
            signature = tuple(tuple(fold.get("test_row_indices", [])) for fold in candidate["fold_distribution"])
            if signature not in seen_splits:
                child_result = candidate
                break
        if child_result is None:
            raise ValueError(f"Unable to generate {repeat_count} distinct split arrangements for this dataset and configuration.")
        seen_splits.add(signature)
        repeat_seeds.append(repeat_seed)
        public_folds = []
        for fold in child_result["fold_distribution"]:
            public_fold = dict(fold)
            if not include_debug_details:
                public_fold.pop("train_row_indices", None)
                public_fold.pop("test_row_indices", None)
            public_folds.append(public_fold)
        fold_distribution.append({"repeat": repeat_index + 1, "random_state": repeat_seed,
                                  "fold_distribution": public_folds})
        for model in child_result["models"]:
            debug_predictions = model.get("debug_predictions", []) if include_debug_details else []
            repeat_results_by_algorithm.setdefault(model["algorithm"], []).append({
                "repeat": repeat_index + 1,
                "random_state": repeat_seed,
                "name": model.get("name", model["algorithm"]),
                "origin": model.get("origin", "built-in"),
                "status": model["status"],
                "error": model.get("error"),
                "metrics": model.get("metrics", {}),
                "details": model.get("details", {}),
                "algorithm_configuration": model.get("algorithm_configuration"),
                "fold_results": model.get("fold_results", []),
                "debug_predictions": debug_predictions,
                "training_time": model.get("training_time", 0),
                "prediction_time": model.get("prediction_time", 0),
                "fold_distribution": public_folds,
            })

    output = []
    metric_names = ("accuracy", "precision", "recall", "f1_score", "auc", "mcc") if task == "classification" else ("r2", "rmse", "mae", "mse", "mape")
    for algorithm, repeats in repeat_results_by_algorithm.items():
        successes = [repeat for repeat in repeats if repeat["status"] == "success"]
        failures = [repeat for repeat in repeats if repeat["status"] != "success"]
        means = {}
        stds = {}
        for metric_name in metric_names:
            values = _finite_metric_values(successes, metric_name)
            means[metric_name] = float(np.mean(values)) if values else None
            stds[metric_name] = float(np.std(values, ddof=0)) if values else None
        success_model = next((model for model in successes), None)
        if success_model is None:
            first_failure = failures[0] if failures else {}
            first_error = first_failure.get("error") or "No repeat result was produced."
            output.append({"algorithm": algorithm, "name": first_failure.get("name", algorithm),
                           "origin": first_failure.get("origin", "built-in"), "status": "error",
                           "error": first_error, "metrics": {}, "metrics_std": {}, "details": {},
                           "algorithm_configuration": first_failure.get("algorithm_configuration"),
                           "rank_score": None, "repeat_results": repeats, "successful_repeats": 0,
                           "failed_repeats": len(failures), "requested_repeats": repeat_count})
            continue

        # Keep a complete inspectable prediction set. Random-split rows can repeat by design.
        valid_details = [repeat["details"] for repeat in successes]
        details = dict(success_model.get("details", {}))
        if task == "classification":
            label_values = details.get("labels", [])
            size = len(label_values)
            total_matrix = np.zeros((size, size), dtype=np.int64)
            actual_values, predicted_values = [], []
            for repeat_detail in valid_details:
                matrix = np.asarray(repeat_detail.get("confusion_matrix", []), dtype=np.int64)
                if matrix.shape == (size, size):
                    total_matrix += matrix
                actual_values.extend(repeat_detail.get("actual", []))
                predicted_values.extend(repeat_detail.get("predicted", []))
            details["confusion_matrix"] = total_matrix.tolist()
            details["actual"] = actual_values
            details["predicted"] = predicted_values
            details["confusion_matrix_type"] = "hard_prediction_counts_across_repeats"
        else:
            details["actual"] = [value for repeat_detail in valid_details for value in repeat_detail.get("actual", [])]
            details["predicted"] = [value for repeat_detail in valid_details for value in repeat_detail.get("predicted", [])]

        metrics = {**means, "successful_repeats": len(successes), "failed_repeats": len(failures), "requested_repeats": repeat_count}
        if task == "classification":
            valid_auc_repeats = sum(repeat.get("metrics", {}).get("auc") is not None for repeat in successes)
            metrics["auc_valid_repeats"] = int(valid_auc_repeats)
            metrics["auc_total_repeats"] = int(repeat_count)
        output.append({
            "algorithm": algorithm, "name": success_model.get("name", algorithm),
            "origin": success_model.get("origin", "built-in"), "status": "success",
            "metrics": metrics, "metrics_std": stds, "details": details,
            "algorithm_configuration": success_model.get("algorithm_configuration"),
            "rank_score": means["f1_score"] if task == "classification" else means["r2"],
            "repeat_results": repeats, "successful_repeats": len(successes),
            "failed_repeats": len(failures), "requested_repeats": repeat_count,
            "training_time": float(sum(float(repeat.get("training_time", 0) or 0) for repeat in successes)),
            "prediction_time": float(sum(float(repeat.get("prediction_time", 0) or 0) for repeat in successes)),
            "fold_results": [],
        })

    rankable = [model for model in output if model["status"] == "success" and model["rank_score"] is not None and np.isfinite(model["rank_score"])]
    unranked = [model for model in output if model["status"] == "success" and model not in rankable]
    failed_models = [model for model in output if model["status"] != "success"]
    rankable.sort(key=lambda model: model["rank_score"], reverse=True)
    for rank, model in enumerate(rankable, 1):
        model["rank"] = rank
    result = {
        "schema_version": "1.0",
        "learning_paradigm": "supervised",
        "paradigm": "supervised",
        "execution_status": "success" if rankable or unranked else "error",
        "status": "success" if rankable or unranked else "error",
        "run_id": visualization_run_id,
        "task_type": task, "task": task, "target": target,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "selected_algorithms": config.get("algorithms", []), "roles": config.get("roles", {}),
        "evaluation_method": evaluation_method, "auc_aggregation": auc_aggregation,
        "n_splits": n_splits if evaluation_method == "repeated_kfold" else None,
        "repeats": repeat_count, "training_size": training_size,
        "test_size": test_size, "random_state": random_state, "repeat_seeds": repeat_seeds,
        "rows_used": int(len(X)), "original_rows": original_rows,
        "evaluated_samples": int(len(X) * repeat_count if evaluation_method == "repeated_kfold" else sum(
            int(repeat["fold_distribution"][0]["test_rows"])
            for repeat in fold_distribution if repeat["fold_distribution"]
        )),
        "fold_distribution": fold_distribution, "train_rows": int(len(X) * training_size / 100) if training_size else int(len(X) * (n_splits - 1) / n_splits),
        "test_rows": int(len(X) - int(len(X) * training_size / 100)) if training_size else int(len(X) / n_splits),
        "debug_details_enabled": include_debug_details, "feature_columns": features,
        "ranking_metric": "Mean F1-Score" if task == "classification" else "Mean R2",
        "models": rankable + unranked + failed_models,
    }
    if any(model["failed_repeats"] for model in output):
        result.setdefault("warnings", []).append("One or more model repeats failed. Review repeat-level status and error details.")
    return result


def _sample_benchmark_rows(data, target, task, row_limit, random_state,
                           evaluation_method, n_splits):
    available_rows = len(data)
    sample_size = available_rows if row_limit is None else min(row_limit, available_rows)
    sampling = {
        "strategy": "all_rows",
        "requested_limit": row_limit,
        "available_rows": available_rows,
        "rows_used": sample_size,
    }
    if sample_size == available_rows:
        return data, sampling

    rng = np.random.default_rng(random_state)
    if task == "regression":
        positions = rng.choice(available_rows, size=sample_size, replace=False)
        strategy = "random"
    else:
        class_positions = list(
            data[target].groupby(data[target], sort=False, observed=True).indices.values()
        )
        class_counts = np.asarray([len(indices) for indices in class_positions], dtype=int)
        class_count = len(class_positions)
        if evaluation_method in {"stratified_kfold", "repeated_kfold"}:
            min_per_class = n_splits
        elif evaluation_method in {"holdout", "repeated_random_split"}:
            min_per_class = 2
        else:
            min_per_class = 1

        if np.any(class_counts < min_per_class):
            smallest = int(class_counts.min())
            if evaluation_method in {"stratified_kfold", "repeated_kfold"}:
                raise ValueError(
                    f"Stratified {n_splits}-Fold requires at least {n_splits} rows in every class; "
                    f"smallest class has {smallest}."
                )
            raise ValueError(
                f"Classification sampling requires at least {min_per_class} rows in every class; "
                f"smallest class has {smallest}."
            )
        minimum_sample_size = min_per_class * class_count
        if sample_size < minimum_sample_size:
            raise ValueError(
                f"Row Limit {sample_size} is too small to preserve at least {min_per_class} "
                f"rows per class; selected evaluation requires at least {min_per_class} rows "
                f"per class ({class_count} classes require at least "
                f"{minimum_sample_size} rows total)."
            )

        ideal = sample_size * class_counts / class_counts.sum()
        allocations = np.maximum(np.floor(ideal).astype(int), min_per_class)
        allocations = np.minimum(allocations, class_counts)
        while int(allocations.sum()) > sample_size:
            candidates = np.flatnonzero(allocations > min_per_class)
            if not len(candidates):
                raise ValueError("The row limit cannot preserve all classes for the selected evaluation.")
            index = max(candidates, key=lambda i: (allocations[i] - ideal[i], allocations[i]))
            allocations[index] -= 1
        while int(allocations.sum()) < sample_size:
            candidates = np.flatnonzero(allocations < class_counts)
            if not len(candidates):
                raise ValueError("The row limit exceeds the available classification rows.")
            index = max(
                candidates,
                key=lambda i: (ideal[i] - allocations[i], class_counts[i] - allocations[i]),
            )
            allocations[index] += 1

        selected = [
            rng.choice(indices, size=int(count), replace=False)
            for indices, count in zip(class_positions, allocations)
        ]
        positions = np.concatenate(selected)
        rng.shuffle(positions)
        strategy = "stratified"

    selected_data = data.iloc[positions].copy()
    sampling.update({"strategy": strategy, "rows_used": len(selected_data)})
    return selected_data, sampling


def run_benchmark(frame, config):
    task = config.get("task", "classification")
    if task not in ("classification", "regression"):
        raise ValueError("Task must be classification or regression.")
    visualization_run_id = config.get("_visualization_run_id") or uuid.uuid4().hex
    visualization_repeat = int(config.get("_visualization_repeat", 0) or 0)
    roles = config.get("roles", {})
    algorithms = config.get("algorithms", [])
    discovered_algorithms = {
        item["id"]: item for item in discover()["algorithms"]
        if item["learning_paradigm"] == "supervised"
        and item["task_type"] == task
    }
    built_in_ids = {
        algorithm_id for algorithm_id, item in discovered_algorithms.items()
        if item["origin"] == "built-in"
    }
    local_algorithms = {
        algorithm_id: item for algorithm_id, item in discovered_algorithms.items()
        if item["origin"] == "external"
    }
    if not algorithms:
        raise ValueError("Select at least one algorithm.")
    target_roles = ("target", "target_clf") if task == "classification" else ("target", "target_reg")
    all_target_columns = [column for column in frame.columns if roles.get(column) in ("target", "target_clf", "target_reg")]
    targets = [column for column in frame.columns if roles.get(column) in target_roles]
    if len(all_target_columns) != 1 or len(targets) != 1:
        raise ValueError("Assign exactly one target column for the selected task, and remove any other target role.")
    target = targets[0]
    numeric = [c for c in frame.columns if roles.get(c) == "num" and c != target]
    categorical = [c for c in frame.columns if roles.get(c) == "cat" and c != target]
    features = numeric + categorical
    if not features:
        raise ValueError("Assign at least one feature column as num or cat.")

    max_rows = config.get("max_rows")
    if max_rows is None or max_rows == "All rows" or max_rows == "":
        row_limit = None
    elif max_rows == "Custom":
        custom_rows = config.get("custom_max_rows")
        try:
            row_limit = int(custom_rows)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("Custom Row Limit must be a positive whole number.")
        if isinstance(custom_rows, bool) or str(custom_rows).strip() != str(row_limit) or row_limit <= 0:
            raise ValueError("Custom Row Limit must be a positive whole number.")
    else:
        try:
            row_limit = int(max_rows)
        except (TypeError, ValueError):
            raise ValueError("Row Limit must be All Rows, a positive whole number, or Custom with a valid row count.")
        if isinstance(max_rows, bool) or str(max_rows).strip() != str(row_limit) or row_limit <= 0:
            raise ValueError("Row Limit must be All Rows, a positive whole number, or Custom with a valid row count.")
    evaluation_method = config.get(
        "evaluation_method", "stratified_kfold" if task == "classification" else "kfold"
    )
    if evaluation_method not in {"holdout", "kfold", "stratified_kfold", "repeated_random_split", "repeated_kfold"}:
        raise ValueError("Evaluation method must be holdout, kfold, stratified_kfold, repeated_random_split, or repeated_kfold.")
    if evaluation_method == "stratified_kfold" and task != "classification":
        raise ValueError("Stratified K-Fold is available for classification. Choose K-Fold for regression.")
    auc_aggregation = config.get("auc_aggregation", "pooled_oof")
    if auc_aggregation not in {"pooled_oof", "mean_valid_folds"}:
        raise ValueError("AUC aggregation must be pooled_oof or mean_valid_folds.")
    raw_n_splits = config.get("n_splits", config.get("folds", 5))
    try:
        n_splits = int(raw_n_splits)
    except (TypeError, ValueError):
        raise ValueError("Number of folds must be an integer from 2 to 20.")
    if isinstance(raw_n_splits, bool) or str(raw_n_splits).strip() not in {str(value) for value in range(2, 21)}:
        raise ValueError("Number of folds must be an integer from 2 to 20.")
    include_debug_details = config.get("debug_details", False) is True
    random_state = read_random_state(config)

    data = frame[features + [target]].dropna(subset=[target]).copy()
    if task == "regression" and not data.empty:
        complete_target = pd.to_numeric(data[target], errors="coerce")
        complete_valid = complete_target.notna() & np.isfinite(complete_target.to_numpy(dtype=float))
        data = data.loc[complete_valid].copy()
        data[target] = complete_target.loc[complete_valid]
    original_rows = int(len(data))
    if data.empty:
        raise ValueError("No rows have a valid target value. Remove or fill missing target values, then try again.")
    data, sampling = _sample_benchmark_rows(
        data, target, task, row_limit, random_state, evaluation_method, n_splits
    )
    X, y = data[features], data[target]

    if len(y) < 4:
        raise ValueError(f"At least 4 valid target rows are required; found {len(y)}. Add valid rows or choose another target.")
    if task == "classification" and y.nunique() < 2:
        raise ValueError("Classification requires at least two target classes. Choose a target column with multiple classes.")

    source_row_indices = np.asarray(X.index, dtype=int)

    if task == "classification":
        sampled_counts = y.value_counts()
        if len(sampled_counts) < 2:
            raise ValueError("Classification requires at least two target classes in the selected rows. Increase the Row Limit or choose All Rows.")
        if sampled_counts.min() < 2:
            raise ValueError("Each classification class needs at least 2 rows in the selected rows. Increase the Row Limit or choose All Rows.")

    if evaluation_method in {"repeated_random_split", "repeated_kfold"}:
        result = _run_repeated_benchmark(
            config, X, y, target, task, features, original_rows,
            evaluation_method, n_splits, auc_aggregation, random_state,
            include_debug_details, visualization_run_id
        )
        result["sampling"] = sampling
        return result

    if "_split_override" in config:
        raw_splits = config["_split_override"]
        if not isinstance(raw_splits, (list, tuple)) or len(raw_splits) != n_splits:
            raise ValueError("Internal repeated-fold split data does not match the requested fold count.")
        splits = []
        for train_positions, test_positions in raw_splits:
            train_positions = np.asarray(train_positions, dtype=int)
            test_positions = np.asarray(test_positions, dtype=int)
            if (train_positions.ndim != 1 or test_positions.ndim != 1 or
                    len(train_positions) == 0 or len(test_positions) == 0 or
                    np.any(train_positions < 0) or np.any(test_positions < 0) or
                    np.any(train_positions >= len(X)) or np.any(test_positions >= len(X))):
                raise ValueError("Internal repeated-fold split contains invalid row positions.")
            splits.append((train_positions, test_positions))
        test_size = None
    elif evaluation_method == "holdout":
        try:
            test_size = float(config.get("test_size", 0.2))
        except (TypeError, ValueError):
            raise ValueError("Test split must be a number from 10% to 50%.")
        if not np.isfinite(test_size) or not 0.1 <= test_size <= 0.5:
            raise ValueError("Test split must be between 10% and 50%. Choose a value in that range.")
        test_rows = int(np.ceil(len(X) * test_size))
        train_rows = len(X) - test_rows
        if train_rows < 1 or test_rows < 1:
            raise ValueError("The selected split would leave an empty training or testing set. Add rows or choose a different test split.")
        if task == "classification":
            counts = y.value_counts()
            if counts.min() < 2:
                rare = counts[counts < 2].index.tolist()
                raise ValueError(f"Each classification class needs at least 2 rows for a train/test split; insufficient classes: {', '.join(map(str, rare))}. Add examples or merge/remove rare classes.")
            class_count = len(counts)
            if test_rows < class_count or train_rows < class_count:
                raise ValueError(f"The current split creates {train_rows} training and {test_rows} testing rows, but {class_count} classes require at least {class_count} in each partition. Add rows or change the test split.")
        stratify = y if task == "classification" and y.value_counts().min() >= 2 else None
        try:
            train_idx, test_idx = train_test_split(
                np.arange(len(X)), test_size=test_size, random_state=random_state,
                stratify=stratify
            )
        except ValueError as exc:
            raise ValueError(f"Unable to create the requested train/test split: {exc}") from exc
        splits = [(np.asarray(train_idx), np.asarray(test_idx))]
    else:
        if len(X) < n_splits:
            raise ValueError(f"K-Fold with {n_splits} folds requires at least {n_splits} rows; found {len(X)}.")
        if evaluation_method == "stratified_kfold":
            counts = y.value_counts()
            if counts.min() < n_splits:
                raise ValueError(f"Stratified {n_splits}-Fold requires at least {n_splits} rows in every class; smallest class has {int(counts.min())}.")
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            splits = list(splitter.split(X, y))
        else:
            splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            splits = list(splitter.split(X))
        test_size = None

    fold_distribution = []
    fold_id_by_position = np.zeros(len(X), dtype=int)
    for fold_number, (train_idx, test_idx) in enumerate(splits, 1):
        fold_info = {"fold": fold_number, "train_rows": int(len(train_idx)), "test_rows": int(len(test_idx))}
        fold_id_by_position[test_idx] = fold_number
        if include_debug_details:
            fold_info["train_row_indices"] = (source_row_indices[train_idx] + 1).tolist()
            fold_info["test_row_indices"] = (source_row_indices[test_idx] + 1).tolist()
        if task == "classification":
            fold_info["test_class_counts"] = {str(key): int(value) for key, value in y.iloc[test_idx].value_counts().items()}
        fold_distribution.append(fold_info)

    minimum_training_samples = min(len(train_idx) for train_idx, _ in splits)
    output = []
    for name in algorithms:
        algorithm_info = discovered_algorithms.get(name)
        algorithm_origin = algorithm_info["origin"] if algorithm_info else "unknown"
        display_name = algorithm_info["name"] if algorithm_info else name
        model_configuration = None
        try:
            overrides = (config.get("algorithm_params") or {}).get(name, {})
            parameters = validate_algorithm_parameters(
                algorithm_info or {"id": name, "name": display_name, "default_parameters": {}},
                overrides,
                {
                    "training_samples": minimum_training_samples,
                    "samples": len(X),
                    "features": len(features),
                },
            )
            if name in built_in_ids:
                if task == "classification":
                    estimator, scale = get_classifier(name, parameters)
                else:
                    estimator, scale = get_regressor(name, parameters)
            elif name in local_algorithms:
                metadata, module = load_algorithm(name)
                factory = getattr(module, "create_estimator", None) or getattr(module, "create_model", None)
                if not callable(factory):
                    raise ValueError("Supervised algorithm module must define create_estimator(parameters).")
                created = factory(parameters)
                if isinstance(created, tuple) and len(created) == 2:
                    estimator, scale = created
                    if not isinstance(scale, bool):
                        raise ValueError("Supervised algorithm factory scale flag must be boolean.")
                else:
                    estimator, scale = created, bool(metadata.get("scale", False))
                if not callable(getattr(estimator, "fit", None)):
                    raise ValueError("Supervised algorithm factory must return a fit-capable estimator.")
            elif task == "classification":
                estimator, scale = get_classifier(name, (config.get("algorithm_params") or {}).get(name, {}))
            else:
                estimator, scale = get_regressor(name, (config.get("algorithm_params") or {}).get(name, {}))
            display_name = getattr(estimator, "display_name", display_name)
            labels = sorted(pd.unique(y).tolist(), key=str) if task == "classification" else []
            predicted_oof = np.empty(len(y), dtype=object if task == "classification" else float)
            predicted_oof[:] = None
            probability_oof = np.full((len(y), len(labels)), np.nan, dtype=float) if task == "classification" else None
            decision_oof = None
            training_time = 0.0
            prediction_time = 0.0
            evaluated = np.zeros(len(y), dtype=np.int8)
            fold_results = []
            for fold_number, (train_idx, test_idx) in enumerate(splits, 1):
                X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
                fold_estimator = clone(estimator)
                # Recreate and fit preprocessing separately in every fold.
                started = time.perf_counter()
                preprocessor = None
                if getattr(fold_estimator, "input_mode", None) == "categorical_frame":
                    train_matrix, test_matrix = X_train.copy(), X_test.copy()
                    model_feature_names = list(X_train.columns)
                else:
                    preprocessor = make_preprocessor(numeric, categorical, scale)
                    train_matrix = preprocessor.fit_transform(X_train, y_train)
                    test_matrix = preprocessor.transform(X_test)
                    try:
                        model_feature_names = list(preprocessor.get_feature_names_out())
                    except (AttributeError, ValueError):
                        model_feature_names = list(X_train.columns)
                if task == "classification" and name == "naive_bayes":
                    train_matrix, test_matrix = _gaussian_nb_inputs(train_matrix, test_matrix)
                fold_estimator.fit(train_matrix, y_train)
                if model_configuration is None:
                    model_configuration = _estimator_configuration(fold_estimator)
                training_time += time.perf_counter() - started
                if name in tree_visualization.TREE_ALGORITHMS:
                    try:
                        visual_data = tree_visualization.build_visualization(
                            fold_estimator, model_feature_names, name, task
                        )
                        if visual_data is not None:
                            stored = tree_visualization.save(
                                visualization_run_id,
                                name,
                                visualization_repeat,
                                fold_number,
                                {
                                    **visual_data,
                                    "run_id": visualization_run_id,
                                    "evaluation_method": evaluation_method,
                                    "repeat": visualization_repeat,
                                    "fold": fold_number,
                                },
                            )
                            if not stored:
                                logger.warning(
                                    "Tree visualization for run %s, algorithm %s, repeat %s, fold %s "
                                    "exceeded the artifact size limit and was not retained.",
                                    visualization_run_id, name, visualization_repeat, fold_number,
                                )
                    except Exception:
                        # Visualization capture must not change benchmark outcomes.
                        logger.exception(
                            "Could not retain tree visualization for run %s, algorithm %s, repeat %s, fold %s.",
                            visualization_run_id, name, visualization_repeat, fold_number,
                        )
                started = time.perf_counter()
                fold_predictions = fold_estimator.predict(test_matrix)
                if task == "regression" and not np.isfinite(np.asarray(fold_predictions, dtype=float)).all():
                    raise ValueError("Model produced non-finite regression predictions; metrics cannot be computed reliably.")
                prediction_time += time.perf_counter() - started
                predicted_oof[test_idx] = fold_predictions
                evaluated[test_idx] += 1
                fold_probabilities = None
                fold_decisions = None
                if task == "classification" and hasattr(fold_estimator, "predict_proba"):
                    try:
                        fold_probabilities = fold_estimator.predict_proba(test_matrix)
                        for local_index, class_label in enumerate(fold_estimator.classes_):
                            global_index = labels.index(class_label)
                            probability_oof[test_idx, global_index] = fold_probabilities[:, local_index]
                    except (ValueError, AttributeError):
                        pass
                elif task == "classification" and hasattr(fold_estimator, "decision_function"):
                    try:
                        fold_decisions = np.asarray(fold_estimator.decision_function(test_matrix))
                        if fold_decisions.ndim == 1 and len(labels) == 2:
                            if decision_oof is None:
                                decision_oof = np.full(len(y), np.nan, dtype=float)
                            decision_oof[test_idx] = fold_decisions
                    except (ValueError, AttributeError):
                        pass

                fold_y = y_test
                fold_metrics = {"evaluated_samples": int(len(test_idx))}
                if task == "classification":
                    fold_metrics.update({
                        "accuracy": float(accuracy_score(fold_y, fold_predictions)),
                        "precision": float(precision_score(fold_y, fold_predictions, average="weighted", zero_division=0)),
                        "recall": float(recall_score(fold_y, fold_predictions, average="weighted", zero_division=0)),
                        "f1_score": float(f1_score(fold_y, fold_predictions, average="weighted", zero_division=0)),
                        "mcc": float(matthews_corrcoef(fold_y, fold_predictions)),
                    })
                    fold_metrics["auc"] = None
                    if fold_probabilities is not None:
                        try:
                            fold_classes = list(fold_estimator.classes_)
                            if len(labels) == 2 and len(fold_classes) == 2:
                                positive_index = fold_classes.index(labels[1])
                                fold_metrics["auc"] = float(roc_auc_score(fold_y, fold_probabilities[:, positive_index]))
                            elif len(fold_classes) == len(labels) and set(fold_classes) == set(labels):
                                class_order = [fold_classes.index(label) for label in labels]
                                fold_metrics["auc"] = float(roc_auc_score(
                                    fold_y, fold_probabilities[:, class_order], labels=labels,
                                    multi_class="ovr", average="weighted"
                                ))
                        except ValueError:
                            pass
                    elif fold_decisions is not None and len(labels) == 2:
                        try:
                            fold_metrics["auc"] = float(roc_auc_score(fold_y, fold_decisions))
                        except ValueError:
                            pass
                    if fold_metrics["auc"] is None:
                        fold_metrics["auc_unavailable_reason"] = "AUC requires usable class scores and at least two represented classes in this fold."
                else:
                    fold_mse = mean_squared_error(fold_y, fold_predictions)
                    nonzero = np.asarray(fold_y) != 0
                    fold_mape = (float(np.mean(np.abs((np.asarray(fold_y)[nonzero] - np.asarray(fold_predictions)[nonzero]) / np.asarray(fold_y)[nonzero])) * 100)
                                 if np.any(nonzero) else None)
                    fold_metrics.update({
                        "r2": float(r2_score(fold_y, fold_predictions)) if len(fold_y) > 1 else None,
                        "mae": float(mean_absolute_error(fold_y, fold_predictions)),
                        "mse": float(fold_mse),
                        "rmse": float(np.sqrt(fold_mse)),
                        "mape": fold_mape,
                        "mape_excluded_zero_targets": int(np.count_nonzero(~nonzero)),
                    })
                fold_results.append({"fold": fold_number, "metrics": fold_metrics})

            expected_evaluations = 1 if evaluation_method != "holdout" else 0
            if evaluation_method != "holdout" and not np.all(evaluated == expected_evaluations):
                raise RuntimeError("Cross-validation failed to produce exactly one out-of-fold prediction for every sample.")
            test_idx = np.flatnonzero(evaluated)
            if len(test_idx) == 0:
                raise RuntimeError("Evaluation produced no test predictions.")
            y_eval = y.iloc[test_idx]
            # The OOF buffer uses object dtype for arbitrary classification labels.
            # Infer the original scalar dtype before passing predictions to sklearn.
            predictions = pd.Series(predicted_oof[test_idx]).infer_objects().to_numpy()

            if task == "classification":
                matrix = confusion_matrix(y_eval, predictions, labels=labels)
                auc = None
                auc_method = None
                if probability_oof is not None and np.isfinite(probability_oof[test_idx]).all():
                    try:
                        if len(labels) == 2:
                            auc = float(roc_auc_score(y_eval, probability_oof[test_idx, 1]))
                            auc_method = "positive_class_probability"
                        else:
                            auc = float(roc_auc_score(y_eval, probability_oof[test_idx], labels=labels, multi_class="ovr", average="weighted"))
                            auc_method = "probability_ovr_weighted"
                    except ValueError:
                        auc = None
                elif decision_oof is not None and np.isfinite(decision_oof[test_idx]).all() and len(labels) == 2:
                    auc = float(roc_auc_score(y_eval, decision_oof[test_idx]))
                    auc_method = "binary_decision_function"
                valid_fold_auc = [fold["metrics"].get("auc") for fold in fold_results if fold["metrics"].get("auc") is not None]
                if auc_aggregation == "mean_valid_folds":
                    auc = float(np.mean(valid_fold_auc)) if valid_fold_auc else None
                    auc_method = "mean_of_valid_fold_auc" if valid_fold_auc else None
                metrics = {
                    "evaluated_samples": int(len(test_idx)),
                    "accuracy": float(accuracy_score(y_eval, predictions)),
                    "precision": float(precision_score(y_eval, predictions, average="weighted", zero_division=0)),
                    "recall": float(recall_score(y_eval, predictions, average="weighted", zero_division=0)),
                    "f1_score": float(f1_score(y_eval, predictions, average="weighted", zero_division=0)),
                    "auc": auc,
                    "auc_valid_folds": int(len(valid_fold_auc)),
                    "auc_total_folds": int(len(fold_results)),
                    "mcc": float(matthews_corrcoef(y_eval, predictions))
                }
                from sklearn.metrics import precision_recall_fscore_support
                p, r, f, support = precision_recall_fscore_support(y_eval, predictions, labels=labels, zero_division=0)
                details = {"labels": [str(v) for v in labels], "confusion_matrix": matrix.tolist(), "confusion_matrix_type": "hard_prediction_counts", "auc_method": auc_method, "auc_aggregation": auc_aggregation, "auc_valid_folds": int(len(valid_fold_auc)), "auc_total_folds": int(len(fold_results)), "auc_unavailable_reason": None if auc is not None else "AUC requires usable class scores and at least two represented classes in at least one evaluated fold.", "actual": [str(v) for v in y_eval.tolist()], "predicted": [str(v) for v in predictions.tolist()], "per_class": [{"precision": float(a), "recall": float(b), "f1_score": float(c), "support": int(d)} for a,b,c,d in zip(p,r,f,support)]}
                rank_score = metrics["f1_score"]
            else:
                mse = mean_squared_error(y_eval, predictions)
                nonzero = np.asarray(y_eval) != 0
                mape = (float(np.mean(np.abs((np.asarray(y_eval)[nonzero] - np.asarray(predictions)[nonzero]) / np.asarray(y_eval)[nonzero])) * 100)
                        if np.any(nonzero) else None)
                metrics = {
                    "evaluated_samples": int(len(test_idx)),
                    "r2": float(r2_score(y_eval, predictions)) if len(y_eval) > 1 else None,
                    "rmse": float(np.sqrt(mse)),
                    "mae": float(mean_absolute_error(y_eval, predictions)),
                    "mse": float(mse),
                    "mape": mape,
                    "mape_excluded_zero_targets": int(np.count_nonzero(~nonzero))
                }
                details = {
                    "actual": [float(v) for v in y_eval.tolist()[:500]],
                    "predicted": [float(v) for v in predictions.tolist()[:500]]
                }
                rank_score = metrics["r2"]
            model_result = {
                "algorithm": name, "name": display_name, "origin": algorithm_origin, "status": "success", "training_time": training_time, "prediction_time": prediction_time,
                "metrics": metrics, "details": details, "rank_score": rank_score,
                "algorithm_configuration": model_configuration,
                "fold_results": fold_results
            }
            if include_debug_details:
                model_result["debug_predictions"] = [
                    {
                        "algorithm_id": name,
                        "fold": int(fold_id_by_position[position]),
                        "row_index": int(source_row_indices[position] + 1),
                        "actual": y.iloc[position].item() if isinstance(y.iloc[position], np.generic) else y.iloc[position],
                        "predicted": predictions[value].item() if isinstance(predictions[value], np.generic) else predictions[value],
                        "probabilities": (
                            {str(label): float(probability_oof[position, class_index])
                             for class_index, label in enumerate(labels)}
                            if task == "classification" and probability_oof is not None and
                            np.isfinite(probability_oof[position]).all()
                            else None
                        ),
                    }
                    for value, position in enumerate(test_idx)
                ]
            output.append(model_result)
        except Exception as exc:
            logger.exception("Benchmark algorithm %s failed", name)
            output.append({
                "algorithm": name, "name": display_name, "origin": algorithm_origin, "status": "error", "error": str(exc),
                "traceback": traceback.format_exc(),
                "metrics": {}, "details": {}, "algorithm_configuration": model_configuration, "rank_score": None
            })

    good = [item for item in output if item["status"] == "success"]
    bad = [item for item in output if item["status"] != "success"]
    rankable = [item for item in good if item["rank_score"] is not None and np.isfinite(item["rank_score"])]
    unranked = [item for item in good if item not in rankable]
    rankable.sort(key=lambda item: item["rank_score"], reverse=True)
    for rank, item in enumerate(rankable, 1):
        item["rank"] = rank
    result = {
        "schema_version": "1.0",
        "learning_paradigm": "supervised",
        "paradigm": "supervised",
        "execution_status": "success" if rankable or unranked else "error",
        "status": "success" if rankable or unranked else "error",
        "run_id": visualization_run_id,
        "task_type": task, "task": task, "target": target, "timestamp": datetime.now(timezone.utc).isoformat(), "selected_algorithms": algorithms, "roles": roles, "evaluation_method": evaluation_method, "auc_aggregation": auc_aggregation, "n_splits": n_splits if evaluation_method != "holdout" else None, "test_size": test_size, "random_state": random_state, "rows_used": int(len(X)), "original_rows": original_rows,
        "evaluated_samples": int(sum(fold["test_rows"] for fold in fold_distribution)), "fold_distribution": fold_distribution,
        "train_rows": int(fold_distribution[0]["train_rows"]), "test_rows": int(sum(fold["test_rows"] for fold in fold_distribution)),
        "debug_details_enabled": include_debug_details,
        "sampling": sampling,
        "feature_columns": features,
        "ranking_metric": "F1-Score" if task == "classification" else "R2",
        "models": rankable + unranked + bad
    }
    return result
