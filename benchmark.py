from core.common.resource_limits import bound_estimator_jobs
from core.background_jobs import progress as _job_progress
import numpy as np
from scipy import sparse
import time
import uuid
import logging
import math
import platform
from itertools import product
from datetime import datetime, timezone
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,
    r2_score, mean_squared_error, mean_absolute_error, matthews_corrcoef,
    roc_auc_score, balanced_accuracy_score, cohen_kappa_score,
    average_precision_score, log_loss, median_absolute_error,
    explained_variance_score, max_error,
    brier_score_loss, hamming_loss, jaccard_score, top_k_accuracy_score,
    mean_squared_log_error, mean_absolute_percentage_error, mean_pinball_loss,
)
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import (
    train_test_split, KFold, StratifiedKFold, RepeatedKFold, GroupKFold,
    RepeatedStratifiedKFold, StratifiedGroupKFold,
    TimeSeriesSplit, LeaveOneOut, LeavePOut, PredefinedSplit,
    LeaveOneGroupOut, LeavePGroupsOut,
    ShuffleSplit, StratifiedShuffleSplit, GroupShuffleSplit,
)
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.inspection import permutation_importance
import sklearn
from core.common.preprocessing import make_feature_selector, make_preprocessor
from core.common.precomputed_kernel import (
    pairwise_fold_matrices, validate_kernel_frame, validate_precomputed_preprocessing,
)
from core.common.optimization import (
    bounded_dense, candidate_count, estimated_preprocessing_work,
    estimated_permutation_work, estimated_total_model_fits, inner_cv_for,
    make_search, model_fit_costs, model_fit_units, feature_selection_fit_units,
    validate_inner_cv_splits,
    validate_optimization, validate_scoring_target, validate_workload_confirmation,
    validate_specialized_estimator_work,
)
from core.common.random_state import read_random_state
from core.parameter_validation import (
    normalize_parameter_for_estimator, validate_algorithm_parameters,
    validate_parameter_grid, validate_target_parameter_constraints,
)

from algorithms.supervised.classification import get_classifier
from algorithms.supervised.regression import get_regressor
from core.discovery import discover, load_algorithm
import tree_visualization
from core.model_inspection import inspect_fitted
from core.result_schema import dataframe_fingerprint, public_error_message


GAUSSIAN_NB_DENSE_LIMIT_BYTES = 512 * 1024 * 1024
MAX_CLASSIFICATION_TARGET_CLASSES = 1000
SUPPORTED_EVALUATION_METHODS = frozenset({
    "holdout", "external_test", "kfold", "stratified_kfold", "repeated_random_split",
    "repeated_kfold", "group_kfold", "stratified_group_kfold", "shuffle_split",
    "stratified_shuffle_split", "group_shuffle_split", "leave_one_group_out",
    "leave_p_groups_out", "time_series_split", "leave_one_out", "leave_p_out",
    "predefined_split",
})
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


def _default_positive_label(values):
    unique = pd.unique(pd.Series(values).dropna())
    try:
        return sorted(unique.tolist())[-1]
    except TypeError:
        return sorted(unique.tolist(), key=str)[-1]


def _classification_metric(metric, y_true, y_pred, average, positive_label):
    options = {"average": average, "zero_division": 0}
    if average == "binary":
        options["pos_label"] = positive_label
    return float(metric(y_true, y_pred, **options))


def _jaccard_metric(y_true, y_pred, average, positive_label):
    options = {"average": average, "zero_division": 0}
    if average == "binary":
        options["pos_label"] = positive_label
    return float(jaccard_score(y_true, y_pred, **options))


def _normalize_estimator_search_grid(algorithm_id, parameter_grid, metadata=None, context=None):
    result = dict(parameter_grid)
    if metadata:
        result = {
            parameter: [normalize_parameter_for_estimator(metadata, parameter, value, context) for value in values]
            for parameter, values in result.items()
        }
    if algorithm_id in {"hist_gradient_boosting_clf", "hist_gradient_boosting_reg"}:
        _, module = load_algorithm(algorithm_id)
        normalize = module.normalize_parameters
        result = {
            parameter: [normalize({parameter: value})[parameter] for value in values]
            for parameter, values in result.items()
        }
    return result


def _validate_search_scorer_response(scoring, estimator, parameter_grid, algorithm_id):
    """Reject search candidates whose configured estimator cannot supply the scorer response."""
    if not scoring:
        return
    if scoring in {"neg_log_loss", "neg_brier_score"}:
        response_requirement = "predict_proba"
    elif scoring.startswith(("roc_auc", "average_precision", "top_k_accuracy")):
        response_requirement = "predict_proba or decision_function"
    else:
        return

    names = list(parameter_grid)
    candidates = product(*(parameter_grid[name] for name in names)) if names else [()]
    for values in candidates:
        candidate_parameters = dict(zip(names, values))
        candidate = clone(estimator).set_params(**candidate_parameters)
        probability_enabled = candidate.get_params(deep=True).get("probability", True)
        has_probability = callable(getattr(candidate, "predict_proba", None)) and probability_enabled is not False
        has_decision = callable(getattr(candidate, "decision_function", None))
        supported = has_probability if response_requirement == "predict_proba" else (has_probability or has_decision)
        if not supported:
            rendered = ", ".join(f"{name}={value!r}" for name, value in candidate_parameters.items())
            candidate_text = f" for candidate ({rendered})" if rendered else ""
            raise ValueError(
                f"Search scorer '{scoring}' requires {response_requirement}, but {algorithm_id}"
                f"{candidate_text} cannot provide it. Enable probability output where supported or choose a compatible scorer."
            )


def _validate_qda_fold(estimator, train_matrix, y_train, fold_number):
    model = estimator.named_steps.get("model") if isinstance(estimator, Pipeline) else estimator
    if model is None or model.__class__.__name__ != "QuadraticDiscriminantAnalysis":
        return
    parameters = model.get_params(deep=False)
    solver = parameters.get("solver", "svd")
    feature_count = int(train_matrix.shape[1])
    labels = pd.Series(y_train).reset_index(drop=True)
    class_counts = labels.value_counts(dropna=False)
    shrinkage = parameters.get("shrinkage")
    reg_param = float(parameters.get("reg_param", 0.0))

    for class_label, sample_count in class_counts.items():
        class_count = int(sample_count)
        if solver == "svd" and class_count <= feature_count:
            raise ValueError(
                f"QDA solver='svd' requires more training samples in every class than the "
                f"fold-local transformed feature count. Fold {fold_number} has {feature_count} "
                f"transformed features; class {class_label!r} has {class_count} training samples. "
                "Choose solver='eigen' with shrinkage='auto' or a positive shrinkage value, "
                "or reduce features/add labeled samples while keeping a valid evaluation split."
            )

        needs_rank_check = (
            (solver == "svd" and reg_param <= 0.0)
            or (solver == "eigen" and shrinkage in (None, 0, 0.0))
        )
        if needs_rank_check:
            class_mask = labels.to_numpy() == class_label
            class_matrix = train_matrix[class_mask]
            if sparse.issparse(class_matrix):
                class_matrix = class_matrix.toarray()
            centered = np.asarray(class_matrix, dtype=float) - np.asarray(class_matrix, dtype=float).mean(axis=0)
            rank = int(np.linalg.matrix_rank(centered))
            if rank < feature_count:
                raise ValueError(
                    f"QDA covariance is rank-deficient in fold {fold_number} for class {class_label!r}: "
                    f"rank {rank} of {feature_count} transformed features from {class_count} training samples. "
                    "Use nonzero SVD reg_param, or solver='eigen' with shrinkage='auto' or a positive "
                    "shrinkage value; alternatively select fewer features."
                )


def _finite_metric_value(value):
    numeric = float(value)
    return numeric if np.isfinite(numeric) else None


def _safe_cohen_kappa(y_true, y_pred):
    true_labels = pd.unique(pd.Series(y_true).dropna())
    predicted_labels = pd.unique(pd.Series(y_pred).dropna())
    if (
        len(true_labels) == 1
        and len(predicted_labels) == 1
        and true_labels[0] == predicted_labels[0]
    ):
        return None
    return _finite_metric_value(cohen_kappa_score(y_true, y_pred))


def _multiclass_decision_auc(y_true, decision_scores, labels):
    """Compute weighted one-vs-rest AUC from class-aligned decision scores."""
    scores = np.asarray(decision_scores, dtype=float)
    if scores.ndim != 2 or scores.shape != (len(y_true), len(labels)) or not np.isfinite(scores).all():
        return None
    actual = np.asarray(y_true)
    if set(pd.unique(actual)) != set(labels):
        return None
    class_auc = []
    class_support = []
    for column, label in enumerate(labels):
        binary_actual = (actual == label).astype(np.int8)
        if np.unique(binary_actual).size != 2:
            return None
        value = _finite_metric_value(roc_auc_score(binary_actual, scores[:, column]))
        if value is None:
            return None
        class_auc.append(value)
        class_support.append(int(binary_actual.sum()))
    return float(np.average(class_auc, weights=class_support))


def _selected_feature_names(transformer, selector, fallback):
    try:
        names = np.asarray(transformer.get_feature_names_out(), dtype=object)
        if selector is not None and hasattr(selector, "get_support"):
            names = names[selector.get_support()]
        return names.tolist()
    except (AttributeError, ValueError, IndexError):
        return list(fallback)


def _accumulate_estimator_explanations(estimator, feature_names, task, importance_by_name,
                                       coefficients_by_output):
    fitted = estimator.named_steps.get("model") if isinstance(estimator, Pipeline) else estimator
    if fitted is None:
        return
    names = [str(name) for name in feature_names]
    importance = getattr(fitted, "feature_importances_", None)
    if importance is not None:
        values = np.asarray(importance, dtype=float).reshape(-1)
        if len(values) == len(names):
            selected = np.argsort(np.nan_to_num(values, nan=-np.inf))[-50:]
            for index in selected:
                feature, value = names[index], values[index]
                if np.isfinite(value):
                    importance_by_name.setdefault(feature, []).append(float(value))

    coefficients = getattr(fitted, "coef_", None)
    if coefficients is None:
        return
    values = np.asarray(coefficients, dtype=float)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.ndim != 2 or values.shape[1] != len(names):
        return
    classes = list(getattr(fitted, "classes_", []))
    if task == "classification" and len(values) == 1 and len(classes) == 2:
        output_names = [str(classes[1])]
    elif task == "classification" and len(values) == len(classes):
        output_names = [str(label) for label in classes]
    elif len(values) == 1:
        output_names = ["output"]
    else:
        output_names = [f"output_{index + 1}" for index in range(len(values))]
    for output_name, row in zip(output_names, values):
        output = coefficients_by_output.setdefault(output_name, {})
        selected = np.argsort(np.nan_to_num(np.abs(row), nan=-np.inf))[-50:]
        for index in selected:
            feature, value = names[index], row[index]
            if np.isfinite(value):
                output.setdefault(feature, []).append(float(value))


def _summarize_estimator_explanations(importance_by_name, coefficients_by_output):
    importance = {
        "available": bool(importance_by_name),
        "method": "estimator feature_importances_",
        "interpretation": "Native estimator score; it is model-dependent and does not show causation.",
        "features": [
            {"feature": feature, "mean_importance": float(np.mean(values)), "folds_used": len(values)}
            for feature, values in sorted(importance_by_name.items(),
                                          key=lambda item: np.mean(item[1]), reverse=True)[:20]
        ],
    }
    if not importance_by_name:
        importance["reason"] = "The fitted estimator does not expose feature_importances_."
    coefficients = {
        "available": bool(coefficients_by_output),
        "method": "linear estimator coef_",
        "interpretation": "Signed fitted coefficients; magnitude is scale-dependent and not a causal effect.",
        "outputs": [],
    }
    for output_name, features in coefficients_by_output.items():
        ranked = sorted(features.items(), key=lambda item: np.mean(np.abs(item[1])), reverse=True)[:20]
        coefficients["outputs"].append({
            "output": output_name,
            "features": [
                {"feature": feature, "mean_coefficient": float(np.mean(values)),
                 "mean_absolute_coefficient": float(np.mean(np.abs(values))), "folds_used": len(values)}
                for feature, values in ranked
            ],
        })
    if not coefficients_by_output:
        coefficients["reason"] = "The fitted estimator does not expose linear coefficients."
    return {"native_importance": importance, "linear_coefficients": coefficients}


def _estimated_transformed_feature_count(frame, numeric, categorical, preprocessing, selection):
    options = preprocessing or {}
    if options.get("encoding", "onehot") == "onehot":
        category_cap = int(options.get("max_categories", 1000))
        category_features = sum(
            min(category_cap, int(frame[column].nunique(dropna=True)) +
                int(options.get("categorical_imputation", "most_frequent") == "constant" and frame[column].isna().any()))
            for column in categorical
        )
    elif options.get("encoding", "onehot") == "hashing":
        category_features = int(options.get("hashing_features", 256)) if categorical else 0
    else:
        category_features = len(categorical)
    count = len(numeric) + category_features
    if options.get("missing_indicators") is True:
        count += len(numeric) + len(categorical)
    extraction = options.get("feature_extraction", "none")
    if extraction == "polynomial":
        degree = int(options.get("polynomial_degree", 2))
        if options.get("polynomial_interaction_only") is True:
            count = sum(math.comb(count, order) for order in range(1, min(degree, count) + 1))
        else:
            count = math.comb(count + degree, degree) - 1
    elif extraction in {"pca", "truncated_svd"}:
        count = int(options.get("feature_components", 2))
    method = (selection or {}).get("method", "none")
    if method == "k_best":
        count = min(count, int(selection.get("k", count)))
    elif method == "percentile":
        count = min(count, int(math.ceil(count * int(selection.get("percentile", 20)) / 100)))
    elif method in {"select_from_model", "rfe"}:
        count = min(count, int(selection.get("max_features", 10)))
    return count


def _run_repeated_benchmark(config, X, y, target, task, features,
                            original_rows, evaluation_method, n_splits,
                            auc_aggregation, random_state, include_debug_details,
                            visualization_run_id, artifact_owner=None):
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
        minimum_training_samples = train_rows
        total_outer_splits = repeat_count
    else:
        if len(X) < n_splits:
            raise ValueError(f"Repeated K-Fold with {n_splits} folds requires at least {n_splits} rows; found {len(X)}.")
        if task == "classification":
            class_counts = y.value_counts(dropna=True)
            smallest = int(class_counts.min())
            if smallest < n_splits:
                limited = ", ".join(
                    f"{str(label)!r}: {int(count)}" for label, count in class_counts.items()
                    if count < n_splits
                )
                raise ValueError(
                    f"Repeated Stratified K-Fold with {n_splits} folds requires at least {n_splits} "
                    f"rows in every class; insufficient classes: {limited}. Maximum feasible folds are "
                    f"{smallest}. Reduce folds or review the target; repeated splits cannot create missing class examples."
                )
        child_method = "stratified_kfold" if task == "classification" else "kfold"
        test_size = None
        training_size = None
        minimum_training_samples = len(X) - int(math.ceil(len(X) / n_splits))
        total_outer_splits = n_splits * repeat_count

    metadata_by_id = {item["id"]: item for item in discover()["algorithms"]}
    repeated_plan = _configuration_plan(config, config.get("algorithms", []), metadata_by_id)
    repeated_ids, repeated_metadata, repeated_overrides = _workload_configuration(config, repeated_plan, metadata_by_id)
    repeated_selector_input_features = _estimated_transformed_feature_count(
        X,
        [column for column in X.columns if config.get("roles", {}).get(column) == "num"],
        [column for column in X.columns if config.get("roles", {}).get(column) == "cat"],
        config.get("preprocessing"), {"method": "none"},
    )
    fit_costs = model_fit_costs(
        repeated_ids, repeated_metadata,
        repeated_overrides, config.get("optimization"),
        config.get("feature_selection"),
        class_count=int(y.nunique()) if task == "classification" else 1,
        feature_count=repeated_selector_input_features,
    )
    repeated_optimization = validate_optimization(
        config.get("optimization"), repeated_ids,
        total_outer_splits, minimum_training_samples, fit_costs, task,
    )
    validate_scoring_target(repeated_optimization, y.to_numpy(), task)
    repeated_fit_units = estimated_total_model_fits(
        repeated_ids, total_outer_splits, repeated_optimization, fit_costs
    )
    repeated_test_sizes = ([test_rows] * repeat_count if evaluation_method == "repeated_random_split"
                           else [int(math.ceil(len(X) / n_splits))] * total_outer_splits)
    repeated_feature_count = _estimated_transformed_feature_count(
        X,
        [column for column in X.columns if config.get("roles", {}).get(column) == "num"],
        [column for column in X.columns if config.get("roles", {}).get(column) == "cat"],
        config.get("preprocessing"), config.get("feature_selection"),
    )
    validate_specialized_estimator_work(
        repeated_ids, repeated_overrides, len(X), repeated_feature_count,
        total_outer_splits, repeated_optimization,
        class_count=int(y.nunique()) if task == "classification" else 1,
        metadata_by_id=repeated_metadata,
    )
    validate_workload_confirmation(
        config, repeated_fit_units,
        require_confirmation=any(item["algorithm_id"] in {"gaussian_process_clf", "gaussian_process_reg"} for item in repeated_plan),
    )
    repeated_explainability = config.get("explainability")
    repeated_explainability = repeated_explainability if isinstance(repeated_explainability, dict) else {}
    repeated_explanation_work = estimated_permutation_work(
        [item["search_key"] for item in repeated_plan], repeated_test_sizes, repeated_feature_count,
        repeated_explainability.get("permutation_importance", False) is True,
        repeated_optimization,
    )
    repeated_preprocessing_work = estimated_preprocessing_work(
        [item["search_key"] for item in repeated_plan], total_outer_splits, len(X),
        repeated_optimization, config.get("preprocessing"),
        len([name for name in X.columns if config.get("roles", {}).get(name) == "num"]),
        len([name for name in X.columns if config.get("roles", {}).get(name) == "cat"]),
        [
            X[name].nunique(dropna=True) + int(
                X[name].isna().any() and (config.get("preprocessing") or {}).get("categorical_imputation") == "constant"
            )
            for name in X.columns if config.get("roles", {}).get(name) == "cat"
        ],
    )

    selected = X.copy()
    selected[target] = y
    child_config = dict(config)
    child_config.pop("workload_confirmation", None)
    child_config["max_rows"] = "All rows"
    child_config["evaluation_method"] = child_method
    child_config["auc_aggregation"] = auc_aggregation
    # Internal row indices are needed to reject accidental duplicate repeat splits.
    # These diagnostics are stripped from the response when the user disables them.
    child_config["debug_details"] = True
    child_config["_visualization_run_id"] = visualization_run_id
    child_config.pop("training_size", None)
    child_config.pop("repeats", None)

    repeat_results_by_algorithm = {item["instance_id"]: [] for item in repeated_plan}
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
            candidate = run_benchmark(
                selected, repeat_config, _workload_prevalidated=True,
                artifact_owner=artifact_owner,
            )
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
            instance_id = model.get("configuration_instance_id") or model["algorithm"]
            repeat_results_by_algorithm.setdefault(instance_id, []).append({
                "repeat": repeat_index + 1,
                "random_state": repeat_seed,
                "algorithm": model.get("algorithm", instance_id),
                "configuration_instance_id": instance_id,
                "configuration_label": model.get("configuration_label"),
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
    metric_names = ("accuracy", "precision", "recall", "f1_score", "auc", "mcc", "balanced_accuracy", "average_precision", "log_loss", "brier_score", "top_3_accuracy", "hamming_loss", "jaccard") if task == "classification" else ("r2", "rmse", "mae", "mse", "mape", "median_absolute_error", "max_error", "explained_variance", "mean_squared_log_error", "mean_absolute_percentage_error", "mean_pinball_loss")
    for instance_id, repeats in repeat_results_by_algorithm.items():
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
            output.append({"algorithm": first_failure.get("algorithm", instance_id),
                           "algorithm_id": first_failure.get("algorithm", instance_id),
                           "configuration_instance_id": instance_id,
                           "configuration_label": first_failure.get("configuration_label"),
                           "name": first_failure.get("name", instance_id),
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
        repeated_importance = {}
        for repeat_model in successes:
            for item in (repeat_model.get("explainability") or {}).get("features", []):
                repeated_importance.setdefault(item["feature"], []).append(float(item["mean_importance"]))
        output.append({
            "algorithm": success_model.get("algorithm", instance_id),
            "algorithm_id": success_model.get("algorithm", instance_id),
            "configuration_instance_id": instance_id,
            "configuration_label": success_model.get("configuration_label"),
            "name": success_model.get("name", instance_id),
            "origin": success_model.get("origin", "built-in"), "status": "success",
            "metrics": metrics, "metrics_std": stds, "details": details,
            "algorithm_configuration": success_model.get("algorithm_configuration"),
            "rank_score": means["f1_score"] if task == "classification" else means["r2"],
            "repeat_results": repeats, "successful_repeats": len(successes),
            "failed_repeats": len(failures), "requested_repeats": repeat_count,
            "training_time": float(sum(float(repeat.get("training_time", 0) or 0) for repeat in successes)),
            "prediction_time": float(sum(float(repeat.get("prediction_time", 0) or 0) for repeat in successes)),
            "fold_results": [],
            **({"explainability": {
                "method": "permutation_importance", "scoring": "accuracy" if task == "classification" else "r2",
                "folds_used": int(sum(bool(repeat.get("explainability", {}).get("features")) for repeat in successes)),
                "features": [
                    {"feature": feature, "mean_importance": float(np.mean(values))}
                    for feature, values in sorted(repeated_importance.items(),
                                                  key=lambda item: np.mean(item[1]), reverse=True)[:20]
                ],
            }} if repeated_importance else {}),
        })

    for model in output:
        if model.get("status") == "success":
            contexts = tree_visualization.contexts(
                visualization_run_id, model.get("configuration_instance_id") or model.get("algorithm"),
                owner=artifact_owner,
            )
            model["inspection_contexts"] = contexts
            model["inspection_available"] = bool(contexts)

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
        "selected_algorithms": config.get("algorithms", []),
        "configuration_instances": [{"instance_id": item["instance_id"], "algorithm_id": item["algorithm_id"], "label": item["label"]} for item in repeated_plan],
        "roles": config.get("roles", {}),
        "evaluation_method": evaluation_method, "auc_aggregation": auc_aggregation,
        "optimization": (
            {"method": config["optimization"].get("method"),
             "cv": config["optimization"].get("cv", 3),
             "scoring": config["optimization"].get("scoring") or ("accuracy" if task == "classification" else "r2"),
             "nested_cross_validation": evaluation_method == "repeated_kfold"}
            if isinstance(config.get("optimization"), dict) else None
        ),
        "estimated_fit_units": repeated_fit_units,
        "estimated_preprocessing_work_units": repeated_preprocessing_work,
        "estimated_explainability_prediction_evaluations": repeated_explanation_work,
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

    def class_distribution(values):
        counts = values.value_counts(dropna=True, sort=True)
        limit = 50
        return {
            "classes": [
                {"label": str(label), "count": int(count)}
                for label, count in counts.head(limit).items()
            ],
            "class_count": int(len(counts)),
            "rows": int(counts.sum()),
            "truncated": len(counts) > limit,
        }

    sampling = {
        "strategy": "all_rows",
        "requested_limit": row_limit,
        "available_rows": available_rows,
        "rows_used": sample_size,
    }
    if task == "classification":
        sampling["class_distribution_before"] = class_distribution(data[target])
    if sample_size == available_rows:
        if task == "classification":
            sampling["class_distribution_after"] = sampling["class_distribution_before"]
        return data, sampling

    rng = np.random.default_rng(random_state)
    if task == "regression":
        positions = rng.choice(available_rows, size=sample_size, replace=False)
        strategy = "random"
    else:
        grouped_positions = data.groupby(target, sort=False, dropna=True).indices
        class_labels = list(grouped_positions)
        class_positions = [grouped_positions[label] for label in class_labels]
        class_counts = np.asarray([len(indices) for indices in class_positions], dtype=int)
        class_count = len(class_positions)
        if evaluation_method in {"stratified_kfold", "repeated_kfold"}:
            min_per_class = n_splits
        else:
            min_per_class = 2

        if np.any(class_counts < min_per_class):
            insufficient = [
                f"{str(label)!r}: {int(count)}"
                for label, count in zip(class_labels, class_counts)
                if count < min_per_class
            ]
            detail = ", ".join(insufficient[:20])
            if evaluation_method in {"stratified_kfold", "repeated_kfold"}:
                raise ValueError(
                    f"Stratified {n_splits}-Fold requires at least {n_splits} rows in every class; "
                    f"this is impossible on the original rows because these classes have fewer than "
                    f"{n_splits} rows ({detail}). Smallest class has {int(class_counts.min())} rows; "
                    f"Maximum feasible stratified folds from this target are {int(class_counts.min())}. "
                    "A smaller Row Limit cannot fix "
                    "genuinely rare classes; use a valid holdout, fewer folds, or review the target labels."
                )
            raise ValueError(
                f"Classification sampling requires at least {min_per_class} rows in every class; "
                f"the original target has insufficient classes ({detail}). Increase available labeled "
                "examples or review the selected target; sampling will not duplicate or remove classes."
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
    if task == "classification":
        sampling["class_distribution_after"] = class_distribution(selected_data[target])
    return selected_data, sampling


def _configuration_plan(config, algorithms, discovered_algorithms):
    """Keep legacy selections intact and add bounded, independently configured instances."""
    params_by_algorithm = config.get("algorithm_params") or {}
    if not isinstance(params_by_algorithm, dict):
        raise ValueError("algorithm_params must map registry IDs to parameter objects.")
    primary = config.get("primary_algorithms", algorithms)
    if not isinstance(primary, list) or any(not isinstance(key, str) or key not in algorithms for key in primary):
        raise ValueError("primary_algorithms must contain only selected algorithm IDs.")
    plan = [{
        "instance_id": algorithm_id, "algorithm_id": algorithm_id, "label": None,
        "parameters": params_by_algorithm.get(algorithm_id, {}),
        "search_key": algorithm_id, "additional": False,
    } for algorithm_id in dict.fromkeys(primary)]
    extras = config.get("algorithm_instances", [])
    if not isinstance(extras, list) or len(extras) > 32:
        raise ValueError("algorithm_instances must be a list of at most 32 additional configurations.")
    seen = set()
    for entry in extras:
        if not isinstance(entry, dict):
            raise ValueError("Each algorithm instance must be an object.")
        instance_id, algorithm_id = entry.get("instance_id"), entry.get("algorithm_id")
        if not isinstance(instance_id, str) or not (instance_id.startswith("cfg_") and 8 <= len(instance_id) <= 68):
            raise ValueError("Each additional configuration needs a stable cfg_ instance_id.")
        if instance_id in seen or any(instance_id == item["instance_id"] for item in plan):
            raise ValueError("Algorithm configuration instance IDs must be unique.")
        seen.add(instance_id)
        if not isinstance(algorithm_id, str) or algorithm_id not in algorithms or algorithm_id not in discovered_algorithms:
            raise ValueError("An additional configuration must reference a selected supervised algorithm ID.")
        parameters = entry.get("parameters", {})
        if not isinstance(parameters, dict):
            raise ValueError(f"Parameters for {algorithm_id} configuration {instance_id} must be an object.")
        label = entry.get("label")
        if label is not None and (not isinstance(label, str) or len(label.strip()) > 80):
            raise ValueError("Configuration labels must be text of at most 80 characters.")
        plan.append({
            "instance_id": instance_id, "algorithm_id": algorithm_id,
            "label": label.strip() if isinstance(label, str) and label.strip() else None,
            "parameters": parameters, "search_key": instance_id, "additional": True,
        })
    if not plan:
        raise ValueError("Select at least one algorithm configuration.")
    return plan


def _workload_configuration(config, plan, catalog):
    ids = [item["instance_id"] for item in plan]
    metadata = dict(catalog)
    overrides = dict(config.get("algorithm_params") or {})
    for item in plan:
        if item["additional"]:
            metadata[item["instance_id"]] = catalog[item["algorithm_id"]]
            overrides[item["instance_id"]] = item["parameters"]
    return ids, metadata, overrides


def run_benchmark(frame, config, external_test_frame=None, _workload_prevalidated=False, artifact_owner=None):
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
    execution_plan = _configuration_plan(config, algorithms, discovered_algorithms)
    svm_ids = {"svm", "nu_svc", "svr", "nu_svr"}
    search_spaces = (config.get("optimization") or {}).get("parameter_spaces", {}) if isinstance(config.get("optimization") or {}, dict) else {}
    def precomputed_search_only(item):
        space = search_spaces.get(item["search_key"], {}) if isinstance(search_spaces, dict) else {}
        values = space.get("kernel") if isinstance(space, dict) else None
        return isinstance(values, list) and values == ["precomputed"]
    def precomputed_search_includes(item):
        space = search_spaces.get(item["search_key"], {}) if isinstance(search_spaces, dict) else {}
        values = space.get("kernel") if isinstance(space, dict) else None
        return isinstance(values, list) and "precomputed" in values
    precomputed_requested = any(
        item["algorithm_id"] in svm_ids and (
            item["parameters"].get("kernel") == "precomputed" or precomputed_search_includes(item)
        )
        for item in execution_plan
    )
    workload_ids = [item["instance_id"] for item in execution_plan]
    target_roles = ("target", "target_clf") if task == "classification" else ("target", "target_reg")
    all_target_columns = [column for column in frame.columns if roles.get(column) in ("target", "target_clf", "target_reg")]
    targets = [column for column in frame.columns if roles.get(column) in target_roles]
    if len(all_target_columns) != 1 or len(targets) != 1:
        raise ValueError("Assign exactly one target column for the selected task, and remove any other target role.")
    target = targets[0]
    group_columns = [column for column, role in roles.items() if role == "group"]
    time_columns = [column for column, role in roles.items() if role == "time"]
    split_columns = [column for column, role in roles.items() if role == "split"]
    numeric = [c for c in frame.columns if roles.get(c) == "num" and c != target]
    categorical = [c for c in frame.columns if roles.get(c) == "cat" and c != target]
    kernel_id_columns = [c for c in frame.columns if roles.get(c) == "kernel_id"]
    kernel_columns = [c for c in frame.columns if roles.get(c) == "kernel"]
    kernel_sample_ids = None
    features = numeric + categorical
    if not features and not precomputed_requested:
        raise ValueError("Assign at least one feature column as num or cat.")
    if precomputed_requested:
        if any(
            item["algorithm_id"] not in svm_ids or (
                item["parameters"].get("kernel") != "precomputed" and not precomputed_search_only(item)
            ) or (
                isinstance(search_spaces, dict)
                and isinstance(search_spaces.get(item["search_key"]), dict)
                and "kernel" in search_spaces[item["search_key"]]
                and search_spaces[item["search_key"]]["kernel"] != ["precomputed"]
            )
            for item in execution_plan
        ):
            raise ValueError("Precomputed kernel input requires every selected configuration and every searched kernel candidate to use only kernel=precomputed.")
        if features:
            raise ValueError("Precomputed kernel input cannot include ordinary num/cat features. Assign only Kernel sample ID, Kernel value, and target roles.")
        if config.get("evaluation_method") == "external_test":
            raise ValueError("External Test is not available for precomputed kernels; use the documented cross-validation or holdout input contract.")
        if config.get("max_rows") not in (None, "All rows", ""):
            raise ValueError("Row sampling is unavailable for precomputed kernels because it would break matrix identity and ordering.")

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
    if evaluation_method not in SUPPORTED_EVALUATION_METHODS:
        raise ValueError("Unsupported evaluation method.")
    if evaluation_method == "stratified_kfold" and task != "classification":
        raise ValueError("Stratified K-Fold is available for classification. Choose K-Fold for regression.")
    auc_aggregation = config.get("auc_aggregation", "pooled_oof")
    if auc_aggregation not in {"pooled_oof", "mean_valid_folds"}:
        raise ValueError("AUC aggregation must be pooled_oof or mean_valid_folds.")
    raw_n_splits = config.get("n_splits", config.get("folds", 5))
    fold_count_methods = {
        "kfold", "stratified_kfold", "repeated_kfold", "group_kfold",
        "stratified_group_kfold", "time_series_split",
    }
    if evaluation_method in fold_count_methods:
        try:
            n_splits = int(raw_n_splits)
        except (TypeError, ValueError):
            raise ValueError("Number of folds must be an integer from 2 to 20.")
        if isinstance(raw_n_splits, bool) or str(raw_n_splits).strip() != str(n_splits) or not 2 <= n_splits <= 20:
            raise ValueError("Number of folds must be an integer from 2 to 20.")
    elif evaluation_method in {"repeated_random_split", "shuffle_split", "stratified_shuffle_split", "group_shuffle_split"} and "repeats" not in config:
        # Older saved configurations used n_splits as the repeat-count field for these splitters.
        try:
            n_splits = int(raw_n_splits)
        except (TypeError, ValueError):
            raise ValueError("Legacy split repeat count must be an integer from 2 to 100.")
        if isinstance(raw_n_splits, bool) or str(raw_n_splits).strip() != str(n_splits) or not 2 <= n_splits <= 100:
            raise ValueError("Legacy split repeat count must be an integer from 2 to 100.")
    else:
        # Fold count is irrelevant to single holdout, predefined, and leave-p-out methods.
        n_splits = 5
    include_debug_details = config.get("debug_details", False) is True
    random_state = read_random_state(config)
    raw_p_out = config.get("p_out", 1)
    if isinstance(raw_p_out, bool) or not isinstance(raw_p_out, int) or raw_p_out < 1:
        raise ValueError("Leave-P-Out p_out must be a positive integer.")

    required_role = {
        "group_kfold": (group_columns, "group"),
        "stratified_group_kfold": (group_columns, "group"),
        "group_shuffle_split": (group_columns, "group"),
        "leave_one_group_out": (group_columns, "group"),
        "leave_p_groups_out": (group_columns, "group"),
        "time_series_split": (time_columns, "time"),
        "predefined_split": (split_columns, "split"),
    }.get(evaluation_method)
    if required_role and len(required_role[0]) != 1:
        raise ValueError(f"{evaluation_method} requires exactly one column with the '{required_role[1]}' role.")
    if evaluation_method in {"group_kfold", "stratified_group_kfold", "group_shuffle_split", "leave_one_group_out", "leave_p_groups_out", "time_series_split", "predefined_split"} and row_limit is not None:
        raise ValueError("Row limits are disabled for group, time-series, and predefined split methods; use all rows to preserve split semantics.")
    if evaluation_method == "external_test" and external_test_frame is None:
        raise ValueError("External Test evaluation requires a separate test dataset.")
    if evaluation_method != "external_test" and external_test_frame is not None:
        raise ValueError("A separate test dataset can only be supplied with External Test evaluation.")
    auxiliary_columns = []
    if required_role:
        auxiliary_columns.append(required_role[0][0])
    data_columns = list(dict.fromkeys(features + kernel_id_columns + kernel_columns + [target] + auxiliary_columns))
    raw_target = frame[target]
    valid_target = raw_target.notna()
    converted_target = None
    if task == "regression":
        converted_target = pd.to_numeric(raw_target, errors="coerce")
        valid_target = converted_target.notna() & np.isfinite(converted_target.to_numpy(dtype=float, na_value=np.nan))
    valid_rows = valid_target.copy()
    for auxiliary_column in auxiliary_columns:
        valid_rows &= frame[auxiliary_column].notna()
    data = frame[data_columns].loc[valid_rows].copy()
    if task == "regression" and not data.empty:
        data[target] = converted_target.loc[valid_rows]
    if evaluation_method == "time_series_split":
        try:
            data = data.sort_values(time_columns[0], kind="stable")
        except (TypeError, ValueError) as exc:
            raise ValueError("Time-series role values must have a consistent sortable order.") from exc
    original_rows = int(len(data))
    if data.empty:
        if not bool(valid_target.any()):
            if task == "regression":
                missing_count = int(raw_target.isna().sum())
                invalid_count = int(len(raw_target) - missing_count)
                raise ValueError(
                    f"Regression target '{target}' has no finite numeric values in the selected dataset "
                    f"({len(raw_target)} rows; {missing_count} missing and {invalid_count} nonnumeric or non-finite). "
                    "Verify the selected dataset and target column, or correct the target values."
                )
            raise ValueError(
                f"Classification target '{target}' has no non-missing labels in the selected dataset "
                f"({len(raw_target)} rows). Verify the selected dataset and target column, or restore valid labels."
            )
        if auxiliary_columns and not bool(valid_rows.any()):
            raise ValueError(
                f"No rows have both a valid target and non-missing values in the required split column(s) "
                f"{', '.join(auxiliary_columns)}. Review those role assignments and values."
            )
        raise ValueError("No rows have a valid target value. Verify the selected dataset and target column, then try again.")
    if precomputed_requested:
        if len(data) != len(frame) or data[target].isna().any():
            raise ValueError("Precomputed kernel training requires a valid target for every matrix row; remove rows with missing targets before fitting.")
        kernel_sample_ids, ordered_kernel_columns, full_kernel_matrix = validate_kernel_frame(data, roles)
        features = ordered_kernel_columns
        X = pd.DataFrame(index=data.index)
    else:
        full_kernel_matrix = None
    if task == "classification":
        target_classes = int(data[target].nunique(dropna=True))
        unique_ratio = target_classes / len(data)
        is_numeric_target = pd.api.types.is_numeric_dtype(data[target].dtype)
        if target_classes > MAX_CLASSIFICATION_TARGET_CLASSES:
            raise ValueError(
                f"Classification target '{target}' has {target_classes:,} distinct classes, above the "
                f"{MAX_CLASSIFICATION_TARGET_CLASSES:,}-class limit. This often indicates a row ID or "
                "continuous target; select a categorical class column, or switch to Regression when the values are continuous."
            )
    data, sampling = _sample_benchmark_rows(
        data, target, task, row_limit, random_state, evaluation_method, n_splits
    )
    if not precomputed_requested:
        X, y = data[features], data[target]
    else:
        y = data[target]

    if len(y) < 4:
        raise ValueError(f"At least 4 valid target rows are required; found {len(y)}. Add valid rows or choose another target.")
    if task == "classification" and y.nunique() < 2:
        raise ValueError("Classification requires at least two target classes. Choose a target column with multiple classes.")

    train_y = y.copy()
    train_row_count = len(X)
    train_source_row_indices = np.asarray(X.index, dtype=int)
    external_test_positions = None
    external_source_row_indices = None
    external_rows = 0
    if evaluation_method == "external_test":
        missing_columns = sorted(set(features + [target]) - set(external_test_frame.columns))
        if missing_columns:
            raise ValueError("External test dataset is missing required columns: " + ", ".join(missing_columns))
        external_data = external_test_frame[features + [target]].dropna(subset=[target]).copy()
        if task == "regression":
            external_target = pd.to_numeric(external_data[target], errors="coerce")
            valid_target = external_target.notna() & np.isfinite(external_target.to_numpy(dtype=float))
            external_data = external_data.loc[valid_target].copy()
            external_data[target] = external_target.loc[valid_target]
        if external_data.empty:
            raise ValueError("External test dataset has no rows with valid target values.")
        if task == "classification" and not set(pd.unique(external_data[target])) <= set(pd.unique(train_y)):
            raise ValueError("External test target contains classes absent from the training dataset.")
        external_rows = len(external_data)
        external_source_row_indices = np.arange(external_rows, dtype=int)
        external_test_positions = np.arange(train_row_count, train_row_count + external_rows, dtype=int)
        X = pd.concat([X.reset_index(drop=True), external_data[features].reset_index(drop=True)], ignore_index=True)
        y = pd.concat([y.reset_index(drop=True), external_data[target].reset_index(drop=True)], ignore_index=True)

    source_row_indices = np.concatenate([
        train_source_row_indices,
        external_source_row_indices if external_source_row_indices is not None else np.asarray([], dtype=int),
    ]) if external_source_row_indices is not None else train_source_row_indices

    if task == "classification":
        sampled_counts = train_y.value_counts()
        if len(sampled_counts) < 2:
            raise ValueError("Classification requires at least two target classes in the selected rows. Increase the Row Limit or choose All Rows.")
        if sampled_counts.min() < 2:
            insufficient = ", ".join(
                f"{str(label)!r}: {int(count)}" for label, count in sampled_counts.items()
                if count < 2
            )
            original_counts = {
                item["label"]: item["count"]
                for item in sampling.get("class_distribution_before", {}).get("classes", [])
            }
            original_rare = [
                f"{str(label)!r}: {int(original_counts.get(str(label), 0))}"
                for label in sampled_counts.index if int(original_counts.get(str(label), 0)) < 2
            ]
            reason = (
                "These are genuinely rare classes in the original dataset"
                if original_rare else
                "The selected rows do not preserve enough examples from the original class distribution"
            )
            raise ValueError(
                f"Each classification class needs at least 2 rows in the selected rows; insufficient classes: {insufficient}. "
                f"{reason}. Increase the Row Limit or choose All Rows when sampling caused the shortage; "
                "otherwise add labeled examples, choose a valid evaluation method, or review the target."
            )

    metric_average = config.get("metric_average", "weighted")
    preprocessing_options = config.get("preprocessing") or {}
    if not isinstance(preprocessing_options, dict):
        raise ValueError("preprocessing must be an object.")
    feature_selection_config = config.get("feature_selection") or {"method": "none"}
    selector_template = make_feature_selector(
        feature_selection_config, task, read_random_state(config)
    )
    explainability = config.get("explainability") or {}
    if not isinstance(explainability, dict):
        raise ValueError("explainability must be an object.")
    unsupported_explainability = set(explainability) - {"permutation_importance"}
    if unsupported_explainability:
        raise ValueError("Unsupported explainability option(s): " + ", ".join(sorted(unsupported_explainability)) + ".")
    explain_permutation = explainability.get("permutation_importance", False)
    if not isinstance(explain_permutation, bool):
        raise ValueError("explainability.permutation_importance must be a boolean.")
    if precomputed_requested:
        validate_precomputed_preprocessing(preprocessing_options, feature_selection_config, explain_permutation)
    # Validate task-independent preprocessing values before launching any model.
    if not precomputed_requested:
        make_preprocessor(
            numeric, categorical, True, "standard", preprocessing_options,
            random_state=random_state, evaluation_method=evaluation_method, task=task,
        )
    if task == "classification":
        if metric_average not in {"binary", "micro", "macro", "weighted"}:
            raise ValueError("Classification metric_average must be binary, micro, macro, or weighted.")
        metric_classes = pd.unique(y).tolist()
        if metric_average == "binary" and len(metric_classes) != 2:
            raise ValueError("Binary metric averaging is available only for two-class classification.")
        configured_positive = config.get("positive_class")
        if configured_positive is None:
            positive_label = _default_positive_label(y)
        else:
            matches = [value for value in metric_classes if value == configured_positive or str(value) == str(configured_positive)]
            if len(matches) != 1:
                raise ValueError("positive_class must match exactly one label in the classification target.")
            if len(metric_classes) != 2:
                raise ValueError("positive_class selection currently applies to binary classification only.")
            positive_label = matches[0]
    else:
        metric_average = None
        positive_label = None

    if evaluation_method in {"repeated_random_split", "repeated_kfold"}:
        result = _run_repeated_benchmark(
            config, X, y, target, task, features, original_rows,
            evaluation_method, n_splits, auc_aggregation, random_state,
            include_debug_details, visualization_run_id, artifact_owner
        )
        result["sampling"] = sampling
        return result

    if evaluation_method == "external_test":
        splits = [(np.arange(train_row_count, dtype=int), external_test_positions)]
        test_size = None
    elif "_split_override" in config:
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
    elif evaluation_method == "group_kfold":
        groups = data[group_columns[0]].to_numpy()
        if pd.Series(groups).nunique() < n_splits:
            raise ValueError("Group K-Fold requires at least as many distinct groups as folds.")
        splits = list(GroupKFold(n_splits=n_splits).split(X, y, groups))
        test_size = None
    elif evaluation_method == "stratified_group_kfold":
        groups = data[group_columns[0]].to_numpy()
        if pd.Series(groups).nunique() < n_splits:
            raise ValueError("Stratified Group K-Fold requires at least as many distinct groups as folds.")
        if task == "classification" and int(y.value_counts().min()) < n_splits:
            counts = y.value_counts()
            insufficient = ", ".join(f"{label!r}: {int(count)}" for label, count in counts.items() if count < n_splits)
            raise ValueError(
                f"Stratified Group {n_splits}-Fold requires at least {n_splits} rows in every class; "
                f"insufficient classes: {insufficient}. Reduce folds or review class representation across groups."
            )
        try:
            splits = list(StratifiedGroupKFold(
                n_splits=n_splits, shuffle=True, random_state=random_state
            ).split(X, y, groups))
        except ValueError as exc:
            raise ValueError(f"Unable to create stratified group folds: {exc}") from exc
        test_size = None
    elif evaluation_method == "group_shuffle_split":
        groups = data[group_columns[0]].to_numpy()
        repeats_raw = config.get("repeats", n_splits)
        test_size = float(config.get("test_size", 0.2))
        if isinstance(repeats_raw, bool) or not isinstance(repeats_raw, int) or not 2 <= repeats_raw <= 100:
            raise ValueError("Group Shuffle Split repeats must be an integer from 2 to 100.")
        if not 0.1 <= test_size <= 0.5:
            raise ValueError("Group Shuffle Split test_size must be between 0.1 and 0.5.")
        if pd.Series(groups).nunique() < 2:
            raise ValueError("Group Shuffle Split requires at least 2 distinct groups.")
        splits = list(GroupShuffleSplit(
            n_splits=repeats_raw, test_size=test_size, random_state=random_state
        ).split(X, y, groups))
    elif evaluation_method in {"leave_one_group_out", "leave_p_groups_out"}:
        groups = data[group_columns[0]].to_numpy()
        group_count = pd.Series(groups).nunique()
        if group_count > 200:
            raise ValueError("Leave-Group-Out splitters are limited to 200 distinct groups.")
        if evaluation_method == "leave_one_group_out":
            splits = list(LeaveOneGroupOut().split(X, y, groups))
        else:
            raw_group_p = config.get("group_p_out", 1)
            if isinstance(raw_group_p, bool) or not isinstance(raw_group_p, int) or raw_group_p < 1 or raw_group_p >= group_count:
                raise ValueError("group_p_out must be a positive integer smaller than the number of groups.")
            group_split_count = math.comb(group_count, raw_group_p)
            if group_split_count > 200:
                raise ValueError(f"Leave-P-Groups-Out would create {group_split_count} splits; the runtime limit is 200.")
            splits = list(LeavePGroupsOut(n_groups=raw_group_p).split(X, y, groups))
        test_size = None
    elif evaluation_method == "stratified_shuffle_split":
        test_size = float(config.get("test_size", 0.2))
        if not 0.1 <= test_size <= 0.5:
            raise ValueError("Stratified Shuffle Split test_size must be between 0.1 and 0.5.")
        repeats_raw = config.get("repeats", n_splits)
        if isinstance(repeats_raw, bool) or not isinstance(repeats_raw, int) or not 2 <= repeats_raw <= 100:
            raise ValueError("Stratified Shuffle Split repeats must be an integer from 2 to 100.")
        if task != "classification":
            raise ValueError("Stratified Shuffle Split is available only for classification.")
        test_rows = int(np.ceil(len(X) * test_size))
        train_rows = len(X) - test_rows
        if y.value_counts().min() < 2 or min(test_rows, train_rows) < y.nunique():
            raise ValueError("Stratified Shuffle Split needs at least two rows per class and room for every class in train and test.")
        splits = list(StratifiedShuffleSplit(
            n_splits=repeats_raw, test_size=test_size, random_state=random_state
        ).split(X, y))
    elif evaluation_method == "shuffle_split":
        test_size = float(config.get("test_size", 0.2))
        if not 0.1 <= test_size <= 0.5:
            raise ValueError("Shuffle Split test_size must be between 0.1 and 0.5.")
        repeats_raw = config.get("repeats", n_splits)
        if isinstance(repeats_raw, bool) or not isinstance(repeats_raw, int) or not 2 <= repeats_raw <= 100:
            raise ValueError("Shuffle Split repeats must be an integer from 2 to 100.")
        splits = list(ShuffleSplit(
            n_splits=repeats_raw, test_size=test_size, random_state=random_state
        ).split(X))
    elif evaluation_method == "time_series_split":
        if len(X) <= n_splits:
            raise ValueError("Time Series Split requires more rows than folds.")
        raw_gap = config.get("time_gap", 0)
        raw_test_size = config.get("time_test_size")
        if isinstance(raw_gap, bool) or not isinstance(raw_gap, int) or raw_gap < 0:
            raise ValueError("Time-series gap must be a non-negative integer.")
        if raw_test_size is not None and (
            isinstance(raw_test_size, bool) or not isinstance(raw_test_size, int) or raw_test_size < 1
        ):
            raise ValueError("Time-series test_size must be a positive integer when provided.")
        try:
            splits = list(TimeSeriesSplit(
                n_splits=n_splits, gap=raw_gap, test_size=raw_test_size
            ).split(X))
        except ValueError as exc:
            raise ValueError(f"Unable to create time-series folds: {exc}") from exc
        test_size = None
    elif evaluation_method == "leave_one_out":
        if len(X) > 500:
            raise ValueError("Leave-One-Out is limited to 500 rows to bound runtime.")
        splits = list(LeaveOneOut().split(X))
        test_size = None
    elif evaluation_method == "leave_p_out":
        if raw_p_out >= len(X):
            raise ValueError("Leave-P-Out p_out must be smaller than the row count.")
        split_count = math.comb(len(X), raw_p_out)
        if split_count > 200:
            raise ValueError(f"Leave-P-Out would create {split_count} splits; the runtime limit is 200.")
        splits = list(LeavePOut(p=raw_p_out).split(X))
        test_size = None
    elif evaluation_method == "predefined_split":
        fold_values = pd.to_numeric(data[split_columns[0]], errors="coerce")
        if fold_values.isna().any() or not np.equal(fold_values, np.floor(fold_values)).all() or (fold_values < -1).any():
            raise ValueError("Predefined split values must be integer fold IDs >= 0 or -1 for training-only rows.")
        unique_folds = sorted(value for value in fold_values.unique().tolist() if value >= 0)
        if len(unique_folds) < 2:
            raise ValueError("Predefined Split requires at least two distinct non-negative test fold IDs.")
        splits = list(PredefinedSplit(test_fold=fold_values.astype(int).to_numpy()).split())
        test_size = None
    else:
        if len(X) < n_splits:
            raise ValueError(f"K-Fold with {n_splits} folds requires at least {n_splits} rows; found {len(X)}.")
        if evaluation_method == "stratified_kfold":
            counts = y.value_counts()
            if counts.min() < n_splits:
                insufficient = ", ".join(
                    f"{str(label)!r}: {int(count)}" for label, count in counts.items()
                    if count < n_splits
                )
                raise ValueError(
                    f"Stratified {n_splits}-Fold requires at least {n_splits} rows in every class; "
                    f"insufficient classes: {insufficient}. Maximum feasible stratified folds are "
                    f"{int(counts.min())}. smallest class has {int(counts.min())} rows. "
                    "Reduce folds or review the target labels."
                )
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
    minimum_training_class_count = (
        min(int(y.iloc[train_idx].value_counts().min()) for train_idx, _ in splits)
        if task == "classification" else None
    )
    if preprocessing_options.get("encoding", "onehot") == "target" and categorical:
        target_encoder_cv = int(preprocessing_options.get("target_encoder_cv", 5))
        if task == "classification":
            smallest_target_group = min(
                int(y.iloc[train_idx].value_counts().min()) for train_idx, _ in splits
            )
            target_encoder_constraint = "smallest class count in any training fold"
        else:
            smallest_target_group = minimum_training_samples
            target_encoder_constraint = "smallest training fold size"
        if target_encoder_cv > smallest_target_group:
            raise ValueError(
                f"preprocessing.target_encoder_cv cannot exceed the {target_encoder_constraint}."
            )
    selector_input_feature_count = len(kernel_sample_ids) if precomputed_requested else _estimated_transformed_feature_count(
        X, numeric, categorical, preprocessing_options, {"method": "none"},
    )
    fit_metadata = dict(discovered_algorithms)
    fit_overrides = dict(config.get("algorithm_params") or {})
    for instance in execution_plan:
        if instance["additional"]:
            fit_metadata[instance["instance_id"]] = discovered_algorithms[instance["algorithm_id"]]
            fit_overrides[instance["instance_id"]] = instance["parameters"]
    fit_costs = model_fit_costs(
        workload_ids, fit_metadata, fit_overrides,
        config.get("optimization"), feature_selection_config,
        class_count=int(y.nunique()) if task == "classification" else 1,
        feature_count=selector_input_feature_count,
    )
    optimization = validate_optimization(
        config.get("optimization"), workload_ids, len(splits), minimum_training_samples,
        fit_costs, task,
    )
    validate_scoring_target(optimization, y.to_numpy(), task)
    estimated_fit_units = estimated_total_model_fits(
        workload_ids, len(splits), optimization, fit_costs
    )
    estimated_feature_count = _estimated_transformed_feature_count(
        X, numeric, categorical, preprocessing_options, feature_selection_config,
    )
    validate_specialized_estimator_work(
        workload_ids, fit_overrides, len(X), estimated_feature_count, len(splits), optimization,
        class_count=int(y.nunique()) if task == "classification" else 1,
        metadata_by_id=fit_metadata,
    )
    validate_workload_confirmation(
        config, estimated_fit_units, parent_confirmed=_workload_prevalidated,
        require_confirmation=precomputed_requested or any(item["algorithm_id"] in {"gaussian_process_clf", "gaussian_process_reg"} for item in execution_plan),
    )
    estimated_preprocessing_work_units = estimated_preprocessing_work(
        [item["search_key"] for item in execution_plan], len(splits), len(X), optimization, preprocessing_options,
        len(numeric), len(categorical),
        [
            X[column].nunique(dropna=True) + int(
                X[column].isna().any() and preprocessing_options.get("categorical_imputation") == "constant"
            )
            for column in categorical
        ],
    )
    estimated_explainability_prediction_evaluations = estimated_permutation_work(
        [item["search_key"] for item in execution_plan], [len(test_idx) for _, test_idx in splits], estimated_feature_count,
        explain_permutation, optimization,
    )
    groups_for_search = (
        data[group_columns[0]].to_numpy()
        if group_columns and group_columns[0] in data.columns else None
    )
    validate_inner_cv_splits(
        optimization, splits, y.to_numpy(), task, evaluation_method,
        groups_for_search, config.get("time_gap", 0), random_state,
    )
    if optimization and optimization.get("scoring") is None:
        optimization["scoring"] = "accuracy" if task == "classification" else "r2"
    output = []
    for algorithm_index, instance in enumerate(execution_plan, 1):
        name = instance["algorithm_id"]
        instance_id = instance["instance_id"]
        instance_number = sum(1 for previous in execution_plan[:algorithm_index] if previous["algorithm_id"] == name)
        base_label = discovered_algorithms.get(name, {}).get("name", name)
        display_label = instance["label"] or (f"{base_label} · Configuration {instance_number + 1}" if instance["additional"] else base_label)
        _job_progress(f"Preparing {display_label}", algorithm_index - 1, len(execution_plan))
        algorithm_info = discovered_algorithms.get(name)
        algorithm_origin = algorithm_info["origin"] if algorithm_info else "unknown"
        display_name = algorithm_info["name"] if algorithm_info else name
        validation_metadata = algorithm_info or {
            "id": name, "name": display_name, "default_parameters": {},
        }
        model_configuration = None
        try:
            overrides = instance["parameters"]
            parameters = validate_algorithm_parameters(
                algorithm_info or {"id": name, "name": display_name, "default_parameters": {}},
                overrides,
                {
                    "training_samples": minimum_training_samples,
                    "samples": len(X),
                    "features": len(features),
                    "classes_minus_one": max(1, int(pd.Series(y).nunique()) - 1) if task == "classification" else None,
                    "classes_count": int(pd.Series(y).nunique()) if task == "classification" else None,
                    "minimum_class_count": minimum_training_class_count,
                },
            )
            validate_target_parameter_constraints(
                validation_metadata, parameters, y if task == "regression" else None,
            )
            if name in built_in_ids:
                if algorithm_info.get("preprocessing_mode") == "stacking":
                    _, module = load_algorithm(name)
                    estimator, scale = module.create_model_with_context(
                        parameters, numeric, categorical, preprocessing_options
                    )
                elif task == "classification":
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
            if selector_template is not None and (
                getattr(estimator, "input_mode", None) == "categorical_frame"
                or (algorithm_info or {}).get("preprocessing_mode") == "stacking"
            ):
                raise ValueError("Feature selection requires MLBench-managed preprocessing and is not available for this estimator.")
            if (algorithm_info or {}).get("preprocessing_mode") == "stacking" and evaluation_method == "time_series_split":
                raise ValueError("Stacking is unavailable with TimeSeriesSplit because its internal out-of-fold training requires every training row to receive an inner prediction.")
            search_grid = None
            search_key = instance["search_key"]
            if optimization and search_key in optimization["parameter_spaces"]:
                search_grid = optimization["parameter_spaces"][search_key]
                search_grid = _normalize_estimator_search_grid(
                    name, search_grid, algorithm_info,
                    {"training_samples": minimum_training_samples, "samples": len(X), "features": estimated_feature_count,
                     "classes_minus_one": max(1, int(pd.Series(y).nunique()) - 1) if task == "classification" else None,
                     "classes_count": int(pd.Series(y).nunique()) if task == "classification" else None},
                )
                validate_parameter_grid(
                    algorithm_info, search_grid,
                    {"training_samples": minimum_training_samples, "samples": len(X), "features": estimated_feature_count,
                     "classes_minus_one": max(1, int(pd.Series(y).nunique()) - 1) if task == "classification" else None,
                     "classes_count": int(pd.Series(y).nunique()) if task == "classification" else None},
                    target=y if task == "regression" else None,
                )
                available_parameters = estimator.get_params(deep=True)
                unsupported = sorted(set(search_grid) - set(available_parameters))
                if unsupported:
                    raise ValueError(
                        f"Optimization parameters for {name} are unsupported by the estimator: "
                        + ", ".join(unsupported)
                    )
                _validate_search_scorer_response(
                    optimization.get("scoring"), estimator, search_grid, name,
                )
                estimated_candidates = candidate_count(
                    optimization["method"], search_grid, optimization["n_iter"]
                )
                if estimated_candidates > 100:
                    raise ValueError("Optimization search spaces are limited to 100 candidates per algorithm.")
            display_name = getattr(estimator, "display_name", display_name)
            labels = sorted(pd.unique(y).tolist(), key=str) if task == "classification" else []
            predicted_oof = np.empty(len(y), dtype=object if task == "classification" else float)
            predicted_oof[:] = None
            probability_oof = np.full((len(y), len(labels)), np.nan, dtype=float) if task == "classification" else None
            decision_oof = None
            aggregate_repeated_tests = evaluation_method in {"leave_p_out", "leave_p_groups_out", "shuffle_split", "stratified_shuffle_split", "group_shuffle_split"}
            lpo_predictions = [[] for _ in range(len(y))] if aggregate_repeated_tests else None
            lpo_probabilities = [[] for _ in range(len(y))] if aggregate_repeated_tests and task == "classification" else None
            lpo_decisions = [[] for _ in range(len(y))] if aggregate_repeated_tests and task == "classification" else None
            training_time = 0.0
            prediction_time = 0.0
            evaluated = np.zeros(len(y), dtype=np.int8)
            fold_results = []
            estimator_parallelism = None
            importance_by_name = {}
            native_importance_by_name = {}
            coefficients_by_output = {}
            importance_unavailable_reason = None
            for fold_number, (train_idx, test_idx) in enumerate(splits, 1):
                _job_progress(f"{name}: evaluation fold {fold_number}/{len(splits)}", fold_number - 1, len(splits))
                X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
                fold_estimator = clone(estimator)
                if estimator_parallelism is None:
                    estimator_parallelism = bound_estimator_jobs(fold_estimator)
                else:
                    bound_estimator_jobs(fold_estimator)
                fold_selector = clone(selector_template) if selector_template is not None else None
                if (algorithm_info or {}).get("preprocessing_mode") == "stacking" and evaluation_method in {"group_kfold", "stratified_group_kfold", "group_shuffle_split", "leave_one_group_out", "leave_p_groups_out"}:
                    train_groups = data[group_columns[0]].to_numpy()[train_idx]
                    group_count = len(pd.unique(train_groups))
                    requested_inner = int(fold_estimator.get_params(deep=False).get("cv", 5))
                    inner_group_splits = min(requested_inner, group_count)
                    if inner_group_splits < 2:
                        raise ValueError("Stacking with group evaluation requires at least 2 distinct training groups in every outer fold.")
                    stacking_cv = list(GroupKFold(n_splits=inner_group_splits).split(X_train, y_train, train_groups))
                    fold_estimator.set_params(cv=stacking_cv)
                # Recreate and fit preprocessing separately in every fold.
                started = time.perf_counter()
                preprocessor = None
                search_result = None
                is_searching = optimization is not None and search_grid is not None
                fold_search_grid = dict(search_grid) if is_searching else None
                if precomputed_requested:
                    train_matrix, test_matrix = pairwise_fold_matrices(full_kernel_matrix, train_idx, test_idx)
                    model_feature_names = list(features)
                    search_estimator = fold_estimator
                elif is_searching and (
                    getattr(fold_estimator, "input_mode", None) == "categorical_frame"
                    or (algorithm_info or {}).get("preprocessing_mode") == "stacking"
                ):
                    train_matrix, test_matrix = X_train.copy(), X_test.copy()
                    model_feature_names = list(X_train.columns)
                    search_estimator = fold_estimator
                    fold_search_grid = dict(fold_search_grid)
                elif is_searching:
                    preprocessing_mode = (algorithm_info or {}).get("preprocessing_mode", "standard")
                    preprocessor = make_preprocessor(
                        numeric, categorical, scale, preprocessing_mode, preprocessing_options,
                        random_state=random_state, evaluation_method=evaluation_method, task=task,
                    )
                    pipeline_steps = [("preprocessor", preprocessor)]
                    if fold_selector is not None:
                        pipeline_steps.append(("selector", fold_selector))
                    if task == "classification" and name == "naive_bayes":
                        pipeline_steps.append(("dense", FunctionTransformer(bounded_dense, accept_sparse=True)))
                    pipeline_steps.append(("model", fold_estimator))
                    search_estimator = Pipeline(pipeline_steps)
                    fold_search_grid = {f"model__{parameter}": values for parameter, values in fold_search_grid.items()}
                    train_matrix, test_matrix = X_train.copy(), X_test.copy()
                    model_feature_names = list(X_train.columns)
                elif getattr(fold_estimator, "input_mode", None) == "categorical_frame":
                    train_matrix, test_matrix = X_train.copy(), X_test.copy()
                    model_feature_names = list(X_train.columns)
                elif (algorithm_info or {}).get("preprocessing_mode") == "stacking":
                    train_matrix, test_matrix = X_train.copy(), X_test.copy()
                    model_feature_names = list(X_train.columns)
                else:
                    preprocessing_mode = (algorithm_info or {}).get("preprocessing_mode", "standard")
                    preprocessor = make_preprocessor(
                        numeric, categorical, scale, preprocessing_mode, preprocessing_options,
                        random_state=random_state, evaluation_method=evaluation_method, task=task,
                    )
                    train_matrix = preprocessor.fit_transform(X_train, y_train)
                    test_matrix = preprocessor.transform(X_test)
                    if fold_selector is not None:
                        train_matrix = fold_selector.fit_transform(train_matrix, y_train)
                        test_matrix = fold_selector.transform(test_matrix)
                    try:
                        model_feature_names = _selected_feature_names(preprocessor, fold_selector, X_train.columns)
                    except (AttributeError, ValueError):
                        model_feature_names = list(X_train.columns)
                if not is_searching:
                    _validate_qda_fold(fold_estimator, train_matrix, y_train, fold_number)
                if task == "regression":
                    validate_target_parameter_constraints(validation_metadata, parameters, y_train)
                if task == "classification" and name == "naive_bayes" and not is_searching:
                    train_matrix, test_matrix = _gaussian_nb_inputs(train_matrix, test_matrix)
                if is_searching:
                    inner_cv, needs_groups = inner_cv_for(
                        evaluation_method, optimization["cv"], random_state,
                        config.get("time_gap", 0),
                    )
                    fit_kwargs = {}
                    if needs_groups:
                        group_values = data[group_columns[0]].to_numpy()[train_idx]
                        fit_kwargs["groups"] = group_values
                    search = make_search(
                        optimization, search_estimator, fold_search_grid, inner_cv,
                        random_state, optimization["scoring"],
                    )
                    _job_progress(f"{name}: tuning on fold {fold_number}/{len(splits)}")
                    search.fit(train_matrix, y_train, **fit_kwargs)
                    _job_progress(f"{name}: tuning complete for fold {fold_number}/{len(splits)}")
                    fold_estimator = search.best_estimator_
                    if isinstance(fold_estimator, Pipeline) and "preprocessor" in fold_estimator.named_steps:
                        model_feature_names = _selected_feature_names(
                            fold_estimator.named_steps["preprocessor"],
                            fold_estimator.named_steps.get("selector"),
                            X_train.columns,
                        )
                    prefix = "model__" if isinstance(fold_estimator, Pipeline) else ""
                    best_parameters = {
                        key[len(prefix):] if prefix and key.startswith(prefix) else key: value
                        for key, value in search.best_params_.items()
                    }
                    search_result = {
                        "method": optimization["method"],
                        "scoring": optimization["scoring"],
                        "best_score": _finite_metric_value(search.best_score_),
                        "best_parameters": best_parameters,
                        "candidate_fits": int(len(search.cv_results_["params"])),
                    }
                else:
                    fold_estimator.fit(train_matrix, y_train)
                    _job_progress(f"{name}: model fit complete for fold {fold_number}/{len(splits)}")
                if model_configuration is None:
                    model_configuration = _estimator_configuration(fold_estimator)
                _accumulate_estimator_explanations(
                    fold_estimator, model_feature_names, task,
                    native_importance_by_name, coefficients_by_output,
                )
                training_time += time.perf_counter() - started
                try:
                    inspection_estimator = (
                        fold_estimator.named_steps.get("model", fold_estimator)
                        if isinstance(fold_estimator, Pipeline) else fold_estimator
                    )
                    can_render_tree = (
                        hasattr(getattr(inspection_estimator, "tree_", None), "node_count")
                        or isinstance(getattr(inspection_estimator, "tree_", None), dict)
                        or (name in tree_visualization.TREE_ALGORITHMS and hasattr(inspection_estimator, "estimators_"))
                    )
                    visual_data = tree_visualization.build_visualization(
                        inspection_estimator, model_feature_names, name, task
                    ) if can_render_tree else None
                    inspection = inspect_fitted(
                        inspection_estimator, model_feature_names, algorithm_id=name, algorithm_name=display_name,
                        provenance=discovered_algorithms.get(name, {}).get("implementation_metadata"),
                    )
                    payload = {
                        **(visual_data or {}),
                        "algorithm_id": name,
                        "algorithm_name": display_name,
                        "inspection_summary": inspection,
                        "run_id": visualization_run_id,
                        "evaluation_method": evaluation_method,
                        "repeat": visualization_repeat,
                        "fold": fold_number,
                        "provenance": "holdout evaluation estimator" if evaluation_method == "holdout" else "cross-validation fold estimator",
                    }
                    stored = tree_visualization.save(
                    visualization_run_id, instance_id, visualization_repeat,
                        fold_number, payload, owner=artifact_owner,
                    )
                    if not stored:
                        logger.warning(
                            "Fitted model inspection for run %s, algorithm %s, repeat %s, fold %s "
                            "exceeded the artifact size limit and was not retained.",
                            visualization_run_id, instance_id, visualization_repeat, fold_number,
                        )
                except Exception:
                    # Visualization capture must not change benchmark outcomes.
                    logger.exception(
                        "Could not retain fitted model inspection for run %s, algorithm %s, repeat %s, fold %s.",
                        visualization_run_id, name, visualization_repeat, fold_number,
                    )
                started = time.perf_counter()
                try:
                    fold_predictions = fold_estimator.predict(test_matrix)
                except ValueError as prediction_error:
                    if name in {"radius_neighbors_clf", "radius_neighbors_reg"} and "neighbors" in str(prediction_error).lower():
                        raise ValueError(
                            f"{display_name}: at least one evaluation row has no neighbors within the configured radius. "
                            "Increase radius or explicitly configure a supported classifier outlier_label; no predictions were fabricated."
                        ) from prediction_error
                    raise
                if task == "regression" and not np.isfinite(np.asarray(fold_predictions, dtype=float)).all():
                    raise ValueError("Model produced non-finite regression predictions; metrics cannot be computed reliably.")
                prediction_time += time.perf_counter() - started
                if explain_permutation:
                    feature_count = len(model_feature_names)
                    if is_searching:
                        importance_unavailable_reason = "Permutation importance is unavailable for tuned pipelines because transformed feature names can vary across inner folds."
                    elif feature_count > 200:
                        importance_unavailable_reason = "Permutation importance is capped at 200 transformed features per estimator."
                    elif len(test_matrix) > 0:
                        sample_count = min(len(test_matrix), 300)
                        sample_positions = np.linspace(0, len(test_matrix) - 1, sample_count, dtype=int)
                        sample_x = test_matrix.iloc[sample_positions] if hasattr(test_matrix, "iloc") else test_matrix[sample_positions]
                        sample_y = y_test.iloc[sample_positions]
                        importance = permutation_importance(
                            fold_estimator, sample_x, sample_y,
                            scoring="accuracy" if task == "classification" else "r2",
                            n_repeats=3, random_state=random_state + fold_number,
                            n_jobs=1, max_samples=1.0,
                        )
                        for feature_name, mean_value in zip(model_feature_names, importance.importances_mean):
                            importance_by_name.setdefault(str(feature_name), []).append(float(mean_value))
                predicted_oof[test_idx] = fold_predictions
                if lpo_predictions is not None:
                    for position, value in zip(test_idx, fold_predictions):
                        lpo_predictions[position].append(value)
                evaluated[test_idx] += 1
                fold_probabilities = None
                fold_decisions = None
                if task == "classification" and hasattr(fold_estimator, "predict_proba"):
                    try:
                        fold_probabilities = fold_estimator.predict_proba(test_matrix)
                        for local_index, class_label in enumerate(fold_estimator.classes_):
                            global_index = labels.index(class_label)
                            probability_oof[test_idx, global_index] = fold_probabilities[:, local_index]
                        if lpo_probabilities is not None:
                            for position, row in zip(test_idx, probability_oof[test_idx]):
                                lpo_probabilities[position].append(row.copy())
                    except (ValueError, AttributeError):
                        pass
                elif task == "classification" and hasattr(fold_estimator, "decision_function"):
                    try:
                        fold_decisions = np.asarray(fold_estimator.decision_function(test_matrix))
                        fold_classes = list(fold_estimator.classes_)
                        if fold_decisions.ndim == 1 and len(labels) == 2:
                            if decision_oof is None:
                                decision_oof = np.full(len(y), np.nan, dtype=float)
                            positive_score = fold_decisions
                            if fold_classes.index(positive_label) == 0:
                                positive_score = -positive_score
                            decision_oof[test_idx] = positive_score
                            if lpo_decisions is not None:
                                for position, value in zip(test_idx, positive_score):
                                    lpo_decisions[position].append(float(value))
                        elif (
                            fold_decisions.ndim == 2
                            and fold_decisions.shape[1] == len(fold_classes)
                            and len(labels) > 2
                            and set(fold_classes) == set(labels)
                        ):
                            aligned_decisions = np.zeros((len(test_idx), len(labels)), dtype=float)
                            for local_index, class_label in enumerate(fold_classes):
                                aligned_decisions[:, labels.index(class_label)] = fold_decisions[:, local_index]
                            if decision_oof is None:
                                decision_oof = np.full((len(y), len(labels)), np.nan, dtype=float)
                            decision_oof[test_idx] = aligned_decisions
                            if lpo_decisions is not None:
                                for position, row in zip(test_idx, aligned_decisions):
                                    lpo_decisions[position].append(row.copy())
                    except (ValueError, AttributeError):
                        pass

                fold_y = y_test
                fold_metrics = {"evaluated_samples": int(len(test_idx))}
                if task == "classification":
                    fold_kappa = _safe_cohen_kappa(fold_y, fold_predictions)
                    fold_metrics.update({
                        "accuracy": float(accuracy_score(fold_y, fold_predictions)),
                        "precision": _classification_metric(precision_score, fold_y, fold_predictions, metric_average, positive_label),
                        "recall": _classification_metric(recall_score, fold_y, fold_predictions, metric_average, positive_label),
                        "f1_score": _classification_metric(f1_score, fold_y, fold_predictions, metric_average, positive_label),
                        "balanced_accuracy": float(balanced_accuracy_score(fold_y, fold_predictions)),
                        "cohen_kappa": fold_kappa,
                        "mcc": float(matthews_corrcoef(fold_y, fold_predictions)),
                        "average_precision": None,
                        "log_loss": None,
                        "brier_score": None,
                        "top_3_accuracy": None,
                        "hamming_loss": float(hamming_loss(fold_y, fold_predictions)),
                        "jaccard": _jaccard_metric(fold_y, fold_predictions, metric_average, positive_label),
                    })
                    if fold_kappa is None:
                        fold_metrics["cohen_kappa_unavailable_reason"] = (
                            "Cohen's kappa is undefined when expected agreement is 1, such as a fold "
                            "where both labels and predictions contain only the same class."
                        )
                    fold_metrics["auc"] = None
                    if fold_probabilities is not None:
                        try:
                            fold_classes = list(fold_estimator.classes_)
                            aligned_probabilities = np.zeros((len(fold_y), len(labels)), dtype=float)
                            for local_index, class_label in enumerate(fold_classes):
                                aligned_probabilities[:, labels.index(class_label)] = fold_probabilities[:, local_index]
                            if len(labels) == 2 and len(fold_classes) == 2:
                                positive_index = fold_classes.index(positive_label)
                                binary_actual = (np.asarray(fold_y) == positive_label).astype(int)
                                fold_metrics["auc"] = _finite_metric_value(roc_auc_score(binary_actual, fold_probabilities[:, positive_index]))
                                fold_metrics["average_precision"] = float(average_precision_score(binary_actual, fold_probabilities[:, positive_index]))
                                fold_metrics["brier_score"] = float(brier_score_loss(binary_actual, fold_probabilities[:, positive_index]))
                            elif len(fold_classes) == len(labels) and set(fold_classes) == set(labels):
                                fold_metrics["auc"] = _finite_metric_value(roc_auc_score(
                                    fold_y, aligned_probabilities, labels=labels,
                                    multi_class="ovr", average="weighted"
                                ))
                                fold_metrics["average_precision"] = float(average_precision_score(
                                    label_binarize(fold_y, classes=labels), aligned_probabilities,
                                    average=metric_average if metric_average != "binary" else "weighted",
                                ))
                                one_hot = label_binarize(fold_y, classes=labels)
                                fold_metrics["brier_score"] = float(np.mean(np.sum((one_hot - aligned_probabilities) ** 2, axis=1)))
                                if len(labels) > 3:
                                    fold_metrics["top_3_accuracy"] = float(top_k_accuracy_score(
                                        fold_y, aligned_probabilities, k=min(3, len(labels)), labels=labels
                                    ))
                            fold_metrics["log_loss"] = float(log_loss(fold_y, aligned_probabilities, labels=labels))
                        except ValueError:
                            pass
                    elif fold_decisions is not None and len(labels) == 2:
                        try:
                            positive_decisions = fold_decisions
                            if list(fold_estimator.classes_).index(positive_label) == 0:
                                positive_decisions = -positive_decisions
                            binary_actual = (np.asarray(fold_y) == positive_label).astype(int)
                            fold_metrics["auc"] = _finite_metric_value(roc_auc_score(binary_actual, positive_decisions))
                            fold_metrics["average_precision"] = float(average_precision_score(binary_actual, positive_decisions))
                        except ValueError:
                            pass
                    elif fold_decisions is not None and len(labels) > 2:
                        try:
                            fold_classes = list(fold_estimator.classes_)
                            if fold_decisions.ndim == 2 and set(fold_classes) == set(labels):
                                aligned_decisions = np.zeros((len(fold_y), len(labels)), dtype=float)
                                for local_index, class_label in enumerate(fold_classes):
                                    aligned_decisions[:, labels.index(class_label)] = fold_decisions[:, local_index]
                                fold_metrics["auc"] = _multiclass_decision_auc(fold_y, aligned_decisions, labels)
                        except ValueError:
                            pass
                    fold_metrics["auc"] = _finite_metric_value(fold_metrics["auc"]) if fold_metrics["auc"] is not None else None
                    if fold_metrics["auc"] is None:
                        fold_metrics["auc_unavailable_reason"] = (
                            "AUC is undefined because this fold's evaluation target contains only one class."
                            if pd.Series(fold_y).nunique(dropna=True) < 2 else
                            "AUC is unavailable because usable class scores were not produced for this fold."
                        )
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
                        "median_absolute_error": float(median_absolute_error(fold_y, fold_predictions)),
                        "max_error": float(max_error(fold_y, fold_predictions)),
                        "explained_variance": float(explained_variance_score(fold_y, fold_predictions)) if len(fold_y) > 1 else None,
                        "mean_squared_log_error": (
                            float(mean_squared_log_error(fold_y, fold_predictions))
                            if np.all(np.asarray(fold_y) >= 0) and np.all(np.asarray(fold_predictions) >= 0) else None
                        ),
                        "mean_absolute_percentage_error": float(mean_absolute_percentage_error(fold_y, fold_predictions)),
                        "mean_pinball_loss": float(mean_pinball_loss(fold_y, fold_predictions)),
                        "mape_excluded_zero_targets": int(np.count_nonzero(~nonzero)),
                    })
                fold_record = {"fold": fold_number, "metrics": fold_metrics}
                if fold_selector is not None:
                    selected_feature_names = [str(value) for value in model_feature_names]
                    fold_record["feature_selection"] = {
                        "method": feature_selection_config.get("method", "none"),
                        "selected_features": selected_feature_names[:100],
                        "selected_features_total": len(selected_feature_names),
                        "selected_features_truncated": len(selected_feature_names) > 100,
                    }
                if search_result is not None:
                    fold_record["optimization"] = search_result
                fold_results.append(fold_record)
                _job_progress(f"{name}: completed evaluation fold {fold_number}/{len(splits)}", fold_number, len(splits))

            if evaluation_method in {"leave_p_out", "leave_p_groups_out", "shuffle_split", "stratified_shuffle_split", "group_shuffle_split"}:
                for position, values in enumerate(lpo_predictions):
                    if not values:
                        continue
                    if task == "regression":
                        predicted_oof[position] = float(np.mean(np.asarray(values, dtype=float)))
                    else:
                        counts = pd.Series(values).value_counts(sort=False)
                        winning = counts[counts == counts.max()].index.tolist()
                        predicted_oof[position] = next(label for label in labels if label in winning)
                        if lpo_probabilities[position]:
                            probability_oof[position] = np.mean(lpo_probabilities[position], axis=0)
                        if decision_oof is not None and lpo_decisions[position]:
                            decision_oof[position] = np.mean(lpo_decisions[position], axis=0)
                evaluated = (evaluated > 0).astype(np.int8)
            if evaluation_method in {"time_series_split", "predefined_split", "external_test", "shuffle_split", "stratified_shuffle_split", "group_shuffle_split"}:
                if np.any(evaluated > 1) or not np.any(evaluated > 0):
                    raise RuntimeError("The selected split method produced invalid or empty evaluation coverage.")
            elif evaluation_method != "holdout" and not np.all(evaluated == 1):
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
                average_precision = None
                classification_log_loss = None
                brier = None
                if probability_oof is not None and np.isfinite(probability_oof[test_idx]).all():
                    try:
                        if len(labels) == 2:
                            positive_index = labels.index(positive_label)
                            binary_actual = (np.asarray(y_eval) == positive_label).astype(int)
                            auc = float(roc_auc_score(binary_actual, probability_oof[test_idx, positive_index]))
                            average_precision = float(average_precision_score(binary_actual, probability_oof[test_idx, positive_index]))
                            brier = float(brier_score_loss(binary_actual, probability_oof[test_idx, positive_index]))
                            auc_method = "positive_class_probability"
                        else:
                            auc = float(roc_auc_score(y_eval, probability_oof[test_idx], labels=labels, multi_class="ovr", average="weighted"))
                            average_precision = float(average_precision_score(
                                label_binarize(y_eval, classes=labels), probability_oof[test_idx],
                                average=metric_average if metric_average != "binary" else "weighted",
                            ))
                            one_hot = label_binarize(y_eval, classes=labels)
                            brier = float(np.mean(np.sum((one_hot - probability_oof[test_idx]) ** 2, axis=1)))
                            auc_method = "probability_ovr_weighted"
                        classification_log_loss = float(log_loss(y_eval, probability_oof[test_idx], labels=labels))
                    except ValueError:
                        auc = None
                elif decision_oof is not None and np.isfinite(decision_oof[test_idx]).all() and len(labels) == 2:
                    binary_actual = (np.asarray(y_eval) == positive_label).astype(int)
                    if np.unique(binary_actual).size >= 2:
                        try:
                            auc = float(roc_auc_score(binary_actual, decision_oof[test_idx]))
                            average_precision = float(average_precision_score(binary_actual, decision_oof[test_idx]))
                            auc_method = "binary_decision_function"
                        except ValueError:
                            auc = None
                elif decision_oof is not None and len(labels) > 2:
                    auc = _multiclass_decision_auc(y_eval, decision_oof[test_idx], labels)
                    if auc is not None:
                        auc_method = "decision_function_ovr_weighted"
                auc = _finite_metric_value(auc) if auc is not None else None
                valid_fold_auc = [fold["metrics"].get("auc") for fold in fold_results if fold["metrics"].get("auc") is not None]
                if auc_aggregation == "mean_valid_folds":
                    auc = float(np.mean(valid_fold_auc)) if valid_fold_auc else None
                    auc_method = "mean_of_valid_fold_auc" if valid_fold_auc else None
                cohen_kappa = _safe_cohen_kappa(y_eval, predictions)
                metrics = {
                    "evaluated_samples": int(len(test_idx)),
                    "accuracy": float(accuracy_score(y_eval, predictions)),
                    "precision": _classification_metric(precision_score, y_eval, predictions, metric_average, positive_label),
                    "recall": _classification_metric(recall_score, y_eval, predictions, metric_average, positive_label),
                    "f1_score": _classification_metric(f1_score, y_eval, predictions, metric_average, positive_label),
                    "balanced_accuracy": float(balanced_accuracy_score(y_eval, predictions)),
                    "cohen_kappa": cohen_kappa,
                    "average_precision": average_precision,
                    "log_loss": classification_log_loss,
                    "brier_score": brier,
                    "top_3_accuracy": (
                        float(top_k_accuracy_score(y_eval, probability_oof[test_idx], k=min(3, len(labels)), labels=labels))
                        if len(labels) > 3 and probability_oof is not None and np.isfinite(probability_oof[test_idx]).all() else None
                    ),
                    "hamming_loss": float(hamming_loss(y_eval, predictions)),
                    "jaccard": _jaccard_metric(y_eval, predictions, metric_average, positive_label),
                    "metric_average": metric_average,
                    "positive_class": positive_label,
                    "auc": auc,
                    "auc_valid_folds": int(len(valid_fold_auc)),
                    "auc_total_folds": int(len(fold_results)),
                    "mcc": float(matthews_corrcoef(y_eval, predictions))
                }
                from sklearn.metrics import precision_recall_fscore_support
                p, r, f, support = precision_recall_fscore_support(
                    y_eval, predictions, labels=labels, average=None, zero_division=0,
                )
                details = {
                    "labels": [str(v) for v in labels],
                    "confusion_matrix": matrix.tolist(),
                    "confusion_matrix_type": "hard_prediction_counts",
                    "auc_method": auc_method,
                    "auc_aggregation": auc_aggregation,
                    "auc_valid_folds": int(len(valid_fold_auc)),
                    "auc_total_folds": int(len(fold_results)),
                    "auc_unavailable_reason": None if auc is not None else (
                        "AUC is undefined because the evaluated target contains only one class."
                        if pd.Series(y_eval).nunique(dropna=True) < 2 else
                        "AUC is unavailable because usable class scores were not produced."
                    ),
                    "cohen_kappa_unavailable_reason": None if cohen_kappa is not None else "Cohen's kappa is undefined when expected agreement is 1, such as a fold where both labels and predictions contain only the same class.",
                    "actual": [str(v) for v in y_eval.tolist()],
                    "predicted": [str(v) for v in predictions.tolist()],
                    "per_class": [{"precision": float(a), "recall": float(b), "f1_score": float(c), "support": int(d)} for a,b,c,d in zip(p,r,f,support)],
                }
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
                    "median_absolute_error": float(median_absolute_error(y_eval, predictions)),
                    "max_error": float(max_error(y_eval, predictions)),
                    "explained_variance": float(explained_variance_score(y_eval, predictions)) if len(y_eval) > 1 else None,
                    "mean_squared_log_error": (
                        float(mean_squared_log_error(y_eval, predictions))
                        if np.all(np.asarray(y_eval) >= 0) and np.all(np.asarray(predictions) >= 0) else None
                    ),
                    "mean_absolute_percentage_error": float(mean_absolute_percentage_error(y_eval, predictions)),
                    "mean_pinball_loss": float(mean_pinball_loss(y_eval, predictions)),
                    "mape_excluded_zero_targets": int(np.count_nonzero(~nonzero))
                }
                details = {
                    "actual": [float(v) for v in y_eval.tolist()[:500]],
                    "predicted": [float(v) for v in predictions.tolist()[:500]]
                }
                rank_score = metrics["r2"]
            model_result = {
                "algorithm": name, "algorithm_id": name, "configuration_instance_id": instance_id,
                "configuration_label": instance["label"], "name": display_label,
                "origin": algorithm_origin, "status": "success", "training_time": training_time, "prediction_time": prediction_time,
                "metrics": metrics, "details": details, "rank_score": rank_score,
                "algorithm_configuration": model_configuration,
                "parallelism": estimator_parallelism,
                "fold_results": fold_results
            }
            model_result["explainability"] = _summarize_estimator_explanations(
                native_importance_by_name, coefficients_by_output
            )
            model_result["inspection_contexts"] = tree_visualization.contexts(
                visualization_run_id, instance_id, owner=artifact_owner
            )
            model_result["inspection_available"] = bool(model_result["inspection_contexts"])
            if explain_permutation:
                if importance_by_name:
                    model_result["explainability"].update({
                        "method": "permutation_importance",
                        "permutation_importance": {
                            "available": True,
                            "method": "held-out permutation score decrease",
                            "interpretation": "Score decrease after shuffling a feature on held-out rows; not causal.",
                            "features": [
                                {"feature": feature, "mean_importance": float(np.mean(values))}
                                for feature, values in sorted(importance_by_name.items(),
                                                              key=lambda item: np.mean(item[1]), reverse=True)[:20]
                            ],
                        },
                        "scoring": "accuracy" if task == "classification" else "r2",
                        "folds_used": len(fold_results),
                        "features": [
                            {"feature": feature, "mean_importance": float(np.mean(values))}
                            for feature, values in sorted(importance_by_name.items(),
                                                          key=lambda item: np.mean(item[1]), reverse=True)[:20]
                        ],
                    })
                else:
                    model_result["explainability"].update({
                        "method": "permutation_importance", "available": False,
                        "reason": importance_unavailable_reason or "No held-out rows were available.",
                        "permutation_importance": {
                            "available": False,
                            "reason": importance_unavailable_reason or "No held-out rows were available.",
                        },
                    })
            if include_debug_details:
                model_result["debug_predictions"] = [
                    {
                        "algorithm_id": name, "configuration_instance_id": instance_id,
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
            _job_progress(f"Completed {display_label}", algorithm_index, len(execution_plan))
        except Exception as exc:
            logger.exception("Benchmark algorithm %s failed", name)
            output.append({
                "algorithm": name, "algorithm_id": name, "configuration_instance_id": instance_id,
                "configuration_label": instance.get("label"), "name": display_label,
                "origin": algorithm_origin, "status": "error", "error": public_error_message(exc),
                "metrics": {}, "details": {}, "algorithm_configuration": model_configuration, "rank_score": None
            })

    # Later algorithms may evict earlier summaries from the bounded shared store.
    for item in output:
        if item.get("status") != "success":
            continue
        algorithm_id = item.get("configuration_instance_id") or item.get("algorithm")
        contexts = tree_visualization.contexts(visualization_run_id, algorithm_id, owner=artifact_owner)
        item["inspection_contexts"] = contexts
        item["inspection_available"] = bool(contexts)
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
        "task_type": task, "task": task, "target": target, "timestamp": datetime.now(timezone.utc).isoformat(), "selected_algorithms": algorithms, "configuration_instances": [{"instance_id": item["instance_id"], "algorithm_id": item["algorithm_id"], "label": item["label"]} for item in execution_plan], "roles": roles, "evaluation_method": evaluation_method, "auc_aggregation": auc_aggregation, "n_splits": (n_splits if evaluation_method in {"kfold", "stratified_kfold", "repeated_kfold", "group_kfold", "stratified_group_kfold", "time_series_split"} else (len(splits) if evaluation_method in {"leave_one_out", "leave_p_out", "leave_one_group_out", "leave_p_groups_out", "predefined_split", "shuffle_split", "stratified_shuffle_split", "group_shuffle_split"} else None)), "split_count": int(len(splits)), "test_size": test_size, "random_state": random_state, "rows_used": int(len(X)), "training_rows": int(train_row_count), "external_test_rows": int(external_rows), "original_rows": original_rows,
        "evaluated_samples": int(sum(fold["test_rows"] for fold in fold_distribution)), "fold_distribution": fold_distribution,
        "train_rows": int(fold_distribution[0]["train_rows"]), "test_rows": int(sum(fold["test_rows"] for fold in fold_distribution)),
        "debug_details_enabled": include_debug_details,
        "runtime_versions": {
            "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
        },
        "optimization": None if optimization is None else {
            "method": optimization["method"], "cv": optimization["cv"],
            "scoring": optimization["scoring"],
            "nested_cross_validation": evaluation_method not in {"holdout", "external_test"},
        },
        "estimated_fit_units": estimated_fit_units,
        "estimated_preprocessing_work_units": estimated_preprocessing_work_units,
        "estimated_explainability_prediction_evaluations": estimated_explainability_prediction_evaluations,
        "data_fingerprint": dataframe_fingerprint(frame),
        "external_test_fingerprint": dataframe_fingerprint(external_test_frame) if external_test_frame is not None else None,
        "sampling": sampling,
        "feature_columns": [] if precomputed_requested else features,
        "input_contract": ({
            "mode": "precomputed_kernel",
            "sample_id_role": "kernel_id",
            "kernel_value_role": "kernel",
            "column_prefix": "kernel::",
            "reference_count": len(kernel_sample_ids or []),
            "positive_semidefinite_check": "not computed; positive semidefiniteness depends on the external kernel construction and is not checked with an unbounded cubic-cost factorization",
        } if precomputed_requested else {"mode": "feature_matrix"}),
        "ranking_metric": "F1-Score" if task == "classification" else "R2",
        "models": rankable + unranked + bad
    }
    return result
