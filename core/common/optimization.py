"""Bounded scikit-learn hyperparameter search helpers."""
import hashlib
import json
import math
import os
from itertools import product

from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import (
    GridSearchCV,
    HalvingGridSearchCV,
    HalvingRandomSearchCV,
    RandomizedSearchCV,
)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, TimeSeriesSplit, StratifiedKFold, KFold
from sklearn.metrics import get_scorer
from scipy import sparse
import numpy as np
from core.common.gaussian_process import (
    MAX_GAUSSIAN_PROCESS_KERNEL_BYTES, MAX_GAUSSIAN_PROCESS_WORK,
)
from core.common.preprocessing import (
    MAX_DENSE_TRANSFORM_BYTES, MAX_SELECT_FROM_MODEL_TREES, MAX_TRANSFORMED_FEATURES,
)


SEARCH_CLASSES = {
    "grid_search": GridSearchCV,
    "random_search": RandomizedSearchCV,
    "successive_halving_grid": HalvingGridSearchCV,
    "successive_halving_random": HalvingRandomSearchCV,
}
MAX_SEARCH_CANDIDATES = 100
MAX_SEARCH_FITS_PER_MODEL = 2000
def _workload_limit(name, default):
    try:
        value = int(os.environ.get(name, default))
    except (TypeError, ValueError):
        value = default
    return max(1, min(value, 100_000))


SOFT_WORKLOAD_FIT_LIMIT = _workload_limit("MLBENCH_SOFT_WORKLOAD_FIT_LIMIT", 5000)
HARD_WORKLOAD_FIT_LIMIT = _workload_limit("MLBENCH_HARD_WORKLOAD_FIT_LIMIT", 15000)
if HARD_WORKLOAD_FIT_LIMIT < SOFT_WORKLOAD_FIT_LIMIT:
    raise RuntimeError("MLBENCH_HARD_WORKLOAD_FIT_LIMIT must be greater than or equal to MLBENCH_SOFT_WORKLOAD_FIT_LIMIT.")
# Keep the historical name for callers and tests that override the aggregate cap.
MAX_TOTAL_MODEL_FITS = HARD_WORKLOAD_FIT_LIMIT
MAX_TOTAL_PREPROCESSING_WORK_UNITS = 5000
MAX_TOTAL_EXPLANATION_PREDICTIONS = 50_000_000
MAX_SELECTED_ALGORITHMS = 100
HALVING_FACTOR = 3
MAX_ROBUST_REGRESSION_WORK = 250_000_000
MAX_RADIUS_NEIGHBOR_WORK = 250_000_000
HIGH_COST_WARNING_FIT_UNITS = 500
GAUSSIAN_PROCESS_IDS = {"gaussian_process_clf", "gaussian_process_reg"}


class WorkloadConfirmationRequired(ValueError):
    def __init__(self, message, response):
        super().__init__(message)
        self.response = response


def workload_configuration_digest(config, algorithm="sha256"):
    def javascript_number(value):
        if isinstance(value, int):
            return str(value)
        if value == 0:
            return "0"
        magnitude = abs(value)
        if value.is_integer() and magnitude < 1e21:
            return str(int(value))
        representation = repr(value).lower()
        if "e" not in representation:
            return representation
        mantissa, exponent_text = representation.split("e", 1)
        exponent = int(exponent_text)
        if 1e-6 <= magnitude < 1e21:
            sign = "-" if mantissa.startswith("-") else ""
            unsigned = mantissa.lstrip("-")
            whole, _, fraction = unsigned.partition(".")
            digits = whole + fraction
            decimal_position = len(whole) + exponent
            if decimal_position <= 0:
                expanded = "0." + ("0" * -decimal_position) + digits
            elif decimal_position >= len(digits):
                expanded = digits + ("0" * (decimal_position - len(digits)))
            else:
                expanded = digits[:decimal_position] + "." + digits[decimal_position:]
            if "." in expanded:
                expanded = expanded.rstrip("0").rstrip(".")
            return sign + expanded
        normalized_mantissa = mantissa[:-2] if mantissa.endswith(".0") else mantissa
        return f"{normalized_mantissa}e{exponent:+d}"

    def normalize(value):
        if isinstance(value, dict):
            return {key: normalize(item) for key, item in value.items()}
        if isinstance(value, list):
            return [normalize(item) for item in value]
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return javascript_number(value)
        return value

    without_confirmation = {
        key: value for key, value in config.items()
        if key != "workload_confirmation"
    }
    encoded = json.dumps(
        normalize(without_confirmation), sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")
    if algorithm == "fnv1a64":
        value = 0xCBF29CE484222325
        for byte in encoded:
            value ^= byte
            value = (value * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        return f"fnv1a64:{value:016x}"
    if algorithm != "sha256":
        raise ValueError("Unsupported workload confirmation digest algorithm.")
    return hashlib.sha256(encoded).hexdigest()


from contextvars import ContextVar

_REQUEST_HARD_FIT_LIMIT = ContextVar("mlbench_request_hard_fit_limit", default=None)


def validate_workload_confirmation(config, estimated_fit_units, parent_confirmed=False,
                                   require_confirmation=False):
    """Enforce server limits and configuration-bound client confirmation before fitting."""
    hard_limit = min(MAX_TOTAL_MODEL_FITS, _REQUEST_HARD_FIT_LIMIT.get() or MAX_TOTAL_MODEL_FITS)
    soft_limit = min(SOFT_WORKLOAD_FIT_LIMIT, hard_limit)
    limits = {
        "soft_fit_units": soft_limit,
        "hard_fit_units": hard_limit,
    }
    if estimated_fit_units > hard_limit:
        raise ValueError(
            f"Estimated workload is {estimated_fit_units:,} estimator-fit units, above the hard limit "
            f"of {hard_limit:,}. Reduce selected algorithms, folds/repeats, ensemble sizes, or search candidates."
        )

    if parent_confirmed:
        return

    submitted = config.get("workload_confirmation")
    if submitted is None:
        submitted = {}
    if not isinstance(submitted, dict):
        raise ValueError("workload_confirmation must be an object.")
    client_estimate = submitted.get("estimated_fit_units")
    if client_estimate is not None:
        if isinstance(client_estimate, bool) or not isinstance(client_estimate, int) or client_estimate < 0:
            raise ValueError("workload_confirmation.estimated_fit_units must be a non-negative integer.")
        if estimated_fit_units > client_estimate:
            raise WorkloadConfirmationRequired(
                f"The server estimates {estimated_fit_units:,} fit units, above the browser estimate of "
                f"{client_estimate:,}. Review the updated workload and submit again to confirm.",
                {"code": "workload_estimate_mismatch", "estimated_fit_units": estimated_fit_units, "limits": limits},
            )

    if estimated_fit_units <= soft_limit and not require_confirmation:
        return

    submitted_digest = submitted.get("configuration_digest")
    confirmed = submitted.get("accepted") is True and submitted_digest in {
        workload_configuration_digest(config),
        workload_configuration_digest(config, "fnv1a64"),
    }
    if not confirmed:
        message = (
            "This intrinsically expensive estimator requires explicit workload confirmation, even though "
            f"the estimated workload is {estimated_fit_units:,} fit units. Review the configuration and confirm it."
            if require_confirmation and estimated_fit_units <= soft_limit
            else f"Estimated workload is {estimated_fit_units:,} fit units, above the recommended limit "
                 f"of {soft_limit:,}. Review it and confirm in the benchmark dialog."
        )
        raise WorkloadConfirmationRequired(
            message,
            {"code": "workload_confirmation_required", "estimated_fit_units": estimated_fit_units, "limits": limits},
        )


def successive_halving_candidate_fits(candidates, factor=HALVING_FACTOR):
    """Return the candidate evaluations across the default sklearn halving schedule."""
    if candidates < 1:
        return 0
    iterations = 1 + math.floor(math.log(candidates, factor))
    total = 0
    current = candidates
    for _ in range(iterations):
        total += current
        current = math.ceil(current / factor)
    return total


def _maximum_setting(defaults, grid, name):
    values = grid.get(name)
    if isinstance(values, list):
        numeric = [value for value in values if isinstance(value, (int, float)) and not isinstance(value, bool)]
        if numeric:
            return max(numeric)
    return defaults.get(name, 1)


def _positive_int_setting(defaults, grid, name):
    try:
        return max(1, int(_maximum_setting(defaults, grid, name)))
    except (TypeError, ValueError, OverflowError):
        return 1


def model_fit_units(metadata, overrides=None, parameter_grid=None, class_count=1):
    """Estimate underlying estimator fits, including tree and meta-estimator work."""
    algorithm_id = metadata.get("id", "")
    defaults = {**metadata.get("default_parameters", {}), **metadata.get("parameters", {}), **(overrides or {})}
    grid = parameter_grid or {}
    def choice_lists(name, fallback):
        candidates = grid.get(name)
        if isinstance(candidates, list):
            return [item for item in candidates if isinstance(item, list)] or [defaults.get(name, fallback)]
        value = defaults.get(name, fallback)
        return [value]

    def component_cost(selection):
        if not isinstance(selection, list):
            return 1
        trees = _positive_int_setting(defaults, grid, "n_estimators")
        tree_ids = {"random_forest_clf", "extra_trees_clf", "random_forest_reg", "extra_trees_reg"}
        return sum(trees if item in tree_ids else 1 for item in selection)

    if algorithm_id in {"stacking_clf", "stacking_reg"}:
        cv = _positive_int_setting(defaults, grid, "cv")
        fallback = (["logistic_regression", "extra_trees_clf", "naive_bayes"]
                    if algorithm_id == "stacking_clf" else ["ridge_regression", "extra_trees_reg", "knn_reg"])
        bases = max((component_cost(item) for item in choice_lists("base_estimators", fallback)), default=1)
        covariance = grid.get("covariance_estimator", [defaults.get("covariance_estimator", "none")])
        extra = max(1, int(class_count)) if any(item not in (None, "none") for item in covariance) else 0
        return (cv + 1) * (bases + extra) + 1
    if algorithm_id == "ridge_classifier_cv":
        alpha_values = grid.get("alphas")
        alpha_count = max(1, len(alpha_values)) if isinstance(alpha_values, list) and alpha_values else max(1, len(defaults.get("alphas", [0.1, 1.0, 10.0])))
        cv_value = defaults.get("cv")
        inner = int(cv_value) if isinstance(cv_value, int) and not isinstance(cv_value, bool) else 5
        return alpha_count * max(1, inner)
    if algorithm_id == "orthogonal_matching_pursuit_cv":
        cv_value = defaults.get("cv")
        return int(cv_value) if isinstance(cv_value, int) and not isinstance(cv_value, bool) else 5
    if algorithm_id in {"voting_clf", "voting_reg"}:
        fallback = (["logistic_regression", "extra_trees_clf", "naive_bayes"]
                    if algorithm_id == "voting_clf" else ["ridge_regression", "extra_trees_reg", "knn_reg"])
        return max((component_cost(item) for item in choice_lists("base_estimators", fallback)), default=1)
    if algorithm_id in {"lda", "qda"}:
        covariance = grid.get("covariance_estimator", [defaults.get("covariance_estimator", "none")])
        base = max(1, int(class_count)) if algorithm_id == "qda" else 1
        return base if any(item not in (None, "none") for item in covariance) else 1
    if algorithm_id in {
        "bagging_clf", "bagging_reg", "random_forest_clf", "random_forest_reg",
        "extra_trees_clf", "extra_trees_reg", "adaboost_clf", "adaboost_reg",
        "gradient_boosting_clf", "gradient_boosting_reg", "xgboost_clf", "xgboost_reg",
        "lightgbm_clf", "lightgbm_reg", "isolation_forest",
    }:
        return _positive_int_setting(defaults, grid, "n_estimators")
    if algorithm_id in {"catboost_clf", "catboost_reg"}:
        return _positive_int_setting(defaults, grid, "iterations")
    if algorithm_id in {"ebm_clf", "ebm_reg"}:
        return _positive_int_setting(defaults, grid, "outer_bags")
    if algorithm_id in {"hist_gradient_boosting_clf", "hist_gradient_boosting_reg"}:
        return _positive_int_setting(defaults, grid, "max_iter")
    return 1


def feature_selection_fit_units(settings=None, feature_count=1):
    settings = settings or {}
    method = settings.get("method", "none")
    if method == "select_from_model":
        return MAX_SELECT_FROM_MODEL_TREES
    if method == "rfe":
        step = float(settings.get("step", 0.2))
        count = max(1, int(feature_count))
        selected = min(count, max(1, int(settings.get("max_features", 10))))
        elimination_step = max(1, int(step * count))
        return max(1, int(math.ceil((count - selected) / elimination_step)) + 1)
    return 0


def model_fit_costs(algorithms, metadata_by_id, overrides=None, optimization=None,
                    feature_selection=None, class_count=1, feature_count=1):
    overrides = overrides or {}
    spaces = (optimization or {}).get("parameter_spaces", {})
    return {
        algorithm_id: model_fit_units(
            metadata_by_id.get(algorithm_id, {"id": algorithm_id}),
            overrides.get(algorithm_id), spaces.get(algorithm_id),
            class_count,
        ) + feature_selection_fit_units(feature_selection, feature_count)
        for algorithm_id in algorithms
    }


def validate_specialized_estimator_work(algorithms, overrides, rows, features,
                                        outer_splits=1, optimization=None, class_count=1,
                                        metadata_by_id=None):
    """Bound conservative operation proxies for estimators whose fit units hide large inner work."""
    rows, features = max(1, int(rows)), max(1, int(features))
    optimization = optimization or {}
    metadata_by_id = metadata_by_id or {}
    spaces = optimization.get("parameter_spaces", {})
    method = optimization.get("method", "none")
    cv = int(optimization.get("cv", 3)) if method != "none" else 1
    for algorithm_id in algorithms:
        params = overrides.get(algorithm_id, {}) or {}
        grid = spaces.get(algorithm_id, {}) or {}
        # Resource proxies must use the most expensive candidate, not only the
        # estimator's base configuration. Search candidates are all validated
        # before sklearn starts its first fit.
        params = dict(params)
        for name, values in grid.items():
            if not isinstance(values, list) or not values:
                continue
            if name in {"max_trials", "max_iter", "max_subpopulation", "n_subsamples", "n_estimators", "iterations", "max_depth", "depth"}:
                numeric = [value for value in values if isinstance(value, (int, float)) and not isinstance(value, bool)]
                if numeric:
                    params[name] = max(numeric)
            elif name == "min_samples":
                # None means the full training set for RANSAC and therefore
                # costs at least as much as any explicit sample count.
                normalized = []
                for value in values:
                    if isinstance(value, dict) and "__mlbench_numeric_mode__" in value:
                        normalized.append(
                            None if value.get("__mlbench_numeric_mode__") == "none" else value.get("value")
                        )
                    else:
                        normalized.append(value)
                numeric = [value for value in normalized if isinstance(value, (int, float)) and not isinstance(value, bool)]
                params[name] = None if None in normalized else (max(numeric) if numeric else params.get(name))
        if isinstance(params.get("min_samples"), dict):
            tagged = params["min_samples"]
            mode, value = tagged.get("__mlbench_numeric_mode__"), tagged.get("value")
            params = dict(params)
            params["min_samples"] = None if mode == "none" else value
        candidates = candidate_count(method, spaces.get(algorithm_id, {}), int(optimization.get("n_iter", 10))) if method != "none" and spaces.get(algorithm_id) else 1
        candidate_evaluations = (
            successive_halving_candidate_fits(candidates)
            if method.startswith("successive_halving") and candidates > 1 else candidates
        )
        multiplier = max(1, int(outer_splits)) * max(1, candidate_evaluations * cv + (1 if method != "none" else 0))
        if algorithm_id == "ransac_reg":
            trials = int(params.get("max_trials", 100))
            min_samples = params.get("min_samples")
            effective_samples = rows if min_samples is None else (int(math.ceil(float(min_samples) * rows)) if isinstance(min_samples, float) else int(min_samples))
            work = trials * effective_samples * features * features * multiplier
            if work > MAX_ROBUST_REGRESSION_WORK:
                raise ValueError(f"RANSACRegressor estimated robust-fit workload ({work:,} operations) exceeds the {MAX_ROBUST_REGRESSION_WORK:,} operation safety limit. Reduce max_trials, folds, or search candidates.")
        elif algorithm_id == "theil_sen_reg":
            subsamples = params.get("n_subsamples")
            sample_size = min(rows, features + 1 if subsamples is None else int(subsamples))
            population = min(rows, int(params.get("max_subpopulation", 10_000)))
            combinations = math.comb(population, sample_size) if sample_size <= population else population
            iterations = int(params.get("max_iter", 300))
            work = min(combinations, population) * features * features * iterations * multiplier
            if work > MAX_ROBUST_REGRESSION_WORK:
                raise ValueError(f"TheilSenRegressor estimated subsampling workload ({work:,} operations) exceeds the {MAX_ROBUST_REGRESSION_WORK:,} operation safety limit. Reduce max_subpopulation, max_iter, folds, or search candidates.")
        elif algorithm_id == "quantile_reg":
            # HiGHS LP work proxy and dense design-matrix allocation bound.
            memory_bytes = rows * features * 8 * multiplier
            work = rows * features * max(1, int(params.get("max_iter", 1000))) * multiplier
            if memory_bytes > 256 * 1024 * 1024 or work > MAX_ROBUST_REGRESSION_WORK * 4:
                raise ValueError(f"QuantileRegressor estimated solver work/matrix memory ({work:,} operations, {memory_bytes:,} bytes across repeated fits) exceeds the configured safety limit. Reduce rows, features, iterations, folds, or search candidates.")
        elif algorithm_id in {"xgboost_clf", "xgboost_reg", "lightgbm_clf", "lightgbm_reg", "catboost_clf", "catboost_reg"}:
            iterations_name = "iterations" if algorithm_id.startswith("catboost_") else "n_estimators"
            iterations = int(params.get(iterations_name, 100))
            depth_name = "depth" if algorithm_id.startswith("catboost_") else "max_depth"
            depth = int(params.get(depth_name, 6))
            if depth < 0:
                depth = 16
            work = rows * features * iterations * max(1, depth) * multiplier
            # Include bounded histogram state plus multiple dense working buffers.
            histogram_bytes = rows * features * 8 * 3 + features * 255 * 8
            if work > MAX_ROBUST_REGRESSION_WORK * 4 or histogram_bytes > MAX_DENSE_TRANSFORM_BYTES:
                raise ValueError(
                    f"{algorithm_id} estimated boosting work ({work:,} units) or histogram/dense working memory "
                    f"({histogram_bytes:,} bytes) exceeds existing safety limits. Reduce rows, features, "
                    "tree iterations/depth, folds, or search candidates."
                )
        elif algorithm_id in {"ebm_clf", "ebm_reg"}:
            rounds = int(params.get("max_rounds", 500))
            bags = int(params.get("outer_bags", 4))
            work = rows * features * rounds * bags * multiplier
            memory_bytes = rows * features * 8 * 3
            if work > MAX_ROBUST_REGRESSION_WORK * 4 or memory_bytes > MAX_DENSE_TRANSFORM_BYTES:
                raise ValueError(
                    f"{algorithm_id} estimated training work ({work:,} units) or dense working memory "
                    f"({memory_bytes:,} bytes) exceeds existing safety limits. Reduce rows, features, "
                    "boosting rounds, outer bags, folds, or search candidates."
                )
        elif algorithm_id == "polynomial_reg":
            degree_values = grid.get("degree") if isinstance(grid.get("degree"), list) else [params.get("degree", 2)]
            bias_values = grid.get("include_bias") if isinstance(grid.get("include_bias"), list) else [params.get("include_bias", False)]
            interaction_values = grid.get("interaction_only") if isinstance(grid.get("interaction_only"), list) else [params.get("interaction_only", False)]
            maximum_output_features = 0
            for degree, include_bias, interaction_only in product(degree_values, bias_values, interaction_values):
                if isinstance(degree, bool) or not isinstance(degree, int) or not 2 <= degree <= 5:
                    raise ValueError("Polynomial Regression degree must be an integer from 2 to 5.")
                if not isinstance(include_bias, bool) or not isinstance(interaction_only, bool):
                    raise ValueError("Polynomial Regression include_bias and interaction_only must be booleans.")
                if interaction_only:
                    output_features = sum(math.comb(features, power) for power in range(1, min(degree, features) + 1))
                    if include_bias:
                        output_features += 1
                else:
                    output_features = math.comb(features + degree, degree)
                    if not include_bias:
                        output_features -= 1
                maximum_output_features = max(maximum_output_features, output_features)
            # PolynomialFeatures materializes a dense result and LinearRegression
            # may allocate another working matrix. Bound both before the pipeline
            # begins preprocessing or transforming any fold.
            expanded_bytes = rows * maximum_output_features * 8 * 2
            expansion_work = rows * maximum_output_features * max(1, features) * multiplier
            if expanded_bytes > MAX_GAUSSIAN_PROCESS_KERNEL_BYTES or expansion_work > MAX_GAUSSIAN_PROCESS_WORK:
                raise ValueError(
                    f"Polynomial Regression degree expansion is estimated at {maximum_output_features:,} features, "
                    f"{expanded_bytes:,} dense temporary bytes, and {expansion_work:,} aggregate work units; "
                    f"the existing limits are {MAX_GAUSSIAN_PROCESS_KERNEL_BYTES:,} bytes and "
                    f"{MAX_GAUSSIAN_PROCESS_WORK:,} work units. Reduce rows, transformed features, degree, "
                    "folds, or search candidates. Rejection occurred before polynomial transformation or estimator fitting."
                )
        elif algorithm_id in {"ridge_classifier_cv", "orthogonal_matching_pursuit_cv"}:
            alpha_values = grid.get("alphas") if algorithm_id == "ridge_classifier_cv" else None
            alpha_count = max(1, len(alpha_values)) if isinstance(alpha_values, list) and alpha_values else max(1, len(params.get("alphas", [0.1, 1.0, 10.0])))
            folds_value = params.get("cv")
            inner_folds = int(folds_value) if isinstance(folds_value, int) and not isinstance(folds_value, bool) else (min(rows, 5) if rows > 1 else 1)
            if inner_folds < 2 and rows < 2:
                raise ValueError(f"{algorithm_id} requires at least two training rows for its internal cross-validation.")
            fit_count = alpha_count * inner_folds if algorithm_id == "ridge_classifier_cv" else inner_folds
            work = rows * features * features * max(1, fit_count) * multiplier
            memory_bytes = features * features * 8 * 3
            if work > MAX_ROBUST_REGRESSION_WORK or memory_bytes > MAX_GAUSSIAN_PROCESS_KERNEL_BYTES:
                raise ValueError(f"{algorithm_id} estimated nested solver work ({work:,} operations, {memory_bytes:,} covariance bytes) exceeds the existing safety limit. Reduce rows, features, alpha candidates, or outer folds.")
        elif algorithm_id == "pls_regression":
            components = int(params.get("n_components", min(rows, features)))
            if components > min(rows, features):
                raise ValueError(f"PLSRegression n_components={components} exceeds the available training limit min(rows, features)={min(rows, features)}.")
            work = rows * features * components * max(1, features) * multiplier
            memory_bytes = features * features * 8 * 3
            if work > MAX_ROBUST_REGRESSION_WORK * 4 or memory_bytes > MAX_GAUSSIAN_PROCESS_KERNEL_BYTES:
                raise ValueError(f"PLSRegression estimated decomposition work ({work:,} operations, {memory_bytes:,} bytes) exceeds the existing safety limit. Reduce features, components, or folds.")
        elif algorithm_id == "ard_regression":
            iterations = int(params.get("max_iter", 300))
            work = rows * features * features * iterations * multiplier
            memory_bytes = features * features * 8 * 4
            if work > MAX_ROBUST_REGRESSION_WORK * 4 or memory_bytes > MAX_GAUSSIAN_PROCESS_KERNEL_BYTES:
                raise ValueError(f"ARDRegression estimated dense covariance workload ({work:,} operations, {memory_bytes:,} bytes) exceeds the existing safety limit. Reduce rows, features, iterations, or folds.")
        elif algorithm_id == "orthogonal_matching_pursuit":
            work = rows * features * features * multiplier
            if work > MAX_ROBUST_REGRESSION_WORK:
                raise ValueError(f"OrthogonalMatchingPursuit estimated decomposition work ({work:,} operations) exceeds the existing safety limit. Reduce rows, features, or folds.")
        elif algorithm_id == "isotonic_reg":
            if features != 1:
                raise ValueError("Isotonic Regression requires exactly one numeric feature after preprocessing; select one feature and avoid categorical expansion.")
        elif algorithm_id in {"radius_neighbors_clf", "radius_neighbors_reg"}:
            queries = rows
            work = rows * queries * features * multiplier
            memory_bytes = rows * queries * 8
            if work > MAX_RADIUS_NEIGHBOR_WORK or memory_bytes > 256 * 1024 * 1024:
                raise ValueError(f"{algorithm_id} worst-case radius query workload ({work:,} distance-feature operations, {memory_bytes:,} bytes) exceeds the safety limit. Reduce rows, features, folds, or search candidates.")
        elif metadata_by_id.get(algorithm_id, {}).get("id", algorithm_id) in GAUSSIAN_PROCESS_IDS:
            from core.common.gaussian_process import gaussian_process_work

            def maximum_grid_value(name, fallback):
                values = grid.get(name)
                return values if isinstance(values, list) and values else [params.get(name, fallback)]

            work = max(
                gaussian_process_work(
                    rows, features, class_count,
                    multi_class if algorithm_id == "gaussian_process_clf" else "one_vs_rest",
                    optimizer, restarts,
                )
                for multi_class in maximum_grid_value("multi_class", "one_vs_rest")
                for optimizer in maximum_grid_value("optimizer", "fmin_l_bfgs_b")
                for restarts in maximum_grid_value("n_restarts_optimizer", 0)
            ) * multiplier
            kernel_bytes = rows * rows * 8 * 3
            if work > MAX_GAUSSIAN_PROCESS_WORK or kernel_bytes > MAX_GAUSSIAN_PROCESS_KERNEL_BYTES:
                raise ValueError(
                    f"{algorithm_id} estimated Gaussian-process workload ({work:,} operations; "
                    f"{kernel_bytes:,} kernel bytes per fit, {multiplier:,} planned fits) exceeds "
                    "the safety limit. Reduce rows, transformed features, classes, optimizer restarts, "
                    "folds, or search candidates."
                )


def validate_non_supervised_resource_work(algorithms, metadata_by_id, overrides,
                                          rows, features, task_type=None, *,
                                          evaluate_trustworthiness=False):
    """Bound quadratic, iterative, and embedding work before non-supervised fits.

    These are conservative operation proxies, not elapsed-time or RSS predictions.
    Existing GP work, GP kernel-memory, and radius-neighbor limits are reused.
    """
    rows = max(1, int(rows))
    features = max(1, int(features))
    overrides = overrides or {}
    total_work = 0
    peak_pairwise_bytes = 0
    pairwise_ids = {
        "agglomerative", "dbscan", "spectral_clustering", "mean_shift", "optics",
        "hdbscan", "hdbscan_external", "pyclustering_cure", "pyclustering_rock",
        "kernel_pca", "one_class_svm", "local_outlier_factor",
        "label_propagation", "label_spreading", "affinity_propagation", "isomap",
        "locally_linear_embedding",
    }

    def integer(parameters, name, fallback, minimum=1):
        value = parameters.get(name, fallback)
        if isinstance(value, bool):
            return minimum
        try:
            return max(minimum, int(value))
        except (TypeError, ValueError, OverflowError):
            return minimum

    for configuration_id in algorithms:
        metadata = metadata_by_id.get(configuration_id, {"id": configuration_id})
        algorithm_id = metadata.get("id", configuration_id)
        parameters = {**metadata.get("default_parameters", {}), **metadata.get("parameters", {}),
                      **(overrides.get(configuration_id) or {})}
        work = 0
        if algorithm_id == "fuzzy_cmeans":
            clusters = integer(parameters, "n_clusters", 3)
            iterations = integer(parameters, "max_iter", 150)
            work = rows * features * clusters * iterations
            dense_input_bytes = rows * features * 8
            membership_bytes = rows * clusters * 8 * 4
            peak_pairwise_bytes = max(peak_pairwise_bytes, dense_input_bytes + membership_bytes)
        elif algorithm_id == "umap":
            neighbors = min(rows, integer(parameters, "n_neighbors", 15, 2))
            components = integer(parameters, "n_components", 2)
            epochs_value = parameters.get("n_epochs", "auto")
            epochs = integer(parameters, "n_epochs", 200) if epochs_value != "auto" else (200 if rows <= 10_000 else 500)
            search_work = rows * features * max(1, math.ceil(math.log2(max(2, rows)))) * 15
            layout_work = rows * neighbors * components * epochs * 4
            work = search_work + layout_work
            peak_pairwise_bytes = max(peak_pairwise_bytes, rows * features * 8 + rows * neighbors * 24 + rows * components * 8)
        elif algorithm_id == "opentsne":
            perplexity = max(0.0, float(parameters.get("perplexity", 30)))
            maximum_perplexity = (rows - 1) / 3
            if perplexity > maximum_perplexity:
                raise ValueError(
                    f"openTSNE perplexity={perplexity:g} exceeds the native no-adjustment limit "
                    f"(n_samples - 1) / 3 = {maximum_perplexity:g}; reduce perplexity or provide more rows. "
                    "This is rejected before preprocessing because openTSNE would otherwise lower the supplied value."
                )
            iterations = integer(parameters, "n_iter", 500)
            components = integer(parameters, "n_components", 2)
            neighbor_count = min(rows, 3 * perplexity)
            work = rows * features * max(1, math.ceil(math.log2(max(2, rows)))) * 10
            work += rows * neighbor_count * components * iterations * 10
            peak_pairwise_bytes = max(peak_pairwise_bytes, rows * features * 8 + rows * neighbor_count * 8 * 5 + rows * components * 8)
        elif algorithm_id == "pacmap":
            neighbors = min(rows, integer(parameters, "n_neighbors", 10, 2))
            components = integer(parameters, "n_components", 2)
            work = rows * features * max(1, math.ceil(math.log2(max(2, rows)))) * 15
            work += rows * neighbors * 450 * components * 3
            dense_bytes = rows * features * 8
            pca_bytes = features * features * 8 * 3 if parameters.get("apply_pca", True) else 0
            peak_pairwise_bytes = max(peak_pairwise_bytes, dense_bytes * 2 + rows * neighbors * 3 * 16 + rows * components * 8 + pca_bytes)
        elif algorithm_id.startswith("pyod_"):
            detector_id = algorithm_id.removeprefix("pyod_")
            dense_input_bytes = rows * features * 8
            if detector_id == "hbos":
                bins_value = parameters.get("n_bins", 10)
                bins = min(rows, 1000) if bins_value == "auto" else integer(parameters, "n_bins", 10, 2)
                work = rows * features * max(1, math.ceil(math.log2(max(2, bins))))
                scratch_bytes = features * bins * 8 * 4
            elif detector_id == "ecod":
                work = rows * features * max(1, math.ceil(math.log2(max(2, rows))))
                scratch_bytes = rows * features * 8 * 5
            elif detector_id == "cblof":
                clusters = integer(parameters, "n_clusters", 8)
                if clusters >= rows:
                    raise ValueError("PyOD CBLOF n_clusters must be smaller than the number of samples.")
                work = rows * features * clusters * 300 * 10
                scratch_bytes = dense_input_bytes * 3
            elif detector_id == "abod":
                neighbors = min(rows, integer(parameters, "n_neighbors", 5, 2))
                work = rows * rows * features + rows * neighbors * neighbors * features
                scratch_bytes = rows * neighbors * 8 * 4
            elif detector_id == "loda":
                cuts = integer(parameters, "n_random_cuts", 100)
                bins = integer(parameters, "n_bins", 10, 2)
                work = rows * features * cuts
                scratch_bytes = features * cuts * 8 + cuts * bins * 8
            elif detector_id == "knn":
                neighbors = min(rows, integer(parameters, "n_neighbors", 5, 1))
                work = rows * rows * features
                scratch_bytes = rows * neighbors * 8 * 4
            elif detector_id == "pca":
                work = rows * features * min(rows, features)
                scratch_bytes = dense_input_bytes * 3 + features * features * 8 * 2
            elif detector_id == "inne":
                estimators = integer(parameters, "n_estimators", 200)
                max_samples_value = parameters.get("max_samples", "auto")
                max_samples = min(rows, max(8, int(0.1 * rows))) if max_samples_value == "auto" else min(rows, integer(parameters, "max_samples", 8))
                work = estimators * rows * features * max_samples
                scratch_bytes = dense_input_bytes + estimators * max_samples * 8 * 2
            else:
                work = rows * features
                scratch_bytes = dense_input_bytes
            # Includes the dense adapter input, estimator scratch space, and
            # bounded retained score/label vectors for this configuration.
            peak_pairwise_bytes = max(
                peak_pairwise_bytes,
                dense_input_bytes + scratch_bytes + rows * (8 + 1),
            )
        elif algorithm_id in pairwise_ids:
            work = rows * rows * features
            if algorithm_id == "pyclustering_cure":
                work *= integer(parameters, "n_represent_points", 5)
            if algorithm_id in {"spectral_clustering", "kernel_pca"}:
                work = rows * rows * rows
            if algorithm_id in {"label_propagation", "label_spreading"}:
                work *= integer(parameters, "max_iter", 1000 if algorithm_id == "label_propagation" else 30)
            peak_pairwise_bytes = max(
                peak_pairwise_bytes,
                rows * rows * 8 * (4 if algorithm_id == "pyclustering_cure" else 3)
                + (rows * features * 8 if algorithm_id.startswith("pyclustering_") else 0),
            )
        elif algorithm_id == "pyclustering_bang":
            levels = integer(parameters, "levels", 4)
            work = rows * features * (2 ** min(levels, 12))
            peak_pairwise_bytes = max(peak_pairwise_bytes, rows * features * 8 * 2)
        elif algorithm_id == "tsne":
            iterations = integer(parameters, "max_iter", 1000)
            if parameters.get("method", "barnes_hut") == "exact":
                work = rows * rows * features * iterations
                peak_pairwise_bytes = max(peak_pairwise_bytes, rows * rows * 8 * 3)
            else:
                work = rows * features * max(1, math.ceil(math.log2(max(2, rows)))) * iterations * 10
                peak_pairwise_bytes = max(peak_pairwise_bytes, rows * rows * 8)
        if evaluate_trustworthiness and metadata.get("task_type") == "dimensionality_reduction":
            metric_rows = min(rows, 500)
            work += metric_rows * metric_rows * features
            peak_pairwise_bytes = max(peak_pairwise_bytes, metric_rows * metric_rows * 8 * 2)
        elif algorithm_id in {"gaussian_mixture", "bayesian_gaussian_mixture"}:
            work = (rows * features * features * integer(parameters, "n_components", 1)
                    * integer(parameters, "max_iter", 100)
                    * integer(parameters, "n_init", 1))
        elif algorithm_id in {"kmeans", "minibatch_kmeans"}:
            init = parameters.get("init", "k-means++")
            native_n_init = 10 if init == "random" else 1
            configured_n_init = parameters.get("n_init", native_n_init)
            # sklearn's n_init="auto" still resolves to ten starts for random
            # initialization. Count the native work rather than treating the
            # string as an invalid integer and underestimating it as one.
            n_init = native_n_init if configured_n_init == "auto" else integer(
                {"n_init": configured_n_init}, "n_init", native_n_init,
            )
            work = (rows * features * integer(parameters, "n_clusters", 8)
                    * integer(parameters, "max_iter", 300)
                    * n_init)
        elif algorithm_id == "nmf":
            work = (rows * features * integer(parameters, "n_components", 2)
                    * integer(parameters, "max_iter", 200))
        elif algorithm_id == "pca":
            components = min(rows, features, integer(parameters, "n_components", min(rows, features)))
            solver = parameters.get("svd_solver", "auto")
            if solver == "covariance_eigh" or (solver == "auto" and features <= 1000 and rows >= 10 * features):
                work = rows * features * features + features ** 3
                peak_pairwise_bytes = max(peak_pairwise_bytes, features * features * 8 * 3)
            elif solver == "randomized":
                width = min(features, components + integer(parameters, "n_oversamples", 10))
                work = rows * features * width * max(1, integer(parameters, "iterated_power", 7))
                peak_pairwise_bytes = max(peak_pairwise_bytes, (rows * width + features * width) * 8 * 2)
            else:
                work = rows * features * min(rows, features)
                peak_pairwise_bytes = max(peak_pairwise_bytes, rows * features * 8 * 2)
        elif algorithm_id == "fast_ica":
            components = min(features, integer(parameters, "n_components", features))
            work = rows * features * min(rows, features) + rows * features * components * integer(parameters, "max_iter", 200)
            peak_pairwise_bytes = max(peak_pairwise_bytes, (rows * features + features * features) * 8 * 2)
        elif algorithm_id == "factor_analysis":
            components = min(features, integer(parameters, "n_components", features))
            iterations = integer(parameters, "max_iter", 1000)
            work = rows * features * components * iterations
            peak_pairwise_bytes = max(peak_pairwise_bytes, features * features * 8 * 3)
        elif algorithm_id in {"gaussian_random_projection", "sparse_random_projection"}:
            eps = parameters.get("eps", 0.1)
            try:
                eps = float(eps)
            except (TypeError, ValueError, OverflowError):
                eps = 0.1
            eps = min(0.999999, max(1e-6, eps))
            requested = parameters.get("n_components", "auto")
            if requested == "auto":
                components = max(1, int(math.ceil(4 * math.log(max(2, rows)) / (eps * eps / 2 - eps ** 3 / 3))))
                if components > features:
                    raise ValueError(
                        f"{algorithm_id} native n_components='auto' requires {components:,} dimensions for this sample count and eps, "
                        f"exceeding the {features:,} available input features. Set an explicit supported dimension or use more input features."
                    )
            else:
                components = integer(parameters, "n_components", 2)
            # The dense matrix estimate is conservative for SparseRandomProjection;
            # it also covers the configured inverse-component retention option.
            projection_bytes = features * components * 8
            embedding_bytes = rows * components * 8
            inverse_bytes = projection_bytes if parameters.get("compute_inverse_components") else 0
            work = rows * features * components
            peak_pairwise_bytes = max(peak_pairwise_bytes, projection_bytes + embedding_bytes + inverse_bytes)
        elif algorithm_id in {"dictionary_learning", "minibatch_dictionary_learning"}:
            components = integer(parameters, "n_components", features)
            fit_iterations = integer(parameters, "max_iter", 1000)
            transform_iterations = integer(parameters, "transform_max_iter", 1000)
            work = rows * features * components * (fit_iterations + transform_iterations)
            batch = min(rows, integer(parameters, "batch_size", 256))
            peak_pairwise_bytes = max(peak_pairwise_bytes, (batch * features + components * features + rows * components) * 8 * 2)
        elif algorithm_id == "elliptic_envelope":
            work = rows * features * features * integer(parameters, "max_iter", 100) if "max_iter" in parameters else rows * features * features * 100
            peak_pairwise_bytes = max(peak_pairwise_bytes, features * features * 8 * 4)
        elif algorithm_id == "sgd_one_class_svm":
            work = rows * features * integer(parameters, "max_iter", 1000)
            peak_pairwise_bytes = max(peak_pairwise_bytes, rows * features * 8 * 2)
        elif algorithm_id == "truncated_svd":
            components = min(features, integer(parameters, "n_components", 2))
            algorithm = parameters.get("algorithm", "randomized")
            width = components + (1 if algorithm == "arpack" else integer(parameters, "n_oversamples", 10))
            work = rows * features * min(features, width) * integer(parameters, "n_iter", 5)
            peak_pairwise_bytes = max(peak_pairwise_bytes, (rows * min(features, width) + features * min(features, width)) * 8 * 2)
        elif algorithm_id == "incremental_pca":
            components = min(rows, features, integer(parameters, "n_components", min(rows, features)))
            requested_batch = parameters.get("batch_size")
            batch_size = min(rows, integer(parameters, "batch_size", 5 * features)) if requested_batch is not None else min(rows, 5 * features)
            batch_size = max(components, batch_size)
            remainder = rows % batch_size
            if remainder and remainder < components and batch_size < rows:
                batch_size = min(rows, batch_size + remainder)
            work = rows * features * min(batch_size, features) + rows * features * components
            batch_bytes = batch_size * features * 8 * 2
            embedding_bytes = rows * components * 8
            peak_pairwise_bytes = max(peak_pairwise_bytes, batch_bytes + embedding_bytes)
        elif algorithm_id == "bisecting_kmeans":
            clusters = integer(parameters, "n_clusters", 8)
            n_init = integer(parameters, "n_init", 1)
            iterations = integer(parameters, "max_iter", 300)
            work = rows * features * max(1, clusters - 1) * iterations * n_init
            peak_pairwise_bytes = max(peak_pairwise_bytes, rows * features * 8 * 2)
        elif algorithm_id == "self_training":
            base_fits = integer(parameters, "max_iter", 10) + 1
            tree_count = integer(parameters, "base_n_estimators", 100)
            work = (rows * features * tree_count * base_fits
                    * max(1, math.ceil(math.log2(max(2, rows)))))
        elif algorithm_id in {"linear_autoencoder", "linear_contrastive"}:
            work = (rows * features * integer(parameters, "embedding_dim", min(8, features))
                    * integer(parameters, "epochs", 100))
        elif algorithm_id == "isolation_forest":
            samples = min(rows, integer(parameters, "max_samples", 256))
            work = (integer(parameters, "n_estimators", 100) * samples * features
                    * max(1, math.ceil(math.log2(max(2, samples)))))

        if metadata.get("task_type") == "dimensionality_reduction":
            output_components = integer(parameters, "n_components", min(2, features))
            if algorithm_id in {"gaussian_random_projection", "sparse_random_projection"} and parameters.get("n_components") == "auto":
                eps = min(0.999999, max(1e-6, float(parameters.get("eps", 0.1))))
                output_components = max(1, int(math.ceil(4 * math.log(max(2, rows)) / (eps * eps / 2 - eps ** 3 / 3))))
            # Embeddings are retained in result artifacts, so bound their dense
            # output footprint before any estimator allocation or fit.
            peak_pairwise_bytes = max(peak_pairwise_bytes, rows * output_components * 8)

        # Silhouette is computed after a clustering fit and has quadratic pair work.
        if task_type == "clustering":
            work += rows * rows * features
            peak_pairwise_bytes = max(peak_pairwise_bytes, rows * rows * 8)
        total_work += work

    if peak_pairwise_bytes > MAX_GAUSSIAN_PROCESS_KERNEL_BYTES:
        if task_type == "clustering":
            raise ValueError(
                f"The selected clustering workload may require {peak_pairwise_bytes:,} bytes of pairwise temporary storage; "
                f"the existing pairwise memory limit is {MAX_GAUSSIAN_PROCESS_KERNEL_BYTES:,} bytes. "
                "Reduce rows or features, or choose a lower-memory method."
            )
        raise ValueError(
            f"The selected non-supervised workload may require {peak_pairwise_bytes:,} bytes of temporary working memory; "
            f"the existing dense temporary-memory limit is {MAX_GAUSSIAN_PROCESS_KERNEL_BYTES:,} bytes. Reduce rows, "
            "features, components, batch size, or choose a lower-memory method."
        )
    if total_work > MAX_GAUSSIAN_PROCESS_WORK:
        raise ValueError(
            f"The selected non-supervised workload is estimated at {total_work:,} operations, above the existing "
            f"{MAX_GAUSSIAN_PROCESS_WORK:,}-operation safety limit. Reduce rows, features, iterations, or selected algorithms."
        )
    return {"estimated_work": total_work, "pairwise_bytes": peak_pairwise_bytes}


def _preprocessing_work_per_fit(options, rows, numeric_features, categorical_features,
                                categorical_cardinalities=None):
    options = options or {}
    numeric_features = max(1, int(numeric_features))
    categorical_features = max(0, int(categorical_features))
    numeric_imputation = options.get("numeric_imputation", "median")
    if numeric_imputation == "knn":
        work = int(rows) ** 2 * numeric_features
        if int(rows) > 2500 or work > 100_000_000:
            raise ValueError("KNN imputation is limited to 2,500 rows and 100 million distance-feature operations per fit.")
        units = work / 1_000_000
    elif numeric_imputation == "iterative":
        iterations = int(options.get("imputation_max_iter", 5))
        work = int(rows) * numeric_features ** 3 * iterations
        if work > 200_000_000:
            raise ValueError("Iterative imputation exceeds 200 million estimated operations per fit.")
        units = work / 1_000_000
    else:
        units = 0.0
    encoding = options.get("encoding", "onehot")
    if encoding == "target" and categorical_features:
        units += int(rows) * categorical_features * int(options.get("target_encoder_cv", 5)) / 1_000_000
    if encoding == "hashing" and categorical_features:
        units += int(rows) * int(options.get("hashing_features", 256)) / 1_000_000
    if options.get("discretization") == "kmeans":
        units += int(rows) * numeric_features * int(options.get("discretization_bins", 5)) * 5 / 1_000_000
    numeric_transform = options.get("numeric_transform", "none")
    if numeric_transform == "quantile":
        quantile_rows = min(int(rows), 100_000)
        quantile_rank_work = int(rows) * numeric_features * max(1, math.ceil(math.log2(max(2, quantile_rows))))
        units += quantile_rank_work / 1_000_000
    elif numeric_transform == "power":
        units += int(rows) * numeric_features * 20 / 1_000_000
    if options.get("clip_quantile", 0) > 0 or options.get("row_normalization", "none") != "none":
        units += int(rows) * numeric_features / 1_000_000
    if options.get("missing_indicators") is True:
        units += int(rows) * (numeric_features + categorical_features) / 1_000_000
    extraction = options.get("feature_extraction", "none")
    if encoding == "onehot":
        category_cap = min(1000, max(2, int(options.get("max_categories", 1000))))
        category_width = (
            sum(min(category_cap, max(1, int(value))) for value in categorical_cardinalities)
            if categorical_cardinalities is not None else categorical_features * category_cap
        )
    elif encoding == "hashing":
        category_width = int(options.get("hashing_features", 256)) if categorical_features else 0
    else:
        category_width = categorical_features
    input_width = numeric_features + category_width
    if options.get("missing_indicators") is True:
        input_width += numeric_features + categorical_features
    if extraction == "polynomial":
        degree = int(options.get("polynomial_degree", 2))
        if options.get("polynomial_interaction_only") is True:
            output_width = sum(math.comb(input_width, order) for order in range(1, min(degree, input_width) + 1))
        else:
            output_width = math.comb(input_width + degree, degree) - 1
        if output_width > MAX_TRANSFORMED_FEATURES:
            raise ValueError(
                f"Polynomial preprocessing would create up to {output_width} features; "
                f"the existing limit is {MAX_TRANSFORMED_FEATURES}. Reduce degree or categorical caps."
            )
        dense_bytes = int(rows) * output_width * 8
        if dense_bytes > MAX_DENSE_TRANSFORM_BYTES:
            raise ValueError("Polynomial preprocessing may exceed the existing 512 MiB dense temporary-memory limit.")
        units += int(rows) * output_width / 1_000_000
    elif extraction in {"pca", "truncated_svd"}:
        components = int(options.get("feature_components", 2))
        if components > input_width or (extraction == "pca" and components > int(rows)):
            raise ValueError(f"{extraction} feature_components exceed the estimated training matrix dimensions.")
        output_bytes = int(rows) * components * 8
        input_bytes = int(rows) * input_width * 8 if extraction == "pca" else 0
        if input_bytes + output_bytes > MAX_DENSE_TRANSFORM_BYTES:
            raise ValueError(f"{extraction} preprocessing may exceed the existing 512 MiB dense memory limit.")
        units += int(rows) * input_width * components / 1_000_000
    return units


def estimated_preprocessing_work(algorithms, outer_splits, minimum_training_samples,
                                 optimization=None, preprocessing=None,
                                 numeric_features=1, categorical_features=0,
                                 categorical_cardinalities=None):
    per_fit = _preprocessing_work_per_fit(
        preprocessing, minimum_training_samples, numeric_features, categorical_features,
        categorical_cardinalities,
    )
    spaces = optimization.get("parameter_spaces", {}) if optimization else {}
    total = 0.0
    for algorithm_id in algorithms:
        grid = spaces.get(algorithm_id)
        if not grid:
            fit_count = outer_splits
        else:
            candidates = candidate_count(optimization["method"], grid, optimization["n_iter"])
            evaluations = successive_halving_candidate_fits(candidates) if optimization["method"].startswith("successive_halving") else candidates
            fit_count = (evaluations * optimization["cv"] + 1) * outer_splits
        total += fit_count * per_fit
    if total > MAX_TOTAL_PREPROCESSING_WORK_UNITS:
        raise ValueError(
            f"Selected preprocessing and evaluation settings estimate {math.ceil(total)} million preprocessing work units; "
            f"the request limit is {MAX_TOTAL_PREPROCESSING_WORK_UNITS} million. Reduce folds, search candidates, or imputation cost."
        )
    return round(total, 2)


def estimated_permutation_work(algorithms, test_sizes, feature_count, requested=False,
                               optimization=None):
    """Bound held-out scoring calls for the optional 3-repeat permutation analysis."""
    if not requested or int(feature_count) > 200:
        return 0
    spaces = optimization.get("parameter_spaces", {}) if optimization else {}
    per_feature_work = 1 + 3 * max(1, int(feature_count))
    total = sum(min(int(rows), 300) * per_feature_work for rows in test_sizes) * sum(
        not bool(spaces.get(algorithm_id)) for algorithm_id in algorithms
    )
    if total > MAX_TOTAL_EXPLANATION_PREDICTIONS:
        raise ValueError(
            f"Permutation importance estimates {total} held-out prediction evaluations; "
            f"the per-request limit is {MAX_TOTAL_EXPLANATION_PREDICTIONS}. Reduce algorithms, folds, or selected features."
        )
    return int(total)


def validate_optimization(config, algorithms, outer_splits, minimum_training_samples,
                          fit_costs=None, task=None):
    if config in (None, {}, False):
        return None
    if not isinstance(config, dict):
        raise ValueError("optimization must be a JSON object.")
    method = config.get("method")
    if method not in SEARCH_CLASSES:
        raise ValueError("optimization.method must be grid_search, random_search, successive_halving_grid, or successive_halving_random.")
    try:
        cv = int(config.get("cv", 3))
    except (TypeError, ValueError):
        raise ValueError("optimization.cv must be an integer from 2 to 10.")
    if isinstance(config.get("cv", 3), bool) or not 2 <= cv <= 10:
        raise ValueError("optimization.cv must be an integer from 2 to 10.")
    if cv > minimum_training_samples:
        raise ValueError("optimization.cv cannot exceed the smallest outer training fold.")
    try:
        n_iter = int(config.get("n_iter", 10))
    except (TypeError, ValueError):
        raise ValueError("optimization.n_iter must be an integer from 1 to 100.")
    if isinstance(config.get("n_iter", 10), bool) or not 1 <= n_iter <= MAX_SEARCH_CANDIDATES:
        raise ValueError("optimization.n_iter must be an integer from 1 to 100.")
    spaces = config.get("parameter_spaces")
    if not isinstance(spaces, dict) or not spaces:
        raise ValueError("optimization.parameter_spaces must map algorithm IDs to parameter grids.")
    if set(spaces) - set(algorithms):
        raise ValueError("optimization.parameter_spaces contains an algorithm that is not selected.")
    for algorithm_id, grid in spaces.items():
        if not isinstance(grid, dict) or not grid:
            raise ValueError(f"Optimization requires a non-empty parameter space for {algorithm_id}.")
        if any(not isinstance(key, str) or not key for key in grid):
            raise ValueError(f"Optimization parameter names for {algorithm_id} must be non-empty strings.")
        if any(not isinstance(values, list) or not values or len(values) > 20 for values in grid.values()):
            raise ValueError(f"Each optimization parameter for {algorithm_id} needs 1 to 20 candidate values.")
        candidates = math.prod(len(values) for values in grid.values())
        if method in {"random_search", "successive_halving_random"}:
            candidates = min(candidates, n_iter)
        if candidates > MAX_SEARCH_CANDIDATES:
            raise ValueError(f"The search space for {algorithm_id} exceeds the 100-candidate limit.")
        candidate_evaluations = (
            successive_halving_candidate_fits(candidates)
            if method.startswith("successive_halving") else candidates
        )
        unit_cost = (fit_costs or {}).get(algorithm_id, 1)
        estimated_fits = (candidate_evaluations * cv + 1) * outer_splits * unit_cost
        if estimated_fits > MAX_SEARCH_FITS_PER_MODEL:
            raise ValueError(
                f"The requested optimization for {algorithm_id} estimates {estimated_fits} estimator-fit units; "
                f"the per-model limit is {MAX_SEARCH_FITS_PER_MODEL}."
            )
    scoring = config.get("scoring")
    if scoring is not None and not isinstance(scoring, str):
        raise ValueError("optimization.scoring must be a scikit-learn scorer name or null.")
    if scoring is not None:
        try:
            get_scorer(scoring)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"optimization.scoring is not a registered scikit-learn scorer: {scoring}.") from exc
        classification_names = {
            "accuracy", "balanced_accuracy", "roc_auc", "average_precision", "neg_log_loss",
            "neg_brier_score",
            "f1", "f1_micro", "f1_macro", "f1_weighted", "f1_samples",
            "precision", "precision_micro", "precision_macro", "precision_weighted", "precision_samples",
            "recall", "recall_micro", "recall_macro", "recall_weighted", "recall_samples",
            "jaccard", "jaccard_micro", "jaccard_macro", "jaccard_weighted", "jaccard_samples",
            "top_k_accuracy", "matthews_corrcoef",
        }
        regression_only = scoring.startswith((
            "r2", "explained_variance", "neg_mean", "neg_root_mean", "neg_median_absolute_error",
            "neg_max_error", "neg_mean_poisson_deviance", "neg_mean_gamma_deviance", "d2_",
        ))
        classification_only = (
            scoring in classification_names
            or scoring.startswith(("roc_auc", "average_precision", "f1_", "precision_", "recall_", "jaccard_", "top_k_accuracy"))
        )
        if task == "classification" and regression_only:
            raise ValueError(f"optimization.scoring '{scoring}' is a regression scorer and cannot be used for classification.")
        if task == "regression" and classification_only:
            raise ValueError(f"optimization.scoring '{scoring}' is a classification scorer and cannot be used for regression.")
    return {**config, "method": method, "cv": cv, "n_iter": n_iter,
            "scoring": scoring, "parameter_spaces": spaces}


def candidate_count(method, grid, n_iter):
    combinations = math.prod(len(values) for values in grid.values())
    if method in {"random_search", "successive_halving_random"}:
        return min(combinations, n_iter)
    return combinations


def estimated_total_model_fits(algorithms, outer_splits, optimization=None, fit_costs=None):
    if len(algorithms) > MAX_SELECTED_ALGORITHMS:
        raise ValueError(f"A benchmark request is limited to {MAX_SELECTED_ALGORITHMS} selected algorithms.")
    if outer_splits < 1:
        raise ValueError("A benchmark request must contain at least one evaluation split.")
    spaces = optimization.get("parameter_spaces", {}) if optimization else {}
    fit_costs = fit_costs or {}
    total = 0
    for algorithm_id in algorithms:
        unit_cost = fit_costs.get(algorithm_id, 1)
        grid = spaces.get(algorithm_id)
        if not grid:
            total += outer_splits * unit_cost
            continue
        candidates = candidate_count(optimization["method"], grid, optimization["n_iter"])
        candidate_evaluations = (
            successive_halving_candidate_fits(candidates)
            if optimization["method"].startswith("successive_halving") else candidates
        )
        total += (candidate_evaluations * optimization["cv"] + 1) * outer_splits * unit_cost
    return total


def make_search(config, estimator, grid, cv, random_state, scoring):
    search_class = SEARCH_CLASSES[config["method"]]
    options = {
        "estimator": estimator,
        "scoring": scoring,
        "cv": cv,
        "n_jobs": 1,
        "refit": True,
        "error_score": "raise",
        "return_train_score": False,
    }
    if config["method"] == "random_search":
        options["param_distributions"] = grid
        options["n_iter"] = config["n_iter"]
        options["random_state"] = random_state
    elif config["method"] == "successive_halving_random":
        options["param_distributions"] = grid
        options["n_candidates"] = config["n_iter"]
        options["random_state"] = random_state
    else:
        options["param_grid"] = grid
    return search_class(**options)


def inner_cv_for(evaluation_method, splits, random_state, gap=0):
    if evaluation_method in {"group_kfold", "group_shuffle_split", "leave_one_group_out", "leave_p_groups_out"}:
        return GroupKFold(n_splits=splits), True
    if evaluation_method == "stratified_group_kfold":
        return StratifiedGroupKFold(n_splits=splits, shuffle=True, random_state=random_state), True
    if evaluation_method == "time_series_split":
        return TimeSeriesSplit(n_splits=splits, gap=gap), False
    return splits, False


def validate_inner_cv_splits(optimization, outer_splits, y, task, evaluation_method,
                             groups=None, gap=0, random_state=42):
    """Fail before model fitting if any outer training partition cannot support inner CV."""
    if not optimization:
        return
    cv = optimization["cv"]
    group_methods = {"group_kfold", "stratified_group_kfold", "group_shuffle_split",
                     "leave_one_group_out", "leave_p_groups_out"}
    y_values = np.asarray(y)
    if (task == "classification" and len(np.unique(y_values)) > 2 and
            optimization.get("scoring") in {"roc_auc", "average_precision"}):
        raise ValueError(
            f"Inner search scoring '{optimization['scoring']}' requires binary classification; "
            "choose a multiclass ROC AUC scorer or another supported scoring method."
        )
    group_values = None if groups is None else np.asarray(groups)
    for fold_number, (train_indices, _) in enumerate(outer_splits, 1):
        outer_y = y_values[train_indices]
        if evaluation_method in group_methods:
            outer_groups = group_values[train_indices]
            group_count = len(np.unique(outer_groups))
            if group_count < cv:
                raise ValueError(
                    f"Inner group CV with {cv} folds requires at least {cv} training groups; "
                    f"outer fold {fold_number} has {group_count}."
                )
            inner_splitter, needs_groups = inner_cv_for(
                evaluation_method, cv, random_state, gap
            )
            inner_splits = inner_splitter.split(
                np.arange(len(outer_y)), outer_y, outer_groups
            ) if needs_groups else inner_splitter.split(np.arange(len(outer_y)), outer_y)
        elif evaluation_method == "time_series_split":
            try:
                inner_splits = list(TimeSeriesSplit(n_splits=cv, gap=gap).split(np.arange(len(outer_y))))
            except ValueError as exc:
                raise ValueError(
                    f"Inner TimeSeriesSplit with {cv} folds and gap {gap} is not valid "
                    f"inside outer fold {fold_number}: {exc}"
                ) from exc
        elif task == "classification":
            classes, counts = np.unique(outer_y, return_counts=True)
            smallest_class = int(counts.min()) if len(counts) else 0
            if smallest_class < cv:
                insufficient = ", ".join(
                    f"{str(label)!r}: {int(count)}" for label, count in zip(classes, counts)
                    if count < cv
                )
                raise ValueError(
                    f"Inner stratified CV for search with {cv} folds requires at least {cv} rows per class; "
                    f"outer fold {fold_number} has insufficient classes ({insufficient}). Maximum feasible "
                    f"inner folds for this outer training partition are {smallest_class}. Reduce search CV or outer folds."
                )
            inner_splits = StratifiedKFold(n_splits=cv).split(np.arange(len(outer_y)), outer_y)
        elif len(train_indices) < cv:
            raise ValueError(f"Inner CV with {cv} folds exceeds outer fold {fold_number}'s training rows.")
        else:
            inner_splits = KFold(n_splits=cv).split(np.arange(len(outer_y)))

        if task == "classification":
            outer_classes = set(np.unique(outer_y).tolist())
            scoring = optimization.get("scoring") or "accuracy"
            for inner_number, (inner_train, inner_test) in enumerate(inner_splits, 1):
                if set(np.unique(outer_y[inner_train]).tolist()) != outer_classes:
                    raise ValueError(
                        f"Inner CV training partition {inner_number} in outer fold {fold_number} "
                        "does not contain every target class."
                    )
                if scoring.startswith("roc_auc") and set(np.unique(outer_y[inner_test]).tolist()) != outer_classes:
                    raise ValueError(
                        f"Inner CV scoring '{scoring}' in outer fold {fold_number} requires every target class "
                        f"in each inner validation partition; partition {inner_number} is missing a class."
                    )


def validate_scoring_target(optimization, target, task):
    if not optimization or task != "regression":
        return
    scoring = optimization.get("scoring")
    values = np.asarray(target, dtype=float)
    if scoring in {"neg_mean_squared_log_error", "neg_mean_poisson_deviance"} and np.any(values < 0):
        raise ValueError(f"Inner search scoring '{scoring}' requires non-negative regression targets.")
    if scoring == "neg_mean_gamma_deviance" and np.any(values <= 0):
        raise ValueError("Inner search scoring 'neg_mean_gamma_deviance' requires strictly positive regression targets.")


def bounded_dense(matrix, limit_bytes=512 * 1024 * 1024):
    if not sparse.issparse(matrix):
        return matrix
    estimated_bytes = int(matrix.shape[0]) * int(matrix.shape[1]) * np.dtype(matrix.dtype).itemsize
    if estimated_bytes > limit_bytes:
        raise ValueError("GaussianNB search preprocessing would exceed the 512 MiB dense-matrix limit.")
    return matrix.toarray()
