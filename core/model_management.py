"""Final supervised model fitting and inference without changing benchmark results."""

from __future__ import annotations

import math
import time
import importlib
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import scipy
from sklearn.model_selection import (
    GroupKFold, KFold, PredefinedSplit, StratifiedGroupKFold, StratifiedKFold,
    TimeSeriesSplit,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

import model_store
from algorithms.supervised.classification import get_classifier
from algorithms.supervised.regression import get_regressor
from benchmark import (
    MAX_CLASSIFICATION_TARGET_CLASSES,
    _estimated_transformed_feature_count, _normalize_estimator_search_grid,
    _sample_benchmark_rows, _selected_feature_names,
    _validate_qda_fold, bounded_dense,
)
from core.common.optimization import (
    MAX_GAUSSIAN_PROCESS_KERNEL_BYTES, MAX_GAUSSIAN_PROCESS_WORK,
    candidate_count, estimated_preprocessing_work, estimated_total_model_fits, make_search,
    model_fit_costs, successive_halving_candidate_fits, validate_optimization,
    validate_scoring_target, validate_workload_confirmation,
    validate_specialized_estimator_work,
)
from core.common.preprocessing import make_feature_selector, make_preprocessor
from core.common.precomputed_kernel import validate_kernel_frame, validate_precomputed_preprocessing
from core.common.random_state import read_random_state
from core.discovery import discover, load_algorithm
from core.model_inspection import capabilities as fitted_inspection_capabilities
from core.background_jobs import progress as job_progress
from core.parameter_validation import (
    validate_algorithm_parameters, validate_parameter_grid,
    validate_target_parameter_constraints,
)
from core.common.resource_limits import bound_estimator_jobs


_GROUP_METHODS = {
    "group_kfold", "stratified_group_kfold", "group_shuffle_split",
    "leave_one_group_out", "leave_p_groups_out",
}
_TIME_METHODS = {"time_series_split"}
_SPLIT_METHODS = {"predefined_split"}
MAX_INFERENCE_ROWS = 2_000
MAX_INFERENCE_COLUMNS = 200
MAX_INFERENCE_RESPONSE_BYTES = 4 * 1024 * 1024
MAX_SINGLE_VALUE_LENGTH = 10_000


def _json_value(value: Any):
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("The fitted model produced a non-finite numeric value; no JSON prediction was returned.")
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return str(value)


def _json_parameters(parameters):
    """Preserve unbounded native defaults as explicit JSON-safe strings."""
    result = {}
    for name, value in parameters.items():
        if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
            result[name] = "Infinity" if float(value) > 0 else "-Infinity" if float(value) < 0 else "NaN"
        elif isinstance(value, np.generic):
            result[name] = value.item()
        else:
            result[name] = value
    return result


def capabilities():
    items = []
    for info in discover()["algorithms"]:
        implementation = info.get("implementation_metadata") or {}
        module_name = implementation.get("module")
        class_name = implementation.get("class")
        native_predict = False
        native_transform = False
        anomaly_scoring = False
        transductive = False
        probability = False
        decision_score = False
        estimator = None
        external_supervised = (
            info.get("origin") == "external"
            and info.get("learning_paradigm") == "supervised"
            and info.get("task_type") in {"classification", "regression"}
            and info.get("implementation_status") == "implemented"
            and info.get("availability") == "available"
            and info.get("id") in {
                "xgboost_clf", "xgboost_reg", "lightgbm_clf", "lightgbm_reg",
                "catboost_clf", "catboost_reg", "ebm_clf", "ebm_reg",
            }
        )
        supervised_supported = (
            info.get("learning_paradigm") == "supervised"
            and info.get("task_type") in {"classification", "regression"}
            and info.get("implementation_status") == "implemented"
            and info.get("availability") == "available"
        )
        if supervised_supported and not external_supervised:
            try:
                params = {**info.get("default_parameters", {}), **info.get("parameters", {})}
                if info.get("preprocessing_mode") == "stacking":
                    _, module = load_algorithm(info["id"])
                    estimator, _scale = module.create_model_with_context(params, ["__probe_numeric__"], [], {})
                elif info["task_type"] == "classification":
                    estimator, _scale = get_classifier(info["id"], params)
                else:
                    estimator, _scale = get_regressor(info["id"], params)
            except (AttributeError, ImportError, ValueError, TypeError, KeyError):
                estimator = None
        if module_name and class_name and not external_supervised:
            try:
                cls = type(estimator) if estimator is not None else None
                if cls is None:
                    if module_name and not any(marker in module_name for marker in ("Pipeline:", ",")) and "(" not in class_name:
                        module = importlib.import_module(module_name)
                        cls = getattr(module, class_name.split(".")[-1], None)
                    else:
                        _, module = load_algorithm(info["id"])
                        cls = getattr(module, class_name.split(".")[-1], None)
                if cls is not None:
                    native_predict = callable(getattr(cls, "predict", None))
                    native_transform = callable(getattr(cls, "transform", None))
                    anomaly_scoring = callable(getattr(cls, "score_samples", None)) or (
                        info.get("task_type") == "anomaly_detection"
                        and callable(getattr(cls, "decision_function", None))
                    )
                    transductive = info["learning_paradigm"] == "unsupervised" and not native_predict and not native_transform and not anomaly_scoring
                    probability = callable(getattr(estimator or cls, "predict_proba", None))
                    decision_score = callable(getattr(estimator or cls, "decision_function", None))
            except (AttributeError, ImportError, ValueError, TypeError):
                pass
        if external_supervised:
            native_predict = implementation.get("implementation") == "native"
            probability = info.get("task_type") == "classification"
        supported = supervised_supported and (
            external_supervised or (estimator is not None and callable(getattr(estimator, "predict", None)))
        )
        items.append({
            "id": info["id"],
            "algorithm_id": info["id"],
            "algorithm_name": info["name"],
            "learning_paradigm": info["learning_paradigm"],
            "task": info.get("task_type"),
            "availability": info.get("availability"),
            "availability_reason": info.get("availability_reason"),
            "implementation": implementation,
            "inspection_capabilities": fitted_inspection_capabilities(info),
            "default_parameters": info.get("default_parameters", {}) if supported else {},
            "parameters": info.get("parameters", {}) if supported else {},
            "native_predict_method": native_predict and implementation.get("implementation") == "native",
            "predict_method_supported": bool(estimator is not None and callable(getattr(estimator, "predict", None))) or native_predict or external_supervised,
            "native_transform_method": native_transform and implementation.get("implementation") == "native",
            "native_probability_method": probability and implementation.get("implementation") == "native",
            "anomaly_scoring_method": anomaly_scoring,
            "transductive_only": transductive,
            "model_export_supported": supported,
            "prediction_supported": supported,
            "probability_supported": supported and probability,
            "decision_score_supported": supported and info.get("task_type") == "classification" and decision_score,
            "transformation_supported": False,
            "limitations": None if supported else (info.get("availability_reason") or "Model Manager supports available supervised classification/regression estimators with a compatible estimator contract."),
        })
    return items


def _row_limit(config):
    value = config.get("max_rows")
    if value in (None, "", "All rows"):
        return None
    raw = config.get("custom_max_rows") if value == "Custom" else value
    try:
        rows = int(raw)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Final model row limit must be All rows or a positive whole number.")
    if isinstance(raw, bool) or str(raw).strip() != str(rows) or rows < 1:
        raise ValueError("Final model row limit must be All rows or a positive whole number.")
    return rows


def _validate_polynomial_prediction_work(estimator, rows, work_multiplier=1):
    """Bound a fitted PolynomialFeatures stage before Pipeline.predict transforms rows."""
    if not isinstance(estimator, Pipeline):
        return
    model = estimator.named_steps.get("model")
    if not isinstance(model, Pipeline):
        return
    polynomial = model.named_steps.get("polynomial")
    if polynomial is None:
        return
    preprocessor = estimator.named_steps.get("preprocessor")
    if preprocessor is None or not callable(getattr(preprocessor, "get_feature_names_out", None)):
        raise ValueError("Cannot safely estimate Polynomial Regression prediction width from the fitted preprocessing pipeline.")
    width = len(preprocessor.get_feature_names_out())
    selector = estimator.named_steps.get("selector")
    if selector is not None and callable(getattr(selector, "get_support", None)):
        width = int(np.count_nonzero(selector.get_support()))
    degree = int(polynomial.degree)
    if polynomial.interaction_only:
        expanded = sum(math.comb(width, order) for order in range(1, min(width, degree) + 1))
        expanded += int(bool(polynomial.include_bias))
    else:
        expanded = math.comb(width + degree, degree) - int(not polynomial.include_bias)
    temporary_bytes = max(1, int(rows)) * expanded * 8 * 2
    work = max(1, int(rows)) * expanded * max(1, width) * max(1, int(work_multiplier))
    if temporary_bytes > MAX_GAUSSIAN_PROCESS_KERNEL_BYTES or work > MAX_GAUSSIAN_PROCESS_WORK:
        raise ValueError(
            f"Polynomial Regression prediction expands to {expanded:,} features and is estimated at "
            f"{temporary_bytes:,} dense temporary bytes and {work:,} work units, exceeding existing server limits. "
            "Reduce batch rows or use a lower-degree configuration."
        )


def _prepare_training_data(frame, config, *, precomputed_kernel=False):
    task = config.get("task")
    if task not in {"classification", "regression"}:
        raise ValueError("Final model training supports classification and regression.")
    roles = config.get("roles")
    if not isinstance(roles, dict):
        raise ValueError("The reviewed configuration must include feature and target roles.")
    target_roles = {"target", "target_clf"} if task == "classification" else {"target", "target_reg"}
    all_targets = [column for column in frame.columns if roles.get(column) in {"target", "target_clf", "target_reg"}]
    targets = [column for column in frame.columns if roles.get(column) in target_roles]
    if len(all_targets) != 1 or len(targets) != 1:
        raise ValueError("Assign exactly one target column for the selected supervised task.")
    target = targets[0]
    numeric = [column for column in frame.columns if roles.get(column) == "num" and column != target]
    categorical = [column for column in frame.columns if roles.get(column) == "cat" and column != target]
    features = numeric + categorical
    kernel_ids = [column for column in frame.columns if roles.get(column) == "kernel_id"]
    kernel_columns = [column for column in frame.columns if roles.get(column) == "kernel"]
    if precomputed_kernel:
        if features:
            raise ValueError("Precomputed kernel training cannot include ordinary num/cat features.")
        if _row_limit(config) is not None:
            raise ValueError("Row sampling is unavailable for a precomputed kernel model because it breaks reference identity and ordering.")
        if frame[target].isna().any():
            raise ValueError("Precomputed kernel final training requires a valid target for every matrix row.")
        columns = list(dict.fromkeys(kernel_ids + kernel_columns + [target]))
        data = frame.loc[:, columns].copy()
        _sample_ids, features, _matrix = validate_kernel_frame(data, roles)
    if (not features and not precomputed_kernel) or len(features) > MAX_INFERENCE_COLUMNS:
        raise ValueError(f"Final model training requires 1 to {MAX_INFERENCE_COLUMNS} selected features.")
    evaluation_method = config.get("evaluation_method", "stratified_kfold" if task == "classification" else "kfold")
    row_limit = _row_limit(config)
    group_columns = [column for column, role in roles.items() if role == "group"]
    time_columns = [column for column, role in roles.items() if role == "time"]
    split_columns = [column for column, role in roles.items() if role == "split"]
    if precomputed_kernel and evaluation_method in _GROUP_METHODS | _TIME_METHODS | _SPLIT_METHODS | {"external_test"}:
        raise ValueError("Precomputed kernel final training supports K-Fold, Stratified K-Fold, and Holdout only; group, temporal, predefined, and external-test tuning need a separately aligned cross-kernel matrix.")
    required = (_GROUP_METHODS, _TIME_METHODS, _SPLIT_METHODS)
    if any(evaluation_method in methods for methods in required) and row_limit is not None:
        raise ValueError("Row limits are disabled for group, temporal, and predefined evaluation; use all rows to preserve those semantics.")
    auxiliary = []
    if evaluation_method in _GROUP_METHODS:
        if len(group_columns) != 1: raise ValueError("Group-based final tuning requires exactly one group feature role.")
        auxiliary = group_columns
    elif evaluation_method in _TIME_METHODS:
        if len(time_columns) != 1: raise ValueError("Time-ordered final tuning requires exactly one time feature role.")
        auxiliary = time_columns
    elif evaluation_method in _SPLIT_METHODS:
        if len(split_columns) != 1: raise ValueError("Predefined final tuning requires exactly one split feature role.")
        auxiliary = split_columns
    if not precomputed_kernel:
        columns = list(dict.fromkeys(features + [target] + auxiliary))
        data = frame.loc[:, columns].dropna(subset=[target] + auxiliary).copy()
    if task == "regression":
        target_values = pd.to_numeric(data[target], errors="coerce")
        data = data.loc[target_values.notna() & np.isfinite(target_values.to_numpy(dtype=float))].copy()
        data[target] = target_values.loc[data.index]
    if evaluation_method in _TIME_METHODS:
        data = data.sort_values(time_columns[0], kind="stable")
    if data.empty:
        raise ValueError("The selected training dataset has no rows with valid target values.")
    seed = read_random_state(config)
    raw_folds = config.get("n_splits", config.get("folds", 5))
    try: folds = int(raw_folds)
    except (TypeError, ValueError): folds = 5
    if precomputed_kernel:
        sampling = {"strategy": "all_rows", "rows_used": len(data)}
    else:
        data, sampling = _sample_benchmark_rows(data, target, task, row_limit, seed, evaluation_method, folds)
    if task == "classification" and data[target].nunique() < 2:
        raise ValueError("Classification requires at least two target classes in the final training dataset.")
    if task == "classification" and data[target].nunique() > MAX_CLASSIFICATION_TARGET_CLASSES:
        raise ValueError(f"Classification target exceeds the {MAX_CLASSIFICATION_TARGET_CLASSES:,}-class safety limit. Review whether the selected target is an identifier or continuous value.")
    return data, target, task, features, numeric, categorical, group_columns, time_columns, split_columns, sampling, seed


def _final_cv_splits(y, task, optimization, evaluation_method, groups, times, split_values, seed, gap):
    cv = optimization["cv"]
    n = len(y)
    if evaluation_method in _GROUP_METHODS:
        if groups is None or len(np.unique(groups)) < cv:
            raise ValueError(f"Final hyperparameter selection needs at least {cv} distinct training groups.")
        splitter = (
            StratifiedGroupKFold(n_splits=cv, shuffle=True, random_state=seed)
            if evaluation_method == "stratified_group_kfold"
            else GroupKFold(n_splits=cv)
        )
        splits = list(splitter.split(np.zeros(n), y, groups))
        method = splitter.__class__.__name__
    elif evaluation_method in _TIME_METHODS:
        splits = list(TimeSeriesSplit(n_splits=cv, gap=gap).split(np.zeros(n)))
        method = "TimeSeriesSplit"
    elif evaluation_method in _SPLIT_METHODS:
        splitter = PredefinedSplit(test_fold=split_values)
        splits = list(splitter.split())
        if len(splits) != cv:
            raise ValueError(f"Predefined final tuning found {len(splits)} splits; optimization.cv is {cv}. Make them match.")
        method = "PredefinedSplit"
    elif task == "classification":
        splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
        splits = list(splitter.split(np.zeros(n), y))
        method = "StratifiedKFold"
    else:
        splitter = KFold(n_splits=cv, shuffle=True, random_state=seed)
        splits = list(splitter.split(np.zeros(n)))
        method = "KFold"
    if len(splits) != cv:
        raise ValueError(f"Final model selection splitter produced {len(splits)} folds; expected {cv}.")
    all_classes = set(pd.unique(y).tolist()) if task == "classification" else None
    for number, (train, test) in enumerate(splits, 1):
        if not len(train) or not len(test):
            raise ValueError(f"Final model search fold {number} has an empty training or validation partition.")
        if task == "classification" and (set(pd.unique(y.iloc[train]).tolist()) != all_classes or set(pd.unique(y.iloc[test]).tolist()) != all_classes):
            raise ValueError(f"Final model search fold {number} must contain every class in both train and validation rows.")
        if evaluation_method in _GROUP_METHODS and set(groups[train]).intersection(set(groups[test])):
            raise ValueError(f"Final model search fold {number} violates group isolation.")
        if evaluation_method in _TIME_METHODS and np.max(times[train]) >= np.min(times[test]):
            raise ValueError(f"Final model search fold {number} violates chronological ordering.")
    return splits, method


def train_final_model(frame, config, algorithm_id, owner, *, name, description="", dataset_name=None, dataset_id=None, benchmark_evidence=None, quota=None):
    if not isinstance(config, dict) or config.get("learning_paradigm", config.get("paradigm", "supervised")) != "supervised":
        raise ValueError("Final model training requires a supervised configuration.")
    records = {item["id"]: item for item in discover()["algorithms"]}
    info = records.get(algorithm_id)
    if (info is None or info.get("learning_paradigm") != "supervised"
            or info.get("task_type") not in {"classification", "regression"}
            or info.get("implementation_status") != "implemented"
            or info.get("availability") != "available"):
        reason = info.get("availability_reason") if info else None
        raise ValueError(reason or "This algorithm does not have an available trusted supervised final-model training path.")
    task = info["task_type"]
    if config.get("task") != task:
        raise ValueError("The reviewed task does not match this algorithm.")
    if len(name.strip()) > 120 or len(description) > 2_000:
        raise ValueError("Model name is limited to 120 characters and description to 2,000.")
    requested_parameters = (config.get("algorithm_params") or {}).get(algorithm_id, {})
    precomputed_kernel = algorithm_id in {"svm", "nu_svc", "svr", "nu_svr"} and isinstance(requested_parameters, dict) and requested_parameters.get("kernel") == "precomputed"
    data, target, task, features, numeric, categorical, group_columns, time_columns, split_columns, sampling, seed = _prepare_training_data(frame, config, precomputed_kernel=precomputed_kernel)
    y = data[target]
    X = data.loc[:, features].to_numpy(dtype=float) if precomputed_kernel else data.loc[:, features]
    parameters = validate_algorithm_parameters(
        info, (config.get("algorithm_params") or {}).get(algorithm_id, {}),
        {"training_samples": len(data), "samples": len(data), "features": len(features),
         "classes_minus_one": max(1, int(y.nunique()) - 1) if task == "classification" else None,
         "classes_count": int(y.nunique()) if task == "classification" else None,
         "minimum_class_count": int(y.value_counts().min()) if task == "classification" else None},
    )
    validate_target_parameter_constraints(info, parameters, y if task == "regression" else None)
    feature_selection = config.get("feature_selection") or {"method": "none"}
    selector = make_feature_selector(feature_selection, task, seed)
    preprocessing_input = config.get("preprocessing") or {}
    preprocessing = {
        "numeric_imputation": "median", "categorical_imputation": "most_frequent",
        "scaling": "auto", "encoding": "onehot", "imputation_neighbors": 5,
        "imputation_max_iter": 5, "discretization": "none", "discretization_bins": 5,
        "target_encoder_cv": 5, "max_categories": 1000, "hashing_features": 256,
        "numeric_fill_value": 0, "categorical_fill_value": "missing", "missing_indicators": False,
        "row_normalization": "none", "numeric_transform": "none", "power_method": "yeo-johnson",
        "quantile_output": "uniform", "quantile_n_quantiles": 100, "clip_quantile": 0,
        "min_category_frequency": 1, "feature_extraction": "none", "polynomial_degree": 2,
        "polynomial_interaction_only": False, "feature_components": 2,
        **preprocessing_input,
    }
    if precomputed_kernel:
        validate_precomputed_preprocessing(preprocessing, feature_selection)
        selector_input_feature_count = len(features)
        estimated_feature_count = len(features)
    else:
        selector_input_feature_count = _estimated_transformed_feature_count(
            data, numeric, categorical, preprocessing, {"method": "none"},
        )
        estimated_feature_count = _estimated_transformed_feature_count(data, numeric, categorical, preprocessing, feature_selection)
    mode = info.get("preprocessing_mode", "standard")
    algorithm_module = None
    if mode == "stacking":
        _, algorithm_module = load_algorithm(algorithm_id)
        estimator, scale = algorithm_module.create_model_with_context(parameters, numeric, categorical, preprocessing)
    elif task == "classification":
        estimator, scale = get_classifier(algorithm_id, parameters)
    else:
        estimator, scale = get_regressor(algorithm_id, parameters)
    input_mode = getattr(estimator, "input_mode", None)
    resolved_scaling = preprocessing["scaling"]
    if precomputed_kernel:
        resolved_scaling = "not applied to precomputed kernel"
        resolved_discretization = "not applied to precomputed kernel"
    elif input_mode == "categorical_frame":
        resolved_scaling = "not_applied_to_categorical_frame"
        resolved_discretization = "not_applied_to_categorical_frame"
    elif resolved_scaling == "auto":
        resolved_scaling = "standard" if mode == "stacking" else "minmax" if mode == "nonnegative" else "standard" if scale else "none"
        resolved_discretization = preprocessing["discretization"]
    else:
        resolved_discretization = preprocessing["discretization"]
    if mode == "categorical_nb" and resolved_discretization == "none":
        resolved_discretization = "quantile (estimator-specific default)"
    if mode == "nonnegative":
        resolved_scaling = "minmax"
    if selector is not None and (input_mode == "categorical_frame" or mode == "stacking"):
        raise ValueError("Feature selection is unavailable for this estimator because it owns its categorical/stacked preprocessing.")
    if precomputed_kernel:
        if selector is not None:
            raise ValueError("Feature selection cannot be applied to a precomputed kernel matrix.")
        pipeline = estimator
    elif input_mode == "categorical_frame" or mode == "stacking":
        pipeline = Pipeline([("model", estimator)])
    else:
        preprocessor = make_preprocessor(
            numeric, categorical, scale, mode, preprocessing, random_state=seed,
            evaluation_method=config.get("evaluation_method"), task=task,
        )
        steps = [("preprocessor", preprocessor)]
        if selector is not None: steps.append(("selector", selector))
        if task == "classification" and algorithm_id == "naive_bayes":
            steps.append(("dense", FunctionTransformer(bounded_dense, accept_sparse=True)))
        steps.append(("model", estimator))
        pipeline = Pipeline(steps)
    bounds = bound_estimator_jobs(pipeline)
    evaluation_method = config.get("evaluation_method", "stratified_kfold" if task == "classification" else "kfold")
    group_values = data[group_columns[0]].to_numpy() if group_columns and evaluation_method in _GROUP_METHODS else None
    time_values = data[time_columns[0]].to_numpy() if time_columns and evaluation_method in _TIME_METHODS else None
    split_values = data[split_columns[0]].to_numpy() if split_columns and evaluation_method in _SPLIT_METHODS else None
    optimization_input = config.get("optimization")
    search = None
    search_details = None
    preprocessing_work_units = 0
    if optimization_input:
        spaces = optimization_input.get("parameter_spaces") if isinstance(optimization_input, dict) else None
        if not isinstance(spaces, dict) or algorithm_id not in spaces:
            raise ValueError("Final tuning needs a parameter space for the selected algorithm; no fold parameter is silently reused.")
        one_model_optimization = {**optimization_input, "parameter_spaces": {algorithm_id: spaces[algorithm_id]}}
        fit_costs = model_fit_costs([algorithm_id], {algorithm_id: info}, {algorithm_id: parameters}, one_model_optimization, feature_selection,
                                    class_count=int(y.nunique()) if task == "classification" else 1,
                                    feature_count=selector_input_feature_count)
        optimization = validate_optimization(one_model_optimization, [algorithm_id], 1, len(data), fit_costs, task)
        validate_scoring_target(optimization, y.to_numpy(), task)
        grid = _normalize_estimator_search_grid(
            algorithm_id, optimization["parameter_spaces"][algorithm_id], info,
            {"training_samples": len(data), "samples": len(data), "features": estimated_feature_count,
             "classes_minus_one": max(1, int(y.nunique()) - 1) if task == "classification" else None,
             "classes_count": int(y.nunique()) if task == "classification" else None},
        )
        validate_parameter_grid(
            info, grid,
            {"training_samples": len(data), "samples": len(data), "features": estimated_feature_count,
             "classes_minus_one": max(1, int(y.nunique()) - 1) if task == "classification" else None,
             "classes_count": int(y.nunique()) if task == "classification" else None},
            target=y if task == "regression" else None,
        )
        model_parameters = pipeline.get_params(deep=True)
        search_prefix = "" if precomputed_kernel else "model__"
        unsupported = sorted(key for key in grid if f"{search_prefix}{key}" not in model_parameters)
        if unsupported:
            raise ValueError("Final tuning has unsupported estimator parameter(s): " + ", ".join(unsupported))
        splits, split_method = _final_cv_splits(
            y, task, optimization, evaluation_method, group_values, time_values,
            split_values, seed, int(config.get("time_gap", 0) or 0),
        )
        search_grid = {f"{search_prefix}{key}": values for key, values in grid.items()}
        scoring = optimization.get("scoring") or ("accuracy" if task == "classification" else "r2")
        search = make_search(optimization, pipeline, search_grid, splits, seed, scoring)
        workload = estimated_total_model_fits([algorithm_id], 1, optimization, fit_costs)
        validate_specialized_estimator_work(
            [algorithm_id], {algorithm_id: parameters}, len(data), estimated_feature_count,
            outer_splits=1, optimization=optimization,
            class_count=int(y.nunique()) if task == "classification" else 1,
            metadata_by_id={algorithm_id: info},
        )
        validate_workload_confirmation(
            config, workload,
            require_confirmation=precomputed_kernel or algorithm_id in {"gaussian_process_clf", "gaussian_process_reg"},
        )
        preprocessing_work_units = estimated_preprocessing_work(
            [algorithm_id], 1, len(data), optimization, preprocessing,
            numeric_features=len(numeric), categorical_features=len(categorical),
        )
        fit_started = time.perf_counter()
        job_progress("Final-model hyperparameter search")
        search.fit(X, y, groups=group_values) if group_values is not None else search.fit(X, y)
        job_progress("Final-model hyperparameter search complete")
        fitted_pipeline = search.best_estimator_
        best = {key.removeprefix("model__"): value for key, value in search.best_params_.items()}
        candidate_number = candidate_count(optimization["method"], grid, optimization["n_iter"])
        search_details = {
            "procedure": "Internal cross-validation parameter selection on the declared training dataset, followed by scikit-learn search refit on all selected training rows. No outer-test score or fold-specific benchmark winner is reused.",
            "method": optimization["method"], "cv": optimization["cv"], "splitter": split_method,
            "scoring": scoring, "candidate_count": candidate_number,
            "evaluated_candidates": successive_halving_candidate_fits(candidate_number) if optimization["method"].startswith("successive_halving") else candidate_number,
            "best_parameters": best,
            "best_score": float(search.best_score_) if math.isfinite(float(search.best_score_)) else None,
        }
    else:
        fit_costs = model_fit_costs([algorithm_id], {algorithm_id: info}, {algorithm_id: parameters}, None, feature_selection,
                                    class_count=int(y.nunique()) if task == "classification" else 1,
                                    feature_count=selector_input_feature_count)
        workload = estimated_total_model_fits([algorithm_id], 1, None, fit_costs)
        validate_specialized_estimator_work(
            [algorithm_id], {algorithm_id: parameters}, len(data), estimated_feature_count,
            class_count=int(y.nunique()) if task == "classification" else 1,
            metadata_by_id={algorithm_id: info},
        )
        validate_workload_confirmation(
            config, workload,
            require_confirmation=algorithm_id in {"gaussian_process_clf", "gaussian_process_reg"},
        )
        preprocessing_work_units = estimated_preprocessing_work(
            [algorithm_id], 1, len(data), None, preprocessing,
            numeric_features=len(numeric), categorical_features=len(categorical),
        )
        fit_started = time.perf_counter()
        job_progress("Final-model training")
        fitted_pipeline = pipeline.fit(X, y)
        job_progress("Final-model fit complete")
    training_seconds = time.perf_counter() - fit_started
    fitted_steps = getattr(fitted_pipeline, "named_steps", {})
    if algorithm_id == "qda" and "preprocessor" in fitted_steps:
        transformed = fitted_steps["preprocessor"].transform(X)
        if "selector" in fitted_steps:
            transformed = fitted_steps["selector"].transform(transformed)
        _validate_qda_fold(fitted_steps["model"], transformed, y, "final")
    final_estimator = fitted_steps.get("model", fitted_pipeline)
    final_parameters = final_estimator.get_params(deep=False) if callable(getattr(final_estimator, "get_params", None)) else parameters
    effective_parameters = _json_parameters({key: value for key, value in final_parameters.items() if isinstance(value, (str, bool, int, float, type(None), np.generic))})
    classes = [_json_value(value) for value in getattr(fitted_pipeline, "classes_", [])] if task == "classification" else []
    input_feature_names = list(features) if precomputed_kernel else list(X.columns)
    try:
        transformed_names = _selected_feature_names(
            fitted_steps.get("preprocessor"), fitted_steps.get("selector"), input_feature_names,
        ) if "preprocessor" in fitted_steps else input_feature_names
    except (TypeError, ValueError, AttributeError):
        transformed_names = input_feature_names
    for feature in features:
        if len(transformed_names) > 200: break
    provenance = info.get("implementation_metadata") or {}
    model_metadata = {
        "name": name.strip(), "description": description,
        "algorithm_id": algorithm_id, "algorithm_name": info["name"],
        "implementation_provenance": provenance,
        "learning_paradigm": "supervised", "task": task,
        "dataset": {
            "id": dataset_id,
            "name": dataset_name or "Training dataset",
            "rows": len(data),
            "sampling": sampling,
        },
        "training_timestamp": pd.Timestamp.now(tz="UTC").isoformat(),
        "features": [{
            "name": feature,
            "role": config["roles"].get(feature),
            "type": "numeric" if feature in numeric else "categorical",
            "input_type": "boolean" if pd.api.types.is_bool_dtype(data[feature].dtype) else "number" if pd.api.types.is_numeric_dtype(data[feature].dtype) else "string",
        } for feature in features],
        "feature_order": features, "transformed_feature_names": [str(value) for value in transformed_names[:200]],
        "input_mode": "precomputed_kernel" if precomputed_kernel else input_mode or "feature_matrix",
        "precomputed_kernel_reference_ids": [column.removeprefix("kernel::") for column in features] if precomputed_kernel else None,
        "target": {"name": target, "class_labels": classes},
        "preprocessing_configuration": {
            **preprocessing,
            "resolved_scaling": resolved_scaling,
            "resolved_discretization": resolved_discretization,
            "resolved_encoding": "not_applied_to_categorical_frame" if input_mode == "categorical_frame" else preprocessing["encoding"],
            "estimator_preprocessing_mode": mode,
            "managed_by_estimator": input_mode == "categorical_frame" or mode == "stacking",
            "handling": (
                "The estimator receives the raw selected categorical feature frame; shared transformations are not applied."
                if input_mode == "categorical_frame"
                else "Stacking base learners own their fold-local preprocessing."
                if mode == "stacking"
                else "Stored fitted preprocessor is used unchanged during inference."
            ),
        },
        "feature_selection_configuration": feature_selection,
        "effective_hyperparameters": effective_parameters,
        "random_seed": seed, "runtime_versions": {
            "python": __import__("platform").python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
        },
        "training_seconds": float(training_seconds), "training_rows": len(data),
        "estimated_fit_units": int(workload), "worker_limits": bounds,
        "estimated_preprocessing_work_units": preprocessing_work_units,
        "final_tuning": search_details,
        "benchmark_evidence": benchmark_evidence,
        "benchmark_evidence_label": "Associated benchmark evidence only; not final-model held-out performance.",
    }
    return model_store.save(owner, fitted_pipeline, model_metadata, quota=quota)


def _validate_feature_frame(frame, metadata, *, allow_target=None):
    if not isinstance(frame, pd.DataFrame) or not len(frame) or len(frame) > MAX_INFERENCE_ROWS or frame.shape[1] > MAX_INFERENCE_COLUMNS:
        raise ValueError(f"Inference input is limited to {MAX_INFERENCE_ROWS:,} rows and {MAX_INFERENCE_COLUMNS} columns.")
    expected = metadata["feature_order"]
    allowed = set(expected) | ({allow_target} if allow_target else set())
    missing = [column for column in expected if column not in frame.columns]
    extra = [column for column in frame.columns if column not in allowed]
    if missing or extra:
        details = []
        if missing: details.append("missing model feature(s): " + ", ".join(map(str, missing)))
        if extra: details.append("unexpected column(s): " + ", ".join(map(str, extra)))
        raise ValueError("Input schema mismatch (" + "; ".join(details) + ").")
    reordered = list(frame.columns) != expected and not (
        allow_target and list(frame.columns) == expected + [allow_target]
    )
    result = frame.loc[:, expected].copy()
    for feature in metadata["features"]:
        column, kind = feature["name"], feature["type"]
        if kind == "numeric":
            converted = pd.to_numeric(result[column], errors="coerce")
            invalid = result[column].notna() & converted.isna()
            if invalid.any() or (converted.notna() & ~np.isfinite(converted.fillna(0).to_numpy(dtype=float))).any():
                raise ValueError(f"Feature '{column}' must contain finite numeric values or missing values.")
            result[column] = converted
        elif kind == "categorical":
            if not result[column].dropna().map(lambda item: isinstance(item, (str, int, float, bool, np.generic))).all():
                raise ValueError(f"Categorical feature '{column}' contains unsupported values.")
    if metadata.get("input_mode") == "precomputed_kernel":
        matrix = result.to_numpy(dtype=float)
        if matrix.shape[1] != len(metadata.get("precomputed_kernel_reference_ids") or []):
            raise ValueError("Prediction kernel must have one column for every stored training reference sample.")
        if not np.isfinite(matrix).all():
            raise ValueError("Prediction kernel values must all be finite; missing kernel values are not supported.")
    return result, reordered


def predict_one(owner, model_id, values, *, include_neighbors=False, neighbor_count=10):
    loaded = model_store.load_trusted(owner, model_id)
    if loaded is None: return None
    metadata, estimator = loaded
    if not isinstance(values, dict):
        raise ValueError("Prediction input must map stored feature names to values.")
    missing = [name for name in metadata["feature_order"] if name not in values]
    extra = [name for name in values if name not in metadata["feature_order"]]
    if missing or extra:
        detail = []
        if missing: detail.append("missing feature(s): " + ", ".join(missing))
        if extra: detail.append("unexpected field(s): " + ", ".join(extra))
        raise ValueError("Input schema mismatch (" + "; ".join(detail) + ").")
    if any(isinstance(value, str) and len(value) > MAX_SINGLE_VALUE_LENGTH for value in values.values()):
        raise ValueError(f"Single prediction values are limited to {MAX_SINGLE_VALUE_LENGTH:,} characters.")
    frame = pd.DataFrame([{name: values[name] for name in metadata["feature_order"]}])
    checked, reordered = _validate_feature_frame(frame, metadata)
    prediction_input = checked.to_numpy(dtype=float) if metadata.get("input_mode") == "precomputed_kernel" else checked
    _validate_polynomial_prediction_work(estimator, 1)
    try:
        raw_prediction = estimator.predict(prediction_input)[0]
    except ValueError as exc:
        base = estimator.named_steps.get("model", estimator) if isinstance(estimator, Pipeline) else estimator
        if type(base).__name__ in {"RadiusNeighborsClassifier", "RadiusNeighborsRegressor"} and "neighbor" in str(exc).lower():
            raise ValueError("RadiusNeighbors model found no training neighbors within the configured radius for this input; increase radius or explicitly set a supported classifier outlier_label.") from exc
        raise
    base_estimator = estimator.named_steps.get("model", estimator) if isinstance(estimator, Pipeline) else estimator
    if type(base_estimator).__name__ in {"RadiusNeighborsClassifier", "RadiusNeighborsRegressor"}:
        if isinstance(raw_prediction, (float, np.floating)) and not math.isfinite(float(raw_prediction)):
            raise ValueError("RadiusNeighbors model found no training neighbors within the configured radius for this input; no prediction was fabricated.")
    prediction = _json_value(raw_prediction)
    result = {"model_id": model_id, "algorithm_id": metadata["algorithm_id"], "task": metadata["task"], "prediction": prediction, "feature_order": metadata["feature_order"], "columns_reordered": reordered}
    if metadata["task"] == "classification":
        if callable(getattr(estimator, "predict_proba", None)):
            try:
                probabilities = np.asarray(estimator.predict_proba(checked), dtype=float)[0]
                if probabilities.shape[0] != len(estimator.classes_) or not np.isfinite(probabilities).all():
                    result["probability_unavailable_reason"] = "The estimator returned an invalid or non-finite probability vector."
                else:
                    result["class_probabilities"] = {
                        str(_json_value(label)): float(probability)
                        for label, probability in zip(estimator.classes_, probabilities)
                    }
            except (AttributeError, NotImplementedError, ValueError):
                result["probability_unavailable_reason"] = "The estimator does not provide class probabilities for this fitted configuration."
        else:
            result["probability_unavailable_reason"] = "The estimator does not expose predict_proba; probabilities are not fabricated."
        if callable(getattr(estimator, "decision_function", None)):
            try:
                scores = np.asarray(estimator.decision_function(checked)).reshape(-1)
                if np.isfinite(scores).all():
                    result["decision_scores"] = [float(value) for value in scores]
                    result["decision_score_classes"] = [_json_value(label) for label in getattr(estimator, "classes_", [])]
                else:
                    result["decision_score_unavailable_reason"] = "The estimator returned non-finite decision scores."
            except (AttributeError, NotImplementedError, ValueError):
                result["decision_score_unavailable_reason"] = "The estimator does not provide decision scores."
    if include_neighbors:
        model = estimator.named_steps.get("model", estimator) if isinstance(estimator, Pipeline) else estimator
        if not callable(getattr(model, "kneighbors", None)):
            result["neighbors_unavailable_reason"] = "This fitted estimator does not expose the native kneighbors method."
        else:
            matrix = checked
            if isinstance(estimator, Pipeline):
                for step_name, step in estimator.steps:
                    if step_name == "model": break
                    if step not in ("passthrough", None): matrix = step.transform(matrix)
            available = int(getattr(model, "n_samples_fit_", 0))
            count = min(max(1, int(neighbor_count)), 20, available)
            distances, indices = model.kneighbors(matrix, n_neighbors=count)
            fitted_targets = getattr(model, "_y", None)
            classes = list(getattr(model, "classes_", []))
            neighbors = []
            for distance, index in zip(distances[0], indices[0]):
                row = {"index": int(index), "distance": float(distance)}
                if fitted_targets is not None and int(index) < len(fitted_targets):
                    target = np.asarray(fitted_targets)[int(index)]
                    if metadata["task"] == "classification" and classes:
                        target = classes[int(target)] if isinstance(target, (int, np.integer)) and 0 <= int(target) < len(classes) else target
                    row["target_or_label"] = _json_value(target)
                neighbors.append(row)
            result["neighbors"] = neighbors
            result["neighbor_settings"] = {"count": count, "weights": getattr(model, "weights", "uniform"), "distance_method": getattr(model, "metric", "estimator default")}
    return result


def predict_batch(owner, model_id, frame, target_column=None, *, include_features=False):
    loaded = model_store.load_trusted(owner, model_id)
    if loaded is None: return None
    metadata, estimator = loaded
    if target_column is not None and (not isinstance(target_column, str) or len(target_column) > 180):
        raise ValueError("Reference target column name is invalid.")
    if target_column and target_column not in frame.columns:
        raise ValueError(f"Reference target column '{target_column}' is not present in the batch file.")
    if target_column in metadata["feature_order"]:
        raise ValueError("Reference target column cannot also be one of the model input features.")
    checked, reordered = _validate_feature_frame(frame, metadata, allow_target=target_column)
    prediction_input = checked.to_numpy(dtype=float) if metadata.get("input_mode") == "precomputed_kernel" else checked
    _validate_polynomial_prediction_work(estimator, len(checked))
    predictions = [_json_value(value) for value in estimator.predict(prediction_input).tolist()]
    rows = []
    probabilities = None
    probability_reason = None
    decision_scores = None
    decision_score_reason = None
    if metadata["task"] == "classification" and callable(getattr(estimator, "predict_proba", None)):
        try:
            probabilities = np.asarray(estimator.predict_proba(prediction_input), dtype=float)
            if probabilities.shape[1] > 50:
                probabilities = None
                probability_reason = "Class probability output is limited to 50 classes to bound the response size."
            elif not np.isfinite(probabilities).all():
                probabilities = None
                probability_reason = "The estimator returned non-finite probabilities; they were omitted."
        except (AttributeError, NotImplementedError, ValueError):
            probabilities = None
            probability_reason = "The estimator could not provide class probabilities for this fitted configuration."
    elif metadata["task"] == "classification":
        probability_reason = "The estimator does not expose predict_proba; probabilities are not fabricated."
    if metadata["task"] == "classification" and callable(getattr(estimator, "decision_function", None)):
        try:
            decision_scores = np.asarray(estimator.decision_function(prediction_input), dtype=float)
            if decision_scores.ndim == 1:
                decision_scores = decision_scores[:, None]
                decision_labels = [str(_json_value(estimator.classes_[-1]))]
            else:
                base_estimator = getattr(estimator, "steps", [(None, estimator)])[-1][1]
                decision_shape = getattr(base_estimator, "decision_function_shape", "ovr")
                classes = list(getattr(estimator, "classes_", range(decision_scores.shape[1])))
                if decision_shape == "ovo":
                    decision_labels = [
                        f"{_json_value(classes[left])} vs {_json_value(classes[right])}"
                        for left in range(len(classes)) for right in range(left + 1, len(classes))
                    ]
                else:
                    decision_labels = [str(_json_value(label)) for label in classes]
                if len(decision_labels) != decision_scores.shape[1]:
                    decision_scores = None
                    decision_score_reason = "The estimator's decision-score columns could not be aligned with its fitted class/pair order; scores were omitted."
            if decision_scores.shape[0] != len(frame) or not np.isfinite(decision_scores).all():
                decision_scores = None
                decision_score_reason = "The estimator's decision scores were non-finite or had an unexpected shape; they were omitted."
        except (AttributeError, NotImplementedError, ValueError):
            decision_scores = None
            decision_score_reason = "The estimator could not provide decision scores for this fitted configuration."
    else:
        decision_labels = []
        if metadata["task"] == "classification": decision_score_reason = "The estimator does not expose decision_function; decision scores are unavailable."
    for index, prediction in enumerate(predictions):
        row = {"row": index + 1, "prediction": prediction}
        if include_features:
            row["features"] = {
                str(name): (None if pd.isna(frame.iloc[index][name]) else _json_value(frame.iloc[index][name]))
                for name in metadata["feature_order"]
            }
        if target_column:
            actual = frame.iloc[index][target_column]
            row["actual"] = None if pd.isna(actual) else _json_value(actual)
        if probabilities is not None:
            row["class_probabilities"] = {
                str(_json_value(label)): float(probability)
                for label, probability in zip(estimator.classes_, probabilities[index])
            }
        if decision_scores is not None:
            row["decision_scores"] = {
                label: float(score) for label, score in zip(decision_labels, decision_scores[index])
            }
        rows.append(row)
    response = {"model_id": model_id, "algorithm_id": metadata["algorithm_id"], "task": metadata["task"], "target_column": target_column, "row_count": len(rows), "columns_reordered": reordered, "rows": rows}
    if metadata["task"] == "classification": response["class_order"] = [_json_value(label) for label in getattr(estimator, "classes_", [])]
    if probability_reason:
        response["probability_unavailable_reason"] = probability_reason
    if decision_score_reason:
        response["decision_score_unavailable_reason"] = decision_score_reason
    import json
    if len(json.dumps(response, ensure_ascii=False, allow_nan=False).encode("utf-8")) > MAX_INFERENCE_RESPONSE_BYTES:
        raise ValueError(f"Prediction output exceeds the {MAX_INFERENCE_RESPONSE_BYTES:,}-byte response limit. Reduce batch rows or omit class probabilities.")
    return response
