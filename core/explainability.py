"""Bounded, explicit explanations for retained final supervised models."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import importlib.util
import json
import math
import threading
import time

import numpy as np
import pandas as pd

MAX_BACKGROUND_ROWS = 50
MAX_EXPLAINED_ROWS = 8
MAX_EXPLAINED_FEATURES = 100
MAX_TRANSFORMED_FEATURES = 200
MAX_SHAP_EVALUATIONS = 512
MAX_LIME_PERTURBATIONS = 1_000
MAX_PREDICTION_ROWS = 100_000
MAX_PREDICTION_FEATURE_CELLS = 2_000_000
MAX_CACHE_ENTRIES = 16
MAX_CACHE_BYTES = 20 * 1024 * 1024
CACHE_TTL_SECONDS = 30 * 60

_LOCK = threading.RLock()
_CACHE: OrderedDict[str, tuple[float, str, int]] = OrderedDict()
_CACHE_BYTES = 0


class ExplanationError(ValueError):
    """A requested explanation is invalid, unavailable, or over its budget."""


def library_availability() -> dict[str, bool]:
    return {"shap": importlib.util.find_spec("shap") is not None,
            "lime": importlib.util.find_spec("lime") is not None}


def capability_matrix(algorithms, availability=None):
    availability = availability or library_availability()
    supported_tree = {"DecisionTreeClassifier", "DecisionTreeRegressor", "RandomForestClassifier",
                      "RandomForestRegressor", "ExtraTreesClassifier", "ExtraTreesRegressor",
                      "GradientBoostingClassifier", "GradientBoostingRegressor"}
    rows = []
    for algorithm in algorithms:
        provenance = algorithm.get("implementation_metadata") or algorithm.get("implementation") or {}
        model_supported = (bool(algorithm.get("model_export_supported")) or (algorithm.get("origin") == "built-in"
                           and algorithm.get("learning_paradigm") == "supervised"
                           and algorithm.get("task_type") in {"classification", "regression"}))
        estimator_class = provenance.get("class")
        methods = []
        reasons = []
        if model_supported and availability["shap"]:
            methods.append("SHAP model-agnostic")
            if estimator_class in supported_tree:
                methods.append("SHAP TreeExplainer (grouped original features)")
            if estimator_class and any(token in estimator_class for token in (
                "LinearRegression", "Ridge", "Lasso", "ElasticNet", "LogisticRegression",
                "RidgeClassifier", "LinearSVC", "LinearSVR", "SGDClassifier", "SGDRegressor",
            )):
                methods.append("SHAP LinearExplainer (raw score/target units)")
        elif model_supported:
            reasons.append("SHAP optional package is not installed.")
        else:
            reasons.append("Model Manager does not retain a supported supervised final estimator for this algorithm.")
        task = algorithm.get("task", algorithm.get("task_type"))
        lime_supported = model_supported and task == "regression" or (
            model_supported and task == "classification"
            and algorithm.get("probability_supported")
        )
        if lime_supported and availability["lime"]:
            methods.append("LIME tabular (local)")
        elif lime_supported:
            reasons.append("LIME optional package is not installed.")
        elif model_supported and algorithm.get("task_type") == "classification":
            reasons.append("LIME requires class probabilities; this estimator exposes no predict_proba method.")
        rows.append({"algorithm_id": algorithm.get("algorithm_id", algorithm.get("id")),
                     "algorithm_name": algorithm.get("algorithm_name", algorithm.get("name")),
                     "learning_paradigm": algorithm.get("learning_paradigm"),
                     "task": task,
                     "supported": bool(methods), "methods": methods,
                     "limitations": reasons})
    return {"libraries": availability, "algorithms": rows,
            "limits": {"background_rows": MAX_BACKGROUND_ROWS, "explained_rows": MAX_EXPLAINED_ROWS,
                       "features": MAX_EXPLAINED_FEATURES, "transformed_features": MAX_TRANSFORMED_FEATURES,
                       "shap_evaluations": MAX_SHAP_EVALUATIONS, "lime_perturbations": MAX_LIME_PERTURBATIONS,
                       "prediction_rows": MAX_PREDICTION_ROWS,
                       "prediction_feature_cells": MAX_PREDICTION_FEATURE_CELLS}}


def _validated_config(config, feature_count):
    if not isinstance(config, dict):
        raise ExplanationError("Explanation settings must be an object.")
    method = config.get("method", "shap")
    shap_method = config.get("shap_method", "auto")
    if method not in {"shap", "lime"}:
        raise ExplanationError("method must be shap or lime.")
    if shap_method not in {"auto", "tree", "linear", "model_agnostic"}:
        raise ExplanationError("shap_method must be auto, tree, linear, or model_agnostic.")
    integer_ranges = {"background_size": (2, MAX_BACKGROUND_ROWS, 20),
                      "explained_count": (1, MAX_EXPLAINED_ROWS, 2),
                      "max_features": (1, min(MAX_EXPLAINED_FEATURES, feature_count), min(20, feature_count)),
                      "random_seed": (0, 999_999, 42),
                      "evaluation_budget": (1, MAX_SHAP_EVALUATIONS, 256),
                      "perturbations": (100, MAX_LIME_PERTURBATIONS, 500),
                      "sample_index": (0, 2_147_483_647, 0)}
    result = {"method": method, "shap_method": shap_method}
    for key, (minimum, maximum, default) in integer_ranges.items():
        value = config.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
            raise ExplanationError(f"{key} must be an integer from {minimum} to {maximum}.")
        result[key] = value
    if feature_count < 1 or feature_count > MAX_EXPLAINED_FEATURES:
        raise ExplanationError(f"This fitted model has {feature_count} original features; explanations support at most {MAX_EXPLAINED_FEATURES}.")
    return result


def _cache_key(owner, model_id, config, dataset_id):
    payload = json.dumps([owner, model_id, dataset_id, config], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cache_cleanup(now=None):
    global _CACHE_BYTES
    current = time.monotonic() if now is None else now
    for key in [key for key, (created, _value, _size) in _CACHE.items() if current - created >= CACHE_TTL_SECONDS]:
        _CACHE_BYTES -= _CACHE.pop(key)[2]


def _cache_get(key):
    with _LOCK:
        _cache_cleanup()
        item = _CACHE.get(key)
        if item is None:
            return None
        _CACHE.move_to_end(key)
        return json.loads(item[1])


def _cache_put(key, result):
    global _CACHE_BYTES
    serialized = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    size = len(serialized.encode("utf-8"))
    if size > 2 * 1024 * 1024:
        return
    with _LOCK:
        _cache_cleanup()
        previous = _CACHE.pop(key, None)
        if previous:
            _CACHE_BYTES -= previous[2]
        while _CACHE and (len(_CACHE) >= MAX_CACHE_ENTRIES or _CACHE_BYTES + size > MAX_CACHE_BYTES):
            _CACHE_BYTES -= _CACHE.popitem(last=False)[1][2]
        _CACHE[key] = (time.monotonic(), serialized, size)
        _CACHE_BYTES += size


def clear_cache():
    global _CACHE_BYTES
    with _LOCK:
        _CACHE.clear()
        _CACHE_BYTES = 0


def _json_value(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def _class_index(estimator, label):
    classes = list(getattr(estimator, "classes_", []))
    if not classes:
        raise ExplanationError("The retained classifier does not expose its fitted class order.")
    if label is None:
        return len(classes) - 1 if len(classes) == 2 else 0
    for index, value in enumerate(classes):
        if str(_json_value(value)) == str(label):
            return index
    raise ExplanationError(f"Selected class {label!r} is absent from the fitted model class order.")


def _output_function(estimator, task, output_kind, class_index):
    if task == "regression":
        return estimator.predict, "target units"
    if output_kind == "probability" and callable(getattr(estimator, "predict_proba", None)):
        return estimator.predict_proba, "class probability"
    if callable(getattr(estimator, "decision_function", None)):
        return estimator.decision_function, "decision-function score"
    if callable(getattr(estimator, "predict_proba", None)):
        return estimator.predict_proba, "class probability"
    raise ExplanationError("This classifier provides neither class probabilities nor a decision function suitable for explanation.")


def _normalize_values(values, sample_count, feature_count, output_count):
    if isinstance(values, list):
        values = np.stack([np.asarray(item, dtype=float) for item in values], axis=-1)
    array = np.asarray(values, dtype=float)
    if array.ndim == 2:
        array = array[:, :, None]
    if array.ndim != 3:
        raise ExplanationError(f"The explainer returned an unsupported SHAP shape {array.shape!r}.")
    if array.shape[:2] == (sample_count, feature_count):
        pass
    elif array.shape[0] == sample_count and array.shape[2] == feature_count:
        array = np.transpose(array, (0, 2, 1))
    else:
        raise ExplanationError(f"The explainer returned a SHAP shape {array.shape!r} that cannot be mapped to fitted features.")
    if output_count > 1 and array.shape[2] != output_count:
        raise ExplanationError("The explainer output count does not match the fitted class/output order.")
    if not np.isfinite(array).all():
        raise ExplanationError("The explainer returned non-finite contributions.")
    return array


def _base_values(values, sample_count, output_count):
    array = np.asarray(values, dtype=float)
    if array.ndim == 0:
        return np.full((sample_count, output_count), float(array))
    if array.ndim == 1:
        if len(array) == output_count:
            return np.tile(array[None, :], (sample_count, 1))
        if len(array) == sample_count and output_count == 1:
            return array[:, None]
    if array.ndim == 2:
        if array.shape == (sample_count, output_count):
            return array
        if array.shape == (1, output_count):
            return np.tile(array, (sample_count, 1))
        if array.shape == (sample_count, 1) and output_count == 1:
            return array
    raise ExplanationError(f"The explainer returned an unsupported baseline shape {array.shape!r}.")


def _transformed_mapping(pipeline, metadata, background):
    preprocessor = getattr(pipeline, "named_steps", {}).get("preprocessor")
    selector = getattr(pipeline, "named_steps", {}).get("selector")
    if preprocessor is None:
        return None
    # MLBench wraps ColumnTransformer with finite-value and feature-space guards.
    column_transformer = preprocessor
    while not hasattr(column_transformer, "output_indices_") and getattr(column_transformer, "named_steps", None):
        nested = next((step for step in column_transformer.named_steps.values() if hasattr(step, "output_indices_")), None)
        if nested is not None:
            column_transformer = nested
            break
        nested = next((step for step in column_transformer.named_steps.values() if getattr(step, "named_steps", None)), None)
        if nested is None:
            break
        column_transformer = nested
    output_slices = getattr(column_transformer, "output_indices_", {})
    output_count = max((item.stop or 0 for item in output_slices.values() if isinstance(item, slice)), default=0)
    if selector is not None:
        output_count = int(np.asarray(selector.get_support(), dtype=bool).sum())
    if not output_count:
        output_count = len(metadata.get("transformed_feature_names") or [])
    if not output_count or output_count > MAX_TRANSFORMED_FEATURES:
        raise ExplanationError(f"The fitted preprocessing produces {output_count} transformed features; the specialized explainer limit is {MAX_TRANSFORMED_FEATURES}. Choose SHAP model-agnostic or reduce encoded features.")
    try:
        names = list(metadata.get("transformed_feature_names") or [])
        if len(names) != output_count:
            names = list(preprocessor.get_feature_names_out(metadata["feature_order"]))
            if selector is not None:
                names = list(selector.get_feature_names_out(names))
        if len(names) != output_count:
            raise ExplanationError("Transformed feature names do not match the fitted pipeline output.")
    except (AttributeError, TypeError, ValueError) as exc:
        raise ExplanationError("This fitted pipeline cannot provide a safe transformed-to-original feature mapping.") from exc
    originals = list(metadata["feature_order"])
    mapping = []
    for name in map(str, names):
        stem = name.split("__", 1)[-1]
        matches = [feature for feature in originals if stem == feature or stem.startswith(feature + "_") or stem.startswith(feature + "=")]
        if not matches:
            raise ExplanationError(f"Cannot map transformed feature {name!r} to an original input feature; a faithful explanation is unavailable.")
        mapping.append(max(matches, key=len))
    return names, mapping


def _aggregate_contributions(values, mapping, feature_names):
    result = np.zeros((values.shape[0], len(feature_names)), dtype=float)
    positions = {name: index for index, name in enumerate(feature_names)}
    for transformed_index, original in enumerate(mapping):
        result[:, positions[original]] += values[:, transformed_index]
    return result


def _safe_prediction_rows(function, rows, counter):
    counter[0] += len(rows)
    if counter[0] > MAX_PREDICTION_ROWS:
        raise ExplanationError(f"Explanation exceeded the {MAX_PREDICTION_ROWS:,}-row prediction budget; reduce background or explained samples.")
    return np.asarray(function(rows), dtype=float)


def _prepare_rows(frame, metadata, config):
    names = list(metadata.get("feature_order") or [])
    if not names or len(names) > MAX_EXPLAINED_FEATURES or any(name not in frame.columns for name in names):
        raise ExplanationError("The authorized source dataset no longer matches the fitted model's feature schema.")
    rows = frame.loc[:, names].reset_index(drop=True)
    if len(rows) < 2:
        raise ExplanationError("At least two source rows are required for a bounded background and explanation.")
    index = config["sample_index"]
    if index >= len(rows):
        raise ExplanationError(f"sample_index {index} is outside the {len(rows)} available source rows.")
    rng = np.random.default_rng(config["random_seed"])
    background_indices = rng.choice(len(rows), size=min(config["background_size"], len(rows)), replace=False)
    explained_indices = [index]
    if config["explained_count"] > 1:
        candidates = np.array([item for item in range(len(rows)) if item != index], dtype=int)
        extra = rng.choice(candidates, size=min(config["explained_count"] - 1, len(candidates)), replace=False)
        explained_indices.extend(int(item) for item in extra)
    return rows.iloc[background_indices].copy(), rows.iloc[explained_indices].copy(), [int(item) for item in background_indices], explained_indices


def _category_key(value):
    if pd.isna(value):
        return "<missing>"
    scalar = value.item() if isinstance(value, np.generic) else value
    return f"{type(scalar).__name__}:{scalar!r}"


def _encode_categorical_frames(background, samples, metadata):
    names = list(metadata["feature_order"])
    categorical = {index for index, feature in enumerate(metadata["features"])
                   if feature.get("type") == "categorical"}
    combined = pd.concat([background, samples], ignore_index=True)
    category_values = {}
    category_indexes = {}
    for index in categorical:
        values = list(pd.unique(combined[names[index]]))
        if len(values) > 256:
            raise ExplanationError(f"Categorical feature {names[index]!r} has more than 256 values in the selected explanation rows; reduce category cardinality or use a different explanation sample.")
        category_values[index] = values
        category_indexes[index] = {_category_key(value): code for code, value in enumerate(values)}
    def encode(frame):
        result = np.empty((len(frame), len(names)), dtype=float)
        for index, name in enumerate(names):
            if index in categorical:
                mapping = category_indexes[index]
                result[:, index] = [mapping[_category_key(value)] for value in frame[name].tolist()]
            else:
                converted = pd.to_numeric(frame[name], errors="coerce")
                result[:, index] = converted.to_numpy(dtype=float, na_value=np.nan)
        return result
    return encode(background), encode(samples), category_values


def _decode_categorical_frames(encoded, metadata, category_values):
    names = list(metadata["feature_order"])
    numeric = np.asarray(encoded, dtype=float)
    result = numeric.astype(object)
    for index, values in category_values.items():
        codes = np.rint(numeric[:, index]).astype(int)
        decoded = []
        for code in codes:
            if not 0 <= code < len(values):
                decoded.append(values[0])
            else:
                decoded.append(values[code])
        result[:, index] = decoded
    return pd.DataFrame(result, columns=names)


def _estimate_shap_rows(config, features):
    if config["shap_method"] in {"tree", "linear"}:
        return config["explained_count"]
    min_evals = 2 * features + 1
    if config["evaluation_budget"] < min_evals:
        raise ExplanationError(f"evaluation_budget must be at least {min_evals} for {features} features.")
    estimate = config["explained_count"] * config["background_size"] * config["evaluation_budget"]
    if estimate > MAX_PREDICTION_ROWS:
        raise ExplanationError(f"The conservative SHAP prediction estimate is {estimate:,} rows, above the {MAX_PREDICTION_ROWS:,} limit. Reduce background_size, explained_count, or evaluation_budget.")
    cells = estimate * features
    if cells > MAX_PREDICTION_FEATURE_CELLS:
        raise ExplanationError(f"The conservative SHAP estimate is {cells:,} predicted feature cells, above the {MAX_PREDICTION_FEATURE_CELLS:,} memory guard. Reduce background_size, explained_count, evaluation_budget, or features.")
    return estimate


def _predict_details(pipeline, task, rows, output_function, output_space, class_index):
    predictions = pipeline.predict(rows)
    if task == "regression":
        selected_outputs = np.asarray(predictions, dtype=float).reshape(-1)
    else:
        raw = np.asarray(output_function(rows), dtype=float)
        if raw.ndim == 1:
            selected_outputs = raw
        elif class_index >= raw.shape[1]:
            raise ExplanationError("Selected class does not match the fitted explanation output shape.")
        else:
            selected_outputs = raw[:, class_index]
    return [_json_value(value) for value in predictions], selected_outputs


def _explain_shap(pipeline, metadata, background, samples, sample_indices, config, task, class_index):
    try:
        import shap
    except Exception as exc:
        raise ExplanationError("SHAP is unavailable. Install the optional dependencies in requirements-explainability.txt.") from exc
    estimator = getattr(pipeline, "named_steps", {}).get("model", pipeline)
    provenance = metadata.get("implementation_provenance") or {}
    estimator_class = provenance.get("class")
    method = config["shap_method"]
    supported_tree = {"DecisionTreeClassifier", "DecisionTreeRegressor", "RandomForestClassifier",
                      "RandomForestRegressor", "ExtraTreesClassifier", "ExtraTreesRegressor",
                      "GradientBoostingClassifier", "GradientBoostingRegressor"}
    is_linear = hasattr(estimator, "coef_") and hasattr(estimator, "intercept_")
    if method == "auto":
        method = "tree" if estimator_class in supported_tree else "linear" if is_linear else "model_agnostic"
    if method == "tree" and estimator_class not in supported_tree:
        raise ExplanationError("TreeExplainer is unavailable for this fitted estimator; choose Auto or SHAP model-agnostic.")
    if method == "linear" and not is_linear:
        raise ExplanationError("LinearExplainer requires a fitted linear estimator with coefficients; choose Auto or SHAP model-agnostic.")
    output_kind = "probability" if task == "classification" and method != "linear" else "score"
    output_function, output_space = _output_function(pipeline, task, output_kind, class_index)
    original_names = list(metadata["feature_order"])
    counter = [0]
    grouped_mapping = None

    if method in {"tree", "linear"}:
        transformed = _transformed_mapping(pipeline, metadata, background)
        transformed_names, grouped_mapping = transformed
        preprocessor = getattr(pipeline, "named_steps", {}).get("preprocessor")
        selector = getattr(pipeline, "named_steps", {}).get("selector")
        bg_matrix = preprocessor.transform(background) if preprocessor is not None else background.to_numpy()
        sample_matrix = preprocessor.transform(samples) if preprocessor is not None else samples.to_numpy()
        if selector is not None:
            bg_matrix = selector.transform(bg_matrix)
            sample_matrix = selector.transform(sample_matrix)
        if hasattr(bg_matrix, "toarray"):
            bg_matrix = bg_matrix.toarray()
            sample_matrix = sample_matrix.toarray()
        if method == "tree":
            model_output = "probability" if task == "classification" else "raw"
            explainer = shap.TreeExplainer(estimator, data=bg_matrix, feature_perturbation="interventional", model_output=model_output, feature_names=transformed_names)
        else:
            explainer = shap.LinearExplainer(estimator, bg_matrix, feature_names=transformed_names)
        explanation = explainer(sample_matrix)
        raw_values = _normalize_values(explanation.values, len(samples), len(transformed_names),
                                       len(getattr(pipeline, "classes_", [])) if task == "classification" and np.asarray(explanation.values).ndim == 3 else 1)
        raw_base = _base_values(explanation.base_values, len(samples), raw_values.shape[2])
        selected_raw_values = raw_values[:, :, class_index] if raw_values.shape[2] > 1 else raw_values[:, :, 0]
        values = _aggregate_contributions(selected_raw_values, grouped_mapping, original_names)
        base = raw_base[:, class_index] if raw_base.shape[1] > 1 else raw_base[:, 0]
        output_space = "class probability" if method == "tree" and task == "classification" else ("decision-function score (raw margin)" if task == "classification" else "target units")
    else:
        encoded_background, encoded_samples, category_values = _encode_categorical_frames(background, samples, metadata)
        _estimate_shap_rows(config, len(original_names))
        def prediction_function(encoded):
            counter[0] += len(encoded)
            if counter[0] > MAX_PREDICTION_ROWS:
                raise ExplanationError(f"Explanation exceeded the {MAX_PREDICTION_ROWS:,}-row prediction budget; reduce explanation settings.")
            if counter[0] * len(original_names) > MAX_PREDICTION_FEATURE_CELLS:
                raise ExplanationError(f"Explanation exceeded the {MAX_PREDICTION_FEATURE_CELLS:,} predicted feature-cell memory guard.")
            return np.asarray(output_function(_decode_categorical_frames(encoded, metadata, category_values)), dtype=float)
        explainer = shap.Explainer(prediction_function, encoded_background, algorithm="permutation", feature_names=original_names)
        explanation = explainer(encoded_samples, max_evals=config["evaluation_budget"])
        raw = np.asarray(explanation.values)
        output_count = len(getattr(pipeline, "classes_", [])) if task == "classification" and raw.ndim == 3 else 1
        raw_values = _normalize_values(raw, len(samples), len(original_names), output_count)
        raw_base = _base_values(explanation.base_values, len(samples), raw_values.shape[2])
        if raw_values.shape[2] > 1:
            values = raw_values[:, :, class_index]
            base = raw_base[:, class_index]
        else:
            values = raw_values[:, :, 0]
            base = raw_base[:, 0]
        output_space = output_space
    predictions, selected_predictions = _predict_details(pipeline, task, samples, output_function, output_space, class_index)
    feature_labels = original_names
    importance = np.mean(np.abs(values), axis=0)
    sample_output = []
    for row_index in range(len(samples)):
        sample_output.append({"sample_index": int(sample_indices[row_index]),
                              "prediction": predictions[row_index],
                              "output_value": float(selected_predictions[row_index]),
                              "baseline": float(base[row_index]),
                              "features": [{"name": name, "value": _json_value(samples.iloc[row_index][name]), "contribution": float(values[row_index, col])}
                                           for col, name in enumerate(feature_labels)]})
    top = np.argsort(importance)[::-1][:config["max_features"]]
    global_importance = [{"name": feature_labels[index], "mean_abs_contribution": float(importance[index])} for index in top]
    return {"method": "shap", "explainer": method, "output_space": output_space,
            "selected_class": _json_value(list(getattr(pipeline, "classes_", []))[class_index]) if task == "classification" else None,
            "samples": sample_output, "global_importance": global_importance,
            "summary": [{"name": feature_labels[col], "values": [float(values[row, col]) for row in range(len(samples))],
                         "feature_values": [_json_value(samples.iloc[row][feature_labels[col]]) for row in range(len(samples))]}
                        for col in top], "prediction_rows": int(counter[0] + len(samples) * (2 if task == "classification" else 1)),
            "interpretation": "SHAP contributions explain the selected output relative to the reported baseline. They describe model behavior, not causation."}


def _explain_lime(pipeline, metadata, background, samples, sample_indices, config, task, class_index):
    if task == "classification" and not callable(getattr(pipeline, "predict_proba", None)):
        raise ExplanationError("LIME tabular classification requires a fitted predict_proba method; this estimator only exposes decision scores.")
    try:
        from lime.lime_tabular import LimeTabularExplainer
    except Exception as exc:
        raise ExplanationError("LIME is unavailable. Install the optional dependencies in requirements-explainability.txt.") from exc
    names = list(metadata["feature_order"])
    categories = {index for index, feature in enumerate(metadata["features"]) if feature.get("type") == "categorical"}
    if background.isna().any().any() or samples.isna().any().any():
        raise ExplanationError("LIME requires complete background and explanation rows in this workflow. Select a complete sample/background subset or use SHAP, which can use the fitted pipeline imputers.")
    encoded_background, encoded_samples, category_values = _encode_categorical_frames(background, samples, metadata)
    categorical_indices = sorted(categories)
    prediction_count = [0]
    prediction_limit = config["perturbations"] * len(samples)
    def predict(encoded):
        if prediction_count[0] + len(encoded) > prediction_limit:
            raise ExplanationError("LIME exceeded its configured perturbation budget.")
        prediction_count[0] += len(encoded)
        values = np.asarray(encoded, dtype=float)
        frame = _decode_categorical_frames(values, metadata, category_values)
        if task == "classification":
            return np.asarray(pipeline.predict_proba(frame), dtype=float)
        return np.asarray(pipeline.predict(frame), dtype=float).reshape(-1, 1)
    class_names = [str(_json_value(value)) for value in getattr(pipeline, "classes_", [])]
    explainer = LimeTabularExplainer(encoded_background, feature_names=names, class_names=class_names or None,
                                     categorical_features=categorical_indices,
                                     categorical_names={index: ["Missing" if pd.isna(value) else str(value) for value in raw_values] for index, raw_values in category_values.items()},
                                     mode="classification" if task == "classification" else "regression",
                                     random_state=config["random_seed"], discretize_continuous=True)
    output_label = int(class_index) if task == "classification" else 0
    explained = []
    for row_index, encoded_sample in enumerate(encoded_samples):
        explanation = explainer.explain_instance(encoded_sample, predict, labels=(class_index,) if task == "classification" else (0,),
                                                 num_features=min(config["max_features"], len(names)), num_samples=config["perturbations"])
        contributions = explanation.as_list(label=output_label)
        row = samples.iloc[[row_index]]
        prediction = pipeline.predict(row)[0]
        if task == "classification":
            actual = float(pipeline.predict_proba(row)[0, class_index])
            local_predictions = np.asarray(explanation.local_pred, dtype=float).reshape(-1)
            surrogate = float(local_predictions[0])
            label = _json_value(list(pipeline.classes_)[class_index])
        else:
            actual = float(prediction)
            surrogate = float(np.asarray(explanation.local_pred).reshape(-1)[0])
            label = None
        explained.append({"sample_index": int(sample_indices[row_index]),
                          "prediction": _json_value(prediction), "output_value": actual,
                          "local_surrogate_prediction": surrogate,
                          "fidelity_r2": float(explanation.score) if math.isfinite(float(explanation.score)) else None,
                          "features": [{"condition": condition, "contribution": float(value)} for condition, value in contributions]})
    return {"method": "lime", "explainer": "LimeTabularExplainer", "output_space": "class probability" if task == "classification" else "target units",
            "selected_class": _json_value(list(pipeline.classes_)[class_index]) if task == "classification" else None,
            "samples": explained, "global_importance": [], "summary": [],
            "prediction_rows": int(prediction_count[0] + len(samples) * (2 if task == "classification" else 1)),
            "interpretation": "LIME locally approximates this model around each selected sample. Its surrogate fidelity is reported when available; contributions are not causal effects."}


def explain_fitted_model(owner, model_id, estimator, metadata, frame, config):
    if metadata.get("task") not in {"classification", "regression"} or metadata.get("learning_paradigm") != "supervised":
        raise ExplanationError("Explanations are currently supported only for retained supervised classification and regression models.")
    if not isinstance(frame, pd.DataFrame):
        raise ExplanationError("The authorized source dataset is unavailable or malformed.")
    feature_count = len(metadata.get("feature_order") or [])
    normalized = _validated_config(config, feature_count)
    selected_label = config.get("class_label")
    normalized["class_label"] = None if selected_label is None else str(selected_label)
    key = _cache_key(owner, model_id, normalized, metadata.get("dataset", {}).get("id"))
    cached = _cache_get(key)
    if cached is not None:
        cached["cached"] = True
        return cached
    available = library_availability()
    if not available[normalized["method"]]:
        package = "SHAP" if normalized["method"] == "shap" else "LIME"
        raise ExplanationError(f"{package} is not installed. Install the optional dependencies in requirements-explainability.txt and restart MLBench.")
    background, samples, _background_indices, sample_indices = _prepare_rows(frame, metadata, normalized)
    if len(samples) > MAX_EXPLAINED_ROWS:
        raise ExplanationError("Explained sample count exceeds the configured safety limit.")
    base_estimator = estimator.named_steps.get("model", estimator) if hasattr(estimator, "named_steps") else estimator
    if metadata.get("algorithm_id") == "polynomial_reg":
        from core.model_management import _validate_polynomial_prediction_work

        explanation_batch_rows = max(len(background), len(samples))
        if normalized["method"] == "lime":
            explanation_batch_rows = max(explanation_batch_rows, min(MAX_LIME_PERTURBATIONS, normalized["perturbations"]))
        evaluation_multiplier = MAX_SHAP_EVALUATIONS if normalized["method"] == "shap" else 1
        try:
            _validate_polynomial_prediction_work(estimator, explanation_batch_rows, evaluation_multiplier)
        except ValueError as exc:
            raise ExplanationError(str(exc)) from exc
    if metadata.get("algorithm_id") in {"gaussian_process_clf", "gaussian_process_reg"}:
        from core.common.gaussian_process import validate_gaussian_process_prediction

        if normalized["method"] == "shap":
            prediction_rows = _estimate_shap_rows(normalized, feature_count)
        else:
            prediction_rows = len(samples) * normalized["perturbations"]
        try:
            validate_gaussian_process_prediction(
                getattr(base_estimator, "training_rows_", len(frame)), prediction_rows,
                getattr(base_estimator, "n_features_in_", feature_count),
                len(getattr(base_estimator, "classes_", ())) or 1,
            )
        except ValueError as exc:
            raise ExplanationError(str(exc)) from exc
    if normalized["method"] == "shap":
        if not available["shap"]:
            raise ExplanationError("SHAP is unavailable.")
        class_index = _class_index(estimator, config.get("class_label")) if metadata["task"] == "classification" else 0
        try:
            result = _explain_shap(estimator, metadata, background, samples, sample_indices, normalized, metadata["task"], class_index)
        except ExplanationError:
            raise
        except Exception as exc:
            raise ExplanationError(f"SHAP could not explain this retained estimator: {type(exc).__name__}. Choose Auto or another supported method, or reduce the explanation budget.") from exc
    else:
        if not available["lime"]:
            raise ExplanationError("LIME is unavailable.")
        class_index = _class_index(estimator, config.get("class_label")) if metadata["task"] == "classification" else 0
        try:
            result = _explain_lime(estimator, metadata, background, samples, sample_indices, normalized, metadata["task"], class_index)
        except ExplanationError:
            raise
        except Exception as exc:
            raise ExplanationError(f"LIME could not explain this retained estimator: {type(exc).__name__}. Choose a compatible probability-enabled model or reduce the perturbation count.") from exc
    result.update({"model_id": model_id, "algorithm_id": metadata.get("algorithm_id"), "cached": False,
                   "configuration": normalized, "background_rows": len(background), "explained_rows": len(samples)})
    _cache_put(key, result)
    return json.loads(json.dumps(result, ensure_ascii=False, allow_nan=False))
