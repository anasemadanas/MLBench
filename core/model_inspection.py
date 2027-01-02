"""Bounded summaries of already-fitted estimators for the existing inspector."""

from __future__ import annotations

import math

import numpy as np


MAX_FEATURES = 200
MAX_CLASSES = 50
MAX_MATRIX_CELLS = 2_000
MAX_POINTS = 500


def _clean(value):
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, np.generic):
        return _clean(value.item())
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value[:MAX_POINTS]]
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in list(value.items())[:MAX_FEATURES]}
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)[:200]


def _small_array(value):
    try:
        array = np.asarray(value)
    except (TypeError, ValueError):
        return _clean(value)
    if array.ndim == 0:
        return _clean(array.item())
    if array.size <= MAX_MATRIX_CELLS:
        return _clean(array)
    if array.ndim == 1:
        return _clean(array[:MAX_POINTS])
    rows = min(array.shape[0], MAX_POINTS)
    columns = min(array.shape[1], max(1, MAX_MATRIX_CELLS // rows))
    return _clean(array[:rows, :columns])


def _id3_summary(root, feature_names, limit=3_000):
    output = []
    stack = [(root, None, None, 0)]
    total_nodes = 0
    maximum_depth = 0
    count_stack = [(root, 0)]
    while count_stack:
        current, depth = count_stack.pop()
        if not isinstance(current, dict):
            continue
        total_nodes += 1
        maximum_depth = max(maximum_depth, depth)
        count_stack.extend((child, depth + 1) for child in (current.get("branches") or {}).values())
    while stack and len(output) < limit:
        node, branch_value, parent, depth = stack.pop()
        if not isinstance(node, dict):
            continue
        index = len(output)
        counts = node.get("counts", {})
        branch_type = branch_value[0] if isinstance(branch_value, (list, tuple)) and len(branch_value) == 2 else None
        branch_display = branch_value[1] if isinstance(branch_value, (list, tuple)) and len(branch_value) == 2 else branch_value
        output.append({
            "id": index,
            "parent": parent,
            "branch_value": _clean(branch_display),
            "branch_type": _clean(branch_type),
            "feature": feature_names[node["feature"]] if isinstance(node.get("feature"), int) and node["feature"] < len(feature_names) else None,
            "prediction": _clean(node.get("prediction")),
            "class_counts": {str(key): int(value) for key, value in list(counts.items())[:MAX_CLASSES]},
            "is_leaf": node.get("feature") is None,
            "child_count": len(node.get("branches") or {}),
            "omitted_child_count": max(0, len(node.get("branches") or {}) - MAX_CLASSES),
        })
        branches = node.get("branches") or {}
        for value, child in reversed(list(branches.items())[:MAX_CLASSES]):
            stack.append((child, value, index, depth + 1))
    root_branch_count = len(root.get("branches") or {}) if isinstance(root, dict) else 0
    return {
        "nodes": output,
        "total_node_count": total_nodes,
        "max_depth": maximum_depth,
        "root_branch_count": root_branch_count,
        "truncated": bool(stack) or any(node["omitted_child_count"] for node in output),
        "node_limit": limit,
    }


def _parameter_summary(estimator):
    if not callable(getattr(estimator, "get_params", None)):
        return {}
    return {
        str(key): _clean(value)
        for key, value in estimator.get_params(deep=False).items()
        if isinstance(value, (str, bool, int, float, type(None), np.generic))
    }


def _component(name, estimator, *, weight=None, stage=None):
    wrapper_class = None
    named_steps = getattr(estimator, "named_steps", None)
    if named_steps:
        wrapper_class = type(estimator).__name__
        fitted = named_steps.get("model")
        if fitted is None:
            fitted = named_steps.get("estimator")
        if fitted is None and named_steps:
            fitted = list(named_steps.values())[-1]
        if fitted is not None:
            estimator = fitted
    item = {
        "name": str(name),
        "class_name": type(estimator).__name__,
        "module": type(estimator).__module__,
        "parameters": _parameter_summary(estimator),
        "fitted": bool(hasattr(estimator, "n_features_in_") or hasattr(estimator, "tree_") or hasattr(estimator, "coef_")),
    }
    if wrapper_class is not None:
        item["wrapper_class"] = wrapper_class
    if weight is not None:
        item["weight"] = _clean(weight)
    if stage is not None:
        item["stage"] = int(stage)
    tree = getattr(estimator, "tree_", None)
    if tree is not None and hasattr(tree, "node_count"):
        item["tree_node_count"] = int(tree.node_count)
    return item


def _kernel_summary(kernel):
    if kernel is None:
        return None
    result = {"class_name": type(kernel).__name__, "structure": str(kernel)[:500]}
    for attribute in ("theta", "bounds"):
        if hasattr(kernel, attribute):
            result[attribute] = _small_array(getattr(kernel, attribute))
    get_params = getattr(kernel, "get_params", None)
    if callable(get_params):
        parameters = get_params(deep=True)
        result["hyperparameters"] = {
            str(name): _clean(value) for name, value in list(parameters.items())[:MAX_FEATURES]
            if isinstance(value, (str, bool, int, float, type(None), np.generic, list, tuple, np.ndarray))
        }
    return result


def _gaussian_process_summary(estimator):
    class_name = type(estimator).__name__
    if class_name not in {"GaussianProcessClassifier", "GaussianProcessRegressor",
                          "GaussianProcessClassifierAdapter", "GaussianProcessRegressorAdapter"}:
        return None
    native = getattr(estimator, "estimator_", estimator)
    native_class = type(native).__name__
    if native_class not in {"GaussianProcessClassifier", "GaussianProcessRegressor"}:
        return None
    summary = {
        "kind": "classification" if native_class.endswith("Classifier") else "regression",
        "fitted_estimator": native_class,
        "configured_kernel": _kernel_summary(getattr(native, "kernel", None)),
        "log_marginal_likelihood": _clean(getattr(native, "log_marginal_likelihood_value_", None)),
        "n_features": int(getattr(native, "n_features_in_", getattr(estimator, "n_features_in_", 0))),
        "n_training_rows": int(getattr(estimator, "training_rows_", 0) or
                                getattr(getattr(native, "X_train_", None), "shape", [0])[0]),
    }
    fitted_kernels = []
    if native_class == "GaussianProcessRegressor":
        kernel = getattr(native, "kernel_", None)
        if kernel is not None:
            fitted_kernels.append({"model_index": 0, "optimized_kernel": _kernel_summary(kernel),
                                   "log_marginal_likelihood": _clean(getattr(native, "log_marginal_likelihood_value_", None)),
                                   "n_training_rows": int(getattr(native, "X_train_", np.empty((0, 0))).shape[0])})
        target = getattr(native, "y_train_", None)
        summary["n_targets"] = int(target.shape[1]) if getattr(target, "ndim", 1) > 1 else 1
    else:
        classes = list(getattr(native, "classes_", getattr(estimator, "classes_", [])))
        summary["class_labels"] = _clean(classes[:MAX_CLASSES])
        summary["class_count"] = _small_array(getattr(native, "class_count_", None)) if hasattr(native, "class_count_") else None
        base = getattr(native, "base_estimator_", None)
        submodels = list(getattr(base, "estimators_", [])) if base is not None else []
        if not submodels and base is not None:
            submodels = [base]
        is_ovr = type(base).__name__ == "OneVsRestClassifier"
        if type(base).__name__ == "OneVsOneClassifier":
            from itertools import combinations
            model_labels = list(combinations(classes, 2))
        else:
            model_labels = [(label,) for label in classes] if is_ovr else [tuple(classes[:2])]
        for index, model in enumerate(submodels[:MAX_CLASSES]):
            fitted = getattr(model, "kernel_", None)
            if fitted is None:
                continue
            item = {"model_index": index, "optimized_kernel": _kernel_summary(fitted),
                    "log_marginal_likelihood": _clean(getattr(model, "log_marginal_likelihood_value_", None)),
                    "n_training_rows": int(getattr(model, "X_train_", np.empty((0, 0))).shape[0])}
            if index < len(model_labels): item["class_labels"] = _clean(list(model_labels[index]))
            fitted_kernels.append(item)
        if fitted_kernels:
            summary["n_training_rows"] = max(item["n_training_rows"] for item in fitted_kernels)
        summary["multi_class_strategy"] = getattr(native, "multi_class", None)
        summary["kernel_model_count"] = len(fitted_kernels)
        summary["kernel_models_truncated"] = len(submodels) > MAX_CLASSES
    summary["fitted_kernels"] = fitted_kernels
    summary["uncertainty_visualization"] = "Unavailable without additional prediction; not computed during inspection."
    summary["kernel_matrix_visualization"] = "Unavailable because no bounded fitted kernel matrix was retained; not computed during inspection."
    return summary


def _ensemble_architecture(estimator):
    class_name = type(estimator).__name__
    if class_name not in {
        "VotingClassifier", "VotingRegressor", "StackingClassifier", "StackingRegressor",
        "BaggingClassifier", "BaggingRegressor", "RandomForestClassifier", "RandomForestRegressor",
        "ExtraTreesClassifier", "ExtraTreesRegressor", "AdaBoostClassifier", "AdaBoostRegressor",
        "GradientBoostingClassifier", "GradientBoostingRegressor",
    }:
        return None
    architecture = {"estimator_class": class_name, "task": "classification" if class_name.endswith("Classifier") else "regression",
                    "components": [], "truncated": False, "component_limit": 100}
    if class_name.startswith("Voting") or class_name.startswith("Stacking"):
        fitted = getattr(estimator, "named_estimators_", {})
        configured = getattr(estimator, "estimators", []) or []
        components = []
        for name, _configured_estimator in configured:
            component = fitted.get(name) if hasattr(fitted, "get") else None
            if component is None or component == "drop":
                continue
            components.append(_component(name, component))
        architecture["truncated"] = len(components) > 100
        architecture["components"] = components[:100]
        if class_name.startswith("Voting"):
            weights = getattr(estimator, "weights", None)
            count = len(components)
            effective = ([1.0 / count] * count if count and weights is None
                         else [float(value) for value in list(weights)[:count]] if weights is not None else [])
            for component, weight in zip(architecture["components"], effective):
                component["weight"] = weight
            architecture.update({"kind": "voting", "aggregation": (
                ("weighted hard vote" if weights is not None else "hard majority vote")
                if class_name == "VotingClassifier" and getattr(estimator, "voting", "hard") == "hard"
                else "weighted mean of class probabilities" if class_name == "VotingClassifier"
                else "weighted arithmetic mean of component predictions"
            ), "voting": getattr(estimator, "voting", None), "configured_weights": _clean(weights),
                "effective_weights": effective, "estimator_count_total": len(components)})
        else:
            final = getattr(estimator, "final_estimator_", None)
            architecture.update({"kind": "stacking", "aggregation": "out-of-fold base-estimator outputs feed the fitted final estimator",
                                 "passthrough": bool(getattr(estimator, "passthrough", False)),
                                 "final_estimator": _component("final_estimator", final) if final is not None else None,
                                 "estimator_count_total": len(components) + int(final is not None)})
    elif class_name.startswith("GradientBoosting"):
        raw = np.asarray(getattr(estimator, "estimators_", []), dtype=object)
        stages, outputs = raw.shape if raw.ndim == 2 else (len(raw), 1)
        count = min(int(raw.size), 100)
        architecture["components"] = [_component(
            f"stage_{index // max(1, outputs) + 1}_output_{index % max(1, outputs) + 1}", raw.ravel()[index],
            weight=getattr(estimator, "learning_rate", None), stage=index // max(1, outputs) + 1,
        ) for index in range(count)]
        architecture.update({"kind": "boosting", "aggregation": "sequential additive tree contributions; not independent estimator votes",
                             "stage_count": int(stages), "output_trees_per_stage": int(outputs),
                             "estimator_count_total": int(raw.size),
                             "truncated": int(raw.size) > 100, "learning_rate": _clean(getattr(estimator, "learning_rate", None))})
    else:
        raw = np.asarray(getattr(estimator, "estimators_", []), dtype=object).ravel()
        weights = getattr(estimator, "estimator_weights_", None)
        architecture["components"] = [
            _component(f"estimator_{index + 1}", model,
                       weight=(float(weights[index]) if weights is not None and index < len(weights) else None),
                       stage=index + 1 if class_name.startswith("AdaBoost") else None)
            for index, model in enumerate(raw[:100])
        ]
        architecture["kind"] = "boosting" if class_name.startswith("AdaBoost") else "parallel_ensemble"
        architecture["aggregation"] = (
            "sequential reweighted estimator contributions"
            if class_name.startswith("AdaBoost") else
            "mean of estimator predictions" if class_name.endswith("Regressor") else
            "majority vote across estimator predictions"
        )
        architecture["truncated"] = len(raw) > 100
        architecture["estimator_count_total"] = int(len(raw))
    return architecture


def inspect_fitted(estimator, feature_names, *, algorithm_id, algorithm_name=None, provenance=None):
    """Return data supported by fitted attributes; never calls fit/predict/transform."""
    all_feature_names = list(feature_names)
    feature_names = [str(name) for name in all_feature_names[:MAX_FEATURES]]
    summary = {
        "algorithm_id": algorithm_id,
        "algorithm_name": str(algorithm_name or algorithm_id or "Fitted model"),
        "implementation": (provenance or {}).get("implementation", "unknown"),
        "estimator_class": f"{type(estimator).__module__}.{type(estimator).__name__}",
        "feature_names": feature_names,
        "class_order": _clean(getattr(estimator, "classes_", None)),
        "inspection": {},
        "truncated": len(all_feature_names) > MAX_FEATURES,
        "total_features": len(all_feature_names),
        "truncated_fields": [],
        "truncation_policy": f"Arrays are bounded to {MAX_MATRIX_CELLS} matrix cells or {MAX_POINTS} vector values; feature names to {MAX_FEATURES}.",
    }
    details = summary["inspection"]
    gaussian_process = _gaussian_process_summary(estimator)
    if gaussian_process is not None:
        details["gaussian_process"] = gaussian_process
    architecture = _ensemble_architecture(estimator)
    if architecture is not None:
        details["ensemble_architecture"] = architecture
    if all(hasattr(estimator, name) for name in ("term_features_", "term_names_", "term_scores_")):
        term_features = list(estimator.term_features_)
        term_names = list(estimator.term_names_)
        term_scores = list(estimator.term_scores_)
        details["explainable_boosting_terms"] = {
            "term_count": len(term_features),
            "terms": [{
                "name": str(term_names[index]) if index < len(term_names) else f"term_{index}",
                "feature_indices": [int(value) for value in term_features[index]],
                "score_shape": list(np.asarray(term_scores[index]).shape),
                "score_sample": _small_array(np.asarray(term_scores[index]).reshape(-1)[:MAX_POINTS]),
            } for index in range(min(len(term_features), len(term_scores), MAX_FEATURES))],
            "truncated": max(len(term_features), len(term_scores)) > MAX_FEATURES,
        }
    for attribute in (
        "class_log_prior_", "class_prior_", "class_count_", "feature_count_", "feature_log_prob_",
        "feature_log_likelihood_", "category_count_", "n_categories_", "theta_", "var_", "coef_", "intercept_", "support_",
        "n_support_", "support_vectors_", "dual_coef_", "_intercept_", "means_", "priors_",
        "covariance_", "covariances_", "explained_variance_ratio_", "explained_variance_", "components_",
        "singular_values_", "centroids_",
        "cluster_centers_", "core_sample_indices_", "reachability_", "children_", "distances_",
        "weights_", "feature_importances_", "negative_outlier_factor_", "offset_", "q_table", "coefs_",
        "encoder_weights_", "encoder_bias_", "decoder_weights_", "decoder_bias_", "projection_",
        "training_loss_", "reconstruction_loss_",
        "x_loadings_", "y_loadings_", "x_weights_", "y_weights_", "x_scores_", "y_scores_",
        "location_", "precision_", "X_thresholds_", "y_thresholds_", "cluster_centers_indices_",
        "sigma_", "scores_", "n_iter_", "threshold_", "noise_variance_",
    ):
        if hasattr(estimator, attribute):
            try:
                array = np.asarray(getattr(estimator, attribute), dtype=object)
            except (TypeError, ValueError):
                summary["truncated_fields"].append(attribute)
                continue
            if array.ndim == 1 and array.size > MAX_POINTS or array.ndim > 1 and array.size > MAX_MATRIX_CELLS:
                summary["truncated_fields"].append(attribute)
    if callable(getattr(estimator, "get_params", None)):
        details["estimator_parameters"] = {
            key: _clean(value) for key, value in estimator.get_params(deep=False).items()
            if isinstance(value, (str, bool, int, float, type(None), np.generic))
        }
    # Explicit capability checks against fitted estimator attributes, not display names.
    if hasattr(estimator, "tree_"):
        if hasattr(estimator.tree_, "node_count"):
            details["tree"] = "Use the existing fitted tree renderer."
        elif isinstance(estimator.tree_, dict):
            details["categorical_id3_tree"] = _id3_summary(estimator.tree_, feature_names)
    elif hasattr(estimator, "estimators_"):
        details["ensemble"] = {
            "estimator_count": int(np.asarray(estimator.estimators_, dtype=object).size),
            "weights": _small_array(getattr(estimator, "estimator_weights_", [])),
            "feature_importances": _small_array(getattr(estimator, "feature_importances_", [])),
        }
    if hasattr(estimator, "class_log_prior_"):
        details["class_log_prior"] = _small_array(estimator.class_log_prior_)
    if hasattr(estimator, "class_prior_"):
        details["class_prior"] = _small_array(estimator.class_prior_)
    if hasattr(estimator, "class_count_"):
        details["class_count"] = _small_array(estimator.class_count_)
    for attribute in ("feature_count_", "feature_log_prob_", "feature_log_likelihood_"):
        if hasattr(estimator, attribute):
            key = "complement_feature_weights" if type(estimator).__name__ == "ComplementNB" and attribute == "feature_log_prob_" else attribute.removesuffix("_")
            details[key] = _small_array(getattr(estimator, attribute))
    for attribute in ("class_counts_", "class_priors_", "feature_counts_", "feature_totals_"):
        if hasattr(estimator, attribute):
            details[attribute.removesuffix("_")] = _clean(getattr(estimator, attribute))
    if all(hasattr(estimator, attribute) for attribute in ("feature_counts_", "feature_totals_", "classes_")):
        # Retain the fitted, smoothed P(class | feature category) tables used by
        # the custom categorical estimator. This is a bounded summary, not a
        # sample prediction and does not invoke estimator methods.
        remaining_cells = MAX_MATRIX_CELLS
        conditionals = []
        classes = list(estimator.classes_[:MAX_CLASSES])
        alpha = float(getattr(estimator, "alpha", 1.0))
        for index, (by_class, totals) in enumerate(zip(estimator.feature_counts_, estimator.feature_totals_)):
            if remaining_cells < len(classes):
                break
            category_keys = list(totals)[:remaining_cells // max(1, len(classes))]
            probabilities = [
                [
                    float((by_class[label].get(category, 0) + alpha) /
                          (totals.get(category, 0) + alpha * len(estimator.classes_)))
                    for category in category_keys
                ]
                for label in classes
            ]
            conditionals.append({
                "feature": feature_names[index] if index < len(feature_names) else f"Feature {index + 1}",
                "class_order": _clean(classes),
                "categories": [_clean(category[1] if isinstance(category, tuple) and len(category) == 2 else category)
                               for category in category_keys],
                "probabilities": probabilities,
            })
            remaining_cells -= len(classes) * len(category_keys)
        if conditionals:
            details["categorical_conditionals"] = conditionals
            if remaining_cells <= 0 or len(conditionals) < len(estimator.feature_counts_):
                summary["truncated_fields"].append("categorical_conditionals")
    if hasattr(estimator, "n_iter_") and hasattr(estimator, "n_trees_per_iteration_"):
        details["boosting_summary"] = {
            "stage_count": int(estimator.n_iter_),
            "trees_per_stage": int(estimator.n_trees_per_iteration_),
            "train_score": _small_array(getattr(estimator, "train_score_", [])),
            "validation_score": _small_array(getattr(estimator, "validation_score_", [])),
            "individual_trees_available": False,
        }
    for attribute in ("theta_", "var_"):
        if hasattr(estimator, attribute):
            details[attribute.removesuffix("_")] = _small_array(getattr(estimator, attribute))
    for attribute in ("coef_", "intercept_"):
        if hasattr(estimator, attribute):
            details[attribute.removesuffix("_")] = _small_array(getattr(estimator, attribute))
    for attribute in ("support_", "n_support_", "support_vectors_", "dual_coef_", "_intercept_"):
        if hasattr(estimator, attribute):
            details[attribute.removesuffix("_")] = _small_array(getattr(estimator, attribute))
    for attribute in (
        "means_", "priors_", "category_count_", "n_categories_", "covariance_", "covariances_", "explained_variance_ratio_",
        "explained_variance_", "singular_values_", "components_", "scalings_", "rotations_", "centroids_",
        "children_", "distances_", "weights_", "feature_importances_", "label_distributions_",
        "transduction_", "negative_outlier_factor_", "offset_", "encoder_weights_", "encoder_bias_",
        "decoder_weights_", "decoder_bias_", "projection_", "training_loss_", "reconstruction_loss_",
        "x_loadings_", "y_loadings_", "x_weights_", "y_weights_", "x_scores_", "y_scores_",
        "location_", "precision_", "X_thresholds_", "y_thresholds_", "cluster_centers_indices_",
        "sigma_", "scores_", "n_iter_", "threshold_", "noise_variance_",
    ):
        if hasattr(estimator, attribute):
            details[attribute.removesuffix("_")] = _small_array(getattr(estimator, attribute))
    if hasattr(estimator, "cluster_centers_"):
        details["cluster_centers"] = _small_array(estimator.cluster_centers_)
    if hasattr(estimator, "n_samples_fit_") or hasattr(estimator, "effective_metric_"):
        details["neighbor_index"] = {
            "fitted_sample_count": int(getattr(estimator, "n_samples_fit_", 0)),
            "effective_metric": _clean(getattr(estimator, "effective_metric_", None)),
            "effective_metric_parameters": _clean(getattr(estimator, "effective_metric_params_", {})),
            "fit_method": _clean(getattr(estimator, "_fit_method", None)),
            "leaf_size": _clean(getattr(estimator, "leaf_size", None)),
            "radius": _clean(getattr(estimator, "radius", None)),
        }
    if hasattr(estimator, "support_vectors_"):
        details["support_vector_count"] = int(np.asarray(estimator.support_vectors_).shape[0])
    if hasattr(estimator, "estimators_"):
        components = np.asarray(estimator.estimators_, dtype=object).ravel()
        details["components"] = [f"{type(item).__module__}.{type(item).__name__}" for item in components[:50]]
        final_estimator = getattr(estimator, "final_estimator_", None)
        if final_estimator is not None:
            details["final_estimator"] = f"{type(final_estimator).__module__}.{type(final_estimator).__name__}"
    if hasattr(estimator, "labels_"):
        labels = np.asarray(estimator.labels_)
        values, counts = np.unique(labels, return_counts=True)
        details["cluster_sizes"] = {str(value): int(count) for value, count in zip(values[:MAX_CLASSES], counts[:MAX_CLASSES])}
    if hasattr(estimator, "core_sample_indices_"):
        indices = np.asarray(estimator.core_sample_indices_)
        details["core_sample_count"] = int(len(indices))
        details["core_sample_indices"] = _small_array(indices)
    if hasattr(estimator, "reachability_"):
        details["reachability"] = _small_array(estimator.reachability_)
    if hasattr(estimator, "q_table"):
        details["q_table"] = _small_array(estimator.q_table)
    if hasattr(estimator, "coefs_"):
        details["network_layers"] = {
            "dimensions": [int(matrix.shape[0]) for matrix in estimator.coefs_]
            + ([int(estimator.coefs_[-1].shape[1])] if estimator.coefs_ else []),
            "activations": getattr(estimator, "activation", None),
            "weight_summaries": [
                {"shape": list(matrix.shape), "mean": float(np.mean(matrix)),
                 "standard_deviation": float(np.std(matrix)), "values": _small_array(matrix)}
                for matrix in estimator.coefs_[:10]
            ],
            "bias_summaries": [_small_array(item) for item in estimator.intercepts_[:10]],
            "loss_history": _small_array(getattr(estimator, "loss_curve_", [])),
        }
    summary["available_sections"] = sorted(details)
    return summary


def retain_fitted(run_id, algorithm_id, estimator, *, algorithm_name=None, feature_names=None, owner=None,
                  provenance=None, source="fitted benchmark estimator"):
    """Store one bounded summary in the existing TTL/session-scoped artifact store."""
    import tree_visualization

    names = feature_names or list(getattr(estimator, "feature_names_in_", []))
    if not names:
        names = [f"feature_{index}" for index in range(int(getattr(estimator, "n_features_in_", 0)))]
    summary = inspect_fitted(estimator, names, algorithm_id=algorithm_id, algorithm_name=algorithm_name, provenance=provenance)
    return tree_visualization.save(
        run_id, algorithm_id, 0, 1,
        {"algorithm_id": algorithm_id, "algorithm_name": str(algorithm_name or algorithm_id or "Fitted model"), "repeat": 0, "fold": 1,
         "provenance": source, "inspection_summary": summary}, owner=owner,
    )


_UNSUPPORTED = "The implementation does not expose a retained fitted artifact for this operation."


def capabilities(metadata):
    """Describe extraction operations from implementation provenance and task metadata."""
    provenance = metadata.get("implementation_metadata") or {}
    implementation_class = provenance.get("class", "")
    paradigm = metadata.get("learning_paradigm")
    result_data = {
        "unsupervised": "Retained labels, embeddings, or scores in the existing benchmark result; no estimator internals are retained.",
        "semi_supervised": "Retained label predictions and class distribution in the existing benchmark result.",
        "self_supervised": "Retained embeddings and training-loss data in the existing benchmark result.",
        "reinforcement": "Retained Q-table and reward history in the existing benchmark result when exposed by the agent.",
    }
    specialized_classes = {
        "DecisionTreeClassifier", "DecisionTreeRegressor", "ExtraTreeClassifier", "ExtraTreeRegressor",
        "RandomForestClassifier", "RandomForestRegressor", "ExtraTreesClassifier", "ExtraTreesRegressor",
        "BaggingClassifier", "BaggingRegressor", "AdaBoostClassifier", "AdaBoostRegressor",
        "GradientBoostingClassifier", "GradientBoostingRegressor", "GaussianProcessClassifier",
        "GaussianProcessRegressor", "GaussianProcessClassifierAdapter", "GaussianProcessRegressorAdapter",
        "GaussianNB", "CategoricalNB", "CategoricalNaiveBayes",
        "Perceptron", "NearestCentroid", "LinearDiscriminantAnalysis", "QuadraticDiscriminantAnalysis",
        "HistGradientBoostingClassifier", "HistGradientBoostingRegressor", "KNeighborsClassifier",
        "KNeighborsRegressor", "RadiusNeighborsClassifier", "RadiusNeighborsRegressor",
        "ExplainableBoostingClassifier", "ExplainableBoostingRegressor",
    }
    if paradigm == "supervised":
        inspector_type = ("Specialized fitted visualization" if implementation_class in specialized_classes
                          else "Meaningful structured fitted summary")
        inspector_reason = "Uses retained public fitted attributes; inspection does not call fit, predict, or build a kernel matrix."
    elif paradigm in result_data:
        inspector_type = "Meaningful structured fitted summary"
        inspector_reason = result_data[paradigm]
    else:
        inspector_type = "Unsupported visualization"
        inspector_reason = "No supported fitted or retained result artifact is defined for this estimator contract."
    return {
        "implementation": provenance.get("implementation", "unknown"),
        "provenance": {key: provenance.get(key) for key in ("library", "module", "class", "implementation")},
        "benchmark_inspection": paradigm == "supervised",
        "result_inspection": paradigm in result_data,
        "result_data_description": result_data.get(paradigm),
        "inspector_classification": inspector_type,
        "inspector_reason": inspector_reason,
        "details": (
            "Available fitted attributes are shown after an explicit inspection request."
            if metadata.get("learning_paradigm") == "supervised"
            else _UNSUPPORTED
        ),
        "tree": implementation_class in {
            "DecisionTreeClassifier", "DecisionTreeRegressor",
            "RandomForestClassifier", "RandomForestRegressor", "ExtraTreesClassifier", "ExtraTreesRegressor",
            "BaggingClassifier", "BaggingRegressor", "AdaBoostClassifier", "AdaBoostRegressor",
            "GradientBoostingClassifier", "GradientBoostingRegressor",
        },
        "explainable_boosting_terms": implementation_class in {
            "ExplainableBoostingClassifier", "ExplainableBoostingRegressor",
        },
        "categorical_id3_summary": implementation_class == "CategoricalID3Classifier",
        "naive_bayes_parameters": implementation_class in {
            "GaussianNB", "MultinomialNB", "BernoulliNB", "ComplementNB", "CategoricalNB", "CategoricalNaiveBayes",
        },
        "linear_coefficients": implementation_class in {
            "LogisticRegression", "LinearRegression", "Ridge", "RidgeClassifier", "Lasso", "ElasticNet",
            "LinearSVC", "LinearSVR", "SGDClassifier", "SGDRegressor", "Perceptron", "PassiveAggressiveClassifier",
        },
        "knn_neighbors_on_final_model": implementation_class in {"KNeighborsClassifier", "KNeighborsRegressor"},
        "svm_parameters": implementation_class in {"SVC", "NuSVC", "SVR", "NuSVR", "OneClassSVM", "LinearSVC", "LinearSVR"},
        "neural_network_weights": implementation_class in {"MLPClassifier", "MLPRegressor", "LinearContrastive", "DenoisingAutoencoder"},
        "unsupported_notes": (
            ["Histogram Gradient Boosting predictor-tree internals are not read because they are not a stable public fitted interface."]
            if implementation_class in {"HistGradientBoostingClassifier", "HistGradientBoostingRegressor"}
            else []
        ),
        "reason_if_unsupported": _UNSUPPORTED,
    }
