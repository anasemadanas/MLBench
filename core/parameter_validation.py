import math
import re
from itertools import product
from sklearn.neighbors import BallTree, KDTree


def _value_type(value):
    if isinstance(value, bool):
        return "checkbox"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    return None


def _matches_type(value, parameter_type):
    if parameter_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if parameter_type == "number":
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )
    if parameter_type == "string":
        return isinstance(value, str)
    if parameter_type == "integer_or_auto":
        return (isinstance(value, int) and not isinstance(value, bool)) or value == "auto"
    if parameter_type == "count_fraction":
        return value is None or (
            isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value)
        ) or isinstance(value, str)
    if parameter_type == "checkbox":
        return isinstance(value, bool)
    if parameter_type == "json":
        def finite_json(item, depth=0):
            if depth > 4:
                return False
            if item is None or isinstance(item, (str, bool)):
                return True
            if isinstance(item, (int, float)):
                return not isinstance(item, bool) and math.isfinite(item)
            if isinstance(item, list):
                return len(item) <= 200 and all(finite_json(entry, depth + 1) for entry in item)
            if isinstance(item, dict):
                return len(item) <= 100 and all(
                    isinstance(key, str) and len(key) <= 100 and finite_json(entry, depth + 1)
                    for key, entry in item.items()
                )
            return False
        return finite_json(value)
    if parameter_type == "choice_list":
        return isinstance(value, list) and all(isinstance(item, str) for item in value)
    return False


def _typed_numeric_value(value, definition, name, prefix, context):
    marker = "__mlbench_numeric_mode__"
    if not isinstance(value, dict):
        if value is None:
            value = {marker: "none", "value": None}
        elif isinstance(value, bool):
            raise ValueError(f"{prefix}: parameter '{name}' is not a valid count/fraction value.")
        elif isinstance(value, int):
            value = {marker: "count", "value": value}
        elif isinstance(value, float):
            value = {marker: "fraction", "value": value}
        elif isinstance(value, str):
            value = {marker: "native", "value": value}
        else:
            raise ValueError(f"{prefix}: parameter '{name}' is not a valid count/fraction value.")
    if isinstance(value, dict):
        if set(value) != {marker, "value"} or value.get(marker) not in {"count", "fraction", "native", "none"}:
            raise ValueError(f"{prefix}: parameter '{name}' has an invalid count/fraction value.")
        mode, number = value[marker], value["value"]
        if mode == "none":
            if not definition.get("nullable") or number is not None:
                raise ValueError(f"{prefix}: parameter '{name}' does not allow None.")
            return None
        if mode == "native":
            choices = definition.get("native_options", [])
            if number not in choices:
                raise ValueError(f"{prefix}: parameter '{name}' native value must be one of: {', '.join(map(str, choices))}.")
            return number
        if mode == "count":
            if not isinstance(number, int) or isinstance(number, bool):
                raise ValueError(f"{prefix}: parameter '{name}' Count mode requires an integer.")
            minimum = definition.get("minimum", 1)
            maximum = definition.get("maximum")
            if isinstance(maximum, str):
                maximum = context.get(maximum)
            if number < minimum or (maximum is not None and number > maximum):
                raise ValueError(f"{prefix}: parameter '{name}' count must be between {minimum} and {maximum or 'the available training data'}.")
            return number
        if not isinstance(number, (int, float)) or isinstance(number, bool) or not math.isfinite(number):
            raise ValueError(f"{prefix}: parameter '{name}' Fraction mode requires a finite number.")
        fraction = float(number)
        fraction_minimum = definition.get("fraction_minimum", 0)
        fraction_maximum = definition.get("fraction_maximum", 1)
        invalid_minimum = fraction <= fraction_minimum if definition.get("fraction_exclusive_minimum", True) else fraction < fraction_minimum
        if invalid_minimum or fraction > fraction_maximum:
            operator = "greater than" if definition.get("fraction_exclusive_minimum", True) else "at least"
            raise ValueError(f"{prefix}: parameter '{name}' fraction must be {operator} {fraction_minimum} and at most {fraction_maximum}.")
        return fraction
    # Legacy scalar values remain meaningful: JSON integers are counts and
    # floats are fractions. Explicit new UI values always use the tagged form.
    return value


def normalize_parameter_for_estimator(metadata, name, value, context=None):
    definition = metadata.get("parameter_schema", {}).get(name, {})
    if definition.get("type") != "count_fraction":
        return value
    prefix = f"{metadata.get('name', metadata.get('id', 'Algorithm'))} ({metadata.get('id', 'unknown')})"
    return _typed_numeric_value(value, definition, name, prefix, context or {})


def validate_target_parameter_constraints(metadata, parameters, target):
    algorithm_id = metadata.get("id", "unknown")
    loss = parameters.get("loss")
    if target is None:
        return
    domain = None
    if algorithm_id in {"gamma_reg"} or (algorithm_id == "hist_gradient_boosting_reg" and loss == "gamma"):
        domain = "strictly positive"
    elif algorithm_id == "poisson_reg" or (algorithm_id == "hist_gradient_boosting_reg" and loss == "poisson") or (algorithm_id == "mlp_reg" and loss == "poisson"):
        domain = "non-negative"
    elif algorithm_id == "tweedie_reg":
        try:
            power = float(parameters.get("power", 0.0))
        except (TypeError, ValueError, OverflowError):
            raise ValueError("TweedieRegressor power must be a finite number.")
        if not math.isfinite(power) or power > 3:
            raise ValueError("TweedieRegressor power must be finite and no greater than 3.")
        if power >= 2:
            domain = "strictly positive"
        elif power >= 1:
            domain = "non-negative"
    if domain is None:
        return
    try:
        values = [float(value) for value in target]
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{metadata.get('name', algorithm_id)}: loss='{loss}' requires a finite numeric target that is {domain}.")
    valid = all(math.isfinite(value) and (value > 0 if domain == "strictly positive" else value >= 0) for value in values)
    if not values or not valid:
        if algorithm_id == "tweedie_reg":
            raise ValueError(f"{metadata.get('name', algorithm_id)}: power={parameters.get('power', 0.0)} requires every training target value to be {domain}.")
        if algorithm_id in {"poisson_reg", "gamma_reg"}:
            raise ValueError(f"{metadata.get('name', algorithm_id)} requires every training target value to be {domain}.")
        raise ValueError(f"{metadata.get('name', algorithm_id)}: loss='{loss}' requires every target value to be {domain}.")


def validate_parameter_grid(metadata, parameter_grid, context=None, maximum_candidates=100, target=None):
    """Reject incompatible conditional search candidates before fitting starts."""
    if not isinstance(parameter_grid, dict):
        raise ValueError(f"{metadata.get('name', metadata.get('id', 'Algorithm'))}: search parameters must be an object.")
    algorithm_id = metadata.get("id", "unknown")
    search_restricted = {
        "voting_clf": {"base_estimators", "n_estimators", "n_neighbors"},
        "voting_reg": {"base_estimators", "n_estimators", "n_neighbors"},
        "stacking_clf": {"base_estimators", "final_estimator", "n_estimators", "n_neighbors"},
        "stacking_reg": {"base_estimators", "final_estimator", "n_estimators", "n_neighbors"},
        "lda": {"covariance_estimator"},
        "qda": {"covariance_estimator"},
    }.get(algorithm_id, set())
    restricted = sorted(set(parameter_grid) & search_restricted)
    if restricted:
        raise ValueError(
            f"{metadata.get('name', algorithm_id)} ({algorithm_id}): search cannot tune factory-only setting(s) "
            f"{', '.join(restricted)}. Configure these explicitly before search; no estimator fit was started."
        )
    names = list(parameter_grid)
    values = [parameter_grid[name] for name in names]
    for name, options in zip(names, values):
        if not isinstance(options, list) or not options:
            raise ValueError(f"{metadata.get('name', metadata.get('id', 'Algorithm'))}: search values for '{name}' must be a non-empty list.")
    candidates = math.prod(len(items) for items in values) if values else 0
    if candidates > maximum_candidates:
        raise ValueError(f"Search configuration has {candidates} parameter combinations; validation is limited to {maximum_candidates} candidates.")
    for candidate_values in product(*values):
        candidate = validate_algorithm_parameters(metadata, dict(zip(names, candidate_values)), context)
        validate_target_parameter_constraints(metadata, candidate, target)
    return candidates


def validate_algorithm_parameters(metadata, parameters, context=None, validate_required=True):
    algorithm_id = metadata.get("id", "unknown")
    algorithm_name = metadata.get("name", algorithm_id)
    prefix = f"{algorithm_name} ({algorithm_id})"
    if not isinstance(parameters, dict):
        raise ValueError(f"{prefix}: parameters must be an object.")
    parameters = dict(parameters)
    context = context or {}
    if algorithm_id in {"kmeans", "minibatch_kmeans"}:
        n_init = parameters.get("n_init")
        if isinstance(n_init, str) and re.fullmatch(r"[1-9][0-9]*", n_init):
            # Older UI/config versions serialized integer n_init choices as strings.
            parameters["n_init"] = int(n_init)

    defaults = metadata.get("default_parameters", {})
    schema = metadata.get("parameter_schema", {})
    system_parameters = metadata.get("system_parameters", {})
    supported = set(defaults) | set(schema) | set(system_parameters)
    for name in sorted(set(parameters) - supported):
        raise ValueError(f"{prefix}: parameter '{name}' is not supported.")

    for name, definition in schema.items():
        if definition.get("type") == "count_fraction" and name in parameters:
            parameters[name] = _typed_numeric_value(parameters[name], definition, name, prefix, context)

    catalog_defaults = metadata.get("parameters", {})
    effective = {**defaults, **catalog_defaults, **parameters}
    required = set(metadata.get("required_parameters", []))
    required.update(
        name for name, definition in schema.items()
        if isinstance(definition, dict) and definition.get("required") is True
    )
    if validate_required:
        missing = sorted(
            name for name in required
            if name not in effective
            or effective[name] is None
            or (isinstance(effective[name], str) and not effective[name].strip())
        )
        if missing:
            raise ValueError(
                f"{prefix}: required parameter(s) missing: {', '.join(missing)}."
            )

    definitions = {**system_parameters, **schema}
    if algorithm_id in {"stacking_clf", "stacking_reg"}:
        cv = effective.get("cv", 5)
        training_samples = context.get("training_samples", context.get("samples"))
        if isinstance(cv, int) and not isinstance(cv, bool) and training_samples is not None and cv > min(10, training_samples):
            raise ValueError(f"{prefix}: cv must not exceed 10 or the available training sample count.")
        components = effective.get("base_estimators", [])
        if algorithm_id == "stacking_clf":
            minimum_class_count = context.get("minimum_class_count")
            if minimum_class_count is not None and cv > minimum_class_count:
                raise ValueError(f"{prefix}: internal stratified cv={cv} exceeds the smallest class count ({minimum_class_count}) in an outer training fold.")
        if isinstance(components, list) and all(isinstance(item, str) for item in components) and ("knn" in components or "knn_reg" in components):
            if training_samples is not None and isinstance(cv, int) and cv >= 2:
                minimum_inner_training = training_samples - math.ceil(training_samples / cv)
                neighbors = effective.get("n_neighbors", 5)
                if neighbors > minimum_inner_training:
                    raise ValueError(f"{prefix}: n_neighbors={neighbors} exceeds the smallest internal stacking training partition ({minimum_inner_training}); lower KNN neighbors or use fewer stacking folds.")
    for name, value in parameters.items():
        dependency = schema.get(name, {}).get("requires", {})
        for controller, allowed_values in dependency.items():
            if effective.get(controller) not in allowed_values:
                default_value = catalog_defaults.get(name, defaults.get(name))
                if value != default_value:
                    raise ValueError(
                        f"{prefix}: parameter '{name}' is only valid when "
                        f"'{controller}' is one of: {', '.join(map(str, allowed_values))}."
                    )
        any_dependencies = schema.get(name, {}).get("requires_any", {})
        for controller, allowed_values in any_dependencies.items():
            selected = effective.get(controller, [])
            if not isinstance(selected, list) or not any(item in selected for item in allowed_values):
                default_value = catalog_defaults.get(name, defaults.get(name))
                if value != default_value:
                    raise ValueError(
                        f"{prefix}: parameter '{name}' is only valid when '{controller}' includes one of: "
                        f"{', '.join(map(str, allowed_values))}."
                    )

    if algorithm_id == "logistic_regression":
        solver = effective.get("solver")
        penalty = effective.get("penalty")
        l1_solvers = {"liblinear", "saga", "newton-cd", "newton-cd-gram"}
        elasticnet_solvers = {"saga", "newton-cd", "newton-cd-gram"}
        if penalty == "elasticnet" and solver not in elasticnet_solvers:
            raise ValueError(f"{prefix}: elastic-net penalty requires solver='saga', 'newton-cd', or 'newton-cd-gram'.")
        if penalty == "l1" and solver not in l1_solvers:
            raise ValueError(f"{prefix}: L1 penalty requires a solver supporting nonzero l1_ratio: liblinear, saga, newton-cd, or newton-cd-gram.")
        if solver == "liblinear" and penalty == "none":
            raise ValueError(f"{prefix}: liblinear does not support penalty='none'.")
    if algorithm_id in {"extra_trees_clf", "extra_trees_reg", "random_forest_clf", "random_forest_reg"}:
        if effective.get("oob_score") and not effective.get("bootstrap"):
            raise ValueError(f"{prefix}: out-of-bag scoring requires bootstrap=True.")
    if algorithm_id == "agglomerative" and effective.get("linkage") == "ward" and effective.get("metric") != "euclidean":
        raise ValueError(f"{prefix}: linkage='ward' requires metric='euclidean'.")
    if algorithm_id == "optics" and effective.get("algorithm") in {"ball_tree", "kd_tree"} and effective.get("metric") not in {"minkowski", "euclidean", "manhattan", "chebyshev", "l1", "l2"}:
        raise ValueError(f"{prefix}: metric '{effective.get('metric')}' is not supported by {effective.get('algorithm')}.")
    if algorithm_id == "pca":
        components = effective.get("n_components", 2)
        solver = effective.get("svd_solver", "auto")
        sample_count = context.get("samples")
        feature_count = context.get("features")
        if sample_count is not None and feature_count is not None:
            maximum_components = min(sample_count, feature_count)
            if isinstance(components, int) and not isinstance(components, bool):
                invalid = components >= maximum_components if solver == "arpack" else components > maximum_components
                if invalid:
                    relation = "less than" if solver == "arpack" else "at most"
                    raise ValueError(f"{prefix}: n_components must be {relation} min(samples, features)={maximum_components} when svd_solver='{solver}'.")
    if algorithm_id == "incremental_pca":
        sample_count = context.get("samples")
        feature_count = context.get("features")
        components = effective.get("n_components")
        batch_size = effective.get("batch_size")
        if sample_count is not None and feature_count is not None:
            maximum_components = min(sample_count, feature_count)
            if components is not None and components > maximum_components:
                raise ValueError(f"{prefix}: n_components cannot exceed min(samples, features)={maximum_components}.")
            effective_components = components if components is not None else maximum_components
            if batch_size is not None and batch_size < effective_components:
                raise ValueError(f"{prefix}: batch_size must be at least n_components ({effective_components}).")
    if algorithm_id == "linear_svc" and effective.get("penalty") == "l1" and effective.get("loss") == "hinge":
        raise ValueError(f"{prefix}: the hinge loss requires penalty='l2'.")
    if algorithm_id == "linear_svc":
        dual = effective.get("dual", "auto")
        if dual == "True":
            dual = True
        elif dual == "False":
            dual = False
        if effective.get("penalty") == "l1" and dual is True:
            raise ValueError(f"{prefix}: penalty='l1' requires dual=False (or auto).")
        if effective.get("loss") == "hinge" and dual is False:
            raise ValueError(f"{prefix}: loss='hinge' requires dual=True (or auto).")
        if effective.get("multi_class") == "crammer_singer" and (
            effective.get("penalty") != "l2"
            or effective.get("loss") != "squared_hinge"
            or dual not in {"auto", True}
        ):
            raise ValueError(f"{prefix}: multi_class='crammer_singer' ignores penalty/loss and requires the native-compatible L2 squared-hinge settings with dual='auto'.")
    if algorithm_id == "linear_svr":
        dual = effective.get("dual", "auto")
        if dual == "True":
            dual = True
        elif dual == "False":
            dual = False
        if effective.get("loss") == "epsilon_insensitive" and dual is False:
            raise ValueError(f"{prefix}: loss='epsilon_insensitive' requires dual=True (or auto).")
    if algorithm_id == "ridge_regression":
        if effective.get("solver") == "lbfgs" and not effective.get("positive"):
            raise ValueError(f"{prefix}: solver='lbfgs' requires positive=True.")
    if algorithm_id in {"lda", "qda", "naive_bayes", "bernoulli_nb", "multinomial_nb", "complement_nb", "categorical_nb"}:
        prior_parameter = "class_prior" if algorithm_id in {"bernoulli_nb", "multinomial_nb", "complement_nb", "categorical_nb"} else "priors"
        priors = effective.get(prior_parameter)
        if priors is not None:
            if (
                not isinstance(priors, list) or not priors
                or any(isinstance(value, bool) or not isinstance(value, (int, float))
                       or not math.isfinite(float(value)) or value < 0 for value in priors)
                or not math.isclose(sum(priors), 1.0, rel_tol=1e-7, abs_tol=1e-7)
            ):
                raise ValueError(f"{prefix}: {prior_parameter} must be finite non-negative class weights that sum to 1.")
            class_count = context.get("classes_count")
            if class_count is not None and len(priors) != class_count:
                raise ValueError(f"{prefix}: {prior_parameter} has {len(priors)} values but the selected target has {class_count} classes.")
    if algorithm_id == "lda" and effective.get("shrinkage") is not None:
        shrinkage = effective["shrinkage"]
        if shrinkage != "auto" and (
            isinstance(shrinkage, bool) or not isinstance(shrinkage, (int, float))
            or not math.isfinite(float(shrinkage)) or not 0 <= float(shrinkage) <= 1
        ):
            raise ValueError(f"{prefix}: shrinkage must be 'auto', null, or a number from 0 to 1.")
    if algorithm_id in {"lda", "qda"}:
        covariance = effective.get("covariance_estimator", "none")
        solver = effective.get("solver", "svd")
        if covariance not in {"none", "ledoit_wolf", "oas", "empirical"}:
            raise ValueError(f"{prefix}: covariance_estimator must be none, ledoit_wolf, oas, or empirical.")
        compatible = solver in ({"lsqr", "eigen"} if algorithm_id == "lda" else {"eigen"})
        if covariance != "none" and not compatible:
            raise ValueError(f"{prefix}: covariance_estimator='{covariance}' requires a compatible solver ({'lsqr or eigen' if algorithm_id == 'lda' else 'eigen'}).")
        shrinkage = effective.get("shrinkage")
        if covariance != "none" and shrinkage not in (None, 0, 0.0):
            raise ValueError(f"{prefix}: select either covariance_estimator or nonzero shrinkage, not both.")
    if algorithm_id in {"voting_clf", "voting_reg", "stacking_clf", "stacking_reg"}:
        components = effective.get("base_estimators")
        component_schema = schema.get("base_estimators", {})
        if (not isinstance(components, list)
                or len(components) < component_schema.get("minimum_items", 2)
                or len(components) > component_schema.get("maximum_items", 4)
                or any(not isinstance(item, str) for item in components)
                or (all(isinstance(item, str) for item in components) and len(set(components)) != len(components))
                or any(item not in component_schema.get("options", []) for item in components)):
            raise ValueError(f"{prefix}: base_estimators must contain 2–4 distinct supported estimator IDs.")
        if algorithm_id.startswith("voting"):
            weights = effective.get("weights")
            if weights is not None and (not isinstance(weights, list) or len(weights) != len(components)
                    or any(isinstance(item, bool) or not isinstance(item, (int, float))
                           or not math.isfinite(float(item)) or item < 0 for item in weights)
                    or not any(item > 0 for item in weights)):
                raise ValueError(f"{prefix}: weights must contain one finite non-negative value per selected estimator, with at least one positive weight.")
    if algorithm_id == "dummy_clf" and effective.get("strategy") == "constant" and effective.get("constant") is None:
        raise ValueError(f"{prefix}: strategy='constant' requires a constant class label.")
    if algorithm_id == "dummy_reg" and effective.get("strategy") == "constant" and effective.get("constant") is None:
        raise ValueError(f"{prefix}: strategy='constant' requires a numeric constant prediction.")
    if algorithm_id in {"knn", "knn_reg", "local_outlier_factor"}:
        algorithm = effective.get("algorithm", "auto")
        metric = effective.get("metric", "minkowski")
        if algorithm in {"ball_tree", "kd_tree"} and metric not in {"minkowski", "euclidean", "manhattan", "chebyshev", "l1", "l2"}:
            raise ValueError(f"{prefix}: metric '{metric}' is not supported by {algorithm}.")
    if algorithm_id == "nmf" and effective.get("solver") == "cd" and effective.get("beta_loss") != "frobenius":
        raise ValueError(f"{prefix}: solver='cd' only supports beta_loss='frobenius'.")
    if algorithm_id in {"sgd_clf", "sgd_reg"} and effective.get("learning_rate") != "optimal" and effective.get("eta0", 0) <= 0:
        raise ValueError(f"{prefix}: eta0 must be positive for the selected learning-rate schedule.")
    if algorithm_id in {"gradient_boosting_clf", "gradient_boosting_reg"}:
        if effective.get("n_iter_no_change") is None and effective.get("tol", 1e-4) != 1e-4:
            raise ValueError(f"{prefix}: tol only applies when n_iter_no_change enables early stopping.")
    if algorithm_id in {"knn", "knn_reg"}:
        metric = effective.get("metric", "minkowski")
        search_algorithm = effective.get("algorithm", "auto")
        metric_params = effective.get("metric_params")
        if metric_params is not None and not isinstance(metric_params, dict):
            raise ValueError(f"{prefix}: parameter 'metric_params' must be a JSON object or null.")
        if metric in {"mahalanobis", "seuclidean"} and not isinstance(metric_params, dict):
            required_key = "VI" if metric == "mahalanobis" else "V"
            raise ValueError(f"{prefix}: metric '{metric}' requires metric_params with a finite '{required_key}' value.")
        if metric in {"mahalanobis", "seuclidean"}:
            required_key = "VI" if metric == "mahalanobis" else "V"
            if required_key not in metric_params:
                raise ValueError(f"{prefix}: metric '{metric}' requires metric_params['{required_key}'].")
        tree_metrics = {
            "ball_tree": set(BallTree.valid_metrics),
            "kd_tree": set(KDTree.valid_metrics),
        }
        if search_algorithm in tree_metrics and metric not in tree_metrics[search_algorithm]:
            raise ValueError(f"{prefix}: metric '{metric}' is unavailable with algorithm='{search_algorithm}'; choose brute or auto.")
    for name, value in effective.items():
        definition = definitions.get(name, {})
        parameter_type = definition.get("type") or _value_type(catalog_defaults.get(name, defaults.get(name)))
        if value is None and definition.get("nullable") is True:
            continue
        if not _matches_type(value, parameter_type):
            minimum = definition.get("minimum")
            if parameter_type == "integer" and isinstance(minimum, (int, float)) and minimum >= 1:
                expected = "a positive integer"
            elif (
                parameter_type == "number"
                and minimum == 0
                and definition.get("exclusive_minimum", False)
            ):
                expected = "a finite positive number"
            else:
                expected = parameter_type or "a supported scalar"
            raise ValueError(
                f"{prefix}: parameter '{name}' must be {expected}."
            )

        if parameter_type == "choice_list":
            options = definition.get("options", [])
            minimum = definition.get("minimum_items", 1)
            maximum = definition.get("maximum_items", len(options))
            if (len(value) < minimum or len(value) > maximum
                    or len(set(value)) != len(value)
                    or any(item not in options for item in value)):
                raise ValueError(
                    f"{prefix}: parameter '{name}' must contain {minimum}–{maximum} distinct supported choices."
                )
            continue

        if parameter_type == "count_fraction":
            if value is None and definition.get("nullable"):
                continue
            if isinstance(value, str):
                choices = definition.get("native_options", [])
                if value not in choices:
                    raise ValueError(f"{prefix}: parameter '{name}' must be one of: {', '.join(map(str, choices))}.")
                continue
            if isinstance(value, int):
                minimum = definition.get("minimum", 1)
                maximum = definition.get("maximum")
                if isinstance(maximum, str):
                    maximum = context.get(maximum)
                if value < minimum or (maximum is not None and value > maximum):
                    raise ValueError(f"{prefix}: parameter '{name}' count must be between {minimum} and {maximum}.")
                continue
            if isinstance(value, float):
                fraction_minimum = definition.get("fraction_minimum", 0)
                maximum = definition.get("fraction_maximum", 1)
                exclusive = definition.get("fraction_exclusive_minimum", True)
                invalid_minimum = value <= fraction_minimum if exclusive else value < fraction_minimum
                if invalid_minimum or value > maximum:
                    raise ValueError(f"{prefix}: parameter '{name}' fraction is outside its valid range.")
                continue

        options = definition.get("options") if parameter_type != "choice_list" else None
        if options is not None and value not in options:
            choices = ", ".join(map(str, options))
            raise ValueError(
                f"{prefix}: parameter '{name}' must be one of: {choices}."
            )

        is_auto = parameter_type == "integer_or_auto" and value == "auto"
        minimum = definition.get("minimum")
        if minimum is not None and not is_auto:
            exclusive = definition.get("exclusive_minimum", False)
            invalid = value <= minimum if exclusive else value < minimum
            if invalid:
                operator = "greater than" if exclusive else "at least"
                if parameter_type == "integer" and minimum >= 1:
                    raise ValueError(
                        f"{prefix}: parameter '{name}' must be a positive integer (at least {minimum})."
                    )
                if (
                    parameter_type == "number"
                    and minimum == 0
                    and exclusive
                ):
                    raise ValueError(
                        f"{prefix}: parameter '{name}' must be a finite positive number (greater than 0)."
                    )
                raise ValueError(
                    f"{prefix}: parameter '{name}' must be {operator} {minimum}."
                )

        maximum = definition.get("maximum")
        if isinstance(maximum, str):
            maximum = context.get(maximum)
        if maximum is not None and not is_auto:
            exclusive = definition.get("exclusive_maximum", False)
            invalid = value >= maximum if exclusive else value > maximum
            if invalid:
                if isinstance(definition.get("maximum"), str) and definition["maximum"] == "training_samples":
                    raise ValueError(
                        f"{prefix}: parameter '{name}' must not exceed the training sample count ({maximum})."
                    )
                operator = "less than" if exclusive else "at most"
                raise ValueError(
                    f"{prefix}: parameter '{name}' must be {operator} {maximum}."
                )

    if algorithm_id in {"gaussian_process_clf", "gaussian_process_reg"}:
        from core.common.gaussian_process import validate_kernel_configuration
        validate_kernel_configuration(effective.get("kernel", "native"), effective.get("kernel_parameters", {}))
        if effective.get("optimizer") == "none" and effective.get("n_restarts_optimizer", 0):
            raise ValueError(f"{prefix}: optimizer restarts require the built-in optimizer to be enabled.")

    if metadata.get("learning_paradigm") == "reinforcement" and effective.get("exploration_strategy", "epsilon_greedy") == "epsilon_greedy":
        if effective.get("epsilon_min", 0.01) > effective.get("epsilon", 0.1):
            raise ValueError(f"{prefix}: epsilon_min must not exceed the initial epsilon.")

    return effective
