import ast
import copy
import importlib
import importlib.metadata
import importlib.util
import inspect
import math
import re
import sys
from threading import RLock
from pathlib import Path

from core.algorithm_provenance import ALGORITHM_IMPLEMENTATIONS
from core.parameter_validation import validate_algorithm_parameters
from core.parameter_catalog import apply_parameter_catalog
from core.common.cost_metadata import cost_metadata, variant_cost_metadata

ROOT = Path(__file__).resolve().parent.parent
ALGORITHM_ROOT = ROOT / "algorithms"
ID_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
OPTIONAL_DEPENDENCY_MODULES = {
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
    "catboost": "catboost",
    "imbalanced-learn": "imblearn",
    "interpret-core": "interpret",
    "statsmodels": "statsmodels",
    "hdbscan": "hdbscan",
    "scikit-fuzzy": "skfuzzy",
    "pyclustering": "pyclustering",
    "pyod": "pyod",
    "umap-learn": "umap",
    "openTSNE": "openTSNE",
    "PaCMAP": "pacmap",
}
OPTIONAL_DEPENDENCY_REQUIREMENTS = {
    "xgboost": "requirements-xgboost.txt",
    "lightgbm": "requirements-lightgbm.txt",
    "catboost": "requirements-catboost.txt",
    "imbalanced-learn": "requirements-imbalanced-learn.txt",
    "interpret-core": "requirements-interpret.txt",
    "statsmodels": "requirements-statsmodels.txt",
    "hdbscan": "requirements-hdbscan.txt",
    "scikit-fuzzy": "requirements-scikit-fuzzy.txt",
    "pyclustering": "requirements-pyclustering.txt",
    "pyod": "requirements-pyod.txt",
    "umap-learn": "requirements-umap.txt",
    "openTSNE": "requirements-opentsne.txt",
    "PaCMAP": "requirements-pacmap.txt",
}

PARADIGMS = {
    "supervised": {"classification", "regression"},
    "unsupervised": {"clustering", "dimensionality_reduction", "anomaly_detection"},
    "semi_supervised": {"classification"},
    "self_supervised": {"contrastive_learning", "masked_prediction", "reconstruction", "representation_learning"},
    "reinforcement": {"value_based"},
}
_DISCOVERY_CACHE = None
_DISCOVERY_LOCK = RLock()
_PARAMETER_TYPES = {"integer", "number", "string", "integer_or_auto", "count_fraction", "checkbox", "json", "choice_list"}
_PARAMETER_CONTEXT_LIMITS = {"training_samples", "samples", "features", "classes_minus_one"}

# Central family metadata for supervised estimators. Solver, loss, kernel, and
# criterion choices remain Configure modes on their existing registry IDs.
SUPERVISED_FAMILIES = {
    "adaboost_clf": ("boosting", "Bagging and Boosting"), "adaboost_reg": ("boosting", "Bagging and Boosting"),
    "bagging_clf": ("boosting", "Bagging and Boosting"), "bagging_reg": ("boosting", "Bagging and Boosting"),
    "bernoulli_nb": ("naive_bayes", "Naive Bayes"), "categorical_naive_bayes": ("naive_bayes", "Naive Bayes"),
    "categorical_nb": ("naive_bayes", "Naive Bayes"), "complement_nb": ("naive_bayes", "Naive Bayes"),
    "bayesian_ridge": ("linear_regularized", "Linear and Regularized Models"),
    "decision_tree_reg": ("decision_tree", "Decision Tree"),
    "categorical_id3": ("decision_tree", "Decision Tree"), "decision_tree_clf": ("decision_tree", "Decision Tree"),
    "dummy_clf": ("dummy", "Dummy Estimators"), "dummy_reg": ("dummy", "Dummy Estimators"),
    "elastic_net": ("linear_regularized", "Linear and Regularized Models"),
    "extra_tree_clf": ("forests", "Forests and Randomized Trees"), "extra_tree_reg": ("forests", "Forests and Randomized Trees"),
    "extra_trees_clf": ("forests", "Forests and Randomized Trees"), "extra_trees_reg": ("forests", "Forests and Randomized Trees"),
    "gamma_reg": ("generalized_linear", "Generalized Linear Models"),
    "gaussian_process_clf": ("gaussian_process", "Gaussian Processes"), "gaussian_process_reg": ("gaussian_process", "Gaussian Processes"),
    "gradient_boosting_clf": ("boosting", "Bagging and Boosting"), "gradient_boosting_reg": ("boosting", "Bagging and Boosting"),
    "ebm_clf": ("explainable_boosting", "Explainable Boosting"), "ebm_reg": ("explainable_boosting", "Explainable Boosting"),
    "xgboost_clf": ("external_gradient_boosting", "External Gradient Boosting"), "xgboost_reg": ("external_gradient_boosting", "External Gradient Boosting"),
    "lightgbm_clf": ("external_gradient_boosting", "External Gradient Boosting"), "lightgbm_reg": ("external_gradient_boosting", "External Gradient Boosting"),
    "catboost_clf": ("external_gradient_boosting", "External Gradient Boosting"), "catboost_reg": ("external_gradient_boosting", "External Gradient Boosting"),
    "hist_gradient_boosting_clf": ("boosting", "Bagging and Boosting"), "hist_gradient_boosting_reg": ("boosting", "Bagging and Boosting"),
    "huber_reg": ("robust_regression", "Robust Regression"),
    "knn": ("nearest_neighbors", "Nearest Neighbors"), "knn_reg": ("nearest_neighbors", "Nearest Neighbors"),
    "lasso": ("linear_regularized", "Linear and Regularized Models"),
    "lda": ("discriminant", "Discriminant Analysis"), "qda": ("discriminant", "Discriminant Analysis"),
    "linear_regression": ("linear_regularized", "Linear and Regularized Models"),
    "linear_svc": ("support_vector", "Support Vector Machines"), "linear_svr": ("support_vector", "Support Vector Machines"),
    "logistic_regression": ("linear_regularized", "Linear and Regularized Models"),
    "mlp_clf": ("neural_network", "Neural Networks"), "mlp_reg": ("neural_network", "Neural Networks"),
    "multinomial_nb": ("naive_bayes", "Naive Bayes"), "naive_bayes": ("naive_bayes", "Naive Bayes"),
    "nearest_centroid": ("nearest_neighbors", "Nearest Neighbors"),
    "nu_svc": ("support_vector", "Support Vector Machines"), "nu_svr": ("support_vector", "Support Vector Machines"),
    "perceptron": ("linear_regularized", "Linear and Regularized Models"),
    "poisson_reg": ("generalized_linear", "Generalized Linear Models"),
    "polynomial_reg": ("linear_regularized", "Linear and Regularized Models"),
    "quantile_reg": ("quantile_regression", "Quantile Regression"),
    "radius_neighbors_clf": ("nearest_neighbors", "Nearest Neighbors"), "radius_neighbors_reg": ("nearest_neighbors", "Nearest Neighbors"),
    "random_forest_clf": ("forests", "Forests and Randomized Trees"), "random_forest_reg": ("forests", "Forests and Randomized Trees"),
    "ransac_reg": ("robust_regression", "Robust Regression"), "theil_sen_reg": ("robust_regression", "Robust Regression"),
    "ridge_regression": ("linear_regularized", "Linear and Regularized Models"),
    "sgd_clf": ("linear_regularized", "Linear and Regularized Models"), "sgd_reg": ("linear_regularized", "Linear and Regularized Models"),
    "stacking_clf": ("voting_stacking", "Voting and Stacking"), "stacking_reg": ("voting_stacking", "Voting and Stacking"),
    "ridge_classifier": ("linear_regularized", "Linear and Regularized Models"),
    "ridge_classifier_cv": ("linear_regularized", "Linear and Regularized Models"),
    "pls_regression": ("latent_variable_regression", "Latent-variable Regression"),
    "ard_regression": ("bayesian_regression", "Bayesian Regression"),
    "isotonic_reg": ("monotonic_regression", "Monotonic Regression"),
    "orthogonal_matching_pursuit": ("sparse_regression", "Sparse Regression"),
    "orthogonal_matching_pursuit_cv": ("sparse_regression", "Sparse Regression"),
    "svm": ("support_vector", "Support Vector Machines"), "svr": ("support_vector", "Support Vector Machines"),
    "tweedie_reg": ("generalized_linear", "Generalized Linear Models"),
    "voting_clf": ("voting_stacking", "Voting and Stacking"), "voting_reg": ("voting_stacking", "Voting and Stacking"),
}

UNSUPERVISED_FAMILIES = {
    "affinity_propagation": ("exemplar", "Exemplar Clustering"),
    "factor_analysis": ("factor", "Latent Factor Models"),
    "gaussian_random_projection": ("random_projection", "Random Projection"),
    "sparse_random_projection": ("random_projection", "Random Projection"),
    "dictionary_learning": ("dictionary", "Dictionary Learning"),
    "minibatch_dictionary_learning": ("dictionary", "Dictionary Learning"),
    "isomap": ("manifold", "Manifold Embedding"),
    "locally_linear_embedding": ("manifold", "Manifold Embedding"),
    "elliptic_envelope": ("statistical_anomaly", "Statistical Anomaly Detection"),
    "sgd_one_class_svm": ("margin_anomaly", "Margin-based Anomaly Detection"),
    "pyod_hbos": ("external_anomaly_histogram", "External Statistical Anomaly Detection"),
    "pyod_ecod": ("external_anomaly_probability", "External Statistical Anomaly Detection"),
    "pyod_cblof": ("external_anomaly_cluster", "External Structural Anomaly Detection"),
    "pyod_abod": ("external_anomaly_angle", "External Structural Anomaly Detection"),
    "pyod_loda": ("external_anomaly_projection", "External Statistical Anomaly Detection"),
    "pyod_knn": ("external_anomaly_neighbor", "External Proximity Anomaly Detection"),
    "pyod_pca": ("external_anomaly_reconstruction", "External Statistical Anomaly Detection"),
    "pyod_inne": ("external_anomaly_ensemble", "External Proximity Anomaly Detection"),
    "umap": ("external_umap", "External Manifold Embedding"),
    "opentsne": ("external_opentsne", "External t-SNE Embedding"),
    "pacmap": ("external_pacmap", "External Manifold Embedding"),
}


def _literal_metadata(source):
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(target, ast.Name) and target.id == "ALGORITHM" for target in targets):
                try:
                    value = ast.literal_eval(node.value)
                except Exception as exc:
                    raise ValueError("ALGORITHM must be a literal dictionary.") from exc
                if isinstance(value, dict):
                    return value
    return None


def validate_module(source, expected_paradigm=None, expected_task=None):
    metadata = _literal_metadata(source)
    if not isinstance(metadata, dict):
        raise ValueError("Algorithm must declare a literal ALGORITHM dictionary.")
    metadata = apply_parameter_catalog(metadata)
    required = {"id", "name", "description", "learning_paradigm", "task_type", "default_parameters"}
    missing = required - set(metadata)
    if missing:
        raise ValueError("Missing algorithm metadata: " + ", ".join(sorted(missing)))
    if not ID_RE.fullmatch(str(metadata["id"])):
        raise ValueError("Algorithm ID must be 2-64 lowercase letters, numbers, or underscores.")
    paradigm = metadata["learning_paradigm"]
    task_type = metadata["task_type"]
    if paradigm not in PARADIGMS:
        raise ValueError(f"Unsupported learning paradigm: {paradigm}")
    if task_type not in PARADIGMS[paradigm]:
        raise ValueError(f"Unsupported task type '{task_type}' for {paradigm}.")
    category = metadata.get("category", task_type)
    if category != task_type:
        raise ValueError("Algorithm category must match its canonical directory.")
    supported_task_types = metadata.get("supported_task_types", [task_type])
    supported_tasks = metadata.get("supported_tasks", supported_task_types)
    if (
        not isinstance(supported_task_types, list)
        or not supported_task_types
        or not all(isinstance(item, str) and item in PARADIGMS[paradigm] for item in supported_task_types)
        or task_type not in supported_task_types
    ):
        raise ValueError("supported_task_types must be a non-empty list containing the canonical task type.")
    if (
        not isinstance(supported_tasks, list)
        or not supported_tasks
        or not all(isinstance(item, str) and item in PARADIGMS[paradigm] for item in supported_tasks)
        or task_type not in supported_tasks
    ):
        raise ValueError("supported_tasks must be a non-empty list containing the canonical task type.")
    required_parameters = metadata.get("required_parameters", [])
    if not isinstance(required_parameters, list) or not all(
        isinstance(item, str) and item for item in required_parameters
    ):
        raise ValueError("required_parameters must be a list of parameter names.")
    if expected_paradigm and paradigm != expected_paradigm:
        raise ValueError("Algorithm learning paradigm does not match its directory.")
    if expected_task and task_type != expected_task:
        raise ValueError("Algorithm task type does not match its directory.")
    if not isinstance(metadata["default_parameters"], dict):
        raise ValueError("default_parameters must be a dictionary.")
    family_id = metadata.get("family_id", metadata["id"])
    variant_id = metadata.get("variant_id", metadata["id"])
    if not ID_RE.fullmatch(str(family_id)) or not ID_RE.fullmatch(str(variant_id)):
        raise ValueError("Family and variant IDs must be 2-64 lowercase letters, numbers, or underscores.")
    for key, fallback in (
        ("family_name", metadata["name"]),
        ("variant_name", metadata["name"]),
    ):
        value = metadata.get(key, fallback)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty string.")
    implementation_status = metadata.get("implementation_status", "implemented")
    if not isinstance(implementation_status, str) or implementation_status not in {
        "implemented", "unimplemented"
    }:
        raise ValueError("implementation_status must be 'implemented' or 'unimplemented'.")
    availability = metadata.get(
        "availability", "available" if implementation_status == "implemented" else "unavailable"
    )
    expected_availability = "available" if implementation_status == "implemented" else "unavailable"
    if availability != expected_availability:
        raise ValueError("availability must match implementation_status.")
    parameters = metadata.get("parameters", metadata["default_parameters"])
    if not isinstance(parameters, dict):
        raise ValueError("parameters must be a dictionary.")
    parameter_schema = metadata.get("parameter_schema", {})
    if not isinstance(parameter_schema, dict):
        raise ValueError("parameter_schema must be a dictionary.")
    system_parameters = metadata.get("system_parameters", {})
    if not isinstance(system_parameters, dict):
        raise ValueError("system_parameters must be a dictionary.")
    for name, schema in parameter_schema.items():
        parameter_type = schema.get("type") if isinstance(schema, dict) else None
        if (
            not isinstance(name, str)
            or (name not in parameters and not (isinstance(schema, dict) and schema.get("required") is True))
            or not isinstance(schema, dict)
            or not isinstance(parameter_type, str)
            or parameter_type not in _PARAMETER_TYPES
            or ("label" in schema and not isinstance(schema["label"], str))
            or ("help" in schema and not isinstance(schema["help"], str))
            or ("minimum" in schema and (
                isinstance(schema["minimum"], bool)
                or not isinstance(schema["minimum"], (int, float))
                or not math.isfinite(schema["minimum"])
            ))
            or ("maximum" in schema and (
                schema["maximum"] not in _PARAMETER_CONTEXT_LIMITS
                and (
                    isinstance(schema["maximum"], bool)
                    or not isinstance(schema["maximum"], (int, float))
                    or not math.isfinite(schema["maximum"])
                )
            ))
            or ("fraction_minimum" in schema and (
                isinstance(schema["fraction_minimum"], bool)
                or not isinstance(schema["fraction_minimum"], (int, float))
                or not math.isfinite(schema["fraction_minimum"])
            ))
            or ("fraction_maximum" in schema and (
                isinstance(schema["fraction_maximum"], bool)
                or not isinstance(schema["fraction_maximum"], (int, float))
                or not math.isfinite(schema["fraction_maximum"])
            ))
            or ("fraction_exclusive_minimum" in schema and not isinstance(schema["fraction_exclusive_minimum"], bool))
            or ("options" in schema and (
                not isinstance(schema["options"], list)
                or not schema["options"]
                or any(
                    not _parameter_value_matches_type(option, "string" if parameter_type == "choice_list" else parameter_type)
                    for option in schema["options"]
                )
                or len({(type(option), repr(option)) for option in schema["options"]}) != len(schema["options"])
            ))
            or ("required" in schema and not isinstance(schema["required"], bool))
            or (parameter_type == "choice_list" and (
                not isinstance(schema.get("minimum_items"), int)
                or isinstance(schema.get("minimum_items"), bool)
                or not isinstance(schema.get("maximum_items"), int)
                or isinstance(schema.get("maximum_items"), bool)
                or schema["minimum_items"] < 1
                or schema["maximum_items"] < schema["minimum_items"]
                or not isinstance(schema.get("options"), list)
                or schema["maximum_items"] > len(schema["options"])
                or not isinstance(parameters.get(name), list)
                or len(parameters[name]) < schema["minimum_items"]
                or len(parameters[name]) > schema["maximum_items"]
                or len(set(parameters[name])) != len(parameters[name])
                or any(item not in schema["options"] for item in parameters[name])
                or ("option_labels" in schema and (
                    not isinstance(schema["option_labels"], dict)
                    or any(key not in schema["options"] or not isinstance(label, str)
                           for key, label in schema["option_labels"].items())
                ))
            ))
            or ("exclusive_minimum" in schema and not isinstance(schema["exclusive_minimum"], bool))
            or ("exclusive_maximum" in schema and not isinstance(schema["exclusive_maximum"], bool))
            or ("step" in schema and (
                isinstance(schema["step"], bool)
                or not isinstance(schema["step"], (int, float))
                or not math.isfinite(schema["step"])
                or schema["step"] <= 0
            ))
            or ("requires" in schema and (
                not isinstance(schema["requires"], dict)
                or not schema["requires"]
                or any(
                    not isinstance(controller, str)
                    or controller not in parameters
                    or not isinstance(choices, list)
                    or not choices
                    for controller, choices in schema["requires"].items()
                )
            ))
            or ("requires_any" in schema and (
                not isinstance(schema["requires_any"], dict)
                or not schema["requires_any"]
                or any(not isinstance(controller, str) or controller not in parameters
                       or not isinstance(choices, list) or not choices
                       or any(not isinstance(choice, str) for choice in choices)
                       for controller, choices in schema["requires_any"].items())
            ))
        ):
            raise ValueError(f"Invalid parameter_schema entry: {name}.")
    for name, schema in system_parameters.items():
        if (
            not isinstance(name, str)
            or not isinstance(schema, dict)
            or schema.get("type") not in _PARAMETER_TYPES
        ):
            raise ValueError(f"Invalid system_parameters entry: {name}.")
    allowed_parameter_names = (
        set(metadata["default_parameters"])
        | set(parameter_schema)
        | set(system_parameters)
    )
    if any(name not in allowed_parameter_names for name in required_parameters):
        raise ValueError("required_parameters must refer to declared parameter names.")
    for name, schema in parameter_schema.items():
        if "minimum" in schema and isinstance(schema.get("maximum"), (int, float)):
            if schema.get("exclusive_minimum") and schema["minimum"] >= schema["maximum"]:
                raise ValueError(f"Invalid parameter_schema range for {name}.")
            if not schema.get("exclusive_minimum") and schema["minimum"] > schema["maximum"]:
                raise ValueError(f"Invalid parameter_schema range for {name}.")
        if schema.get("type") == "choice_list" and name in parameters:
            default_choices = parameters[name]
            if (len(default_choices) < schema["minimum_items"]
                    or len(default_choices) > schema["maximum_items"]
                    or len(set(default_choices)) != len(default_choices)):
                raise ValueError(f"Default parameter '{name}' has an invalid number of choices.")
        elif "options" in schema and name in metadata["default_parameters"]:
            if metadata["default_parameters"][name] not in schema["options"]:
                raise ValueError(f"Default parameter '{name}' is not one of its declared options.")
        if "requires" in schema:
            for controller, choices in schema["requires"].items():
                controller_default = parameters.get(controller)
                if any(type(choice) is not type(controller_default) for choice in choices):
                    raise ValueError(f"Invalid parameter dependency for {name}.")
        if "requires_any" in schema:
            for controller, choices in schema["requires_any"].items():
                if schema.get("type") != "integer" or not all(isinstance(choice, str) for choice in choices):
                    raise ValueError(f"Invalid any-of parameter dependency for {name}.")
        if schema.get("type") == "choice_list" and name in parameters:
            if any(item not in schema["options"] for item in parameters[name]):
                raise ValueError(f"Default parameter '{name}' contains an unsupported choice.")
    try:
        validate_algorithm_parameters(metadata, {}, validate_required=False)
    except ValueError as exc:
        raise ValueError(f"Invalid default parameter metadata: {exc}") from exc
    if "built_in" in metadata and not isinstance(metadata["built_in"], bool):
        raise ValueError("built_in must be a boolean.")
    if "dependencies" in metadata and (
        not isinstance(metadata["dependencies"], list)
        or not all(isinstance(item, str) for item in metadata["dependencies"])
    ):
        raise ValueError("dependencies must be a list of package names.")
    optional_dependencies = metadata.get("optional_dependencies", [])
    if (not isinstance(optional_dependencies, list)
            or not all(item in OPTIONAL_DEPENDENCY_MODULES for item in optional_dependencies)
            or len(set(optional_dependencies)) != len(optional_dependencies)):
        raise ValueError("optional_dependencies must be a unique list of allow-listed package names.")
    if not all(isinstance(metadata[key], str) and metadata[key].strip()
               for key in ("name", "description", "learning_paradigm", "task_type")):
        raise ValueError("Algorithm name, description, paradigm, and task type must be non-empty strings.")
    compatibility_alias = metadata.get("compatibility_alias_of")
    if compatibility_alias is not None and (
        not isinstance(compatibility_alias, str)
        or not ID_RE.fullmatch(compatibility_alias)
        or compatibility_alias == metadata["id"]
    ):
        raise ValueError("compatibility_alias_of must identify a different valid algorithm ID.")
    if implementation_status == "unimplemented":
        return metadata
    if paradigm == "self_supervised":
        tree = ast.parse(source)
        if not any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                   and node.name == "create_algorithm" for node in tree.body):
            raise ValueError("Self-supervised modules must define create_algorithm(parameters).")
    elif paradigm == "supervised":
        tree = ast.parse(source)
        if metadata.get("preprocessing_mode") == "stacking":
            expected_factory = "create_model_with_context"
        else:
            expected_factory = "create_model" if metadata.get("built_in") else "create_estimator"
        if not any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                   and node.name == expected_factory for node in tree.body):
            raise ValueError(f"Supervised modules must define {expected_factory}(parameters).")
    elif paradigm == "reinforcement":
        tree = ast.parse(source)
        factory = next((
            node for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "create_agent"
        ), None)
        if factory is None or len(factory.args.args) < 3:
            raise ValueError(
                "Reinforcement modules must define create_agent(n_states, n_actions, parameters)."
            )
    for dependency in metadata.get("dependencies", []):
        module_name = {"scikit-learn": "sklearn"}.get(dependency.lower(), dependency.replace("-", "_"))
        try:
            installed = importlib.util.find_spec(module_name) is not None
        except (ImportError, ModuleNotFoundError, ValueError):
            installed = False
        if not installed:
            raise ValueError(f"Required package is not installed: {dependency}")
    return metadata


def _validate_self_supervised_factory(path, metadata):
    module_name = f"validate_ssl_{metadata['id']}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ValueError("Could not load self-supervised algorithm module.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
        algorithm = module.create_algorithm(dict(metadata["default_parameters"]))
        if not callable(getattr(algorithm, "fit", None)) or not callable(
            getattr(algorithm, "transform", None)
        ):
            raise ValueError("Self-supervised algorithm factory must return an object implementing fit(X) and transform(X).")
    finally:
        sys.modules.pop(module_name, None)


def _parameter_value_matches_type(value, parameter_type):
    if parameter_type == "choice_list":
        return isinstance(value, str)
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
        return value is None or isinstance(value, str) or (
            isinstance(value, (int, float))
            and math.isfinite(value)
        ) or (
            isinstance(value, list)
            and bool(value)
            and all(
                isinstance(item, (int, float))
                and not isinstance(item, bool)
                and math.isfinite(item)
                for item in value
            )
        )
    return False


def discover(refresh=False):
    """Return a defensive copy of the cached catalog, rebuilding on explicit refresh."""
    global _DISCOVERY_CACHE
    with _DISCOVERY_LOCK:
        if _DISCOVERY_CACHE is not None and not refresh:
            return copy.deepcopy(_DISCOVERY_CACHE)
        try:
            result = _scan_discovery()
        except Exception:
            _DISCOVERY_CACHE = None
            raise
        _DISCOVERY_CACHE = result
        return copy.deepcopy(result)


def _scan_discovery():
    installed_versions = _installed_library_versions()
    found = []
    diagnostics = []
    seen = set()
    seen_variants = set()
    family_names = {}
    candidates = []
    for paradigm, task_types in PARADIGMS.items():
        root = (ALGORITHM_ROOT / paradigm).resolve()
        if not root.exists():
            continue
        for task_type in sorted(task_types):
            folder = (root / task_type).resolve()
            if not folder.exists():
                continue
            for path in sorted(folder.glob("*.py")):
                if path.name.startswith("_"):
                    continue
                try:
                    source = path.read_text(encoding="utf-8")
                    metadata = _literal_metadata(source)
                    is_builtin = isinstance(metadata, dict) and bool(metadata.get("built_in"))
                    candidates.append((not is_builtin, str(path), paradigm, task_type, path, source))
                except Exception as exc:
                    diagnostics.append({"file": str(path), "error": str(exc), "status": "invalid"})

    for _, _, paradigm, task_type, path, source in sorted(candidates):
        try:
            metadata = validate_module(source, paradigm, task_type)
            if paradigm == "supervised" and metadata["id"] in SUPERVISED_FAMILIES:
                family_id, family_name = SUPERVISED_FAMILIES[metadata["id"]]
                metadata["family_id"] = family_id
                metadata["family_name"] = family_name
                metadata.setdefault("variant_id", metadata["id"])
            elif paradigm == "unsupervised" and metadata["id"] in UNSUPERVISED_FAMILIES:
                family_id, family_name = UNSUPERVISED_FAMILIES[metadata["id"]]
                metadata["family_id"] = family_id
                metadata["family_name"] = family_name
                metadata.setdefault("variant_id", metadata["id"])
            algorithm_id = metadata["id"]
            if algorithm_id in seen:
                raise ValueError(f"Duplicate algorithm ID: {algorithm_id}")
            family_id = metadata.get("family_id", algorithm_id)
            variant_id = metadata.get("variant_id", algorithm_id)
            compatibility_alias = metadata.get("compatibility_alias_of")
            if not compatibility_alias:
                variant_key = (paradigm, task_type, family_id, variant_id)
                if variant_key in seen_variants:
                    raise ValueError(f"Duplicate algorithm variant: {family_id}/{variant_id}")
            family_key = (paradigm, task_type, family_id)
            family_name = metadata.get("family_name", metadata["name"])
            if not compatibility_alias and family_key in family_names and family_names[family_key] != family_name:
                raise ValueError(f"Conflicting family name for {family_id}.")
            if paradigm == "self_supervised" and metadata.get(
                "implementation_status", "implemented"
            ) == "implemented":
                _validate_self_supervised_factory(path, metadata)
            seen.add(algorithm_id)
            if not compatibility_alias:
                seen_variants.add(variant_key)
                family_names[family_key] = family_name
            implementation_status = metadata.get("implementation_status", "implemented")
            algorithm_cost = cost_metadata(algorithm_id)
            algorithm_cost["variant_options"] = [
                variant_cost_metadata(algorithm_id, parameter, value, algorithm_cost)
                for parameter, schema in metadata.get("parameter_schema", {}).items()
                if isinstance(schema, dict) and isinstance(schema.get("options"), list)
                for value in schema["options"]
            ]
            missing_optional = [
                package for package in metadata.get("optional_dependencies", [])
                if not _optional_dependency_installed(package)
            ]
            availability = "unavailable" if missing_optional else metadata.get(
                "availability", "available" if implementation_status == "implemented" else "unavailable"
            )
            availability_reason = (
                f"Install the optional backend with: pip install -r {OPTIONAL_DEPENDENCY_REQUIREMENTS[missing_optional[0]]}"
                if missing_optional else metadata.get("availability_reason")
            )
            found.append({
                **metadata,
                "id": algorithm_id,
                "family_id": family_id,
                "family_name": family_name,
                "variant_id": variant_id,
                "variant_name": metadata.get("variant_name", metadata["name"]),
                "implementation_status": implementation_status,
                "availability": availability,
                "availability_reason": availability_reason,
                "parameters": metadata.get("parameters", metadata["default_parameters"]),
                "parameter_schema": metadata.get("parameter_schema", {}),
                "implementation_metadata": _implementation_metadata(algorithm_id, installed_versions),
                "supported_tasks": metadata.get(
                    "supported_tasks",
                    metadata.get("supported_task_types", [metadata["task_type"]]),
                ),
                "category": metadata.get("category", task_type),
                "supported_task_types": metadata.get("supported_task_types", [task_type]),
                "required_parameters": metadata.get("required_parameters", []),
                "cost_metadata": algorithm_cost,
                "origin": "built-in" if metadata.get("built_in") else "external",
                "path": str(path),
                "status": "enabled" if implementation_status == "implemented" and availability == "available" else "unavailable",
            })
        except Exception as exc:
            diagnostics.append({"file": str(path), "error": str(exc), "status": "invalid"})
    by_id = {item["id"]: item for item in found}
    invalid_aliases = set()
    for item in found:
        alias_target = item.get("compatibility_alias_of")
        if not alias_target:
            continue
        target = by_id.get(alias_target)
        if (
            target is None
            or target.get("compatibility_alias_of")
            or target["learning_paradigm"] != item["learning_paradigm"]
            or target["category"] != item["category"]
        ):
            diagnostics.append({
                "file": item["path"],
                "error": f"Compatibility alias target is missing or incompatible: {alias_target}.",
                "status": "invalid",
            })
            invalid_aliases.add(item["id"])
    found = [item for item in found if item["id"] not in invalid_aliases]
    families = {}
    for item in found:
        if item.get("compatibility_alias_of"):
            continue
        key = (item["learning_paradigm"], item["category"], item["family_id"])
        family = families.setdefault(key, {
            "family_id": item["family_id"],
            "family_name": item["family_name"],
            "paradigm": item["learning_paradigm"],
            "category": item["category"],
            "variants": [],
        })
        family["variants"].append(item)
    return {
        "algorithms": found,
        "families": list(families.values()),
        "diagnostics": diagnostics,
        "installed_versions": installed_versions,
    }


def _installed_library_versions():
    """Report installed distributions without importing optional ML backends."""
    distributions = {
        "scikit-learn": "scikit-learn",
        "NumPy": "numpy",
        "pandas": "pandas",
        "SciPy": "scipy",
        "XGBoost": "xgboost",
        "LightGBM": "lightgbm",
        "CatBoost": "catboost",
        "imbalanced-learn": "imbalanced-learn",
        "InterpretML": "interpret-core",
        "PyOD": "pyod",
        "UMAP-learn": "umap-learn",
        "openTSNE": "opentsne",
        "PaCMAP": "pacmap",
        "FAISS": "faiss-cpu",
        "scikit-fuzzy": "scikit-fuzzy",
        "hdbscan": "hdbscan",
        "pyclustering": "pyclustering",
        "mlxtend": "mlxtend",
        "pyGAM": "pygam",
        "NetworkX": "networkx",
        "River": "river",
        "PyTorch": "torch",
        "TensorFlow": "tensorflow",
        "Stable-Baselines3": "stable-baselines3",
        "statsmodels": "statsmodels",
        "pomegranate": "pomegranate",
        "Keras": "keras",
        "JAX": "jax",
        "Transformers": "transformers",
        "Gymnasium": "gymnasium",
        "Optuna": "optuna",
        "SHAP": "shap",
        "LIME": "lime",
        "Pillow": "Pillow",
        "pyspark": "pyspark",
        "Dask-ML": "dask-ml",
        "Orange3": "Orange3",
    }
    versions = {}
    for library, distribution in distributions.items():
        try:
            versions[library] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[library] = None
    return versions


def _implementation_metadata(algorithm_id, installed_versions):
    metadata = ALGORITHM_IMPLEMENTATIONS.get(algorithm_id)
    if metadata is None:
        return None
    result = dict(metadata)
    implementation = result.get("implementation", "native")
    module = result.get("module", "unknown")
    class_name = result.get("class", "unknown")
    result["implementation_id"] = f"{implementation}:{module}.{class_name}"
    declared_libraries = str(result.get("library", "")).lower()
    result["installed_versions"] = {
        library: installed_versions[library]
        for library in installed_versions
        if library.lower() in declared_libraries
    }
    native_defaults, native_status = _native_constructor_defaults(result)
    result["native_constructor_defaults"] = native_defaults
    result["native_defaults_status"] = native_status
    native_constraints, constraint_status = _native_constructor_constraints(result)
    result["native_parameter_constraints"] = native_constraints
    result["native_constraints_status"] = constraint_status
    return result


def _optional_dependency_installed(package):
    module_name = OPTIONAL_DEPENDENCY_MODULES[package]
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _native_constructor_defaults(implementation):
    """Describe installed sklearn constructor defaults without changing runtime config."""
    declared = implementation.get("native_constructor_defaults")
    if implementation.get("implementation") != "native":
        if isinstance(declared, dict) and implementation.get("native_defaults_status") in {"verified", "verified_with_omissions"}:
            return dict(declared), implementation["native_defaults_status"]
        return {}, "not_applicable_custom_implementation"
    if implementation.get("library") != "scikit-learn":
        if isinstance(declared, dict) and implementation.get("native_defaults_status") in {"verified", "verified_with_omissions"}:
            return dict(declared), implementation["native_defaults_status"]
        return {}, "unverified_library_not_introspected"
    module_name = implementation.get("module")
    class_name = str(implementation.get("class", "")).split(" (")[0]
    try:
        estimator_class = getattr(importlib.import_module(module_name), class_name)
        parameters = inspect.signature(estimator_class).parameters
    except (AttributeError, ImportError, TypeError, ValueError):
        return {}, "unavailable_constructor_signature"

    defaults = {}
    omitted = []
    for name, parameter in parameters.items():
        if parameter.default is inspect.Parameter.empty:
            continue
        safe, value = _json_safe_native_default(parameter.default)
        if safe:
            defaults[name] = value
        else:
            omitted.append(name)
    status = "verified_with_omissions" if omitted else "verified"
    return defaults, status


def _json_safe_native_default(value):
    """Keep discovery JSON standards-compliant and avoid exposing arbitrary objects."""
    if value is None or isinstance(value, (str, bool, int)):
        return True, value
    if isinstance(value, float):
        if math.isfinite(value):
            return True, value
        label = "positive_infinity" if value > 0 else "negative_infinity"
        return True, {"__mlbench_special_value__": label}
    if isinstance(value, (tuple, list)):
        converted = [_json_safe_native_default(item) for item in value]
        if all(safe for safe, _ in converted):
            return True, [item for _, item in converted]
    return False, None


def _native_constructor_constraints(implementation):
    """Expose installed sklearn's validator domains as descriptive metadata only."""
    if implementation.get("implementation") != "native":
        return {}, "not_applicable_custom_implementation"
    if implementation.get("library") != "scikit-learn":
        return {}, "unverified_library_not_introspected"
    module_name = implementation.get("module")
    class_name = str(implementation.get("class", "")).split(" (")[0]
    try:
        estimator_class = getattr(importlib.import_module(module_name), class_name)
        constraints = getattr(estimator_class, "_parameter_constraints", None)
    except (AttributeError, ImportError, TypeError, ValueError):
        return {}, "unavailable_parameter_constraints"
    if not isinstance(constraints, dict):
        return {}, "unavailable_parameter_constraints"
    return {
        name: [_describe_native_constraint(constraint) for constraint in options]
        for name, options in constraints.items()
    }, "verified_installed_sklearn_validators"


def _describe_native_constraint(constraint):
    """Convert sklearn's private validator objects to stable, readable domains."""
    if constraint is None:
        return "None"
    if type(constraint).__name__ == "Hidden":
        return f"hidden validator: {_describe_native_constraint(constraint.constraint)}"
    if isinstance(constraint, str):
        return constraint
    if hasattr(constraint, "left") and hasattr(constraint, "right") and hasattr(constraint, "closed"):
        return str(constraint)
    if hasattr(constraint, "options"):
        options = ", ".join(sorted(map(str, constraint.options)))
        label = "string" if getattr(constraint, "type", None) is str else "value"
        deprecated = sorted(map(str, getattr(constraint, "deprecated", set()) or set()))
        suffix = f"; deprecated: {', '.join(deprecated)}" if deprecated else ""
        return f"{label} among {{{options}}}{suffix}"
    methods = getattr(constraint, "methods", None)
    if methods:
        return f"object with methods: {', '.join(sorted(methods))}"
    if isinstance(constraint, type):
        return f"instance of {constraint.__module__}.{constraint.__name__}"
    if callable(constraint):
        return f"callable {getattr(constraint, '__name__', type(constraint).__name__)}"
    return type(constraint).__name__


def load_algorithm(algorithm_id):
    """Load a discovered trusted module and return (metadata, module)."""
    result = discover()
    metadata = next((item for item in result["algorithms"] if item["id"] == algorithm_id), None)
    if not metadata:
        raise ValueError(f"Unknown discovered algorithm: {algorithm_id}")
    if metadata["implementation_status"] != "implemented" or metadata["availability"] != "available":
        reason = metadata.get("availability_reason")
        raise ValueError(f"Algorithm variant is unavailable: {algorithm_id}. {reason}" if reason else f"Algorithm variant is unavailable: {algorithm_id}")
    path = Path(metadata["path"])
    module_name = f"discovered_algorithm_{algorithm_id}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Could not load algorithm module: {algorithm_id}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
        factory = {
            "self_supervised": "create_algorithm",
            "reinforcement": "create_agent",
        }.get(metadata["learning_paradigm"], "create_estimator")
        if metadata["learning_paradigm"] == "supervised" and metadata.get("preprocessing_mode") == "stacking":
            factory = "create_model_with_context"
        if metadata["learning_paradigm"] == "supervised" and not callable(
            getattr(module, factory, None)
        ):
            factory = "create_model"
        if not callable(getattr(module, factory, None)):
            raise ValueError(f"Algorithm must define {factory}(parameters)")
        return metadata, module
    except Exception:
        sys.modules.pop(module_name, None)
        raise

