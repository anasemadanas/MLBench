import ast
import copy
import importlib.util
import math
import re
import sys
from threading import RLock
from pathlib import Path

from core.parameter_validation import validate_algorithm_parameters

ROOT = Path(__file__).resolve().parent.parent
ALGORITHM_ROOT = ROOT / "algorithms"
ID_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")

PARADIGMS = {
    "supervised": {"classification", "regression"},
    "unsupervised": {"clustering", "dimensionality_reduction"},
    "semi_supervised": {"classification"},
    "self_supervised": {"contrastive_learning", "masked_prediction", "reconstruction", "representation_learning"},
    "reinforcement": {"value_based"},
}
_DISCOVERY_CACHE = None
_DISCOVERY_LOCK = RLock()
_PARAMETER_TYPES = {"integer", "number", "string", "checkbox"}
_PARAMETER_CONTEXT_LIMITS = {"training_samples", "samples", "features"}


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
            or ("options" in schema and (
                not isinstance(schema["options"], list)
                or not schema["options"]
                or any(
                    not _parameter_value_matches_type(option, parameter_type)
                    for option in schema["options"]
                )
                or len({(type(option), repr(option)) for option in schema["options"]}) != len(schema["options"])
            ))
            or ("required" in schema and not isinstance(schema["required"], bool))
            or ("exclusive_minimum" in schema and not isinstance(schema["exclusive_minimum"], bool))
            or ("exclusive_maximum" in schema and not isinstance(schema["exclusive_maximum"], bool))
            or ("step" in schema and (
                isinstance(schema["step"], bool)
                or not isinstance(schema["step"], (int, float))
                or not math.isfinite(schema["step"])
                or schema["step"] <= 0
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
        if "options" in schema and name in metadata["default_parameters"]:
            if metadata["default_parameters"][name] not in schema["options"]:
                raise ValueError(f"Default parameter '{name}' is not one of its declared options.")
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
    if parameter_type == "checkbox":
        return isinstance(value, bool)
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
            found.append({
                **metadata,
                "id": algorithm_id,
                "family_id": family_id,
                "family_name": family_name,
                "variant_id": variant_id,
                "variant_name": metadata.get("variant_name", metadata["name"]),
                "implementation_status": implementation_status,
                "availability": metadata.get(
                    "availability",
                    "available" if implementation_status == "implemented" else "unavailable",
                ),
                "parameters": metadata.get("parameters", metadata["default_parameters"]),
                "parameter_schema": metadata.get("parameter_schema", {}),
                "supported_tasks": metadata.get(
                    "supported_tasks",
                    metadata.get("supported_task_types", [metadata["task_type"]]),
                ),
                "category": metadata.get("category", task_type),
                "supported_task_types": metadata.get("supported_task_types", [task_type]),
                "required_parameters": metadata.get("required_parameters", []),
                "origin": "built-in" if metadata.get("built_in") else "external",
                "path": str(path),
                "status": "enabled" if implementation_status == "implemented" else "unavailable",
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
    }


def load_algorithm(algorithm_id):
    """Load a discovered trusted module and return (metadata, module)."""
    result = discover()
    metadata = next((item for item in result["algorithms"] if item["id"] == algorithm_id), None)
    if not metadata:
        raise ValueError(f"Unknown discovered algorithm: {algorithm_id}")
    if metadata["implementation_status"] != "implemented" or metadata["availability"] != "available":
        raise ValueError(f"Algorithm variant is unavailable: {algorithm_id}")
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

