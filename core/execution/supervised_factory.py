from core.discovery import load_algorithm


def create_builtin_model(algorithm_id, task_type, parameters=None):
    metadata, module = load_algorithm(algorithm_id)
    if (
        metadata["learning_paradigm"] != "supervised"
        or metadata["task_type"] != task_type
        or metadata["origin"] != "built-in"
    ):
        raise ValueError(f"{algorithm_id} is not a built-in supervised {task_type} algorithm.")

    effective_parameters = {
        **metadata.get("default_parameters", {}),
        **metadata.get("parameters", {}),
        **(parameters or {}),
    }
    created = module.create_model(**effective_parameters)
    if isinstance(created, tuple) and len(created) == 2:
        estimator, scale = created
        if not isinstance(scale, bool):
            raise ValueError("Supervised algorithm factory scale flag must be boolean.")
    else:
        estimator, scale = created, bool(metadata.get("scale", False))
    if not callable(getattr(estimator, "fit", None)):
        raise ValueError("Supervised algorithm factory must return a fit-capable estimator.")
    return estimator, scale
