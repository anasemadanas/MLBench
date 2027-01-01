from sklearn.ensemble import RandomForestClassifier

ALGORITHM = {
    "id": "random_forest_clf",
    "name": "Random Forest",
    "description": "Random forest classifier.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {
        "n_estimators": 100, "max_depth": 0, "max_features": "sqrt", "random_state": 42,
        "bootstrap": True, "criterion": "gini", "class_weight": "none",
    },
    "parameter_schema": {
        "n_estimators": {"type": "integer", "minimum": 1},
        "max_depth": {"type": "integer", "minimum": 0, "help": "0 means unlimited depth."},
        "max_features": {"type": "string", "options": ["sqrt", "log2", "all"]},
        "random_state": {"type": "integer", "minimum": 0},
        "bootstrap": {"type": "checkbox"},
        "criterion": {"type": "string", "options": ["gini", "entropy", "log_loss"]},
        "class_weight": {"type": "string", "options": ["none", "balanced", "balanced_subsample"]},
    },
    "built_in": True,
}


def create_model(**parameters):
    params = dict(parameters)
    if params.get("max_depth") == 0:
        params["max_depth"] = None
    if params.get("max_leaf_nodes") == 0:
        params["max_leaf_nodes"] = None
    if params.get("max_features") == "all":
        params["max_features"] = None
    if params.get("class_weight") == "none":
        params["class_weight"] = None
    params.setdefault("random_state", 42)
    params["n_jobs"] = -1
    return RandomForestClassifier(**params), False
