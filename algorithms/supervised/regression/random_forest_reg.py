from sklearn.ensemble import RandomForestRegressor

ALGORITHM = {
    "id": "random_forest_reg",
    "name": "Random Forest Regressor",
    "description": "Random forest regression.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "default_parameters": {
        "n_estimators": 100, "max_depth": 0, "max_features": 1.0, "random_state": 42,
        "bootstrap": True, "criterion": "squared_error",
    },
    "parameter_schema": {
        "n_estimators": {"type": "integer", "minimum": 1},
        "max_depth": {"type": "integer", "minimum": 0, "help": "0 means unlimited depth."},
        "max_features": {"type": "number", "minimum": 0, "exclusive_minimum": True, "maximum": 1},
        "random_state": {"type": "integer", "minimum": 0},
        "bootstrap": {"type": "checkbox"},
        "criterion": {"type": "string", "options": ["squared_error", "absolute_error", "friedman_mse", "poisson"]},
    },
    "built_in": True,
}


def create_model(**parameters):
    params = dict(parameters)
    if params.get("max_depth") == 0:
        params["max_depth"] = None
    if params.get("max_leaf_nodes") == 0:
        params["max_leaf_nodes"] = None
    params.setdefault("random_state", 42)
    params["n_jobs"] = -1
    return RandomForestRegressor(**params), False
