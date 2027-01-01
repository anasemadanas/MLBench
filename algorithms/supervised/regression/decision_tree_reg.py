from sklearn.tree import DecisionTreeRegressor

ALGORITHM = {
    "id": "decision_tree_reg",
    "name": "Decision Tree Regressor",
    "description": "Decision tree regression.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "default_parameters": {
        "criterion": "squared_error", "max_depth": 0, "min_samples_split": 2,
        "min_samples_leaf": 1, "max_features": "all", "ccp_alpha": 0.0,
    },
    "parameter_schema": {
        "criterion": {"type": "string", "options": ["squared_error", "friedman_mse", "absolute_error", "poisson"]},
        "max_depth": {"type": "integer", "minimum": 0},
        "min_samples_split": {"type": "integer", "minimum": 2},
        "min_samples_leaf": {"type": "integer", "minimum": 1},
        "max_features": {"type": "string", "options": ["all", "sqrt", "log2"]},
        "ccp_alpha": {"type": "number", "minimum": 0},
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
    params["random_state"] = 42
    return DecisionTreeRegressor(**params), False
