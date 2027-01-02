"""Native scikit-learn Extra Tree Regressor adapter."""
from sklearn.tree import ExtraTreeRegressor

ALGORITHM = {
    "id": "extra_tree_reg",
    "name": "Extra Tree Regressor",
    "description": "Native scikit-learn estimator with its public defaults.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "default_parameters": {'criterion': 'squared_error', 'splitter': 'random'},
    "built_in": True,
}

def create_model(**parameters):
    parameters = dict(parameters)
    if parameters.get("max_features") == "all":
        parameters["max_features"] = None
    return ExtraTreeRegressor(**parameters), False
