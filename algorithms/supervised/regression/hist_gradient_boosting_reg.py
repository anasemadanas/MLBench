"""Native scikit-learn Histogram Gradient Boosting Regressor estimator adapter."""
from sklearn.ensemble import HistGradientBoostingRegressor

ALGORITHM = {
    "id": "hist_gradient_boosting_reg",
    "name": "Histogram Gradient Boosting Regressor",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "built_in": True,
    "default_parameters": {'max_iter': 100, 'learning_rate': 0.1, 'random_state': 42},
    "parameter_schema": {
        'max_iter': {"type": 'integer'},
        'learning_rate': {"type": 'number'},
        'random_state': {"type": 'integer'},
    },
}


def normalize_parameters(parameters):
    parameters = dict(parameters)
    value = parameters.get("max_features")
    if isinstance(value, int) and not isinstance(value, bool):
        parameters["max_features"] = float(value)
    if parameters.get("max_depth") == 0:
        parameters["max_depth"] = None
    return parameters


def create_model(**parameters):
    parameters = normalize_parameters(parameters)
    if parameters.get("early_stopping") in {"True", "False"}:
        parameters["early_stopping"] = parameters["early_stopping"] == "True"
    return HistGradientBoostingRegressor(**parameters), False
