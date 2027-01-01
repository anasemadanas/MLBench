"""Native scikit-learn Histogram Gradient Boosting Classifier estimator adapter."""
from sklearn.ensemble import HistGradientBoostingClassifier

ALGORITHM = {
    "id": "hist_gradient_boosting_clf",
    "name": "Histogram Gradient Boosting Classifier",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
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
    if parameters.get("class_weight") == "none":
        parameters["class_weight"] = None
    return parameters


def create_model(**parameters):
    parameters = normalize_parameters(parameters)
    if parameters.get("early_stopping") in {"True", "False"}:
        parameters["early_stopping"] = parameters["early_stopping"] == "True"
    return HistGradientBoostingClassifier(**parameters), False
