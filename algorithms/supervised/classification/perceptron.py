"""Native scikit-learn Perceptron adapter."""
from sklearn.linear_model import Perceptron

ALGORITHM = {
    "id": "perceptron",
    "name": "Perceptron",
    "description": "Native scikit-learn estimator with its public defaults.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {},
    "built_in": True,
}

def create_model(**parameters):
    parameters = dict(parameters)
    if parameters.get("penalty") == "none":
        parameters["penalty"] = None
    if parameters.get("class_weight") == "none":
        parameters["class_weight"] = None
    return Perceptron(**parameters), True
