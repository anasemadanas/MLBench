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
    if parameters.get("penalty") == "none":
        parameters["penalty"] = None
    return Perceptron(**parameters), True
