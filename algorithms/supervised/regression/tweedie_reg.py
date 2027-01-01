"""Native scikit-learn Tweedie Regression adapter."""
from sklearn.linear_model import TweedieRegressor

ALGORITHM = {
    "id": "tweedie_reg",
    "name": "Tweedie Regression",
    "description": "Native scikit-learn estimator with its public defaults.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "default_parameters": {'power': 0.0, 'alpha': 1.0, 'link': 'auto', 'max_iter': 100, 'tol': 0.0001},
    "built_in": True,
}

def create_model(**parameters):
    return TweedieRegressor(**parameters), False
