"""Native scikit-learn Gamma Regression adapter."""
from sklearn.linear_model import GammaRegressor

ALGORITHM = {
    "id": "gamma_reg",
    "name": "Gamma Regression",
    "description": "Native scikit-learn estimator with its public defaults.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "default_parameters": {'alpha': 1.0, 'max_iter': 100, 'tol': 0.0001},
    "built_in": True,
}

def create_model(**parameters):
    return GammaRegressor(**parameters), False
