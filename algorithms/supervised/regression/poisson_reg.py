"""Native scikit-learn Poisson Regression adapter."""
from sklearn.linear_model import PoissonRegressor

ALGORITHM = {
    "id": "poisson_reg",
    "name": "Poisson Regression",
    "description": "Native scikit-learn estimator with its public defaults.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "default_parameters": {'alpha': 1.0, 'max_iter': 100, 'tol': 0.0001},
    "built_in": True,
}

def create_model(**parameters):
    return PoissonRegressor(**parameters), False
