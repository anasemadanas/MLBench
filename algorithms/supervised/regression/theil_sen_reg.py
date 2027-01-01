"""Native scikit-learn Theil-Sen Regression adapter."""
from sklearn.linear_model import TheilSenRegressor

ALGORITHM = {
    "id": "theil_sen_reg",
    "name": "Theil-Sen Regression",
    "description": "Native scikit-learn estimator with its public defaults.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "default_parameters": {'max_subpopulation': 10000, 'max_iter': 300, 'tol': 0.001},
    "built_in": True,
}

def create_model(**parameters):
    return TheilSenRegressor(**parameters), False
