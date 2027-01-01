"""Native scikit-learn Quantile Regression adapter."""
from sklearn.linear_model import QuantileRegressor

ALGORITHM = {
    "id": "quantile_reg",
    "name": "Quantile Regression",
    "description": "Native scikit-learn estimator with its public defaults.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "default_parameters": {'quantile': 0.5, 'alpha': 1.0, 'solver': 'highs'},
    "built_in": True,
}

def create_model(**parameters):
    return QuantileRegressor(**parameters), False
