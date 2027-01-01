"""Native scikit-learn Huber Regression estimator adapter."""
from sklearn.linear_model import HuberRegressor

ALGORITHM = {
    "id": "huber_reg",
    "name": "Huber Regression",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "built_in": True,
    "default_parameters": {'epsilon': 1.35, 'max_iter': 100},
    "parameter_schema": {
        'epsilon': {"type": 'number'},
        'max_iter': {"type": 'integer'},
    },
}


def create_model(**parameters):
    return HuberRegressor(**parameters), True
