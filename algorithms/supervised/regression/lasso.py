"""Native scikit-learn Lasso Regression estimator adapter."""
from sklearn.linear_model import Lasso

ALGORITHM = {
    "id": "lasso",
    "name": "Lasso Regression",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "built_in": True,
    "default_parameters": {'alpha': 1.0, 'max_iter': 1000},
    "parameter_schema": {
        'alpha': {"type": 'number'},
        'max_iter': {"type": 'integer'},
    },
}


def create_model(**parameters):
    return Lasso(**parameters), True
