"""Native scikit-learn Elastic Net Regression estimator adapter."""
from sklearn.linear_model import ElasticNet

ALGORITHM = {
    "id": "elastic_net",
    "name": "Elastic Net Regression",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "built_in": True,
    "default_parameters": {'alpha': 1.0, 'l1_ratio': 0.5, 'max_iter': 1000},
    "parameter_schema": {
        'alpha': {"type": 'number'},
        'l1_ratio': {"type": 'number'},
        'max_iter': {"type": 'integer'},
    },
}


def create_model(**parameters):
    return ElasticNet(**parameters), True
