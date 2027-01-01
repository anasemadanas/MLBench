"""Native scikit-learn Bayesian Ridge Regression estimator adapter."""
from sklearn.linear_model import BayesianRidge

ALGORITHM = {
    "id": "bayesian_ridge",
    "name": "Bayesian Ridge Regression",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "built_in": True,
    "default_parameters": {},
    "parameter_schema": {

    },
}


def create_model(**parameters):
    return BayesianRidge(**parameters), True
