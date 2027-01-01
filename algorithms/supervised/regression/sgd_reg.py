"""Native scikit-learn SGD Regressor estimator adapter."""
from sklearn.linear_model import SGDRegressor

ALGORITHM = {
    "id": "sgd_reg",
    "name": "SGD Regressor",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "built_in": True,
    "default_parameters": {'loss': 'squared_error', 'max_iter': 1000, 'random_state': 42},
    "parameter_schema": {
        'loss': {"type": 'string'},
        'max_iter': {"type": 'integer'},
        'random_state': {"type": 'integer'},
    },
}


def create_model(**parameters):
    parameters = dict(parameters)
    if parameters.get("penalty") == "none":
        parameters["penalty"] = None
    return SGDRegressor(**parameters), True
