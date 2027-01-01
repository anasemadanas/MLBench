"""Native scikit-learn Dummy Regressor estimator adapter."""
from sklearn.dummy import DummyRegressor

ALGORITHM = {
    "id": "dummy_reg",
    "name": "Dummy Regressor",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "built_in": True,
    "default_parameters": {'strategy': 'mean'},
    "parameter_schema": {
        'strategy': {"type": 'string'},
    },
}


def create_model(**parameters):
    return DummyRegressor(**parameters), False
