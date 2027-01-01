"""Native scikit-learn Bagging Regressor estimator adapter."""
from sklearn.ensemble import BaggingRegressor

ALGORITHM = {
    "id": "bagging_reg",
    "name": "Bagging Regressor",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "built_in": True,
    "default_parameters": {'n_estimators': 10, 'random_state': 42, 'n_jobs': -1},
    "parameter_schema": {
        'n_estimators': {"type": 'integer'},
        'random_state': {"type": 'integer'},
        'n_jobs': {"type": 'integer'},
    },
}


def create_model(**parameters):
    return BaggingRegressor(**parameters), False
