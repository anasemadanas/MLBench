"""Native scikit-learn AdaBoost Regressor estimator adapter."""
from sklearn.ensemble import AdaBoostRegressor

ALGORITHM = {
    "id": "adaboost_reg",
    "name": "AdaBoost Regressor",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "built_in": True,
    "default_parameters": {'n_estimators': 50, 'random_state': 42},
    "parameter_schema": {
        'n_estimators': {"type": 'integer'},
        'random_state': {"type": 'integer'},
    },
}


def create_model(**parameters):
    return AdaBoostRegressor(**parameters), False
