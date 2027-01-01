"""Native scikit-learn Gradient Boosting Regressor estimator adapter."""
from sklearn.ensemble import GradientBoostingRegressor

ALGORITHM = {
    "id": "gradient_boosting_reg",
    "name": "Gradient Boosting Regressor",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "built_in": True,
    "default_parameters": {'n_estimators': 100, 'learning_rate': 0.1, 'random_state': 42},
    "parameter_schema": {
        'n_estimators': {"type": 'integer'},
        'learning_rate': {"type": 'number'},
        'random_state': {"type": 'integer'},
    },
}


def create_model(**parameters):
    if parameters.get("max_leaf_nodes") == 0:
        parameters["max_leaf_nodes"] = None
    return GradientBoostingRegressor(**parameters), False
