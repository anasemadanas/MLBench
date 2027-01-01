"""Native scikit-learn Extra Trees Regressor estimator adapter."""
from sklearn.ensemble import ExtraTreesRegressor

ALGORITHM = {
    "id": "extra_trees_reg",
    "name": "Extra Trees Regressor",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "built_in": True,
    "default_parameters": {
        'n_estimators': 100, 'random_state': 42, 'n_jobs': -1,
        'max_depth': 0, 'max_features': 1.0, 'bootstrap': False,
        'criterion': 'squared_error',
    },
    "parameter_schema": {
        'n_estimators': {"type": 'integer'},
        'random_state': {"type": 'integer'},
        'n_jobs': {"type": 'integer'},
        'max_depth': {"type": 'integer', "minimum": 0},
        'max_features': {"type": 'number', "minimum": 0, "exclusive_minimum": True, "maximum": 1},
        'bootstrap': {"type": 'checkbox'},
        'criterion': {"type": 'string', "options": ['squared_error', 'absolute_error', 'friedman_mse', 'poisson']},
    },
}


def create_model(**parameters):
    params = dict(parameters)
    if params.get('max_depth') == 0:
        params['max_depth'] = None
    if params.get('max_leaf_nodes') == 0:
        params['max_leaf_nodes'] = None
    return ExtraTreesRegressor(**params), False
