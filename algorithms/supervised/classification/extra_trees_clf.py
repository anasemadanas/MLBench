"""Native scikit-learn Extra Trees Classifier estimator adapter."""
from sklearn.ensemble import ExtraTreesClassifier

ALGORITHM = {
    "id": "extra_trees_clf",
    "name": "Extra Trees Classifier",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "built_in": True,
    "default_parameters": {
        'n_estimators': 100, 'random_state': 42, 'n_jobs': -1,
        'max_depth': 0, 'max_features': 'sqrt', 'bootstrap': False,
        'criterion': 'gini', 'class_weight': 'none',
    },
    "parameter_schema": {
        'n_estimators': {"type": 'integer'},
        'random_state': {"type": 'integer'},
        'n_jobs': {"type": 'integer'},
        'max_depth': {"type": 'integer', "minimum": 0},
        'max_features': {"type": 'string', "options": ['sqrt', 'log2', 'all']},
        'bootstrap': {"type": 'checkbox'},
        'criterion': {"type": 'string', "options": ['gini', 'entropy', 'log_loss']},
        'class_weight': {"type": 'string', "options": ['none', 'balanced', 'balanced_subsample']},
    },
}


def create_model(**parameters):
    params = dict(parameters)
    if params.get('max_depth') == 0:
        params['max_depth'] = None
    if params.get('max_leaf_nodes') == 0:
        params['max_leaf_nodes'] = None
    if params.get('max_features') == 'all':
        params['max_features'] = None
    if params.get('class_weight') == 'none':
        params['class_weight'] = None
    return ExtraTreesClassifier(**params), False
