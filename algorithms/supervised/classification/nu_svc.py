"""Native scikit-learn Nu-Support Vector Classifier estimator adapter."""
from sklearn.svm import NuSVC

ALGORITHM = {
    "id": "nu_svc",
    "name": "Nu-Support Vector Classifier",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "built_in": True,
    "default_parameters": {'nu': 0.5, 'kernel': 'rbf', 'gamma': 'scale', 'degree': 3, 'class_weight': 'none'},
    "parameter_schema": {
        'nu': {"type": 'number', 'minimum': 0, 'exclusive_minimum': True, 'maximum': 1},
        'kernel': {"type": 'string', 'options': ['linear', 'poly', 'rbf', 'sigmoid']},
        'gamma': {"type": 'string', 'help': "Use 'scale', 'auto', or a positive numeric value."},
        'degree': {"type": 'integer', 'minimum': 1},
        'class_weight': {"type": 'string', 'options': ['none', 'balanced']},
    },
}


def create_model(**parameters):
    params = dict(parameters)
    if params.get('class_weight') == 'none':
        params['class_weight'] = None
    gamma = params.get('gamma', 'scale')
    if gamma not in ('scale', 'auto'):
        try:
            params['gamma'] = float(gamma)
        except (TypeError, ValueError):
            raise ValueError("SVM gamma must be 'scale', 'auto', or a positive number.")
        if params['gamma'] <= 0:
            raise ValueError("Numeric SVM gamma must be positive.")
    return NuSVC(**params), True
