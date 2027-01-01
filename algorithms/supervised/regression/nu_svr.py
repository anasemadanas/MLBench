"""Native scikit-learn Nu-Support Vector Regressor estimator adapter."""
from sklearn.svm import NuSVR

ALGORITHM = {
    "id": "nu_svr",
    "name": "Nu-Support Vector Regressor",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "built_in": True,
    "default_parameters": {'nu': 0.5, 'kernel': 'rbf', 'gamma': 'scale', 'degree': 3, 'C': 1.0},
    "parameter_schema": {
        'nu': {"type": 'number', 'minimum': 0, 'exclusive_minimum': True, 'maximum': 1},
        'kernel': {"type": 'string', 'options': ['linear', 'poly', 'rbf', 'sigmoid']},
        'gamma': {"type": 'string', 'help': "Use 'scale', 'auto', or a positive numeric value."},
        'degree': {"type": 'integer', 'minimum': 1},
        'C': {"type": 'number', 'minimum': 0, 'exclusive_minimum': True},
    },
}


def create_model(**parameters):
    params = dict(parameters)
    gamma = params.get('gamma', 'scale')
    if gamma not in ('scale', 'auto'):
        try:
            params['gamma'] = float(gamma)
        except (TypeError, ValueError):
            raise ValueError("SVM gamma must be 'scale', 'auto', or a positive number.")
        if params['gamma'] <= 0:
            raise ValueError("Numeric SVM gamma must be positive.")
    return NuSVR(**params), True
