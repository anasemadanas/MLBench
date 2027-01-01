"""Native scikit-learn Support Vector Regressor estimator adapter."""
from sklearn.svm import SVR

ALGORITHM = {
    "id": "svr",
    "name": "Support Vector Regressor",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "built_in": True,
    "default_parameters": {'kernel': 'rbf', 'C': 1.0, 'gamma': 'scale', 'degree': 3, 'epsilon': 0.1},
    "parameter_schema": {
        'kernel': {"type": 'string', 'options': ['linear', 'poly', 'rbf', 'sigmoid']},
        'C': {"type": 'number', 'minimum': 0, 'exclusive_minimum': True},
        'gamma': {"type": 'string', 'help': "Use 'scale', 'auto', or a positive numeric value."},
        'degree': {"type": 'integer', 'minimum': 1},
        'epsilon': {"type": 'number', 'minimum': 0},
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
    return SVR(**params), True
