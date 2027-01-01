"""Native scikit-learn One-Class SVM estimator adapter."""
import inspect
from sklearn.svm import OneClassSVM

ALGORITHM = {
    "id": "one_class_svm",
    "name": "One-Class SVM",
    "description": "Native scikit-learn anomaly detection estimator.",
    "learning_paradigm": "unsupervised",
    "task_type": "anomaly_detection",
    "built_in": True,
    "default_parameters": {'kernel': 'rbf', 'nu': 0.5},
    "parameter_schema": {
        'kernel': {"type": 'string'},
        'nu': {"type": 'number'},
    },
}


def create_estimator(parameters=None):
    supplied = dict(parameters or {})
    accepted = inspect.signature(OneClassSVM.__init__).parameters
    return OneClassSVM(**{key: value for key, value in supplied.items() if key in accepted})
