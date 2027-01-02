"""Native scikit-learn One-Class SVM estimator adapter."""
import inspect
import math
from sklearn.svm import OneClassSVM

ALGORITHM = {
    "id": "one_class_svm",
    "name": "One-Class SVM",
    "description": "Native scikit-learn anomaly detection estimator.",
    "learning_paradigm": "unsupervised",
    "task_type": "anomaly_detection",
    "built_in": True,
    "default_parameters": {'kernel': 'rbf', 'nu': 0.5, 'gamma': 'scale'},
    "parameter_schema": {
        'kernel': {"type": 'string'},
        'nu': {"type": 'number'},
        'gamma': {"type": 'string', "help": "Use 'scale', 'auto', or a positive numeric value."},
    },
}


def create_estimator(parameters=None):
    supplied = dict(parameters or {})
    gamma = supplied.get("gamma", "scale")
    if gamma not in ("scale", "auto"):
        try:
            supplied["gamma"] = float(gamma)
        except (TypeError, ValueError):
            raise ValueError("One-Class SVM gamma must be 'scale', 'auto', or a positive number.")
        if not math.isfinite(supplied["gamma"]) or supplied["gamma"] <= 0:
            raise ValueError("Numeric One-Class SVM gamma must be finite and positive.")
    accepted = inspect.signature(OneClassSVM.__init__).parameters
    return OneClassSVM(**{key: value for key, value in supplied.items() if key in accepted})
