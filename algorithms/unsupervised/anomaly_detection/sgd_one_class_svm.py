"""Native scikit-learn SGDOneClassSVM anomaly detector adapter."""

from sklearn.linear_model import SGDOneClassSVM


ALGORITHM = {
    "id": "sgd_one_class_svm",
    "name": "SGD One-Class SVM",
    "description": "Native linear one-class SVM optimized with stochastic gradient descent; it is not a nonlinear kernel SVM.",
    "learning_paradigm": "unsupervised",
    "task_type": "anomaly_detection",
    "built_in": True,
    "default_parameters": {
        "nu": 0.5, "fit_intercept": True, "max_iter": 1000, "tol": 0.001,
        "shuffle": True, "learning_rate": "optimal", "eta0": 0.01,
        "power_t": 0.5, "warm_start": False, "average": False,
    },
    "parameter_schema": {
        "nu": {"type": "number", "minimum": 0.0, "exclusive_minimum": True, "maximum": 1.0},
        "fit_intercept": {"type": "checkbox"}, "max_iter": {"type": "integer", "minimum": 1, "maximum": 10000},
        "tol": {"type": "number", "minimum": 0.0}, "shuffle": {"type": "checkbox"},
        "learning_rate": {"type": "string", "options": ["constant", "optimal", "invscaling", "adaptive"]},
        "eta0": {"type": "number", "minimum": 0.0, "exclusive_minimum": True},
        "power_t": {"type": "number", "minimum": 0.0, "exclusive_minimum": True},
        "warm_start": {"type": "checkbox"}, "average": {"type": "checkbox"},
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
}


def create_estimator(parameters=None):
    return SGDOneClassSVM(**dict(parameters or {}))
