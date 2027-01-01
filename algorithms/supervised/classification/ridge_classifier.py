"""Native scikit-learn RidgeClassifier adapter."""

from sklearn.linear_model import RidgeClassifier


ALGORITHM = {
    "id": "ridge_classifier",
    "name": "Ridge Classifier",
    "description": "Native RidgeClassifier using its native default solver and L2 regularization.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "built_in": True,
    "default_parameters": {
        "alpha": 1.0, "fit_intercept": True, "copy_X": True, "max_iter": None,
        "tol": 0.0001, "class_weight": "none", "solver": "auto", "positive": False,
    },
    "parameter_schema": {
        "alpha": {"type": "number", "minimum": 0.0, "exclusive_minimum": True},
        "fit_intercept": {"type": "checkbox"},
        "copy_X": {"type": "checkbox"},
        "max_iter": {"type": "integer", "minimum": 1, "maximum": 10000, "nullable": True},
        "tol": {"type": "number", "minimum": 0.0, "exclusive_minimum": True},
        "class_weight": {"type": "string", "options": ["none", "balanced"]},
        "solver": {"type": "string", "options": ["auto", "svd", "cholesky", "lsqr", "sparse_cg", "sag", "saga", "lbfgs"]},
        "positive": {"type": "checkbox", "requires": {"solver": ["lbfgs"]}},
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
}


def create_model(**parameters):
    params = dict(parameters)
    params["class_weight"] = None if params.get("class_weight", "none") == "none" else "balanced"
    if params.get("solver") == "lbfgs" and not params.get("positive", False):
        raise ValueError("RidgeClassifier solver='lbfgs' requires positive=True.")
    return RidgeClassifier(**params), True
