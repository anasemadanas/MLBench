"""Native scikit-learn RidgeClassifierCV adapter with JSON-safe alpha choices."""

from sklearn.linear_model import RidgeClassifierCV


ALGORITHM = {
    "id": "ridge_classifier_cv",
    "name": "Ridge Classifier CV",
    "description": "Native RidgeClassifierCV; cv=None uses generalized cross-validation and integer cv performs internal folds.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "built_in": True,
    "default_parameters": {
        "alphas": [0.1, 1.0, 10.0], "fit_intercept": True, "scoring": "auto",
        "cv": None, "class_weight": "none", "store_cv_results": False,
    },
    "parameter_schema": {
        "alphas": {"type": "json", "minimum_items": 1, "maximum_items": 64},
        "fit_intercept": {"type": "checkbox"},
        "scoring": {"type": "string", "options": ["auto", "accuracy", "balanced_accuracy", "f1_macro"]},
        "cv": {"type": "integer", "minimum": 2, "maximum": 10, "nullable": True},
        "class_weight": {"type": "string", "options": ["none", "balanced"]},
        "store_cv_results": {"type": "checkbox", "requires": {"cv": [None]}},
    },
}


def create_model(**parameters):
    params = dict(parameters)
    alphas = params.get("alphas", [0.1, 1.0, 10.0])
    if (not isinstance(alphas, (list, tuple)) or not alphas
            or any(isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0 for value in alphas)
            or len(set(alphas)) != len(alphas)):
        raise ValueError("RidgeClassifierCV alphas must be a non-empty list of distinct positive numbers.")
    params["alphas"] = tuple(float(value) for value in alphas)
    params["scoring"] = None if params.get("scoring", "auto") == "auto" else params["scoring"]
    params["class_weight"] = None if params.get("class_weight", "none") == "none" else "balanced"
    if params.get("store_cv_results", False) and params.get("cv") is not None:
        raise ValueError("RidgeClassifierCV store_cv_results=True requires cv=None.")
    return RidgeClassifierCV(**params), True
