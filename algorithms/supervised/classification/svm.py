from sklearn.svm import SVC

ALGORITHM = {
    "id": "svm",
    "name": "Support Vector Classifier (SVC)",
    "description": "scikit-learn SVC; the default kernel is RBF and the kernel is configurable.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {"kernel": "rbf", "C": 1.0, "gamma": "scale", "degree": 3, "class_weight": "none"},
    "parameter_schema": {
        "kernel": {"type": "string", "options": ["linear", "poly", "rbf", "sigmoid"]},
        "C": {"type": "number", "minimum": 0, "exclusive_minimum": True},
        "gamma": {"type": "string", "help": "Use 'scale', 'auto', or a positive numeric value."},
        "degree": {"type": "integer", "minimum": 1},
        "class_weight": {"type": "string", "options": ["none", "balanced"]},
    },
    "built_in": True,
}


def create_model(**parameters):
    params = dict(parameters)
    if params.get("class_weight") == "none":
        params["class_weight"] = None
    gamma = params.get("gamma", "scale")
    if gamma not in ("scale", "auto"):
        try:
            params["gamma"] = float(gamma)
        except (TypeError, ValueError):
            raise ValueError("SVM gamma must be 'scale', 'auto', or a positive number.")
        if params["gamma"] <= 0:
            raise ValueError("Numeric SVM gamma must be positive.")
    return SVC(**params), True
