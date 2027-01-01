import inspect

from sklearn.linear_model import LogisticRegression

ALGORITHM = {
    "id": "logistic_regression",
    "name": "Logistic Regression",
    "description": "Linear classification using logistic regression.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {
        "solver": "auto", "penalty": "l2", "C": 1.0,
        "l1_ratio": 0.0, "class_weight": "none", "max_iter": 100,
    },
    "parameter_schema": {
        "solver": {"type": "string", "options": ["auto", "lbfgs", "liblinear", "newton-cg", "newton-cholesky", "newton-cd", "newton-cd-gram", "sag", "saga"]},
        "penalty": {"type": "string", "options": ["l1", "l2", "elasticnet", "none"]},
        "C": {"type": "number", "minimum": 0, "exclusive_minimum": True},
        "l1_ratio": {"type": "number", "minimum": 0, "maximum": 1},
        "class_weight": {"type": "string", "options": ["none", "balanced"]},
        "max_iter": {"type": "integer", "minimum": 1},
    },
    "built_in": True,
}


def create_model(**parameters):
    params = dict(parameters)
    penalty = params.pop("penalty", "l2")
    class_weight = params.pop("class_weight", "none")
    solver = params.get("solver", "auto")
    if penalty == "elasticnet" and solver not in {"saga", "newton-cd", "newton-cd-gram"}:
        raise ValueError("Elastic-net Logistic Regression requires solver='saga', 'newton-cd', or 'newton-cd-gram'.")
    if penalty == "l1" and solver not in {"liblinear", "saga", "newton-cd", "newton-cd-gram"}:
        raise ValueError("L1 Logistic Regression requires solver='liblinear', 'saga', 'newton-cd', or 'newton-cd-gram'.")
    if solver == "liblinear" and penalty == "none":
        raise ValueError("The liblinear solver does not support penalty='none'.")
    if "penalty" in inspect.signature(LogisticRegression).parameters:
        params["penalty"] = None if penalty == "none" else penalty
        if penalty != "elasticnet":
            params.pop("l1_ratio", None)
    else:
        ratio = {"l2": 0.0, "l1": 1.0, "elasticnet": params.pop("l1_ratio", 0.5), "none": 0.0}[penalty]
        c_value = params.pop("C", 1.0)
        params["alpha"] = 0.0 if penalty == "none" else 1.0 / c_value
        params["l1_ratio"] = ratio
    params["class_weight"] = None if class_weight == "none" else class_weight
    return LogisticRegression(**params), True
