from sklearn.semi_supervised import LabelSpreading

ALGORITHM = {
    "id": "label_spreading",
    "name": "Label Spreading",
    "description": "Regularized graph-based label spreading.",
    "learning_paradigm": "semi_supervised",
    "task_type": "classification",
    "built_in": True,
    "default_parameters": {"kernel": "rbf", "gamma": 20, "alpha": 0.2, "max_iter": 30},
    "parameter_schema": {
        "kernel": {"type": "string", "options": ["rbf", "knn"]},
        "gamma": {"type": "number", "minimum": 0, "exclusive_minimum": True},
        "alpha": {
            "type": "number",
            "minimum": 0,
            "exclusive_minimum": True,
            "maximum": 1,
            "exclusive_maximum": True,
        },
        "max_iter": {"type": "integer", "minimum": 1},
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
}


def create_estimator(parameters=None):
    parameters = dict(parameters or {})
    return LabelSpreading(kernel=str(parameters.get("kernel", "rbf")),
                          gamma=float(parameters.get("gamma", 20)),
                          alpha=float(parameters.get("alpha", 0.2)),
                          max_iter=int(parameters.get("max_iter", 30)),
                          n_neighbors=int(parameters.get("n_neighbors", 7)),
                          tol=float(parameters.get("tol", 1e-3)))
