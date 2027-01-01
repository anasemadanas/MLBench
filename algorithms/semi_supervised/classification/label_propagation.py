from sklearn.semi_supervised import LabelPropagation

ALGORITHM = {
    "id": "label_propagation",
    "name": "Label Propagation",
    "description": "Graph-based label propagation.",
    "learning_paradigm": "semi_supervised",
    "task_type": "classification",
    "built_in": True,
    "default_parameters": {"kernel": "rbf", "gamma": 20, "max_iter": 1000},
    "parameter_schema": {
        "kernel": {"type": "string", "options": ["rbf", "knn"]},
        "gamma": {"type": "number", "minimum": 0, "exclusive_minimum": True},
        "max_iter": {"type": "integer", "minimum": 1},
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
}


def create_estimator(parameters=None):
    parameters = dict(parameters or {})
    return LabelPropagation(kernel=str(parameters.get("kernel", "rbf")),
                            gamma=float(parameters.get("gamma", 20)),
                            max_iter=int(parameters.get("max_iter", 1000)),
                            n_neighbors=int(parameters.get("n_neighbors", 7)),
                            tol=float(parameters.get("tol", 1e-3)))
