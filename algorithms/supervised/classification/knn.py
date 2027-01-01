import numbers
import math
import numpy as np

from sklearn.neighbors import KNeighborsClassifier

ALGORITHM = {
    "id": "knn",
    "name": "K-Nearest Neighbors Classifier",
    "description": "K-nearest-neighbors classification; K defaults to 5.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {"n_neighbors": 5, "weights": "uniform", "metric": "minkowski", "p": 2},
    "parameter_schema": {
        "n_neighbors": {
            "type": "integer",
            "label": "K",
            "minimum": 1,
            "maximum": "training_samples",
            "help": "Must not exceed the smallest training fold.",
        },
        "weights": {"type": "string", "options": ["uniform", "distance"]},
        "metric": {"type": "string", "options": ["minkowski", "euclidean", "manhattan", "chebyshev", "cosine"]},
        "p": {"type": "integer", "minimum": 1},
    },
    "built_in": True,
}


def create_model(n_neighbors=5, weights="uniform", metric="minkowski", p=2,
                 algorithm="auto", leaf_size=30, metric_params=None):
    try:
        numeric_k = float(n_neighbors)
    except (TypeError, ValueError, OverflowError):
        numeric_k = math.nan
    if isinstance(n_neighbors, bool) or not isinstance(n_neighbors, numbers.Real) or not math.isfinite(numeric_k) or not numeric_k.is_integer() or numeric_k < 1:
        raise ValueError("K (n_neighbors) must be a positive integer.")
    if isinstance(metric_params, dict):
        metric_params = dict(metric_params)
        for name in ("V", "VI"):
            if isinstance(metric_params.get(name), list):
                metric_params[name] = np.asarray(metric_params[name], dtype=float)
    return KNeighborsClassifier(n_neighbors=int(numeric_k), weights=weights, metric=metric, p=p,
                                algorithm=algorithm, leaf_size=leaf_size,
                                metric_params=metric_params), True
