import numbers
import math

from sklearn.neighbors import KNeighborsClassifier

ALGORITHM = {
    "id": "knn",
    "name": "K-Nearest Neighbors",
    "description": "K-nearest-neighbors classification; K defaults to 5.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {"n_neighbors": 5},
    "parameter_schema": {
        "n_neighbors": {
            "type": "integer",
            "label": "K",
            "minimum": 1,
            "maximum": "training_samples",
            "help": "Must not exceed the smallest training fold.",
        }
    },
    "built_in": True,
}


def create_model(n_neighbors=5):
    try:
        numeric_k = float(n_neighbors)
    except (TypeError, ValueError, OverflowError):
        numeric_k = math.nan
    if isinstance(n_neighbors, bool) or not isinstance(n_neighbors, numbers.Real) or not math.isfinite(numeric_k) or not numeric_k.is_integer() or numeric_k < 1:
        raise ValueError("K (n_neighbors) must be a positive integer.")
    return KNeighborsClassifier(n_neighbors=int(numeric_k)), True
