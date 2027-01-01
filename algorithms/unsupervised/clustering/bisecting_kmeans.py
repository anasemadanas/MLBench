"""Native scikit-learn Bisecting K-Means adapter."""
import inspect

from sklearn.cluster import BisectingKMeans


ALGORITHM = {
    "id": "bisecting_kmeans",
    "name": "Bisecting K-Means",
    "description": "Divisive K-Means clustering that repeatedly splits existing clusters.",
    "learning_paradigm": "unsupervised",
    "task_type": "clustering",
    "built_in": True,
    "default_parameters": {
        "n_clusters": 8,
        "init": "random",
        "n_init": 1,
        "random_state": None,
        "max_iter": 300,
        "tol": 0.0001,
        "algorithm": "lloyd",
        "bisecting_strategy": "biggest_inertia",
    },
    "parameter_schema": {
        "n_clusters": {"type": "integer", "minimum": 1, "maximum": "samples"},
        "init": {"type": "string", "options": ["random", "k-means++"]},
        "n_init": {"type": "integer", "minimum": 1, "maximum": 100},
        "random_state": {"type": "integer", "minimum": 0, "nullable": True},
        "max_iter": {"type": "integer", "minimum": 1, "maximum": 2000},
        "tol": {"type": "number", "minimum": 0, "exclusive_minimum": True},
        "algorithm": {"type": "string", "options": ["lloyd"]},
        "bisecting_strategy": {
            "type": "string", "options": ["biggest_inertia", "largest_cluster"],
        },
    },
}


def create_estimator(parameters=None):
    supplied = dict(parameters or {})
    if isinstance(supplied.get("n_clusters"), bool):
        raise ValueError("n_clusters must be a positive integer.")
    if isinstance(supplied.get("n_init"), bool):
        raise ValueError("n_init must be a positive integer.")
    accepted = inspect.signature(BisectingKMeans.__init__).parameters
    return BisectingKMeans(**{key: value for key, value in supplied.items() if key in accepted})
