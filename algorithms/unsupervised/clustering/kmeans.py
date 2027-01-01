import inspect
from sklearn.cluster import KMeans

ALGORITHM = {
    "id": "kmeans",
    "name": "K-Means",
    "description": "Partition-based clustering.",
    "learning_paradigm": "unsupervised",
    "task_type": "clustering",
    "built_in": True,
    "default_parameters": {"n_clusters": 8},
    "parameter_schema": {
        "n_clusters": {"type": "integer", "minimum": 1, "maximum": "samples"},
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
}


def create_estimator(parameters=None):
    parameters = dict(parameters or {})
    parameters["n_clusters"] = int(parameters.get("n_clusters", 8))
    parameters.setdefault("n_init", "auto")
    if isinstance(parameters.get("n_init"), str) and parameters["n_init"].isdigit():
        parameters["n_init"] = int(parameters["n_init"])
    accepted = inspect.signature(KMeans.__init__).parameters
    return KMeans(**{key: value for key, value in parameters.items() if key in accepted})
