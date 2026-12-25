from sklearn.cluster import KMeans

ALGORITHM = {
    "id": "kmeans",
    "name": "K-Means",
    "description": "Partition-based clustering.",
    "learning_paradigm": "unsupervised",
    "task_type": "clustering",
    "built_in": True,
    "default_parameters": {"n_clusters": 3},
    "parameter_schema": {
        "n_clusters": {"type": "integer", "minimum": 1, "maximum": "samples"},
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
}


def create_estimator(parameters=None):
    parameters = dict(parameters or {})
    return KMeans(n_clusters=int(parameters.get("n_clusters", 3)),
                  random_state=int(parameters.get("random_state", 42)),
                  n_init=10)
