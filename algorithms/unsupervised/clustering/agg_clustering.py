import inspect
from sklearn.cluster import AgglomerativeClustering

ALGORITHM = {
    "id": "agglomerative",
    "name": "Agglomerative Clustering",
    "description": "Hierarchical agglomerative clustering.",
    "learning_paradigm": "unsupervised",
    "task_type": "clustering",
    "built_in": True,
    "default_parameters": {"n_clusters": 2},
    "parameter_schema": {
        "n_clusters": {"type": "integer", "minimum": 1, "maximum": "samples"},
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
}


def create_estimator(parameters=None):
    parameters = dict(parameters or {})
    accepted = inspect.signature(AgglomerativeClustering.__init__).parameters
    parameters["n_clusters"] = int(parameters.get("n_clusters", 2))
    return AgglomerativeClustering(**{key: value for key, value in parameters.items() if key in accepted})
