"""Native scikit-learn Mini-Batch K-Means estimator adapter."""
import inspect
from sklearn.cluster import MiniBatchKMeans

ALGORITHM = {
    "id": "minibatch_kmeans",
    "name": "Mini-Batch K-Means",
    "description": "Native scikit-learn clustering estimator.",
    "learning_paradigm": "unsupervised",
    "task_type": "clustering",
    "built_in": True,
    "default_parameters": {'n_clusters': 8, 'random_state': 42},
    "parameter_schema": {
        'n_clusters': {"type": 'integer'},
        'random_state': {"type": 'integer'},
    },
}


def create_estimator(parameters=None):
    supplied = dict(parameters or {})
    if isinstance(supplied.get("n_init"), str) and supplied["n_init"].isdigit():
        supplied["n_init"] = int(supplied["n_init"])
    accepted = inspect.signature(MiniBatchKMeans.__init__).parameters
    return MiniBatchKMeans(**{key: value for key, value in supplied.items() if key in accepted})
