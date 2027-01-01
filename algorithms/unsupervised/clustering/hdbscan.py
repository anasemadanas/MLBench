"""Native scikit-learn HDBSCAN estimator adapter."""
import inspect
from sklearn.cluster import HDBSCAN

ALGORITHM = {
    "id": "hdbscan",
    "name": "HDBSCAN",
    "description": "Native scikit-learn clustering estimator.",
    "learning_paradigm": "unsupervised",
    "task_type": "clustering",
    "built_in": True,
    "default_parameters": {'min_cluster_size': 5},
    "parameter_schema": {
        'min_cluster_size': {"type": 'integer'},
    },
}


def create_estimator(parameters=None):
    supplied = dict(parameters or {})
    accepted = inspect.signature(HDBSCAN.__init__).parameters
    return HDBSCAN(**{key: value for key, value in supplied.items() if key in accepted})
