"""Native scikit-learn Spectral Clustering estimator adapter."""
import inspect
from sklearn.cluster import SpectralClustering

ALGORITHM = {
    "id": "spectral_clustering",
    "name": "Spectral Clustering",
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
    if isinstance(supplied.get("eigen_tol"), str) and supplied["eigen_tol"] != "auto":
        supplied["eigen_tol"] = float(supplied["eigen_tol"])
    accepted = inspect.signature(SpectralClustering.__init__).parameters
    return SpectralClustering(**{key: value for key, value in supplied.items() if key in accepted})
