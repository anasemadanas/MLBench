"""Native scikit-learn BIRCH estimator adapter."""
import inspect
from sklearn.cluster import Birch

ALGORITHM = {
    "id": "birch",
    "name": "BIRCH",
    "description": "Native scikit-learn clustering estimator.",
    "learning_paradigm": "unsupervised",
    "task_type": "clustering",
    "built_in": True,
    "default_parameters": {'n_clusters': 3},
    "parameter_schema": {
        'n_clusters': {"type": 'integer'},
    },
}


def create_estimator(parameters=None):
    supplied = dict(parameters or {})
    accepted = inspect.signature(Birch.__init__).parameters
    return Birch(**{key: value for key, value in supplied.items() if key in accepted})
