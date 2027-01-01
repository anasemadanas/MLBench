"""Native scikit-learn Fast ICA estimator adapter."""
import inspect
from sklearn.decomposition import FastICA

ALGORITHM = {
    "id": "fast_ica",
    "name": "Fast ICA",
    "description": "Native scikit-learn dimensionality reduction estimator.",
    "learning_paradigm": "unsupervised",
    "task_type": "dimensionality_reduction",
    "built_in": True,
    "default_parameters": {'n_components': 2, 'random_state': 42},
    "parameter_schema": {
        'n_components': {"type": 'integer'},
        'random_state': {"type": 'integer'},
    },
}


def create_estimator(parameters=None):
    supplied = dict(parameters or {})
    if supplied.get("whiten") == "False":
        supplied["whiten"] = False
    accepted = inspect.signature(FastICA.__init__).parameters
    return FastICA(**{key: value for key, value in supplied.items() if key in accepted})
