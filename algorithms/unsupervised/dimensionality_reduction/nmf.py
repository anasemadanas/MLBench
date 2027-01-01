"""Native scikit-learn Non-negative Matrix Factorization estimator adapter."""
import inspect
from sklearn.decomposition import NMF

ALGORITHM = {
    "id": "nmf",
    "name": "Non-negative Matrix Factorization",
    "description": "Native scikit-learn dimensionality reduction estimator.",
    "learning_paradigm": "unsupervised",
    "task_type": "dimensionality_reduction",
    "preprocessing_mode": "nonnegative",
    "built_in": True,
    "default_parameters": {'n_components': 2, 'random_state': 42},
    "parameter_schema": {
        'n_components': {"type": 'integer'},
        'random_state': {"type": 'integer'},
    },
}


def create_estimator(parameters=None):
    supplied = dict(parameters or {})
    accepted = inspect.signature(NMF.__init__).parameters
    return NMF(**{key: value for key, value in supplied.items() if key in accepted})
