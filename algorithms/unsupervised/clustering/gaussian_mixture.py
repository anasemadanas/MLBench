"""Native scikit-learn Gaussian Mixture estimator adapter."""
import inspect
from sklearn.mixture import GaussianMixture

ALGORITHM = {
    "id": "gaussian_mixture",
    "name": "Gaussian Mixture",
    "description": "Native scikit-learn clustering estimator.",
    "learning_paradigm": "unsupervised",
    "task_type": "clustering",
    "built_in": True,
    "default_parameters": {'n_components': 1, 'random_state': 42},
    "parameter_schema": {
        'n_components': {"type": 'integer'},
        'random_state': {"type": 'integer'},
    },
}


def create_estimator(parameters=None):
    supplied = dict(parameters or {})
    accepted = inspect.signature(GaussianMixture.__init__).parameters
    return GaussianMixture(**{key: value for key, value in supplied.items() if key in accepted})
