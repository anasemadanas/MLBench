"""Native scikit-learn Bayesian Gaussian Mixture estimator adapter."""
import inspect
from sklearn.mixture import BayesianGaussianMixture

ALGORITHM = {
    "id": "bayesian_gaussian_mixture",
    "name": "Bayesian Gaussian Mixture",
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
    accepted = inspect.signature(BayesianGaussianMixture.__init__).parameters
    return BayesianGaussianMixture(**{key: value for key, value in supplied.items() if key in accepted})
