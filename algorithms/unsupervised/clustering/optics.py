"""Native scikit-learn OPTICS estimator adapter."""
import inspect
from sklearn.cluster import OPTICS

ALGORITHM = {
    "id": "optics",
    "name": "OPTICS",
    "description": "Native scikit-learn clustering estimator.",
    "learning_paradigm": "unsupervised",
    "task_type": "clustering",
    "built_in": True,
    "default_parameters": {'min_samples': 5},
    "parameter_schema": {
        'min_samples': {"type": 'integer'},
    },
}


def create_estimator(parameters=None):
    supplied = dict(parameters or {})
    if supplied.get("max_eps") == "auto":
        supplied["max_eps"] = float("inf")
    elif isinstance(supplied.get("max_eps"), str):
        supplied["max_eps"] = float(supplied["max_eps"])
    accepted = inspect.signature(OPTICS.__init__).parameters
    return OPTICS(**{key: value for key, value in supplied.items() if key in accepted})
