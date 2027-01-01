"""Native scikit-learn Mean Shift estimator adapter."""
import inspect
from sklearn.cluster import MeanShift

ALGORITHM = {
    "id": "mean_shift",
    "name": "Mean Shift",
    "description": "Native scikit-learn clustering estimator.",
    "learning_paradigm": "unsupervised",
    "task_type": "clustering",
    "built_in": True,
    "default_parameters": {},
    "parameter_schema": {

    },
}


def create_estimator(parameters=None):
    supplied = dict(parameters or {})
    if supplied.get("bandwidth") == "auto":
        supplied["bandwidth"] = None
    elif isinstance(supplied.get("bandwidth"), str):
        supplied["bandwidth"] = float(supplied["bandwidth"])
    accepted = inspect.signature(MeanShift.__init__).parameters
    return MeanShift(**{key: value for key, value in supplied.items() if key in accepted})
