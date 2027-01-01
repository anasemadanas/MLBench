import inspect
from sklearn.cluster import DBSCAN

ALGORITHM = {
    "id": "dbscan",
    "name": "DBSCAN",
    "description": "Density-based clustering.",
    "learning_paradigm": "unsupervised",
    "task_type": "clustering",
    "built_in": True,
    "default_parameters": {"eps": 0.5, "min_samples": 5},
    "parameter_schema": {
        "eps": {"type": "number", "minimum": 0, "exclusive_minimum": True},
        "min_samples": {"type": "integer", "minimum": 1},
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
}


def create_estimator(parameters=None):
    parameters = dict(parameters or {})
    parameters["eps"] = float(parameters.get("eps", 0.5))
    parameters["min_samples"] = int(parameters.get("min_samples", 5))
    accepted = inspect.signature(DBSCAN.__init__).parameters
    return DBSCAN(**{key: value for key, value in parameters.items() if key in accepted})
