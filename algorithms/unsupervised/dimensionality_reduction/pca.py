import inspect
from sklearn.decomposition import PCA

ALGORITHM = {
    "id": "pca",
    "name": "PCA",
    "description": "Principal component analysis.",
    "learning_paradigm": "unsupervised",
    "task_type": "dimensionality_reduction",
    "built_in": True,
    "default_parameters": {"n_components": 2},
    "parameter_schema": {
        "n_components": {"type": "integer", "minimum": 1, "maximum": "features"},
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
}


def create_estimator(parameters=None):
    parameters = dict(parameters or {})
    parameters["n_components"] = int(parameters.get("n_components", 2))
    if isinstance(parameters.get("iterated_power"), str) and parameters["iterated_power"].isdigit():
        parameters["iterated_power"] = int(parameters["iterated_power"])
    accepted = inspect.signature(PCA.__init__).parameters
    return PCA(**{key: value for key, value in parameters.items() if key in accepted})
