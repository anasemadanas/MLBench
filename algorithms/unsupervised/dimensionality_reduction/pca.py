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
    n_components = parameters.get("n_components", 2)
    return PCA(n_components=int(n_components))
