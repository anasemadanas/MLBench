"""Native scikit-learn Isomap adapter."""

from sklearn.manifold import Isomap


ALGORITHM = {
    "id": "isomap",
    "name": "Isomap",
    "description": "Native geodesic manifold embedding; neighborhood graph and shortest-path costs depend quadratically on rows.",
    "learning_paradigm": "unsupervised",
    "task_type": "dimensionality_reduction",
    "built_in": True,
    "default_parameters": {
        "n_neighbors": 5, "n_components": 2, "eigen_solver": "auto", "tol": 0.0,
        "max_iter": None, "path_method": "auto", "neighbors_algorithm": "auto",
        "metric": "minkowski", "p": 2.0,
    },
    "parameter_schema": {
        "n_neighbors": {"type": "integer", "minimum": 2, "maximum": "samples"},
        "n_components": {"type": "integer", "minimum": 1, "maximum": "features"},
        "eigen_solver": {"type": "string", "options": ["auto", "arpack", "dense"]},
        "tol": {"type": "number", "minimum": 0.0},
        "max_iter": {"type": "integer", "minimum": 1, "maximum": 10000, "nullable": True},
        "path_method": {"type": "string", "options": ["auto", "D", "FW"]},
        "neighbors_algorithm": {"type": "string", "options": ["auto", "ball_tree", "kd_tree", "brute"]},
        "metric": {"type": "string", "options": ["minkowski", "euclidean", "manhattan", "cityblock", "chebyshev", "cosine"]},
        "p": {"type": "number", "minimum": 1.0},
    },
}


def create_estimator(parameters=None):
    params = dict(parameters or {})
    # Isomap has no random_state constructor argument; discovery supplies the
    # shared seed field for reproducible estimators that support it.
    params.pop("random_state", None)
    if params.get("path_method") == "D": params["path_method"] = "D"
    elif params.get("path_method") == "FW": params["path_method"] = "FW"
    return Isomap(**params)
