"""Optional native PaCMAP manifold representation."""

from core.dimensionality_reduction_adapters import create_pacmap_estimator


ALGORITHM = {
    "id": "pacmap",
    "name": "PaCMAP",
    "description": "Balances near-, mid-near-, and further-point relationships to preserve local and global structure.",
    "learning_paradigm": "unsupervised",
    "task_type": "dimensionality_reduction",
    "built_in": False,
    "optional_dependencies": ["PaCMAP"],
    "default_parameters": {"n_components": 2, "n_neighbors": 10, "MN_ratio": 0.5, "FP_ratio": 2.0, "lr": 1.0, "apply_pca": True},
    "parameter_schema": {
        "n_components": {"type": "integer", "minimum": 1, "maximum": 16},
        "n_neighbors": {"type": "integer", "minimum": 2, "maximum": "samples"},
        "MN_ratio": {"type": "number", "minimum": 0.0, "maximum": 10.0},
        "FP_ratio": {"type": "number", "minimum": 0.0, "maximum": 20.0},
        "lr": {"type": "number", "minimum": 0.001, "maximum": 10.0},
        "apply_pca": {"type": "checkbox"},
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
    "implementation_metadata": {
        "native_constructor_defaults": {"n_components": 2, "n_neighbors": 10, "MN_ratio": 0.5, "FP_ratio": 2.0, "lr": 1.0, "apply_pca": True, "num_iters": [100, 100, 250], "knn_backend": "faiss"},
        "resource_overrides": {"knn_backend": "faiss", "num_iters": [100, 100, 250]},
        "transform_support": "native PaCMAP estimator transform",
    },
}


def create_estimator(parameters=None):
    return create_pacmap_estimator(parameters)
