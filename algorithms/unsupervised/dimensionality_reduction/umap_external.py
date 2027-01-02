"""Optional native UMAP dimensionality reduction."""

from core.dimensionality_reduction_adapters import create_umap_estimator


ALGORITHM = {
    "id": "umap",
    "name": "UMAP (umap-learn)",
    "description": "Learns a low-dimensional layout by optimizing a fuzzy neighborhood graph; supports out-of-sample transform.",
    "learning_paradigm": "unsupervised",
    "task_type": "dimensionality_reduction",
    "built_in": False,
    "optional_dependencies": ["umap-learn"],
    "default_parameters": {"n_components": 2, "n_neighbors": 15, "min_dist": 0.1, "metric": "euclidean", "init": "auto", "n_epochs": "auto"},
    "parameter_schema": {
        "n_components": {"type": "integer", "minimum": 1, "maximum": 16},
        "n_neighbors": {"type": "integer", "minimum": 2, "maximum": "samples"},
        "min_dist": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "metric": {"type": "string", "options": ["euclidean", "cosine", "manhattan", "correlation"]},
        "init": {"type": "string", "options": ["auto", "spectral", "random", "pca"]},
        "n_epochs": {"type": "integer_or_auto", "minimum": 10, "maximum": 500},
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
    "implementation_metadata": {
        "native_constructor_defaults": {"n_components": 2, "n_neighbors": 15, "min_dist": 0.1, "metric": "euclidean", "init": "auto", "n_epochs": None, "low_memory": True, "n_jobs": -1},
        "resource_overrides": {"low_memory": True, "n_jobs": 1, "compatibility_layout": True},
    },
}


def create_estimator(parameters=None):
    return create_umap_estimator(parameters)
