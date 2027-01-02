"""Fast native angle-based outlier detector from PyOD."""
from core.pyod_adapters import create_pyod_estimator

ALGORITHM = {
    "id": "pyod_abod", "name": "ABOD (PyOD, fast)",
    "description": "Fast angle-based outlier detection approximates weighted cosine variance over nearby observations.",
    "learning_paradigm": "unsupervised", "task_type": "anomaly_detection", "built_in": False,
    "optional_dependencies": ["pyod"],
    "default_parameters": {"n_neighbors": 5, "metric": "minkowski", "p": 2, "contamination": 0.1},
    "parameter_schema": {
        "n_neighbors": {"type": "integer", "minimum": 2, "maximum": "samples"},
        "metric": {"type": "string", "options": ["minkowski", "euclidean", "manhattan", "chebyshev"]},
        "p": {"type": "number", "minimum": 0.0, "exclusive_minimum": True},
        "contamination": {"type": "number", "minimum": 0.0, "exclusive_minimum": True, "maximum": 0.5},
    },
    "implementation_metadata": {"native_constructor_defaults": {"method": "fast", "n_neighbors": 5, "metric": "minkowski", "p": 2, "n_jobs": 1}, "resource_overrides": {"method": "fast", "n_jobs": 1}},
}

def create_estimator(parameters=None):
    return create_pyod_estimator("abod", parameters)
