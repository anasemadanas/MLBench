"""Native nearest-neighbor outlier scoring from PyOD."""
from core.pyod_adapters import create_pyod_estimator

ALGORITHM = {
    "id": "pyod_knn", "name": "KNN Outlier Detector (PyOD)",
    "description": "Nearest-neighbor distances provide a proximity-based outlier score.",
    "learning_paradigm": "unsupervised", "task_type": "anomaly_detection", "built_in": False,
    "optional_dependencies": ["pyod"],
    "default_parameters": {"n_neighbors": 5, "method": "largest", "metric": "minkowski", "p": 2, "contamination": 0.1},
    "parameter_schema": {
        "n_neighbors": {"type": "integer", "minimum": 2, "maximum": "samples"},
        "method": {"type": "string", "options": ["largest", "mean", "median"]},
        "metric": {"type": "string", "options": ["minkowski", "euclidean", "manhattan", "chebyshev"]},
        "p": {"type": "number", "minimum": 0.0, "exclusive_minimum": True},
        "contamination": {"type": "number", "minimum": 0.0, "exclusive_minimum": True, "maximum": 0.5},
    },
    "implementation_metadata": {"native_constructor_defaults": {"n_neighbors": 5, "method": "largest", "metric": "minkowski", "p": 2, "n_jobs": 1}, "resource_overrides": {"n_jobs": 1}},
}

def create_estimator(parameters=None):
    return create_pyod_estimator("knn", parameters)
