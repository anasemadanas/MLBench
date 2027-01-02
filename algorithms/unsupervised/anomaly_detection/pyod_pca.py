"""Native PCA reconstruction-error anomaly detector from PyOD."""
from core.pyod_adapters import create_pyod_estimator

ALGORITHM = {
    "id": "pyod_pca", "name": "PCA Outlier Detector (PyOD)",
    "description": "PCA reconstruction errors are used as a linear subspace anomaly score.",
    "learning_paradigm": "unsupervised", "task_type": "anomaly_detection", "built_in": False,
    "optional_dependencies": ["pyod"],
    "default_parameters": {"weighted": True, "standardization": True, "contamination": 0.1},
    "parameter_schema": {
        "weighted": {"type": "checkbox"}, "standardization": {"type": "checkbox"},
        "contamination": {"type": "number", "minimum": 0.0, "exclusive_minimum": True, "maximum": 0.5},
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
    "implementation_metadata": {"native_constructor_defaults": {"n_components": None, "weighted": True, "standardization": True, "contamination": 0.1}},
}

def create_estimator(parameters=None):
    return create_pyod_estimator("pca", parameters)
