"""Native cluster-based local outlier detector from PyOD."""
from core.pyod_adapters import create_pyod_estimator

ALGORITHM = {
    "id": "pyod_cblof", "name": "CBLOF (PyOD)",
    "description": "Cluster-based local outlier scoring separates large and small clusters before assigning distances.",
    "learning_paradigm": "unsupervised", "task_type": "anomaly_detection", "built_in": False,
    "optional_dependencies": ["pyod"],
    "default_parameters": {"n_clusters": 8, "alpha": 0.9, "beta": 5, "use_weights": False, "contamination": 0.1},
    "parameter_schema": {
        "n_clusters": {"type": "integer", "minimum": 2, "maximum": "samples"},
        "alpha": {"type": "number", "minimum": 0.5, "maximum": 1.0},
        "beta": {"type": "number", "minimum": 1.0},
        "use_weights": {"type": "checkbox"},
        "contamination": {"type": "number", "minimum": 0.0, "exclusive_minimum": True, "maximum": 0.5},
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
    "implementation_metadata": {"native_constructor_defaults": {"n_clusters": 8, "alpha": 0.9, "beta": 5, "use_weights": False, "contamination": 0.1, "n_jobs": 1}, "resource_overrides": {"n_jobs": 1}},
}

def create_estimator(parameters=None):
    return create_pyod_estimator("cblof", parameters)
