"""Native histogram-based outlier detector from PyOD."""
from core.pyod_adapters import create_pyod_estimator

ALGORITHM = {
    "id": "pyod_hbos", "name": "HBOS (PyOD)",
    "description": "Histogram-based outlier scoring under a feature-independence approximation.",
    "learning_paradigm": "unsupervised", "task_type": "anomaly_detection", "built_in": False,
    "optional_dependencies": ["pyod"],
    "default_parameters": {"n_bins": 10, "alpha": 0.1, "tol": 0.5, "contamination": 0.1},
    "parameter_schema": {
        "n_bins": {"type": "integer_or_auto", "minimum": 2, "maximum": 1000},
        "alpha": {"type": "number", "minimum": 0.0, "exclusive_minimum": True, "maximum": 1.0},
        "tol": {"type": "number", "minimum": 0.0, "exclusive_minimum": True, "maximum": 1.0},
        "contamination": {"type": "number", "minimum": 0.0, "exclusive_minimum": True, "maximum": 0.5},
    },
    "implementation_metadata": {"native_constructor_defaults": {"n_bins": 10, "alpha": 0.1, "tol": 0.5, "contamination": 0.1}},
}

def create_estimator(parameters=None):
    return create_pyod_estimator("hbos", parameters)
