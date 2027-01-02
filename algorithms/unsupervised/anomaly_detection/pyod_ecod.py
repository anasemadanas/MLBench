"""Native empirical-CDF outlier detector from PyOD."""
from core.pyod_adapters import create_pyod_estimator

ALGORITHM = {
    "id": "pyod_ecod", "name": "ECOD (PyOD)",
    "description": "Empirical cumulative-distribution outlier detection with per-feature tail evidence.",
    "learning_paradigm": "unsupervised", "task_type": "anomaly_detection", "built_in": False,
    "optional_dependencies": ["pyod"],
    "default_parameters": {"contamination": 0.1},
    "parameter_schema": {"contamination": {"type": "number", "minimum": 0.0, "exclusive_minimum": True, "maximum": 0.5}},
    "implementation_metadata": {"native_constructor_defaults": {"contamination": 0.1, "n_jobs": 1}, "resource_overrides": {"n_jobs": 1}},
}

def create_estimator(parameters=None):
    return create_pyod_estimator("ecod", parameters)
