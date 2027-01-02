"""Native lightweight online detector of anomalies from PyOD."""
from core.pyod_adapters import create_pyod_estimator

ALGORITHM = {
    "id": "pyod_loda", "name": "LODA (PyOD)",
    "description": "Random one-dimensional projections combine histogram outlier scores.",
    "learning_paradigm": "unsupervised", "task_type": "anomaly_detection", "built_in": False,
    "optional_dependencies": ["pyod"],
    "default_parameters": {"n_bins": 10, "n_random_cuts": 100, "contamination": 0.1},
    "parameter_schema": {
        "n_bins": {"type": "integer", "minimum": 2, "maximum": 1000},
        "n_random_cuts": {"type": "integer", "minimum": 1, "maximum": 1000},
        "contamination": {"type": "number", "minimum": 0.0, "exclusive_minimum": True, "maximum": 0.5},
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
    "implementation_metadata": {"native_constructor_defaults": {"n_bins": 10, "n_random_cuts": 100, "contamination": 0.1}},
}

def create_estimator(parameters=None):
    return create_pyod_estimator("loda", parameters)
