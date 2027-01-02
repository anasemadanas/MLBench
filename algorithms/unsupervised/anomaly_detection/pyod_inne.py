"""Native isolation-based nearest-neighbor ensemble detector from PyOD."""
from core.pyod_adapters import create_pyod_estimator

ALGORITHM = {
    "id": "pyod_inne", "name": "INNE (PyOD)",
    "description": "Isolation-based nearest-neighbor ensembles score observations against random reference subsets.",
    "learning_paradigm": "unsupervised", "task_type": "anomaly_detection", "built_in": False,
    "optional_dependencies": ["pyod"],
    "default_parameters": {"n_estimators": 200, "max_samples": "auto", "contamination": 0.1},
    "parameter_schema": {
        "n_estimators": {"type": "integer", "minimum": 1, "maximum": 1000},
        "max_samples": {"type": "integer_or_auto", "minimum": 2, "maximum": "samples"},
        "contamination": {"type": "number", "minimum": 0.0, "exclusive_minimum": True, "maximum": 0.5},
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
    "implementation_metadata": {"native_constructor_defaults": {"n_estimators": 200, "max_samples": "auto", "contamination": 0.1}},
}

def create_estimator(parameters=None):
    return create_pyod_estimator("inne", parameters)
