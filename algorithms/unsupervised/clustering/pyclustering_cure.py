"""CURE through PyClustering's CPU Python implementation."""
from core.pyclustering_adapters import PyClusteringCURE

ALGORITHM = {
    "id": "pyclustering_cure", "name": "CURE (PyClustering)",
    "description": "Native CURE clustering with representative points and compression.",
    "learning_paradigm": "unsupervised", "task_type": "clustering", "built_in": False,
    "optional_dependencies": ["pyclustering"],
    "default_parameters": {"n_clusters": 3, "n_represent_points": 5, "compression": 0.5},
    "parameter_schema": {
        "n_clusters": {"type": "integer", "minimum": 2, "maximum": "samples"},
        "n_represent_points": {"type": "integer", "minimum": 1, "maximum": 20},
        "compression": {"type": "number", "minimum": 0.0, "exclusive_minimum": True, "maximum": 1.0},
    },
    "implementation_metadata": {"native_constructor_defaults": {
        "number_represent_points": 5, "compression": 0.5, "ccore": True,
    }, "resource_overrides": {"ccore": False}},
}


def create_estimator(parameters=None):
    values = dict(parameters or {})
    return PyClusteringCURE(
        n_clusters=values.get("n_clusters", 3),
        n_represent_points=values.get("n_represent_points", 5),
        compression=values.get("compression", 0.5),
    )
