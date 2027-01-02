"""ROCK through PyClustering's CPU Python implementation."""
from core.pyclustering_adapters import PyClusteringROCK

ALGORITHM = {
    "id": "pyclustering_rock", "name": "ROCK (PyClustering)",
    "description": "Native ROCK clustering using epsilon-neighborhood links.",
    "learning_paradigm": "unsupervised", "task_type": "clustering", "built_in": False,
    "optional_dependencies": ["pyclustering"],
    "default_parameters": {"n_clusters": 3, "eps": 0.5, "threshold": 0.5},
    "parameter_schema": {
        "n_clusters": {"type": "integer", "minimum": 2, "maximum": "samples"},
        "eps": {"type": "number", "minimum": 0.0, "exclusive_minimum": True, "maximum": 1000000.0},
        "threshold": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    },
    "implementation_metadata": {"native_constructor_defaults": {
        "threshold": 0.5, "ccore": True,
    }, "resource_overrides": {"ccore": False}},
}


def create_estimator(parameters=None):
    values = dict(parameters or {})
    return PyClusteringROCK(
        n_clusters=values.get("n_clusters", 3), eps=values.get("eps", 0.5),
        threshold=values.get("threshold", 0.5),
    )
