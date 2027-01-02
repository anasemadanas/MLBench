"""BANG grid clustering through PyClustering's CPU Python implementation."""
from core.pyclustering_adapters import PyClusteringBANG

ALGORITHM = {
    "id": "pyclustering_bang", "name": "BANG (PyClustering)",
    "description": "Native grid-based BANG clustering with a bounded number of levels.",
    "learning_paradigm": "unsupervised", "task_type": "clustering", "built_in": False,
    "optional_dependencies": ["pyclustering"],
    "default_parameters": {"levels": 4},
    "parameter_schema": {"levels": {"type": "integer", "minimum": 1, "maximum": 12}},
    "implementation_metadata": {"native_constructor_defaults": {"ccore": False}},
}


def create_estimator(parameters=None):
    values = dict(parameters or {})
    return PyClusteringBANG(levels=values.get("levels", 4))
