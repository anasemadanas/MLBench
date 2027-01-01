"""Native scikit-learn SparseRandomProjection adapter."""

from sklearn.random_projection import SparseRandomProjection


ALGORITHM = {
    "id": "sparse_random_projection",
    "name": "Sparse Random Projection",
    "description": "Native sparse Johnson–Lindenstrauss projection; density='auto' follows the installed estimator's rule.",
    "learning_paradigm": "unsupervised",
    "task_type": "dimensionality_reduction",
    "built_in": True,
    "default_parameters": {
        "n_components": "auto", "density": "auto", "eps": 0.1,
        "dense_output": False, "compute_inverse_components": False,
    },
    "parameter_schema": {
        "n_components": {"type": "integer_or_auto", "minimum": 1, "maximum": 10000},
        "density": {"type": "json"},
        "eps": {"type": "number", "minimum": 0.0, "exclusive_minimum": True, "maximum": 1.0, "exclusive_maximum": True},
        "dense_output": {"type": "checkbox"}, "compute_inverse_components": {"type": "checkbox"},
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
}


def create_estimator(parameters=None):
    params = dict(parameters or {})
    density = params.get("density", "auto")
    if density != "auto" and (isinstance(density, bool) or not isinstance(density, (int, float)) or not 0 < density <= 1):
        raise ValueError("Sparse Random Projection density must be 'auto' or a number in (0, 1].")
    return SparseRandomProjection(**params)
