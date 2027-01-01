"""Native scikit-learn GaussianRandomProjection adapter."""

from sklearn.random_projection import GaussianRandomProjection


ALGORITHM = {
    "id": "gaussian_random_projection",
    "name": "Gaussian Random Projection",
    "description": "Native dense random projection with the Johnson–Lindenstrauss auto component option.",
    "learning_paradigm": "unsupervised",
    "task_type": "dimensionality_reduction",
    "built_in": True,
    "default_parameters": {"n_components": "auto", "eps": 0.1, "compute_inverse_components": False},
    "parameter_schema": {
        "n_components": {"type": "integer_or_auto", "minimum": 1, "maximum": 10000},
        "eps": {"type": "number", "minimum": 0.0, "exclusive_minimum": True, "maximum": 1.0, "exclusive_maximum": True},
        "compute_inverse_components": {"type": "checkbox"},
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
}


def create_estimator(parameters=None):
    return GaussianRandomProjection(**dict(parameters or {}))
