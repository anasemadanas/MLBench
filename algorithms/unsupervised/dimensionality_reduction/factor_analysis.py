"""Native scikit-learn FactorAnalysis adapter."""

from sklearn.decomposition import FactorAnalysis


ALGORITHM = {
    "id": "factor_analysis",
    "name": "Factor Analysis",
    "description": "Native Gaussian latent-factor model with feature-specific noise variances.",
    "learning_paradigm": "unsupervised",
    "task_type": "dimensionality_reduction",
    "built_in": True,
    "default_parameters": {
        "n_components": None, "tol": 0.01, "copy": True, "max_iter": 1000,
        "svd_method": "randomized", "iterated_power": 3, "rotation": "none",
    },
    "parameter_schema": {
        "n_components": {"type": "integer", "minimum": 1, "maximum": "features", "nullable": True},
        "tol": {"type": "number", "minimum": 0.0, "exclusive_minimum": True},
        "copy": {"type": "checkbox"}, "max_iter": {"type": "integer", "minimum": 1, "maximum": 10000},
        "svd_method": {"type": "string", "options": ["lapack", "randomized"]},
        "iterated_power": {"type": "integer", "minimum": 1, "maximum": 20},
        "rotation": {"type": "string", "options": ["none", "varimax", "promax"]},
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
}


def create_estimator(parameters=None):
    params = dict(parameters or {})
    params["rotation"] = None if params.get("rotation", "none") == "none" else params["rotation"]
    return FactorAnalysis(**params)
