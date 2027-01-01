"""Native scikit-learn PLSRegression adapter."""

from sklearn.cross_decomposition import PLSRegression


ALGORITHM = {
    "id": "pls_regression",
    "name": "PLS Regression",
    "description": "Native Partial Least Squares regression; each training fold fits the supervised latent projection.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "built_in": True,
    "default_parameters": {"n_components": 2, "scale": True, "max_iter": 500, "tol": 1e-6, "copy": True},
    "parameter_schema": {
        "n_components": {"type": "integer", "minimum": 1, "maximum": "features"},
        "scale": {"type": "checkbox"},
        "max_iter": {"type": "integer", "minimum": 1, "maximum": 10000},
        "tol": {"type": "number", "minimum": 0.0, "exclusive_minimum": True},
        "copy": {"type": "checkbox"},
    },
}


def create_model(**parameters):
    return PLSRegression(**parameters), False
