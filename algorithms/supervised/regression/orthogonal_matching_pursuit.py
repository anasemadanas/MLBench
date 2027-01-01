"""Native scikit-learn OrthogonalMatchingPursuit adapter."""

from sklearn.linear_model import OrthogonalMatchingPursuit


ALGORITHM = {
    "id": "orthogonal_matching_pursuit",
    "name": "Orthogonal Matching Pursuit",
    "description": "Native greedy sparse linear regression with a declared coefficient-count or residual stopping rule.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "built_in": True,
    "default_parameters": {"n_nonzero_coefs": None, "tol": None, "fit_intercept": True, "precompute": "auto"},
    "parameter_schema": {
        "n_nonzero_coefs": {"type": "integer", "minimum": 1, "maximum": "features", "nullable": True},
        "tol": {"type": "number", "minimum": 0.0, "nullable": True},
        "fit_intercept": {"type": "checkbox"},
        "precompute": {"type": "string", "options": ["auto", "true", "false"]},
    },
}


def create_model(**parameters):
    params = dict(parameters)
    if params.get("precompute") in {"true", "false"}:
        params["precompute"] = params["precompute"] == "true"
    return OrthogonalMatchingPursuit(**params), True
