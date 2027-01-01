"""Native scikit-learn ARDRegression adapter."""

from sklearn.linear_model import ARDRegression


ALGORITHM = {
    "id": "ard_regression",
    "name": "ARD Regression",
    "description": "Native automatic relevance determination linear regression with Bayesian coefficient precisions.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "built_in": True,
    "default_parameters": {
        "max_iter": 300, "tol": 0.001, "alpha_1": 1e-6, "alpha_2": 1e-6,
        "lambda_1": 1e-6, "lambda_2": 1e-6, "compute_score": False,
        "threshold_lambda": 10000.0, "fit_intercept": True, "copy_X": True,
    },
    "parameter_schema": {
        "max_iter": {"type": "integer", "minimum": 1, "maximum": 10000},
        "tol": {"type": "number", "minimum": 0.0, "exclusive_minimum": True},
        "alpha_1": {"type": "number", "minimum": 0.0}, "alpha_2": {"type": "number", "minimum": 0.0},
        "lambda_1": {"type": "number", "minimum": 0.0}, "lambda_2": {"type": "number", "minimum": 0.0},
        "compute_score": {"type": "checkbox"},
        "threshold_lambda": {"type": "number", "minimum": 0.0, "exclusive_minimum": True},
        "fit_intercept": {"type": "checkbox"}, "copy_X": {"type": "checkbox"},
    },
}


def create_model(**parameters):
    return ARDRegression(**parameters), True
