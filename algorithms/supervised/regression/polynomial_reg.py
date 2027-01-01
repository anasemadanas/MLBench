"""Polynomial regression built from native scikit-learn transformers and linear regression."""
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

ALGORITHM = {
    "id": "polynomial_reg",
    "name": "Polynomial Regression",
    "description": "PolynomialFeatures followed by ordinary least squares.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "built_in": True,
    "default_parameters": {"degree": 2, "include_bias": False, "interaction_only": False},
    "parameter_schema": {
        "degree": {"type": "integer", "minimum": 2, "maximum": 5},
        "include_bias": {"type": "checkbox"},
        "interaction_only": {"type": "checkbox"},
    },
}


def create_model(degree=2, include_bias=False, interaction_only=False, fit_intercept=True, positive=False):
    return Pipeline([
        ("polynomial", PolynomialFeatures(
            degree=degree,
            include_bias=include_bias,
            interaction_only=interaction_only,
        )),
        ("regression", LinearRegression(fit_intercept=fit_intercept, positive=positive)),
    ]), False
