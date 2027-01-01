"""Native StackingRegressor with fold-local preprocessing for each base learner."""
from sklearn.ensemble import StackingRegressor
from sklearn.pipeline import Pipeline

from core.common.preprocessing import make_preprocessor
from core.execution.ensemble_components import create_ensemble_component

ALGORITHM = {
    "id": "stacking_reg",
    "name": "Stacking Regressor",
    "description": "Stacked Ridge, Extra Trees, and KNN with fold-local base preprocessing.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "preprocessing_mode": "stacking",
    "built_in": True,
    "default_parameters": {"cv": 5, "passthrough": False, "n_estimators": 100, "n_neighbors": 5},
    "parameter_schema": {
        "cv": {"type": "integer", "minimum": 2, "maximum": "training_samples"},
        "passthrough": {"type": "checkbox"},
        "n_estimators": {"type": "integer", "minimum": 1},
        "n_neighbors": {"type": "integer", "minimum": 1, "maximum": "training_samples"},
    },
}


def create_model_with_context(parameters, numeric, categorical, preprocessing_options=None):
    params = dict(parameters)
    estimators = []
    for name in params.get("base_estimators", ["ridge_regression", "extra_trees_reg", "knn_reg"]):
        estimator = create_ensemble_component(
            "regression", name, n_estimators=params.get("n_estimators", 100),
            n_neighbors=params.get("n_neighbors", 5),
        )
        estimators.append((name, Pipeline([
            ("preprocessor", make_preprocessor(numeric, categorical, scale=True, options=preprocessing_options)),
            ("estimator", estimator),
        ])))
    return StackingRegressor(
        estimators=estimators,
        final_estimator=create_ensemble_component(
            "regression", params.get("final_estimator", "ridge_regression"), final=True,
        ),
        cv=params["cv"],
        passthrough=params["passthrough"],
        n_jobs=1,
    ), False
