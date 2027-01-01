"""Native StackingClassifier with fold-local preprocessing for each base learner."""
from sklearn.ensemble import StackingClassifier
from sklearn.pipeline import Pipeline

from core.common.preprocessing import make_preprocessor
from core.execution.ensemble_components import create_ensemble_component

ALGORITHM = {
    "id": "stacking_clf",
    "name": "Stacking Classifier",
    "description": "Stacked Logistic Regression, Extra Trees, and GaussianNB with fold-local base preprocessing.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "preprocessing_mode": "stacking",
    "built_in": True,
    "default_parameters": {"cv": 5, "passthrough": False, "n_estimators": 100, "stack_method": "auto"},
    "parameter_schema": {
        "cv": {"type": "integer", "minimum": 2, "maximum": "training_samples"},
        "passthrough": {"type": "checkbox"},
        "n_estimators": {"type": "integer", "minimum": 1},
        "stack_method": {"type": "string", "options": ["auto", "predict_proba", "decision_function", "predict"]},
    },
}


def create_model_with_context(parameters, numeric, categorical, preprocessing_options=None):
    params = dict(parameters)
    estimators = []
    for name in params.get("base_estimators", ["logistic_regression", "extra_trees_clf", "naive_bayes"]):
        estimator = create_ensemble_component(
            "classification", name, n_estimators=params.get("n_estimators", 100),
            n_neighbors=params.get("n_neighbors", 5),
        )
        estimators.append((name, Pipeline([
            ("preprocessor", make_preprocessor(numeric, categorical, scale=True, options=preprocessing_options)),
            ("estimator", estimator),
        ])))
    return StackingClassifier(
        estimators=estimators,
        final_estimator=create_ensemble_component(
            "classification", params.get("final_estimator", "logistic_regression"), final=True,
        ),
        cv=params["cv"],
        stack_method=params.get("stack_method", "auto"),
        passthrough=params["passthrough"],
        n_jobs=1,
    ), False
