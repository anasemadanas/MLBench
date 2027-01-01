"""Native scikit-learn Linear Discriminant Analysis estimator adapter."""
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from core.execution.ensemble_components import create_covariance_estimator

ALGORITHM = {
    "id": "lda",
    "name": "Linear Discriminant Analysis",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "built_in": True,
    "default_parameters": {},
    "parameter_schema": {

    },
}


def create_model(**parameters):
    parameters = dict(parameters)
    covariance = parameters.pop("covariance_estimator", "none")
    if covariance != "none":
        if parameters.get("solver", "svd") not in {"lsqr", "eigen"}:
            raise ValueError("LDA covariance estimators require solver='lsqr' or 'eigen'.")
        if parameters.get("shrinkage") not in (None, 0, 0.0):
            raise ValueError("LDA covariance_estimator cannot be combined with nonzero shrinkage.")
    parameters["covariance_estimator"] = create_covariance_estimator(covariance)
    return LinearDiscriminantAnalysis(**parameters), True
