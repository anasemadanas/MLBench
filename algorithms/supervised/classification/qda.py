"""Native scikit-learn Quadratic Discriminant Analysis estimator adapter."""
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from core.execution.ensemble_components import create_covariance_estimator

ALGORITHM = {
    "id": "qda",
    "name": "Quadratic Discriminant Analysis",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "built_in": True,
    "default_parameters": {'reg_param': 0.0, 'solver': 'svd', 'shrinkage': None},
    "parameter_schema": {
        'reg_param': {
            "type": "number", "minimum": 0.0, "maximum": 1.0,
            "help": "Regularizes each class covariance for either native QDA solver.",
        },
        'solver': {
            "type": "string", "options": ["svd", "eigen"],
            "help": "Use eigen with shrinkage to regularize rank-deficient covariance matrices.",
        },
        'shrinkage': {
            "type": "json", "requires": {"solver": ["eigen"]},
            "help": "For solver='eigen', use null, \"auto\", or a JSON number from 0 to 1.",
        },
    },
}


def create_model(**parameters):
    parameters = dict(parameters)
    solver = parameters.get("solver", "svd")
    shrinkage = parameters.get("shrinkage")
    covariance = parameters.pop("covariance_estimator", "none")
    if solver not in {"svd", "eigen"}:
        raise ValueError("QDA solver must be 'svd' or 'eigen'.")
    if shrinkage is not None:
        valid_auto = isinstance(shrinkage, str) and shrinkage == "auto"
        valid_fraction = (
            not isinstance(shrinkage, bool)
            and isinstance(shrinkage, (int, float))
            and 0.0 <= float(shrinkage) <= 1.0
        )
        if solver != "eigen":
            raise ValueError("QDA shrinkage is supported only with solver='eigen'; choose a compatible solver explicitly.")
        if not (valid_auto or valid_fraction):
            raise ValueError("QDA shrinkage must be null, 'auto', or a number from 0 to 1.")
    if covariance != "none":
        if solver != "eigen":
            raise ValueError("QDA covariance estimators require solver='eigen'.")
        if shrinkage not in (None, 0, 0.0):
            raise ValueError("QDA covariance_estimator cannot be combined with nonzero shrinkage.")
    parameters["covariance_estimator"] = create_covariance_estimator(covariance)
    return QuadraticDiscriminantAnalysis(**parameters), True
