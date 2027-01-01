from sklearn.linear_model import Ridge

ALGORITHM = {
    "id": "ridge_regression",
    "name": "Ridge Regression",
    "description": "Linear regression with L2 regularization.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "default_parameters": {},
    "built_in": True,
}


def create_model(**parameters):
    return Ridge(**({"alpha": 1.0, **parameters})), True
