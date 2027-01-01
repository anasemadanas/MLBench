from sklearn.linear_model import LinearRegression

ALGORITHM = {
    "id": "linear_regression",
    "name": "Linear Regression",
    "description": "Ordinary least-squares linear regression.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "default_parameters": {},
    "built_in": True,
}


def create_model(**parameters):
    return LinearRegression(**parameters), False
