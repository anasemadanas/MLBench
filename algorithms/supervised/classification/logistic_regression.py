from sklearn.linear_model import LogisticRegression

ALGORITHM = {
    "id": "logistic_regression",
    "name": "Logistic Regression",
    "description": "Linear classification using logistic regression.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {},
    "built_in": True,
}


def create_model():
    return LogisticRegression(max_iter=2000), True
