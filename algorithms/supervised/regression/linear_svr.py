"""Native scikit-learn Linear Support Vector Regressor estimator adapter."""
from sklearn.svm import LinearSVR

ALGORITHM = {
    "id": "linear_svr",
    "name": "Linear Support Vector Regressor",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "built_in": True,
    "default_parameters": {'C': 1.0, 'random_state': 42},
    "parameter_schema": {
        'C': {"type": 'number'},
        'random_state': {"type": 'integer'},
    },
}


def create_model(**parameters):
    params = dict(parameters)
    if params.get("dual") in {"True", "False"}:
        params["dual"] = params["dual"] == "True"
    return LinearSVR(**params), True
