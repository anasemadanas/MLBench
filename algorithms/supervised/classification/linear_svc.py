"""Native scikit-learn Linear SVM Classifier estimator adapter."""
from sklearn.svm import LinearSVC

ALGORITHM = {
    "id": "linear_svc",
    "name": "Linear SVM Classifier",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "built_in": True,
    "default_parameters": {'C': 1.0, 'random_state': 42, 'class_weight': 'none'},
    "parameter_schema": {
        'C': {"type": 'number'},
        'random_state': {"type": 'integer'},
        'class_weight': {"type": 'string', 'options': ['none', 'balanced']},
    },
}


def create_model(**parameters):
    params = dict(parameters)
    if params.get("dual") in {"True", "False"}:
        params["dual"] = params["dual"] == "True"
    if params.get('class_weight') == 'none':
        params['class_weight'] = None
    return LinearSVC(**params), True
