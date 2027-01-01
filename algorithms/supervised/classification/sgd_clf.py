"""Native scikit-learn SGD Classifier estimator adapter."""
from sklearn.linear_model import SGDClassifier

ALGORITHM = {
    "id": "sgd_clf",
    "name": "SGD Classifier",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "built_in": True,
    "default_parameters": {'loss': 'hinge', 'max_iter': 1000, 'random_state': 42, 'class_weight': 'none'},
    "parameter_schema": {
        'loss': {"type": 'string'},
        'max_iter': {"type": 'integer'},
        'random_state': {"type": 'integer'},
        'class_weight': {"type": 'string', 'options': ['none', 'balanced']},
    },
}


def create_model(**parameters):
    params = dict(parameters)
    if params.get("penalty") == "none":
        params["penalty"] = None
    if params.get("learning_rate") == "optimal":
        params.pop("eta0")
    if params.get('class_weight') == 'none':
        params['class_weight'] = None
    return SGDClassifier(**params), True
