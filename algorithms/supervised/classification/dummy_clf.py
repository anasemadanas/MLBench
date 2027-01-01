"""Native scikit-learn Dummy Classifier estimator adapter."""
from sklearn.dummy import DummyClassifier

ALGORITHM = {
    "id": "dummy_clf",
    "name": "Dummy Classifier",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "built_in": True,
    "default_parameters": {'strategy': 'prior'},
    "parameter_schema": {
        'strategy': {"type": 'string'},
    },
}


def create_model(**parameters):
    return DummyClassifier(**parameters), False
