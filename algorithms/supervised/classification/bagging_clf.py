"""Native scikit-learn Bagging Classifier estimator adapter."""
from sklearn.ensemble import BaggingClassifier

ALGORITHM = {
    "id": "bagging_clf",
    "name": "Bagging Classifier",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "built_in": True,
    "default_parameters": {'n_estimators': 10, 'random_state': 42, 'n_jobs': -1},
    "parameter_schema": {
        'n_estimators': {"type": 'integer'},
        'random_state': {"type": 'integer'},
        'n_jobs': {"type": 'integer'},
    },
}


def create_model(**parameters):
    return BaggingClassifier(**parameters), False
