"""Native scikit-learn AdaBoost Classifier estimator adapter."""
from sklearn.ensemble import AdaBoostClassifier

ALGORITHM = {
    "id": "adaboost_clf",
    "name": "AdaBoost Classifier",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "built_in": True,
    "default_parameters": {'n_estimators': 50, 'random_state': 42},
    "parameter_schema": {
        'n_estimators': {"type": 'integer'},
        'random_state': {"type": 'integer'},
    },
}


def create_model(**parameters):
    return AdaBoostClassifier(**parameters), False
