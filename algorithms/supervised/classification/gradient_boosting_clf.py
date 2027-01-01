"""Native scikit-learn Gradient Boosting Classifier estimator adapter."""
from sklearn.ensemble import GradientBoostingClassifier

ALGORITHM = {
    "id": "gradient_boosting_clf",
    "name": "Gradient Boosting Classifier",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "built_in": True,
    "default_parameters": {'n_estimators': 100, 'learning_rate': 0.1, 'random_state': 42},
    "parameter_schema": {
        'n_estimators': {"type": 'integer'},
        'learning_rate': {"type": 'number'},
        'random_state': {"type": 'integer'},
    },
}


def create_model(**parameters):
    if parameters.get("max_leaf_nodes") == 0:
        parameters["max_leaf_nodes"] = None
    return GradientBoostingClassifier(**parameters), False
