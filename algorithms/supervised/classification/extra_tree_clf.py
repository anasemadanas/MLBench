"""Native scikit-learn Extra Tree Classifier adapter."""
from sklearn.tree import ExtraTreeClassifier

ALGORITHM = {
    "id": "extra_tree_clf",
    "name": "Extra Tree Classifier",
    "description": "Native scikit-learn estimator with its public defaults.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {'criterion': 'gini', 'splitter': 'random'},
    "built_in": True,
}

def create_model(**parameters):
    parameters = dict(parameters)
    if parameters.get("max_features") == "all":
        parameters["max_features"] = None
    if parameters.get("class_weight") == "none":
        parameters["class_weight"] = None
    return ExtraTreeClassifier(**parameters), True
