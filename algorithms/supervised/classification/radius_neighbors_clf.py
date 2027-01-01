"""Native scikit-learn Radius Neighbors Classifier adapter."""
from sklearn.neighbors import RadiusNeighborsClassifier

ALGORITHM = {
    "id": "radius_neighbors_clf",
    "name": "Radius Neighbors Classifier",
    "description": "Native scikit-learn estimator with its public defaults.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {},
    "built_in": True,
}

def create_model(**parameters):
    return RadiusNeighborsClassifier(**parameters), True
