"""Native scikit-learn Nearest Centroid adapter."""
from sklearn.neighbors import NearestCentroid

ALGORITHM = {
    "id": "nearest_centroid",
    "name": "Nearest Centroid",
    "description": "Native scikit-learn estimator with its public defaults.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {},
    "built_in": True,
}

def create_model(**parameters):
    return NearestCentroid(**parameters), True
