"""Native scikit-learn Radius Neighbors Regressor adapter."""
from sklearn.neighbors import RadiusNeighborsRegressor

ALGORITHM = {
    "id": "radius_neighbors_reg",
    "name": "Radius Neighbors Regressor",
    "description": "Native scikit-learn estimator with its public defaults.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "default_parameters": {'radius': 1.0, 'weights': 'uniform', 'algorithm': 'auto'},
    "built_in": True,
}

def create_model(**parameters):
    return RadiusNeighborsRegressor(**parameters), False
