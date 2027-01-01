"""Native scikit-learn RANSAC Regression adapter."""
from sklearn.linear_model import RANSACRegressor

ALGORITHM = {
    "id": "ransac_reg",
    "name": "RANSAC Regression",
    "description": "Native scikit-learn estimator with its public defaults.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "default_parameters": {'max_trials': 100, 'stop_probability': 0.99, 'loss': 'absolute_error'},
    "built_in": True,
}

def create_model(**parameters):
    return RANSACRegressor(**parameters), False
