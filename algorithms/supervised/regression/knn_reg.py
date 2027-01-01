"""Native scikit-learn K-Nearest Neighbors Regressor estimator adapter."""
import numpy as np
from sklearn.neighbors import KNeighborsRegressor

ALGORITHM = {
    "id": "knn_reg",
    "name": "K-Nearest Neighbors Regressor",
    "description": "Native scikit-learn estimator.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "built_in": True,
    "default_parameters": {'n_neighbors': 5, 'weights': 'uniform', 'metric': 'minkowski', 'p': 2},
    "parameter_schema": {
        'n_neighbors': {"type": 'integer', 'minimum': 1, 'maximum': 'training_samples'},
        'weights': {"type": 'string', 'options': ['uniform', 'distance']},
        'metric': {"type": 'string', 'options': ['minkowski', 'euclidean', 'manhattan', 'chebyshev', 'cosine']},
        'p': {"type": 'integer', 'minimum': 1},
    },
}


def create_model(**parameters):
    params = dict(parameters)
    metric_params = params.get("metric_params")
    if isinstance(metric_params, dict):
        metric_params = dict(metric_params)
        for name in ("V", "VI"):
            if isinstance(metric_params.get(name), list):
                metric_params[name] = np.asarray(metric_params[name], dtype=float)
        params["metric_params"] = metric_params
    return KNeighborsRegressor(**params), True
