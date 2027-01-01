"""Voting regressor composed from native scikit-learn base estimators."""
from sklearn.ensemble import VotingRegressor
from core.execution.ensemble_components import create_ensemble_component

ALGORITHM = {
    "id": "voting_reg",
    "name": "Voting Regressor",
    "description": "Mean prediction from Ridge, Extra Trees, and KNN regressors.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "built_in": True,
    "default_parameters": {"n_estimators": 100, "n_neighbors": 5, "weights": None},
    "parameter_schema": {
        "n_estimators": {"type": "integer", "minimum": 1},
        "n_neighbors": {"type": "integer", "minimum": 1, "maximum": "training_samples"},
        "weights": {"type": "json", "nullable": True},
    },
}


def create_model(n_estimators=100, n_neighbors=5, weights=None,
                 base_estimators=("ridge_regression", "extra_trees_reg", "knn_reg")):
    estimators = [
        (algorithm_id, create_ensemble_component(
            "regression", algorithm_id, n_estimators=n_estimators, n_neighbors=n_neighbors,
        ))
        for algorithm_id in base_estimators
    ]
    return VotingRegressor(estimators=estimators, weights=weights, n_jobs=1), True
