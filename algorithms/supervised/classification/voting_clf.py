"""Voting classifier composed from native scikit-learn base estimators."""
from sklearn.ensemble import VotingClassifier
from core.execution.ensemble_components import create_ensemble_component

ALGORITHM = {
    "id": "voting_clf",
    "name": "Voting Classifier",
    "description": "Hard or soft voting over Logistic Regression, Extra Trees, and GaussianNB.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "built_in": True,
    "default_parameters": {"voting": "hard", "n_estimators": 100, "weights": None},
    "parameter_schema": {
        "voting": {"type": "string", "options": ["hard", "soft"]},
        "n_estimators": {"type": "integer", "minimum": 1},
        "weights": {"type": "json", "nullable": True},
    },
}


def create_model(voting="hard", n_estimators=100, n_neighbors=5, weights=None,
                 base_estimators=("logistic_regression", "extra_trees_clf", "naive_bayes")):
    if voting not in {"hard", "soft"}:
        raise ValueError("Voting mode must be hard or soft.")
    estimators = [
        (algorithm_id, create_ensemble_component("classification", algorithm_id,
                                                 n_estimators=n_estimators, n_neighbors=n_neighbors))
        for algorithm_id in base_estimators
    ]
    return VotingClassifier(estimators=estimators, voting=voting, weights=weights, n_jobs=1), True
