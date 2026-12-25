from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.ensemble import RandomForestClassifier

ALGORITHM = {
    "id": "self_training",
    "name": "Self-Training",
    "description": "Iteratively labels confident unlabeled samples.",
    "learning_paradigm": "semi_supervised",
    "task_type": "classification",
    "built_in": True,
    "default_parameters": {"threshold": 0.75, "max_iter": 10},
    "parameter_schema": {
        "threshold": {"type": "number", "minimum": 0, "maximum": 1},
        "max_iter": {"type": "integer", "minimum": 1},
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
}


def create_estimator(parameters=None):
    parameters = dict(parameters or {})
    base = RandomForestClassifier(n_estimators=100, random_state=int(parameters.get("random_state", 42)))
    return SelfTrainingClassifier(base, threshold=float(parameters.get("threshold", 0.75)),
                                  max_iter=int(parameters.get("max_iter", 10)))
