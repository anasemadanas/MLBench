"""Native scikit-learn Isolation Forest estimator adapter."""
import inspect
from sklearn.ensemble import IsolationForest

ALGORITHM = {
    "id": "isolation_forest",
    "name": "Isolation Forest",
    "description": "Native scikit-learn anomaly detection estimator.",
    "learning_paradigm": "unsupervised",
    "task_type": "anomaly_detection",
    "built_in": True,
    "default_parameters": {'n_estimators': 100, 'random_state': 42},
    "parameter_schema": {
        'n_estimators': {"type": 'integer'},
        'random_state': {"type": 'integer'},
    },
}


def create_estimator(parameters=None):
    supplied = dict(parameters or {})
    for name in ("max_samples", "contamination"):
        if isinstance(supplied.get(name), str) and supplied[name] != "auto":
            supplied[name] = float(supplied[name]) if name == "contamination" else int(supplied[name])
    accepted = inspect.signature(IsolationForest.__init__).parameters
    return IsolationForest(**{key: value for key, value in supplied.items() if key in accepted})
