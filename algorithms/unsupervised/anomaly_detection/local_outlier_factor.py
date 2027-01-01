"""Native scikit-learn Local Outlier Factor estimator adapter."""
import inspect
from sklearn.neighbors import LocalOutlierFactor

ALGORITHM = {
    "id": "local_outlier_factor",
    "name": "Local Outlier Factor",
    "description": "Native scikit-learn anomaly detection estimator.",
    "learning_paradigm": "unsupervised",
    "task_type": "anomaly_detection",
    "built_in": True,
    "default_parameters": {'n_neighbors': 20, 'novelty': False},
    "parameter_schema": {
        'n_neighbors': {"type": 'integer'},
        'novelty': {"type": 'checkbox'},
    },
}


def create_estimator(parameters=None):
    supplied = dict(parameters or {})
    if isinstance(supplied.get("contamination"), str) and supplied["contamination"] != "auto":
        supplied["contamination"] = float(supplied["contamination"])
    accepted = inspect.signature(LocalOutlierFactor.__init__).parameters
    return LocalOutlierFactor(**{key: value for key, value in supplied.items() if key in accepted})
