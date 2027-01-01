"""Native scikit-learn EllipticEnvelope anomaly detector adapter."""

from sklearn.covariance import EllipticEnvelope


ALGORITHM = {
    "id": "elliptic_envelope",
    "name": "Elliptic Envelope",
    "description": "Robust covariance-based Gaussian outlier detector; meaningful only when the inlier feature distribution is approximately elliptical.",
    "learning_paradigm": "unsupervised",
    "task_type": "anomaly_detection",
    "built_in": True,
    "default_parameters": {
        "store_precision": True, "assume_centered": False, "support_fraction": None,
        "contamination": 0.1,
    },
    "parameter_schema": {
        "store_precision": {"type": "checkbox"}, "assume_centered": {"type": "checkbox"},
        "support_fraction": {"type": "number", "minimum": 0.0, "exclusive_minimum": True, "maximum": 1.0, "nullable": True},
        "contamination": {"type": "number", "minimum": 0.0, "exclusive_minimum": True, "maximum": 0.5},
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
}


def create_estimator(parameters=None):
    return EllipticEnvelope(**dict(parameters or {}))
