"""Native scikit-learn AffinityPropagation clustering adapter."""

from sklearn.cluster import AffinityPropagation


ALGORITHM = {
    "id": "affinity_propagation",
    "name": "Affinity Propagation",
    "description": "Native message-passing exemplar clustering; cluster count is determined by preference and similarities.",
    "learning_paradigm": "unsupervised",
    "task_type": "clustering",
    "built_in": True,
    "default_parameters": {
        "damping": 0.5, "max_iter": 200, "convergence_iter": 15,
        "copy": True, "preference": None, "affinity": "euclidean",
    },
    "parameter_schema": {
        "damping": {"type": "number", "minimum": 0.5, "maximum": 1.0, "exclusive_maximum": True},
        "max_iter": {"type": "integer", "minimum": 1, "maximum": 10000},
        "convergence_iter": {"type": "integer", "minimum": 1, "maximum": 1000},
        "copy": {"type": "checkbox"},
        "preference": {"type": "number", "nullable": True},
        "affinity": {"type": "string", "options": ["euclidean"]},
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
}


def create_estimator(parameters=None):
    return AffinityPropagation(**dict(parameters or {}))
