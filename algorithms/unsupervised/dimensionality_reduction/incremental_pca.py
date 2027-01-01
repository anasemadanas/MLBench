"""Native scikit-learn IncrementalPCA adapter."""
import inspect

from sklearn.decomposition import IncrementalPCA


ALGORITHM = {
    "id": "incremental_pca",
    "name": "Incremental PCA",
    "description": (
        "Native incremental principal component analysis. Estimator fitting and transforms use bounded batches; "
        "the current application still loads and preprocesses the complete dataset in memory."
    ),
    "learning_paradigm": "unsupervised",
    "task_type": "dimensionality_reduction",
    "built_in": True,
    "default_parameters": {
        "n_components": None,
        "batch_size": None,
        "whiten": False,
        "copy": True,
    },
    "parameter_schema": {
        "n_components": {
            "type": "integer", "minimum": 1, "maximum": "features", "nullable": True,
        },
        "batch_size": {"type": "integer", "minimum": 1, "nullable": True},
        "whiten": {"type": "checkbox"},
        "copy": {"type": "checkbox"},
    },
}


def create_estimator(parameters=None):
    supplied = dict(parameters or {})
    accepted = inspect.signature(IncrementalPCA.__init__).parameters
    return IncrementalPCA(**{key: value for key, value in supplied.items() if key in accepted})
