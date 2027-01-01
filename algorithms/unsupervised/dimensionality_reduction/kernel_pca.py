"""Native scikit-learn Kernel PCA estimator adapter."""
import inspect
from sklearn.decomposition import KernelPCA

ALGORITHM = {
    "id": "kernel_pca",
    "name": "Kernel PCA",
    "description": "Native scikit-learn dimensionality reduction estimator.",
    "learning_paradigm": "unsupervised",
    "task_type": "dimensionality_reduction",
    "built_in": True,
    "default_parameters": {'n_components': 2, 'kernel': 'linear'},
    "parameter_schema": {
        'n_components': {"type": 'integer'},
        'kernel': {"type": 'string'},
    },
}


def create_estimator(parameters=None):
    supplied = dict(parameters or {})
    if supplied.get("gamma") == "auto":
        supplied["gamma"] = None
    elif isinstance(supplied.get("gamma"), str):
        supplied["gamma"] = float(supplied["gamma"])
    if isinstance(supplied.get("iterated_power"), str) and supplied["iterated_power"].isdigit():
        supplied["iterated_power"] = int(supplied["iterated_power"])
    accepted = inspect.signature(KernelPCA.__init__).parameters
    return KernelPCA(**{key: value for key, value in supplied.items() if key in accepted})
