"""Bounded native scikit-learn Gaussian-process classifier adapter."""

from core.common.gaussian_process import GaussianProcessClassifierAdapter

ALGORITHM = {
    "id": "gaussian_process_clf",
    "name": "Gaussian Process Classifier",
    "description": "Native scikit-learn Gaussian-process classification with bounded declarative kernels; random_state=42 is a reproducibility override and n_jobs is fixed to one worker for resource safety.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "built_in": True,
    "default_parameters": {
        "kernel": "native", "kernel_parameters": {}, "optimizer": "fmin_l_bfgs_b",
        "n_restarts_optimizer": 0, "max_iter_predict": 100, "warm_start": False,
        "multi_class": "one_vs_rest", "random_state": 42,
    },
}


def create_model(**parameters):
    return GaussianProcessClassifierAdapter(**parameters), False
