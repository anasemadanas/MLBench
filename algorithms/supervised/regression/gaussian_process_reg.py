"""Bounded native scikit-learn Gaussian-process regressor adapter."""

from core.common.gaussian_process import GaussianProcessRegressorAdapter

ALGORITHM = {
    "id": "gaussian_process_reg",
    "name": "Gaussian Process Regressor",
    "description": "Native scikit-learn Gaussian-process regression with bounded declarative kernels; random_state=42 is a reproducibility override and n_jobs is fixed to one worker for resource safety.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "built_in": True,
    "default_parameters": {
        "kernel": "native", "kernel_parameters": {}, "alpha": 1e-10,
        "optimizer": "fmin_l_bfgs_b", "n_restarts_optimizer": 0,
        "normalize_y": False, "random_state": 42,
    },
}


def create_model(**parameters):
    return GaussianProcessRegressorAdapter(**parameters), False
