"""Native scikit-learn DictionaryLearning adapter with serializable options."""

from sklearn.decomposition import DictionaryLearning


ALGORITHM = {
    "id": "dictionary_learning",
    "name": "Dictionary Learning",
    "description": "Native iterative sparse-coding dictionary factorization. Array initializers, callbacks, and unrestricted parallelism are intentionally hidden.",
    "learning_paradigm": "unsupervised",
    "task_type": "dimensionality_reduction",
    "built_in": True,
    "default_parameters": {
        "n_components": None, "alpha": 1.0, "max_iter": 1000, "tol": 1e-8,
        "fit_algorithm": "lars", "transform_algorithm": "omp", "transform_n_nonzero_coefs": None,
        "transform_alpha": None, "split_sign": False, "positive_code": False,
        "positive_dict": False, "transform_max_iter": 1000,
    },
    "parameter_schema": {
        "n_components": {"type": "integer", "minimum": 1, "maximum": "features", "nullable": True},
        "alpha": {"type": "number", "minimum": 0.0}, "max_iter": {"type": "integer", "minimum": 1, "maximum": 10000},
        "tol": {"type": "number", "minimum": 0.0}, "fit_algorithm": {"type": "string", "options": ["lars", "cd"]},
        "transform_algorithm": {"type": "string", "options": ["lasso_lars", "lasso_cd", "lars", "omp", "threshold"]},
        "transform_n_nonzero_coefs": {"type": "integer", "minimum": 1, "maximum": "features", "nullable": True},
        "transform_alpha": {"type": "number", "minimum": 0.0, "nullable": True},
        "split_sign": {"type": "checkbox"}, "positive_code": {"type": "checkbox"}, "positive_dict": {"type": "checkbox"},
        "transform_max_iter": {"type": "integer", "minimum": 1, "maximum": 10000},
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
}


def create_estimator(parameters=None):
    return DictionaryLearning(**dict(parameters or {}))
