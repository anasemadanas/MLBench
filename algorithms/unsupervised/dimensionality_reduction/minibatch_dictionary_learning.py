"""Native scikit-learn MiniBatchDictionaryLearning adapter."""

from sklearn.decomposition import MiniBatchDictionaryLearning


ALGORITHM = {
    "id": "minibatch_dictionary_learning",
    "name": "Mini-Batch Dictionary Learning",
    "description": "Native mini-batch sparse-coding dictionary factorization; batch updates do not make application dataset loading out-of-core.",
    "learning_paradigm": "unsupervised",
    "task_type": "dimensionality_reduction",
    "built_in": True,
    "default_parameters": {
        "n_components": None, "alpha": 1.0, "max_iter": 1000, "fit_algorithm": "lars",
        "batch_size": 256, "shuffle": True, "transform_algorithm": "omp",
        "transform_n_nonzero_coefs": None, "transform_alpha": None, "split_sign": False,
        "positive_code": False, "positive_dict": False, "transform_max_iter": 1000,
        "tol": 0.001, "max_no_improvement": 10,
    },
    "parameter_schema": {
        "n_components": {"type": "integer", "minimum": 1, "maximum": "features", "nullable": True},
        "alpha": {"type": "number", "minimum": 0.0}, "max_iter": {"type": "integer", "minimum": 1, "maximum": 10000},
        "fit_algorithm": {"type": "string", "options": ["lars", "cd"]},
        "batch_size": {"type": "integer", "minimum": 1, "maximum": 4096}, "shuffle": {"type": "checkbox"},
        "transform_algorithm": {"type": "string", "options": ["lasso_lars", "lasso_cd", "lars", "omp", "threshold"]},
        "transform_n_nonzero_coefs": {"type": "integer", "minimum": 1, "maximum": "features", "nullable": True},
        "transform_alpha": {"type": "number", "minimum": 0.0, "nullable": True},
        "split_sign": {"type": "checkbox"}, "positive_code": {"type": "checkbox"}, "positive_dict": {"type": "checkbox"},
        "transform_max_iter": {"type": "integer", "minimum": 1, "maximum": 10000},
        "tol": {"type": "number", "minimum": 0.0},
        "max_no_improvement": {"type": "integer", "minimum": 1, "maximum": 1000, "nullable": True},
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
}


def create_estimator(parameters=None):
    return MiniBatchDictionaryLearning(**dict(parameters or {}))
