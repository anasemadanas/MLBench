"""Native scikit-learn LocallyLinearEmbedding adapter."""

from sklearn.manifold import LocallyLinearEmbedding


ALGORITHM = {
    "id": "locally_linear_embedding",
    "name": "Locally Linear Embedding",
    "description": "Native LLE with standard, modified, Hessian and LTSA variants; method-specific neighbor feasibility is checked before fitting.",
    "learning_paradigm": "unsupervised",
    "task_type": "dimensionality_reduction",
    "built_in": True,
    "default_parameters": {
        "n_neighbors": 5, "n_components": 2, "reg": 0.001, "eigen_solver": "auto",
        "tol": 1e-6, "max_iter": 100, "method": "standard", "hessian_tol": 1e-4,
        "modified_tol": 1e-12, "neighbors_algorithm": "auto",
    },
    "parameter_schema": {
        "n_neighbors": {"type": "integer", "minimum": 2, "maximum": "samples"},
        "n_components": {"type": "integer", "minimum": 1, "maximum": "features"},
        "reg": {"type": "number", "minimum": 0.0},
        "eigen_solver": {"type": "string", "options": ["auto", "arpack", "dense"]},
        "tol": {"type": "number", "minimum": 0.0}, "max_iter": {"type": "integer", "minimum": 1, "maximum": 10000},
        "method": {"type": "string", "options": ["standard", "modified", "hessian", "ltsa"]},
        "hessian_tol": {"type": "number", "minimum": 0.0, "exclusive_minimum": True},
        "modified_tol": {"type": "number", "minimum": 0.0, "exclusive_minimum": True},
        "neighbors_algorithm": {"type": "string", "options": ["auto", "ball_tree", "kd_tree", "brute"]},
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
}


def create_estimator(parameters=None):
    return LocallyLinearEmbedding(**dict(parameters or {}))
