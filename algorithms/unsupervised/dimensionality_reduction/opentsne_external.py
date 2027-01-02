"""Optional openTSNE with a retained, transform-capable fitted embedding."""

from core.dimensionality_reduction_adapters import create_opentsne_estimator


ALGORITHM = {
    "id": "opentsne",
    "name": "openTSNE",
    "description": "t-SNE with an actual transform API for placing new rows into the fitted embedding.",
    "learning_paradigm": "unsupervised",
    "task_type": "dimensionality_reduction",
    "built_in": False,
    "optional_dependencies": ["openTSNE"],
    "default_parameters": {"n_components": 2, "perplexity": 30.0, "n_iter": 500, "initialization": "pca", "metric": "euclidean"},
    "parameter_schema": {
        "n_components": {"type": "integer", "minimum": 1, "maximum": 16},
        "perplexity": {"type": "number", "minimum": 1.0, "exclusive_minimum": True, "maximum": "samples", "exclusive_maximum": True},
        "n_iter": {"type": "integer", "minimum": 300, "maximum": 2000},
        "initialization": {"type": "string", "options": ["pca", "random"]},
        "metric": {"type": "string", "options": ["euclidean", "cosine", "manhattan"]},
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
    "implementation_metadata": {
        "native_constructor_defaults": {"n_components": 2, "perplexity": 30, "n_iter": 500, "initialization": "pca", "metric": "euclidean", "n_jobs": 1},
        "resource_overrides": {"n_jobs": 1},
        "transform_support": "native openTSNE Embedding.transform retained by OpenTSNEAdapter",
    },
}


def create_estimator(parameters=None):
    return create_opentsne_estimator(parameters)
