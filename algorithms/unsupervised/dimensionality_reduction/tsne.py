from sklearn.manifold import TSNE

ALGORITHM = {
    "id": "tsne",
    "name": "t-SNE",
    "description": "Non-linear dimensionality reduction for visualization.",
    "learning_paradigm": "unsupervised",
    "task_type": "dimensionality_reduction",
    "built_in": True,
    "default_parameters": {"n_components": 2, "perplexity": 30},
    "parameter_schema": {
        "n_components": {"type": "integer", "minimum": 1, "maximum": "features"},
        "perplexity": {
            "type": "number",
            "minimum": 0,
            "exclusive_minimum": True,
            "maximum": "samples",
            "exclusive_maximum": True,
        },
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
}


def create_estimator(parameters=None):
    parameters = dict(parameters or {})
    perplexity = float(parameters.get("perplexity", 30))
    n_components = int(parameters.get("n_components", 2))
    return TSNE(n_components=n_components, perplexity=perplexity,
                random_state=int(parameters.get("random_state", 42)))
