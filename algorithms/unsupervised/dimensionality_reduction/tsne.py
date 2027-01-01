import inspect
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
    parameters["perplexity"] = float(parameters.get("perplexity", 30))
    parameters["n_components"] = int(parameters.get("n_components", 2))
    learning_rate = parameters.get("learning_rate", "auto")
    if isinstance(learning_rate, str) and learning_rate != "auto":
        parameters["learning_rate"] = float(learning_rate)
    accepted = inspect.signature(TSNE.__init__).parameters
    return TSNE(**{key: value for key, value in parameters.items() if key in accepted})
