"""Optional third-party HDBSCAN implementation, distinct from sklearn's."""
from hdbscan import HDBSCAN

ALGORITHM = {
    "id": "hdbscan_external",
    "name": "HDBSCAN (external)",
    "description": "External hdbscan package implementation with membership strengths and cluster persistence.",
    "learning_paradigm": "unsupervised",
    "task_type": "clustering",
    "built_in": False,
    "optional_dependencies": ["hdbscan"],
    "default_parameters": {
        "min_cluster_size": 5,
        "min_samples": None,
        "cluster_selection_epsilon": 0.0,
        "cluster_selection_method": "eom",
        "metric": "euclidean",
        "allow_single_cluster": False,
    },
    "parameter_schema": {
        "min_cluster_size": {"type": "integer", "minimum": 2, "maximum": "samples"},
        "min_samples": {"type": "integer", "minimum": 1, "maximum": "samples", "nullable": True},
        "cluster_selection_epsilon": {"type": "number", "minimum": 0.0, "maximum": 1000000.0},
        "cluster_selection_method": {"type": "string", "options": ["eom", "leaf"]},
        "metric": {"type": "string", "options": ["euclidean", "manhattan"]},
        "allow_single_cluster": {"type": "checkbox"},
    },
}


def create_estimator(parameters=None):
    values = dict(parameters or {})
    return HDBSCAN(
        min_cluster_size=int(values.get("min_cluster_size", 5)),
        min_samples=values.get("min_samples"),
        cluster_selection_epsilon=float(values.get("cluster_selection_epsilon", 0.0)),
        cluster_selection_method=values.get("cluster_selection_method", "eom"),
        metric=values.get("metric", "euclidean"),
        allow_single_cluster=bool(values.get("allow_single_cluster", False)),
        core_dist_n_jobs=1,
        prediction_data=False,
        gen_min_span_tree=False,
    )
