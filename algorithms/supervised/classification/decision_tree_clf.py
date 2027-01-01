from sklearn.tree import DecisionTreeClassifier

ALGORITHM = {
    "id": "decision_tree_clf",
    "name": "CART-Style Decision Tree Classifier",
    "family_id": "decision_tree",
    "family_name": "Decision Tree",
    "variant_id": "cart_gini",
    "variant_name": "CART",
    "description": "scikit-learn DecisionTreeClassifier using binary CART-style splits and a configurable Gini or entropy criterion.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {
        "criterion": "gini", "max_depth": 0, "min_samples_split": 2,
        "min_samples_leaf": 1, "max_features": "all", "ccp_alpha": 0.0,
        "class_weight": "none",
    },
    "parameter_schema": {
        "criterion": {
            "type": "string",
            "label": "Criterion",
            "options": ["gini", "entropy"],
        },
        "max_depth": {"type": "integer", "minimum": 0, "help": "0 means unlimited depth."},
        "min_samples_split": {"type": "integer", "minimum": 2},
        "min_samples_leaf": {"type": "integer", "minimum": 1},
        "max_features": {"type": "string", "options": ["all", "sqrt", "log2"]},
        "ccp_alpha": {"type": "number", "minimum": 0},
        "class_weight": {"type": "string", "options": ["none", "balanced"]},
    },
    "built_in": True,
}


def create_model(**parameters):
    params = dict(parameters)
    if params.get("max_depth") == 0:
        params["max_depth"] = None
    if params.get("max_leaf_nodes") == 0:
        params["max_leaf_nodes"] = None
    if params.get("max_features") == "all":
        params["max_features"] = None
    if params.get("class_weight") == "none":
        params["class_weight"] = None
    params["random_state"] = 42
    return DecisionTreeClassifier(**params), False
