from algorithms.supervised.classification.decision_tree_clf import create_model as create_tree

ALGORITHM = {
    "id": "decision_tree_id3",
    "name": "Decision Tree (Entropy criterion; sklearn)",
    "family_id": "decision_tree",
    "family_name": "Decision Tree",
    "variant_id": "entropy_sklearn",
    "variant_name": "Entropy (scikit-learn)",
    "description": "Decision tree classifier using entropy.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {},
    "compatibility_alias_of": "decision_tree_clf",
    "built_in": True,
}


def create_model():
    """Compatibility factory for configurations saved with the former ID."""
    return create_tree(criterion="entropy")
