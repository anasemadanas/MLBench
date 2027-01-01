from algorithms.supervised.classification.decision_tree_clf import create_model as create_tree

ALGORITHM = {
    "id": "decision_tree_id3",
    "name": "CART Decision Tree Classifier (entropy; legacy alias)",
    "family_id": "decision_tree",
    "family_name": "Decision Tree",
    "variant_id": "entropy_sklearn",
    "variant_name": "Entropy (legacy alias)",
    "description": "Compatibility alias for scikit-learn DecisionTreeClassifier configured with entropy; this is not ID3.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {},
    "compatibility_alias_of": "decision_tree_clf",
    "built_in": True,
}


def create_model():
    """Compatibility factory for configurations saved with the former ID."""
    return create_tree(criterion="entropy")
