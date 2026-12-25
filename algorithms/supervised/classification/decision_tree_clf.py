from sklearn.tree import DecisionTreeClassifier

ALGORITHM = {
    "id": "decision_tree_clf",
    "name": "Decision Tree (scikit-learn)",
    "family_id": "decision_tree",
    "family_name": "Decision Tree",
    "variant_id": "cart_gini",
    "variant_name": "CART",
    "description": "Scikit-learn decision tree with a configurable split criterion.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {"criterion": "gini"},
    "parameter_schema": {
        "criterion": {
            "type": "string",
            "label": "Criterion",
            "options": ["gini", "entropy"],
        },
    },
    "built_in": True,
}


def create_model(criterion="gini"):
    return DecisionTreeClassifier(criterion=criterion, random_state=42), False
