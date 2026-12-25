from sklearn.tree import DecisionTreeRegressor

ALGORITHM = {
    "id": "decision_tree_reg",
    "name": "Decision Tree Regressor",
    "description": "Decision tree regression.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "default_parameters": {},
    "built_in": True,
}


def create_model():
    return DecisionTreeRegressor(random_state=42), False
