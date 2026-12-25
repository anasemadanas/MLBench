from sklearn.ensemble import RandomForestClassifier

ALGORITHM = {
    "id": "random_forest_clf",
    "name": "Random Forest",
    "description": "Random forest classifier.",
    "learning_paradigm": "supervised",
    "task_type": "classification",
    "default_parameters": {},
    "built_in": True,
}


def create_model():
    return RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1), False
