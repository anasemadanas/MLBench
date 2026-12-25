from sklearn.ensemble import RandomForestRegressor

ALGORITHM = {
    "id": "random_forest_reg",
    "name": "Random Forest Regressor",
    "description": "Random forest regression.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "default_parameters": {},
    "built_in": True,
}


def create_model():
    return RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1), False
