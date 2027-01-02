"""Native CPU CatBoost classifier integration."""
ALGORITHM = {
    "id": "catboost_clf", "name": "CatBoost Classifier", "description": "Native CatBoost gradient boosting classifier; MLBench preprocessing supplies numeric fold-local features.",
    "learning_paradigm": "supervised", "task_type": "classification", "optional_dependencies": ["catboost"],
    "default_parameters": {"iterations": 100, "depth": 6, "learning_rate": 0.03, "l2_leaf_reg": 3.0, "loss_function": "Logloss", "auto_class_weights": "none", "random_seed": 42},
    "parameter_schema": {"iterations": {"type": "integer", "minimum": 1}, "depth": {"type": "integer", "minimum": 1, "maximum": 12}, "learning_rate": {"type": "number", "minimum": 0.000001, "maximum": 1}, "l2_leaf_reg": {"type": "number", "minimum": 0}, "loss_function": {"type": "string", "options": ["Logloss", "CrossEntropy", "MultiClass"]}, "auto_class_weights": {"type": "string", "options": ["none", "Balanced", "SqrtBalanced"]}, "random_seed": {"type": "integer", "minimum": 0}},
}

def create_estimator(parameters):
    from catboost import CatBoostClassifier
    params = dict(parameters)
    if params.get("auto_class_weights") == "none": params["auto_class_weights"] = None
    params.update(thread_count=1, task_type="CPU", verbose=False, allow_writing_files=False)
    return CatBoostClassifier(**params)
