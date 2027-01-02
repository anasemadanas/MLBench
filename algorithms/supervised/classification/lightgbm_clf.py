"""Native CPU LightGBM classifier integration."""
ALGORITHM = {
    "id": "lightgbm_clf", "name": "LightGBM Classifier", "description": "Native LightGBM gradient boosting classifier with bounded CPU threading.",
    "learning_paradigm": "supervised", "task_type": "classification", "optional_dependencies": ["lightgbm"],
    "default_parameters": {"n_estimators": 100, "learning_rate": 0.1, "num_leaves": 31, "max_depth": -1, "boosting_type": "gbdt", "objective": "auto", "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 0.0, "class_weight": "none", "random_state": 42},
    "parameter_schema": {"n_estimators": {"type": "integer", "minimum": 1}, "learning_rate": {"type": "number", "minimum": 0.000001, "maximum": 1}, "num_leaves": {"type": "integer", "minimum": 2, "maximum": 256}, "max_depth": {"type": "integer", "minimum": -1, "maximum": 16}, "boosting_type": {"type": "string", "options": ["gbdt", "dart", "goss"]}, "objective": {"type": "string", "options": ["auto", "binary", "multiclass", "multiclassova"]}, "subsample": {"type": "number", "minimum": 0.1, "maximum": 1}, "colsample_bytree": {"type": "number", "minimum": 0.1, "maximum": 1}, "reg_lambda": {"type": "number", "minimum": 0}, "class_weight": {"type": "string", "options": ["none", "balanced"]}, "random_state": {"type": "integer", "minimum": 0}},
}

def create_estimator(parameters):
    from lightgbm import LGBMClassifier
    params = dict(parameters)
    if params.get("objective") == "auto": params.pop("objective")
    if params.pop("class_weight", "none") == "none": params["class_weight"] = None
    else: params["class_weight"] = "balanced"
    params.update(n_jobs=1, device_type="cpu", verbosity=-1)
    return LGBMClassifier(**params)
