"""Native CPU LightGBM regressor integration."""
ALGORITHM = {
    "id": "lightgbm_reg", "name": "LightGBM Regressor", "description": "Native LightGBM gradient boosting regressor with bounded CPU threading.",
    "learning_paradigm": "supervised", "task_type": "regression", "optional_dependencies": ["lightgbm"],
    "default_parameters": {"n_estimators": 100, "learning_rate": 0.1, "num_leaves": 31, "max_depth": -1, "boosting_type": "gbdt", "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 0.0, "objective": "regression", "random_state": 42},
    "parameter_schema": {"n_estimators": {"type": "integer", "minimum": 1}, "learning_rate": {"type": "number", "minimum": 0.000001, "maximum": 1}, "num_leaves": {"type": "integer", "minimum": 2, "maximum": 256}, "max_depth": {"type": "integer", "minimum": -1, "maximum": 16}, "boosting_type": {"type": "string", "options": ["gbdt", "dart", "goss"]}, "subsample": {"type": "number", "minimum": 0.1, "maximum": 1}, "colsample_bytree": {"type": "number", "minimum": 0.1, "maximum": 1}, "reg_lambda": {"type": "number", "minimum": 0}, "objective": {"type": "string", "options": ["regression", "regression_l1", "huber", "fair"]}, "random_state": {"type": "integer", "minimum": 0}},
}

def create_estimator(parameters):
    from lightgbm import LGBMRegressor
    params = dict(parameters)
    params.update(n_jobs=1, device_type="cpu", verbosity=-1)
    return LGBMRegressor(**params)
