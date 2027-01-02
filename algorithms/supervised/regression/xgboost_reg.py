"""Native CPU XGBoost regressor integration."""
ALGORITHM = {
    "id": "xgboost_reg", "name": "XGBoost Regressor", "description": "Native XGBoost histogram gradient boosting regressor.",
    "learning_paradigm": "supervised", "task_type": "regression", "optional_dependencies": ["xgboost"],
    "default_parameters": {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.3, "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 1.0, "objective": "reg:squarederror", "tree_method": "hist", "random_state": 42},
    "parameter_schema": {"n_estimators": {"type": "integer", "minimum": 1}, "max_depth": {"type": "integer", "minimum": 1, "maximum": 16}, "learning_rate": {"type": "number", "minimum": 0.000001, "maximum": 1}, "subsample": {"type": "number", "minimum": 0.1, "maximum": 1}, "colsample_bytree": {"type": "number", "minimum": 0.1, "maximum": 1}, "reg_lambda": {"type": "number", "minimum": 0}, "objective": {"type": "string", "options": ["reg:squarederror", "reg:absoluteerror", "reg:pseudohubererror"]}, "tree_method": {"type": "string", "options": ["hist", "approx", "exact"]}, "random_state": {"type": "integer", "minimum": 0}},
}

def create_estimator(parameters):
    from xgboost import XGBRegressor
    params = dict(parameters)
    params.update(n_jobs=1, device="cpu", verbosity=0)
    return XGBRegressor(**params)
