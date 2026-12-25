from core.execution.supervised_factory import create_builtin_model


def get_regressor(name, params=None):
    return create_builtin_model(name, "regression", params)
