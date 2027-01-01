"""Single-feature adapter delegating all fitting and prediction to native IsotonicRegression."""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.isotonic import IsotonicRegression


class SingleFeatureIsotonicRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, y_min=None, y_max=None, increasing=True, out_of_bounds="nan"):
        self.y_min = y_min
        self.y_max = y_max
        self.increasing = increasing
        self.out_of_bounds = out_of_bounds

    @staticmethod
    def _column(X):
        values = np.asarray(X)
        if values.ndim != 2 or values.shape[1] != 1:
            raise ValueError("Isotonic Regression requires exactly one numeric feature. Select one feature and disable categorical expansion.")
        return values[:, 0]

    def fit(self, X, y):
        self.estimator_ = IsotonicRegression(
            y_min=self.y_min, y_max=self.y_max, increasing=self.increasing,
            out_of_bounds=self.out_of_bounds,
        )
        self.estimator_.fit(self._column(X), y)
        self.n_features_in_ = 1
        self.X_thresholds_ = self.estimator_.X_thresholds_
        self.y_thresholds_ = self.estimator_.y_thresholds_
        self.increasing_ = self.estimator_.increasing_
        return self

    def predict(self, X):
        if not hasattr(self, "estimator_"):
            raise ValueError("Isotonic Regression must be fitted before prediction.")
        return self.estimator_.predict(self._column(X))


ALGORITHM = {
    "id": "isotonic_reg",
    "name": "Isotonic Regression",
    "description": "Native scikit-learn isotonic fit and prediction behind a strict one-numeric-feature interface.",
    "learning_paradigm": "supervised",
    "task_type": "regression",
    "built_in": True,
    "default_parameters": {"y_min": None, "y_max": None, "increasing": True, "out_of_bounds": "nan"},
    "parameter_schema": {
        "y_min": {"type": "number", "nullable": True}, "y_max": {"type": "number", "nullable": True},
        "increasing": {"type": "json", "options": [True, False, "auto"], "label": "Monotonic direction", "help": "True and False enforce the declared direction; auto derives one direction from the training partition."},
        "out_of_bounds": {"type": "string", "options": ["nan", "clip", "raise"]},
    },
}


def create_model(**parameters):
    if parameters.get("y_min") is not None and parameters.get("y_max") is not None and parameters["y_min"] > parameters["y_max"]:
        raise ValueError("Isotonic Regression y_min must not exceed y_max.")
    return SingleFeatureIsotonicRegressor(**parameters), False
