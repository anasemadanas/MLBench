"""CPU XGBoost classifier with sklearn-compatible arbitrary-label handling."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder

ALGORITHM = {
    "id": "xgboost_clf", "name": "XGBoost Classifier",
    "description": "Native XGBoost histogram gradient boosting classifier. MLBench encodes labels to preserve arbitrary class labels and probability-column alignment.",
    "learning_paradigm": "supervised", "task_type": "classification",
    "optional_dependencies": ["xgboost"],
    "default_parameters": {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.3, "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 1.0, "objective": "auto", "tree_method": "hist", "random_state": 42},
    "parameter_schema": {
        "n_estimators": {"type": "integer", "minimum": 1}, "max_depth": {"type": "integer", "minimum": 1, "maximum": 16},
        "learning_rate": {"type": "number", "minimum": 0.000001, "maximum": 1}, "subsample": {"type": "number", "minimum": 0.1, "maximum": 1},
        "colsample_bytree": {"type": "number", "minimum": 0.1, "maximum": 1}, "reg_lambda": {"type": "number", "minimum": 0},
        "objective": {"type": "string", "options": ["auto", "binary:logistic", "multi:softprob"]},
        "tree_method": {"type": "string", "options": ["hist", "approx", "exact"]}, "random_state": {"type": "integer", "minimum": 0},
    },
}


class XGBoostClassifierAdapter(ClassifierMixin, BaseEstimator):
    def __init__(self, n_estimators=100, max_depth=6, learning_rate=0.3, subsample=1.0,
                 colsample_bytree=1.0, reg_lambda=1.0, objective="binary:logistic", tree_method="hist", random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.objective = objective
        self.tree_method = tree_method
        self.random_state = random_state

    def fit(self, X, y):
        from xgboost import XGBClassifier
        self._label_encoder = LabelEncoder().fit(y)
        if len(self._label_encoder.classes_) < 2:
            raise ValueError("XGBoost classification requires at least two classes.")
        objective = self.objective
        if objective == "auto":
            objective = "binary:logistic" if len(self._label_encoder.classes_) == 2 else "multi:softprob"
        if objective == "binary:logistic" and len(self._label_encoder.classes_) != 2:
            raise ValueError("XGBoost binary:logistic requires exactly two classes; choose multi:softprob or auto.")
        if objective == "multi:softprob" and len(self._label_encoder.classes_) < 2:
            raise ValueError("XGBoost multi:softprob requires at least two classes.")
        self.estimator_ = XGBClassifier(
            n_estimators=self.n_estimators, max_depth=self.max_depth, learning_rate=self.learning_rate,
            subsample=self.subsample, colsample_bytree=self.colsample_bytree, reg_lambda=self.reg_lambda,
            objective=objective, num_class=len(self._label_encoder.classes_) if objective == "multi:softprob" else None,
            tree_method=self.tree_method, random_state=self.random_state, n_jobs=1, device="cpu", verbosity=0,
        )
        self.estimator_.fit(X, self._label_encoder.transform(y))
        self.classes_ = self._label_encoder.classes_
        self.n_features_in_ = self.estimator_.n_features_in_
        return self

    def predict(self, X):
        return self._label_encoder.inverse_transform(np.asarray(self.estimator_.predict(X), dtype=int))

    def predict_proba(self, X):
        probabilities = np.asarray(self.estimator_.predict_proba(X), dtype=float)
        totals = probabilities.sum(axis=1, keepdims=True)
        if not np.all(np.isfinite(probabilities)) or np.any(totals <= 0):
            raise ValueError("XGBoost returned invalid class probabilities.")
        return probabilities / totals

    @property
    def feature_importances_(self):
        return self.estimator_.feature_importances_

    def get_booster(self):
        return self.estimator_.get_booster()


def create_estimator(parameters):
    return XGBoostClassifierAdapter(**parameters)
