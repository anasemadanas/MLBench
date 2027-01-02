"""Fuzzy C-Means adapter around scikit-fuzzy's native implementation."""

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, ClusterMixin

ALGORITHM = {
    "id": "fuzzy_cmeans",
    "name": "Fuzzy C-Means (scikit-fuzzy)",
    "description": "Fuzzy partitioning with native scikit-fuzzy memberships and objective.",
    "learning_paradigm": "unsupervised",
    "task_type": "clustering",
    "built_in": False,
    "optional_dependencies": ["scikit-fuzzy"],
    "default_parameters": {
        "n_clusters": 3, "m": 2.0, "error": 0.001, "max_iter": 150,
        "metric": "euclidean",
    },
    "parameter_schema": {
        "n_clusters": {"type": "integer", "minimum": 2, "maximum": "samples"},
        "m": {"type": "number", "minimum": 1.0, "exclusive_minimum": True, "maximum": 5.0},
        "error": {"type": "number", "minimum": 0.0, "exclusive_minimum": True, "maximum": 0.1},
        "max_iter": {"type": "integer", "minimum": 1, "maximum": 1000},
        # The native center update uses weighted arithmetic means, which is
        # the standard Fuzzy C-Means objective for Euclidean distance.
        "metric": {"type": "string", "options": ["euclidean"]},
    },
    "system_parameters": {"random_state": {"type": "integer", "minimum": 0}},
}


class FuzzyCMeansEstimator(BaseEstimator, ClusterMixin):
    def __init__(self, n_clusters=3, m=2.0, error=0.001, max_iter=150,
                 metric="euclidean", random_state=None):
        self.n_clusters = n_clusters
        self.m = m
        self.error = error
        self.max_iter = max_iter
        self.metric = metric
        self.random_state = random_state

    @staticmethod
    def _dense_finite(X):
        values = X.toarray() if sparse.issparse(X) else np.asarray(X)
        values = np.asarray(values, dtype=float)
        if values.ndim != 2 or not values.shape[0] or not values.shape[1]:
            raise ValueError("Fuzzy C-Means requires a nonempty two-dimensional feature matrix.")
        if not np.isfinite(values).all():
            raise ValueError("Fuzzy C-Means requires finite preprocessed feature values.")
        return values

    def fit(self, X, y=None):
        import skfuzzy

        values = self._dense_finite(X)
        if int(self.n_clusters) < 2 or int(self.n_clusters) > len(values):
            raise ValueError("Fuzzy C-Means n_clusters must be from 2 through the number of input rows.")
        centers, memberships, _, _, objective, iterations, fpc = skfuzzy.cluster.cmeans(
            values.T, c=int(self.n_clusters), m=float(self.m), error=float(self.error),
            maxiter=int(self.max_iter), metric=self.metric, seed=self.random_state,
        )
        self.cluster_centers_ = np.asarray(centers, dtype=float)
        self.membership_ = np.asarray(memberships.T, dtype=float)
        self.labels_ = np.argmax(self.membership_, axis=1).astype(np.int64)
        self.fuzzy_partition_coefficient_ = float(fpc)
        self.objective_history_ = np.asarray(objective, dtype=float)
        self.objective_value_ = float(self.objective_history_[-1])
        self.n_iter_ = int(iterations)
        self.n_features_in_ = int(values.shape[1])
        return self

    def fit_predict(self, X, y=None):
        return self.fit(X, y).labels_

    def predict(self, X):
        import skfuzzy

        values = self._dense_finite(X)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("Fuzzy C-Means prediction feature count differs from fit.")
        _, memberships, _, _, _, _ = skfuzzy.cluster.cmeans_predict(
            values.T, self.cluster_centers_, m=float(self.m), error=float(self.error),
            maxiter=int(self.max_iter), metric=self.metric, seed=self.random_state,
        )
        return np.argmax(memberships, axis=0).astype(np.int64)


def create_estimator(parameters=None):
    values = dict(parameters or {})
    return FuzzyCMeansEstimator(
        n_clusters=values.get("n_clusters", 3), m=values.get("m", 2.0),
        error=values.get("error", 0.001), max_iter=values.get("max_iter", 150),
        metric=values.get("metric", "euclidean"), random_state=values.get("random_state"),
    )
