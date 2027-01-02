"""Lazy, resource-bounded adapters for selected native PyOD tabular detectors."""

from importlib import import_module
import inspect

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, OutlierMixin

from core.common.gaussian_process import MAX_GAUSSIAN_PROCESS_KERNEL_BYTES


_NATIVE_DETECTORS = {
    "hbos": ("pyod.models.hbos", "HBOS"),
    "ecod": ("pyod.models.ecod", "ECOD"),
    "cblof": ("pyod.models.cblof", "CBLOF"),
    "abod": ("pyod.models.abod", "ABOD"),
    "loda": ("pyod.models.loda", "LODA"),
    "knn": ("pyod.models.knn", "KNN"),
    "pca": ("pyod.models.pca", "PCA"),
    "inne": ("pyod.models.inne", "INNE"),
}


class PyODAnomalyAdapter(BaseEstimator, OutlierMixin):
    """Normalize PyOD's 0/1, high-score-is-anomaly contract to MLBench."""

    anomaly_score_direction = "higher_is_anomalous"

    def __init__(self, detector_id, native_parameters=None):
        self.detector_id = detector_id
        self.native_parameters = native_parameters

    @staticmethod
    def _dense_finite(values):
        shape = getattr(values, "shape", None)
        if shape is None or len(shape) != 2 or not shape[0] or not shape[1]:
            raise ValueError("PyOD detectors require a nonempty two-dimensional feature matrix.")
        required_bytes = int(shape[0]) * int(shape[1]) * np.dtype(float).itemsize
        if required_bytes > MAX_GAUSSIAN_PROCESS_KERNEL_BYTES:
            raise ValueError(
                f"PyOD requires a dense numeric matrix estimated at {required_bytes:,} bytes, "
                f"above the existing {MAX_GAUSSIAN_PROCESS_KERNEL_BYTES:,}-byte temporary-memory limit. "
                "Reduce rows or transformed features, or select a sparse-compatible detector."
            )
        dense = values.toarray() if sparse.issparse(values) else np.asarray(values)
        dense = np.asarray(dense, dtype=np.float64)
        if not np.isfinite(dense).all():
            raise ValueError("PyOD detectors require finite preprocessed feature values.")
        return dense

    def fit(self, X, y=None):
        try:
            module_name, class_name = _NATIVE_DETECTORS[self.detector_id]
        except KeyError as exc:
            raise ValueError("Unknown PyOD detector identity.") from exc
        values = self._dense_finite(X)
        native_class = getattr(import_module(module_name), class_name)
        supplied = dict(self.native_parameters or {})
        accepted = inspect.signature(native_class.__init__).parameters
        # The run-level seed is common to all unsupervised configurations.
        # Deterministic PyOD methods do not accept it, so only forward it when
        # the verified native class declares the parameter.
        native_parameters = {
            name: value for name, value in supplied.items()
            if name in accepted and name != "self"
        }
        if "n_jobs" in accepted:
            native_parameters["n_jobs"] = 1
        self.native_estimator_ = native_class(**native_parameters).fit(values)
        raw_labels = np.asarray(self.native_estimator_.labels_)
        raw_scores = np.asarray(self.native_estimator_.decision_scores_, dtype=float)
        threshold = float(self.native_estimator_.threshold_)
        if (raw_labels.shape != (len(values),) or raw_scores.shape != (len(values),)
                or not np.isfinite(raw_scores).all() or not np.isfinite(threshold)):
            raise ValueError("PyOD returned invalid or misaligned fitted anomaly outputs.")
        if not np.isin(raw_labels, (0, 1)).all():
            raise ValueError("PyOD returned labels outside its documented 0=inlier, 1=outlier convention.")
        self.labels_ = np.where(raw_labels == 1, -1, 1).astype(np.int8)
        self.training_anomaly_scores_ = raw_scores.copy()
        self.decision_scores_ = self.training_anomaly_scores_
        self.threshold_ = threshold
        self.n_features_in_ = int(values.shape[1])
        return self

    def fit_predict(self, X, y=None):
        return self.fit(X, y).labels_.copy()

    def decision_function(self, X):
        values = self._dense_finite(X)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("PyOD prediction feature count differs from fit.")
        scores = np.asarray(self.native_estimator_.decision_function(values), dtype=float)
        if scores.shape != (len(values),) or not np.isfinite(scores).all():
            raise ValueError("PyOD returned invalid or misaligned anomaly scores.")
        return scores

    def predict(self, X):
        values = self._dense_finite(X)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("PyOD prediction feature count differs from fit.")
        raw_labels = np.asarray(self.native_estimator_.predict(values))
        if raw_labels.shape != (len(values),) or not np.isin(raw_labels, (0, 1)).all():
            raise ValueError("PyOD returned invalid or misaligned prediction labels.")
        return np.where(raw_labels == 1, -1, 1).astype(np.int8)


def create_pyod_estimator(detector_id, parameters=None):
    return PyODAnomalyAdapter(detector_id, dict(parameters or {}))
