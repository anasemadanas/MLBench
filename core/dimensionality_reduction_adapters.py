"""Lazy adapters for external dimensionality-reduction estimators."""

from importlib import import_module

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator

from core.common.gaussian_process import MAX_GAUSSIAN_PROCESS_KERNEL_BYTES


def bounded_dense(values, estimator_name):
    """Convert only small sparse inputs for native estimators requiring ndarrays."""
    if sparse.issparse(values):
        rows, features = values.shape
        required_bytes = int(rows) * int(features) * np.dtype(np.float64).itemsize
        if required_bytes > MAX_GAUSSIAN_PROCESS_KERNEL_BYTES:
            raise ValueError(
                f"{estimator_name} requires dense input estimated at {required_bytes:,} bytes, above the existing "
                f"{MAX_GAUSSIAN_PROCESS_KERNEL_BYTES:,}-byte temporary-memory limit. Reduce rows/features or choose "
                "a sparse-compatible dimensionality reducer."
            )
        values = values.toarray()
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 2 or not result.shape[0] or not result.shape[1] or not np.isfinite(result).all():
        raise ValueError(f"{estimator_name} requires a nonempty two-dimensional finite feature matrix.")
    return result


class OpenTSNEAdapter(BaseEstimator):
    """Keep openTSNE's fitted embedding so its genuine transform API survives."""

    def __init__(self, n_components=2, perplexity=30.0, learning_rate="auto",
                 n_iter=500, initialization="pca", metric="euclidean", random_state=None):
        self.n_components = n_components
        self.perplexity = perplexity
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.initialization = initialization
        self.metric = metric
        self.random_state = random_state

    def fit_transform(self, X, y=None):
        values = bounded_dense(X, "openTSNE")
        if self.perplexity >= len(values):
            raise ValueError("openTSNE perplexity must be smaller than the number of training rows.")
        native = import_module("openTSNE")
        self.native_estimator_ = native.TSNE(
            n_components=int(self.n_components), perplexity=float(self.perplexity),
            learning_rate=self.learning_rate, n_iter=int(self.n_iter),
            initialization=self.initialization, metric=self.metric, n_jobs=1,
            random_state=self.random_state,
        )
        self.embedding_ = self.native_estimator_.fit(values)
        self.n_features_in_ = int(values.shape[1])
        transformed = np.asarray(self.embedding_, dtype=float)
        if transformed.shape != (len(values), int(self.n_components)) or not np.isfinite(transformed).all():
            raise ValueError("openTSNE returned invalid or misaligned training embedding coordinates.")
        return transformed

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def transform(self, X):
        values = bounded_dense(X, "openTSNE")
        if values.shape[1] != self.n_features_in_:
            raise ValueError("openTSNE transform feature count differs from fit.")
        result = np.asarray(self.embedding_.transform(values), dtype=float)
        if result.shape != (len(values), int(self.n_components)) or not np.isfinite(result).all():
            raise ValueError("openTSNE returned invalid or misaligned transformed coordinates.")
        return result


class PaCMAPAdapter(BaseEstimator):
    """Keep PaCMAP's required basis data for its genuine transform API."""

    def __init__(self, n_components=2, n_neighbors=10, MN_ratio=0.5, FP_ratio=2.0,
                 lr=1.0, apply_pca=True, random_state=None):
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.MN_ratio = MN_ratio
        self.FP_ratio = FP_ratio
        self.lr = lr
        self.apply_pca = apply_pca
        self.random_state = random_state

    def fit_transform(self, X, y=None):
        values = bounded_dense(X, "PaCMAP")
        native = getattr(import_module("pacmap"), "PaCMAP")
        self.native_estimator_ = native(
            n_components=int(self.n_components), n_neighbors=int(self.n_neighbors),
            MN_ratio=float(self.MN_ratio), FP_ratio=float(self.FP_ratio), lr=float(self.lr),
            apply_pca=bool(self.apply_pca), random_state=self.random_state,
            knn_backend="faiss", num_iters=(100, 100, 250), verbose=False, intermediate=False,
        )
        self.training_data_ = values.copy()
        transformed = np.asarray(self.native_estimator_.fit_transform(values), dtype=float)
        self.n_features_in_ = int(values.shape[1])
        if transformed.shape != (len(values), int(self.n_components)) or not np.isfinite(transformed).all():
            raise ValueError("PaCMAP returned invalid or misaligned training embedding coordinates.")
        return transformed

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def transform(self, X):
        values = bounded_dense(X, "PaCMAP")
        if values.shape[1] != self.n_features_in_:
            raise ValueError("PaCMAP transform feature count differs from fit.")
        result = np.asarray(self.native_estimator_.transform(values, basis=self.training_data_), dtype=float)
        if result.shape != (len(values), int(self.n_components)) or not np.isfinite(result).all():
            raise ValueError("PaCMAP returned invalid or misaligned transformed coordinates.")
        return result


def create_umap_estimator(parameters=None):
    supplied = dict(parameters or {})
    umap = getattr(import_module("umap"), "UMAP")
    supplied["n_jobs"] = 1
    supplied["transform_seed"] = supplied.get("random_state", 42)
    # Fix the v0.5-compatible layout so the documented seeded behavior and
    # default topology do not change when UMAP's future default flips.
    supplied["compatibility_layout"] = True
    if supplied.get("n_epochs") == "auto":
        supplied["n_epochs"] = None
    return umap(**supplied)


def create_opentsne_estimator(parameters=None):
    return OpenTSNEAdapter(**dict(parameters or {}))


def create_pacmap_estimator(parameters=None):
    return PaCMAPAdapter(**dict(parameters or {}))
