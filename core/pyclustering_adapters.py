"""Small sklearn-contract adapters for selected PyClustering algorithms."""

import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin
from scipy import sparse


def _finite_dense(values):
    matrix = values.toarray() if sparse.issparse(values) else np.asarray(values)
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or not matrix.shape[0] or not matrix.shape[1]:
        raise ValueError("PyClustering requires a nonempty two-dimensional feature matrix.")
    if not np.isfinite(matrix).all():
        raise ValueError("PyClustering requires finite preprocessed feature values.")
    return matrix.tolist()


def _labels_from_clusters(clusters, sample_count):
    labels = np.full(sample_count, -1, dtype=np.int64)
    for cluster_id, members in enumerate(clusters):
        for member in members:
            index = int(member)
            if index < 0 or index >= sample_count or labels[index] != -1:
                raise ValueError("PyClustering returned invalid or duplicate source-row assignments.")
            labels[index] = cluster_id
    return labels


class PyClusteringCURE(BaseEstimator, ClusterMixin):
    def __init__(self, n_clusters=3, n_represent_points=5, compression=0.5):
        self.n_clusters = n_clusters
        self.n_represent_points = n_represent_points
        self.compression = compression

    def fit(self, X, y=None):
        from pyclustering.cluster.cure import cure

        values = _finite_dense(X)
        self.n_features_in_ = len(values[0])
        model = cure(values, number_cluster=int(self.n_clusters),
                     number_represent_points=int(self.n_represent_points),
                     compression=float(self.compression), ccore=False)
        model.process()
        self.labels_ = _labels_from_clusters(model.get_clusters(), len(values))
        self.n_clusters_ = int(len(np.unique(self.labels_[self.labels_ >= 0])))
        self.native_model_ = model
        return self

    def fit_predict(self, X, y=None):
        return self.fit(X, y).labels_


class PyClusteringROCK(BaseEstimator, ClusterMixin):
    def __init__(self, n_clusters=3, eps=0.5, threshold=0.5):
        self.n_clusters = n_clusters
        self.eps = eps
        self.threshold = threshold

    def fit(self, X, y=None):
        from pyclustering.cluster.rock import rock

        values = _finite_dense(X)
        self.n_features_in_ = len(values[0])
        model = rock(values, eps=float(self.eps), number_clusters=int(self.n_clusters),
                     threshold=float(self.threshold), ccore=False)
        model.process()
        self.labels_ = _labels_from_clusters(model.get_clusters(), len(values))
        self.n_clusters_ = int(len(np.unique(self.labels_[self.labels_ >= 0])))
        self.native_model_ = model
        return self

    def fit_predict(self, X, y=None):
        return self.fit(X, y).labels_


class PyClusteringBANG(BaseEstimator, ClusterMixin):
    def __init__(self, levels=4):
        self.levels = levels

    def fit(self, X, y=None):
        from pyclustering.cluster.bang import bang

        values = _finite_dense(X)
        self.n_features_in_ = len(values[0])
        model = bang(values, levels=int(self.levels), ccore=False)
        model.process()
        self.labels_ = _labels_from_clusters(model.get_clusters(), len(values))
        self.n_clusters_ = int(len(np.unique(self.labels_[self.labels_ >= 0])))
        self.native_model_ = model
        return self

    def fit_predict(self, X, y=None):
        return self.fit(X, y).labels_
