"""Validation and pairwise slicing for explicitly declared Gram-matrix data."""

from __future__ import annotations

import numpy as np
import pandas as pd


KERNEL_COLUMN_PREFIX = "kernel::"


def validate_kernel_frame(frame: pd.DataFrame, roles: dict, *, require_square: bool = True):
    """Return (sample_ids, kernel_columns, matrix) for the explicit input contract.

    A dataset has one `kernel_id` column and columns named `kernel::<sample-id>`
    with role `kernel`. Column suffixes and row IDs must describe the same
    samples; matrix values are finite and the training matrix is symmetric.
    """
    id_columns = [column for column in frame.columns if roles.get(column) == "kernel_id"]
    kernel_columns = [column for column in frame.columns if roles.get(column) == "kernel"]
    if len(id_columns) != 1:
        raise ValueError("Precomputed kernel input requires exactly one column with the Kernel sample ID role.")
    if not kernel_columns:
        raise ValueError("Precomputed kernel input requires numeric columns with the Kernel value role.")
    id_column = id_columns[0]
    if any(not str(column).startswith(KERNEL_COLUMN_PREFIX) for column in kernel_columns):
        raise ValueError("Kernel value columns must be named kernel::<sample-id> so reference identity and ordering are explicit.")
    ids = frame[id_column]
    if ids.isna().any() or ids.astype(str).duplicated().any():
        raise ValueError("Kernel sample IDs must be present and unique.")
    sample_ids = ids.astype(str).tolist()
    reference_ids = [str(column)[len(KERNEL_COLUMN_PREFIX):] for column in kernel_columns]
    if len(set(reference_ids)) != len(reference_ids) or set(reference_ids) != set(sample_ids):
        raise ValueError("Kernel column references must match the dataset sample IDs exactly.")
    ordered_columns = [f"{KERNEL_COLUMN_PREFIX}{sample_id}" for sample_id in sample_ids]
    if not set(ordered_columns).issubset(set(kernel_columns)):
        raise ValueError("Kernel columns do not contain a reference for every sample ID.")
    from core.common.gaussian_process import MAX_GAUSSIAN_PROCESS_KERNEL_BYTES
    estimated_dense_bytes = len(frame) * len(frame) * 8 * 3
    if estimated_dense_bytes > MAX_GAUSSIAN_PROCESS_KERNEL_BYTES:
        raise ValueError(
            "Precomputed kernel matrix and bounded temporary copies exceed the existing dense-kernel memory limit. "
            "Reduce the number of samples or provide a smaller kernel matrix."
        )
    try:
        matrix = frame.loc[:, ordered_columns].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Kernel values must be numeric.") from exc
    if not np.isfinite(matrix).all():
        raise ValueError("Kernel values must all be finite numbers.")
    if require_square and matrix.shape != (len(frame), len(frame)):
        raise ValueError("Training kernel matrix must be square and match the number of samples.")
    if require_square and not np.allclose(matrix, matrix.T, rtol=1e-8, atol=1e-10):
        raise ValueError("Training kernel matrix must be symmetric within numeric tolerance.")
    return sample_ids, ordered_columns, matrix


def pairwise_fold_matrices(matrix: np.ndarray, train_indices, test_indices):
    """Slice a full Gram matrix into K[train, train] and K[test, train]."""
    train_indices = np.asarray(train_indices, dtype=int)
    test_indices = np.asarray(test_indices, dtype=int)
    return matrix[np.ix_(train_indices, train_indices)], matrix[np.ix_(test_indices, train_indices)]


def validate_precomputed_preprocessing(options, feature_selection, permutation_importance=False):
    """Reject ordinary feature transforms that would misrepresent kernel values."""
    if feature_selection and feature_selection.get("method", "none") != "none":
        raise ValueError("Feature selection cannot be applied to a precomputed kernel matrix.")
    if permutation_importance:
        raise ValueError("Permutation importance is unavailable for precomputed kernels because kernel columns are pairwise references, not original features.")
    defaults = {
        "numeric_imputation": "median", "categorical_imputation": "most_frequent",
        "scaling": "auto", "encoding": "onehot", "imputation_neighbors": 5,
        "imputation_max_iter": 5, "discretization": "none", "discretization_bins": 5,
        "target_encoder_cv": 5, "max_categories": 1000, "hashing_features": 256,
        "numeric_fill_value": 0.0, "categorical_fill_value": "missing",
        "missing_indicators": False, "row_normalization": "none",
        "numeric_transform": "none", "power_method": "yeo-johnson",
        "quantile_output": "uniform", "quantile_n_quantiles": 100,
        "clip_quantile": 0.0, "min_category_frequency": 1,
        "feature_extraction": "none", "polynomial_degree": 2,
        "polynomial_interaction_only": False, "feature_components": 2,
    }
    resolved = {**defaults, **(options or {})}
    if resolved["scaling"] not in {"auto", "none"} or any(
        resolved[name] != default for name, default in defaults.items()
        if name not in {"scaling"}
    ):
        raise ValueError("Ordinary imputation, encoding, scaling, discretization, and feature selection cannot be applied to a precomputed kernel matrix; keep default preprocessing values and Scaling=Per estimator or None.")
