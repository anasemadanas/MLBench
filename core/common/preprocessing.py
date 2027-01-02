import numpy as np
import pandas as pd
from functools import partial
from inspect import signature
from math import comb
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_selection import RFE, SelectFdr, SelectFpr, SelectFromModel, SelectFwe, SelectKBest, SelectPercentile, VarianceThreshold
try:
    from sklearn.impute import IterativeImputer
except ImportError:  # scikit-learn 1.4–1.9 marks this estimator experimental.
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import (
    FunctionTransformer, KBinsDiscretizer, MaxAbsScaler, MinMaxScaler, Normalizer,
    OneHotEncoder, OrdinalEncoder, PowerTransformer, QuantileTransformer,
    RobustScaler, StandardScaler, TargetEncoder,
)
from sklearn.preprocessing import PolynomialFeatures
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.svm import LinearSVC
from sklearn.linear_model import Lasso
from sklearn.base import BaseEstimator, TransformerMixin
from scipy import sparse


MAX_TRANSFORMED_FEATURES = 20_000
MAX_KNN_IMPUTER_ROWS = 2_500
MAX_ITERATIVE_IMPUTER_WORK = 200_000_000
MAX_SELECT_FROM_MODEL_TREES = 32
MAX_RFE_FEATURES = 200
MAX_QUANTILE_TRANSFORM_ROWS = 100_000
MAX_DENSE_TRANSFORM_BYTES = 512 * 1024 * 1024


def _string_categories(values):
    raw = np.asarray(values, dtype=object)
    missing = pd.isna(raw)
    result = np.empty(raw.shape, dtype=object)
    result[missing] = np.nan
    result[~missing] = raw[~missing].astype(str)
    return result


def _finite_numeric(values):
    result = np.asarray(values, dtype=float).copy()
    result[~np.isfinite(result)] = np.nan
    return result


def _safe_log1p(values):
    result = np.asarray(values, dtype=float)
    if np.any(result < 0):
        raise ValueError("log1p preprocessing requires nonnegative numeric values after imputation.")
    return np.log1p(result)


def _signed_log1p(values):
    result = np.asarray(values, dtype=float)
    return np.sign(result) * np.log1p(np.abs(result))


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Learn symmetric per-feature clipping bounds from training rows only."""

    def __init__(self, quantile=0.01):
        self.quantile = quantile

    def fit(self, values, y=None):
        array = np.asarray(values, dtype=float)
        if array.ndim != 2 or not array.shape[0] or not array.shape[1]:
            raise ValueError("Quantile clipping requires a nonempty two-dimensional numeric matrix.")
        if not 0 < float(self.quantile) < 0.5:
            raise ValueError("clip_quantile must be greater than 0 and less than 0.5.")
        self.lower_bounds_ = np.quantile(array, float(self.quantile), axis=0)
        self.upper_bounds_ = np.quantile(array, 1 - float(self.quantile), axis=0)
        self.n_features_in_ = array.shape[1]
        return self

    def transform(self, values):
        array = np.asarray(values, dtype=float)
        if array.shape[1] != self.n_features_in_:
            raise ValueError("Quantile clipping input feature count differs from the fitted training data.")
        return np.clip(array, self.lower_bounds_, self.upper_bounds_)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        return np.asarray(input_features, dtype=object)


class DomainPowerTransformer(PowerTransformer):
    def _validate_matrix_size(self, values):
        rows, features = map(int, values.shape)
        estimated_bytes = rows * features * np.dtype(float).itemsize
        if estimated_bytes > MAX_DENSE_TRANSFORM_BYTES:
            raise ValueError("Power preprocessing would exceed the existing 512 MiB dense temporary-memory limit.")

    def fit(self, values, y=None):
        self._validate_matrix_size(values)
        if self.method == "box-cox" and np.any(np.asarray(values, dtype=float) <= 0):
            raise ValueError("Box-Cox preprocessing requires strictly positive numeric values after imputation and clipping.")
        return super().fit(values, y)

    def transform(self, values):
        self._validate_matrix_size(values)
        return super().transform(values)


class BoundedQuantileTransformer(QuantileTransformer):
    def _validate_matrix_size(self, values):
        rows, features = map(int, values.shape)
        estimated_bytes = rows * features * np.dtype(float).itemsize
        if estimated_bytes > MAX_DENSE_TRANSFORM_BYTES:
            raise ValueError(
                f"Quantile preprocessing could require about {estimated_bytes / (1024 ** 2):.1f} MiB "
                "of dense values; the existing limit is 512 MiB."
            )

    def fit(self, values, y=None):
        self._validate_matrix_size(values)
        return super().fit(values, y)

    def fit_transform(self, values, y=None):
        self._validate_matrix_size(values)
        return super().fit_transform(values, y)

    def transform(self, values):
        self._validate_matrix_size(values)
        return super().transform(values)


class CategoryCountEncoder(BaseEstimator, TransformerMixin):
    """Fold-local frequency/count encoding with zero for unseen categories."""

    def __init__(self, strategy="frequency"):
        self.strategy = strategy

    def fit(self, values, y=None):
        array = np.asarray(values, dtype=object)
        if array.ndim != 2 or not array.shape[0] or not array.shape[1]:
            raise ValueError("Categorical frequency/count encoding requires a nonempty two-dimensional matrix.")
        if self.strategy not in {"frequency", "count"}:
            raise ValueError("Categorical count encoder strategy must be frequency or count.")
        self.feature_names_in_ = np.asarray(
            getattr(values, "columns", [f"x{i}" for i in range(array.shape[1])]), dtype=object,
        )
        self.counts_ = []
        self.sample_count_ = int(array.shape[0])
        for column in array.T:
            unique, counts = np.unique(column.astype(str), return_counts=True)
            self.counts_.append(dict(zip(unique.tolist(), counts.tolist())))
        return self

    def transform(self, values):
        array = np.asarray(values, dtype=object)
        if array.ndim != 2 or array.shape[1] != len(self.counts_):
            raise ValueError("Categorical count encoder input columns differ from the fitted training data.")
        result = np.zeros(array.shape, dtype=float)
        for index, mapping in enumerate(self.counts_):
            counts = np.fromiter(
                (mapping.get(str(value), 0) for value in array[:, index]),
                dtype=float, count=array.shape[0],
            )
            result[:, index] = counts / self.sample_count_ if self.strategy == "frequency" else counts
        return result

    def get_feature_names_out(self, input_features=None):
        names = self.feature_names_in_ if input_features is None else np.asarray(input_features, dtype=object)
        suffix = "frequency" if self.strategy == "frequency" else "count"
        return np.asarray([f"{name}__{suffix}" for name in names], dtype=object)


class CategoricalHashEncoder(BaseEstimator, TransformerMixin):
    """Hash category/value tokens into fixed nonnegative buckets without learned state."""

    def __init__(self, n_features=256):
        self.n_features = n_features

    def fit(self, values, y=None):
        array = np.asarray(values, dtype=object)
        if array.ndim != 2 or not array.shape[1]:
            raise ValueError("Hash encoding requires a two-dimensional categorical matrix.")
        if isinstance(self.n_features, bool) or not isinstance(self.n_features, int) or not 8 <= self.n_features <= MAX_TRANSFORMED_FEATURES:
            raise ValueError(f"hashing_features must be an integer from 8 to {MAX_TRANSFORMED_FEATURES}.")
        self.feature_names_in_ = np.asarray(
            getattr(values, "columns", [f"x{i}" for i in range(array.shape[1])]), dtype=object,
        )
        self.n_features_in_ = int(array.shape[1])
        self.hasher_ = FeatureHasher(
            n_features=self.n_features, input_type="dict", alternate_sign=False, dtype=np.float64,
        )
        return self

    def transform(self, values):
        array = np.asarray(values, dtype=object)
        if array.ndim != 2 or array.shape[1] != self.n_features_in_:
            raise ValueError("Hash encoder input columns differ from its fitted feature contract.")
        rows = (
            {f"{self.feature_names_in_[column]}={str(value)}": 1.0 for column, value in enumerate(row)}
            for row in array
        )
        return self.hasher_.transform(rows).tocsr()

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"hash_bucket_{index}" for index in range(self.n_features)], dtype=object)


class FixedMissingIndicator(BaseEstimator, TransformerMixin):
    """Emit one missingness column per input feature, including unseen patterns."""

    def __init__(self, numeric_count=0):
        self.numeric_count = numeric_count

    def fit(self, values, y=None):
        self.feature_names_in_ = np.asarray(
            getattr(values, "columns", [f"x{i}" for i in range(values.shape[1])]), dtype=object,
        )
        self.n_features_in_ = len(self.feature_names_in_)
        return self

    def transform(self, values):
        array = np.asarray(values, dtype=object)
        if array.ndim != 2 or array.shape[1] != self.n_features_in_:
            raise ValueError("Missing-indicator input columns differ from the fitted training data.")
        indicators = pd.isna(array)
        for index in range(min(int(self.numeric_count), array.shape[1])):
            numeric = pd.to_numeric(pd.Series(array[:, index]), errors="coerce").to_numpy(dtype=float)
            indicators[:, index] |= ~np.isfinite(numeric)
        return indicators.astype(float)

    def get_feature_names_out(self, input_features=None):
        names = self.feature_names_in_ if input_features is None else np.asarray(input_features, dtype=object)
        return np.asarray([f"{name}__missing" for name in names], dtype=object)


class NonnegativeFeatureSelector(BaseEstimator, TransformerMixin):
    """Validate chi-square's mathematical domain before fitting its selector."""

    def __init__(self, selector):
        self.selector = selector

    def fit(self, values, y=None):
        has_negative = bool(np.any(values.data < 0)) if sparse.issparse(values) else bool(np.any(np.asarray(values) < 0))
        if has_negative:
            raise ValueError("Chi-square feature selection requires nonnegative transformed features; change preprocessing or select another score.")
        self.selector.fit(values, y)
        self.n_features_in_ = int(values.shape[1])
        if not np.any(self.selector.get_support()):
            raise ValueError("Chi-square feature selection retained no features; increase k or change the preprocessing/score.")
        return self

    def transform(self, values):
        return self.selector.transform(values)

    def get_support(self, indices=False):
        return self.selector.get_support(indices=indices)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.asarray(input_features, dtype=object)[self.get_support()]


class NonemptyFeatureSelector(BaseEstimator, TransformerMixin):
    """Reject p-value filters that select no usable columns."""

    def __init__(self, selector):
        self.selector = selector

    def fit(self, values, y=None):
        self.selector.fit(values, y)
        if not np.any(self.selector.get_support()):
            raise ValueError("Feature-selection alpha retained no features; increase alpha or choose another selection method.")
        self.n_features_in_ = int(values.shape[1])
        return self

    def transform(self, values):
        return self.selector.transform(values)

    def get_support(self, indices=False):
        return self.selector.get_support(indices=indices)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.asarray(input_features, dtype=object)[self.get_support()]


class BoundedPolynomialFeatures(PolynomialFeatures):
    def fit(self, values, y=None):
        feature_count = int(values.shape[1])
        output_count = (
            sum(comb(feature_count, degree) for degree in range(1, min(self.degree, feature_count) + 1))
            if self.interaction_only
            else comb(feature_count + self.degree, self.degree) - 1
        )
        if output_count > MAX_TRANSFORMED_FEATURES:
            raise ValueError(
                f"Polynomial preprocessing would create {output_count} features; "
                f"the existing limit is {MAX_TRANSFORMED_FEATURES}."
            )
        return super().fit(values, y)

    def transform(self, values):
        output_count = int(self.n_output_features_)
        rows = int(values.shape[0])
        estimated_bytes = rows * output_count * np.dtype(float).itemsize
        if estimated_bytes > MAX_DENSE_TRANSFORM_BYTES:
            raise ValueError(
                f"Polynomial preprocessing could require about {estimated_bytes / (1024 ** 2):.1f} MiB "
                "of dense temporary memory; the existing limit is 512 MiB."
            )
        return super().transform(values)


class BoundedPCA(PCA):
    def _checked_dense(self, values, fitting=False):
        rows, features = map(int, values.shape)
        output_bytes = rows * int(self.n_components) * np.dtype(float).itemsize
        input_bytes = rows * features * np.dtype(float).itemsize
        if input_bytes + output_bytes > MAX_DENSE_TRANSFORM_BYTES:
            raise ValueError(
                f"PCA preprocessing could require about {(input_bytes + output_bytes) / (1024 ** 2):.1f} MiB "
                "of dense temporary memory; the existing limit is 512 MiB."
            )
        if not 1 <= int(self.n_components) <= features or (fitting and int(self.n_components) > rows):
            raise ValueError("PCA feature_components must be between 1 and the smaller of training rows and transformed features.")
        return values.toarray() if sparse.issparse(values) else values

    def fit(self, values, y=None):
        return super().fit(self._checked_dense(values, fitting=True), y)

    def fit_transform(self, values, y=None):
        return super().fit_transform(self._checked_dense(values, fitting=True), y)

    def transform(self, values):
        return super().transform(self._checked_dense(values))


class BoundedTruncatedSVD(TruncatedSVD):
    def _validate_dimensions(self, values):
        features = int(values.shape[1])
        if not 1 <= int(self.n_components) <= features:
            raise ValueError("TruncatedSVD feature_components must be between 1 and the transformed feature count.")
        output_bytes = int(values.shape[0]) * int(self.n_components) * np.dtype(float).itemsize
        if output_bytes > MAX_DENSE_TRANSFORM_BYTES:
            raise ValueError(
                f"TruncatedSVD output could require about {output_bytes / (1024 ** 2):.1f} MiB; "
                "the existing dense output limit is 512 MiB."
            )

    def fit(self, values, y=None):
        self._validate_dimensions(values)
        return super().fit(values, y)

    def fit_transform(self, values, y=None):
        self._validate_dimensions(values)
        return super().fit_transform(values, y)

    def transform(self, values):
        self._validate_dimensions(values)
        return super().transform(values)


class FeatureSpaceGuard(BaseEstimator, TransformerMixin):
    """Keep sparse output intact while bounding downstream selector/model size."""

    def fit(self, values, y=None):
        count = int(values.shape[1])
        if count > MAX_TRANSFORMED_FEATURES:
            raise ValueError(
                f"Preprocessing produced {count} features; the limit is "
                f"{MAX_TRANSFORMED_FEATURES}. Reduce categorical cardinality or select fewer columns."
            )
        self.n_features_in_ = count
        return self

    def transform(self, values):
        if int(values.shape[1]) > MAX_TRANSFORMED_FEATURES:
            raise ValueError(f"Transformed feature count exceeds {MAX_TRANSFORMED_FEATURES}.")
        return values

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        return np.asarray(input_features, dtype=object)


class BoundedKNNImputer(KNNImputer):
    def fit(self, values, y=None):
        if int(values.shape[0]) > MAX_KNN_IMPUTER_ROWS:
            raise ValueError(
                f"KNN imputation is limited to {MAX_KNN_IMPUTER_ROWS} training rows to bound its distance matrix."
            )
        return super().fit(values, y)


class BoundedOneHotEncoder(OneHotEncoder):
    def fit(self, values, y=None):
        category_counts = [len(pd.unique(np.asarray(values)[:, index])) for index in range(values.shape[1])]
        feature_bound = sum(min(count, self.max_categories or count) for count in category_counts)
        if feature_bound > MAX_TRANSFORMED_FEATURES:
            raise ValueError(
                f"One-hot encoding would produce at most {feature_bound} features; "
                f"the limit is {MAX_TRANSFORMED_FEATURES}. Reduce max_categories or categorical columns."
            )
        return super().fit(values, y)


class BoundedIterativeImputer(IterativeImputer):
    def fit(self, values, y=None):
        rows, columns = values.shape
        work = int(rows) * max(1, int(columns)) ** 3 * int(self.max_iter)
        if work > MAX_ITERATIVE_IMPUTER_WORK:
            raise ValueError(
                "Iterative imputation exceeds its bounded work limit; use fewer rows/features, "
                "a smaller max_iter, or a simpler imputer."
            )
        return super().fit(values, y)


class BoundedRFE(RFE):
    def fit(self, values, y, **fit_params):
        if int(values.shape[1]) > MAX_RFE_FEATURES:
            raise ValueError(f"RFE is limited to {MAX_RFE_FEATURES} transformed features.")
        requested = self.n_features_to_select
        if requested is not None and not isinstance(requested, float) and int(requested) > int(values.shape[1]):
            raise ValueError("RFE n_features_to_select cannot exceed the transformed feature count.")
        return super().fit(values, y, **fit_params)


def _numeric_imputer(options):
    strategy = options["numeric_imputation"]
    if strategy == "knn":
        return BoundedKNNImputer(n_neighbors=options["imputation_neighbors"], keep_empty_features=True)
    if strategy == "iterative":
        return BoundedIterativeImputer(
            max_iter=options["imputation_max_iter"], random_state=options["random_state"],
            keep_empty_features=True, skip_complete=True,
        )
    return SimpleImputer(
        strategy=strategy,
        fill_value=options["numeric_fill_value"] if strategy == "constant" else None,
        keep_empty_features=True,
    )


def make_preprocessor(numeric, categorical, scale, mode="standard", options=None,
                      random_state=42, evaluation_method=None, target_available=True, task=None):
    options = {} if options is None else options
    if not isinstance(options, dict):
        raise ValueError("preprocessing must be an object.")
    supported = {
        "numeric_imputation", "categorical_imputation", "scaling", "encoding",
        "imputation_neighbors", "imputation_max_iter", "discretization",
        "discretization_bins", "target_encoder_cv", "max_categories", "hashing_features",
        "numeric_fill_value", "categorical_fill_value", "missing_indicators",
        "row_normalization", "numeric_transform", "power_method",
        "quantile_output", "quantile_n_quantiles", "clip_quantile",
        "min_category_frequency", "feature_extraction", "polynomial_degree",
        "polynomial_interaction_only", "feature_components",
    }
    unsupported = set(options) - supported
    if unsupported:
        raise ValueError("Unsupported preprocessing option(s): " + ", ".join(sorted(unsupported)) + ".")

    settings = {
        "numeric_imputation": options.get("numeric_imputation", "median"),
        "categorical_imputation": options.get("categorical_imputation", "most_frequent"),
        "scaling": options.get("scaling", "auto"),
        "encoding": options.get("encoding", "onehot"),
        "imputation_neighbors": options.get("imputation_neighbors", 5),
        "imputation_max_iter": options.get("imputation_max_iter", 5),
        "discretization": options.get("discretization", "none"),
        "discretization_bins": options.get("discretization_bins", 5),
        "target_encoder_cv": options.get("target_encoder_cv", 5),
        "max_categories": options.get("max_categories", 1000),
        "hashing_features": options.get("hashing_features", 256),
        "numeric_fill_value": options.get("numeric_fill_value", 0.0),
        "categorical_fill_value": options.get("categorical_fill_value", "missing"),
        "missing_indicators": options.get("missing_indicators", False),
        "row_normalization": options.get("row_normalization", "none"),
        "numeric_transform": options.get("numeric_transform", "none"),
        "power_method": options.get("power_method", "yeo-johnson"),
        "quantile_output": options.get("quantile_output", "uniform"),
        "quantile_n_quantiles": options.get("quantile_n_quantiles", 100),
        "clip_quantile": options.get("clip_quantile", 0.0),
        "min_category_frequency": options.get("min_category_frequency", 1),
        "feature_extraction": options.get("feature_extraction", "none"),
        "polynomial_degree": options.get("polynomial_degree", 2),
        "polynomial_interaction_only": options.get("polynomial_interaction_only", False),
        "feature_components": options.get("feature_components", 2),
        "random_state": random_state,
    }
    if settings["numeric_imputation"] not in {"mean", "median", "most_frequent", "constant", "knn", "iterative"}:
        raise ValueError("numeric_imputation must be mean, median, most_frequent, constant, knn, or iterative.")
    if settings["categorical_imputation"] not in {"most_frequent", "constant"}:
        raise ValueError("categorical_imputation must be most_frequent or constant.")
    if settings["scaling"] not in {"auto", "none", "standard", "minmax", "robust", "maxabs"}:
        raise ValueError("scaling must be auto, none, standard, minmax, robust, or maxabs.")
    if settings["encoding"] not in {"onehot", "ordinal", "target", "frequency", "count", "hashing"}:
        raise ValueError("encoding must be onehot, ordinal, target, frequency, count, or hashing.")
    if settings["discretization"] not in {"none", "uniform", "quantile", "kmeans"}:
        raise ValueError("discretization must be none, uniform, quantile, or kmeans.")
    if settings["row_normalization"] not in {"none", "l1", "l2", "max"}:
        raise ValueError("row_normalization must be none, l1, l2, or max.")
    if settings["numeric_transform"] not in {"none", "log1p", "signed_log1p", "power", "quantile"}:
        raise ValueError("numeric_transform must be none, log1p, signed_log1p, power, or quantile.")
    if settings["power_method"] not in {"yeo-johnson", "box-cox"}:
        raise ValueError("power_method must be yeo-johnson or box-cox.")
    if settings["quantile_output"] not in {"uniform", "normal"}:
        raise ValueError("quantile_output must be uniform or normal.")
    if settings["feature_extraction"] not in {"none", "polynomial", "pca", "truncated_svd"}:
        raise ValueError("feature_extraction must be none, polynomial, pca, or truncated_svd.")
    if type(settings["polynomial_interaction_only"]) is not bool:
        raise ValueError("polynomial_interaction_only must be a boolean.")
    if type(settings["missing_indicators"]) is not bool:
        raise ValueError("missing_indicators must be a boolean.")
    if not isinstance(settings["categorical_fill_value"], str) or len(settings["categorical_fill_value"]) > 128:
        raise ValueError("categorical_fill_value must be a string no longer than 128 characters.")
    numeric_fill = settings["numeric_fill_value"]
    if isinstance(numeric_fill, bool) or not isinstance(numeric_fill, (int, float)) or not np.isfinite(numeric_fill):
        raise ValueError("numeric_fill_value must be a finite number.")
    clip_quantile = settings["clip_quantile"]
    if isinstance(clip_quantile, bool) or not isinstance(clip_quantile, (int, float)) or not np.isfinite(clip_quantile) or not 0 <= clip_quantile < 0.5:
        raise ValueError("clip_quantile must be a finite number from 0 inclusive to 0.5 exclusive.")
    for key, minimum, maximum in (
        ("imputation_neighbors", 1, 20), ("imputation_max_iter", 1, 5),
        ("discretization_bins", 2, 64), ("target_encoder_cv", 2, 10),
        ("max_categories", 2, 1000), ("hashing_features", 8, MAX_TRANSFORMED_FEATURES),
        ("min_category_frequency", 1, 1000),
        ("quantile_n_quantiles", 10, 1000),
        ("polynomial_degree", 2, 3), ("feature_components", 1, 500),
    ):
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
            raise ValueError(f"{key} must be an integer from {minimum} to {maximum}.")

    scaling = settings["scaling"]
    if scaling == "auto":
        scaling = "standard" if scale else "none"
    if mode == "nonnegative":
        if settings["scaling"] not in {"auto", "minmax"}:
            raise ValueError("This estimator requires MinMax scaling; select Per estimator or Min-max.")
        if categorical and settings["encoding"] == "target":
            raise ValueError("Target encoding can produce negative values and is incompatible with non-negative estimators.")
        if categorical and settings["encoding"] == "ordinal":
            raise ValueError("Ordinal encoding uses -1 for unseen categories and is incompatible with non-negative estimators; use one-hot, frequency, or count encoding.")
        scaling = "minmax"
    if settings["encoding"] == "target" and evaluation_method in {
        "group_kfold", "stratified_group_kfold", "group_shuffle_split",
        "leave_one_group_out", "leave_p_groups_out", "time_series_split",
    }:
        raise ValueError("Target encoding uses internal cross-fitting and is unavailable for group or time-ordered evaluation.")
    if settings["encoding"] == "target" and categorical and not target_available:
        raise ValueError("Target encoding requires supervised training labels and is unavailable for this learning task.")
    numeric_steps = [("finite_values", FunctionTransformer(_finite_numeric, feature_names_out="one-to-one")),
                     ("imputer", _numeric_imputer(settings))]
    if settings["clip_quantile"] > 0:
        numeric_steps.append(("clipper", QuantileClipper(settings["clip_quantile"])))
    if settings["numeric_transform"] == "log1p":
        numeric_steps.append(("numeric_transform", FunctionTransformer(_safe_log1p, feature_names_out="one-to-one")))
    elif settings["numeric_transform"] == "signed_log1p":
        numeric_steps.append(("numeric_transform", FunctionTransformer(_signed_log1p, feature_names_out="one-to-one")))
    elif settings["numeric_transform"] == "power":
        numeric_steps.append(("numeric_transform", DomainPowerTransformer(
            method=settings["power_method"], standardize=False,
        )))
    elif settings["numeric_transform"] == "quantile":
        numeric_steps.append(("numeric_transform", BoundedQuantileTransformer(
            n_quantiles=settings["quantile_n_quantiles"],
            output_distribution=settings["quantile_output"],
            subsample=MAX_QUANTILE_TRANSFORM_ROWS, random_state=random_state,
        )))
    if mode == "categorical_nb":
        numeric_steps.append(("discretizer", KBinsDiscretizer(
            n_bins=settings["discretization_bins"], encode="ordinal",
            strategy=settings["discretization"] if settings["discretization"] != "none" else "quantile",
        )))
    elif settings["discretization"] != "none":
        numeric_steps.append(("discretizer", KBinsDiscretizer(
            n_bins=settings["discretization_bins"], encode="ordinal", strategy=settings["discretization"],
            subsample=200_000, random_state=random_state,
        )))
    elif mode != "nonnegative" and scaling != "none":
        scaler = {"standard": StandardScaler, "minmax": MinMaxScaler,
                  "robust": RobustScaler, "maxabs": MaxAbsScaler}[scaling]
        numeric_steps.append(("scaler", scaler()))
    if numeric and mode == "nonnegative":
        numeric_steps.append(("scaler", MinMaxScaler()))
    if numeric and settings["row_normalization"] != "none":
        numeric_steps.append(("row_normalizer", Normalizer(norm=settings["row_normalization"])))

    parts = []
    if numeric:
        parts.append(("numeric", Pipeline(numeric_steps), numeric))
    if categorical:
        category_steps = [
            ("string_categories", FunctionTransformer(_string_categories, feature_names_out="one-to-one")),
            ("imputer", SimpleImputer(
                strategy=settings["categorical_imputation"],
                fill_value=settings["categorical_fill_value"] if settings["categorical_imputation"] == "constant" else None,
                keep_empty_features=True,
            )),
        ]
        if mode == "categorical_nb" and settings["encoding"] not in {"ordinal", "onehot"}:
            raise ValueError("Categorical Naive Bayes requires ordinal or one-hot categorical encoding.")
        if settings["encoding"] == "target":
            if "shuffle" in signature(TargetEncoder).parameters:
                encoder = TargetEncoder(
                    cv=settings["target_encoder_cv"], shuffle=True,
                    random_state=random_state,
                )
            else:
                splitter_type = StratifiedKFold if task == "classification" else KFold
                splitter = splitter_type(
                    n_splits=settings["target_encoder_cv"], shuffle=True,
                    random_state=random_state,
                )
                encoder = TargetEncoder(cv=splitter)
        elif settings["encoding"] == "onehot":
            encoder = BoundedOneHotEncoder(
                handle_unknown="infrequent_if_exist" if settings["min_category_frequency"] > 1 else "ignore",
                min_frequency=settings["min_category_frequency"] if settings["min_category_frequency"] > 1 else None,
                max_categories=settings["max_categories"],
            )
        elif settings["encoding"] in {"frequency", "count"}:
            encoder = CategoryCountEncoder(strategy=settings["encoding"])
        elif settings["encoding"] == "hashing":
            encoder = CategoricalHashEncoder(n_features=settings["hashing_features"])
        else:
            encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        category_steps.append(("encode", encoder))
        parts.append(("categorical", Pipeline(category_steps), categorical))
    if settings["missing_indicators"]:
        parts.append((
            "missing_indicators", FixedMissingIndicator(numeric_count=len(numeric)),
            numeric + categorical,
        ))
    if not parts:
        raise ValueError("Assign at least one feature column as num or cat.")
    columns = ColumnTransformer(parts, sparse_threshold=0 if mode == "categorical_nb" else 0.3)
    steps = [("columns", columns)]
    extraction = settings["feature_extraction"]
    if extraction == "polynomial":
        steps.append(("feature_extraction", BoundedPolynomialFeatures(
            degree=settings["polynomial_degree"], interaction_only=settings["polynomial_interaction_only"],
            include_bias=False,
        )))
    elif extraction == "pca":
        steps.append(("feature_extraction", BoundedPCA(
            n_components=settings["feature_components"], random_state=random_state,
        )))
    elif extraction == "truncated_svd":
        steps.append(("feature_extraction", BoundedTruncatedSVD(
            n_components=settings["feature_components"], random_state=random_state,
        )))
    steps.append(("feature_space_guard", FeatureSpaceGuard()))
    return Pipeline(steps)


def make_feature_selector(settings, task, random_state=42):
    if settings is None:
        settings = {}
    if not isinstance(settings, dict):
        raise ValueError("feature_selection must be an object.")
    method = settings.get("method", "none")
    if method == "none":
        if set(settings) - {"method"}:
            raise ValueError("feature_selection with method 'none' cannot include other options.")
        return None
    allowed_settings = {
        "variance": {"method", "threshold"},
        "k_best": {"method", "k", "score"},
        "percentile": {"method", "percentile", "score"},
        "select_from_model": {"method", "max_features"},
        "rfe": {"method", "max_features", "step"},
        "fpr": {"method", "alpha", "score"},
        "fdr": {"method", "alpha", "score"},
        "fwe": {"method", "alpha", "score"},
    }
    if method not in allowed_settings:
        raise ValueError("Feature selection method must be none, variance, k_best, percentile, fpr, fdr, fwe, select_from_model, or rfe.")
    unsupported = set(settings) - allowed_settings[method]
    if unsupported:
        raise ValueError(f"Unsupported option(s) for feature selection method {method}: {', '.join(sorted(unsupported))}.")
    if method in {"k_best", "percentile", "fpr", "fdr", "fwe"}:
        score = settings.get("score", "f")
        if score not in {"f", "mutual_info", "chi2"}:
            raise ValueError("Feature selection score must be f, mutual_info, or chi2.")
        if score == "chi2" and task != "classification":
            raise ValueError("Chi-square feature selection is available only for classification.")
        if method in {"fpr", "fdr", "fwe"} and score == "mutual_info":
            raise ValueError("False-positive/FDR/FWE selection requires a score with p-values; mutual information does not provide them.")
        if task == "classification":
            from sklearn.feature_selection import chi2, f_classif, mutual_info_classif
            score_function = (
                chi2 if score == "chi2" else f_classif if score == "f"
                else partial(mutual_info_classif, random_state=random_state)
            )
        else:
            from sklearn.feature_selection import f_regression, mutual_info_regression
            score_function = f_regression if score == "f" else partial(mutual_info_regression, random_state=random_state)
        if method == "k_best":
            k = settings.get("k", 10)
            if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 500:
                raise ValueError("Feature selection k must be an integer from 1 to 500.")
            selector = SelectKBest(score_func=score_function, k=k)
            return NonnegativeFeatureSelector(selector) if score == "chi2" else selector
        if method == "percentile":
            percentile = settings.get("percentile", 20)
            if isinstance(percentile, bool) or not isinstance(percentile, int) or not 1 <= percentile <= 100:
                raise ValueError("Feature selection percentile must be an integer from 1 to 100.")
            selector = SelectPercentile(score_func=score_function, percentile=percentile)
            return NonnegativeFeatureSelector(selector) if score == "chi2" else selector
        alpha = settings.get("alpha", 0.05)
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not np.isfinite(alpha) or not 0 < alpha <= 1:
            raise ValueError("Feature selection alpha must be a finite number greater than 0 and at most 1.")
        selector_type = {"fpr": SelectFpr, "fdr": SelectFdr, "fwe": SelectFwe}[method]
        selector = selector_type(score_func=score_function, alpha=float(alpha))
        return NonnegativeFeatureSelector(selector) if score == "chi2" else NonemptyFeatureSelector(selector)
    if method == "variance":
        threshold = settings.get("threshold", 0.0)
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not np.isfinite(threshold) or threshold < 0:
            raise ValueError("Feature selection variance threshold must be a finite nonnegative number.")
        return VarianceThreshold(threshold=float(threshold))
    maximum = settings.get("max_features", 10)
    if isinstance(maximum, bool) or not isinstance(maximum, int) or not 1 <= maximum <= 200:
        raise ValueError("Feature selection max_features must be an integer from 1 to 200.")
    if method == "select_from_model":
        if task == "classification":
            model = ExtraTreesClassifier(n_estimators=MAX_SELECT_FROM_MODEL_TREES, max_depth=8,
                                         n_jobs=1, random_state=random_state)
        else:
            model = ExtraTreesRegressor(n_estimators=MAX_SELECT_FROM_MODEL_TREES, max_depth=8,
                                        n_jobs=1, random_state=random_state)
        return SelectFromModel(model, max_features=maximum, threshold=-np.inf)
    if method == "rfe":
        if task == "classification":
            model = LinearSVC(penalty="l1", dual=False, max_iter=500,
                              random_state=random_state)
        else:
            model = Lasso(alpha=0.01, max_iter=500, selection="cyclic")
        step = settings.get("step", 0.2)
        if isinstance(step, bool) or not isinstance(step, (int, float)) or not 0 < step <= 0.5:
            raise ValueError("Feature selection RFE step must be greater than 0 and at most 0.5.")
        return BoundedRFE(model, n_features_to_select=maximum, step=step)
    raise ValueError("Feature selection method must be none, variance, k_best, percentile, fpr, fdr, fwe, select_from_model, or rfe.")


def numeric_feature_matrix(frame, columns, transformer=None, options=None):
    if not columns:
        raise ValueError("Select at least one numeric feature column.")
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError("Dataset is missing required feature columns: " + ", ".join(map(str, missing)))

    raw = frame.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    fitted_transformer = transformer
    if fitted_transformer is None:
        fitted_transformer = make_preprocessor(columns, [], scale=True, options=options)
    matrix = fitted_transformer.fit_transform(raw) if transformer is None else fitted_transformer.transform(raw)
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    matrix = np.asarray(matrix, dtype=float)
    if not np.isfinite(matrix).all():
        raise ValueError("Dataset preprocessing produced non-finite numeric features.")
    return matrix, fitted_transformer
