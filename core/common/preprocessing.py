import numpy as np
import pandas as pd
from functools import partial
from inspect import signature
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest, SelectPercentile, VarianceThreshold
try:
    from sklearn.impute import IterativeImputer
except ImportError:  # scikit-learn 1.4–1.9 marks this estimator experimental.
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import (
    FunctionTransformer, KBinsDiscretizer, MaxAbsScaler, MinMaxScaler,
    OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler, TargetEncoder,
)
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.svm import LinearSVC
from sklearn.linear_model import Lasso
from sklearn.base import BaseEstimator, TransformerMixin


MAX_TRANSFORMED_FEATURES = 20_000
MAX_KNN_IMPUTER_ROWS = 2_500
MAX_ITERATIVE_IMPUTER_WORK = 200_000_000
MAX_SELECT_FROM_MODEL_TREES = 32
MAX_RFE_FEATURES = 200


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
        fill_value=0.0 if strategy == "constant" else None,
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
        "discretization_bins", "target_encoder_cv", "max_categories",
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
        "random_state": random_state,
    }
    if settings["numeric_imputation"] not in {"mean", "median", "most_frequent", "constant", "knn", "iterative"}:
        raise ValueError("numeric_imputation must be mean, median, most_frequent, constant, knn, or iterative.")
    if settings["categorical_imputation"] not in {"most_frequent", "constant"}:
        raise ValueError("categorical_imputation must be most_frequent or constant.")
    if settings["scaling"] not in {"auto", "none", "standard", "minmax", "robust", "maxabs"}:
        raise ValueError("scaling must be auto, none, standard, minmax, robust, or maxabs.")
    if settings["encoding"] not in {"onehot", "ordinal", "target"}:
        raise ValueError("encoding must be onehot, ordinal, or target.")
    if settings["discretization"] not in {"none", "uniform", "quantile", "kmeans"}:
        raise ValueError("discretization must be none, uniform, quantile, or kmeans.")
    for key, minimum, maximum in (
        ("imputation_neighbors", 1, 20), ("imputation_max_iter", 1, 5),
        ("discretization_bins", 2, 64), ("target_encoder_cv", 2, 10),
        ("max_categories", 2, 1000),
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

    parts = []
    if numeric:
        parts.append(("numeric", Pipeline(numeric_steps), numeric))
    if categorical:
        category_steps = [
            ("string_categories", FunctionTransformer(_string_categories, feature_names_out="one-to-one")),
            ("imputer", SimpleImputer(
                strategy=settings["categorical_imputation"],
                fill_value="missing" if settings["categorical_imputation"] == "constant" else None,
                keep_empty_features=True,
            )),
        ]
        if mode == "categorical_nb" and settings["encoding"] == "target":
            raise ValueError("Categorical Naive Bayes requires ordinal or one-hot categorical encoding, not target encoding.")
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
            encoder = BoundedOneHotEncoder(handle_unknown="ignore", max_categories=settings["max_categories"])
        else:
            encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        category_steps.append(("encode", encoder))
        parts.append(("categorical", Pipeline(category_steps), categorical))
    if not parts:
        raise ValueError("Assign at least one feature column as num or cat.")
    columns = ColumnTransformer(parts, sparse_threshold=0 if mode == "categorical_nb" else 0.3)
    return Pipeline([("columns", columns), ("feature_space_guard", FeatureSpaceGuard())])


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
    if method in {"k_best", "percentile"}:
        score = settings.get("score", "f")
        if score not in {"f", "mutual_info"}:
            raise ValueError("Feature selection score must be f or mutual_info.")
        if task == "classification":
            from sklearn.feature_selection import f_classif, mutual_info_classif
            score_function = f_classif if score == "f" else partial(mutual_info_classif, random_state=random_state)
        else:
            from sklearn.feature_selection import f_regression, mutual_info_regression
            score_function = f_regression if score == "f" else partial(mutual_info_regression, random_state=random_state)
        if method == "k_best":
            k = settings.get("k", 10)
            if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 500:
                raise ValueError("Feature selection k must be an integer from 1 to 500.")
            return SelectKBest(score_func=score_function, k=k)
        percentile = settings.get("percentile", 20)
        if isinstance(percentile, bool) or not isinstance(percentile, int) or not 1 <= percentile <= 100:
            raise ValueError("Feature selection percentile must be an integer from 1 to 100.")
        return SelectPercentile(score_func=score_function, percentile=percentile)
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
    raise ValueError("Feature selection method must be none, variance, k_best, percentile, select_from_model, or rfe.")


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
