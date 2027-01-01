"""Safe Gaussian-process kernel construction and workload guards."""

import math

from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    ConstantKernel,
    DotProduct,
    ExpSineSquared,
    Matern,
    RBF,
    RationalQuadratic,
    WhiteKernel,
)
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


MAX_GAUSSIAN_PROCESS_WORK = 2_000_000_000
MAX_GAUSSIAN_PROCESS_KERNEL_BYTES = 256 * 1024 * 1024
MAX_GAUSSIAN_PROCESS_PREDICTION_WORK = 100_000_000
KERNEL_KINDS = (
    "native", "rbf", "matern", "rational_quadratic", "dot_product",
    "constant", "white", "exp_sine_squared",
)
_KERNELS = {
    "rbf": (RBF, {"length_scale", "length_scale_bounds"}),
    "matern": (Matern, {"length_scale", "length_scale_bounds", "nu"}),
    "rational_quadratic": (
        RationalQuadratic,
        {"length_scale", "alpha", "length_scale_bounds", "alpha_bounds"},
    ),
    "dot_product": (DotProduct, {"sigma_0", "sigma_0_bounds"}),
    "constant": (ConstantKernel, {"constant_value", "constant_value_bounds"}),
    "white": (WhiteKernel, {"noise_level", "noise_level_bounds"}),
    "exp_sine_squared": (
        ExpSineSquared,
        {"length_scale", "periodicity", "length_scale_bounds", "periodicity_bounds"},
    ),
}


def validate_kernel_configuration(kernel, parameters):
    if kernel not in KERNEL_KINDS:
        raise ValueError(f"Gaussian-process kernel must be one of: {', '.join(KERNEL_KINDS)}.")
    if not isinstance(parameters, dict):
        raise ValueError("kernel_parameters must be an object.")
    allowed = _KERNELS.get(kernel, (None, set()))[1]
    unsupported = sorted(set(parameters) - allowed)
    if unsupported:
        raise ValueError(f"kernel_parameters for {kernel} do not support: {', '.join(unsupported)}.")
    for name, value in parameters.items():
        if name.endswith("_bounds"):
            if (not isinstance(value, (list, tuple)) or len(value) != 2
                    or any(isinstance(item, bool) or not isinstance(item, (int, float))
                           or not math.isfinite(float(item)) for item in value)
                    or value[0] <= 0 or value[1] <= value[0]):
                raise ValueError(f"{name} must contain two finite positive values in increasing order.")
        elif name == "nu":
            if isinstance(value, bool) or value not in {0.5, 1.5, 2.5}:
                raise ValueError("Matern nu must be 0.5, 1.5, or 2.5.")
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"kernel_parameters.{name} must be a finite number.")
        elif value < 0 or (name in {"length_scale", "alpha", "periodicity"} and value == 0):
            raise ValueError(f"kernel_parameters.{name} is outside its valid positive range.")


def build_kernel(kernel="native", parameters=None):
    parameters = dict(parameters or {})
    validate_kernel_configuration(kernel, parameters)
    if kernel == "native":
        return None
    constructor, _allowed = _KERNELS[kernel]
    return constructor(**parameters)


def gaussian_process_work(rows, features, class_count=1, multi_class="one_vs_rest",
                          optimizer="fmin_l_bfgs_b", restarts=0):
    rows, features = max(1, int(rows)), max(1, int(features))
    classes = max(1, int(class_count))
    class_models = 1
    if multi_class == "one_vs_rest":
        class_models = classes
    elif multi_class == "one_vs_one":
        class_models = max(1, classes * (classes - 1) // 2)
    optimizer_evaluations = 1 + (8 * (max(0, int(restarts)) + 1) if optimizer != "none" else 0)
    return int(class_models * (rows ** 3 + rows ** 2 * features) * optimizer_evaluations)


def validate_gaussian_process_work(rows, features, class_count=1, multi_class="one_vs_rest",
                                   optimizer="fmin_l_bfgs_b", restarts=0):
    rows, features = max(1, int(rows)), max(1, int(features))
    work = gaussian_process_work(rows, features, class_count, multi_class, optimizer, restarts)
    # The Cholesky factor and temporary kernel/solver matrices may coexist.
    kernel_bytes = rows * rows * 8 * 3
    if work > MAX_GAUSSIAN_PROCESS_WORK or kernel_bytes > MAX_GAUSSIAN_PROCESS_KERNEL_BYTES:
        raise ValueError(
            f"Gaussian-process estimated fit work ({work:,} operations) or kernel storage "
            f"({kernel_bytes:,} bytes) exceeds the safety limit. Reduce rows, transformed features, "
            "classes, optimizer restarts, or search/evaluation repeats."
        )
    return {"estimated_work": work, "kernel_bytes": kernel_bytes}


def validate_gaussian_process_prediction(training_rows, prediction_rows, features, class_count=1):
    work = max(1, int(training_rows)) * max(1, int(prediction_rows)) * max(1, int(features)) * max(1, int(class_count))
    if work > MAX_GAUSSIAN_PROCESS_PREDICTION_WORK:
        raise ValueError(
            f"Gaussian-process prediction workload ({work:,} kernel-feature operations) exceeds "
            f"the {MAX_GAUSSIAN_PROCESS_PREDICTION_WORK:,} operation safety limit. Reduce prediction rows."
        )


class GaussianProcessClassifierAdapter(ClassifierMixin, BaseEstimator):
    def __init__(self, kernel="native", kernel_parameters=None, optimizer="fmin_l_bfgs_b",
                 n_restarts_optimizer=0, max_iter_predict=100, warm_start=False,
                 random_state=42, multi_class="one_vs_rest"):
        self.kernel = kernel
        self.kernel_parameters = kernel_parameters
        self.optimizer = optimizer
        self.n_restarts_optimizer = n_restarts_optimizer
        self.max_iter_predict = max_iter_predict
        self.warm_start = warm_start
        self.random_state = random_state
        self.multi_class = multi_class

    def fit(self, X, y):
        validate_gaussian_process_work(
            X.shape[0], X.shape[1], len(set(y)), self.multi_class,
            self.optimizer, self.n_restarts_optimizer,
        )
        self.estimator_ = GaussianProcessClassifier(
            kernel=build_kernel(self.kernel, self.kernel_parameters),
            optimizer=None if self.optimizer == "none" else self.optimizer,
            n_restarts_optimizer=self.n_restarts_optimizer,
            max_iter_predict=self.max_iter_predict, warm_start=self.warm_start,
            random_state=self.random_state, multi_class=self.multi_class, n_jobs=1,
        )
        self.estimator_.fit(X, y)
        self.classes_ = self.estimator_.classes_
        self.n_features_in_ = self.estimator_.n_features_in_
        self.training_rows_ = int(X.shape[0])
        return self

    def _guard_prediction(self, X):
        validate_gaussian_process_prediction(self.training_rows_, X.shape[0], X.shape[1], len(self.classes_))

    def predict(self, X):
        self._guard_prediction(X)
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        self._guard_prediction(X)
        return self.estimator_.predict_proba(X)

    def predict_log_proba(self, X):
        self._guard_prediction(X)
        return self.estimator_.predict_log_proba(X)


class GaussianProcessRegressorAdapter(RegressorMixin, BaseEstimator):
    def __init__(self, kernel="native", kernel_parameters=None, alpha=1e-10,
                 optimizer="fmin_l_bfgs_b", n_restarts_optimizer=0,
                 normalize_y=False, random_state=42):
        self.kernel = kernel
        self.kernel_parameters = kernel_parameters
        self.alpha = alpha
        self.optimizer = optimizer
        self.n_restarts_optimizer = n_restarts_optimizer
        self.normalize_y = normalize_y
        self.random_state = random_state

    def fit(self, X, y):
        validate_gaussian_process_work(
            X.shape[0], X.shape[1], optimizer=self.optimizer,
            restarts=self.n_restarts_optimizer,
        )
        self.estimator_ = GaussianProcessRegressor(
            kernel=build_kernel(self.kernel, self.kernel_parameters), alpha=self.alpha,
            optimizer=None if self.optimizer == "none" else self.optimizer,
            n_restarts_optimizer=self.n_restarts_optimizer,
            normalize_y=self.normalize_y, random_state=self.random_state, n_jobs=1,
        )
        self.estimator_.fit(X, y)
        self.n_features_in_ = self.estimator_.n_features_in_
        self.training_rows_ = int(X.shape[0])
        return self

    def predict(self, X, return_std=False, return_cov=False):
        validate_gaussian_process_prediction(self.training_rows_, X.shape[0], X.shape[1])
        return self.estimator_.predict(X, return_std=return_std, return_cov=return_cov)
