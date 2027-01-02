"""Additional bounded estimator controls for algorithms with sparse metadata."""

import math


def _integer(default, label, minimum=1, maximum=None, help_text=None, nullable=False):
    schema = {"type": "integer", "default": default, "label": label, "minimum": minimum}
    if maximum is not None:
        schema["maximum"] = maximum
    if nullable:
        schema["nullable"] = True
    if help_text:
        schema["help"] = help_text
    return schema


def _number(default, label, minimum=0, maximum=None, exclusive=False, help_text=None, nullable=False):
    schema = {"type": "number", "default": default, "label": label, "minimum": minimum}
    if maximum is not None:
        schema["maximum"] = maximum
    if exclusive:
        schema["exclusive_minimum"] = True
    if nullable:
        schema["nullable"] = True
    if help_text:
        schema["help"] = help_text
    return schema


def _choice(default, label, options, help_text=None):
    schema = {"type": "string", "default": default, "label": label, "options": options}
    if help_text:
        schema["help"] = help_text
    return schema


def _integer_or_auto(default, label, minimum=1, help_text=None):
    schema = {"type": "integer_or_auto", "default": default, "label": label, "minimum": minimum}
    if help_text:
        schema["help"] = help_text
    return schema


def _count_fraction(default, label, default_mode, minimum=1, maximum=None,
                    nullable=False, native_options=None, help_text=None):
    schema = {
        "type": "count_fraction", "default": default, "default_mode": default_mode,
        "label": label, "minimum": minimum,
    }
    if maximum is not None:
        schema["maximum"] = maximum
    schema["fraction_maximum"] = 1.0
    schema["fraction_minimum"] = 0.0
    if nullable:
        schema["nullable"] = True
    if native_options:
        schema["native_options"] = list(native_options)
    if help_text:
        schema["help"] = help_text
    return schema


def _boolean(default, label, help_text=None):
    schema = {"type": "checkbox", "default": default, "label": label}
    if help_text:
        schema["help"] = help_text
    return schema


def _json(default, label, help_text=None, nullable=False):
    schema = {"type": "json", "default": default, "label": label}
    if nullable:
        schema["nullable"] = True
    if help_text:
        schema["help"] = help_text
    return schema


def _choice_list(default, label, options, minimum=2, maximum=4, option_labels=None, help_text=None):
    schema = {
        "type": "choice_list", "default": list(default), "label": label,
        "options": list(options), "minimum_items": minimum, "maximum_items": maximum,
    }
    if option_labels:
        schema["option_labels"] = dict(option_labels)
    if help_text:
        schema["help"] = help_text
    return schema


_TREE = {
    "min_samples_split": _count_fraction(2, "Minimum samples to split", "count", 2, 10000),
    "min_samples_leaf": _count_fraction(1, "Minimum samples per leaf", "count", 1, 10000),
    "min_weight_fraction_leaf": _number(0.0, "Minimum leaf weight", 0.0, 0.5),
    "min_impurity_decrease": _number(0.0, "Minimum impurity decrease", 0.0),
}
_FOREST = {
    **_TREE,
    "ccp_alpha": _number(0.0, "Cost-complexity pruning", 0.0),
    "oob_score": _boolean(False, "Out-of-bag score", "Requires bootstrap sampling."),
}
_BOOSTING = {
    "subsample": _number(1.0, "Subsample fraction", 0.0, 1.0, exclusive=True),
    "max_depth": _integer(3, "Maximum tree depth", 1, 64),
    "min_samples_split": _count_fraction(2, "Minimum samples to split", "count", 2, 10000),
    "min_samples_leaf": _count_fraction(1, "Minimum samples per leaf", "count", 1, 10000),
    "min_weight_fraction_leaf": _number(0.0, "Minimum leaf weight", 0.0, 0.5),
    "min_impurity_decrease": _number(0.0, "Minimum impurity decrease", 0.0),
    "max_features": _count_fraction(None, "Features per split", "none", 1, "features", nullable=True, native_options=["sqrt", "log2"]),
    "tol": _number(1e-4, "Convergence tolerance", 0.0, exclusive=True),
    "n_iter_no_change": {"type": "integer", "default": None, "label": "Early-stopping rounds (native default disables)", "minimum": 1, "maximum": 1000, "nullable": True},
    "validation_fraction": _number(0.1, "Early-stopping validation fraction", 0.0, 0.5, exclusive=True),
}
_MLP = {
    "tol": _number(1e-4, "Convergence tolerance", 0.0, exclusive=True),
    "early_stopping": _boolean(False, "Early stopping"),
    "validation_fraction": _number(0.1, "Validation fraction", 0.0, 0.5, exclusive=True),
    "n_iter_no_change": _integer(10, "No-improvement iterations", 1, 1000),
    "shuffle": _boolean(True, "Shuffle training samples"),
    "batch_size": _integer_or_auto("auto", "Batch size", 1),
    "learning_rate": _choice("constant", "SGD learning-rate schedule", ["constant", "invscaling", "adaptive"]),
    "power_t": _number(0.5, "Inverse-scaling power", 0.0, exclusive=True),
    "momentum": _number(0.9, "SGD momentum", 0.0, 1.0),
    "nesterovs_momentum": _boolean(True, "Nesterov momentum"),
    "beta_1": _number(0.9, "Adam beta 1", 0.0, 1.0),
    "beta_2": _number(0.999, "Adam beta 2", 0.0, 1.0),
    "epsilon": _number(1e-8, "Adam numerical stability", 0.0, exclusive=True),
}
_KERNEL = {
    "coef0": _number(0.0, "Kernel offset", -100.0, 100.0,
                     help_text="Used by polynomial and sigmoid kernels."),
    "shrinking": _boolean(True, "Shrinking heuristic"),
    "tol": _number(1e-3, "Convergence tolerance", 0.0, exclusive=True),
    "cache_size": _number(200.0, "Kernel cache (MiB)", 50.0, 512.0),
    "max_iter": _integer(-1, "Maximum iterations", -1, 10000),
}


# `default` is part of each schema so backend validation, UI reset, and factory
# defaults share one value. Only estimator-supported scalar parameters belong here.
PARAMETER_CATALOG = {
    "extra_tree_clf": {"criterion": _choice("gini", "Split criterion", ["gini", "entropy", "log_loss"]),
                       "splitter": _choice("random", "Splitter", ["best", "random"]),
                       "class_weight": _choice("none", "Class weighting", ["none", "balanced"]),
                       "max_depth": {**_integer(0, "Maximum depth (0 restores native None)", 1, 512), "default": None, "nullable": True},
                       "max_features": _count_fraction(1.0, "Features per split", "fraction", 1, "features", native_options=["sqrt", "log2", "all"]),
                       "ccp_alpha": _number(0.0, "Cost-complexity pruning", 0.0),
                       "max_leaf_nodes": _integer(None, "Maximum leaves (native default disables)", 1, 1000, nullable=True), **_TREE},
    "extra_tree_reg": {"criterion": _choice("squared_error", "Split criterion", ["squared_error", "friedman_mse", "absolute_error", "poisson"]),
                       "splitter": _choice("random", "Splitter", ["best", "random"]),
                       "max_depth": {**_integer(0, "Maximum depth (0 restores native None)", 1, 512), "default": None, "nullable": True},
                       "max_features": _count_fraction(1.0, "Features per split", "fraction", 1, "features", native_options=["sqrt", "log2", "all"]),
                       "ccp_alpha": _number(0.0, "Cost-complexity pruning", 0.0),
                       "max_leaf_nodes": _integer(None, "Maximum leaves (native default disables)", 1, 1000, nullable=True), **_TREE},
    "perceptron": {"penalty": _choice("none", "Penalty", ["none", "l2", "l1", "elasticnet"]),
                   "alpha": _number(0.0001, "Regularization strength", 0.0),
                   "class_weight": _choice("none", "Class weighting", ["none", "balanced"]),
                   "random_state": _integer(42, "Random state", 0, 2147483647),
                   "max_iter": _integer(1000, "Maximum iterations", 1, 10000),
                   "tol": _number(0.001, "Tolerance", 0.0),
                   "eta0": _number(1.0, "Initial learning rate", 0.0),
                   "l1_ratio": _number(0.15, "Elastic-net mixing", 0.0, 1.0),
                   "fit_intercept": _boolean(True, "Fit intercept"),
                   "early_stopping": _boolean(False, "Early stopping"),
                   "validation_fraction": _number(0.1, "Validation fraction", 0.0, 0.5, exclusive=True),
                   "n_iter_no_change": _integer(5, "No-improvement iterations", 1, 1000),
                   "shuffle": _boolean(True, "Shuffle training samples")},
    "nearest_centroid": {"metric": _choice("euclidean", "Distance metric", ["euclidean", "manhattan"]),
                         "priors": _choice("uniform", "Class prior probabilities", ["uniform", "empirical"]),
                         "shrink_threshold": _number(None, "Shrink threshold", 0.0, nullable=True)},
    "radius_neighbors_clf": {"radius": _number(1.0, "Neighborhood radius", 0.0, exclusive=True),
                             "metric": _choice("minkowski", "Distance metric", ["minkowski", "euclidean", "manhattan", "chebyshev", "cosine"]),
                             "weights": _choice("uniform", "Neighbor weights", ["uniform", "distance"]),
                             "algorithm": _choice("auto", "Neighbor search", ["auto", "ball_tree", "kd_tree", "brute"]),
                             "leaf_size": _integer(30, "Tree leaf size", 1, 256),
                             "p": _number(2.0, "Minkowski power", 1.0),
                             "outlier_label": _json(None, "Label for rows with no neighbors", nullable=True)},
    "radius_neighbors_reg": {"radius": _number(1.0, "Neighborhood radius", 0.0, exclusive=True),
                             "metric": _choice("minkowski", "Distance metric", ["minkowski", "euclidean", "manhattan", "chebyshev", "cosine"]),
                             "weights": _choice("uniform", "Neighbor weights", ["uniform", "distance"]),
                             "algorithm": _choice("auto", "Neighbor search", ["auto", "ball_tree", "kd_tree", "brute"]),
                             "leaf_size": _integer(30, "Tree leaf size", 1, 256),
                             "p": _number(2.0, "Minkowski power", 1.0)},
    "poisson_reg": {"alpha": _number(1.0, "L2 regularization", 0.0), "l1_ratio": _number(0.0, "L1 ratio", 0.0, 1.0), "solver": _choice("auto", "Solver", ["auto", "lbfgs"]), "max_iter": _integer(100, "Maximum iterations", 1, 10000), "tol": _number(0.0001, "Tolerance", 0.0, exclusive=True), "fit_intercept": _boolean(True, "Fit intercept")},
    "gamma_reg": {"alpha": _number(1.0, "L2 regularization", 0.0), "l1_ratio": _number(0.0, "L1 ratio", 0.0, 1.0), "solver": _choice("auto", "Solver", ["auto", "lbfgs"]), "max_iter": _integer(100, "Maximum iterations", 1, 10000), "tol": _number(0.0001, "Tolerance", 0.0, exclusive=True), "fit_intercept": _boolean(True, "Fit intercept")},
    "tweedie_reg": {"power": _number(0.0, "Tweedie power", -2.0, 3.0), "alpha": _number(1.0, "L2 regularization", 0.0), "l1_ratio": _number(0.0, "L1 ratio", 0.0, 1.0), "link": _choice("auto", "Link", ["auto", "identity", "log"]), "solver": _choice("auto", "Solver", ["auto", "lbfgs"]), "max_iter": _integer(100, "Maximum iterations", 1, 10000), "tol": _number(0.0001, "Tolerance", 0.0, exclusive=True), "fit_intercept": _boolean(True, "Fit intercept")},
    "quantile_reg": {"quantile": _number(0.5, "Quantile", 0.0, 1.0, exclusive=True, nullable=False), "alpha": _number(1.0, "Regularization strength", 0.0), "fit_intercept": _boolean(True, "Fit intercept"), "solver": _choice("highs", "Linear programming solver", ["highs", "highs-ds", "highs-ipm"])},
    "gaussian_process_clf": {
        "kernel": _choice("native", "Kernel", ["native", "rbf", "matern", "rational_quadratic", "dot_product", "constant", "white", "exp_sine_squared"], "Use the installed native default or one bounded single kernel; kernel sums/products and callable kernels are unavailable."),
        "kernel_parameters": _json({}, "Kernel parameters and finite bounds", "Allowed keys depend on the selected kernel. Bounds are two finite increasing positive numbers; arbitrary kernel objects and expressions are rejected."),
        "optimizer": _choice("fmin_l_bfgs_b", "Kernel optimizer", ["fmin_l_bfgs_b", "none"], "Only scikit-learn's supported built-in optimizer or disabled optimization is available."),
        "n_restarts_optimizer": _integer(0, "Optimizer restarts", 0, 3),
        "max_iter_predict": _integer(100, "Maximum prediction iterations", 1, 1000),
        "warm_start": _boolean(False, "Warm start"),
        "multi_class": _choice("one_vs_rest", "Multiclass strategy", ["one_vs_rest", "one_vs_one"]),
        "random_state": _integer(42, "Reproducibility seed", 0, 2147483647),
    },
    "gaussian_process_reg": {
        "kernel": _choice("native", "Kernel", ["native", "rbf", "matern", "rational_quadratic", "dot_product", "constant", "white", "exp_sine_squared"], "Use the installed native default or one bounded single kernel; kernel sums/products and callable kernels are unavailable."),
        "kernel_parameters": _json({}, "Kernel parameters and finite bounds", "Allowed keys depend on the selected kernel. Bounds are two finite increasing positive numbers; arbitrary kernel objects and expressions are rejected."),
        "alpha": _number(1e-10, "Diagonal noise / regularization", 0.0, help_text="Scalar diagonal regularization; vector-valued alpha is intentionally unavailable."),
        "optimizer": _choice("fmin_l_bfgs_b", "Kernel optimizer", ["fmin_l_bfgs_b", "none"], "Only scikit-learn's supported built-in optimizer or disabled optimization is available."),
        "n_restarts_optimizer": _integer(0, "Optimizer restarts", 0, 3),
        "normalize_y": _boolean(False, "Normalize target"),
        "random_state": _integer(42, "Reproducibility seed", 0, 2147483647),
    },
    "ransac_reg": {"min_samples": _count_fraction(None, "Minimum inlier samples", "none", 1, "training_samples", nullable=True), "residual_threshold": _number(None, "Inlier residual threshold (native automatic when null)", 0.0, nullable=True), "max_trials": _integer(100, "Maximum random trials", 1, 1000), "stop_probability": _number(0.99, "Stop probability", 0.0, 1.0, exclusive=True), "loss": _choice("absolute_error", "Residual loss", ["absolute_error", "squared_error"])},
    "theil_sen_reg": {"max_subpopulation": _integer(10000, "Maximum subpopulation", 1, 10000), "n_subsamples": {**_integer(0, "Subsamples (0 restores native None)", 1, 10000), "default": None, "nullable": True}, "max_iter": _integer(300, "Maximum iterations", 1, 1000), "tol": _number(0.001, "Tolerance", 0.0, exclusive=True), "fit_intercept": _boolean(True, "Fit intercept")},
    "categorical_id3": {
        "max_depth": _integer(0, "Maximum tree depth", 0, 1000),
        "min_gain": _number(0.0, "Minimum information gain", 0.0, 1.0),
    },
    "label_propagation": {
        "n_neighbors": _integer(7, "Neighbors", 1, 10000),
        "tol": _number(1e-3, "Convergence tolerance", 0.0, exclusive=True),
    },
    "label_spreading": {
        "n_neighbors": _integer(7, "Neighbors", 1, 10000),
        "tol": _number(1e-3, "Convergence tolerance", 0.0, exclusive=True),
    },
    "self_training": {
        "base_n_estimators": _integer(100, "Base forest trees", 1, 1000),
        "base_max_features": _choice("sqrt", "Base forest features", ["sqrt", "log2"]),
        "criterion": _choice("threshold", "Pseudo-label criterion", ["threshold", "k_best"]),
        "k_best": _integer(10, "Best-label candidates", 1, 10000),
    },
    "adaboost_clf": {"learning_rate": _number(1.0, "Learning rate", 0.0, exclusive=True)},
    "adaboost_reg": {
        "learning_rate": _number(1.0, "Learning rate", 0.0, exclusive=True),
        "loss": _choice("linear", "Loss", ["linear", "square", "exponential"]),
    },
    "dummy_clf": {"strategy": _choice("prior", "Prediction strategy", ["most_frequent", "prior", "stratified", "uniform", "constant"]),
                  "constant": _json(None, "Constant class label", nullable=True),
                  "random_state": _integer(42, "Reproducible random strategy seed", 0, 2147483647)},
    "dummy_reg": {"strategy": _choice("mean", "Prediction strategy", ["mean", "median", "quantile", "constant"]),
                  "quantile": _number(None, "Quantile", 0.0, 1.0, nullable=True),
                  "constant": _number(None, "Constant prediction", nullable=True)},
    "bagging_clf": {
        "max_samples": _count_fraction(None, "Samples per estimator", "none", 1, 1.0, nullable=True,
                                        help_text="None uses the full training sample, matching the installed scikit-learn default; choose Count or Fraction to override it."),
        "max_features": _count_fraction(1.0, "Features per estimator", "fraction", 1, 1.0),
        "bootstrap": _boolean(True, "Bootstrap samples"),
        "bootstrap_features": _boolean(False, "Bootstrap features"),
        "oob_score": _boolean(False, "Out-of-bag score"),
    },
    "bagging_reg": {
        "max_samples": _count_fraction(None, "Samples per estimator", "none", 1, 1.0, nullable=True,
                                        help_text="None uses the full training sample, matching the installed scikit-learn default; choose Count or Fraction to override it."),
        "max_features": _count_fraction(1.0, "Features per estimator", "fraction", 1, 1.0),
        "bootstrap": _boolean(True, "Bootstrap samples"),
        "bootstrap_features": _boolean(False, "Bootstrap features"),
        "oob_score": _boolean(False, "Out-of-bag score"),
    },
    "decision_tree_clf": {"splitter": _choice("best", "Splitter", ["best", "random"]),
                          "max_leaf_nodes": _integer(0, "Maximum leaves", 0, 1000),
                          "min_samples_leaf": _integer(1, "Minimum samples per leaf", 1, 10000), **_TREE},
    "decision_tree_reg": {"splitter": _choice("best", "Splitter", ["best", "random"]),
                          "max_leaf_nodes": _integer(0, "Maximum leaves", 0, 1000),
                          "min_samples_leaf": _integer(1, "Minimum samples per leaf", 1, 10000), **_TREE},
    "extra_trees_clf": {**_FOREST, "max_leaf_nodes": _integer(0, "Maximum leaves", 0, 1000),
                         "max_samples": _number(None, "Bootstrap sample fraction", 0.01, 1.0, nullable=True)},
    "extra_trees_reg": {**_FOREST, "max_leaf_nodes": _integer(0, "Maximum leaves", 0, 1000),
                         "max_samples": _number(None, "Bootstrap sample fraction", 0.01, 1.0, nullable=True)},
    "random_forest_clf": {**_FOREST, "max_leaf_nodes": _integer(0, "Maximum leaves", 0, 1000),
                           "max_samples": _number(None, "Bootstrap sample fraction", 0.01, 1.0, nullable=True)},
    "random_forest_reg": {**_FOREST, "max_leaf_nodes": _integer(0, "Maximum leaves", 0, 1000),
                           "max_samples": _number(None, "Bootstrap sample fraction", 0.01, 1.0, nullable=True)},
    "gradient_boosting_clf": {
        **_BOOSTING, "loss": _choice("log_loss", "Loss", ["log_loss", "exponential"]),
        "ccp_alpha": _number(0.0, "Pruning strength", 0.0),
        "max_leaf_nodes": _integer(0, "Maximum leaves", 0, 1000),
    },
    "gradient_boosting_reg": {
        **_BOOSTING, "loss": _choice("squared_error", "Loss", ["squared_error", "absolute_error", "huber", "quantile"]),
        "alpha": _number(0.9, "Huber/quantile loss level", 0.0, 1.0, exclusive=True),
        "ccp_alpha": _number(0.0, "Pruning strength", 0.0),
        "max_leaf_nodes": _integer(0, "Maximum leaves", 0, 1000),
    },
    "hist_gradient_boosting_clf": {
        "max_leaf_nodes": _integer(31, "Maximum leaves", 2, 256),
        "min_samples_leaf": _integer(20, "Minimum samples per leaf", 1, 10000),
        "l2_regularization": _number(0.0, "L2 regularization", 0.0),
        "max_bins": _integer(255, "Maximum bins", 2, 255),
        "max_features": _number(1.0, "Feature fraction", 0.01, 1.0),
        "early_stopping": _choice("auto", "Early stopping", ["auto", "True", "False"]),
        "scoring": _choice("loss", "Early-stopping score", ["loss", "accuracy", "balanced_accuracy", "roc_auc", "neg_log_loss"]),
        "max_depth": {"type": "integer", "default": None, "label": "Maximum tree depth (native default is unlimited)", "minimum": 1, "maximum": 512, "nullable": True},
        "tol": _number(1e-7, "Early-stopping tolerance", 0.0),
        "n_iter_no_change": _integer(10, "Early-stopping rounds", 1, 1000),
        "validation_fraction": _number(0.1, "Early-stopping validation fraction", 0.0, 0.5, exclusive=True),
        "class_weight": _choice("none", "Class weighting", ["none", "balanced"]),
    },
    "hist_gradient_boosting_reg": {
        "max_leaf_nodes": _integer(31, "Maximum leaves", 2, 256),
        "min_samples_leaf": _integer(20, "Minimum samples per leaf", 1, 10000),
        "l2_regularization": _number(0.0, "L2 regularization", 0.0),
        "max_bins": _integer(255, "Maximum bins", 2, 255),
        "max_features": _number(1.0, "Feature fraction", 0.01, 1.0),
        "early_stopping": _choice("auto", "Early stopping", ["auto", "True", "False"]),
        "scoring": _choice("loss", "Early-stopping score", ["loss", "r2", "neg_mean_squared_error", "neg_mean_absolute_error"]),
        "max_depth": {"type": "integer", "default": None, "label": "Maximum tree depth (native default is unlimited)", "minimum": 1, "maximum": 512, "nullable": True},
        "loss": _choice("squared_error", "Loss", ["squared_error", "absolute_error", "gamma", "poisson", "quantile"]),
        "quantile": _number(None, "Quantile loss level", 0.0, 1.0, exclusive=True, nullable=True),
        "tol": _number(1e-7, "Early-stopping tolerance", 0.0),
        "n_iter_no_change": _integer(10, "Early-stopping rounds", 1, 1000),
        "validation_fraction": _number(0.1, "Early-stopping validation fraction", 0.0, 0.5, exclusive=True),
    },
    "knn": {"algorithm": _choice("auto", "Search algorithm", ["auto", "ball_tree", "kd_tree", "brute"]),
            "leaf_size": _integer(30, "Tree leaf size", 1, 256),
            "metric_params": _json(None, "Distance metric parameters (JSON object or null)", nullable=True)},
    "knn_reg": {"algorithm": _choice("auto", "Search algorithm", ["auto", "ball_tree", "kd_tree", "brute"]),
                "leaf_size": _integer(30, "Tree leaf size", 1, 256),
                "metric_params": _json(None, "Distance metric parameters (JSON object or null)", nullable=True)},
    "logistic_regression": {
        "tol": _number(1e-4, "Convergence tolerance", 0.0, exclusive=True),
        "fit_intercept": _boolean(True, "Fit intercept"),
    },
    "linear_svc": {"penalty": _choice("l2", "Penalty", ["l1", "l2"]),
                   "loss": _choice("squared_hinge", "Loss", ["hinge", "squared_hinge"]),
                   "tol": _number(1e-4, "Convergence tolerance", 0.0, exclusive=True),
                   "max_iter": _integer(1000, "Maximum iterations", 1, 10000),
                   "multi_class": _choice("ovr", "Multiclass optimization", ["ovr", "crammer_singer"]),
                   "fit_intercept": _boolean(True, "Fit intercept"),
                   "dual": _choice("auto", "Dual formulation", ["auto", "True", "False"]),
                   "intercept_scaling": _number(1.0, "Intercept scaling", 0.01, 100.0)},
    "voting_clf": {
        "base_estimators": _choice_list(
            ["logistic_regression", "extra_trees_clf", "naive_bayes"], "Base estimators",
            ["logistic_regression", "random_forest_clf", "extra_trees_clf", "decision_tree_clf", "naive_bayes", "knn"],
            option_labels={"logistic_regression": "Logistic Regression", "random_forest_clf": "Random Forest", "extra_trees_clf": "Extra Trees", "decision_tree_clf": "Decision Tree", "naive_bayes": "Gaussian Naive Bayes", "knn": "KNN"},
            help_text="Choose 2–4 distinct non-ensemble classifiers. Nested ensembles and estimator objects are not accepted.",
        ),
        "weights": _json(None, "One non-negative weight per selected base estimator, or null", nullable=True),
        "n_neighbors": _integer(5, "KNN component neighbors", 1, "training_samples"),
    },
    "voting_reg": {
        "base_estimators": _choice_list(
            ["ridge_regression", "extra_trees_reg", "knn_reg"], "Base estimators",
            ["ridge_regression", "linear_regression", "extra_trees_reg", "random_forest_reg", "decision_tree_reg", "knn_reg"],
            option_labels={"ridge_regression": "Ridge", "linear_regression": "Linear Regression", "extra_trees_reg": "Extra Trees", "random_forest_reg": "Random Forest", "decision_tree_reg": "Decision Tree", "knn_reg": "KNN"},
            help_text="Choose 2–4 distinct non-ensemble regressors. Nested ensembles and estimator objects are not accepted.",
        ),
        "weights": _json(None, "One non-negative weight per selected base estimator, or null", nullable=True),
    },
    "stacking_clf": {
        "base_estimators": _choice_list(
            ["logistic_regression", "extra_trees_clf", "naive_bayes"], "Base estimators",
            ["logistic_regression", "random_forest_clf", "extra_trees_clf", "decision_tree_clf", "naive_bayes", "knn"],
            option_labels={"logistic_regression": "Logistic Regression", "random_forest_clf": "Random Forest", "extra_trees_clf": "Extra Trees", "decision_tree_clf": "Decision Tree", "naive_bayes": "Gaussian Naive Bayes", "knn": "KNN"},
            help_text="Choose 2–4 distinct non-ensemble classifiers. Each base model is fitted in every stacking fold.",
        ),
        "n_neighbors": _integer(5, "KNN component neighbors", 1, "training_samples"),
        "final_estimator": _choice("logistic_regression", "Final estimator", ["logistic_regression", "decision_tree_clf", "naive_bayes"]),
        "stack_method": _choice("auto", "Base estimator output", ["auto", "predict_proba", "decision_function", "predict"]),
    },
    "stacking_reg": {
        "base_estimators": _choice_list(
            ["ridge_regression", "extra_trees_reg", "knn_reg"], "Base estimators",
            ["ridge_regression", "linear_regression", "extra_trees_reg", "random_forest_reg", "decision_tree_reg", "knn_reg"],
            option_labels={"ridge_regression": "Ridge", "linear_regression": "Linear Regression", "extra_trees_reg": "Extra Trees", "random_forest_reg": "Random Forest", "decision_tree_reg": "Decision Tree", "knn_reg": "KNN"},
            help_text="Choose 2–4 distinct non-ensemble regressors. Each base model is fitted in every stacking fold.",
        ),
        "final_estimator": _choice("ridge_regression", "Final estimator", ["ridge_regression", "linear_regression", "decision_tree_reg"]),
    },
    "mlp_clf": {**_MLP, "max_fun": _integer(15000, "Maximum function calls", 1, 30000)},
    "mlp_reg": {**_MLP, "max_fun": _integer(15000, "Maximum function calls", 1, 30000),
                "loss": _choice("squared_error", "Regression loss", ["squared_error", "poisson"])},
    "svm": {**_KERNEL, "decision_function_shape": _choice("ovr", "Decision function shape", ["ovr", "ovo"]),
            "break_ties": _boolean(False, "Break multiclass ties")},
    "nu_svc": {**_KERNEL, "decision_function_shape": _choice("ovr", "Decision function shape", ["ovr", "ovo"]),
               "break_ties": _boolean(False, "Break multiclass ties")},
    "svr": dict(_KERNEL),
    "nu_svr": dict(_KERNEL),
    "one_class_svm": {**_KERNEL, "degree": _integer(3, "Polynomial degree", 1, 12),
                       "coef0": _number(0.0, "Kernel offset", -100.0, 100.0)},
    "linear_svr": {"epsilon": _number(0.0, "Epsilon", 0.0),
                   "tol": _number(1e-4, "Convergence tolerance", 0.0, exclusive=True),
                   "max_iter": _integer(1000, "Maximum iterations", 1, 10000),
                   "loss": _choice("epsilon_insensitive", "Loss", ["epsilon_insensitive", "squared_epsilon_insensitive"]),
                   "dual": _choice("auto", "Dual optimization", ["auto", "True", "False"]),
                   "fit_intercept": _boolean(True, "Fit intercept"),
                   "intercept_scaling": _number(1.0, "Intercept scaling", 0.01, 100.0)},
    "ridge_regression": {"alpha": _number(1.0, "L2 strength", 0.0),
                         "solver": _choice("auto", "Solver", ["auto", "svd", "cholesky", "lsqr", "sparse_cg", "sag", "saga", "lbfgs"]),
                         "fit_intercept": _boolean(True, "Fit intercept"),
                         "copy_X": _boolean(True, "Copy transformed training matrix", "When false, the estimator may overwrite only its fold-local transformed input."),
                         "tol": _number(1e-4, "Convergence tolerance", 0.0, exclusive=True),
                         "max_iter": {"type": "integer", "default": None, "label": "Maximum iterations (native default)", "minimum": 1, "maximum": 5000, "nullable": True},
                         "positive": _boolean(False, "Require positive coefficients"),
                         "random_state": _integer(42, "Reproducible solver seed", 0, 2147483647)},
    "bayesian_ridge": {"max_iter": _integer(300, "Maximum iterations", 1, 5000),
                       "tol": _number(0.001, "Convergence tolerance", 0.0, exclusive=True),
                       "alpha_1": _number(1e-6, "Alpha prior shape", 0.0, exclusive=True),
                       "alpha_2": _number(1e-6, "Alpha prior rate", 0.0, exclusive=True),
                       "lambda_1": _number(1e-6, "Lambda prior shape", 0.0, exclusive=True),
                       "lambda_2": _number(1e-6, "Lambda prior rate", 0.0, exclusive=True),
                       "alpha_init": _number(None, "Initial noise precision", 0.0, exclusive=True, nullable=True),
                       "lambda_init": _number(None, "Initial weight precision", 0.0, exclusive=True, nullable=True),
                       "compute_score": _boolean(False, "Compute log marginal likelihood per iteration"),
                       "fit_intercept": _boolean(True, "Fit intercept"),
                       "copy_X": _boolean(True, "Copy input features before fitting"),
                       "verbose": _boolean(False, "Show estimator convergence output")},
    "linear_regression": {"tol": _number(1e-6, "Convergence tolerance", 0.0),
                          "fit_intercept": _boolean(True, "Fit intercept"),
                          "copy_X": _boolean(True, "Copy transformed training matrix", "When false, the estimator may overwrite only its fold-local transformed input."),
                          "positive": _boolean(False, "Require positive coefficients")},
    "elastic_net": {"fit_intercept": _boolean(True, "Fit intercept"),
                    "copy_X": _boolean(True, "Copy transformed training matrix", "When false, the estimator may overwrite only its fold-local transformed input."),
                    "tol": _number(1e-4, "Convergence tolerance", 0.0, exclusive=True),
                    "positive": _boolean(False, "Require positive coefficients"),
                    "precompute": _boolean(False, "Precompute Gram matrix"),
                    "selection": _choice("cyclic", "Coordinate selection", ["cyclic", "random"]),
                    "random_state": _integer(42, "Reproducible random coordinate seed", 0, 2147483647)},
    "lasso": {"fit_intercept": _boolean(True, "Fit intercept"),
              "copy_X": _boolean(True, "Copy transformed training matrix", "When false, the estimator may overwrite only its fold-local transformed input."),
              "tol": _number(1e-4, "Convergence tolerance", 0.0, exclusive=True),
              "positive": _boolean(False, "Require positive coefficients"),
              "precompute": _boolean(False, "Precompute Gram matrix"),
              "selection": _choice("cyclic", "Coordinate selection", ["cyclic", "random"]),
              "random_state": _integer(42, "Reproducible random coordinate seed", 0, 2147483647)},
    "huber_reg": {"alpha": _number(0.0001, "L2 regularization", 0.0),
                  "fit_intercept": _boolean(True, "Fit intercept"),
                  "tol": _number(1e-5, "Convergence tolerance", 0.0, exclusive=True)},
    "sgd_clf": {"penalty": _choice("l2", "Penalty", ["l2", "l1", "elasticnet", "none"]),
                "alpha": _number(0.0001, "Regularization strength", 0.0),
                "learning_rate": _choice("optimal", "Learning rate schedule", ["constant", "optimal", "invscaling", "adaptive"]),
                "eta0": _number(0.01, "Initial learning rate", 0.0, exclusive=True),
                "tol": _number(1e-3, "Convergence tolerance", 0.0, exclusive=True),
                "average": _boolean(False, "Averaged SGD weights"),
                "l1_ratio": _number(0.15, "Elastic-net L1 share", 0.0, 1.0),
                "fit_intercept": _boolean(True, "Fit intercept"),
                "epsilon": _number(0.1, "Robust-loss threshold", 0.0, exclusive=True),
                "power_t": _number(0.5, "Inverse-scaling power", 0.0, exclusive=True),
                "early_stopping": _boolean(False, "Early stopping"),
                "validation_fraction": _number(0.1, "Early-stopping validation fraction", 0.0, 0.5, exclusive=True),
                "n_iter_no_change": _integer(5, "No-improvement epochs", 1, 1000),
                "shuffle": _boolean(True, "Shuffle training samples")},
    "sgd_reg": {"penalty": _choice("l2", "Penalty", ["l2", "l1", "elasticnet", "none"]),
                "alpha": _number(0.0001, "Regularization strength", 0.0),
                "learning_rate": _choice("invscaling", "Learning rate schedule", ["constant", "optimal", "invscaling", "adaptive"]),
                "eta0": _number(0.01, "Initial learning rate", 0.0),
                "tol": _number(1e-3, "Convergence tolerance", 0.0, exclusive=True),
                "average": _boolean(False, "Averaged SGD weights"),
                "l1_ratio": _number(0.15, "Elastic-net L1 share", 0.0, 1.0),
                "fit_intercept": _boolean(True, "Fit intercept"),
                "epsilon": _number(0.1, "Robust-loss threshold", 0.0, exclusive=True),
                "power_t": _number(0.25, "Inverse-scaling power", 0.0, exclusive=True),
                "early_stopping": _boolean(False, "Early stopping"),
                "validation_fraction": _number(0.1, "Early-stopping validation fraction", 0.0, 0.5, exclusive=True),
                "n_iter_no_change": _integer(5, "No-improvement epochs", 1, 1000),
                "shuffle": _boolean(True, "Shuffle training samples")},
    "polynomial_reg": {"fit_intercept": _boolean(True, "Fit intercept"),
                       "positive": _boolean(False, "Require positive coefficients")},
    "isolation_forest": {"max_samples": _choice("auto", "Maximum samples", ["auto", "128", "256", "512", "1024"]),
                         "contamination": _choice("auto", "Expected outlier fraction", ["auto", "0.01", "0.05", "0.1", "0.2", "0.3"]),
                         "max_features": _number(1.0, "Feature fraction", 0.01, 1.0),
                         "bootstrap": _boolean(False, "Bootstrap samples")},
    "local_outlier_factor": {"metric": _choice("minkowski", "Distance metric", ["minkowski", "euclidean", "manhattan", "chebyshev", "cosine"]),
                             "algorithm": _choice("auto", "Search algorithm", ["auto", "ball_tree", "kd_tree", "brute"]),
                             "leaf_size": _integer(30, "Tree leaf size", 1, 256),
                             "p": _number(2.0, "Minkowski power", 1.0, 10.0),
                             "contamination": _choice("auto", "Expected outlier fraction", ["auto", "0.05", "0.1", "0.2"])},
    "agglomerative": {"linkage": _choice("ward", "Linkage", ["ward", "complete", "average", "single"]),
                      "metric": _choice("euclidean", "Distance metric", ["euclidean", "manhattan", "cosine", "l1", "l2"])},
    "bayesian_gaussian_mixture": {"covariance_type": _choice("full", "Covariance type", ["full", "tied", "diag", "spherical"]),
                                  "init_params": _choice("kmeans", "Initialization strategy", ["kmeans", "k-means++", "random", "random_from_data"]),
                                  "max_iter": _integer(100, "Maximum iterations", 1, 1000),
                                  "n_init": _integer(1, "Initializations", 1, 20),
                                  "tol": _number(1e-3, "Convergence tolerance", 0.0),
                                  "reg_covar": _number(1e-6, "Covariance regularization", 0.0),
                                  "weight_concentration_prior_type": _choice("dirichlet_process", "Weight prior", ["dirichlet_process", "dirichlet_distribution"])},
    "gaussian_mixture": {"covariance_type": _choice("full", "Covariance type", ["full", "tied", "diag", "spherical"]),
                         "init_params": _choice("kmeans", "Initialization strategy", ["kmeans", "k-means++", "random", "random_from_data"]),
                         "max_iter": _integer(100, "Maximum iterations", 1, 1000),
                         "n_init": _integer(1, "Initializations", 1, 20),
                         "tol": _number(1e-3, "Convergence tolerance", 0.0),
                         "reg_covar": _number(1e-6, "Covariance regularization", 0.0)},
    "birch": {"threshold": _number(0.5, "Subcluster radius", 0.0, exclusive=True),
              "branching_factor": _integer(50, "Branching factor", 2, 512)},
    "dbscan": {"metric": _choice("euclidean", "Distance metric", ["euclidean", "manhattan", "cosine", "chebyshev", "minkowski"]),
               "p": _number(None, "Minkowski distance power", 1.0, nullable=True),
               "algorithm": _choice("auto", "Search algorithm", ["auto", "ball_tree", "kd_tree", "brute"]),
               "leaf_size": _integer(30, "Tree leaf size", 1, 256)},
    "hdbscan": {"metric": _choice("euclidean", "Distance metric", ["euclidean", "manhattan", "cosine"]),
                "alpha": _number(1.0, "Robust single-linkage alpha", 0.0, exclusive=True),
                "min_samples": _integer(None, "Core neighborhood size (native default derives from cluster size)", 1, "training_samples", nullable=True),
                "cluster_selection_epsilon": _number(0.0, "Cluster selection epsilon", 0.0),
                "max_cluster_size": _integer(None, "Maximum cluster size (native default disables)", 1, "training_samples", nullable=True),
                "allow_single_cluster": _boolean(False, "Allow a single cluster"),
                "cluster_selection_method": _choice("eom", "Cluster selection", ["eom", "leaf"])},
    "kmeans": {"algorithm": _choice("lloyd", "Center update algorithm", ["lloyd", "elkan"]),
               "init": _choice("k-means++", "Initialization", ["k-means++", "random"]),
               "n_init": _integer_or_auto("auto", "Initializations", help_text="Use the native 'auto' setting or any positive integer number of starts."), "max_iter": _integer(300, "Maximum iterations", 1, 2000),
               "tol": _number(1e-4, "Convergence tolerance", 0.0, exclusive=True)},
    "minibatch_kmeans": {"init": _choice("k-means++", "Initialization", ["k-means++", "random"]),
                         "init_size": _integer(None, "Initialization sample count (native default is data-dependent)", 1, "training_samples", nullable=True),
                         "batch_size": _integer(1024, "Batch size", 1, 10000),
                         "max_iter": _integer(100, "Maximum iterations", 1, 2000),
                         "n_init": _integer_or_auto("auto", "Initializations", help_text="Use the native 'auto' setting or any positive integer number of starts."),
                         "max_no_improvement": _integer(10, "No-improvement batches", 1, 1000),
                         "reassignment_ratio": _number(0.01, "Center reassignment ratio", 0.0, 1.0)},
    "mean_shift": {"bandwidth": _choice("auto", "Bandwidth", ["auto", "0.5", "1", "2", "5"]),
                   "bin_seeding": _boolean(False, "Use bin seeding"),
                   "cluster_all": _boolean(True, "Assign every sample to a cluster"),
                   "min_bin_freq": _integer(1, "Minimum bin frequency", 1, 10000)},
    "optics": {"metric": _choice("minkowski", "Distance metric", ["minkowski", "euclidean", "manhattan", "chebyshev", "cosine"]),
               "p": _number(2.0, "Minkowski distance power", 1.0),
               "eps": _number(None, "DBSCAN extraction radius", 0.0, nullable=True),
               "min_cluster_size": _count_fraction(None, "Minimum cluster size (native default disables)", "none", 2, "training_samples", nullable=True),
               "algorithm": _choice("auto", "Neighbor search", ["auto", "ball_tree", "kd_tree", "brute"]),
               "max_eps": _choice("auto", "Maximum neighborhood radius", ["auto", "0.5", "1", "2", "5"]),
               "cluster_method": _choice("xi", "Cluster extraction", ["xi", "dbscan"]),
               "xi": _number(0.05, "Xi steepness", 0.0, 1.0, exclusive=True),
               "predecessor_correction": _boolean(True, "Correct reachability predecessors")},
    "spectral_clustering": {"affinity": _choice("rbf", "Affinity", ["rbf", "nearest_neighbors"]),
                            "assign_labels": _choice("kmeans", "Label assignment", ["kmeans", "discretize", "cluster_qr"]),
                            "n_init": _integer(10, "Initializations", 1, 50),
                            "gamma": _number(1.0, "RBF kernel coefficient", 0.0, exclusive=True),
                            "n_neighbors": _integer(10, "Nearest-neighbor graph size", 1, 10000),
                            "eigen_solver": _choice("arpack", "Eigen solver", ["arpack", "lobpcg"]),
                            "eigen_tol": _choice("auto", "Eigenvalue tolerance", ["auto", "0.0", "0.0001", "0.001"])},
    "fast_ica": {"algorithm": _choice("parallel", "Algorithm", ["parallel", "deflation"]),
                 "whiten": _choice("unit-variance", "Whitening", ["unit-variance", "arbitrary-variance", "False"]),
                 "max_iter": _integer(200, "Maximum iterations", 1, 2000),
                 "tol": _number(1e-4, "Convergence tolerance", 0.0, exclusive=True),
                 "fun": _choice("logcosh", "Nonlinearity", ["logcosh", "exp", "cube"]),
                 "whiten_solver": _choice("svd", "Whitening solver", ["svd", "eigh"])},
    "kernel_pca": {"gamma": _choice("auto", "Kernel coefficient", ["auto", "0.1", "0.5", "1", "2"]),
                   "degree": _integer(3, "Polynomial degree", 1, 12),
                   "coef0": _number(1.0, "Kernel offset", -100.0, 100.0),
                   "max_iter": _integer(None, "ARPACK iterations (native default)", 1, 1000, nullable=True),
                   "alpha": _number(1.0, "Inverse transform regularization", 0.0),
                   "eigen_solver": _choice("auto", "Eigen solver", ["auto", "dense", "arpack", "randomized"]),
                   "fit_inverse_transform": _boolean(False, "Fit inverse transform"),
                   "remove_zero_eig": _boolean(False, "Remove zero eigenvalues"),
                   "iterated_power": _choice("auto", "Power iterations", ["auto", "3", "5", "7"])},
    "nmf": {"init": _choice("nndsvda", "Initialization", ["random", "nndsvd", "nndsvda", "nndsvdar"]),
            "shuffle": _boolean(False, "Shuffle coordinate updates"),
            "solver": _choice("cd", "Solver", ["cd", "mu"]),
            "max_iter": _integer(200, "Maximum iterations", 1, 2000),
            "alpha_W": _number(0.0, "W regularization", 0.0), "alpha_H": _number(0.0, "H regularization", 0.0),
            "l1_ratio": _number(0.0, "L1 regularization share", 0.0, 1.0),
            "beta_loss": _choice("frobenius", "Beta divergence", ["frobenius", "kullback-leibler", "itakura-saito"])},
    "pca": {"whiten": _boolean(False, "Whiten components"),
            "svd_solver": _choice("auto", "SVD solver", ["auto", "full", "covariance_eigh", "arpack", "randomized"]),
            "tol": _number(0.0, "SVD tolerance", 0.0),
            "iterated_power": _choice("auto", "Power iterations", ["auto", "3", "5", "7"]),
            "n_oversamples": _integer(10, "Randomized oversamples", 1, 100),
            "power_iteration_normalizer": _choice("auto", "Power normalizer", ["auto", "QR", "LU", "none"])},
    "truncated_svd": {"algorithm": _choice("randomized", "Algorithm", ["randomized", "arpack"]),
                      "n_iter": _integer(5, "Power iterations", 1, 20),
                      "n_oversamples": _integer(10, "Randomized oversamples", 1, 100),
                      "power_iteration_normalizer": _choice("auto", "Power normalizer", ["auto", "QR", "LU", "none"])},
    "tsne": {"early_exaggeration": _number(12.0, "Early exaggeration", 1.0, 100.0),
             "max_iter": _integer(1000, "Maximum iterations", 250, 5000),
             "min_grad_norm": _number(1e-7, "Minimum gradient norm", 0.0),
             "learning_rate": _choice("auto", "Learning rate", ["auto", "10", "50", "100", "200", "500", "1000"]),
             "metric": _choice("euclidean", "Distance metric", ["euclidean", "cosine", "manhattan"]),
             "init": _choice("pca", "Initialization", ["pca", "random"]),
             "method": _choice("barnes_hut", "Method", ["barnes_hut", "exact"]),
             "angle": _number(0.5, "Barnes-Hut angle", 0.0, 1.0),
             "n_iter_without_progress": _integer(300, "No-progress iterations", 1, 5000)},
    "lda": {"solver": _choice("svd", "Solver", ["svd", "lsqr", "eigen"]),
            "shrinkage": _json(None, "Covariance shrinkage (null, auto, or 0–1)", nullable=True),
            "covariance_estimator": _choice("none", "Covariance estimator", ["none", "ledoit_wolf", "oas", "empirical"]),
            "priors": _json(None, "Class priors (JSON array or null)", nullable=True),
            "n_components": {"type": "integer", "default": None, "label": "Discriminant components", "minimum": 1, "maximum": "classes_minus_one", "nullable": True},
            "store_covariance": _boolean(False, "Store fitted covariance"),
            "tol": _number(1e-4, "Singular-value tolerance", 0.0, exclusive=True)},
    "qda": {"solver": _choice("svd", "Solver", ["svd", "eigen"]),
            "shrinkage": _json(None, "Covariance shrinkage (null, auto, or 0–1)", nullable=True),
            "covariance_estimator": _choice("none", "Covariance estimator", ["none", "ledoit_wolf", "oas", "empirical"]),
            "priors": _json(None, "Class priors (JSON array or null)", nullable=True),
            "store_covariance": _boolean(False, "Store fitted covariance"),
            "tol": _number(1e-4, "Rank tolerance", 0.0, exclusive=True)},
}


def apply_parameter_catalog(metadata):
    """Merge supplemental controls without changing any existing defaults."""
    additions = PARAMETER_CATALOG.get(metadata.get("id"), {})
    algorithm_id = metadata.get("id")
    parameters = dict(metadata.get("parameters", metadata.get("default_parameters", {})))
    schemas = dict(metadata.get("parameter_schema", {}))
    if metadata.get("learning_paradigm") == "reinforcement":
        reinforcement_controls = {
            "exploration_strategy": {
                "default": "epsilon_greedy", "type": "string",
                "options": ["epsilon_greedy", "softmax"],
                "label": "Exploration strategy", "section": "Exploration",
            },
            "epsilon_min": {
                "default": 0.01, "type": "number", "minimum": 0, "maximum": 1,
                "label": "Minimum epsilon", "section": "Exploration",
                "requires": {"exploration_strategy": ["epsilon_greedy"]},
            },
            "epsilon_decay": {
                "default": 1.0, "type": "number", "minimum": 0,
                "exclusive_minimum": True, "maximum": 1,
                "label": "Per-episode epsilon decay", "section": "Exploration",
                "requires": {"exploration_strategy": ["epsilon_greedy"]},
            },
            "temperature": {
                "default": 1.0, "type": "number", "minimum": 0,
                "exclusive_minimum": True, "maximum": 100,
                "label": "Softmax temperature", "section": "Exploration",
                "requires": {"exploration_strategy": ["softmax"]},
            },
            "tie_breaking": {
                "default": "first", "type": "string",
                "options": ["first", "random"], "label": "Greedy tie handling",
                "section": "Exploration",
            },
        }
        for name, definition in reinforcement_controls.items():
            if name not in schemas:
                schema = dict(definition)
                parameters.setdefault(name, schema.pop("default"))
                schemas[name] = schema
    for name, definition in additions.items():
        if name in schemas:
            continue
        schema = dict(definition)
        if name in metadata.get("default_parameters", {}):
            schema.pop("default")
            parameters.setdefault(name, metadata["default_parameters"][name])
        else:
            parameters[name] = schema.pop("default")
        schemas[name] = schema
    # Keep public choices aligned to the installed scikit-learn API while
    # withholding callable/precomputed or estimator-object parameters that the
    # existing feature pipeline cannot represent safely.
    if algorithm_id in {"decision_tree_clf", "extra_trees_clf", "random_forest_clf"}:
        schemas.get("criterion", {}).update(options=["gini", "entropy", "log_loss"])
    if algorithm_id in {"decision_tree_reg", "extra_tree_reg", "extra_trees_reg", "random_forest_reg"}:
        # sklearn 1.10 deprecated this alias and normalizes it to squared_error;
        # it becomes unavailable in 1.11 and is not a distinct model behavior.
        schemas.get("criterion", {}).update(options=["squared_error", "absolute_error", "poisson"])
    if algorithm_id in {"bagging_clf", "bagging_reg"} and "oob_score" in schemas:
        schemas["oob_score"]["requires"] = {"bootstrap": [True]}
    if algorithm_id == "sgd_clf":
        schemas.get("loss", {}).update(options=["hinge", "log_loss", "modified_huber", "squared_hinge", "perceptron"])
    if algorithm_id == "logistic_regression":
        schemas["solver"].update(options=[
            "auto", "lbfgs", "liblinear", "newton-cg", "newton-cholesky",
            "newton-cd", "newton-cd-gram", "sag", "saga",
        ])
        schemas["solver"]["help"] = (
            "liblinear is deprecated in scikit-learn 1.10 and the installed estimator emits a removal warning; "
            "prefer saga or another supported solver for new configurations."
        )
    if algorithm_id == "sgd_reg":
        schemas.get("loss", {}).update(options=["squared_error", "huber", "epsilon_insensitive", "squared_epsilon_insensitive"])
    if algorithm_id in {"sgd_clf", "sgd_reg"}:
        schemas["l1_ratio"]["requires"] = {"penalty": ["elasticnet"]}
        schemas["power_t"]["requires"] = {"learning_rate": ["invscaling"]}
        schemas["epsilon"]["requires"] = {"loss": (["modified_huber"] if algorithm_id == "sgd_clf" else ["huber", "epsilon_insensitive", "squared_epsilon_insensitive"])}
        schemas["validation_fraction"]["requires"] = {"early_stopping": [True]}
    if algorithm_id in {"mlp_clf", "mlp_reg"}:
        schemas["learning_rate"]["requires"] = {"solver": ["sgd"]}
        schemas["power_t"]["requires"] = {"solver": ["sgd"], "learning_rate": ["invscaling"]}
        schemas["momentum"]["requires"] = {"solver": ["sgd"]}
        schemas["nesterovs_momentum"]["requires"] = {"solver": ["sgd"]}
        schemas["beta_1"]["requires"] = {"solver": ["adam"]}
        schemas["beta_2"]["requires"] = {"solver": ["adam"]}
        schemas["epsilon"]["requires"] = {"solver": ["adam"]}
        schemas["validation_fraction"]["requires"] = {"early_stopping": [True]}
        schemas["early_stopping"]["requires"] = {"solver": ["sgd", "adam"]}
    if algorithm_id == "mlp_reg" and "loss" in schemas:
        schemas["loss"].update(options=["squared_error", "poisson"])
    if algorithm_id == "ridge_regression":
        schemas["positive"]["requires"] = {"solver": ["lbfgs"]}
        schemas["max_iter"]["requires"] = {"solver": ["auto", "lsqr", "sparse_cg", "sag", "saga", "lbfgs"]}
    if algorithm_id in {"adaboost_clf", "adaboost_reg", "gradient_boosting_clf", "gradient_boosting_reg", "hist_gradient_boosting_clf", "hist_gradient_boosting_reg"}:
        if "learning_rate" in schemas:
            schemas["learning_rate"]["exclusive_minimum"] = True
    if algorithm_id in {"svm", "nu_svc", "svr", "nu_svr", "linear_svc", "linear_svr"}:
        if "C" in schemas:
            schemas["C"]["exclusive_minimum"] = True
    if algorithm_id in {"nu_svc", "nu_svr"}:
        schemas["nu"]["exclusive_minimum"] = True
    if algorithm_id in {"bayesian_ridge"}:
        for name in ("alpha_1", "alpha_2", "lambda_1", "lambda_2", "alpha_init", "lambda_init"):
            schemas[name]["exclusive_minimum"] = True
    if algorithm_id in {"mlp_clf", "mlp_reg"}:
        schemas["batch_size"]["maximum"] = 10_000
        for name in ("beta_1", "beta_2"):
            schemas[name]["exclusive_maximum"] = True
    if algorithm_id == "perceptron":
        schemas["validation_fraction"]["requires"] = {"early_stopping": [True]}
        schemas["l1_ratio"]["requires"] = {"penalty": ["elasticnet"]}
    if algorithm_id in {"dbscan", "optics"} and "p" in schemas:
        schemas["p"]["requires"] = {"metric": ["minkowski"]}
    if algorithm_id in {"radius_neighbors_clf", "radius_neighbors_reg"} and "p" in schemas:
        schemas["p"]["requires"] = {"metric": ["minkowski"]}
    if algorithm_id == "optics" and "min_cluster_size" in schemas:
        schemas["min_cluster_size"]["requires"] = {"cluster_method": ["xi"]}
    if algorithm_id == "optics" and "eps" in schemas:
        schemas["eps"]["requires"] = {"cluster_method": ["dbscan"]}
    if algorithm_id == "kernel_pca" and "coef0" in schemas:
        schemas["coef0"]["requires"] = {"kernel": ["poly", "sigmoid"]}
        schemas["max_iter"]["requires"] = {"eigen_solver": ["arpack"]}
    if algorithm_id == "minibatch_kmeans" and "init_size" in schemas:
        schemas["init_size"]["requires"] = {"init": ["k-means++", "random"]}
    if algorithm_id == "lda":
        schemas["shrinkage"]["requires"] = {"solver": ["lsqr", "eigen"]}
    if algorithm_id == "ridge_regression":
        schemas["positive"]["requires"] = {"solver": ["lbfgs"]}
    if algorithm_id == "gradient_boosting_reg":
        schemas["alpha"]["requires"] = {"loss": ["huber", "quantile"]}
    if algorithm_id == "hist_gradient_boosting_reg":
        schemas["quantile"]["requires"] = {"loss": ["quantile"]}
    if algorithm_id in {"hist_gradient_boosting_clf", "hist_gradient_boosting_reg"}:
        for name in ("tol", "n_iter_no_change", "validation_fraction", "scoring"):
            schemas[name]["requires"] = {"early_stopping": ["auto", "True"]}
    if algorithm_id in {"knn", "knn_reg"}:
        schemas["metric"].update(options=[
            "minkowski", "euclidean", "manhattan", "chebyshev", "cosine", "cityblock",
            "braycurtis", "canberra", "correlation", "dice", "hamming", "jaccard",
            "mahalanobis", "rogerstanimoto", "russellrao", "seuclidean",
            "sokalsneath", "sqeuclidean", "yule",
        ])
        schemas["p"]["requires"] = {"metric": ["minkowski"]}
        schemas["metric"]["help"] = (
            "Native string distance metrics. Callable, precomputed, geographic haversine, and NaN-only modes are omitted because MLBench transforms ordinary feature tables. Binary metrics interpret values as boolean; Mahalanobis and standardized Euclidean require metric_params."
        )
        schemas["metric_params"]["help"] = (
            "Optional JSON object passed to the native metric. Mahalanobis needs VI; seuclidean needs V."
        )
    if algorithm_id == "bernoulli_nb" and "binarize" in schemas:
        schemas["binarize"]["nullable"] = True
    # sklearn accepts integer counts and float fractions for these settings.
    # JSON has only one number type, so the UI carries an explicit mode tag.
    typed_names = {"min_samples_split", "min_samples_leaf"}
    if algorithm_id in {"decision_tree_clf", "decision_tree_reg", "gradient_boosting_clf", "gradient_boosting_reg"}:
        typed_names.add("max_features")
    if algorithm_id in {"random_forest_clf", "random_forest_reg", "extra_trees_clf", "extra_trees_reg", "bagging_clf", "bagging_reg"}:
        typed_names.update({"max_samples", "max_features"})
    for name in typed_names:
        if name not in schemas or name not in parameters:
            continue
        current = schemas[name]
        native_options = current.get("options")
        nullable = current.get("nullable", False) or parameters[name] is None
        if name == "max_features" and algorithm_id in {"random_forest_reg", "extra_trees_reg"}:
            nullable = True  # Native sklearn accepts None to select every feature.
        minimum = current.get("minimum", 1)
        maximum = current.get("maximum")
        mode = "none" if parameters[name] is None else (
            "native" if isinstance(parameters[name], str) else
            "fraction" if isinstance(parameters[name], float) else "count"
        )
        if isinstance(current, dict) and current.get("type") == "count_fraction":
            mode = current.get("default_mode", mode)
            native_options = current.get("native_options", native_options)
            nullable = current.get("nullable", nullable)
            minimum = current.get("minimum", minimum)
            maximum = current.get("maximum", maximum)
        old_maximum = current.get("maximum")
        count_maximum = ("features" if name == "max_features" else
                         "training_samples" if name == "max_samples" else old_maximum)
        count_minimum = max(1, int(minimum) if isinstance(minimum, int) else math.ceil(minimum))
        is_sample_constraint = name in {"min_samples_split", "min_samples_leaf"}
        fraction_minimum = 0 if is_sample_constraint else current.get("fraction_minimum", current.get("minimum", 0))
        fraction_maximum = (0.5 if name == "min_samples_leaf" else 1.0) if is_sample_constraint else current.get("fraction_maximum", old_maximum if isinstance(old_maximum, (int, float)) else 1.0)
        schemas[name] = {
            "type": "count_fraction", "label": current.get("label", name.replace("_", " ")),
            "default_mode": mode, "minimum": count_minimum, "help": current.get("help", "Select Count or Fraction; the distinction is preserved through JSON and saved experiments."),
            **({"maximum": count_maximum} if count_maximum is not None else {}),
            "fraction_maximum": fraction_maximum,
            "fraction_minimum": fraction_minimum,
            "fraction_exclusive_minimum": True if is_sample_constraint else current.get("fraction_exclusive_minimum", current.get("exclusive_minimum", True)),
            **({"nullable": True} if nullable else {}),
            **({"native_options": native_options} if native_options else {}),
        }
    if algorithm_id == "dummy_clf":
        schemas.setdefault("strategy", {}).update(options=["most_frequent", "prior", "stratified", "uniform", "constant"])
    if algorithm_id == "dummy_reg":
        schemas.setdefault("strategy", {}).update(options=["mean", "median", "quantile", "constant"])
    if algorithm_id == "sgd_reg":
        schemas.setdefault("loss", {}).update(options=["squared_error", "huber", "epsilon_insensitive", "squared_epsilon_insensitive"])
    if algorithm_id == "one_class_svm":
        schemas.setdefault("kernel", {}).update(options=["linear", "poly", "rbf", "sigmoid"])
    if algorithm_id == "kernel_pca":
        schemas.setdefault("kernel", {}).update(options=["linear", "poly", "rbf", "sigmoid", "cosine"])
        schemas["gamma"]["requires"] = {"kernel": ["poly", "rbf", "sigmoid"]}
        schemas["alpha"]["requires"] = {"fit_inverse_transform": [True]}
    if algorithm_id == "nmf" and "beta_loss" in schemas:
        schemas["beta_loss"]["requires"] = {"solver": ["mu"]}
    if algorithm_id in {"svm", "nu_svc", "svr", "nu_svr", "one_class_svm"}:
        # Precomputed is supported only by the supervised SVM execution path;
        # OneClassSVM remains on ordinary feature matrices.
        if algorithm_id in {"svm", "nu_svc", "svr", "nu_svr"} and "kernel" in schemas:
            schemas["kernel"].update(options=["linear", "poly", "rbf", "sigmoid", "precomputed"])
            schemas["kernel"]["help"] = (
                "Precomputed requires one Kernel sample ID column and finite numeric columns named "
                "kernel::<sample-id>, with one matching reference column per row. Assign these roles in the dataset table. "
                "The training matrix must be square and symmetric; ordinary preprocessing, feature selection, and permutation importance are unavailable."
            )
        if "coef0" in schemas:
            schemas["coef0"]["requires"] = {"kernel": ["poly", "sigmoid"]}
        if "degree" in schemas:
            schemas["degree"]["requires"] = {"kernel": ["poly"]}
        if "gamma" in schemas:
            schemas["gamma"]["requires"] = {"kernel": ["poly", "rbf", "sigmoid"]}
    if algorithm_id == "logistic_regression" and "l1_ratio" in schemas:
        schemas["l1_ratio"]["requires"] = {"penalty": ["elasticnet"]}
    if algorithm_id in {"extra_trees_clf", "extra_trees_reg", "random_forest_clf", "random_forest_reg"}:
        if "oob_score" in schemas:
            schemas["oob_score"]["requires"] = {"bootstrap": [True]}
    if algorithm_id in {"extra_trees_clf", "extra_trees_reg", "random_forest_clf", "random_forest_reg"} and "max_samples" in schemas:
        schemas["max_samples"]["requires"] = {"bootstrap": [True]}
    if algorithm_id == "agglomerative" and "metric" in schemas:
        schemas["metric"]["requires"] = {"linkage": ["complete", "average", "single"]}
    if algorithm_id in {"knn", "knn_reg", "local_outlier_factor"} and "p" in schemas:
        schemas["p"]["requires"] = {"metric": ["minkowski"]}
    if algorithm_id in {"mlp_clf", "mlp_reg"} and "max_fun" in schemas:
        schemas["max_fun"]["requires"] = {"solver": ["lbfgs"]}
    if algorithm_id in {"svm", "nu_svc"} and "break_ties" in schemas:
        schemas["break_ties"]["requires"] = {"decision_function_shape": ["ovr"]}
    if algorithm_id == "self_training":
        if "threshold" in schemas:
            schemas["threshold"]["requires"] = {"criterion": ["threshold"]}
            schemas["threshold"]["help"] = "Confidence cutoff used only when the pseudo-label criterion is threshold."
        if "k_best" in schemas:
            schemas["k_best"]["requires"] = {"criterion": ["k_best"]}
    if algorithm_id in {"sgd_clf", "sgd_reg"} and "eta0" in schemas:
        schemas["eta0"]["requires"] = {"learning_rate": ["constant", "invscaling", "adaptive"]}
    if algorithm_id == "dummy_reg" and "quantile" in schemas:
        schemas["quantile"]["requires"] = {"strategy": ["quantile"]}
    if algorithm_id == "dummy_clf" and "constant" in schemas:
        schemas["constant"]["requires"] = {"strategy": ["constant"]}
    if algorithm_id == "dummy_reg" and "constant" in schemas:
        schemas["constant"]["requires"] = {"strategy": ["constant"]}
    if algorithm_id in {"voting_clf", "stacking_clf"} and "n_estimators" in schemas:
        schemas["n_estimators"]["requires_any"] = {"base_estimators": ["random_forest_clf", "extra_trees_clf"]}
        schemas["n_estimators"]["help"] = "Tree count for each selected Random Forest or Extra Trees component."
    if algorithm_id in {"voting_clf", "stacking_clf"} and "n_neighbors" in schemas:
        schemas["n_neighbors"]["requires_any"] = {"base_estimators": ["knn"]}
        schemas["n_neighbors"]["help"] = "Neighbor count for the selected KNN classifier component."
    if algorithm_id in {"voting_reg", "stacking_reg"}:
        if "n_estimators" in schemas:
            schemas["n_estimators"]["requires_any"] = {"base_estimators": ["random_forest_reg", "extra_trees_reg"]}
            schemas["n_estimators"]["help"] = "Tree count for each selected Random Forest or Extra Trees component."
        if "n_neighbors" in schemas:
            schemas["n_neighbors"]["requires_any"] = {"base_estimators": ["knn_reg"]}
            schemas["n_neighbors"]["help"] = "Neighbor count for the selected KNN regressor component."
    if algorithm_id == "voting_clf":
        schemas["weights"]["help"] = "Provide one finite non-negative weight per selected base estimator; null gives equal weights."
    if algorithm_id == "voting_reg":
        schemas["weights"]["help"] = "Provide one finite non-negative weight per selected base estimator; null gives equal weights."
    if algorithm_id in {"stacking_clf", "stacking_reg"}:
        schemas["final_estimator"]["help"] = "Whitelisted native final estimator fitted on out-of-fold base-model outputs; nested ensembles are not accepted."
    if algorithm_id == "lda":
        schemas["covariance_estimator"]["requires"] = {"solver": ["lsqr", "eigen"]}
        schemas["covariance_estimator"]["help"] = "Safe choices: Ledoit-Wolf, OAS, or empirical covariance. Requires lsqr/eigen and cannot be combined with nonzero shrinkage."
        schemas["n_components"]["requires"] = {"solver": ["svd"]}
    if algorithm_id == "qda":
        schemas["covariance_estimator"]["requires"] = {"solver": ["eigen"]}
        schemas["covariance_estimator"]["help"] = "Safe choices: Ledoit-Wolf, OAS, or empirical covariance. Requires solver='eigen' and cannot be combined with nonzero shrinkage."

    solver_specific_names = {
        "solver", "penalty", "l1_ratio", "loss", "learning_rate", "power_t",
        "momentum", "nesterovs_momentum", "beta_1", "beta_2", "dual",
        "intercept_scaling", "batch_size", "early_stopping", "validation_fraction",
        "n_iter_no_change", "eta0", "epsilon", "average", "shrinkage",
        "reg_param", "covariance_estimator", "quantile", "scoring", "stack_method",
    }
    basic_names = {
        "n_estimators", "n_neighbors", "n_components", "n_clusters", "max_iter",
        "max_depth", "max_leaf_nodes", "C", "alpha", "criterion", "kernel",
        "activation", "hidden_layer_sizes", "learning_rate_init", "bootstrap",
        "strategy", "voting", "base_estimators", "final_estimator",
    }
    for name, schema in schemas.items():
        schema.setdefault("section", "Solver-specific" if name in solver_specific_names else "Basic" if name in basic_names else "Advanced")
    if algorithm_id == "spectral_clustering" and "n_neighbors" in schemas:
        schemas["n_neighbors"]["requires"] = {"affinity": ["nearest_neighbors"]}
    if algorithm_id == "spectral_clustering" and "gamma" in schemas:
        schemas["gamma"]["requires"] = {"affinity": ["rbf"]}
    descriptions = {
        "alpha": "Regularization or additive smoothing strength.",
        "n_estimators": "Number of component estimators or trees.",
        "n_neighbors": "Number of neighboring samples used for a prediction or graph.",
        "random_state": "Seed used by randomized steps for reproducible results.",
        "n_jobs": "Requested parallel workers; -1 requests all cores, but MLBench clamps the effective worker count to its configured estimator limit.",
        "max_iter": "Maximum number of optimization or fitting iterations.",
        "max_depth": "Maximum depth of each decision tree; zero means unlimited where supported.",
        "max_features": "Feature fraction or selection strategy considered by each estimator.",
        "min_samples_split": "Minimum samples required before a tree node can split.",
        "min_samples_leaf": "Minimum samples required in each terminal tree leaf.",
        "min_weight_fraction_leaf": "Minimum weighted sample fraction in a terminal leaf.",
        "min_impurity_decrease": "Minimum impurity reduction required for a tree split.",
        "ccp_alpha": "Non-negative cost-complexity pruning strength.",
        "tol": "Tolerance used to determine numerical convergence.",
        "fit_intercept": "Whether to fit an intercept term.",
        "positive": "Constrain fitted coefficients to be non-negative.",
        "criterion": "Function used to measure split quality.",
        "loss": "Loss function optimized during fitting.",
        "solver": "Numerical optimization method used by the estimator.",
        "penalty": "Regularization type applied to model coefficients.",
        "l1_ratio": "L1 share of elastic-net regularization, from zero to one.",
        "C": "Inverse regularization strength; smaller values regularize more strongly.",
        "gamma": "Kernel coefficient; use scale, auto, or a positive numeric value.",
        "degree": "Polynomial kernel or feature expansion degree.",
        "kernel": "Kernel or similarity function used by the estimator.",
        "metric": "Distance function used to compare samples.",
        "p": "Minkowski distance power; one is Manhattan and two is Euclidean.",
        "weights": "Uniform or distance-based neighbor contribution.",
        "bootstrap": "Sample training rows with replacement.",
        "oob_score": "Estimate generalization score from rows omitted by bootstrap samples.",
        "early_stopping": "Stop fitting when validation improvement stalls.",
        "validation_fraction": "Share of training data reserved for early stopping.",
        "n_iter_no_change": "Number of consecutive iterations without improvement before stopping.",
        "n_clusters": "Requested number of clusters.",
        "n_components": "Number of components, mixture parts, or output dimensions.",
        "perplexity": "Effective neighborhood size used by t-SNE.",
        "contamination": "Expected fraction of outliers, or automatic estimation.",
        "max_samples": "Maximum rows sampled for each estimator.",
        "max_bins": "Maximum number of bins used to discretize numeric features.",
        "threshold": "Decision or distance threshold used by the estimator.",
        "branching_factor": "Maximum subclusters retained by each Birch node.",
        "subsample": "Fraction of training rows used by each boosting stage.",
        "learning_rate": "Step size applied during iterative fitting.",
        "eta0": "Initial step size for the selected stochastic learning schedule.",
        "epsilon": "Insensitivity or robust-loss threshold, as defined by the estimator.",
        "tol": "Tolerance used to determine numerical convergence.",
    }
    for name, definition in schemas.items():
        if "label" not in definition:
            definition["label"] = name.replace("_", " ").capitalize()
        if "help" not in definition:
            definition["help"] = descriptions.get(name, f"Configure the estimator's {definition['label'].lower()}.")
        if definition.get("type") not in {"integer", "number"}:
            continue
        if "minimum" not in definition:
            if name in {"n_estimators", "n_neighbors", "n_components", "n_clusters", "min_samples", "min_cluster_size", "min_categories", "batch_size", "branching_factor", "max_iter", "max_bins", "max_leaf_nodes", "max_depth", "min_samples_split", "min_samples_leaf", "n_init", "k_best"}:
                definition["minimum"] = 0 if name in {"max_depth", "max_leaf_nodes"} else 1
            elif name == "n_jobs":
                definition["minimum"] = -1
            elif name == "random_state":
                definition["minimum"] = 0
            elif name in {"C", "gamma", "temperature", "eps", "nu"}:
                definition["minimum"] = 0
                definition["exclusive_minimum"] = True
            elif name == "learning_rate":
                definition["minimum"] = 0
                definition["exclusive_minimum"] = True
            elif name == "epsilon":
                definition["minimum"] = 1 if algorithm_id == "huber_reg" else 0
            elif name in {"alpha", "eta0", "tol", "var_smoothing", "ccp_alpha", "reg_covar", "l2_regularization"}:
                definition["minimum"] = 0
        if "maximum" not in definition:
            if name == "cv":
                definition["maximum"] = 10
            elif name == "n_estimators":
                definition["maximum"] = 1000
            elif name == "max_iter":
                definition["maximum"] = 5000
            elif name == "n_jobs":
                definition["maximum"] = 64
            elif name == "random_state":
                definition["maximum"] = 2147483647
            elif name in {"n_neighbors", "n_clusters", "min_samples", "min_cluster_size", "min_categories", "k_best"}:
                definition["maximum"] = "samples" if metadata.get("learning_paradigm") != "supervised" else "training_samples"
            elif name == "n_components":
                definition["maximum"] = "samples" if algorithm_id in {"gaussian_mixture", "bayesian_gaussian_mixture"} else "features"
            elif name == "reg_param" or name == "l1_ratio" or name == "nu":
                definition["maximum"] = 1
            elif name == "max_depth":
                definition["maximum"] = 512
            elif name in {"max_leaf_nodes", "max_bins"}:
                definition["maximum"] = 1000 if name == "max_leaf_nodes" else 255
        if name == "cv":
            definition["maximum"] = 10
    metadata["parameters"] = parameters
    metadata["parameter_schema"] = schemas
    return metadata
