"""Bounded native estimator choices for Voting and Stacking composites."""

from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.covariance import EmpiricalCovariance, LedoitWolf, OAS


CLASSIFIER_COMPONENTS = {
    "logistic_regression", "random_forest_clf", "extra_trees_clf",
    "decision_tree_clf", "naive_bayes", "knn",
}
REGRESSOR_COMPONENTS = {
    "ridge_regression", "linear_regression", "random_forest_reg",
    "extra_trees_reg", "decision_tree_reg", "knn_reg",
}
CLASSIFIER_FINAL_ESTIMATORS = {"logistic_regression", "decision_tree_clf", "naive_bayes"}
REGRESSOR_FINAL_ESTIMATORS = {"ridge_regression", "linear_regression", "decision_tree_reg"}


def create_covariance_estimator(name):
    constructors = {
        "ledoit_wolf": LedoitWolf,
        "oas": OAS,
        "empirical": EmpiricalCovariance,
    }
    if name in (None, "none"):
        return None
    if name not in constructors:
        raise ValueError("Unsupported covariance estimator choice.")
    return constructors[name]()


def create_ensemble_component(task, algorithm_id, n_estimators=100, n_neighbors=5, final=False):
    allowed = (
        CLASSIFIER_FINAL_ESTIMATORS if final else CLASSIFIER_COMPONENTS
    ) if task == "classification" else (
        REGRESSOR_FINAL_ESTIMATORS if final else REGRESSOR_COMPONENTS
    )
    if algorithm_id not in allowed:
        raise ValueError(f"Unsupported {task} ensemble component: {algorithm_id}.")

    constructors = {
        "logistic_regression": lambda: LogisticRegression(max_iter=2000),
        "random_forest_clf": lambda: RandomForestClassifier(n_estimators=n_estimators, random_state=42, n_jobs=1),
        "extra_trees_clf": lambda: ExtraTreesClassifier(n_estimators=n_estimators, random_state=42, n_jobs=1),
        "decision_tree_clf": lambda: DecisionTreeClassifier(random_state=42),
        "naive_bayes": GaussianNB,
        "knn": lambda: KNeighborsClassifier(n_neighbors=n_neighbors),
        "ridge_regression": Ridge,
        "linear_regression": LinearRegression,
        "random_forest_reg": lambda: RandomForestRegressor(n_estimators=n_estimators, random_state=42, n_jobs=1),
        "extra_trees_reg": lambda: ExtraTreesRegressor(n_estimators=n_estimators, random_state=42, n_jobs=1),
        "decision_tree_reg": lambda: DecisionTreeRegressor(random_state=42),
        "knn_reg": lambda: KNeighborsRegressor(n_neighbors=n_neighbors),
    }
    return constructors[algorithm_id]()
