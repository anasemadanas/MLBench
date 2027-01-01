// Shared, version-pinned scientific option explanations. Per-estimator support,
// defaults and accepted schema values are resolved from the live registry.
const ref = (path) => `https://scikit-learn.org/1.10/modules/${path}`;
const linear = ref("linear_model.html");
const svm = ref("svm.html");
const tree = ref("tree.html");

export const sharedSupervisedOptionGroups = Object.freeze([
  Object.freeze({ id: "logistic-solvers", category: "Solvers", parameter: "solver", parentIds: ["logistic_regression"],
    principle: "Selects the numerical optimizer for the regularized logistic objective. LBFGS is quasi-Newton; Newton methods use curvature; SAG/SAGA use stochastic average gradients; LIBLINEAR uses coordinate descent or trust-region Newton implementations.",
    compatibility: "LIBLINEAR is binary by itself and does not support multinomial loss; L1/elastic-net require SAGA; SAG/SAGA converge best with similarly scaled features. Supported penalties differ by solver and version.", library: "scikit-learn", version: "1.10.0", nativeDefault: "auto",
    values: Object.freeze(["auto", "lbfgs", "liblinear", "newton-cg", "newton-cholesky", "newton-cd", "newton-cd-gram", "sag", "saga"]),
    reference: linear }),
  Object.freeze({ id: "svc-kernels", category: "Kernels", parameter: "kernel", parentIds: ["svm", "nu_svc"],
    principle: "A kernel supplies inner products in an implicit feature space: linear x·z, polynomial (γx·z+r)^d, RBF exp(−γ||x−z||²), or sigmoid tanh(γx·z+r).",
    compatibility: "Precomputed mode requires a train Gram matrix and test-to-train kernel matrix with matching columns. Callable kernels are Python objects and are outside the safe JSON option contract.", library: "scikit-learn", version: "1.10.0", nativeDefault: "rbf",
    values: Object.freeze(["linear", "poly", "rbf", "sigmoid", "precomputed"]), reference: svm }),
  Object.freeze({ id: "cart-classification-criteria", category: "Split Criteria", parameter: "criterion", parentIds: ["decision_tree_clf", "extra_tree_clf", "random_forest_clf", "extra_trees_clf"],
    principle: "Gini and entropy/log-loss score class impurity; split selection chooses a partition with weighted child impurity reduction.",
    compatibility: "Criterion choices vary by estimator and installed version; ExtraTree and forest wrappers inherit base-tree constraints. Criterion does not change the estimator into ID3, C4.5 or CHAID.", library: "scikit-learn", version: "1.10.0", nativeDefault: "gini for DecisionTreeClassifier; verify each wrapper constructor",
    values: Object.freeze(["gini", "entropy", "log_loss"]), reference: tree }),
  Object.freeze({ id: "cart-regression-criteria", category: "Split Criteria", parameter: "criterion", parentIds: ["decision_tree_reg", "extra_tree_reg", "random_forest_reg", "extra_trees_reg"],
    principle: "Regression criteria minimize weighted child squared error, absolute error, or the estimator-specific Friedman improvement proxy; Poisson deviance applies to nonnegative count-like targets.",
    compatibility: "Poisson criterion requires nonnegative targets and positive total target mass. Wrapper availability follows the wrapped tree implementation.", library: "scikit-learn", version: "1.10.0", nativeDefault: "squared_error for DecisionTreeRegressor; verify each wrapper constructor",
    values: Object.freeze(["squared_error", "friedman_mse", "absolute_error", "poisson"]), reference: tree }),
  Object.freeze({ id: "tree-splitters", category: "Split Search", parameter: "splitter", parentIds: ["decision_tree_clf", "decision_tree_reg"],
    principle: "best evaluates candidate partitions and chooses the highest-improvement split; random samples candidate thresholds before selecting among them.",
    compatibility: "Exact search behavior depends on the estimator class; ExtraTree algorithms randomize candidate thresholds by design, which is distinct from CART's best splitter.", library: "scikit-learn", version: "1.10.0", nativeDefault: "best for DecisionTreeClassifier/Regressor",
    values: Object.freeze(["best", "random"]), reference: tree }),
  Object.freeze({ id: "sgd-losses", category: "Loss Functions", parameter: "loss", parentIds: ["sgd_clf", "sgd_reg"],
    principle: "The loss defines per-observation fit error and its gradient/subgradient; hinge targets margin classification, log loss targets probabilistic linear classification, and squared/absolute/Huber losses express distinct regression penalties.",
    compatibility: "Accepted loss names differ between SGDClassifier, SGDRegressor and Passive-Aggressive estimators; this group links only to matching schema parameters. Loss choice is not itself a separate algorithm ID.", library: "scikit-learn", version: "1.10.0", nativeDefault: "hinge for SGDClassifier; squared_error for SGDRegressor",
    values: Object.freeze(["hinge", "log_loss", "modified_huber", "squared_hinge", "perceptron", "squared_error", "huber", "epsilon_insensitive", "squared_epsilon_insensitive"]), reference: linear }),
  Object.freeze({ id: "sgd-schedules", category: "Learning-Rate Schedules", parameter: "learning_rate", parentIds: ["sgd_clf", "sgd_reg", "mlp_clf", "mlp_reg"],
    principle: "Schedules scale the update step over epochs/updates; constant fixes it, inverse scaling decays by time, adaptive reduces it after stalled progress, and optimal uses the estimator's data/regularization-derived rule.",
    compatibility: "Accepted schedules differ by estimator. `eta0`, `power_t`, and early-stopping settings are conditional on schedule and estimator; native defaults are class-specific.", library: "scikit-learn", version: "1.10.0", nativeDefault: "optimal for SGDClassifier; invscaling for SGDRegressor; constant for MLPClassifier/Regressor",
    values: Object.freeze(["constant", "optimal", "invscaling", "adaptive"]), reference: linear,
    references: Object.freeze([linear, ref("modules/neural_networks.html")] ) }),
  Object.freeze({ id: "naive-bayes-smoothing", category: "Additive Smoothing", parameter: "alpha", parentIds: ["multinomial_nb", "bernoulli_nb", "complement_nb", "categorical_nb"],
    principle: "Additive/Lidstone smoothing adds α pseudo-count mass to feature/category counts before normalization, preventing zero likelihoods for unseen events.",
    compatibility: "The exact count domain differs: token counts for Multinomial, binary counts for Bernoulli, per-feature category counts for Categorical. `force_alpha` and accepted numeric ranges are version-specific; custom MLBench Categorical Naive Bayes has its own contract.", library: "scikit-learn 1.10.0 and custom MLBench categorical implementation", version: "scikit-learn 1.10.0", nativeDefault: "α=1.0 for MultinomialNB/BernoulliNB/ComplementNB/CategoricalNB",
    values: Object.freeze(["alpha ≥ 0; scalar or feature-aligned array where estimator supports it"]), reference: ref("naive_bayes.html") }),
  Object.freeze({ id: "inverse-regularization-strength", category: "Regularization Strength", parameter: "C", parentIds: ["logistic_regression", "linear_svc", "svm", "linear_svr", "svr"],
    principle: "C weights data-fit loss relative to coefficient/margin regularization; smaller C applies stronger regularization in the corresponding SVM/logistic formulation.",
    compatibility: "C is positive and is not interchangeable numerically with alpha. Model-specific losses, multiclass formulations and solvers change optimization behavior.", library: "scikit-learn", version: "1.10.0", nativeDefault: "read per estimator from the installed constructor metadata",
    values: Object.freeze(["positive real; exact accepted range is the estimator schema/signature"]), reference: linear,
    references: Object.freeze([linear, svm]) }),
  Object.freeze({ id: "direct-regularization-strength", category: "Regularization Strength", parameter: "alpha", parentIds: ["ridge_classifier", "ridge_regression", "lasso", "elastic_net", "sgd_clf", "sgd_reg", "mlp_clf", "mlp_reg"],
    principle: "Alpha scales a penalty or prior-like shrinkage term; L1 yields coefficient sparsity and L2 shrinks squared coefficient norm. Its loss normalization is estimator-specific.",
    compatibility: "Do not equate alpha across estimators without matching objective scaling. Zero may be numerically discouraged for some estimators. Native default is read per installed class.", library: "scikit-learn", version: "1.10.0", nativeDefault: "read per estimator from the installed constructor metadata",
    values: Object.freeze(["nonnegative real; exact accepted range is the estimator schema/signature"]), reference: linear,
    references: Object.freeze([linear, ref("modules/neural_networks.html")]) }),
  Object.freeze({ id: "ridgecv-alpha-grid", category: "Regularization Search", parameter: "alphas", parentIds: ["ridge_classifier_cv"],
    principle: "RidgeClassifierCV evaluates a supplied candidate set of alpha penalty strengths and selects the value under its configured internal validation/GCV strategy.",
    compatibility: "`alphas` is a sequence of positive candidate strengths, not the fitted scalar `alpha` parameter. The validation mode and scoring affect selection semantics.", library: "scikit-learn", version: "1.10.0", nativeDefault: "(0.1, 1.0, 10.0)",
    values: Object.freeze(["positive real candidate sequence"]), reference: linear }),
  Object.freeze({ id: "elastic-net-mixing", category: "Regularization Mix", parameter: "l1_ratio", parentIds: ["elastic_net", "sgd_clf", "sgd_reg", "logistic_regression"],
    principle: "Interpolates between L1 and L2 penalty contributions; endpoints correspond to pure penalty forms when supported by that estimator.",
    compatibility: "Effective only with Elastic Net or a compatible penalty/solver combination; use values in [0,1] where the class contract permits. Native default is class-specific.", library: "scikit-learn", version: "1.10.0", nativeDefault: "read per estimator from the installed constructor metadata",
    values: Object.freeze(["real in [0,1] when accepted by the estimator"]), reference: linear }),
]);

const mappings = new Map();
for (const group of sharedSupervisedOptionGroups) for (const id of group.parentIds) {
  mappings.set(id, [...(mappings.get(id) || []), group.id]);
}
export const supervisedOptionMappings = Object.freeze(Object.fromEntries([...mappings].map(([id, groups]) => [id, Object.freeze(groups)])));
