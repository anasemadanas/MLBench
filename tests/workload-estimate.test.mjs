import assert from "node:assert/strict";
import test from "node:test";
import { estimateBenchmarkWorkload, estimateNonSupervisedWorkload } from "../static/js/utils/workload-estimate.mjs";

test("local estimate includes fold and ensemble work without a request", () => {
  const algorithms = [
    { id: "decision_tree_clf", default_parameters: {} },
    { id: "random_forest_clf", default_parameters: { n_estimators: 100 } },
  ];
  const estimate = estimateBenchmarkWorkload({
    algorithms, selected: ["decision_tree_clf", "random_forest_clf"],
    evaluationMethod: "stratified_kfold", folds: 5, rows: 100,
  });
  assert.deepEqual(estimate, { fitUnits: 505, outerSplits: 5, preprocessingWorkUnits: 0, explanationPredictionEvaluations: 0, exceedsLimit: false });
});

test("local search estimate uses the successive halving schedule and refit", () => {
  const estimate = estimateBenchmarkWorkload({
    algorithms: [{ id: "decision_tree_clf", default_parameters: {} }],
    selected: ["decision_tree_clf"], evaluationMethod: "kfold", folds: 3, rows: 60,
    optimization: {
      method: "successive_halving_grid", cv: 2, n_iter: 10,
      parameter_spaces: { decision_tree_clf: { max_depth: [1, 2, 3] } },
    },
  });
  assert.deepEqual(estimate, { fitUnits: 27, outerSplits: 3, preprocessingWorkUnits: 0, explanationPredictionEvaluations: 0, exceedsLimit: false });
});

test("local estimate includes Stacking out-of-fold base and meta fits", () => {
  const estimate = estimateBenchmarkWorkload({
    algorithms: [{ id: "stacking_clf", default_parameters: { cv: 5, n_estimators: 100 } }],
    selected: ["stacking_clf"], evaluationMethod: "holdout", rows: 100,
  });
  assert.deepEqual(estimate, { fitUnits: 613, outerSplits: 1, preprocessingWorkUnits: 0, explanationPredictionEvaluations: 0, exceedsLimit: false });
});

test("local estimates account for selected ensemble composition and covariance fits", () => {
  const algorithms = [
    { id: "voting_clf", default_parameters: { n_estimators: 4 }, parameters: {
      base_estimators: ["logistic_regression", "naive_bayes"],
    } },
    { id: "stacking_clf", default_parameters: { cv: 2, n_estimators: 4 }, parameters: {
      base_estimators: ["logistic_regression", "extra_trees_clf"],
    } },
    { id: "qda", default_parameters: { solver: "eigen" }, parameters: { covariance_estimator: "oas" } },
  ];
  assert.equal(estimateBenchmarkWorkload({ algorithms, selected: ["voting_clf"], rows: 40 }).fitUnits, 2);
  assert.equal(estimateBenchmarkWorkload({ algorithms, selected: ["stacking_clf"], rows: 40 }).fitUnits, 16);
  assert.equal(estimateBenchmarkWorkload({ algorithms, selected: ["qda"], rows: 40, targetClassCount: 3 }).fitUnits, 3);
  assert.equal(estimateBenchmarkWorkload({ algorithms, selected: ["stacking_clf"], rows: 40,
    optimization: { method: "grid_search", cv: 2, n_iter: 2, parameter_spaces: {
      stacking_clf: { n_estimators: [4, 6], base_estimators: [["logistic_regression", "extra_trees_clf"]] },
    } } }).fitUnits, 110);
});

test("local estimate includes feature selection and bounded preprocessing cost", () => {
  const estimate = estimateBenchmarkWorkload({
    algorithms: [{ id: "decision_tree_clf", default_parameters: {} }],
    selected: ["decision_tree_clf"], evaluationMethod: "kfold", folds: 3, rows: 100,
    featureSelection: { method: "rfe", step: 0.5 },
    preprocessing: { numeric_imputation: "knn", encoding: "onehot" },
    numericFeatures: 2, categoricalFeatures: 1,
  });
  assert.deepEqual(estimate, { fitUnits: 12, outerSplits: 3, preprocessingWorkUnits: 0.06, explanationPredictionEvaluations: 0, exceedsLimit: false });
});

test("RFE fit budget follows transformed width, selected count, and search multiplication", () => {
  const algorithms = [{ id: "decision_tree_clf", default_parameters: {} }];
  const base = {
    algorithms, selected: ["decision_tree_clf"], evaluationMethod: "holdout", rows: 100,
    numericFeatures: 10, preprocessing: { encoding: "ordinal" },
    featureSelection: { method: "rfe", max_features: 5, step: 0.5 },
  };
  assert.equal(estimateBenchmarkWorkload(base).fitUnits, 3);
  const searched = estimateBenchmarkWorkload({
    ...base, optimization: { method: "grid_search", cv: 2, n_iter: 1, parameter_spaces: {
      decision_tree_clf: { max_depth: [2] },
    } },
  });
  assert.equal(searched.fitUnits, 9, "two inner RFE fits, one search refit, each with two selector fits plus estimator fit");
});

test("local estimate signals preprocessing resource limits before submission", () => {
  const estimate = estimateBenchmarkWorkload({
    algorithms: [{ id: "decision_tree_clf", default_parameters: {} }],
    selected: ["decision_tree_clf"], evaluationMethod: "kfold", folds: 3, rows: 5000,
    preprocessing: { numeric_imputation: "knn" }, numericFeatures: 5,
  });
  assert.equal(estimate.exceedsLimit, true);
  assert.equal(estimate.preprocessingWorkUnits, null);
});

test("local estimate accounts for optional held-out permutation evaluation work", () => {
  const estimate = estimateBenchmarkWorkload({
    algorithms: [{ id: "decision_tree_clf", default_parameters: {} }],
    selected: ["decision_tree_clf"], evaluationMethod: "stratified_kfold", folds: 5, rows: 100,
    numericFeatures: 1, categoricalFeatures: 1, categoricalFeatureStats: [{ unique: 2, missing: false }],
    explainability: true,
  });
  assert.equal(estimate.explanationPredictionEvaluations, 1000);
  assert.equal(estimate.exceedsLimit, false);
});

test("local estimate exposes soft and hard workload boundaries and contributors", () => {
  const estimate = estimateBenchmarkWorkload({
    algorithms: [{ id: "random_forest_clf", default_parameters: { n_estimators: 10 } }],
    selected: ["random_forest_clf"], evaluationMethod: "kfold", folds: 2, rows: 50,
    softFitLimit: 10, hardFitLimit: 25, includeDetails: true,
  });
  assert.equal(estimate.fitUnits, 20);
  assert.equal(estimate.overSoftLimit, true);
  assert.equal(estimate.overHardLimit, false);
  assert.equal(estimate.exceedsLimit, false);
  assert.equal(estimate.contributors[0].id, "random_forest_clf");
});

test("Gaussian-process estimate includes multiclass cubic work, kernel memory, and search repeats", () => {
  const algorithms = [{ id: "gaussian_process_clf", cost_metadata: { level: "intrinsic" }, default_parameters: { optimizer: "none", multi_class: "one_vs_rest" } }];
  const base = estimateBenchmarkWorkload({
    algorithms, selected: ["gaussian_process_clf"], rows: 24, numericFeatures: 2,
    targetClassCount: 2, gaussianProcessWorkLimit: 30_000, includeDetails: true,
  });
  assert.equal(base.gaussianProcessWork, 29_952);
  assert.equal(base.gaussianProcessKernelBytes, 13_824);
  assert.equal(base.exceedsLimit, false);
  const searched = estimateBenchmarkWorkload({
    algorithms, selected: ["gaussian_process_clf"], rows: 24, numericFeatures: 2,
    targetClassCount: 2, gaussianProcessWorkLimit: 100_000,
    includeDetails: true,
    optimization: { method: "grid_search", cv: 2, n_iter: 2, parameter_spaces: { gaussian_process_clf: { random_state: [1, 2] } } },
  });
  assert.equal(searched.gaussianProcessWork, 149_760);
  assert.equal(searched.exceedsLimit, true);
  assert.ok(searched.warnings.some((warning) => /Gaussian processes/.test(warning)));
});

test("Polynomial Regression estimates expanded features, dense temporaries, interactions, and search work", () => {
  const algorithm = { id: "polynomial_reg", default_parameters: {
    degree: 2, include_bias: false, interaction_only: false,
  }, cost_metadata: { level: "configuration_dependent" } };
  const degreeFive = estimateBenchmarkWorkload({
    algorithms: [algorithm], selected: ["polynomial_reg"], rows: 10_000,
    numericFeatures: 20, includeDetails: true,
    algorithmParams: { polynomial_reg: { degree: 5, include_bias: false, interaction_only: false } },
  });
  assert.equal(degreeFive.polynomialExpandedFeatures, 53_129);
  assert.equal(degreeFive.polynomialExpansionBytes, 10_000 * 53_129 * 8 * 2);
  assert.ok(degreeFive.polynomialExpansionWork > 0);
  assert.equal(degreeFive.exceedsLimit, true);
  const interactions = estimateBenchmarkWorkload({
    algorithms: [algorithm], selected: ["polynomial_reg"], rows: 100, numericFeatures: 4,
    includeDetails: true,
    algorithmParams: { polynomial_reg: { degree: 3, include_bias: true, interaction_only: true } },
    optimization: { method: "grid_search", cv: 2, n_iter: 2,
      parameter_spaces: { polynomial_reg: { degree: [2, 3], interaction_only: [true, false] } } },
  });
  assert.equal(interactions.polynomialExpandedFeatures, 35);
  assert.ok(interactions.polynomialExpansionWork > 100 * 35 * 4);
  const categoricalWidth = (maxCategories) => estimateBenchmarkWorkload({
    algorithms: [algorithm], selected: ["polynomial_reg"], rows: 50, numericFeatures: 1,
    categoricalFeatures: 1, categoricalFeatureStats: [{ unique: 20, missing: false }],
    preprocessing: { encoding: "onehot", max_categories: maxCategories }, includeDetails: true,
    algorithmParams: { polynomial_reg: { degree: 2, include_bias: false, interaction_only: false } },
  });
  assert.equal(categoricalWidth(6).polynomialExpandedFeatures, 35);
  assert.equal(categoricalWidth(20).polynomialExpandedFeatures, 252);
});

test("precomputed SVM estimate counts kernel references and dense temporary storage", () => {
  const algorithms = [{ id: "svm", default_parameters: { kernel: "rbf", C: 1 } }];
  const estimate = estimateBenchmarkWorkload({
    algorithms, selected: ["svm"], algorithmParams: { svm: { kernel: "precomputed" } },
    evaluationMethod: "stratified_kfold", folds: 3, rows: 10,
    numericFeatures: 10, categoricalFeatures: 0, precomputedKernel: true,
    preprocessing: { scaling: "none", encoding: "onehot", discretization: "none" },
    gaussianProcessKernelBytesLimit: 10_000,
    includeDetails: true,
  });
  assert.ok(estimate.fitUnits > 0);
  assert.equal(estimate.preprocessingWorkUnits, 0);
  assert.equal(estimate.precomputedKernelBytes, 2400);
  assert.equal(estimate.exceedsLimit, false);
  assert.ok(estimate.warnings.some((warning) => /Precomputed SVM/.test(warning)));
});

test("Leave-P-Out estimates saturate just above the existing server split cap", () => {
  const estimate = estimateBenchmarkWorkload({
    algorithms: [{ id: "decision_tree_clf", default_parameters: {} }],
    selected: ["decision_tree_clf"], evaluationMethod: "leave_p_out", rows: 10_000, pOut: 3,
  });
  assert.equal(estimate.outerSplits, 201);
  assert.equal(estimate.exceedsLimit, true);
});

test("non-supervised workload estimates follow native auto initialization and expose pairwise limits", () => {
  const algorithms = [
    { id: "kmeans", default_parameters: { n_clusters: 3, max_iter: 20, n_init: "auto", init: "random" } },
    { id: "spectral_clustering", default_parameters: {} },
  ];
  const randomInit = estimateNonSupervisedWorkload({ algorithms, selected: ["kmeans"], rows: 10, features: 2 });
  assert.equal(randomInit.operations, 10 * 2 * 3 * 20 * 10);
  const pairwise = estimateNonSupervisedWorkload({
    algorithms, selected: ["spectral_clustering"], rows: 10_000, features: 4,
    operationLimit: 1_000_000, pairwiseBytesLimit: 1024,
  });
  assert.equal(pairwise.exceedsLimit, true);
  assert.equal(pairwise.pairwiseBytes, 10_000 ** 2 * 8 * 3);
});

test("non-supervised estimate includes configured preprocessing width and rejects bounded extraction overflow", () => {
  const algorithms = [{ id: "kmeans", default_parameters: { n_clusters: 3, max_iter: 20, n_init: 1 } }];
  const extracted = estimateNonSupervisedWorkload({
    algorithms, selected: ["kmeans"], rows: 100, features: 3,
    numericFeatures: 2, categoricalFeatures: 1,
    preprocessing: { encoding: "onehot", max_categories: 100, feature_extraction: "pca", feature_components: 2 },
  });
  assert.equal(extracted.exceedsLimit, false);
  assert.ok(extracted.operations > 100 * 2 * 3 * 20);
  const rejected = estimateNonSupervisedWorkload({
    algorithms, selected: ["kmeans"], rows: 100, features: 50,
    numericFeatures: 50, categoricalFeatures: 0,
    preprocessing: { feature_extraction: "polynomial", polynomial_degree: 3 },
  });
  assert.equal(rejected.exceedsLimit, true);
  assert.equal(rejected.preprocessingRejected, true);
});

test("hashing preprocessing uses bounded bucket width in local cost and expansion estimates", () => {
  const algorithms = [{ id: "kmeans", default_parameters: { n_clusters: 3, max_iter: 20, n_init: 1 } }];
  const hashed = estimateNonSupervisedWorkload({
    algorithms, selected: ["kmeans"], rows: 100, features: 3,
    numericFeatures: 2, categoricalFeatures: 1,
    preprocessing: { encoding: "hashing", hashing_features: 64 },
  });
  const ordinal = estimateNonSupervisedWorkload({
    algorithms, selected: ["kmeans"], rows: 100, features: 3,
    numericFeatures: 2, categoricalFeatures: 1,
    preprocessing: { encoding: "ordinal" },
  });
  assert.ok(hashed.operations > ordinal.operations);
  const polynomial = estimateBenchmarkWorkload({
    algorithms: [{ id: "decision_tree_clf", default_parameters: {} }], selected: ["decision_tree_clf"],
    rows: 100, numericFeatures: 2, categoricalFeatures: 1,
    preprocessing: { encoding: "hashing", hashing_features: 64, feature_extraction: "polynomial", polynomial_degree: 2 },
    includeDetails: true,
  });
  assert.equal(polynomial.memoryEstimateBytes, 100 * 2_277 * 8);
});
