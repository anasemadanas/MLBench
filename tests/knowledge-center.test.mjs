import assert from "node:assert/strict";
import test from "node:test";
import { readFile, access } from "node:fs/promises";
import { spawnSync } from "node:child_process";
import {
  KNOWLEDGE_VERSION, algorithmTopics, classificationArticleTopics, classificationSymbolDefinitions, classificationWorkedExamples, regressionArticleTopics, clusteringArticleTopics, dimensionalityReductionArticleTopics, anomalyDetectionArticleTopics, semiSupervisedArticleTopics, algorithmDifficulty, topics, guideTopics,
  demoDefinitions, datasetTutorials, selectableAlgorithms, validateKnowledgeCoverage, parameterExplanation,
  nativeEstimatorReference, formatKnowledgeValue, parameterDefaultDisclosure, knowledgeCatalogNeedsNativeDefaultRefresh, parameterOptionRecords, duplicateTopicIds, knowledgeCatalogIsFresh,
  groupKnowledgeCatalog, algorithmSupportStatus, parameterOptionStatus, parameterOptionDescription, unimplementedReferences,
  renderKnowledgeEntryHtml, knowledgeEntrySearchText, highlightKnowledgeText,
  educationalEntries, knowledgeCoverageCounts, categoryCoverage, matchesSupportFilter, knowledgeSupportStatuses,
} from "../static/js/knowledge-content.mjs";
import { bindKnowledgeSearch, bindKnowledgeViewTabs, buildKnowledgeCatalog, buildKnowledgeFullTextIndex, buildKnowledgeSearchIndex, buildKnowledgeTaxonomy, catalogEncyclopediaSections, catalogTaxonomyEntries, knowledgeCatalogCounts, knowledgeSearchExcerpt, layoutKnowledgeTaxonomyGraph, projectKnowledgeTaxonomy, searchKnowledgeCatalog } from "../static/js/knowledge-catalog.mjs";
import { sharedSupervisedOptionGroups, supervisedOptionMappings } from "../static/js/supervised-options.mjs";
import { encyclopediaSections, encyclopediaCounts, learningPaths, comparisonGuides, matchesEncyclopediaType, encyclopediaSearchText } from "../static/js/knowledge-encyclopedia.mjs";
import { supervisedEducationalArticles } from "../static/js/supervised-encyclopedia.mjs";
import { unsupervisedEducationalArticles } from "../static/js/unsupervised-encyclopedia.mjs";
import { paradigmEducationalArticles, paradigmScientificOptionDefinitions, paradigmCoverageCounts } from "../static/js/paradigm-encyclopedia.mjs";
import { advancedEducationalArticles, advancedScientificOptions } from "../static/js/advanced-encyclopedia.mjs";
import { filterLibraryEntries, libraryEntries, synchronizeLibraryImplementations } from "../static/js/knowledge-libraries.mjs";
import { renderDemo } from "../static/js/knowledge-demos.mjs";

const expectedIds = `q_learning sarsa expected_sarsa double_q_learning monte_carlo_control n_step_sarsa dyna_q linear_contrastive linear_autoencoder label_propagation label_spreading self_training adaboost_clf bagging_clf bernoulli_nb categorical_id3 categorical_naive_bayes categorical_nb complement_nb decision_tree_clf dummy_clf extra_tree_clf extra_trees_clf gaussian_process_clf gradient_boosting_clf hist_gradient_boosting_clf knn lda linear_svc logistic_regression mlp_clf multinomial_nb naive_bayes nearest_centroid nu_svc perceptron qda radius_neighbors_clf random_forest_clf sgd_clf stacking_clf svm voting_clf adaboost_reg bagging_reg bayesian_ridge decision_tree_reg dummy_reg elastic_net extra_tree_reg extra_trees_reg gamma_reg gaussian_process_reg gradient_boosting_reg hist_gradient_boosting_reg huber_reg knn_reg lasso linear_regression linear_svr mlp_reg nu_svr poisson_reg polynomial_reg quantile_reg radius_neighbors_reg random_forest_reg ransac_reg ridge_regression sgd_reg stacking_reg svr theil_sen_reg tweedie_reg voting_reg isolation_forest local_outlier_factor one_class_svm agglomerative bayesian_gaussian_mixture birch bisecting_kmeans dbscan gaussian_mixture hdbscan kmeans mean_shift minibatch_kmeans optics spectral_clustering fast_ica incremental_pca kernel_pca nmf pca truncated_svd tsne affinity_propagation ard_regression dictionary_learning elliptic_envelope factor_analysis gaussian_random_projection isomap isotonic_reg locally_linear_embedding minibatch_dictionary_learning orthogonal_matching_pursuit orthogonal_matching_pursuit_cv pls_regression ridge_classifier ridge_classifier_cv sgd_one_class_svm sparse_random_projection fuzzy_cmeans hdbscan_external pyclustering_cure pyclustering_rock pyclustering_bang`.split(" ");
expectedIds.push("xgboost_clf", "xgboost_reg", "lightgbm_clf", "lightgbm_reg", "catboost_clf", "catboost_reg", "ebm_clf", "ebm_reg");
expectedIds.push("pyod_hbos", "pyod_ecod", "pyod_cblof", "pyod_abod", "pyod_loda", "pyod_knn", "pyod_pca", "pyod_inne", "umap", "opentsne", "pacmap");
const optionalRuntimeIds = new Set(["xgboost_clf", "xgboost_reg", "lightgbm_clf", "lightgbm_reg", "catboost_clf", "catboost_reg", "ebm_clf", "ebm_reg", "fuzzy_cmeans", "hdbscan_external", "pyclustering_cure", "pyclustering_rock", "pyclustering_bang", "pyod_hbos", "pyod_ecod", "pyod_cblof", "pyod_abod", "pyod_loda", "pyod_knn", "pyod_pca", "pyod_inne", "umap", "opentsne", "pacmap"]);
const unknownIdsExcept = (...knownIds) => expectedIds.filter((id) => !knownIds.includes(id) && !optionalRuntimeIds.has(id)).sort();
const supervisedOptionIds = `adaboost_clf adaboost_reg bagging_clf bagging_reg gradient_boosting_clf gradient_boosting_reg hist_gradient_boosting_clf hist_gradient_boosting_reg stacking_clf stacking_reg voting_clf voting_reg ard_regression bayesian_ridge gamma_reg huber_reg linear_regression orthogonal_matching_pursuit orthogonal_matching_pursuit_cv perceptron poisson_reg polynomial_reg quantile_reg ransac_reg theil_sen_reg tweedie_reg knn knn_reg nearest_centroid radius_neighbors_clf radius_neighbors_reg lda qda gaussian_process_clf gaussian_process_reg categorical_naive_bayes naive_bayes nu_svr categorical_id3 dummy_clf dummy_reg isotonic_reg pls_regression`.split(" ");

test("the structured topic map covers every stable selectable algorithm exactly once", () => {
  assert.equal(KNOWLEDGE_VERSION, 6);
  assert.equal(expectedIds.length, 138);
  assert.equal(new Set(Object.keys(algorithmTopics)).size, 138);
  assert.deepEqual([...Object.keys(algorithmTopics)].sort(), [...expectedIds].sort());
  const result = validateKnowledgeCoverage(expectedIds.map((id) => ({ id })));
  assert.deepEqual(result, { ok: true, total: 138, missing: [], unknown: [], duplicates: [] });
  assert.deepEqual(duplicateTopicIds, []);
  assert.equal(Object.keys(algorithmDifficulty).length, 138);
  for (const entry of Object.values(topics)) {
    for (const field of ["title", "beginner", "advanced", "math", "objective", "workflow", "assumptions", "pros", "cons", "suitable", "unsuitable", "scaling", "missing", "categorical", "complexity", "mistakes", "example", "references"]) {
      assert.ok(entry[field] !== undefined, `${entry.title} missing ${field}`);
    }
  }
});

test("default provenance keeps MLBench effective values distinct from unverified native constructor defaults", () => {
  const native = parameterDefaultDisclosure({
    parameters: { value: null, enabled: false, count: 2, choices: ["a", "b"], scale: Infinity },
    implementation_metadata: { implementation: "native", library: "scikit-learn", installed_versions: { "scikit-learn": "1.10.0" }, native_constructor_defaults: { choices: ["native"] }, native_defaults_status: "verified" },
  }, "choices");
  assert.equal(native.effectiveLabel, "MLBench effective default (discovery)");
  assert.equal(native.value, '["a", "b"]');
  assert.match(native.nativeLabel, /Native constructor default: \["native"\].*scikit-learn 1\.10\.0/);
  assert.equal(parameterDefaultDisclosure({ parameters: { value: null }, implementation_metadata: { implementation: "native", library: "scikit-learn" } }, "value").value, "null");
  assert.equal(parameterDefaultDisclosure({ parameters: { enabled: false }, implementation_metadata: { implementation: "native" } }, "enabled").value, "false");
  assert.equal(parameterDefaultDisclosure({ parameters: { scale: Infinity }, implementation_metadata: { implementation: "native" } }, "scale").value, "∞ (native infinity)");
  assert.match(parameterDefaultDisclosure({ parameters: { alpha: 1 }, implementation_metadata: { implementation: "custom" } }, "alpha").nativeLabel, /not applicable/);
  assert.equal(parameterDefaultDisclosure({ parameters: { max_depth: 0 }, implementation_metadata: { implementation: "native", native_constructor_defaults: { max_depth: null }, native_defaults_status: "verified" } }, "max_depth").nativeLabel, "Native constructor default: null.");
  assert.equal(knowledgeCatalogNeedsNativeDefaultRefresh([{ implementation_metadata: { implementation: "native", library: "scikit-learn" } }]), true);
  assert.equal(knowledgeCatalogNeedsNativeDefaultRefresh([{ implementation_metadata: { implementation: "native", library: "scikit-learn", native_constructor_defaults: {}, native_defaults_status: "verified" } }]), false);
  assert.equal(knowledgeCatalogNeedsNativeDefaultRefresh([{ implementation_metadata: { implementation: "custom", library: "MLBench" } }]), false);
});

test("individual parameter options retain their own status, restriction reason, and type", () => {
  const records = parameterOptionRecords({
    options: ["fast", "legacy", "native", true],
    restricted_options: ["native"],
    unsupported_options: ["callable"],
    deprecated_options: ["legacy"],
    not_applicable_options: ["precomputed"],
    option_restrictions: { native: "requires a compatible kernel" },
  });
  assert.deepEqual(records.map(({ value, status }) => [value, status]), [
    ["fast", "supported"], ["legacy", "deprecated"], ["native", "supported with restrictions"], [true, "supported"],
    ["callable", "unsupported"], ["precomputed", "not applicable"],
  ]);
  assert.match(records.find((record) => record.value === "native").description, /requires a compatible kernel/);
});

test("scientific article coverage reports independent and family-shared runtime IDs explicitly", () => {
  const assignments = Object.entries(algorithmTopics);
  const counts = assignments.reduce((result, [, topic]) => ({ ...result, [topic]: (result[topic] || 0) + 1 }), {});
  const independentIds = assignments.filter(([, topic]) => counts[topic] === 1).map(([id]) => id);
  const sharedIds = assignments.filter(([, topic]) => counts[topic] > 1).map(([id]) => id);
  assert.equal(independentIds.length, 23);
  assert.equal(sharedIds.length, 115);
  assert.equal(Object.keys(counts).length, 49);
  assert.equal(Object.values(counts).filter((count) => count > 1).length, 26);
  const classificationIds = [
    "naive_bayes", "multinomial_nb", "bernoulli_nb", "complement_nb", "categorical_nb", "categorical_naive_bayes", "categorical_id3", "sgd_clf",
    "decision_tree_clf", "dummy_clf", "knn", "logistic_regression", "lda", "qda", "linear_svc", "nu_svc", "svm", "perceptron", "ridge_classifier", "ridge_classifier_cv", "gaussian_process_clf", "mlp_clf", "random_forest_clf", "extra_tree_clf", "extra_trees_clf", "bagging_clf", "adaboost_clf", "gradient_boosting_clf", "hist_gradient_boosting_clf", "voting_clf", "stacking_clf", "radius_neighbors_clf", "nearest_centroid",
  ];
  assert.equal(Object.keys(classificationArticleTopics).length, 37);
  for (const id of classificationIds) assert.ok(classificationArticleTopics[id], `${id} needs its own classification article`);
});

test("classification articles and the pre-existing independent articles have substantive scientific and usage fields", () => {
  const counts = Object.values(algorithmTopics).reduce((result, key) => ({ ...result, [key]: (result[key] || 0) + 1 }), {});
  const inheritedIndependent = Object.entries(algorithmTopics).filter(([, key]) => counts[key] === 1);
  const independentById = new Map(inheritedIndependent.filter(([id]) => !classificationArticleTopics[id] && !regressionArticleTopics[id] && !clusteringArticleTopics[id] && !dimensionalityReductionArticleTopics[id] && !anomalyDetectionArticleTopics[id] && !semiSupervisedArticleTopics[id]));
  for (const [id, key] of Object.entries(classificationArticleTopics)) independentById.set(id, key);
  for (const [id, key] of Object.entries(regressionArticleTopics)) independentById.set(id, key);
  for (const [id, key] of Object.entries(clusteringArticleTopics)) independentById.set(id, key);
  for (const [id, key] of Object.entries(dimensionalityReductionArticleTopics)) independentById.set(id, key);
  for (const [id, key] of Object.entries(anomalyDetectionArticleTopics)) independentById.set(id, key);
  for (const [id, key] of Object.entries(semiSupervisedArticleTopics)) independentById.set(id, key);
  const independent = [...independentById];
  assert.equal(independent.length, 138);
  for (const [id, key] of independent) {
    const article = topics[key];
    assert.ok(article.title.length >= 3 && article.beginner.length > 50 && article.advanced.length > 80, `${id} needs algorithm-specific prose`);
    assert.ok(article.math.length > 30 && article.objective.length > 20 && article.workflow.length >= 3, `${id} needs math/objective/workflow`);
    assert.ok(article.assumptions.length > 0 && article.pros.length > 0 && article.cons.length > 0 && article.complexity.length > 30, `${id} needs assumptions, tradeoffs and complexity`);
    assert.ok(article.scaling.length > 30 && article.missing.length > 30 && article.categorical.length > 30 && article.example.length > 30, `${id} needs preprocessing and worked/example guidance`);
    assert.ok(article.references.some((url) => /^https:\/\//.test(url)), `${id} needs an external scientific reference`);
    if (classificationArticleTopics[id] || regressionArticleTopics[id] || clusteringArticleTopics[id] || dimensionalityReductionArticleTopics[id] || anomalyDetectionArticleTopics[id] || semiSupervisedArticleTopics[id]) {
      assert.ok((article.symbols || classificationSymbolDefinitions[key])?.length > 35, `${id} needs explicit symbol definitions`);
      assert.ok((article.workedExample || classificationWorkedExamples[key] || article.example).length > 50, `${id} needs a small worked example`);
    }
  }
  assert.match(topics.polynomial.advanced, /two-stage composite/);
  assert.match(topics.polynomial.advanced, /PolynomialFeatures/);
  assert.match(topics.polynomial.advanced, /LinearRegression/);
  assert.match(topics.polynomial.advanced, /component defaults: PolynomialFeatures/);
  assert.match(topics.polynomial.advanced, /include_bias=true/);
  assert.match(topics.polynomial.advanced, /MLBench uses degree=2, include_bias=false/);
});

test("all 41 regression IDs resolve to independent mathematical articles and usage guides", () => {
  const expectedRegressionIds = [
    "linear_regression", "decision_tree_reg", "dummy_reg", "knn_reg", "radius_neighbors_reg", "ridge_regression", "lasso", "elastic_net", "bayesian_ridge", "ard_regression", "pls_regression", "isotonic_reg", "orthogonal_matching_pursuit", "orthogonal_matching_pursuit_cv", "huber_reg", "sgd_reg", "linear_svr", "nu_svr", "svr", "ransac_reg", "theil_sen_reg", "quantile_reg", "gamma_reg", "poisson_reg", "tweedie_reg", "polynomial_reg", "gaussian_process_reg", "mlp_reg", "random_forest_reg", "extra_tree_reg", "extra_trees_reg", "bagging_reg", "adaboost_reg", "gradient_boosting_reg", "hist_gradient_boosting_reg", "voting_reg", "stacking_reg", "xgboost_reg", "lightgbm_reg", "catboost_reg", "ebm_reg",
  ];
  assert.equal(Object.keys(regressionArticleTopics).length, 41);
  assert.deepEqual(Object.keys(regressionArticleTopics).sort(), expectedRegressionIds.sort());
  assert.equal(new Set(Object.values(regressionArticleTopics)).size, 41);
  for (const [id, key] of Object.entries(regressionArticleTopics)) {
    const article = topics[key];
    assert.ok(article, `${id} must resolve to its own article`);
    assert.ok(article.math.length > 40 && article.symbols?.length > 35, `${id} needs formula and symbol definitions`);
    assert.ok(article.workflow.length === 3 && article.workedExample?.length > 50, `${id} needs algorithm-specific use and worked example`);
    assert.ok(article.references.some((url) => /^https:\/\//.test(url)), `${id} needs a scientific/API reference`);
  }
});

test("all 18 clustering IDs resolve to distinct scientific articles with formulas, examples, and assignment contracts", () => {
  const expected = ["kmeans", "minibatch_kmeans", "bisecting_kmeans", "dbscan", "hdbscan", "hdbscan_external", "optics", "mean_shift", "agglomerative", "birch", "pyclustering_cure", "pyclustering_rock", "pyclustering_bang", "gaussian_mixture", "bayesian_gaussian_mixture", "spectral_clustering", "affinity_propagation", "fuzzy_cmeans"];
  assert.equal(Object.keys(clusteringArticleTopics).length, 18);
  assert.deepEqual(Object.keys(clusteringArticleTopics).sort(), expected.sort());
  assert.equal(new Set(Object.values(clusteringArticleTopics)).size, 18);
  for (const [id, key] of Object.entries(clusteringArticleTopics)) {
    const article = topics[key];
    assert.ok(article, `${id} must resolve to an independent article`);
    assert.ok(article.scientificFamily?.length > 15, `${id} needs its scientific family`);
    assert.ok(article.math.length > 40 && article.symbols?.length > 35, `${id} needs a formulation and symbol definitions`);
    assert.ok(article.workflow.length === 3 && article.workedExample?.length > 55, `${id} needs training, assignment, evaluation, and a small worked example`);
    assert.ok(article.complexity.length > 30 && article.references.some((url) => /^https:\/\//.test(url)), `${id} needs cost guidance and a source`);
  }
  assert.match(topics.cluster_kmeans.advanced, /Lloyd/);
  assert.match(topics.cluster_kmeans.complexity, /Elkan/);
  assert.match(topics.cluster_agglomerative.advanced, /Ward.*Euclidean/);
  assert.match(topics.cluster_dbscan.advanced, /core/);
  assert.match(topics.cluster_optics.advanced, /Xi/);
  assert.match(topics.cluster_hdbscan.objective, /stability/);
  assert.match(topics.cluster_gmm.advanced, /Expectation-Maximization/);
  assert.match(topics.cluster_graph_spectral.math, /L_sym/);
  assert.match(topics.cluster_affinity.symbols, /responsibility.*availability/);
});

test("all 17 dimensionality-reduction IDs resolve to independent scientific articles and usage guides", () => {
  const expected = ["pca", "kernel_pca", "incremental_pca", "factor_analysis", "dictionary_learning", "minibatch_dictionary_learning", "tsne", "isomap", "locally_linear_embedding", "truncated_svd", "gaussian_random_projection", "sparse_random_projection", "fast_ica", "nmf", "umap", "opentsne", "pacmap"];
  assert.equal(Object.keys(dimensionalityReductionArticleTopics).length, 17);
  assert.deepEqual(Object.keys(dimensionalityReductionArticleTopics).sort(), expected.sort());
  assert.equal(new Set(Object.values(dimensionalityReductionArticleTopics)).size, 17);
  for (const [id, key] of Object.entries(dimensionalityReductionArticleTopics)) {
    const article = topics[key];
    assert.ok(article, `${id} must resolve to its own article`);
    assert.ok(article.scientificFamily?.length > 15 && article.math.length > 45, `${id} needs a scientific family and formulation`);
    assert.ok(article.symbols?.length > 35 && article.workedExample?.length > 55, `${id} needs symbols and a worked example`);
    assert.equal(article.workflow.length, 3, `${id} needs training, transform, and evaluation guidance`);
    assert.ok(article.complexity.length > 35 && article.references.some((url) => /^https:\/\//.test(url)), `${id} needs complexity guidance and a source`);
  }
  assert.match(topics.dim_pca.advanced, /covariance_eigh/);
  assert.match(topics.dim_kernel_pca.advanced, /Gram matrix/);
  assert.match(topics.dim_incremental_pca.advanced, /partial_fit/);
  assert.match(topics.dim_factor_analysis.math, /ΛΛᵀ\+Ψ/);
  assert.match(topics.dim_dictionary_learning.math, /\|\|A\|\|_1/);
  assert.match(topics.dim_minibatch_dictionary_learning.advanced, /online/);
  assert.match(topics.dim_tsne.math, /KL\(P\|\|Q\)/);
  assert.match(topics.dim_isomap.math, /geodesic/);
  assert.match(topics.dim_lle.math, /w_{ij}/);
  assert.match(topics.dim_truncated_svd.advanced, /not centering/);
  assert.match(topics.dim_gaussian_random_projection.math, /Johnson–Lindenstrauss/);
  assert.match(topics.dim_sparse_random_projection.advanced, /three-point/);
  assert.match(topics.dim_ica.advanced, /fixed-point/);
  assert.match(topics.dim_nmf.advanced, /multiplicative updates/);
});

test("all thirteen anomaly detectors have independent score-aware scientific articles", () => {
  const expected = ["isolation_forest", "elliptic_envelope", "local_outlier_factor", "one_class_svm", "sgd_one_class_svm", "pyod_hbos", "pyod_ecod", "pyod_cblof", "pyod_abod", "pyod_loda", "pyod_knn", "pyod_pca", "pyod_inne"];
  assert.equal(Object.keys(anomalyDetectionArticleTopics).length, 13);
  assert.deepEqual(Object.keys(anomalyDetectionArticleTopics).sort(), expected.sort());
  assert.equal(new Set(Object.values(anomalyDetectionArticleTopics)).size, 13);
  for (const [id, key] of Object.entries(anomalyDetectionArticleTopics)) {
    const article = topics[key];
    assert.ok(article.scientificFamily?.length > 15 && article.math.length > 40 && article.symbols?.length > 35, `${id} needs its own model and symbol definitions`);
    assert.ok(article.workflow.length === 3 && article.workedExample?.length > 55, `${id} needs training, scoring and evaluation guidance`);
    assert.ok(article.complexity.length > 30 && article.references.some((url) => /^https:\/\//.test(url)), `${id} needs cost guidance and a source`);
    assert.match(article.mistakes.join(" "), /higher-is-more-anomalous/);
  }
  assert.match(topics.anomaly_isolation_forest.math, /E\[h\(x\)\]/);
  assert.match(topics.anomaly_elliptic.math, /Mahalanobis/);
  assert.match(topics.anomaly_lof.advanced, /novelty=False/);
  assert.match(topics.anomaly_one_class.math, /ν/);
  assert.match(topics.anomaly_sgd_one_class.advanced, /stochastic/);
});

test("all three semi-supervised estimators document graph diffusion, pseudo-labeling and leakage-safe evaluation", () => {
  const expected = ["label_propagation", "label_spreading", "self_training"];
  assert.equal(Object.keys(semiSupervisedArticleTopics).length, 3);
  assert.deepEqual(Object.keys(semiSupervisedArticleTopics).sort(), expected.sort());
  assert.equal(new Set(Object.values(semiSupervisedArticleTopics)).size, 3);
  for (const [id, key] of Object.entries(semiSupervisedArticleTopics)) {
    const article = topics[key];
    assert.ok(article.scientificFamily?.length > 15 && article.math.length > 45 && article.symbols?.length > 35, `${id} needs its own formulation and symbols`);
    assert.ok(article.workflow.length === 3 && article.workedExample?.length > 55, `${id} needs training, inference and evaluation guidance`);
    assert.ok(article.complexity.length > 30 && article.references.some((url) => /^https:\/\//.test(url)), `${id} needs cost guidance and a source`);
    assert.match(article.mistakes.join(" "), /pseudo-labels as ground truth/);
  }
  assert.match(topics.semi_label_propagation.math, /hard clamping/);
  assert.match(topics.semi_label_propagation.workflow[1], /MLBench fits on the training partition and uses `predict` for held-out rows/);
  assert.match(topics.semi_label_spreading.math, /α S F/);
  assert.match(topics.semi_label_spreading.workflow[1], /MLBench fits on the training partition and uses `predict` for held-out rows/);
  assert.match(topics.semi_self_training.math, /c_t\(x\)≥τ/);
  assert.match(topics.semi_self_training.advanced, /confidence threshold/);
});

test("all 33 classification IDs use distinct scientific articles with option details sourced from the live registry", () => {
  const classificationIds = [
    "naive_bayes", "multinomial_nb", "bernoulli_nb", "complement_nb", "categorical_nb", "categorical_naive_bayes", "categorical_id3", "sgd_clf",
    "decision_tree_clf", "dummy_clf", "knn", "logistic_regression", "lda", "qda", "linear_svc", "nu_svc", "svm", "perceptron", "ridge_classifier", "ridge_classifier_cv", "gaussian_process_clf", "mlp_clf", "random_forest_clf", "extra_tree_clf", "extra_trees_clf", "bagging_clf", "adaboost_clf", "gradient_boosting_clf", "hist_gradient_boosting_clf", "voting_clf", "stacking_clf", "radius_neighbors_clf", "nearest_centroid",
  ];
  const keys = classificationIds.map((id) => classificationArticleTopics[id]);
  assert.equal(new Set(keys).size, 33);
  assert.equal(Object.keys(classificationSymbolDefinitions).length, 33);
  assert.equal(Object.keys(classificationWorkedExamples).length, 33);
  for (const [id, key] of classificationIds.map((id) => [id, classificationArticleTopics[id]])) {
    const article = topics[key];
    assert.ok(article, `${id} must resolve to an article`);
    assert.ok(article.title.toLowerCase().includes(id === "svm" ? "svc" : id === "knn" ? "neighbor" : id.split("_")[0]) || article.advanced.length > 100, `${id} needs algorithm-specific title or explanation`);
    assert.ok(article.math.length > 35 && article.workflow.length === 3, `${id} needs formulation and actual training/prediction/evaluation steps`);
    assert.ok(classificationSymbolDefinitions[key].length > 40, `${id} needs algorithm-specific symbol definitions`);
    assert.ok(classificationWorkedExamples[key].length > 60, `${id} needs a small worked example`);
    assert.ok(article.references.length > 0, `${id} needs a source`);
  }
});

test("Core encyclopedia has structured family content, learning paths, comparisons, and library references", () => {
  assert.equal(encyclopediaCounts.sections, 19);
  assert.equal(encyclopediaSections.map((item) => item.letter).join(""), "ABCDEFGHIJKLMNOPQRS");
  assert.equal(encyclopediaCounts.families, encyclopediaSections.reduce((sum, item) => sum + item.groups.length, 0));
  assert.equal(encyclopediaCounts.topics, encyclopediaSections.reduce((sum, item) => sum + item.groups.reduce((n, group) => n + group.entries.length, 0), 0));
  assert.ok(encyclopediaCounts.topics >= 300);
  const searchableTopics = encyclopediaSections.flatMap((section) => section.groups.flatMap((group) => group.entries.flatMap((entry) => [entry.name, ...(entry.aliases || []), entry.variants]))).join(" ").toLowerCase();
  for (const required of ["c4.5", "c5.0", "chaid", "quest", "ridgeclassifiercv", "passive-aggressive", "xgboost", "lightgbm", "catboost", "weighted least squares", "generalized additive models", "quantile regression", "isotonic regression", "k-medoids", "spherical k-means", "bico", "leiden", "rock", "pacmap", "trimap", "hessian", "ltsa", "hbos", "copod", "ecod", "abod", "cblof", "loda", "fixmatch", "remixmatch", "virtual adversarial", "barlow twins", "vicreg", "dino", "n-hits", "temporal fusion transformer", "positive-unlabeled", "kaplan-meier", "apriori", "fp-growth", "eclat", "smote", "reinforcement-learning metrics", "hyperband", "l-bfgs", "integrated gradients", "onnx", "quantization"]) assert.ok(searchableTopics.includes(required), `Missing required educational topic ${required}`);
  const requiredLetters = new Set(["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S"]);
  assert.deepEqual(new Set(encyclopediaSections.map((item) => item.letter)), requiredLetters);
  for (const section of encyclopediaSections) {
    assert.ok(section.summary.length > 20);
    assert.ok(section.groups.length > 0);
    for (const group of section.groups) {
      for (const field of ["purpose", "math", "process", "assumptions", "complexity", "strengths", "limits", "inputs", "example", "related", "references"]) assert.ok(group[field], `${section.letter}/${group.name} needs ${field}`);
      assert.ok(group.references.every((url) => /^https:\/\//.test(url)));
      for (const entry of group.entries) {
        for (const field of ["name", "kind", "implementation", "variants", "objective", "cost", "support_status", "library_availability"]) assert.ok(entry[field], `${entry.name} needs ${field}`);
        assert.ok(knowledgeSupportStatuses[entry.support_status], `${entry.name} has an unknown support status`);
        assert.ok(entry.references.every((url) => /^https:\/\//.test(url)));
        if (entry.support_status === "unsupported") assert.equal(entry.runtime_id, null, `${entry.name} must remain educational only`);
      }
    }
  }
  assert.equal(libraryEntries.length, 202);
  assert.ok(libraryEntries.every((item) => item.name));
  assert.ok(libraryEntries.every((item) => item.name && item.domains && item.availability && item.integration_status && item.license && item.version && item.maintenance && item.requirements && /^https:\/\//.test(item.reference) && /^https:\/\//.test(item.documentation) && /^https:\/\//.test(item.homepage)));
  assert.ok(libraryEntries.filter((item) => item.source).length >= 55);
  assert.ok(libraryEntries.some((item) => item.name === "scikit-survival" && /AGPL-3/.test(item.license)));
  assert.equal(learningPaths.length, 5);
  for (const path of learningPaths) {
    assert.ok(path.steps.length >= 4);
    for (const [family, topic] of path.steps) assert.ok(encyclopediaSections.some((section) => section.groups.some((group) => group.name === family && group.entries.some((entry) => entry.name === topic))), `${path.title}: missing ${family} → ${topic}`);
  }
  assert.equal(comparisonGuides.length, 4);
  assert.ok(comparisonGuides.every((guide) => guide.columns.length >= 3 && guide.rows.length >= 3 && guide.rows.every((row) => row.length === guide.columns.length)));
  assert.equal(matchesEncyclopediaType({ kind: "optimizer family" }, "method"), true);
  assert.equal(matchesEncyclopediaType({ kind: "metric family" }, "evaluation family"), true);
  assert.equal(matchesEncyclopediaType({ kind: "algorithm family" }, "algorithm"), true);
  assert.equal(matchesEncyclopediaType({ kind: "setting" }, "concept"), true);
  assert.equal(matchesEncyclopediaType({ kind: "library" }, "method"), false);
});

test("semi-supervised, self-supervised, and reinforcement articles enter both canonical views and shared search", () => {
  const catalog = buildKnowledgeCatalog([], encyclopediaSections, educationalEntries);
  const taxonomy = catalogTaxonomyEntries(catalog);
  const encyclopedia = catalogEncyclopediaSections(catalog);
  const index = buildKnowledgeSearchIndex(catalog);
  const ids = paradigmEducationalArticles.map((article) => article.id);
  assert.equal(new Set(ids).size, ids.length, "stable article identities are unique");
  assert.equal(new Set(paradigmScientificOptionDefinitions.map((option) => option.id)).size, paradigmScientificOptionDefinitions.length);
  assert.deepEqual(Object.keys(paradigmCoverageCounts).sort(), ["reinforcement", "self", "semi"]);
  for (const article of paradigmEducationalArticles) {
    const record = catalog.find((item) => item.educationalId === article.id);
    assert.ok(record, `${article.id} resolves to a canonical record`);
    assert.equal(record.runtimeId, null, `${article.id} stays educational only`);
    assert.equal(record.support, article.kind === "algorithm" ? "unsupported" : "not_applicable");
    assert.ok(taxonomy.includes(record), `${article.id} is available to the Taxonomy view`);
    const section = encyclopedia.find((item) => item.id === article.category);
    assert.ok(section?.groups.some((group) => group.name === article.family && group.entries.some((entry) => entry.article?.id === article.id)), `${article.id} is visible under ${article.family} in Encyclopedia`);
    const rendered = renderKnowledgeEntryHtml({ ...record, source_record: record.sourceEntry });
    assert.match(rendered, new RegExp(article.name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")), `${article.id} has an accessible article renderer`);
    assert.ok(searchKnowledgeCatalog(index, article.name).has(record.identity), `${article.id} can be found from its name`);
  }
  for (const option of paradigmScientificOptionDefinitions) {
    assert.equal(option.supportStatus, "unsupported");
    assert.ok(paradigmEducationalArticles.some((article) => article.options.some((candidate) => candidate.id === option.id)), `${option.id} has at least one scientific parent`);
  }
});

test("paradigm method categories and algorithm identities stay distinct from executable registry", () => {
  const registryIds = new Set(expectedIds);
  assert.ok(paradigmEducationalArticles.every((article) => !registryIds.has(article.id)));
  assert.ok(paradigmEducationalArticles.every((article) => article.references.length > 0 && article.definition && article.formulation && article.training));
  assert.ok(paradigmEducationalArticles.some((article) => article.category === "semi" && article.name === "Co-Training"));
  const democratic = paradigmEducationalArticles.find((article) => article.id === "semi_democratic_colearning");
  assert.ok(democratic.references.includes("https://doi.org/10.1109/ICTAI.2004.48"));
  assert.match(democratic.definition, /same feature view/);
  assert.ok(paradigmEducationalArticles.some((article) => article.category === "self" && article.name === "I-JEPA"));
  assert.ok(paradigmEducationalArticles.some((article) => article.category === "reinforcement" && article.name === "Decision Transformer"));
  assert.ok(paradigmEducationalArticles.some((article) => article.kind !== "algorithm"), "foundations, strategies, and components are not mislabeled as algorithms");
  assert.ok(paradigmEducationalArticles.filter((article) => article.category === "reinforcement").every((article) => article.support_status === (article.kind === "algorithm" ? "unsupported" : "not_applicable")));
});

test("Educational-only supervised articles remain inside their scientific families", () => {
  assert.equal(supervisedEducationalArticles.length, 50);
  assert.deepEqual(
    Object.fromEntries(["classification", "regression"].map((category) => [category,
      supervisedEducationalArticles.filter((item) => item.category === category).length])),
    { classification: 32, regression: 18 },
  );
  assert.equal(new Set(supervisedEducationalArticles.map((item) => item.id)).size, 50);
  const optionRecords = supervisedEducationalArticles.flatMap((item) => item.options);
  const sourceReferences = new Set(supervisedEducationalArticles.flatMap((item) => [
    ...item.references,
    ...item.options.map((option) => option.reference),
  ]));
  assert.equal(optionRecords.length, 126);
  assert.equal(new Set(optionRecords.map((option) => option.id)).size, 126);
  assert.ok(optionRecords.every((option) => !option.name.includes(" / ") && option.supportStatus === "unsupported"));
  assert.equal(sourceReferences.size, 71);
  for (const item of supervisedEducationalArticles) {
    assert.ok(item.family.length > 3, `${item.name} needs family classification`);
    for (const field of ["definition", "formulation", "symbols", "objective", "training", "prediction", "assumptions", "strengths", "limitations", "complexity", "preprocessing", "evaluation"]) {
      assert.ok(typeof item[field] === "string" && item[field].length > 35, `${item.name} needs substantive ${field}`);
    }
    assert.equal(item.support_status, "unsupported");
    assert.ok(item.workedExample?.length > 30, `${item.name} needs a worked numerical example`);
    assert.ok(item.implementations.length && item.references.every((url) => /^https:\/\//.test(url)));
    assert.ok(item.options.length > 0, `${item.name} needs an option-level support record`);
    for (const option of item.options) {
      for (const field of ["name", "category", "operation", "compatibility", "availability", "nativeDefault", "mlbenchDefault", "cost", "reference"]) {
        assert.ok(option[field], `${item.name}: option is missing ${field}`);
      }
      assert.equal(option.supportStatus, "unsupported");
      assert.match(option.reference, /^https:\/\//);
    }
    const section = encyclopediaSections.find((candidate) => candidate.id === item.category);
    const records = section.groups.flatMap((group) => group.entries).filter((entry) => entry.article?.id === item.id);
    assert.equal(records.length, 1, `${item.name} must resolve once within its family hierarchy`);
    assert.equal(records[0].runtime_id, null, `${item.name} must not become executable`);
    assert.ok(encyclopediaSearchText(section, section.groups.find((group) => group.entries.includes(records[0])), records[0]).includes(item.options[0].name.toLowerCase()));
  }
  for (const id of ["clf_c45", "clf_c50", "clf_chaid", "clf_quest", "clf_conditional_tree", "clf_oblique_tree", "clf_oner", "clf_ripper", "clf_cn2", "clf_assoc_rule", "clf_bayesian_network", "clf_bayesian_logistic", "clf_passive_aggressive", "clf_rda", "clf_lvq", "clf_lssvm", "clf_rvm", "clf_balanced_rf", "clf_easy_ensemble", "clf_rusboost", "clf_balanced_bagging", "clf_xgboost", "clf_lightgbm", "clf_catboost", "reg_lars", "reg_wls", "reg_gls", "reg_spline", "reg_gam", "reg_negative_binomial", "reg_binomial_glm", "reg_lad", "reg_lts", "reg_pcr", "reg_kriging", "reg_loess", "reg_multioutput", "reg_distributional", "reg_xgboost", "reg_lightgbm", "reg_catboost", "reg_neural"]) {
    assert.ok(supervisedEducationalArticles.some((item) => item.id === id), `Missing supervised educational article ${id}`);
  }
});

test("Encyclopedia UI has local category, library, and type filters with responsive learning aids", async () => {
  const page = await readFile(new URL("../static/knowledge-center.html", import.meta.url), "utf8");
  const renderer = await readFile(new URL("../static/js/knowledge-center-page.mjs", import.meta.url), "utf8");
  const content = await readFile(new URL("../static/js/knowledge-content.mjs", import.meta.url), "utf8");
  const css = await readFile(new URL("../static/css/knowledge-center.css", import.meta.url), "utf8");
  const theme = await readFile(new URL("../static/css/theme.css", import.meta.url), "utf8");
  const discovery = await readFile(new URL("../core/discovery.py", import.meta.url), "utf8");
  for (const id of ["encyclopediaCategoryFilter", "encyclopediaTypeFilter", "encyclopediaNavigation", "encyclopediaList", "libraryDirectorySection", "learningPathSection", "comparisonSection", "datasetSection", "demoSection"]) assert.match(page, new RegExp(`id="${id}"`));
  assert.ok(page.indexOf('class="search-panel"') < page.indexOf('id="encyclopediaSection"'));
  assert.doesNotMatch(page, /id="libraryList"|id="datasetTutorialList"|id="demoList"|id="learningPathList"|id="comparisonGuideList"/);
  assert.doesNotMatch(renderer, /function renderLearningPaths|function renderComparisonGuides|renderLibraries\s*\(/);
  assert.match(renderer, /library_availability/);
  assert.match(renderer, /installed_versions/);
  assert.match(content, /MLBench effective default \(discovery\)/);
  assert.match(content, /native_constructor_defaults/);
  assert.match(renderer, /Parameters and native variants/);
  assert.match(css, /\.parameter-options/);
  assert.match(theme, /\.parameter\s*\{/);
  assert.doesNotMatch(renderer, /\bfetch\s*\(|XMLHttpRequest|benchmark\s*\(/);
  assert.match(css, /\[data-theme="light"\].*encyclopedia/);
  assert.match(css, /overflow-x:auto/);
  assert.match(renderer, /How to use in MLBench/);
  assert.match(renderer, /const topic = canonical\?\.articleContent/);
  assert.match(renderer, /buildKnowledgeCatalog\(state\.catalog, allSections, educationalEntries, runtimeArticles, unimplementedReferences, sharedSupervisedOptionGroups, supervisedOptionMappings\)/);
  assert.match(renderer, /Scientific family:/);
  assert.match(renderer, /topic\.scientificFamily/);
  assert.match(renderer, /workedExample: topics\[topicId\]\.workedExample \|\| classificationWorkedExamples\[topicId\]/);
  assert.match(renderer, /Scientific hierarchy/);
  assert.match(renderer, /import\("\.\/knowledge-encyclopedia\.mjs"\)/);
  assert.doesNotMatch(renderer, /from "\.\/knowledge-encyclopedia\.mjs"/);
  assert.match(renderer, /new IntersectionObserver/);
  for (const packageName of ["pomegranate", "Keras", "JAX", "Transformers", "Gymnasium", "Optuna", "SHAP", "LIME", "Pillow", "pyspark", "Dask-ML", "Orange3"]) assert.ok(discovery.includes(`"${packageName}"`), `${packageName} runtime package metadata should be reported without import`);
});

test("library directory normalizes a broad unique ecosystem inventory with explicit unknown metadata", () => {
  const names = new Set(libraryEntries.map((item) => item.name));
  for (const name of ["scikit-learn", "scikit-learn-extra", "LIBSVM", "LIBLINEAR", "PyMC", "Stan", "NumPyro", "hmmlearn", "pgmpy", "Faiss", "PHATE", "aeon", "FedML", "TPOT", "DeepOD", "Alibi", "Alibi Detect", "MXNet", "Chainer", "Detectron2", "StellarGraph", "Hugging Face Tokenizers", "vLLM", "SemiLearn", "SB3-Contrib", "PettingZoo", "GluonTS", "Vowpal Wabbit", "SMAC", "Gurobi", "Fairlearn", "Polars", "DuckDB", "ONNX Runtime", "skops", "Ray", "Ray Tune", "RLlib", "Apache Spark", "PySpark", "Spark MLlib"]) assert.ok(names.has(name), `Missing library directory entry: ${name}`);
  assert.equal(new Set(libraryEntries.map((item) => item.id)).size, libraryEntries.length);
  assert.equal(names.size, libraryEntries.length, "aliases remain aliases and do not increase the library record count");
  for (const item of libraryEntries) {
    assert.ok(item.integration_status.length > 8, `${item.name} should describe integration status`);
    assert.ok(item.id && item.category && item.scientific_domains.length && item.version && item.maintenance);
    for (const link of [item.homepage, item.documentation, item.source, item.api_reference].filter(Boolean)) assert.match(link, /^https:\/\//, `${item.name} links must be HTTPS`);
  }
  assert.equal(libraryEntries.length, 202);
  const aliases = new Set(libraryEntries.flatMap((item) => item.aliases));
  for (const name of ["H2O", "USB"]) assert.ok(aliases.has(name), `Missing valid project alias: ${name}`);
  for (const name of ["H2O AutoML", "Alibi", "PySpark", "RLlib"]) assert.equal(aliases.has(name), false, `${name} must retain an independent component or project identity`);
  const byName = new Map(libraryEntries.map((item) => [item.name, item]));
  assert.equal(byName.get("Ray Tune").parent_library_id, "library:ray");
  assert.equal(byName.get("RLlib").parent_library_id, "library:ray");
  assert.equal(byName.get("PySpark").parent_library_id, "library:apache-spark");
  assert.equal(byName.get("Spark MLlib").parent_library_id, "library:apache-spark");
  assert.equal(byName.get("Alibi").id === byName.get("Alibi Detect").id, false);
  assert.ok(byName.get("H2O-3").components.some((component) => component.id === "component:h2o-automl"));
  assert.equal(libraryEntries.filter((item) => item.identity_type === "component").length, 4);
  assert.equal(libraryEntries.filter((item) => item.identity_type === "project").length, 198);
  assert.equal(libraryEntries.reduce((count, item) => count + item.aliases.length, 0), 6);
  assert.ok(libraryEntries.find((item) => item.name === "Hyperopt").api_reference === null, "Do not invent a separate Hyperopt API reference");
  assert.match(libraryEntries.find((item) => item.name === "River").api_reference, /riverml\.xyz\/latest/);
  assert.match(libraryEntries.find((item) => item.name === "pomegranate").api_reference, /pomegranate\.readthedocs\.io/);
  assert.match(libraryEntries.find((item) => item.name === "LIME").api_reference, /lime-ml\.readthedocs\.io/);
  assert.equal(libraryEntries.find((item) => item.name === "MXNet").maintenance_status, "archived");
  assert.equal(libraryEntries.find((item) => item.name === "Chainer").maintenance_status, "maintenance");
});

test("library directory filters search aliases and metadata without conflating installed, executable or archived status", async () => {
  const records = libraryEntries.map((entry) => ({ ...entry, availabilityStatus: entry.name === "scikit-learn" ? "installed" : "external",
    integrationStatus: entry.name === "scikit-learn" ? "executable" : "educational",
    maintenanceStatus: entry.maintenance_status === "archived" ? "archived" : entry.maintenance_status === "maintenance" ? "maintenance" : "unverified" }));
  assert.deepEqual(filterLibraryEntries(records, { query: "USB" }).map((entry) => entry.name), ["SemiLearn"]);
  const pySparkMatches = filterLibraryEntries(records, { query: "PySpark" }).map((entry) => entry.name);
  assert.ok(pySparkMatches.includes("PySpark") && pySparkMatches.includes("Spark MLlib"), "the component and its related ML library remain separately discoverable");
  const rllibMatches = filterLibraryEntries(records, { query: "RLlib" }).map((entry) => entry.name);
  assert.ok(rllibMatches.includes("RLlib") && rllibMatches.includes("Ray"), "RLlib remains distinct beneath the Ray parent ecosystem");
  assert.ok(filterLibraryEntries(records, { query: "scikit-learn", integration: "executable" }).some((entry) => entry.name === "scikit-learn"));
  assert.deepEqual(filterLibraryEntries(records, { maintenance: "archived" }).map((entry) => entry.name), ["MXNet"]);
  assert.deepEqual(filterLibraryEntries(records, { category: "Computer vision", domain: "Computer vision" }).map((entry) => entry.name).sort(), ["Detectron2", "MMDetection", "MMSegmentation", "OpenCV", "Ultralytics", "timm", "torchvision"].sort());
  const page = await readFile(new URL("../static/library-directory.html", import.meta.url), "utf8");
  const renderer = await readFile(new URL("../static/js/resources-page.mjs", import.meta.url), "utf8");
  for (const id of ["libraryCategoryFilter", "libraryDomainFilter", "libraryIntegrationFilter", "libraryAvailabilityFilter", "libraryMaintenanceFilter"]) assert.match(page, new RegExp(`id="${id}"`));
  assert.match(renderer, /filterLibraryEntries\(activeLibraries/);
  assert.match(renderer, /addEventListener\("change", applyLibraryFilters\)/);
  assert.match(renderer, /visibleIds\.size/);
  assert.match(renderer, /data-library-id=/);
  assert.match(renderer, /Components and capabilities/);
  assert.match(renderer, /synchronizeLibraryImplementations\(module\.libraryEntries, runtime\)/);
  assert.match(renderer, /data-implementation-availability/);
  assert.match(renderer, /mapping\.implementationMetadata\.installed_versions/);
  assert.match(renderer, /Used as supporting infrastructure by existing custom implementations; it is not an estimator backend\./);
  assert.match(page, /value="supporting"/);
  assert.match(renderer, /Parent project:/);
});

test("library directory reuses local discovery and lazy details without adding runtime requests", async () => {
  const renderer = await readFile(new URL("../static/js/resources-page.mjs", import.meta.url), "utf8");
  const page = await readFile(new URL("../static/js/knowledge-center-page.mjs", import.meta.url), "utf8");
  assert.match(renderer, /import\("\.\/knowledge-libraries\.mjs"\)/);
  assert.match(renderer, /sessionStorage\.getItem\("mlbench\.knowledge\.algorithm-catalog\.v1"\)/);
  assert.match(renderer, /class="resource-card library-card"/);
  assert.doesNotMatch(renderer, /\bfetch\s*\(|XMLHttpRequest|axios\./);
  assert.match(page, /buildKnowledgeSearchIndex\(canonicalCatalog, libraries\.libraryEntries\)/);
  assert.doesNotMatch(page, /fetch\([^)]*library/i);
});

test("Phase G optimization records resolve through the canonical catalog, search, taxonomy and library mappings", async () => {
  const catalog = buildKnowledgeCatalog([], encyclopediaSections, educationalEntries);
  const optimization = catalog.filter((record) => record.sectionId === "optimization");
  const independent = optimization.filter((record) => record.educationalId?.startsWith("hpo_"));
  assert.ok(independent.length >= 90, `expected broad Phase G coverage, received ${independent.length}`);
  assert.equal(new Set(independent.map((record) => record.identity)).size, independent.length);
  const names = new Map(independent.map((record) => [record.name, record]));
  for (const name of ["Grid Search", "Random Search", "Bayesian Optimization", "Expected Improvement", "Asynchronous Successive Halving (ASHA)", "NSGA-II", "Combined Algorithm Selection and Hyperparameter Optimization (CASH)", "Nested Cross-Validation", "Sobol Sequence Sampling"]) assert.ok(names.has(name), name);
  assert.equal(names.get("Grid Search").support, "supported");
  assert.equal(names.get("Random Search").support, "supported");
  assert.equal(names.get("Successive Halving").support, "supported");
  assert.equal(names.get("Asynchronous Successive Halving (ASHA)").support, "unsupported");
  assert.equal(names.get("Expected Improvement").sourceEntry.kind, "acquisition function");
  assert.equal(names.get("Successive Halving").sourceEntry.kind, "resource-allocation scheduler");
  for (const legacyId of ["encyclopedia-topic-optimization-search-bayesian-optimization-and-automl-grid-and-random-search", "encyclopedia-topic-optimization-search-bayesian-optimization-and-automl-successive-halving-and-hyperband", "encyclopedia-topic-optimization-search-bayesian-optimization-and-automl-bayesian-optimization", "encyclopedia-topic-optimization-search-bayesian-optimization-and-automl-tree-structured-parzen-estimator-tpe", "encyclopedia-topic-optimization-search-bayesian-optimization-and-automl-optuna", "encyclopedia-topic-optimization-search-bayesian-optimization-and-automl-automl-and-neural-architecture-search"]) {
    assert.ok(independent.some((record) => record.sourceEntry.legacyArticleIds?.includes(legacyId)), `${legacyId} remains a mapped legacy deep link`);
  }
  assert.ok(!independent.some((record) => /Hill Climbing \(canonical|Tabu Search \(canonical|Simulated Annealing \(canonical/.test(record.name)), "existing AI Search articles are cross-referenced without duplicate article identities");
  const multistart = names.get("Multi-start Optimization");
  assert.deepEqual(multistart.sourceEntry.cross_references, ["ai_hill", "ai_randomrestart", "ai_simulated_annealing", "ai_tabu"]);
  const pageFamilies = catalogEncyclopediaSections(catalog).find((section) => section.id === "optimization").groups.filter((family) => family.resourcePage === "optimization");
  assert.ok(pageFamilies.length >= 9, "the dedicated HPO page filters from canonical family metadata");
  assert.ok(!pageFamilies.some((family) => family.name === "Search, Bayesian optimization and AutoML"), "the obsolete composite family was replaced by scientific HPO families");
  const index = buildKnowledgeSearchIndex(catalog, libraryEntries);
  const taxonomy = buildKnowledgeTaxonomy(catalog, libraryEntries);
  for (const [query, id] of [["Sobol", "education:hpo_sobol-sampling"], ["Expected Improvement", "education:hpo_expected-improvement"], ["CASH", "education:hpo_cash"], ["Pareto", "education:hpo_pareto-optimality"]]) {
    assert.ok(searchKnowledgeCatalog(index, query).has(id), `Quick Search finds ${query}`);
    assert.ok(catalogTaxonomyEntries(catalog).some((entry) => entry.identity === id), `taxonomy includes ${id}`);
    assert.ok(taxonomy.nodes.some((node) => node.recordIdentity === id), `Tree and Graph taxonomy node includes ${id}`);
  }
  assert.ok(searchKnowledgeCatalog(index, "Tabu Search").has(multistart.identity), "canonical AI Search cross-reference aliases remain HPO searchable");
  const full = await buildKnowledgeFullTextIndex(catalog);
  assert.ok(searchKnowledgeCatalog(index, "Search refit", full).has("education:hpo_mlbench-search-contract"), "Full-Text Search combines quick family text with the detailed runtime contract");
  const grid = libraryEntries.find((entry) => entry.name === "scikit-learn").implementation_mappings.filter((mapping) => mapping.canonicalIdentity?.startsWith("education:hpo_"));
  assert.deepEqual(grid.map((mapping) => mapping.className).sort(), ["GridSearchCV", "HalvingGridSearchCV", "HalvingRandomSearchCV", "RandomizedSearchCV"].sort());
  const tpe = libraryEntries.find((entry) => entry.name === "Optuna").implementation_mappings[0];
  assert.equal(tpe.canonicalIdentity, "education:hpo_tpe");
  assert.match(tpe.api, /TPESampler/);
  const asha = libraryEntries.find((entry) => entry.name === "Ray Tune").implementation_mappings[0];
  assert.equal(asha.canonicalIdentity, "education:hpo_asha");
  assert.match(asha.api, /ASHAScheduler/);
  const slug = (value) => String(value).toLowerCase().normalize("NFKD").replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
  const mappedEntries = libraryEntries.flatMap((library) => library.implementation_mappings.map((mapping) => ({ mapping, record: catalog.find((item) => item.identity === mapping.canonicalIdentity) })))
    .filter(({ mapping }) => mapping.canonicalIdentity?.startsWith("education:hpo_"));
  assert.ok(mappedEntries.length >= 6);
  for (const { mapping, record } of mappedEntries) {
    assert.ok(record, `${mapping.className} canonical identity resolves`);
    const expectedHash = `encyclopedia-topic-${record.sectionId}-${slug(record.family)}-${slug(record.name)}`;
    assert.equal(mapping.articleHash, expectedHash, `${mapping.className} opens its actual canonical article anchor`);
  }
});

test("Hyperparameter Search page uses canonical local search, current controls, route query and no extra request", async () => {
  const page = await readFile(new URL("../static/hyperparameter-optimization.html", import.meta.url), "utf8");
  const renderer = await readFile(new URL("../static/js/resources-page.mjs", import.meta.url), "utf8");
  for (const id of ["resourceSearch", "optimizationFamilyFilter", "optimizationSupportFilter", "optimizationSearchMode", "resourceStatus", "resourceEmpty", "resourceContent"]) assert.match(page, new RegExp(`id="${id}"`));
  assert.match(page, /data-resource-page="optimization"/);
  assert.match(renderer, /optimization: async \(\) =>/);
  assert.match(renderer, /buildKnowledgeCatalog\(cachedRegistry, encyclopedia\.encyclopediaSections/);
  assert.match(renderer, /catalogEncyclopediaSections\(catalog\)/);
  assert.match(renderer, /family\.resourcePage === "optimization"/);
  assert.match(renderer, /Related canonical Knowledge Center articles/);
  assert.match(renderer, /catalog\.find\(\(record\) => record\.educationalId === id/);
  assert.match(renderer, /buildKnowledgeSearchIndex\(catalog, libraries\.libraryEntries\)/);
  assert.match(renderer, /searchKnowledgeCatalog\(searchIndex, query/);
  assert.match(renderer, /family\.open = true/);
  assert.match(renderer, /searchOpenedFamilies/);
  assert.match(renderer, /history\.replaceState/);
  assert.match(renderer, /resourceEmpty/);
  assert.doesNotMatch(renderer, /\bfetch\s*\(|XMLHttpRequest|axios\./);
  assert.match(page, /Full-Text Search/);
  assert.match(page, /value="unsupported"/);
});

test("documented MLBench search choices and workload limits match the actual optimization implementation", async () => {
  const optimization = await readFile(new URL("../core/common/optimization.py", import.meta.url), "utf8");
  const finalModel = await readFile(new URL("../core/model_management.py", import.meta.url), "utf8");
  for (const name of ["GridSearchCV", "RandomizedSearchCV", "HalvingGridSearchCV", "HalvingRandomSearchCV"]) assert.ok(optimization.includes(name));
  assert.match(optimization, /MAX_SEARCH_CANDIDATES\s*=\s*100/);
  assert.match(optimization, /MAX_SEARCH_FITS_PER_MODEL\s*=\s*2000/);
  assert.match(optimization, /SOFT_WORKLOAD_FIT_LIMIT.*5000/);
  assert.match(optimization, /HARD_WORKLOAD_FIT_LIMIT.*15000/);
  assert.match(optimization, /"refit": True/);
  assert.match(optimization, /"n_jobs": 1/);
  assert.match(optimization, /"error_score": "raise"/);
  assert.match(finalModel, /"accuracy" if task == "classification" else "r2"/);
  for (const name of ["StratifiedGroupKFold", "GroupKFold", "TimeSeriesSplit", "PredefinedSplit", "StratifiedKFold", "KFold"]) assert.ok(finalModel.includes(name));
  assert.match(finalModel, /validate_workload_confirmation\(/);
});

test("six HPO demonstrations render deterministically with bounded synthetic work", () => {
  const ids = demoDefinitions.filter(([id]) => id.startsWith("hpo-")).map(([id]) => id);
  assert.deepEqual(ids, ["hpo-grid-random", "hpo-halving", "hpo-acquisition", "hpo-exploration", "hpo-pareto", "hpo-evolution"]);
  const makeHost = () => {
    const output = { textContent: "" };
    const controls = { innerHTML: "", addEventListener() {} };
    const host = { innerHTML: "", querySelector(selector) {
      if (selector === "[data-controls]") return controls;
      if (selector === "[data-output]") return output;
      const key = selector.match(/data-value=['"]?([^'"\]]+)/)?.[1];
      const html = controls.innerHTML;
      const escaped = key?.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      const value = escaped && html.match(new RegExp(`data-value="${escaped}" value="([^"]+)"`))?.[1];
      return value === undefined ? null : { value };
    } };
    return { host, output };
  };
  for (const id of ids) {
    const first = makeHost(); renderDemo(id, first.host);
    const second = makeHost(); renderDemo(id, second.host);
    assert.ok(first.output.textContent.length > 20, `${id} rendered`);
    assert.equal(first.output.textContent, second.output.textContent, `${id} is deterministic`);
    assert.doesNotMatch(first.output.textContent, /Unknown demonstration/);
  }
});

test("verified library mappings flow into the shared Knowledge Center search index and taxonomy without adding algorithm identities", async () => {
  const source = [
    { id: "random_forest_clf", name: "Random Forest Classifier", category: "classification", availability: "available" },
    { id: "random_forest_reg", name: "Random Forest Regressor", category: "regression", availability: "available" },
    { id: "gradient_boosting_clf", name: "Gradient Boosting Classifier", category: "classification", availability: "available", implementation_metadata: { implementation: "native", library: "scikit-learn" } },
    { id: "gradient_boosting_reg", name: "Gradient Boosting Regressor", category: "regression", availability: "available" },
  ];
  const catalog = buildKnowledgeCatalog(source, encyclopediaSections, educationalEntries);
  const before = catalog.length;
  const index = buildKnowledgeSearchIndex(catalog, libraryEntries);
  const quick = searchKnowledgeCatalog(index, "LightGBM");
  assert.ok(quick.has("runtime:gradient_boosting_clf"));
  assert.ok(searchKnowledgeCatalog(index, "PySpark").libraryMatches.has("library:pyspark"));
  assert.ok(searchKnowledgeCatalog(index, "RLlib").libraryMatches.has("library:rllib"));
  assert.ok(searchKnowledgeCatalog(index, "Apache Spark").libraryMatches.has("library:apache-spark"));
  assert.ok(searchKnowledgeCatalog(index, "USB").libraryMatches.has("library:semilearn"));
  const full = await buildKnowledgeFullTextIndex(catalog);
  assert.ok(searchKnowledgeCatalog(index, "leaf-wise growth", full).has("runtime:gradient_boosting_clf"));
  assert.ok(searchKnowledgeCatalog(index, "distributed data processing", full).libraryMatches.has("library:spark-mllib"));
  assert.ok(searchKnowledgeCatalog(index, "RLlib", full).libraryMatches.has("library:rllib"));
  assert.ok(searchKnowledgeCatalog(index, "drift detection", full).libraryMatches.has("library:alibi-detect"));
  const taxonomy = buildKnowledgeTaxonomy(catalog, libraryEntries);
  const mappings = taxonomy.nodes.filter((node) => node.type === "library-implementation");
  const declaredMappings = libraryEntries.flatMap((library) => library.implementation_mappings.map((mapping) => ({ library, mapping })));
  const catalogKeys = new Set(catalog.flatMap((record) => [record.runtimeId, record.educationalId, record.identity].filter(Boolean)));
  assert.equal(declaredMappings.length, 18);
  assert.ok(declaredMappings.every(({ mapping }) => (mapping.algorithmId && expectedIds.includes(mapping.algorithmId)) || catalogKeys.has(mapping.canonicalIdentity)), "every mapped implementation resolves to a stable runtime or educational identity");
  assert.equal(mappings.filter((node) => node.libraryId).length, declaredMappings.length);
  assert.ok(declaredMappings.every(({ mapping }) => /^https:\/\//.test(mapping.api)), "each individually asserted implementation has an official API reference");
  assert.ok(mappings.some((node) => node.library === "XGBoost" && node.importPath === "xgboost"));
  assert.ok(mappings.some((node) => node.library === "Stable-Baselines3" && node.recordIdentity === "education:rl_ppo"));
  assert.ok(mappings.some((node) => node.library === "umap-learn" && node.recordIdentity === "knowledge:dimensionality_reduction:manifold-learning:uniform-manifold-approximation-and-projection-umap"));
  const ecosystemNodes = new Map(taxonomy.nodes.filter((node) => node.type === "library-project" || node.type === "library-component").map((node) => [node.libraryId, node]));
  assert.equal(ecosystemNodes.get("library:ray").type, "library-project");
  assert.equal(ecosystemNodes.get("library:ray-tune").type, "library-component");
  assert.equal(ecosystemNodes.get("library:rllib").type, "library-component");
  assert.equal(ecosystemNodes.get("library:apache-spark").type, "library-project");
  assert.equal(ecosystemNodes.get("library:pyspark").type, "library-component");
  assert.equal(ecosystemNodes.get("library:spark-mllib").type, "library-component");
  const libraryProjection = projectKnowledgeTaxonomy(taxonomy, { matchedNodeIds:[ecosystemNodes.get("library:rllib").id], hasSearch:true });
  assert.ok(libraryProjection.nodes.some((node) => node.libraryId === "library:ray"));
  assert.ok(libraryProjection.nodes.some((node) => node.libraryId === "library:rllib"));
  assert.equal(libraryProjection.matchCount, 1);
  assert.equal(catalog.length, before, "library cross-references must not increase independent algorithm identities");
  assert.equal(catalog.filter((record) => record.kind === "runtime").length, source.length);
  const page = await readFile(new URL("../static/js/knowledge-center-page.mjs", import.meta.url), "utf8");
  assert.match(page, /function knowledgeLibraryMatchesHtml\(\)/);
  assert.equal((page.match(/\+ knowledgeLibraryMatchesHtml\(\)/g) || []).length, 2, "Encyclopedia and Tree View append the same library-match renderer");
  assert.match(page, /searchResultIds\?\.libraryMatches/);
  assert.match(page, /library-directory\.html\?q=/);
  assert.match(page, /searchResultIds\?\.libraryMatches/);
});

test("discovery filtering omits aliases/unavailable records and preserves registry metadata", () => {
  const catalog = [
    { id: "knn", name: "KNN", availability: "available", parameters: { n_neighbors: 5 }, parameter_schema: { n_neighbors: { type: "integer", minimum: 1 } } },
    { id: "knn_alias", name: "KNN alias", compatibility_alias_of: "knn" },
    { id: "planned", name: "Planned", availability: "unavailable", implementation_status: "unimplemented" },
  ];
  assert.deepEqual(selectableAlgorithms(catalog).map((item) => item.id), ["knn"]);
  assert.deepEqual(validateKnowledgeCoverage(catalog), { ok: false, total: 1, missing: [], unknown: unknownIdsExcept("knn"), duplicates: [] });
  assert.match(parameterExplanation("n_neighbors", catalog[0].parameter_schema.n_neighbors), /Number of nearby training samples/);
  assert.match(parameterExplanation("unknown_option", {}), /live discovery metadata/);
});

test("Naive Bayes, ID3 and CART materials distinguish variants and configurations", () => {
  assert.match(topics.bayes_multinomial.math, /α=1 is Laplace smoothing/);
  assert.match(topics.bayes_categorical_native.advanced, /not the same implementation/);
  assert.match(topics.bayes_categorical_custom.advanced, /custom MLBench implementation/);
  assert.match(topics.tree_id3.advanced, /distinct from sklearn CART/);
  assert.match(topics.tree_cart.advanced, /does not turn CART into categorical ID3/);
});

test("metric guides and nineteen demonstrations are present and bounded browser assets are lazy", async () => {
  assert.deepEqual(Object.keys(guideTopics).sort(), ["evaluation", "glossary", "metrics", "paradigms", "preprocessing", "workflows"]);
  assert.equal(demoDefinitions.length, 25);
  const page = await readFile(new URL("../static/knowledge-center.html", import.meta.url), "utf8");
  const navigation = await readFile(new URL("../static/js/top-navigation.mjs", import.meta.url), "utf8");
  const index = await readFile(new URL("../static/index.html", import.meta.url), "utf8");
  const renderer = await readFile(new URL("../static/js/knowledge-center-page.mjs", import.meta.url), "utf8");
  const selection = await readFile(new URL("../static/js/utils/algorithm-selection.mjs", import.meta.url), "utf8");
  const history = await readFile(new URL("../static/js/experiment-history.js", import.meta.url), "utf8");
  assert.match(page, /knowledge-center-page\.mjs/);
  assert.doesNotMatch(index, /knowledge-center-page\.mjs|knowledge-demos\.mjs|knowledge-content\.mjs/);
  assert.match(navigation, /\["Knowledge Center", "\/knowledge-center\.html"\]/);
  assert.doesNotMatch(index, /workspace-shell|Workspace Overview|aria-label="Benchmark workflow"/);
  assert.doesNotMatch(renderer, /knowledge-demos\.mjs|datasetTutorials/);
  assert.match(renderer, /import\("\.\/knowledge-libraries\.mjs"\)/, "library records are loaded with the shared encyclopedia catalog on demand");
  assert.match(renderer, /data-lazy-body/);
  assert.match(renderer, /function hydrateDetails/);
  assert.match(page, /id="familyFilter"/);
  assert.match(page, /href="\/dataset-tutorials\.html"/);
  assert.match(page, /href="\/interactive-demonstrations\.html"/);
  assert.match(page, /support-red/);
  assert.match(page, /installed 1\.10\.0 documentation/);
  assert.match(selection, /knowledge-center\.html#algorithm\//);
  assert.match(history, /knowledge-center\.html#topic\/metrics/);
  assert.doesNotMatch(renderer, /\bfetch\s*\(|XMLHttpRequest|benchmark\s*\(/);
});

test("all runtime estimator IDs have substantive topic coverage and native documentation links", () => {
  const catalog = expectedIds.map((id) => ({
    id,
    availability: "available",
    implementation_metadata: { library: "scikit-learn", module: "sklearn.linear_model", class: "Ridge", implementation: "native" },
  }));
  assert.deepEqual(validateKnowledgeCoverage(catalog), { ok: true, total: 138, missing: [], unknown: [], duplicates: [] });
  for (const id of expectedIds) {
    const topic = topics[algorithmTopics[id]];
    assert.ok(topic.beginner.length > 50, `${id} needs a useful learner summary`);
    assert.ok(topic.advanced.length > 50, `${id} needs an implementation/behavior explanation`);
    assert.ok(topic.math.length > 20, `${id} needs a mathematical description`);
  }
  assert.equal(nativeEstimatorReference(catalog[0].implementation_metadata), "https://scikit-learn.org/1.10/modules/generated/sklearn.linear_model.Ridge.html");
  assert.equal(nativeEstimatorReference({ library: "other", module: "x", class: "Y", implementation: "native" }), null);
  assert.match(formatKnowledgeValue(Infinity), /native infinity/);
  assert.equal(formatKnowledgeValue([1, Infinity, { batch_size: null }]), "[1, ∞ (native infinity), {batch_size: null}]");
});

test("live Flask discovery inventory agrees with the educational map and exposes one separate alias", () => {
  const python = process.platform === "win32" ? ".venv/Scripts/python.exe" : ".venv/bin/python";
  const script = "import json; from core.discovery import discover; print(json.dumps(discover()))";
  const result = spawnSync(python, ["-c", script], { encoding: "utf8", cwd: process.cwd(), maxBuffer: 4 * 1024 * 1024 });
  assert.equal(result.status, 0, result.stderr);
  const runtime = JSON.parse(result.stdout);
  const available = runtime.algorithms.filter((item) => !item.compatibility_alias_of && item.availability !== "unavailable");
  const aliases = runtime.algorithms.filter((item) => item.compatibility_alias_of);
  assert.equal(runtime.algorithms.length, 139);
  assert.equal(available.length, 114);
  assert.equal(runtime.diagnostics.length, 0);
  assert.deepEqual(aliases.map(({ id, compatibility_alias_of }) => [id, compatibility_alias_of]), [["decision_tree_id3", "decision_tree_clf"]]);
  const nativeImplementations = available.filter((item) => item.implementation_metadata?.implementation === "native");
  const customImplementations = available.filter((item) => item.implementation_metadata?.implementation === "custom");
  assert.equal(nativeImplementations.length, 103);
  assert.equal(customImplementations.length, 11);
  assert.ok(nativeImplementations.every((item) => item.implementation_metadata.library === "scikit-learn" && item.implementation_metadata.class && item.implementation_metadata.module));
  assert.ok(customImplementations.every((item) => item.implementation_metadata.class && item.implementation_metadata.module));
  assert.deepEqual(new Set(customImplementations.map((item) => item.id)), new Set([
    "q_learning", "sarsa", "expected_sarsa", "double_q_learning", "monte_carlo_control", "n_step_sarsa", "dyna_q", "linear_contrastive", "linear_autoencoder", "categorical_id3", "categorical_naive_bayes",
  ]));
  assert.deepEqual(validateKnowledgeCoverage(available), { ok: true, total: 114, missing: [], unknown: [], duplicates: [] });
  const decisionTree = available.find((item) => item.id === "decision_tree_clf");
  assert.equal(decisionTree.implementation_metadata.native_defaults_status, "verified");
  assert.equal(decisionTree.implementation_metadata.native_constructor_defaults.max_depth, null);
  assert.equal(decisionTree.parameters.max_depth, 0);
  const categoryCounts = Object.fromEntries(categoryCoverage(available).map(({ key, selectable, documented, educationalUnsupported }) => [key, { selectable, documented, educationalUnsupported }]));
  assert.deepEqual(Object.fromEntries(Object.entries(categoryCounts).map(([key, value]) => [key, value.selectable])), {
    classification: 33, regression: 37, clustering: 13, dimensionality_reduction: 14,
    anomaly_detection: 5, semi_supervised: 3, self_supervised: 2, reinforcement: 7,
  });
  assert.ok(Object.values(categoryCounts).every((value) => value.documented === value.selectable));
  assert.ok(Object.values(categoryCounts).every((value) => value.educationalUnsupported > 0));
  const classifiers = available.filter((item) => classificationArticleTopics[item.id]);
  assert.equal(classifiers.length, 33);
  for (const item of classifiers) {
    const article = topics[classificationArticleTopics[item.id]];
    assert.ok(item.implementation_metadata?.class, `${item.id} needs implementation provenance`);
    assert.ok(item.implementation_metadata?.installed_versions, `${item.id} needs installed-version metadata`);
    assert.ok(Object.keys(item.parameters || {}).length > 0, `${item.id} needs effective parameter defaults`);
    assert.ok(Object.keys(item.parameter_schema || {}).length > 0, `${item.id} needs the live Configure schema`);
    assert.ok(article.references.some((url) => /^https:\/\//.test(url)), `${item.id} needs an algorithm reference`);
    for (const schema of Object.values(item.parameter_schema || {})) {
      for (const option of parameterOptionRecords(schema)) assert.ok(knowledgeSupportStatuses[option.status], `${item.id}: option status is explicit`);
    }
  }
  const regressors = available.filter((item) => regressionArticleTopics[item.id]);
  assert.equal(regressors.length, 37);
  assert.equal(regressors.reduce((sum, item) => sum + Object.keys(item.parameter_schema || {}).length, 0), 309);
  assert.equal(regressors.reduce((sum, item) => sum + Object.values(item.parameter_schema || {}).reduce((n, schema) => n + (schema.options?.length || 0), 0), 0), 174);
  assert.equal(regressors.filter((item) => ["verified", "verified_with_omissions"].includes(item.implementation_metadata?.native_defaults_status)).length, 36);
  for (const item of regressors) {
    const article = topics[regressionArticleTopics[item.id]];
    assert.ok(item.implementation_metadata?.class && Object.keys(item.parameters || {}).length > 0, `${item.id} must retain runtime provenance and effective values`);
    assert.ok(Object.keys(item.parameter_schema || {}).length > 0 && article.references.length > 0, `${item.id} must link the live Configure schema and a source`);
    for (const schema of Object.values(item.parameter_schema || {})) {
      for (const option of parameterOptionRecords(schema)) assert.ok(knowledgeSupportStatuses[option.status], `${item.id}: option status is explicit`);
    }
  }
  const ransacCallableLoss = educationalEntries.find((entry) => entry.name === "RANSAC with custom callable loss");
  assert.equal(ransacCallableLoss?.support_status, "unsupported");
  const clusterers = available.filter((item) => clusteringArticleTopics[item.id]);
  assert.equal(clusterers.length, 13);
  assert.equal(clusterers.reduce((sum, item) => sum + Object.keys(item.parameter_schema || {}).length, 0), 89);
  assert.equal(clusterers.reduce((sum, item) => sum + Object.values(item.parameter_schema || {}).reduce((n, schema) => n + (schema.options?.length || 0), 0), 0), 85);
  assert.equal(clusterers.filter((item) => ["verified", "verified_with_omissions"].includes(item.implementation_metadata?.native_defaults_status)).length, 13);
  for (const item of clusterers) {
    const article = topics[clusteringArticleTopics[item.id]];
    assert.ok(item.implementation_metadata?.class && Object.keys(item.parameters || {}).length > 0, `${item.id} must preserve implementation provenance and MLBench values`);
    assert.ok(Object.keys(item.parameter_schema || {}).length > 0 && article.references.length > 0, `${item.id} must expose its live schema and sources`);
    for (const schema of Object.values(item.parameter_schema || {})) {
      for (const option of parameterOptionRecords(schema)) assert.ok(knowledgeSupportStatuses[option.status], `${item.id}: option status is explicit`);
    }
  }
  const reducers = available.filter((item) => dimensionalityReductionArticleTopics[item.id]);
  assert.equal(reducers.length, 14);
  assert.equal(reducers.reduce((sum, item) => sum + Object.keys(item.parameter_schema || {}).length, 0), 118);
  assert.equal(reducers.reduce((sum, item) => sum + Object.values(item.parameter_schema || {}).reduce((n, schema) => n + (schema.options?.length || 0), 0), 0), 116);
  assert.equal(reducers.filter((item) => item.implementation_metadata?.native_defaults_status === "verified").length, 14);
  for (const item of reducers) {
    const article = topics[dimensionalityReductionArticleTopics[item.id]];
    assert.ok(item.implementation_metadata?.class && item.implementation_metadata?.installed_versions, `${item.id} needs live implementation/version provenance`);
    assert.ok(Object.keys(item.parameters || {}).length > 0 && Object.keys(item.parameter_schema || {}).length > 0, `${item.id} needs effective values and Configure schema`);
    assert.ok(article.scientificFamily && article.references.length > 0, `${item.id} needs its scientific family and direct reference`);
    for (const schema of Object.values(item.parameter_schema || {})) {
      for (const option of parameterOptionRecords(schema)) assert.ok(knowledgeSupportStatuses[option.status], `${item.id}: option support status is explicit`);
    }
  }
  const anomalyDetectors = available.filter((item) => anomalyDetectionArticleTopics[item.id]);
  assert.equal(anomalyDetectors.length, 5);
  assert.equal(anomalyDetectors.reduce((sum, item) => sum + Object.keys(item.parameter_schema || {}).length, 0), 36);
  assert.equal(anomalyDetectors.reduce((sum, item) => sum + Object.values(item.parameter_schema || {}).reduce((n, schema) => n + (schema.options?.length || 0), 0), 0), 32);
  assert.equal(anomalyDetectors.filter((item) => item.implementation_metadata?.native_defaults_status === "verified").length, 5);
  for (const item of anomalyDetectors) {
    const article = topics[anomalyDetectionArticleTopics[item.id]];
    assert.ok(item.implementation_metadata?.class && Object.keys(item.parameters || {}).length && Object.keys(item.parameter_schema || {}).length, `${item.id} needs live implementation and Configure metadata`);
    assert.ok(article.references.length && article.workflow.length === 3, `${item.id} needs article usage content`);
    for (const schema of Object.values(item.parameter_schema || {})) for (const option of parameterOptionRecords(schema)) assert.ok(knowledgeSupportStatuses[option.status]);
  }
  const semiEstimators = available.filter((item) => semiSupervisedArticleTopics[item.id]);
  assert.equal(semiEstimators.length, 3);
  assert.equal(semiEstimators.reduce((sum, item) => sum + Object.keys(item.parameter_schema || {}).length, 0), 17);
  assert.equal(semiEstimators.reduce((sum, item) => sum + Object.values(item.parameter_schema || {}).reduce((n, schema) => n + (schema.options?.length || 0), 0), 0), 8);
  assert.equal(semiEstimators.filter((item) => item.implementation_metadata?.native_defaults_status === "verified").length, 3);
  for (const item of semiEstimators) {
    const article = topics[semiSupervisedArticleTopics[item.id]];
    assert.ok(item.implementation_metadata?.class && Object.keys(item.parameters || {}).length && Object.keys(item.parameter_schema || {}).length, `${item.id} needs live implementation and Configure metadata`);
    assert.ok(article.references.length && article.workflow.length === 3, `${item.id} needs article usage content`);
    for (const schema of Object.values(item.parameter_schema || {})) for (const option of parameterOptionRecords(schema)) assert.ok(knowledgeSupportStatuses[option.status]);
  }
  for (const name of ["K-Medoids", "Fuzzy C-Means", "Louvain Community Detection", "HDBSCAN prediction for new observations", "Callable DBSCAN distance"]) {
    const entry = educationalEntries.find((candidate) => candidate.name === name);
    assert.equal(entry?.support_status, "unsupported", `${name} must remain educational only`);
    assert.equal(entry?.registry_id ?? null, null, `${name} must not become executable`);
  }
  for (const name of ["COPOD", "ECOD", "Angle-Based Outlier Detection (ABOD)", "Clustering-Based Local Outlier Factor (CBLOF)", "Lightweight Online Detector of Anomalies (LODA)", "Deep Support Vector Data Description (Deep SVDD)", "Tri-Training", "FixMatch", "MixMatch", "ReMixMatch", "Mean Teacher", "Virtual Adversarial Training (VAT)"]) {
    const entry = educationalEntries.find((candidate) => candidate.name === name);
    assert.equal(entry?.support_status, "unsupported", `${name} must remain educational only`);
    assert.equal(entry?.registry_id ?? null, null, `${name} must not become executable`);
    assert.ok(entry?.references.some((url) => /^https:\/\//.test(url)), `${name} needs a reference`);
  }
  assert.equal(educationalEntries.find((entry) => entry.name === "Spectral Clustering AMG eigensolver")?.support_status, "unavailable_in_version");
});

test("dataset tutorials cover all eight learning categories using existing local examples", async () => {
  assert.equal(datasetTutorials.length, 17);
  for (const category of ["Anomaly detection", "Classification", "Clustering", "Dimensionality reduction", "Reinforcement", "Regression", "Self-supervised", "Semi-supervised"]) assert.ok(datasetTutorials.some((item) => item.paradigm.toLowerCase().includes(category.toLowerCase())));
  for (const item of datasetTutorials) {
    for (const file of item.file.split(/\s+and\s+/)) await access(new URL(`../${file}`, import.meta.url));
    for (const field of ["roles", "recipe", "evaluation", "interpret"]) assert.ok(item[field].length > 15, `${item.file} missing ${field}`);
  }
  const source = await readFile(new URL("../dataset/README.md", import.meta.url), "utf8");
  assert.match(source, /reference labels are evaluation-only/i);
  assert.match(datasetTutorials.find((item) => item.paradigm === "Nonnegative dimensionality reduction").interpret, /does not make parsing and preprocessing out-of-core/i);
});

test("the existing catalog request stores only selectable educational metadata", async () => {
  const source = await readFile(new URL("../static/js/api/benchmark-api.js", import.meta.url), "utf8");
  const moduleUrl = new URL(`../static/js/api/benchmark-api.js?test=knowledge-${Date.now()}`, import.meta.url).href;
  const oldFetch = globalThis.fetch;
  const previousStorage = globalThis.sessionStorage;
  const saved = new Map();
  globalThis.sessionStorage = { setItem: (key, value) => saved.set(key, value), getItem: (key) => saved.get(key) };
  let requests = 0;
  globalThis.fetch = async () => {
    requests += 1;
    return new Response(JSON.stringify({ installed_versions: { "scikit-learn": "1.10.0", "Pillow": null }, algorithms: [
      { id: "knn", name: "Neighbors", availability: "available", parameters: { n_neighbors: 4 }, parameter_schema: {}, implementation_metadata: { implementation: "native" }, cost_metadata: { level: "configuration_dependent", explanation: "bounded fixture" }, supported_tasks: ["classification"] },
      { id: "old_alias", compatibility_alias_of: "knn", availability: "available" },
      { id: "hidden", availability: "unavailable" },
    ] }), { headers: { "Content-Type": "application/json" } });
  };
  try {
    const api = await import(moduleUrl);
    await Promise.all([api.algorithms(), api.algorithms()]);
    assert.equal(requests, 1);
    const stored = JSON.parse(saved.get("mlbench.knowledge.algorithm-catalog.v1"));
    assert.deepEqual(stored.map((item) => item.id), ["knn"]);
    assert.equal(stored[0].parameters.n_neighbors, 4);
    assert.equal(stored[0].implementation_metadata.implementation, "native");
    assert.deepEqual(stored[0].cost_metadata, { level: "configuration_dependent", explanation: "bounded fixture" });
    assert.deepEqual(stored[0].supported_tasks, ["classification"]);
    assert.equal(saved.get("mlbench.knowledge.registry-count.v1"), "3");
  assert.deepEqual(JSON.parse(saved.get("mlbench.knowledge.installed-versions.v1")), { "scikit-learn": "1.10.0", "Pillow": null });
    assert.ok(Date.parse(saved.get("mlbench.knowledge.algorithm-catalog-updated-at.v1")) > 0);
  } finally {
    globalThis.fetch = oldFetch;
    if (previousStorage === undefined) delete globalThis.sessionStorage;
    else globalThis.sessionStorage = previousStorage;
  }
});

test("coverage reports duplicate catalog IDs and rejects stale discovery snapshots", () => {
  assert.deepEqual(validateKnowledgeCoverage([{ id: "knn" }, { id: "knn" }]), {
    ok: false, total: 2, missing: [], unknown: unknownIdsExcept("knn"), duplicates: ["knn"],
  });
  assert.equal(knowledgeCatalogIsFresh("2026-12-31T12:00:00.000Z", Date.parse("2026-12-31T12:04:59Z")), true);
  assert.equal(knowledgeCatalogIsFresh("2026-12-31T12:00:00.000Z", Date.parse("2026-12-31T12:05:01Z")), false);
  assert.equal(knowledgeCatalogIsFresh("bad timestamp"), false);
});

test("algorithm guides group by category and family and separate support from cost", () => {
  const grouped = groupKnowledgeCatalog([
    { id: "lr", name: "Logistic Regression", family_name: "Linear", paradigm: "supervised", category: "classification" },
    { id: "ridge", name: "Ridge", family_name: "Linear", paradigm: "supervised", category: "regression" },
  ], []);
  assert.equal(grouped.length, 2);
  assert.equal(grouped[0].families[0].name, "Linear");
  assert.equal(algorithmSupportStatus({ availability: "available", cost_metadata: { level: "intrinsic" } }), "supported");
  assert.equal(algorithmSupportStatus({ availability: "restricted" }), "restricted");
  assert.equal(parameterOptionStatus({ deprecated_options: ["old"] }, "old"), "deprecated");
  assert.equal(parameterOptionStatus({ restricted_options: ["large"] }, "large"), "supported with restrictions");
  assert.equal(parameterOptionStatus({ not_applicable_options: ["precomputed"] }, "precomputed"), "not applicable");
  assert.match(parameterOptionDescription({ restricted_options: ["x"], option_restrictions: { x: "dense memory cap" } }, "x"), /supported with restrictions: dense memory cap/);
  assert.equal(unimplementedReferences.length, 4);
  assert.ok(unimplementedReferences.every((entry) => /not registered|executable/.test(entry.status)));
});

test("educational alternatives remain under families across all eight learning categories", () => {
  const categoryNames = new Set(educationalEntries.map((entry) => entry.category));
  assert.deepEqual([...categoryNames].sort(), ["anomaly_detection", "classification", "clustering", "dimensionality_reduction", "regression", "reinforcement", "self_supervised", "semi_supervised"]);
  for (const category of categoryNames) {
    assert.ok(educationalEntries.some((entry) => entry.category === category && entry.kind === "algorithm" && entry.support_status === "unsupported"), `${category} needs an educational unsupported algorithm`);
  }
  const grouped = groupKnowledgeCatalog([
    { id: "decision_tree_clf", name: "CART", family_name: "Decision Tree", learning_paradigm: "supervised", category: "classification" },
    { id: "extra_tree_clf", name: "Extra Tree Classifier", family_name: "Forests and Randomized Trees", learning_paradigm: "supervised", category: "classification" },
  ]);
  const decisionFamily = grouped.find((item) => item.category === "classification").families.find((item) => item.name === "Decision Tree");
  assert.ok(decisionFamily.algorithms.some((item) => item.id === "decision_tree_clf"));
  const extraTree = decisionFamily.educational.find((item) => item.name === "ExtraTreeClassifier");
  assert.equal(extraTree.support_status, "supported");
  assert.equal(extraTree.registry_id, "extra_tree_clf");
  for (const entry of educationalEntries) {
    assert.ok(entry.official_name && entry.explanation && entry.implementation && entry.reason && entry.references.length, `${entry.name} needs source, explanation, reason, and reference`);
  }
  assert.equal(educationalEntries.filter((entry) => entry.kind === "algorithm" && entry.support_status === "unsupported").length, 43);
  assert.equal(educationalEntries.filter((entry) => entry.kind === "option" && entry.support_status === "unsupported").length, 14);
  assert.equal(educationalEntries.filter((entry) => entry.support_status === "deprecated").length, 3);
  assert.equal(educationalEntries.some((entry) => entry.name === "Partial Least Squares Regression"), false);
  assert.equal(educationalEntries.some((entry) => entry.name === "Affinity Propagation"), false);
  for (const name of ["Pairwise Controlled Manifold Approximation (PaCMAP)", "TriMap", "Classical Multidimensional Scaling (MDS)", "Nonmetric Multidimensional Scaling", "Neighborhood Components Analysis (NCA)", "Variational Autoencoder (VAE)"]) {
    const entry = educationalEntries.find((item) => item.name === name);
    assert.equal(entry?.category, "dimensionality_reduction", `${name} stays under the dimensionality-reduction category`);
    assert.equal(entry?.support_status, "unsupported", `${name} is educational only`);
    assert.equal(entry?.registry_id ?? null, null, `${name} must not become executable`);
  }
  const byol = educationalEntries.find((entry) => entry.name === "BYOL");
  const barlow = educationalEntries.find((entry) => entry.name === "Barlow Twins");
  const mae = educationalEntries.find((entry) => entry.name === "Masked Autoencoder (MAE)");
  assert.equal(byol.family_name, "Bootstrap and Self-Distillation");
  assert.equal(barlow.family_name, "Redundancy Reduction");
  assert.equal(mae.family_name, "Masked Reconstruction");
  assert.equal(Object.keys(knowledgeSupportStatuses).length, 7);
  assert.equal(matchesSupportFilter({ support_status: "unavailable_in_version" }, "unavailable_in_version"), true);
  assert.equal(matchesSupportFilter({ support_status: "not_applicable" }, "not_applicable"), true);
});

test("educational options have individual status and remain separate from executable registry entries", () => {
  const options = educationalEntries.filter((entry) => entry.kind === "option");
  assert.equal(options.length, 17);
  assert.equal(options.filter((entry) => entry.support_status === "unsupported").length, 14);
  assert.equal(options.filter((entry) => entry.support_status === "deprecated").length, 2);
  assert.equal(options.filter((entry) => entry.support_status === "unavailable_in_version").length, 1);
  assert.ok(options.every((entry) => entry.name && entry.reason && entry.implementation && entry.references.length && !entry.registry_id));
  assert.ok(options.every((entry) => knowledgeSupportStatuses[entry.support_status]), "each educational option must use a visible explicit support status");
  assert.deepEqual(options.map((entry) => entry.name), [
    "Callable SVC kernel", "LogisticRegression liblinear solver (deprecated)", "SVC probability calibration (deprecated)",
    "Custom covariance-estimator objects", "Callable neighbor metric", "Composite or callable kernel",
    "RANSAC with custom callable loss", "HDBSCAN prediction for new observations", "Callable DBSCAN distance", "Spectral Clustering AMG eigensolver",
    "KernelPCA callable kernel", "LOF novelty prediction", "One-Class SVM gamma control",
    "Label Propagation with a custom callable kernel", "Arbitrary SelfTrainingClassifier estimator object", "Softmax / Boltzmann action selection", "Upper-Confidence-Bound (UCB) action selection",
  ]);
});

test("support filtering exposes explicit runtime option states and does not count education as selectable", () => {
  const runtime = expectedIds.map((id) => ({ id, name: id, family_name: id, learning_paradigm: "supervised", category: "classification" }));
  const counts = knowledgeCoverageCounts(139, runtime);
  assert.deepEqual(counts, {
    registered: 139, selectable: 138, documentedSelectable: 138,
    educationalUnsupported: educationalEntries.filter((entry) => entry.kind === "algorithm" && entry.support_status === "unsupported").length,
    coverageValid: true,
  });
  assert.equal(categoryCoverage(runtime).length, 8);
  assert.equal(educationalEntries.every((entry) => !entry.id), true);
  assert.equal(selectableAlgorithms(educationalEntries).length, 0);
  assert.equal(parameterOptionDescription({ unsupported_options: ["callable"] }, "callable"), "callable (unsupported)");
  assert.equal(parameterOptionDescription({ deprecated_options: ["old"] }, "old"), "old (deprecated)");
  assert.equal(matchesSupportFilter({ availability: "available" }, "supported"), true);
  assert.equal(matchesSupportFilter({ availability: "restricted" }, "restricted"), true);
  assert.equal(matchesSupportFilter({ availability: "available", parameter_schema: { kernel: { options: ["rbf"], unsupported_options: ["callable"] } } }, "unsupported"), true);
  assert.equal(matchesSupportFilter({ implementation_status: "deprecated" }, "deprecated"), true);
  assert.equal(matchesSupportFilter({ availability: "available" }, "deprecated"), false);
});

test("Knowledge Center status filter and registry-derived variant/parameter indicators are rendered locally", async () => {
  const page = await readFile(new URL("../static/knowledge-center.html", import.meta.url), "utf8");
  const renderer = await readFile(new URL("../static/js/knowledge-center-page.mjs", import.meta.url), "utf8");
  const content = await readFile(new URL("../static/js/knowledge-content.mjs", import.meta.url), "utf8");
  assert.match(page, /id="supportFilter"/);
  for (const status of ["all", "supported", "partially_supported", "restricted", "unsupported", "deprecated", "unavailable_in_version", "not_applicable"]) assert.match(page, new RegExp(`value="${status}"`));
  assert.match(renderer, /matchesSupportFilter/);
  assert.match(renderer, /parameterOptionStatus/);
  assert.match(renderer, /function makeTaxonomyEducationalRecords\(catalog\)/);
  assert.match(renderer, /taxonomyEducationalCatalog = makeTaxonomyEducationalRecords\(canonicalCatalog\)/);
  assert.match(renderer, /knowledgeCatalogCounts\(canonicalCatalog/);
  assert.match(renderer, /buildKnowledgeCatalog\(state.catalog, allSections, educationalEntries, runtimeArticles, unimplementedReferences, sharedSupervisedOptionGroups, supervisedOptionMappings\)/);
  assert.match(renderer, /catalogEncyclopediaSections\(canonicalCatalog\)/);
  assert.match(renderer, /catalogEncyclopediaSections\(canonicalCatalog\)/);
  assert.match(renderer, /familyGroupFor/);
  assert.match(content, /renderKnowledgeEntryHtml/);
  assert.match(content, /renderLegacyKnowledgeSources/);
  assert.match(renderer, /renderKnowledgeEntryHtml\(\{ \.\.\.item, search_query: currentSearchQuery \}\)/);
  assert.match(renderer, /renderLegacyKnowledgeSources\(preservedSources, currentSearchQuery\)/);
  assert.match(renderer, /#algorithm\//);
  assert.doesNotMatch(renderer, /benchmark\s*\(|fetch\s*\(/);
});

test("canonical catalog maps every runtime ID and excludes aliases while retaining distinct educational identities", () => {
  const registry = [
    { id: "cart", name: "Decision Tree", category: "classification", family_name: "CART" },
    { id: "id3", name: "Decision Tree", category: "classification", family_name: "Categorical ID3" },
    { id: "alias", compatibility_alias_of: "cart", name: "Decision Tree" },
  ];
  const sections = [{ id: "classification", title: "Classification", groups: [
    { name: "CART", entries: [{ name: "CART article", kind: "algorithm", runtime_id: "cart", support_status: "supported" }] },
    { name: "Categorical ID3", entries: [{ name: "ID3 article", kind: "algorithm", runtime_id: "id3", support_status: "supported" }] },
    { name: "Decision Tree", entries: [{ name: "Decision Tree", kind: "algorithm", support_status: "unsupported", article: { id: "edu-id3" } }] },
  ] }];
  const catalog = buildKnowledgeCatalog(registry, sections);
  assert.equal(catalog.filter((item) => item.kind === "runtime").length, 2);
  assert.equal(catalog.filter((item) => item.kind === "educational").length, 1);
  assert.equal(new Set(catalog.map((item) => item.identity)).size, 3);
  assert.equal(catalog.find((item) => item.runtimeId === "cart").article.name, "CART article");
  assert.equal(catalog.find((item) => item.runtimeId === "id3").article.name, "ID3 article");
  assert.equal(knowledgeCatalogCounts(catalog, 3).selectable, 2);
  assert.equal(knowledgeCatalogCounts(catalog, 3).registered, 3);
});

test("Executable support and availability stay synchronized across Knowledge Center views and Library Directory", async () => {
  const introducedIds = [
    "xgboost_clf", "xgboost_reg", "lightgbm_clf", "lightgbm_reg", "catboost_clf", "catboost_reg", "ebm_clf", "ebm_reg",
    "fuzzy_cmeans", "hdbscan_external", "pyclustering_cure", "pyclustering_rock", "pyclustering_bang",
    "pyod_hbos", "pyod_ecod", "pyod_cblof", "pyod_abod", "pyod_loda", "pyod_knn", "pyod_pca", "pyod_inne",
    "umap", "opentsne", "pacmap",
  ];
  const dependencyById = (id) => id.startsWith("pyod_") ? ["pyod"] : id === "umap" ? ["umap-learn"] : id === "opentsne" ? ["openTSNE"] : id === "pacmap" ? ["PaCMAP", "faiss-cpu"] : ["optional-backend"];
  const registry = introducedIds.map((id, index) => ({
    id, name: id, category: "classification", implementation_status: "implemented",
    availability: index % 2 ? "unavailable" : "available",
    availability_reason: index % 2 ? "Optional backend is not installed." : null,
    optional_dependencies: dependencyById(id),
    parameter_schema: { native_option: { type: "integer", minimum: 2, restricted_options: ["bounded"] } },
    default_parameters: { native_option: 3 },
    implementation_metadata: { library: dependencyById(id)[0], class: `${id}Native`, module: `algorithms.${id}`, installed_versions: index % 2 ? {} : { [dependencyById(id)[0]]: "1.2.3" }, resource_overrides: { n_jobs: 1 } },
  }));
  const sourceEntries = introducedIds.map((id) => ({ name: `${id} article`, kind: "algorithm", runtime_id: id, support_status: "unsupported" }));
  const sections = [{ id: "classification", title: "Algorithms", letter: "A", groups: [{ name: "Introduced implementations", entries: sourceEntries }] }];
  const catalog = buildKnowledgeCatalog(registry, sections);
  const runtimes = catalog.filter((record) => record.kind === "runtime");
  assert.equal(runtimes.length, introducedIds.length);
  assert.equal(knowledgeCatalogCounts(catalog, registry.length).registeredRuntime, introducedIds.length);
  assert.equal(knowledgeCatalogCounts(catalog, registry.length).selectable, registry.filter((item) => item.availability !== "unavailable").length);
  for (const item of registry) {
    const record = catalog.find((candidate) => candidate.runtimeId === item.id);
    assert.equal(record.support, "supported", item.id);
    assert.equal(record.availability, item.availability, item.id);
    assert.equal(record.registry, item);
    assert.equal(algorithmSupportStatus(item), "supported", item.id);
    assert.ok(searchKnowledgeCatalog(buildKnowledgeSearchIndex(catalog), item.availability).has(record.identity));
  }

  const projected = catalogEncyclopediaSections(catalog).flatMap((section) => section.groups.flatMap((group) => group.entries));
  for (const record of runtimes) {
    const article = projected.find((entry) => entry.runtime_id === record.runtimeId);
    assert.equal(article.support_status, record.support);
    assert.equal(article.availability_status, record.availability);
    assert.equal(article.implementation, `${record.registry.implementation_metadata.library} · ${record.registry.implementation_metadata.class}`);
    assert.deepEqual(article.native_parameters, record.registry.parameter_schema);
    assert.deepEqual(article.native_defaults, record.registry.default_parameters);
    assert.deepEqual(article.restrictions, record.registry.restrictions || record.registry.resource_limits || {});
  }
  const taxonomy = buildKnowledgeTaxonomy(catalog);
  for (const record of runtimes) {
    const node = taxonomy.nodes.find((item) => item.recordIdentity === record.identity);
    assert.equal(node.support, record.support);
    assert.equal(node.availability, record.availability);
  }

  const libraries = [...new Set(registry.map((item) => item.implementation_metadata.library))].map((name) => ({
    id: name.toLowerCase().replaceAll(" ", "-"), name, distribution: name, import_namespace: name, implementation_mappings: [],
  }));
  const synchronized = synchronizeLibraryImplementations(libraries, registry);
  const mappings = synchronized.flatMap((library) => library.mappings);
  for (const item of registry) {
    const mapping = mappings.find((candidate) => candidate.algorithmId === item.id);
    assert.ok(mapping, `${item.id} should appear in its library mapping`);
    assert.equal(mapping.supportStatus, "supported");
    assert.equal(mapping.availabilityStatus, item.availability);
    assert.equal(mapping.implementationMetadata, item.implementation_metadata);
    assert.deepEqual(mapping.parameterSchema, item.parameter_schema);
    assert.deepEqual(mapping.defaults, item.default_parameters);
  }

  const center = await readFile(new URL("../static/js/knowledge-center-page.mjs", import.meta.url), "utf8");
  const resources = await readFile(new URL("../static/js/resources-page.mjs", import.meta.url), "utf8");
  assert.match(center, /data-availability="\$\{escapeHtml\(effectiveAvailability\)\}"/);
  assert.match(center, /data-availability="\$\{escapeHtml\(item\.availability \|\| "unknown"\)\}"/);
  assert.match(center, /runtimeContractHtml\(runtimeRecords\)/);
  assert.match(center, /data-availability="\$\{escapeHtml\(node\.availability \|\| "not_applicable"\)\}"/);
  assert.match(resources, /synchronizeLibraryImplementations\(module\.libraryEntries, runtime\)/);
  assert.match(resources, /data-implementation-availability/);
});

test("canonical catalog resolves the live selectable registry exactly once and preserves independent articles", () => {
  const registry = expectedIds.map((id) => ({ id, name: id, category: "classification" }));
  const articleMap = Object.fromEntries(expectedIds.map((id) => [id, { title: id }]));
  const catalog = buildKnowledgeCatalog(registry, encyclopediaSections, [], articleMap);
  const runtimes = catalog.filter((item) => item.kind === "runtime");
  assert.equal(runtimes.length, expectedIds.length);
  assert.deepEqual(runtimes.map((item) => item.runtimeId).sort(), [...expectedIds].sort());
  assert.ok(runtimes.every((item) => item.articleContent?.title === item.runtimeId));
  assert.equal(new Set(catalog.map((item) => item.identity)).size, catalog.length);
  assert.ok(catalog.some((item) => item.kind === "educational"));
  const educationalArticleIds = new Set(catalog.filter((item) => item.kind === "educational").map((item) => item.educationalId));
  for (const article of supervisedEducationalArticles) assert.ok(educationalArticleIds.has(article.id), `lost educational article ${article.id}`);
});

test("scientific option tables stay inside their article and preserve normal word wrapping", async () => {
  const renderer = await readFile(new URL("../static/js/knowledge-center-page.mjs", import.meta.url), "utf8");
  const styles = await readFile(new URL("../static/css/knowledge-center.css", import.meta.url), "utf8");
  assert.match(renderer, /class="table-scroll"/);
  assert.match(styles, /\.table-scroll\{width:100%;max-width:100%;min-width:0;overflow-x:auto/);
  assert.match(styles, /\.supervised-option-table th:first-child\{[^}]*word-break:normal/);
  assert.match(styles, /\.encyclopedia-entry-grid\{grid-template-columns:minmax\(0,1fr\)/);
  assert.match(styles, /@media\(max-width:600px\)/);
});

test("all knowledge sources enter the canonical catalog and the compatibility A–S projection derives from it", () => {
  const registry = expectedIds.map((id) => ({ id, name: id, category: "classification" }));
  const catalog = buildKnowledgeCatalog(registry, encyclopediaSections, educationalEntries, {}, unimplementedReferences);
  const stableIds = new Set(catalog.map((record) => record.identity));
  for (const entry of educationalEntries) {
    if (entry.registry_id) assert.ok(catalog.find((record) => record.runtimeId === entry.registry_id)?.crossReferences?.includes(entry));
    else if (entry.canonical_article_id) assert.ok(catalog.find((record) => record.educationalId === entry.canonical_article_id)?.crossReferences?.includes(entry));
    else assert.ok(catalog.some((record) => record.sourceEntry === entry || record.crossReferences?.includes(entry)));
  }
  for (const reference of unimplementedReferences) assert.ok(catalog.some((record) => record.sourceEntry?.name === reference.title), `legacy reference missing: ${reference.title}`);
  for (const item of educationalEntries.filter((entry) => entry.kind === "algorithm" && !entry.registry_id && !entry.canonical_article_id)) {
    assert.ok(catalog.some((record) => (record.sourceEntry === item || record.crossReferences?.includes(item)) && record.kind === "educational"), `unsupported educational record missing: ${item.name}`);
  }
  const taxonomyAlgorithms = catalogTaxonomyEntries(catalog);
  assert.ok(taxonomyAlgorithms.some((record) => record.support === "unsupported"));
  const renderedSections = catalogEncyclopediaSections(catalog);
  for (const reference of unimplementedReferences) {
    const rendered = renderedSections.flatMap((section) => section.groups.flatMap((group) => group.entries)).find((entry) => entry.name === reference.title);
    assert.ok(rendered, `legacy entry is unreachable from encyclopedia: ${reference.title}`);
    assert.ok(rendered.references.some((url) => reference.links.includes(url)));
  }
  const unsupportedNames = educationalEntries.filter((entry) => entry.kind === "algorithm" && entry.support_status === "unsupported").map((entry) => entry.name);
  for (const name of unsupportedNames) {
    assert.ok(catalog.some((record) => record.kind === "educational" && (record.name === name || record.crossReferences?.some((entry) => entry.name === name))));
    assert.ok(taxonomyAlgorithms.some((record) => record.kind === "educational" && (record.name === name || record.crossReferences?.some((entry) => entry.name === name))));
  }
  const options = catalog.filter((record) => record.kind === "option");
  assert.equal(options.length, educationalEntries.filter((entry) => entry.kind === "option" && !entry.registry_id).length);
  assert.ok(taxonomyAlgorithms.filter((record) => record.kind === "topic").length > 100, "legacy source topics remain reachable without relying on a stale fixed count");
  assert.equal(new Set(taxonomyAlgorithms.map((record) => record.identity)).size, taxonomyAlgorithms.length);
  const view = catalogEncyclopediaSections(catalog);
  assert.equal(view.length, 19);
  assert.ok(view.every((section) => section.groups.length > 0));
  const future = { id: "future_article", name: "Future Method", kind: "algorithm", support_status: "unsupported", article: { id: "future_method_id" } };
  const extended = encyclopediaSections.map((section) => section.id === "classification" ? {
    ...section, groups: [...section.groups, { name: "Future Family", purpose: "", math: "", process: "", assumptions: "", complexity: "", strengths: "", limits: "", inputs: "", example: "", related: "", references: [], entries: [future] }],
  } : section);
  const withFuture = buildKnowledgeCatalog(registry, extended, educationalEntries);
  assert.ok(withFuture.some((record) => record.educationalId === "future_method_id"));
  assert.ok(catalogEncyclopediaSections(withFuture).find((section) => section.id === "classification").groups.some((group) => group.entries.includes(future)));
  assert.ok(catalogTaxonomyEntries(withFuture).some((record) => record.name === "Future Method"), "future family method must enter the taxonomy automatically");
});

test("Advanced records share canonical identities, families, options, and search", () => {
  assert.ok(advancedEducationalArticles.length >= 200);
  assert.ok(advancedScientificOptions.length >= 100);
  assert.equal(new Set(advancedEducationalArticles.map((item) => item.id)).size, advancedEducationalArticles.length);
  const registry = expectedIds.map((id) => ({ id, name: id, category: "classification" }));
  const catalog = buildKnowledgeCatalog(registry, encyclopediaSections, [], {});
  const records = catalog.filter((record) => record.educationalId && advancedEducationalArticles.some((item) => item.id === record.educationalId));
  assert.equal(records.length, advancedEducationalArticles.length, "every advanced article has one canonical catalog identity");
  assert.equal(new Set(records.map((record) => record.identity)).size, records.length);
  const taxonomy = catalogTaxonomyEntries(catalog);
  for (const item of advancedEducationalArticles) {
    const record = records.find((candidate) => candidate.educationalId === item.id);
    assert.ok(record, `${item.id} missing from canonical catalog`);
    assert.equal(record.family, item.family);
    assert.equal(taxonomy.filter((candidate) => candidate.educationalId === item.id).length, 1);
    assert.ok(catalogEncyclopediaSections(catalog).some((section) => section.id === item.category && section.groups.some((group) => group.name === item.family && group.entries.some((entry) => entry.article?.id === item.id))));
    if (item.support_status === "unsupported") assert.equal(record.runtimeId, null);
  }
  const optionArticles = advancedEducationalArticles.filter((item) => item.options.length);
  assert.ok(optionArticles.length > 40);
  assert.ok(optionArticles.every((item) => item.options.every((option) => advancedScientificOptions.some((definition) => definition.id === option.id))));
  const renderedArticle = optionArticles[0];
  const renderedEntry = records.find((record) => record.educationalId === renderedArticle.id);
  const encyclopediaHtml = renderKnowledgeEntryHtml({ name: renderedEntry.name, official_name: renderedEntry.name, source_record: renderedEntry.sourceEntry,
    references: renderedEntry.article.references, support_status: renderedEntry.support, source_kind: renderedEntry.article.kind });
  assert.match(encyclopediaHtml, /Independent scientific article/);
  assert.match(encyclopediaHtml, /Variants and scientific options/);
  assert.ok(renderedArticle.options.every((option) => encyclopediaHtml.includes(option.name)));
  const index = buildKnowledgeSearchIndex(catalog);
  for (const query of ["Random Forest", "LBFGS", "RBF", "Gaussian Process", "scikit-learn", "A*", "D*", "IDA*"]) {
    assert.ok(searchKnowledgeCatalog(index, query).size > 0, `canonical search misses ${query}`);
  }
  const rendered = renderKnowledgeEntryHtml({ name: "A*", support_status: "unsupported", source_record: records.find((record) => record.name.includes("A*"))?.sourceEntry, references: [] });
  assert.doesNotMatch(rendered, /<script/i);
});

test("Tree and graph derive a bounded acyclic hierarchy from the canonical catalog", () => {
  const registry = expectedIds.map((id) => ({ id, name: id.replaceAll("_", " "), category: "classification",
    ...(id === "logistic_regression" ? { implementation_metadata: { library: "scikit-learn", class: "LogisticRegression", installed_versions: { "scikit-learn": "1.10.0" } } } : {}) }));
  const catalog = buildKnowledgeCatalog(registry, encyclopediaSections, educationalEntries, {}, unimplementedReferences,
    sharedSupervisedOptionGroups, supervisedOptionMappings);
  const taxonomy = buildKnowledgeTaxonomy(catalog);
  const nodeById = new Map(taxonomy.nodes.map((node) => [node.id, node]));
  const recordNodes = taxonomy.nodes.filter((node) => node.id.startsWith("record:"));
  assert.equal(recordNodes.length, catalog.length, "one canonical identity maps to one article node");
  assert.equal(new Set(recordNodes.map((node) => node.recordIdentity)).size, catalog.length);
  for (const record of catalog) assert.ok(nodeById.has(`record:${record.identity}`), `${record.identity} must resolve in both views`);
  const pathFor = (runtimeId) => {
    const path = [];
    let node = nodeById.get(`record:runtime:${runtimeId}`);
    while (node) { path.unshift(node.name); node = nodeById.get(node.primaryParentId || node.parentIds[0]); }
    return path;
  };
  assert.deepEqual(pathFor("logistic_regression").slice(0, 4), ["Machine Learning Knowledge Center", "Machine Learning", "Supervised Learning", "Classification"]);
  assert.ok(pathFor("kmeans").includes("Unsupervised Learning"), "K-Means is placed in the unsupervised branch");
  assert.ok(pathFor("q_learning").includes("Reinforcement Learning"), "Q-Learning is placed in the reinforcement-learning branch");
  assert.ok(taxonomy.nodes.some((node) => node.type === "option-category" && node.name === "Solvers"));
  assert.ok(taxonomy.nodes.some((node) => node.type === "configuration-value" && node.name.toLowerCase() === "lbfgs"));
  const implementationNode = taxonomy.nodes.find((node) => node.type === "library-implementation");
  assert.equal(implementationNode.name, "scikit-learn · LogisticRegression");
  assert.ok(nodeById.get("record:runtime:logistic_regression").childIds.includes(implementationNode.id), "implementation records remain subordinate to their scientific record");
  assert.ok(taxonomy.nodes.some((node) => node.type === "algorithm-variant" && node.name === "LVQ1"), "documented scientific variants have their own hierarchy level");
  assert.ok(taxonomy.edges.some((edge) => edge.relation === "cross-classifies"), "secondary scientific classifications are linked without duplicate article nodes");
  for (const edge of taxonomy.edges) assert.ok(nodeById.has(edge.source) && nodeById.has(edge.target));
  const visiting = new Set(), visited = new Set();
  const visit = (id) => {
    if (visiting.has(id)) return false;
    if (visited.has(id)) return true;
    visiting.add(id);
    for (const child of nodeById.get(id).childIds) if (!visit(child)) return false;
    visiting.delete(id); visited.add(id); return true;
  };
  assert.ok(visit(taxonomy.rootId), "taxonomy relationships form a DAG");
  const unsupported = catalog.find((record) => record.support === "unsupported");
  assert.ok(unsupported);
  assert.equal(nodeById.get(`record:${unsupported.identity}`).support, "unsupported");
  const matching = catalog.filter((record) => /random forest/i.test(record.name)).map((record) => record.identity);
  const projection = projectKnowledgeTaxonomy(taxonomy, { matchingIdentities: matching, hasSearch: true, matchLimit: 1 });
  assert.equal(projection.matchCount, matching.length);
  assert.equal(projection.shownMatchCount, Math.min(matching.length, 1));
  assert.ok(projection.nodes.some((node) => node.type === "family"));
  const crossEdge = taxonomy.edges.find((edge) => edge.relation === "cross-classifies");
  if (crossEdge) {
    const crossRecord = nodeById.get(crossEdge.target);
    const crossProjection = projectKnowledgeTaxonomy(taxonomy, { matchingIdentities: [crossRecord.recordIdentity], hasSearch: true });
    for (const parentId of crossRecord.parentIds) assert.ok(crossProjection.visibleIds.includes(parentId), `search includes secondary classification ancestor ${parentId}`);
  }
  const layout = layoutKnowledgeTaxonomyGraph(projection, taxonomy.rootId);
  assert.equal(layout.positions.length, projection.nodes.length);
  assert.equal(new Set(layout.positions.map((item) => item.id)).size, projection.nodes.length);
  const collapsed = projectKnowledgeTaxonomy(taxonomy, { expandedNodeIds: [taxonomy.rootId], hasSearch: false });
  const selectedDomain = collapsed.nodes.find((node) => node.type === "domain");
  const expandedBranch = projectKnowledgeTaxonomy(taxonomy, { expandedNodeIds: [taxonomy.rootId, selectedDomain.id], hasSearch: false });
  assert.ok(expandedBranch.nodes.length > collapsed.nodes.length, "one graph expansion reveals only the selected domain's direct children");
  assert.ok(expandedBranch.nodes.length < taxonomy.nodes.length / 10, "graph navigation remains bounded and progressive");
  assert.equal(projectKnowledgeTaxonomy(taxonomy, { expandedNodeIds: [taxonomy.rootId], hasSearch: false }).nodes.length, collapsed.nodes.length,
    "collapsing a branch returns to the bounded root projection");
  const bounded = projectKnowledgeTaxonomy(taxonomy, { expandedNodeIds: taxonomy.nodes.map((node) => node.id), maxVisibleNodes: 25, hasSearch: false });
  assert.ok(bounded.nodes.length <= 25, "even repeated expansion requests must respect the hard visible-node limit");
  assert.ok(bounded.capped && bounded.omitted.length > 0, "the projection must report relationships that remain outside the visible bound");
  const edgeBounded = projectKnowledgeTaxonomy(taxonomy, { matchingIdentities: catalog.map((record) => record.identity), hasSearch: true, maxVisibleNodes: taxonomy.nodes.length, maxVisibleEdges: 12 });
  assert.equal(edgeBounded.edges.length, 12, "highly connected search results must respect the edge rendering limit");
  assert.ok(edgeBounded.capped && edgeBounded.omittedEdgeCount > 0, "omitted relationship edges must be explicitly reported");
  const hardBounded = projectKnowledgeTaxonomy(taxonomy, { expandedNodeIds: taxonomy.nodes.map((node) => node.id), maxVisibleNodes: taxonomy.nodes.length, maxVisibleEdges: taxonomy.edges.length, hasSearch: false });
  assert.ok(hardBounded.nodes.length <= 160 && hardBounded.edges.length <= 480, "caller options cannot raise the graph's hard DOM bounds");
  const index = buildKnowledgeSearchIndex(catalog);
  for (const record of catalogTaxonomyEntries(catalog).filter((item) => /random forest/i.test(item.name))) {
    assert.ok(searchKnowledgeCatalog(index, "Random Forest").has(record.identity));
  }
  const future = { name: "Future Graph Method", kind: "algorithm", support_status: "unsupported", article: {
    id: "future_graph_method", variants: [{ id: "future_graph_variant", name: "Future Graph Variant" }],
  } };
  const extended = encyclopediaSections.map((section) => section.id === "classification" ? { ...section,
    groups: [...section.groups, { name: "Future Graph Family", entries: [future] }],
  } : section);
  const futureCatalog = buildKnowledgeCatalog(registry, extended, educationalEntries);
  const withFuture = buildKnowledgeTaxonomy(futureCatalog);
  assert.ok(withFuture.nodes.some((node) => node.recordIdentity?.includes("future_graph_method")), "new canonical educational records automatically enter tree and graph data");
  assert.ok(withFuture.nodes.some((node) => node.type === "algorithm-variant" && node.name === "Future Graph Variant"));
  const futureRecord = futureCatalog.find((record) => record.educationalId === "future_graph_method");
  assert.ok(searchKnowledgeCatalog(buildKnowledgeSearchIndex(futureCatalog), "Future Graph Variant").has(futureRecord.identity), "future variants enter the shared Quick Search index");
});

test("canonical taxonomy keeps every primary record under the ordered scientific hierarchy", () => {
  const registry = expectedIds.map((id) => ({ id, name: id.replaceAll("_", " "),
    category: id === "linear_contrastive" ? "contrastive_learning" : "classification" }));
  const catalog = buildKnowledgeCatalog(registry, encyclopediaSections, educationalEntries, {}, unimplementedReferences,
    sharedSupervisedOptionGroups, supervisedOptionMappings);
  const taxonomy = buildKnowledgeTaxonomy(catalog);
  const byId = new Map(taxonomy.nodes.map((node) => [node.id, node]));
  const root = byId.get(taxonomy.rootId);
  const rootDomains = root.childIds.map((id) => byId.get(id));
  assert.deepEqual(rootDomains.map((node) => node.name), [
    "Machine Learning", "Deep Learning and Neural Networks", "Generative AI", "Classical AI and Search",
    "Mathematical and Statistical Foundations", "Learning Strategies", "Specialized Applications", "ML Engineering and Methodology",
  ]);
  assert.equal(new Set(rootDomains.map((node) => node.name)).size, rootDomains.length);
  assert.ok(rootDomains.every((domain) => taxonomy.nodes.some((node) => node.id.startsWith("record:") && node.primaryParentId && (() => {
    let parent = byId.get(node.primaryParentId);
    while (parent) { if (parent.id === domain.id) return true; parent = byId.get(parent.primaryParentId || parent.parentIds[0]); }
    return false;
  })())), "every top-level domain must contain at least one primary record");
  assert.ok(rootDomains.every((domain) => !["Classification", "Regression", "Clustering", "Recommendation and learning to rank", "contrastive_learning"].includes(domain.name)));
  const primaryPath = (identity) => {
    const path = [];
    let node = byId.get(`record:${identity}`);
    while (node) { path.unshift(node.name); node = byId.get(node.primaryParentId || node.parentIds[0]); }
    return path;
  };
  assert.ok(primaryPath("runtime:logistic_regression").includes("Classification"));
  assert.ok(primaryPath("runtime:linear_regression").includes("Regression"));
  assert.ok(primaryPath("runtime:kmeans").includes("Clustering"));
  const contrastivePath = primaryPath("runtime:linear_contrastive");
  assert.ok(contrastivePath.includes("Self-Supervised Learning"));
  assert.ok(contrastivePath.includes("Contrastive Representation Learning"));
  assert.ok(!contrastivePath.includes("contrastive_learning"), "internal category identifiers must not appear as labels");
  const contrastiveRecord = byId.get("record:runtime:linear_contrastive");
  assert.ok(taxonomy.edges.some((edge) => edge.relation === "cross-classifies" && edge.target === contrastiveRecord.id),
    "contrastive representation keeps its secondary representation-learning placement");
  const recommendation = catalog.find((record) => record.name === "Learning to Rank");
  assert.ok(primaryPath(recommendation.identity).includes("Specialized Applications"));
  const recordNodes = taxonomy.nodes.filter((node) => node.id.startsWith("record:"));
  assert.equal(recordNodes.length, catalog.length, "every scientific record has exactly one canonical record node");
  assert.ok(recordNodes.every((node) => node.primaryParentId && byId.has(node.primaryParentId)), "every record has a valid primary parent");
  assert.ok(taxonomy.nodes.filter((node) => ["domain", "paradigm", "task"].includes(node.type))
    .every((node) => !/^[a-z]+(?:_[a-z]+)+$/.test(node.name)), "taxonomy labels must not leak raw identifiers");
  const visiting = new Set(), visited = new Set();
  const visit = (id) => {
    if (visiting.has(id)) return false;
    if (visited.has(id)) return true;
    visiting.add(id);
    for (const childId of byId.get(id).childIds) if (!visit(childId)) return false;
    visiting.delete(id); visited.add(id); return true;
  };
  assert.ok(visit(taxonomy.rootId), "canonical parents and secondary relationships remain acyclic");
  assert.ok(recordNodes.every((node) => visited.has(node.id)), "every original educational/runtime record remains reachable from the root");
});

test("Encyclopedia renders the canonical scientific hierarchy", async () => {
  const renderer = await readFile(new URL("../static/js/knowledge-center-page.mjs", import.meta.url), "utf8");
  const filterMarkup = renderer.slice(renderer.indexOf("function updateEncyclopediaFilters()"), renderer.indexOf("function knowledgeLibraryMatchesHtml()"));
  const encyclopediaRender = renderer.slice(renderer.indexOf("function renderEncyclopedia(search = \"\")"), renderer.indexOf("function hydrateEncyclopediaBranch(details)"));
  assert.match(renderer, /activeKnowledgeView === "taxonomy" \|\| activeKnowledgeView === "encyclopedia"/, "both views must construct the same active canonical hierarchy");
  assert.match(encyclopediaRender, /activeTaxonomyDomains\.map\(\(domain\) => taxonomyDomainHtml\(domain, search, "encyclopedia"\)\)/, "the production Encyclopedia renderer must emit canonical domain branches");
  assert.doesNotMatch(encyclopediaRender, /encyclopediaSections|part\.letter|part\.groups/, "the visible Encyclopedia must not enumerate legacy A–S sections");
  assert.match(encyclopediaRender, /knowledgeLibraryMatchesHtml\(\) \|\|/u, "library-only matches retain the shared empty-state path");
  assert.doesNotMatch(filterMarkup, /All categories A–S|item\.letter/, "category controls must not display alphabetical prefixes");
  assert.match(renderer, /taxonomyDomainHtml\(domain, search\)/, "Tree View shares the same domain renderer and canonical model");
  assert.match(renderer, /projectKnowledgeTaxonomy\(/, "Graph View remains projected from the canonical taxonomy DAG");
  assert.match(renderer, /#encyclopediaList.*addEventListener\("toggle"/, "collapsed Encyclopedia branches use canonical lazy hydration");
  assert.match(renderer, /openCanonicalEncyclopediaPath\(record\.section\.id, record\.group\.name\)/, "legacy article/family anchors expand their canonical ancestor path");

  const catalog = buildKnowledgeCatalog([], encyclopediaSections, educationalEntries, {}, unimplementedReferences,
    sharedSupervisedOptionGroups, supervisedOptionMappings);
  const taxonomy = buildKnowledgeTaxonomy(catalog);
  const byId = new Map(taxonomy.nodes.map((node) => [node.id, node]));
  const pathForSection = (sectionId) => {
    const record = catalog.find((item) => item.sectionId === sectionId);
    let node = byId.get(`record:${record.identity}`);
    const path = [];
    while (node) { path.unshift(node.name); node = byId.get(node.primaryParentId || node.parentIds[0]); }
    return path;
  };
  assert.ok(pathForSection("classification").includes("Supervised Learning"));
  assert.ok(pathForSection("regression").includes("Supervised Learning"));
  for (const id of ["clustering", "representation", "anomaly"]) assert.ok(pathForSection(id).includes("Unsupervised Learning"), `${id} is under Unsupervised Learning`);
  for (const id of ["semi", "self", "reinforcement", "paradigms"]) assert.ok(pathForSection(id).includes("Machine Learning"), `${id} remains under Machine Learning`);
  const pathForRecord = (record) => {
    let node = byId.get(`record:${record.identity}`);
    const path = [];
    while (node) { path.unshift(node.name); node = byId.get(node.primaryParentId || node.parentIds[0]); }
    return path;
  };
  for (const name of ["Association rule mining", "Apriori", "FP-Growth", "Eclat"]) {
    const path = pathForRecord(catalog.find((item) => item.name === name));
    assert.ok(path.includes("Unsupervised Learning"), `${name} is under Unsupervised Learning`);
    assert.ok(path.includes("Association Rule Learning"), `${name} is grouped in its scientific family`);
  }
  assert.ok(pathForRecord(catalog.find((item) => item.family === "Learning Strategies")).includes("Learning Strategies"));
});

test("the 50 supervised educational option records remain searchable and expandable", () => {
  const registry = expectedIds.map((id) => ({ id, name: id.replaceAll("_", " "), category: "classification" }));
  const catalog = buildKnowledgeCatalog(registry, encyclopediaSections, educationalEntries);
  const index = buildKnowledgeSearchIndex(catalog);
  for (const article of supervisedEducationalArticles) {
    const record = catalog.find((item) => item.educationalId === article.id);
    assert.ok(record, `missing canonical educational article ${article.id}`);
    assert.ok(article.options.length, `${article.id} has no scientific option record`);
    const html = renderKnowledgeEntryHtml({ canonical_id: record.identity, name: record.name, family_name: record.family,
      support_status: record.support, explanation: record.article.description, source_record: record.sourceEntry || record.article });
    for (const option of article.options) {
      const matches = searchKnowledgeCatalog(index, option.name);
      assert.ok(matches?.has(record.identity), `${article.id} option ${option.name} is missing from the shared search index`);
      assert.ok(html.includes(option.name), `${article.id} option detail ${option.id} is not rendered`);
    }
    assert.equal(record.support, "unsupported", `${article.id} stays educational-only`);
  }
});

test("educational option decomposition distinguishes verified sklearn wrappers from unverified implementations", () => {
  const byId = new Map(supervisedEducationalArticles.map((article) => [article.id, article]));
  const verifiedArticleIds = ["clf_multiclass_reduction", "reg_lars", "reg_pcr", "reg_multioutput"];
  for (const id of verifiedArticleIds) {
    const article = byId.get(id);
    assert.ok(article, `${id} article remains available`);
    assert.ok(article.options.every((option) => /scikit-learn 1\.10\.0/.test(option.implementationVersion) && /verified/i.test(option.implementationVersion) && !/unverified/i.test(option.implementationVersion)), `${id} options need verified versioned implementations`);
  }
  const multilabel = byId.get("clf_multilabel").options.find((option) => option.name === "label powerset");
  assert.match(multilabel.implementationVersion, /package installed.*unverified/i);
  const passiveAggressive = byId.get("clf_passive_aggressive").options[0];
  assert.match(passiveAggressive.implementationVersion, /unavailable in installed scikit-learn 1\.10\.0/i);
  assert.equal(passiveAggressive.supportStatus, "unsupported");
});

test("A–S family records are searchable and render their original details and support state", () => {
  const registry = expectedIds.map((id) => ({ id, name: id, category: "classification" }));
  const catalog = buildKnowledgeCatalog(registry, encyclopediaSections, educationalEntries, {}, unimplementedReferences);
  const sourceEntries = encyclopediaSections.flatMap((section) => section.groups.flatMap((family) => family.entries));
  assert.ok(sourceEntries.length >= 363 + unsupervisedEducationalArticles.length - 1 + paradigmEducationalArticles.length - 14,
    "existing A–S topics remain and all independent paradigm articles are added");
  assert.ok(catalog.every((record) => record.identity));
  assert.equal(new Set(catalog.map((record) => record.identity)).size, catalog.length, "canonical catalog identities must be unique");
  const sourceBackedRecords = catalog.filter((record) => record.sourceEntry);
  const renderedSections = catalogEncyclopediaSections(catalog);
  const renderedEntries = renderedSections.flatMap((section) => section.groups.flatMap((family) => family.entries));
  for (const source of sourceEntries) {
    assert.ok(sourceBackedRecords.some((record) => record.sourceEntry === source), `missing canonical source mapping for ${source.name}`);
    assert.ok(renderedEntries.some((entry) => entry === source || (source.article?.id && entry.article?.id === source.article.id) ||
      (source.runtime_id && entry.runtime_id === source.runtime_id && entry.name === source.name)), `missing stable Encyclopedia article identity for ${source.name}`);
  }
  const taxonomy = catalogTaxonomyEntries(catalog);
  assert.equal(new Set(taxonomy.map((record) => record.identity)).size, taxonomy.length, "taxonomy must place each canonical educational identity once");
  const educationalById = new Map(catalog.filter((record) => record.educationalId).map((record) => [record.educationalId, record]));
  const runtimeById = new Map(catalog.filter((record) => record.runtimeId).map((record) => [record.runtimeId, record]));
  for (const entry of educationalEntries) {
    const target = entry.canonical_article_id ? educationalById.get(entry.canonical_article_id)
      : entry.registry_id ? runtimeById.get(entry.registry_id) : null;
    if (entry.canonical_article_id || entry.registry_id) {
      assert.ok(target?.crossReferences?.includes(entry), `cross-reference for ${entry.name} must resolve to its canonical record`);
    }
  }
  for (const record of taxonomy) {
    const item = { canonical_id: record.identity, name: record.name, official_name: record.name, family_name: record.family,
      source_kind: record.sourceEntry?.kind || record.article?.kind, support_status: record.support,
      source_record: record.sourceEntry || record.article, legacy_sources: [...(record.sourceEntry?.legacySources || []), ...(record.crossReferences || [])] };
    const html = renderKnowledgeEntryHtml(item);
    assert.ok(html.includes(`data-canonical-id="${record.identity}"`), `${record.name} lacks a rendered canonical identity`);
    assert.ok(knowledgeEntrySearchText(item).includes(record.name.toLowerCase()), `${record.name} is not searchable`);
  }
  const c45 = taxonomy.find((record) => record.name === "C4.5" && record.kind === "educational");
  assert.ok(c45);
  assert.equal(c45.family, "Decision trees and rules");
  assert.equal(c45.support, "unsupported");
  assert.equal(c45.crossReferences.length, 1);
  assert.equal(c45.crossReferences[0].canonical_article_id, c45.educationalId);
  assert.ok(c45.sourceEntry.legacySources.some((source) => source.name === "C4.5 and J48"));
  assert.equal(taxonomy.filter((record) => record.name === "C4.5").length, 1);
  assert.ok(matchesSupportFilter({ support_status: c45.support }, "unsupported"));
  assert.equal(matchesSupportFilter({ support_status: c45.support }, "supported"), false);
  const item = {
    canonical_id: c45.identity, name: c45.name, family_name: c45.family, source_kind: c45.sourceEntry.kind,
    support_status: c45.support, explanation: c45.sourceEntry.description, variants: c45.sourceEntry.variants,
    implementation: c45.sourceEntry.implementation, reason: c45.sourceEntry.library_availability,
    references: c45.sourceEntry.references, source_record: c45.sourceEntry,
  };
  const html = renderKnowledgeEntryHtml(item);
  assert.match(html, /data-canonical-id=/);
  assert.match(html, /data-support="unsupported"/);
  assert.match(html, /C4\.5/);
  assert.match(html, /gain ratio/);
  assert.match(html, /J48/);
  assert.match(html, /Preserved original family material/);
  assert.match(html, /confidenceFactor \/ pruning confidence/);
  assert.match(html, /weka\.sourceforge\.io/);
  assert.match(knowledgeEntrySearchText(item), /gain-ratio/);
  assert.match(knowledgeEntrySearchText(item), /decision tree/);
  assert.ok(html.indexOf("data-canonical-id") < html.indexOf("gain ratio"), "rendered canonical row must lead into its expandable source details");
  const section = encyclopediaSections.find((part) => part.id === c45.sectionId);
  const family = section.groups.find((group) => group.name === c45.family);
  assert.match(encyclopediaSearchText(section, family, c45.sourceEntry, c45.crossReferences), /no registered estimator/);
});

test("semi-supervised and self-supervised runtime articles expose their exact limitations", () => {
  const sourceEntries = encyclopediaSections.flatMap((section) => section.groups.flatMap((family) => family.entries));
  const contrastive = sourceEntries.find((entry) => entry.runtime_id === "linear_contrastive");
  const autoencoder = sourceEntries.find((entry) => entry.runtime_id === "linear_autoencoder");
  assert.ok(contrastive && autoencoder);
  assert.match(contrastive.description, /Gaussian-noise views.*randomly paired rows.*squared-hinge distance-margin/);
  assert.match(contrastive.limitations, /temperature.*compatibility name.*not downstream representation quality/);
  assert.match(autoencoder.description, /masks feature values independently.*reconstructs clean numeric input/);
  assert.match(autoencoder.limitations, /pretraining rows.*not held-out reconstruction quality/);
  for (const source of [contrastive, autoencoder]) {
    const html = renderKnowledgeEntryHtml({ canonical_id: `runtime:${source.runtime_id}`, name: source.name,
      family_name: "Self-Supervised Learning", support_status: "supported", explanation: source.description,
      source_record: source });
    assert.ok(html.includes(source.limitations), `${source.name} limitations render in article details`);
  }
});

test("Knowledge Center input events preserve canonical search results across all three views", async () => {
  const registry = expectedIds.map((id) => ({
    id, name: id.replaceAll("_", " "), category: "classification",
    parameter_schema: id === "logistic_regression" ? { solver: { options: ["lbfgs", "newton-cg", "sag", "saga"] } } : {},
  }));
  const articleMap = Object.fromEntries(expectedIds.map((id) => [id, topics[algorithmTopics[id]]]));
  const catalog = buildKnowledgeCatalog(registry, encyclopediaSections, educationalEntries, articleMap, unimplementedReferences, sharedSupervisedOptionGroups, supervisedOptionMappings);
  const index = buildKnowledgeSearchIndex(catalog);
  const input = {
    value: "", listeners: new Map(),
    addEventListener(type, callback) { this.listeners.set(type, callback); },
    removeEventListener(type) { this.listeners.delete(type); },
    dispatch(type) { this.listeners.get(type)?.(); },
  };
  let rendered = "";
  let currentResults = [];
  let selectedStatus = "";
  const render = (query) => {
    const matches = searchKnowledgeCatalog(index, query);
    currentResults = catalog.filter((record) => (!matches || matches.has(record.identity)) && (!selectedStatus || record.support === selectedStatus));
    rendered = currentResults.map((record) => record.kind === "runtime"
      ? `<details id="algorithm-${record.runtimeId}"><summary>${record.name}</summary></details>`
      : renderKnowledgeEntryHtml({ canonical_id: record.identity, name: record.name, official_name: record.name,
        family_name: record.family, source_kind: record.sourceEntry?.kind, support_status: record.support,
        explanation: record.article?.description || record.article?.explanation || "", source_record: record.sourceEntry || record.article,
        legacy_sources: record.crossReferences || [], references: record.article?.references || [] })).join("");
  };
  bindKnowledgeSearch(input, render);
  for (const query of ["Random Forest", "ID3", "C4.5", "Naive Bayes", "LBFGS", "SAGA", "RBF", "XGBoost", "Passive-Aggressive", "Gaussian Process", "PCA", "DBSCAN", "PPO", "scikit-learn"]) {
    input.value = query;
    input.dispatch("input");
    assert.ok(currentResults.length, `no canonical search result for ${query}`);
    assert.ok(rendered, `no rendered result for ${query}`);
    assert.ok(currentResults.every((record) => record.identity && rendered.includes(record.name) || record.kind === "runtime"), `render dropped canonical result for ${query}`);
  }
  const fullText = await buildKnowledgeFullTextIndex(catalog);
  assert.ok(searchKnowledgeCatalog(index, "Laplace", fullText).size, "method names found only in explanations are available in opt-in Full-Text Search");
  input.value = "C4.5";
  input.dispatch("input");
  assert.ok(currentResults.some((record) => record.name === "C4.5" && record.support === "unsupported"));
  assert.match(rendered, /C4\.5/);
  selectedStatus = "supported";
  input.dispatch("input");
  assert.ok(!currentResults.some((record) => record.name === "C4.5"), "support status combines with the current search query");
  selectedStatus = "unsupported";
  input.dispatch("input");
  assert.ok(currentResults.some((record) => record.name === "C4.5"));
  const xgboost = catalog.find((record) => record.name === "XGBoost Classifier");
  selectedStatus = "";
  input.value = "XGBoost";
  input.dispatch("input");
  assert.ok(xgboost && rendered.includes(xgboost.name), "recovered educational content renders from canonical results");
  input.value = "no-such-scientific-method-xyz";
  input.dispatch("input");
  assert.equal(currentResults.length, 0);
  assert.equal(rendered, "");
  input.value = "";
  input.dispatch("input");
  assert.equal(currentResults.length, catalog.length, "clearing restores the full hierarchy");

  const tabs = [
    { dataset: { knowledgeView: "encyclopedia" }, attributes: {}, listeners: new Map(), addEventListener(type, cb) { this.listeners.set(type, cb); }, setAttribute(name, value) { this.attributes[name] = value; } },
    { dataset: { knowledgeView: "taxonomy" }, attributes: {}, listeners: new Map(), addEventListener(type, cb) { this.listeners.set(type, cb); }, setAttribute(name, value) { this.attributes[name] = value; } },
    { dataset: { knowledgeView: "graph" }, attributes: {}, listeners: new Map(), addEventListener(type, cb) { this.listeners.set(type, cb); }, setAttribute(name, value) { this.attributes[name] = value; } },
  ];
  const encyclopediaPanel = { hidden: false };
  const taxonomyPanel = { hidden: true };
  const graphPanel = { hidden: true };
  let tabRenderCount = 0;
  bindKnowledgeViewTabs(tabs, { encyclopedia: [encyclopediaPanel], taxonomy: taxonomyPanel, graph: graphPanel }, () => { tabRenderCount += 1; render(input.value); });
  input.value = "C4.5";
  tabs[1].listeners.get("click")();
  assert.equal(taxonomyPanel.hidden, false);
  assert.equal(encyclopediaPanel.hidden, true);
  assert.equal(tabs[1].attributes["aria-selected"], "true");
  assert.ok(rendered.includes("C4.5"), "view switch preserves and reapplies the active query");
  tabs[2].listeners.get("click")();
  assert.equal(graphPanel.hidden, false);
  assert.equal(tabs[2].attributes["aria-selected"], "true");
  assert.ok(rendered.includes("C4.5"), "Graph View receives the same active query");
  tabs[0].listeners.get("click")();
  assert.equal(encyclopediaPanel.hidden, false);
  assert.equal(taxonomyPanel.hidden, true);
  assert.equal(tabRenderCount, 3);

  const page = await readFile(new URL("../static/js/knowledge-center-page.mjs", import.meta.url), "utf8");
  assert.match(page, /bindKnowledgeSearch\(\$\("#knowledgeSearch"\), renderAndLoadDetails, 180\)/);
  assert.match(page, /matchesCatalogSearch\(canonicalSearchRecords\.get\(item\.canonical_id\)\)/);
  assert.match(page, /matchesCatalogSearch\(runtimeSearchRecords\.get\(item\.id\)\)/);
  assert.match(page, /if \(activeKnowledgeView === "taxonomy" \|\| activeKnowledgeView === "encyclopedia"\)/);
  assert.match(page, /if \(activeKnowledgeView === "encyclopedia"\) renderEncyclopedia\(search\)/);
});

test("real Knowledge Center template binds search before discovery and exposes safe highlighted results", async () => {
  const [template, page] = await Promise.all([
    readFile(new URL("../static/knowledge-center.html", import.meta.url), "utf8"),
    readFile(new URL("../static/js/knowledge-center-page.mjs", import.meta.url), "utf8"),
  ]);
  const searchId = template.match(/<input id="(knowledgeSearch)" type="search"/);
  assert.equal(searchId?.[1], "knowledgeSearch");
  assert.match(template, /id="knowledgeSearchStatus"[^>]*role="status"[^>]*aria-live="polite"/);
  assert.match(template, /data-knowledge-view="encyclopedia"/);
  assert.match(template, /data-knowledge-view="taxonomy"/);
  assert.match(template, /data-knowledge-view="graph"/);
  assert.match(template, /role="group" aria-label="Interactive scientific taxonomy graph"/);
  const initializeBody = page.slice(page.indexOf("async function initialize()"));
  assert.ok(initializeBody.indexOf("bindControls();") < initializeBody.indexOf("void fetchAlgorithms()"), "production controls must bind before the background discovery request starts");
  assert.match(page, /if \(!knowledgeSearchIndex\.size\) await ensureEncyclopedia\(\)/);
  assert.match(page, /const startupQuery = \$\("#knowledgeSearch"\)\.value\.trim\(\)/);
  assert.match(page, /if \(activeSearchMode === "full-text" && \$\("#knowledgeSearch"\)\.value\.trim\(\)\)/);
  assert.equal((page.match(/buildKnowledgeSearchIndex\(canonicalCatalog, libraries\.libraryEntries\)/g) || []).length, 1, "the shared search index is constructed once with canonical library metadata");
  assert.match(page, /updateSearchStatus\(search, taxonomyCount\)/);
  assert.match(page, /updateSearchStatus\(search, identities\.size\)/);
  assert.doesNotMatch(page, /if \(search\) for \(const card of document\.querySelectorAll/, "search must not auto-open full algorithm articles");
  assert.match(page, /function hydrateEncyclopediaBranch/);
  assert.match(page, /function hydrateTaxonomyBranch/);
  assert.match(page, /if \(activeKnowledgeView === "graph"\) renderTaxonomyGraph\(search\)/);
  assert.match(page, /graphSvg\.addEventListener\("click"/);
  assert.match(page, /graphSvg\.addEventListener\("keydown"/);
  assert.match(page, /graphSvg\.addEventListener\("wheel"/);
  assert.match(page, /graphSvg\.addEventListener\("pointermove"/);
  assert.match(page, /\$\("#graphFit"\)\.addEventListener\("click", fitTaxonomyGraph\)/);
  assert.match(page, /if \(activeKnowledgeView !== "taxonomy"\) \$\("#taxonomyTab"\)\?\.click\(\)/, "graph article links switch into the canonical article view");
  assert.match(page, /hydrateTaxonomyBranch\(element\)/, "deep links progressively open every canonical ancestor before the article");
  assert.match(page, /data-taxonomy-domain/);
  assert.match(page, /const childHtml = search \? category\.families\.map\(\(family\) => taxonomyFamilyHtml\(family, view\)\)/);
  const encyclopediaRender = page.slice(page.indexOf("function renderEncyclopedia("), page.indexOf("function hydrateEncyclopediaBranch("));
  assert.doesNotMatch(encyclopediaRender, /encyclopediaEntryHtml\(/, "initial and filtered encyclopedia output must not eagerly build article bodies");
  assert.match(page, /template\.innerHTML = renderKnowledgeEntryHtml\(\{ \.\.\.item, search_query: currentSearchQuery \}\)/);
  assert.match(page, /body\.innerHTML = articleBodyHtml\(item\)/);
  assert.match(page, /restoreKnowledgeExpansion\(preSearchExpansionSnapshot\)/);
  assert.match(page, /No encyclopedia records match these filters/);

  const input = { value: "", listeners: new Map(), addEventListener(type, callback) { this.listeners.set(type, callback); } };
  let renderedQuery = null;
  bindKnowledgeSearch(input, (query) => { renderedQuery = query; });
  input.value = "LBFGS";
  input.listeners.get("input")();
  assert.equal(renderedQuery, "LBFGS", "the real template search control's production binder forwards the current query");

  const highlighted = highlightKnowledgeText("SAGA solver <img src=x onerror=alert(1)>", "SAGA");
  assert.match(highlighted, /<mark class="knowledge-search-match">SAGA<\/mark>/);
  assert.match(highlightKnowledgeText("Methods: A*, C4.5, K-Means, t-SNE, and L-BFGS.", "C4.5"), /<mark class="knowledge-search-match">C4\.5<\/mark>/, "scientific punctuation remains part of the highlighted token");
  assert.match(highlighted, /&lt;img src=x onerror=alert\(1\)&gt;/);
  assert.doesNotMatch(highlighted, /<img\b/i);
  const article = renderKnowledgeEntryHtml({
    canonical_id: "option:logistic-regression-saga", name: "SAGA", official_name: "SAGA solver",
    support_status: "unsupported", search_query: "SAGA", source_record: { aliases: ["saga"], description: "A solver option" },
  });
  assert.match(article, /<mark class="knowledge-search-match">SAGA<\/mark>/);
  assert.match(article, /data-support="unsupported"/);
  const optionArticle = renderKnowledgeEntryHtml({
    canonical_id: "article:logistic-regression", name: "Logistic Regression", search_query: "LBFGS",
    source_record: { article: { definition: "Linear classifier", options: [{
      name: "LBFGS", category: "Solver", operation: "Limited-memory optimization", compatibility: "Dense or sparse inputs",
      availability: "scikit-learn", nativeDefault: "lbfgs", mlbenchDefault: "lbfgs", cost: "Iterative", supportStatus: "supported",
      reference: "https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html",
    }] } },
  });
  assert.match(optionArticle, /<mark class="knowledge-search-match">LBFGS<\/mark>/, "scientific options in expanded production article content are highlighted");
});

test("search index stays bounded, distinguishes family-only matches, and debounces to the latest query", async () => {
  const catalog = [
    { identity: "runtime:ppo", kind: "runtime", runtimeId: "ppo", name: "PPO", family: "Policy Optimization", sectionId: "reinforcement", paradigm: "reinforcement", task: "reinforcement", support: "supported", registry: { id: "ppo", name: "PPO" }, familyContext: { purpose: "Policy methods" } },
    { identity: "runtime:utility", kind: "runtime", runtimeId: "support_ratio", name: "Support Ratio", family: "Utility", sectionId: "reinforcement", paradigm: "reinforcement", task: "reinforcement", support: "supported", registry: { id: "support_ratio", name: "Support Ratio" }, familyContext: { purpose: "A utility method" } },
  ];
  const index = buildKnowledgeSearchIndex(catalog);
  const ppo = searchKnowledgeCatalog(index, "PPO");
  assert.deepEqual([...ppo], ["runtime:ppo"], "token-prefix search must not treat the `ppo` inside `supported` as a hit");
  assert.equal(ppo.familyMatches.size, 0);
  const family = searchKnowledgeCatalog(index, "Policy Optimization");
  assert.equal(family.size, 0, "a family query should not return its complete descendant inventory");
  assert.equal(family.familyMatches.size, 1);
  assert.equal(family.familyMatches.values().next().value.displayName, "Policy Optimization");
  const domain = searchKnowledgeCatalog(index, "reinforcement");
  assert.equal(domain.size, 0, "domain matches should retain the domain branch without exposing unrelated leaf records");
  assert.equal(domain.domainMatches.size, 1);
  assert.ok(index.postings.size < 100, "the index stores distinct tokens instead of duplicated full-family/article JSON strings");

  const input = { value: "", handler: null, addEventListener(_type, handler) { this.handler = handler; }, removeEventListener() {} };
  const rendered = [];
  const unbind = bindKnowledgeSearch(input, (value) => rendered.push(value), 30);
  for (const value of ["Random Forest", "LBFGS", "RBF"]) { input.value = value; input.handler(); }
  await new Promise((resolve) => setTimeout(resolve, 45));
  unbind();
  assert.deepEqual(rendered, ["RBF"], "only the latest debounced query should render");
});

test("Quick Search indexes discovery fields but excludes long article explanations", async () => {
  const catalog = [
    { identity: "runtime:forest", kind: "runtime", runtimeId: "random_forest", name: "Random Forest", family: "Ensemble Methods", paradigm: "supervised", task: "classification", support: "supported", implementations: ["scikit-learn"], variants: [], optionGroups: [{ category: "Criteria", parameter: "criterion", values: [{ value: "gini" }, { value: "entropy" }] }], registry: { id: "random_forest", name: "Random Forest Classifier", aliases: ["RF"], variant_name: "C4.5 mode", parameter_schema: { solver: { options: ["L-BFGS", "SAGA"] } } }, articleContent: { definition: "quasarneedlephrase occurs only in a long scientific explanation." } },
    { identity: "education:astar", kind: "educational", runtimeId: null, name: "A* Search", family: "Heuristic Search", paradigm: "other", task: "search", support: "unsupported", sourceEntry: { name: "A* Search", aliases: ["astar"], kind: "algorithm", description: "The path cost combines g(n) and h(n)." }, articleContent: null },
    { identity: "education:c45", kind: "educational", name: "C4.5", family: "Decision Trees", task: "classification", support: "unsupported", sourceEntry: { name: "C4.5", kind: "algorithm" } },
    { identity: "runtime:utility", kind: "runtime", runtimeId: "supported_ratio", name: "Supported Ratio", family: "Utility", support: "supported", registry: { id: "supported_ratio", name: "Supported Ratio" } },
  ];
  const quick = buildKnowledgeSearchIndex(catalog);
  assert.deepEqual([...searchKnowledgeCatalog(quick, "quasarneedlephrase")], [], "long article prose is outside Quick Search");
  assert.ok(searchKnowledgeCatalog(quick, "Random Forest").has("runtime:forest"));
  assert.ok(searchKnowledgeCatalog(quick, "SAGA").has("runtime:forest"), "native option values are Quick Search fields");
  assert.ok(searchKnowledgeCatalog(quick, "scikit-learn").has("runtime:forest"), "library names are indexed");
  assert.deepEqual([...searchKnowledgeCatalog(quick, "A*")], ["education:astar"]);
  assert.ok(searchKnowledgeCatalog(quick, "C4.5").has("education:c45"), "punctuated scientific names are normalized deterministically");
  assert.deepEqual([...searchKnowledgeCatalog(quick, "PPO")], []);

  let yields = 0;
  const firstBuild = buildKnowledgeFullTextIndex(catalog, { chunkSize: 1, yieldTask: async () => { yields += 1; } });
  const concurrentBuild = buildKnowledgeFullTextIndex(catalog, { chunkSize: 1, yieldTask: async () => { yields += 1; } });
  assert.equal(firstBuild, concurrentBuild, "concurrent requests share the per-catalog build promise");
  const fullText = await firstBuild;
  assert.equal(yields, catalog.length - 1, "large catalogs yield between bounded batches");
  assert.deepEqual([...searchKnowledgeCatalog(quick, "quasarneedlephrase", fullText)], ["runtime:forest"]);
  assert.deepEqual([...searchKnowledgeCatalog(quick, "forest quasarneedlephrase", fullText)], ["runtime:forest"], "full-text matching includes Quick Search terms and article text in one query");
  const excerpt = knowledgeSearchExcerpt(fullText, "runtime:forest", "quasarneedlephrase");
  assert.ok(excerpt?.text.includes("quasarneedlephrase"));
  assert.equal(excerpt?.section, "Definition");
  assert.notEqual(buildKnowledgeFullTextIndex([...catalog]), firstBuild, "a new canonical catalog revision gets a new cached index");
});

test("Full-Text page mode is opt-in, preserves the query, and renders safe excerpts in both views", async () => {
  const template = await readFile(new URL("../static/knowledge-center.html", import.meta.url), "utf8");
  const page = await readFile(new URL("../static/js/knowledge-center-page.mjs", import.meta.url), "utf8");
  assert.match(template, /id="knowledgeSearchMode"[^>]*>[\s\S]*?<option value="quick">Quick Search<\/option><option value="full-text">Full-Text Search<\/option>/);
  assert.match(template, /id="knowledgeSearchDescription"/);
  assert.match(page, /let activeSearchMode = "quick"/);
  assert.match(page, /knowledgeFullTextIndexPromise \|\|= buildKnowledgeFullTextIndex\(canonicalCatalog\)/, "the optional content index is requested only by nonempty full-text search handling");
  assert.match(page, /activeSearchMode === "full-text" && query/);
  assert.match(page, /requestVersion !== searchRequestVersion \|\| activeSearchMode !== "full-text"/, "late construction cannot replace a newer Quick Search result");
  assert.match(page, /searchResultIds\?\.excerpts/);
  assert.match(page, /knowledge-search-excerpt/);
  assert.match(page, /articleText = \(value\) => highlightKnowledgeText\(value, currentSearchQuery\)/);
  assert.match(page, /if \(activeKnowledgeView === "taxonomy"\)[\s\S]*if \(activeKnowledgeView === "encyclopedia"\) renderEncyclopedia\(search\)/);
  assert.match(page, /updateSearchModeHelp\(\)/);
  assert.match(page, /bindKnowledgeViewTabs[\s\S]*renderAndLoadDetails/);
  assert.match(page.slice(page.indexOf("async function initialize()")), /if \(activeSearchMode === "full-text" && \$\("#knowledgeSearch"\)\.value\.trim\(\)\) \{\s*knowledgeFullTextIndexPromise \|\|= buildKnowledgeFullTextIndex\(canonicalCatalog\)/, "startup only builds Full-Text when the user selected it and already has a query");
  assert.match(page, /const initializationSearchVersion = searchRequestVersion/);
  assert.match(page, /if \(initializationSearchVersion === searchRequestVersion\) renderAlgorithms\(\)/, "startup cannot overwrite a more recent mode or query event");

  const catalog = [{ identity: "education:unsafe", kind: "educational", name: "Unsafe Example", support: "unsupported", sourceEntry: { name: "Unsafe Example", description: "An <img src=x onerror=alert(1)> explanation contains nebulaquery." } }];
  const quick = buildKnowledgeSearchIndex(catalog);
  const full = await buildKnowledgeFullTextIndex(catalog);
  const result = searchKnowledgeCatalog(quick, "nebulaquery", full);
  assert.equal(result.size, 1, "one identity is counted even if multiple fields could match");
  const excerpt = knowledgeSearchExcerpt(full, "education:unsafe", "nebulaquery");
  const safeExcerpt = highlightKnowledgeText(excerpt.text, "nebulaquery");
  assert.doesNotMatch(safeExcerpt, /<img/i);
  assert.match(safeExcerpt, /&lt;img/);
  assert.match(safeExcerpt, /<mark class="knowledge-search-match">nebulaquery<\/mark>/);
});

test("unsupervised educational articles resolve once in the shared catalog, both views, and local search", () => {
  const ids = unsupervisedEducationalArticles.map((record) => record.id);
  assert.equal(new Set(ids).size, ids.length, "educational article IDs remain unique");
  assert.ok(ids.every((id) => id.startsWith("cluster_") || id.startsWith("reduce_") || id.startsWith("anomaly_")));
  const optionRecords = unsupervisedEducationalArticles.flatMap((record) => record.options);
  const optionIds = optionRecords.map((item) => item.id);
  assert.equal(new Set(optionIds).size, 52, "shared option explanations are reused across applicable scientific identities");
  for (const id of new Set(optionIds)) {
    const shared = optionRecords.filter((item) => item.id === id);
    assert.ok(shared.every((item) => item.operation === shared[0].operation && item.compatibility === shared[0].compatibility), `${id} must not fork its shared scientific explanation`);
  }
  assert.ok(optionIds.length >= 25, "applicable scientific choices remain individually discoverable");
  for (const record of unsupervisedEducationalArticles) {
    assert.ok(record.name && record.family && record.definition && record.formulation && record.training);
    assert.ok(record.assumptions && record.strengths && record.limitations && record.complexity && record.preprocessing && record.evaluation);
    assert.equal(record.support_status, "unsupported");
    assert.ok(record.references.length > 0, `${record.id} has a scientific reference`);
    assert.ok(record.implementations.every((item) => /no executable|educational-only/i.test(item)));
    for (const option of record.options) {
      assert.ok(option.category && option.operation && option.compatibility && option.nativeDefault && option.cost && option.reference);
      assert.equal(option.supportStatus, "unsupported");
      assert.match(option.implementationVersion, /unverified/);
    }
  }

  const catalog = buildKnowledgeCatalog([], encyclopediaSections, [], {}, []);
  const index = buildKnowledgeSearchIndex(catalog);
  const taxonomy = catalogTaxonomyEntries(catalog);
  const renderedSections = catalogEncyclopediaSections(catalog);
  for (const source of unsupervisedEducationalArticles) {
    const matches = catalog.filter((item) => item.educationalId === source.id);
    assert.equal(matches.length, 1, `${source.id} has one canonical educational identity`);
    const record = matches[0];
    assert.equal(record.kind, "educational");
    assert.equal(record.runtimeId, null, `${source.id} stays outside runtime execution`);
    assert.equal(record.support, "unsupported");
    assert.equal(taxonomy.filter((item) => item.identity === record.identity).length, 1, `${source.id} is in taxonomy`);
    const visible = renderedSections.flatMap((section) => section.groups.flatMap((family) => family.entries))
      .filter((entry) => entry.article?.id === source.id);
    assert.equal(visible.length, 1, `${source.id} is in encyclopedia hierarchy`);
    assert.equal(visible[0].name, source.name);
    assert.equal(visible[0].article, source);
    const detailHtml = renderKnowledgeEntryHtml({ canonical_id: record.identity, name: record.name, official_name: record.name, article: source,
      source_kind: record.sourceEntry.kind, support_status: record.support, source_record: record.sourceEntry,
      explanation: record.sourceEntry.description, references: record.sourceEntry.references });
    assert.ok(searchKnowledgeCatalog(index, source.name.toLowerCase()).has(record.identity), `${source.id} is searchable`);
    for (const option of source.options) {
      assert.ok(searchKnowledgeCatalog(index, option.name.toLowerCase()).has(record.identity), `${option.name} is searchable under ${source.id}`);
      assert.ok(detailHtml.includes(option.name) && detailHtml.includes(option.operation.replaceAll("'", "&#39;")), `${option.name} expands in the shared educational article renderer`);
    }
  }
  const louvainRecord = catalog.find((item) => item.educationalId === "cluster_louvain");
  const leidenRecord = catalog.find((item) => item.educationalId === "cluster_leiden");
  assert.ok(louvainRecord.sourceEntry.legacySources.some((item) => item.name === "Louvain and Leiden"), "legacy grouped wording is retained within the migrated article");
  for (const record of [louvainRecord, leidenRecord]) assert.ok(record.sourceEntry.legacyArticleIds.includes("cluster_louvain_leiden"), "the previous combined identity resolves to each separated article");
  assert.equal(catalog.filter((item) => item.name === "Louvain and Leiden").length, 0, "migrated family wording is not separately duplicated");
  assert.deepEqual(unsupervisedEducationalArticles.filter((item) => item.legacyArticleIds.includes("anomaly_cof_loci_loop")).map((item) => item.name), [
    "Connectivity-Based Outlier Factor (COF)", "LOCI", "Local Outlier Probability (LoOP)",
  ]);
  assert.deepEqual(unsupervisedEducationalArticles.filter((item) => item.legacyArticleIds.includes("anomaly_deep_sad_dagmm")).map((item) => item.name), ["Deep SAD", "Deep Autoencoding Gaussian Mixture Model (DAGMM)"]);
  assert.deepEqual(unsupervisedEducationalArticles.filter((item) => item.legacyArticleIds.includes("cluster_subspace_biclustering")).map((item) => item.kind), ["method family", "method family"]);
  const requiredRecovered = ["cluster_k_medoids", "cluster_k_medians", "cluster_spherical_kmeans", "cluster_soft_kmeans", "cluster_dirichlet_process_mixture", "cluster_rock", "reduce_randomized_svd", "reduce_spectral_embedding", "reduce_mds", "reduce_neighborhood_components_analysis", "anomaly_zscore", "anomaly_iqr", "anomaly_mahalanobis", "anomaly_knn", "anomaly_pca", "anomaly_gmm", "anomaly_feature_bagging", "anomaly_suod", "anomaly_autoencoder"];
  for (const id of requiredRecovered) {
    const record = catalog.find((item) => item.educationalId === id);
    assert.ok(record, `${id} must have a stable canonical identity`);
    assert.equal(record.runtimeId, null, `${id} remains educational-only`);
    assert.ok(taxonomy.some((item) => item.identity === record.identity), `${id} appears in Taxonomy`);
    assert.ok(renderedSections.some((section) => section.groups.some((family) => family.entries.some((entry) => entry.article?.id === id))), `${id} appears in Encyclopedia`);
    assert.ok(searchKnowledgeCatalog(index, record.name.split(" ")[0].toLowerCase()).has(record.identity), `${id} can be found through local search`);
  }
  const louvainFamily = renderedSections.flatMap((section) => section.groups).find((family) => family.name === "Graph community detection");
  assert.deepEqual(louvainFamily.entries.filter((entry) => ["cluster_louvain", "cluster_leiden"].includes(entry.article?.id)).map((entry) => entry.article.id), ["cluster_louvain", "cluster_leiden"]);
  assert.equal(catalog.filter((item) => unsupervisedEducationalArticles.some((source) => source.id === item.educationalId)).length, ids.length);
});

test("source family methods, educational algorithms, and options remain distinct and reachable", () => {
  const registry = expectedIds.map((id) => ({ id, name: id, category: "classification" }));
  const catalog = buildKnowledgeCatalog(registry, encyclopediaSections, educationalEntries);
  const taxonomy = catalogTaxonomyEntries(catalog);
  const ridgeFamily = taxonomy.find((record) => record.name === "RidgeClassifier and RidgeClassifierCV");
  const xgboost = taxonomy.find((record) => record.name === "XGBoost Classifier");
  const callableKernel = taxonomy.find((record) => record.name === "Callable SVC kernel");
  assert.equal(ridgeFamily.kind, "topic");
  assert.equal(ridgeFamily.support, "supported");
  assert.equal(xgboost.kind, "educational");
  assert.equal(xgboost.support, "unsupported");
  assert.equal(callableKernel.kind, "option");
  assert.equal(callableKernel.support, "unsupported");
  assert.notEqual(xgboost.identity, callableKernel.identity);
  assert.equal(taxonomy.filter((record) => record.name === "C4.5").length, 1, "explicit article identity prevents duplicate family cards");
  assert.ok(catalog.find((record) => record.educationalId === "clf_c45")?.crossReferences?.some((entry) => entry.name === "C4.5"));
  for (const record of [ridgeFamily, xgboost, callableKernel]) {
    assert.ok(record.sourceEntry, `${record.name} needs its original content source`);
    const html = renderKnowledgeEntryHtml({ canonical_id: record.identity, name: record.name, support_status: record.support,
      source_kind: record.sourceEntry.kind, source_record: record.sourceEntry });
    assert.ok(html.includes(record.name), `${record.name} must be present in rendered HTML`);
  }
  assert.match(renderKnowledgeEntryHtml({ canonical_id: callableKernel.identity, name: callableKernel.name,
    support_status: callableKernel.support, source_kind: callableKernel.sourceEntry.kind, source_record: callableKernel.sourceEntry }), /data-source-kind="option"/);
});

test("shared supervised options resolve under explicit algorithm parents with native and MLBench defaults separated", () => {
  const catalog = buildKnowledgeCatalog([
    { id: "logistic_regression", name: "Logistic Regression", category: "classification", parameter_schema: { solver: { options: ["lbfgs", "saga"] } }, parameters: { solver: "lbfgs" }, implementation_metadata: { library: "scikit-learn", native_constructor_defaults: { solver: "auto" } } },
    { id: "svm", name: "SVC", category: "classification", parameter_schema: { kernel: { options: ["linear", "rbf"] } }, parameters: { kernel: "rbf" }, implementation_metadata: { library: "scikit-learn", native_constructor_defaults: { kernel: "rbf" } } },
  ], [], [], {}, [], sharedSupervisedOptionGroups, supervisedOptionMappings);
  const logistic = catalog.find((record) => record.runtimeId === "logistic_regression");
  const solvers = logistic.optionGroups.find((group) => group.id === "logistic-solvers");
  assert.equal(solvers.category, "Solvers");
  assert.equal(solvers.nativeDefault, "auto");
  assert.equal(solvers.effectiveDefault, "lbfgs");
  assert.equal(solvers.values.find((item) => item.value === "lbfgs").supportStatus, "supported");
  assert.equal(solvers.values.find((item) => item.value === "sag").supportStatus, "unsupported");
  assert.equal(catalog.find((record) => record.runtimeId === "svm").optionGroups[0].category, "Kernels");
  assert.equal(sharedSupervisedOptionGroups.every((group) => /^https:\/\/scikit-learn\.org\/1\.10\//.test(group.reference)), true);
  assert.equal(new Set(sharedSupervisedOptionGroups.map((group) => group.id)).size, sharedSupervisedOptionGroups.length);
});

test("option mapping against live discovery preserves registry IDs and derives per-value support", () => {
  const python = process.platform === "win32" ? ".venv/Scripts/python.exe" : ".venv/bin/python";
  const inspectNative = "import importlib,inspect,json; from core.discovery import discover; d=discover(refresh=True); n={};\nfor a in d['algorithms']:\n m=a.get('implementation_metadata') or {};\n if a['id']=='polynomial_reg':\n  from sklearn.preprocessing import PolynomialFeatures; from sklearn.linear_model import LinearRegression; n[a['id']]=list(inspect.signature(PolynomialFeatures).parameters)+list(inspect.signature(LinearRegression).parameters)\n elif m.get('implementation')=='native' and m.get('module') and m.get('class'):\n  try: n[a['id']]=list(inspect.signature(getattr(importlib.import_module(m['module']),m['class'].split(' (')[0])).parameters)\n  except (ImportError,AttributeError,TypeError,ValueError): n[a['id']]=[]\nd['native_constructor_parameters']=n; print(json.dumps(d) )";
  const result = spawnSync(python, ["-c", inspectNative], { encoding: "utf8", cwd: process.cwd(), maxBuffer: 4 * 1024 * 1024 });
  assert.equal(result.status, 0, result.stderr);
  const discovery = JSON.parse(result.stdout);
  const runtime = discovery.algorithms.filter((item) => !item.compatibility_alias_of && item.availability !== "unavailable" && item.status !== "invalid");
  const articleMap = Object.fromEntries(Object.entries(algorithmTopics).map(([id, key]) => [id, topics[key]]));
  const catalog = buildKnowledgeCatalog(runtime, encyclopediaSections, educationalEntries, articleMap, unimplementedReferences, sharedSupervisedOptionGroups, supervisedOptionMappings);
  const mapped = catalog.filter((item) => item.kind === "runtime" && item.optionGroups.length);
  const qdaOptions = mapped.find((item) => item.runtimeId === "qda").optionGroups;
  const nuSvrOptions = mapped.find((item) => item.runtimeId === "nu_svr").optionGroups;
  assert.ok(qdaOptions.some((group) => group.parameter === "shrinkage"), "QDA exposes shrinkage with its eigen solver");
  assert.ok(qdaOptions.some((group) => group.parameter === "reg_param"), "QDA covariance regularization remains under QDA");
  assert.ok(nuSvrOptions.some((group) => group.parameter === "kernel"), "NuSVR kernel options remain under NuSVR");
  assert.ok(nuSvrOptions.some((group) => group.parameter === "C"), "NuSVR regularization strength remains under NuSVR");
  for (const id of supervisedOptionIds) assert.ok(supervisedOptionMappings[id]?.length, `${id} needs an explicit scientific option relationship`);
  assert.equal(new Set(supervisedOptionIds.filter((id) => supervisedOptionMappings[id]?.length)).size, 43);
  assert.equal(mapped.filter((item) => supervisedOptionIds.includes(item.runtimeId)).length, 43);
  for (const id of supervisedOptionIds) {
    const item = catalog.find((record) => record.runtimeId === id);
    const represented = new Set(item.optionGroups.flatMap((group) => [group.parameter, group.nativeParameter || group.parameter]));
    for (const parameter of Object.keys(item.registry.parameter_schema || {})) assert.ok(represented.has(parameter), `${id}.${parameter} is absent from canonical option records`);
    if (supervisedOptionIds.includes(item.runtimeId) && item.registry.implementation_metadata?.implementation === "native") {
      for (const parameter of discovery.native_constructor_parameters[id] || []) assert.ok(represented.has(parameter), `${id}.${parameter} native constructor option is not documented`);
    }
  }
  for (const item of mapped) for (const group of item.optionGroups) {
    const exposed = Object.hasOwn(item.registry.parameter_schema || {}, group.parameter);
    const nativeParameter = group.nativeParameter || group.parameter;
    const nativeNames = discovery.native_constructor_parameters[item.runtimeId] || [];
    assert.ok(exposed || nativeNames.includes(nativeParameter), `${item.runtimeId}.${group.parameter} must map to an exposed MLBench parameter or installed native signature`);
    if (supervisedOptionIds.includes(item.runtimeId) && item.registry.implementation_metadata?.implementation === "native" && !group.id.startsWith("registry-option:")) assert.ok(nativeNames.includes(nativeParameter), `${item.runtimeId}.${nativeParameter} must exist in its installed constructor`);
    if (supervisedOptionIds.includes(item.runtimeId) && item.registry.implementation_metadata?.implementation === "native" && group.nativeOnly) assert.ok(nativeNames.includes(nativeParameter), `${item.runtimeId}.${nativeParameter} native-only option must exist in its installed constructor`);
    const defaults = item.registry.implementation_metadata?.native_constructor_defaults || {};
    if (Object.hasOwn(defaults, nativeParameter)) assert.deepEqual(group.nativeDefault, defaults[nativeParameter], `${item.runtimeId}.${nativeParameter} native default must match installed constructor metadata`);
    const effective = item.registry.parameters?.[group.parameter] ?? item.registry.default_parameters?.[group.parameter];
    if (effective !== undefined) assert.deepEqual(group.effectiveDefault, effective, `${item.runtimeId}.${group.parameter} effective MLBench default must match discovery`);
  }
  const supervisedMapped = mapped.filter((item) => supervisedOptionIds.includes(item.runtimeId));
  const supervisedGroups = supervisedMapped.flatMap((item) => item.optionGroups.map((group) => ({ item, group })));
  const nativeOnlyGroups = supervisedGroups.filter(({ group }) => group.nativeOnly);
  const optionIndex = buildKnowledgeSearchIndex(catalog);
  const values = supervisedGroups.flatMap(({ group }) => group.values);
  const verifiedNativeMappings = supervisedGroups.filter(({ item, group }) => item.registry.implementation_metadata?.implementation === "native" &&
    (discovery.native_constructor_parameters[item.runtimeId] || []).includes(group.nativeParameter || group.parameter)).length;
  assert.equal(sharedSupervisedOptionGroups.length, 125);
  assert.equal(supervisedGroups.length, 366);
  assert.equal(supervisedMapped.reduce((sum, item) => sum + Object.keys(item.registry.parameter_schema || {}).length, 0), 289);
  assert.equal(supervisedMapped.reduce((sum, item) => sum + (discovery.native_constructor_parameters[item.runtimeId]?.length || 0), 0), 353);
  assert.equal(verifiedNativeMappings, 355);
  assert.equal(nativeOnlyGroups.length, 72);
  for (const { item, group } of nativeOnlyGroups) {
    assert.ok(group.nativeConstraints.length, `${item.runtimeId}.${group.parameter} needs installed native accepted constraints`);
    assert.equal(group.nativeConstraintStatus, "verified_installed_sklearn_validators");
    assert.notEqual(group.nativeDefault, "Constructor default not present in discovery metadata", `${item.runtimeId}.${group.parameter} needs a verified native default`);
    assert.match(group.reference, /^https:\/\/scikit-learn\.org\/1\.10\//, `${item.runtimeId}.${group.parameter} needs version-matched official reference`);
    assert.equal(group.supportStatus, "unsupported", `${item.runtimeId}.${group.parameter} remains educational-only`);
    assert.ok(group.nativeConstraints.every((constraint) => !/object at 0x/i.test(constraint)), `${item.runtimeId}.${group.parameter} must not expose unstable validator reprs`);
    assert.ok(searchKnowledgeCatalog(optionIndex, group.parameter)?.has(item.identity), `${item.runtimeId}.${group.parameter} must be found by canonical local search`);
  }
  assert.equal(values.length, 626);
  assert.equal(values.filter((item) => item.supportStatus === "supported").length, 460);
  assert.equal(values.filter((item) => item.supportStatus === "unsupported").length, 166);
  assert.equal(discovery.algorithms.length, 139);
  assert.equal(runtime.length, 114);
  assert.equal(mapped.filter((item) => item.paradigm === "supervised").length, 70);
  const unsupervisedParents = new Set(runtime.filter((item) => ["clustering", "dimensionality_reduction", "anomaly_detection"].includes(item.category)).map((item) => item.id));
  const unsupervisedMapped = mapped.filter((item) => item.paradigm === "unsupervised");
  assert.equal(unsupervisedMapped.length, 32);
  for (const item of unsupervisedMapped) {
    const represented = new Set(item.optionGroups.flatMap((group) => [group.parameter, group.nativeParameter || group.parameter]));
    for (const parameter of Object.keys(item.registry.parameter_schema || {})) assert.ok(represented.has(parameter), `${item.runtimeId}.${parameter} must remain mapped from live discovery`);
    if (item.registry.implementation_metadata?.implementation === "native") {
      for (const parameter of discovery.native_constructor_parameters[item.runtimeId] || []) assert.ok(represented.has(parameter), `${item.runtimeId}.${parameter} must remain discoverable from its native constructor`);
    }
  }
  const unsupervisedGroups = sharedSupervisedOptionGroups.filter((group) => group.parentIds.some((id) => unsupervisedParents.has(id)));
  assert.equal(unsupervisedGroups.length, 39);
  for (const group of unsupervisedGroups) {
    assert.ok(group.reference.startsWith("https://scikit-learn.org/1.10/"), `${group.id} has version-matched official documentation`);
    assert.equal(group.version, "1.10.0");
    for (const id of group.parentIds.filter((parent) => unsupervisedParents.has(parent))) {
      const record = catalog.find((item) => item.runtimeId === id);
      const resolved = record.optionGroups.find((candidate) => candidate.id === group.id);
      assert.ok(resolved, `${id} resolves ${group.id} in canonical details`);
      const native = discovery.algorithms.find((candidate) => candidate.id === id);
      assert.ok((discovery.native_constructor_parameters[id] || []).includes(group.nativeParameter || group.parameter) || Object.hasOwn(native.parameter_schema || {}, group.parameter), `${id}.${group.parameter} exists in installed mapping or runtime schema`);
      const defaults = record.registry.implementation_metadata?.native_constructor_defaults || {};
      const nativeParameter = group.nativeParameter || group.parameter;
      if (Object.hasOwn(defaults, nativeParameter)) assert.deepEqual(resolved.nativeDefault, defaults[nativeParameter], `${id}.${nativeParameter} native default comes from installed metadata`);
      const effective = record.registry.parameters?.[group.parameter] ?? record.registry.default_parameters?.[group.parameter];
      if (effective !== undefined) assert.deepEqual(resolved.effectiveDefault, effective, `${id}.${group.parameter} MLBench default remains distinct and discovery-derived`);
    }
  }
  assert.ok(sharedSupervisedOptionGroups.length > 12);
  assert.equal(values.filter((item) => item.supportStatus === "supported").length + values.filter((item) => item.supportStatus === "unsupported").length, values.length);
  const expectedAvailableIds = discovery.algorithms.filter((item) => item.availability !== "unavailable" && !item.compatibility_alias_of).map((item) => item.id);
  assert.deepEqual(runtime.map((item) => item.id).sort(), expectedAvailableIds.sort());
});

test("Knowledge Center keeps responsive algorithm cards and redirects legacy resource anchors", async () => {
  const page = await readFile(new URL("../static/knowledge-center.html", import.meta.url), "utf8");
  const styles = await readFile(new URL("../static/css/knowledge-center.css", import.meta.url), "utf8");
  const renderer = await readFile(new URL("../static/js/knowledge-center-page.mjs", import.meta.url), "utf8");
  assert.doesNotMatch(page, /data-expand-guide|visualGuideDialog|upload-and-roles\.svg/);
  assert.match(page, /href="\/interactive-demonstrations\.html"/);
  assert.match(renderer, /buildKnowledgeTaxonomy/);
  assert.match(renderer, /projectKnowledgeTaxonomy/);
  assert.match(renderer, /legacyResourceDestinations/);
  assert.match(renderer, /encyclopedia-family-optimization-search-bayesian-optimization-and-automl/);
  assert.match(styles, /grid-template-columns:repeat\(2,minmax\(0,1fr\)\)/);
  assert.match(styles, /@media\(max-width:800px\)/);
  assert.match(styles, /@media\(max-width:520px\)/);
  assert.match(renderer, /knowledgeCatalogIsFresh/);
  assert.match(renderer, /knowledgeCatalogNeedsNativeDefaultRefresh/);
  assert.match(renderer, /not treated as native constructor defaults/);
  assert.match(renderer, /fetchAlgorithms\(\)/);
  assert.doesNotMatch(renderer, /XMLHttpRequest/);
});
