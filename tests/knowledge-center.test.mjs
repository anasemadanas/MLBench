import assert from "node:assert/strict";
import test from "node:test";
import { readFile, access } from "node:fs/promises";
import { spawnSync } from "node:child_process";
import {
  KNOWLEDGE_VERSION, algorithmTopics, classificationArticleTopics, classificationSymbolDefinitions, classificationWorkedExamples, regressionArticleTopics, clusteringArticleTopics, dimensionalityReductionArticleTopics, anomalyDetectionArticleTopics, semiSupervisedArticleTopics, algorithmDifficulty, topics, guideTopics,
  demoDefinitions, datasetTutorials, selectableAlgorithms, validateKnowledgeCoverage, parameterExplanation,
  nativeEstimatorReference, formatKnowledgeValue, parameterDefaultDisclosure, knowledgeCatalogNeedsNativeDefaultRefresh, parameterOptionRecords, duplicateTopicIds, knowledgeCatalogIsFresh,
  groupKnowledgeCatalog, algorithmSupportStatus, parameterOptionStatus, parameterOptionDescription, unimplementedReferences,
  renderKnowledgeEntryHtml, knowledgeEntrySearchText,
  educationalEntries, knowledgeCoverageCounts, categoryCoverage, matchesSupportFilter, knowledgeSupportStatuses,
} from "../static/js/knowledge-content.mjs";
import { bindKnowledgeSearch, bindKnowledgeViewTabs, buildKnowledgeCatalog, buildKnowledgeSearchIndex, catalogEncyclopediaSections, catalogTaxonomyEntries, knowledgeCatalogCounts, searchKnowledgeCatalog } from "../static/js/knowledge-catalog.mjs";
import { sharedSupervisedOptionGroups, supervisedOptionMappings } from "../static/js/supervised-options.mjs";
import { encyclopediaSections, encyclopediaCounts, learningPaths, comparisonGuides, matchesEncyclopediaType, encyclopediaSearchText } from "../static/js/knowledge-encyclopedia.mjs";
import { supervisedEducationalArticles } from "../static/js/supervised-encyclopedia.mjs";
import { libraryEntries } from "../static/js/knowledge-libraries.mjs";

const expectedIds = `q_learning sarsa linear_contrastive linear_autoencoder label_propagation label_spreading self_training adaboost_clf bagging_clf bernoulli_nb categorical_id3 categorical_naive_bayes categorical_nb complement_nb decision_tree_clf dummy_clf extra_tree_clf extra_trees_clf gaussian_process_clf gradient_boosting_clf hist_gradient_boosting_clf knn lda linear_svc logistic_regression mlp_clf multinomial_nb naive_bayes nearest_centroid nu_svc perceptron qda radius_neighbors_clf random_forest_clf sgd_clf stacking_clf svm voting_clf adaboost_reg bagging_reg bayesian_ridge decision_tree_reg dummy_reg elastic_net extra_tree_reg extra_trees_reg gamma_reg gaussian_process_reg gradient_boosting_reg hist_gradient_boosting_reg huber_reg knn_reg lasso linear_regression linear_svr mlp_reg nu_svr poisson_reg polynomial_reg quantile_reg radius_neighbors_reg random_forest_reg ransac_reg ridge_regression sgd_reg stacking_reg svr theil_sen_reg tweedie_reg voting_reg isolation_forest local_outlier_factor one_class_svm agglomerative bayesian_gaussian_mixture birch bisecting_kmeans dbscan gaussian_mixture hdbscan kmeans mean_shift minibatch_kmeans optics spectral_clustering fast_ica incremental_pca kernel_pca nmf pca truncated_svd tsne affinity_propagation ard_regression dictionary_learning elliptic_envelope factor_analysis gaussian_random_projection isomap isotonic_reg locally_linear_embedding minibatch_dictionary_learning orthogonal_matching_pursuit orthogonal_matching_pursuit_cv pls_regression ridge_classifier ridge_classifier_cv sgd_one_class_svm sparse_random_projection`.split(" ");

test("the structured topic map covers every stable selectable algorithm exactly once", () => {
  assert.equal(KNOWLEDGE_VERSION, 5);
  assert.equal(expectedIds.length, 109);
  assert.equal(new Set(Object.keys(algorithmTopics)).size, 109);
  assert.deepEqual([...Object.keys(algorithmTopics)].sort(), [...expectedIds].sort());
  const result = validateKnowledgeCoverage(expectedIds.map((id) => ({ id })));
  assert.deepEqual(result, { ok: true, total: 109, missing: [], unknown: [], duplicates: [] });
  assert.deepEqual(duplicateTopicIds, []);
  assert.equal(Object.keys(algorithmDifficulty).length, 109);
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
  assert.equal(independentIds.length, 16);
  assert.equal(sharedIds.length, 93);
  assert.equal(Object.keys(counts).length, 41);
  assert.equal(Object.values(counts).filter((count) => count > 1).length, 25);
  const classificationIds = [
    "naive_bayes", "multinomial_nb", "bernoulli_nb", "complement_nb", "categorical_nb", "categorical_naive_bayes", "categorical_id3", "sgd_clf",
    "decision_tree_clf", "dummy_clf", "knn", "logistic_regression", "lda", "qda", "linear_svc", "nu_svc", "svm", "perceptron", "ridge_classifier", "ridge_classifier_cv", "gaussian_process_clf", "mlp_clf", "random_forest_clf", "extra_tree_clf", "extra_trees_clf", "bagging_clf", "adaboost_clf", "gradient_boosting_clf", "hist_gradient_boosting_clf", "voting_clf", "stacking_clf", "radius_neighbors_clf", "nearest_centroid",
  ];
  assert.equal(Object.keys(classificationArticleTopics).length, 33);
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
  assert.equal(independent.length, 109);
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

test("all 37 regression IDs resolve to independent mathematical articles and usage guides", () => {
  const expectedRegressionIds = [
    "linear_regression", "decision_tree_reg", "dummy_reg", "knn_reg", "radius_neighbors_reg", "ridge_regression", "lasso", "elastic_net", "bayesian_ridge", "ard_regression", "pls_regression", "isotonic_reg", "orthogonal_matching_pursuit", "orthogonal_matching_pursuit_cv", "huber_reg", "sgd_reg", "linear_svr", "nu_svr", "svr", "ransac_reg", "theil_sen_reg", "quantile_reg", "gamma_reg", "poisson_reg", "tweedie_reg", "polynomial_reg", "gaussian_process_reg", "mlp_reg", "random_forest_reg", "extra_tree_reg", "extra_trees_reg", "bagging_reg", "adaboost_reg", "gradient_boosting_reg", "hist_gradient_boosting_reg", "voting_reg", "stacking_reg",
  ];
  assert.equal(Object.keys(regressionArticleTopics).length, 37);
  assert.deepEqual(Object.keys(regressionArticleTopics).sort(), expectedRegressionIds.sort());
  assert.equal(new Set(Object.values(regressionArticleTopics)).size, 37);
  for (const [id, key] of Object.entries(regressionArticleTopics)) {
    const article = topics[key];
    assert.ok(article, `${id} must resolve to its own article`);
    assert.ok(article.math.length > 40 && article.symbols?.length > 35, `${id} needs formula and symbol definitions`);
    assert.ok(article.workflow.length === 3 && article.workedExample?.length > 50, `${id} needs algorithm-specific use and worked example`);
    assert.ok(article.references.some((url) => /^https:\/\//.test(url)), `${id} needs a scientific/API reference`);
  }
});

test("all 13 clustering IDs resolve to distinct scientific articles with formulas, examples, and assignment contracts", () => {
  const expected = ["kmeans", "minibatch_kmeans", "bisecting_kmeans", "dbscan", "hdbscan", "optics", "mean_shift", "agglomerative", "birch", "gaussian_mixture", "bayesian_gaussian_mixture", "spectral_clustering", "affinity_propagation"];
  assert.equal(Object.keys(clusteringArticleTopics).length, 13);
  assert.deepEqual(Object.keys(clusteringArticleTopics).sort(), expected.sort());
  assert.equal(new Set(Object.values(clusteringArticleTopics)).size, 13);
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

test("all 14 dimensionality-reduction IDs resolve to independent scientific articles and usage guides", () => {
  const expected = ["pca", "kernel_pca", "incremental_pca", "factor_analysis", "dictionary_learning", "minibatch_dictionary_learning", "tsne", "isomap", "locally_linear_embedding", "truncated_svd", "gaussian_random_projection", "sparse_random_projection", "fast_ica", "nmf"];
  assert.equal(Object.keys(dimensionalityReductionArticleTopics).length, 14);
  assert.deepEqual(Object.keys(dimensionalityReductionArticleTopics).sort(), expected.sort());
  assert.equal(new Set(Object.values(dimensionalityReductionArticleTopics)).size, 14);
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

test("all five anomaly detectors have independent score-aware scientific articles", () => {
  const expected = ["isolation_forest", "elliptic_envelope", "local_outlier_factor", "one_class_svm", "sgd_one_class_svm"];
  assert.equal(Object.keys(anomalyDetectionArticleTopics).length, 5);
  assert.deepEqual(Object.keys(anomalyDetectionArticleTopics).sort(), expected.sort());
  assert.equal(new Set(Object.values(anomalyDetectionArticleTopics)).size, 5);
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

test("Phase 16 encyclopedia covers A–S with structured family content, learning paths, comparisons, and library references", () => {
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
  assert.equal(libraryEntries.length, 63);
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

test("Phase 16.6-A adds independent educational-only supervised articles inside their scientific families", () => {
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
  assert.equal(optionRecords.length, 50);
  assert.equal(sourceReferences.size, 65);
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

test("Phase 16 encyclopedia UI has local category/library/type filters and responsive learning aids", async () => {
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
  assert.match(renderer, /parameter-options/);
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

test("library directory includes the requested domains and explicitly separates runtime, integration, and maintenance status", () => {
  const names = new Set(libraryEntries.map((item) => item.name));
  for (const name of ["scikit-learn", "NumPy", "SciPy", "pandas", "Orange", "Weka", "mlpack", "statsmodels", "pyGAM", "XGBoost", "LightGBM", "CatBoost", "imbalanced-learn", "PyOD", "scikit-fuzzy", "hdbscan", "umap-learn", "PaCMAP", "TriMap", "River", "pomegranate", "mlxtend", "PyTorch", "TensorFlow", "Keras", "JAX", "Gymnasium", "Stable-Baselines3", "RLlib", "sktime", "Darts", "Prophet", "StatsForecast", "Optuna", "Hyperopt", "Ray Tune", "auto-sklearn", "FLAML", "AutoGluon", "SHAP", "LIME", "Captum", "NLTK", "spaCy", "Hugging Face Transformers", "OpenCV", "torchvision", "NetworkX", "PyTorch Geometric", "DGL", "Spark MLlib", "Dask-ML", "Flower", "TensorFlow Federated", "lifelines", "scikit-survival", "Surprise", "implicit", "RecBole", "DoWhy", "EconML"]) assert.ok(names.has(name), `Missing library directory entry: ${name}`);
  for (const item of libraryEntries) {
    assert.ok(item.integration_status.length > 8, `${item.name} should describe integration status`);
    assert.ok(item.version && item.maintenance);
    for (const link of [item.homepage, item.documentation, item.source, item.api_reference].filter(Boolean)) assert.match(link, /^https:\/\//, `${item.name} links must be HTTPS`);
  }
  assert.equal(libraryEntries.length, 63);
  assert.equal(libraryEntries.filter((item) => item.api_reference).length, 62);
  assert.ok(libraryEntries.find((item) => item.name === "Hyperopt").api_reference === null, "Do not invent a separate Hyperopt API reference");
  assert.match(libraryEntries.find((item) => item.name === "River").api_reference, /riverml\.xyz\/latest/);
  assert.match(libraryEntries.find((item) => item.name === "pomegranate").api_reference, /pomegranate\.readthedocs\.io/);
  assert.match(libraryEntries.find((item) => item.name === "LIME").api_reference, /lime-ml\.readthedocs\.io/);
});

test("discovery filtering omits aliases/unavailable records and preserves registry metadata", () => {
  const catalog = [
    { id: "knn", name: "KNN", availability: "available", parameters: { n_neighbors: 5 }, parameter_schema: { n_neighbors: { type: "integer", minimum: 1 } } },
    { id: "knn_alias", name: "KNN alias", compatibility_alias_of: "knn" },
    { id: "planned", name: "Planned", availability: "unavailable", implementation_status: "unimplemented" },
  ];
  assert.deepEqual(selectableAlgorithms(catalog).map((item) => item.id), ["knn"]);
  assert.deepEqual(validateKnowledgeCoverage(catalog), { ok: false, total: 1, missing: [], unknown: expectedIds.filter((id) => id !== "knn").sort(), duplicates: [] });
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
  assert.equal(demoDefinitions.length, 19);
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
  assert.doesNotMatch(renderer, /knowledge-demos\.mjs|knowledge-libraries\.mjs|datasetTutorials/);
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
  assert.deepEqual(validateKnowledgeCoverage(catalog), { ok: true, total: 109, missing: [], unknown: [], duplicates: [] });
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
  assert.equal(runtime.algorithms.length, 110);
  assert.equal(available.length, 109);
  assert.equal(runtime.diagnostics.length, 0);
  assert.deepEqual(aliases.map(({ id, compatibility_alias_of }) => [id, compatibility_alias_of]), [["decision_tree_id3", "decision_tree_clf"]]);
  assert.deepEqual(validateKnowledgeCoverage(available), { ok: true, total: 109, missing: [], unknown: [], duplicates: [] });
  const decisionTree = available.find((item) => item.id === "decision_tree_clf");
  assert.equal(decisionTree.implementation_metadata.native_defaults_status, "verified");
  assert.equal(decisionTree.implementation_metadata.native_constructor_defaults.max_depth, null);
  assert.equal(decisionTree.parameters.max_depth, 0);
  const categoryCounts = Object.fromEntries(categoryCoverage(available).map(({ key, selectable, documented, educationalUnsupported }) => [key, { selectable, documented, educationalUnsupported }]));
  assert.deepEqual(Object.fromEntries(Object.entries(categoryCounts).map(([key, value]) => [key, value.selectable])), {
    classification: 33, regression: 37, clustering: 13, dimensionality_reduction: 14,
    anomaly_detection: 5, semi_supervised: 3, self_supervised: 2, reinforcement: 2,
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
  assert.equal(regressors.reduce((sum, item) => sum + Object.keys(item.parameter_schema || {}).length, 0), 301);
  assert.equal(regressors.reduce((sum, item) => sum + Object.values(item.parameter_schema || {}).reduce((n, schema) => n + (schema.options?.length || 0), 0), 0), 169);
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
  assert.equal(clusterers.reduce((sum, item) => sum + Object.keys(item.parameter_schema || {}).length, 0), 79);
  assert.equal(clusterers.reduce((sum, item) => sum + Object.values(item.parameter_schema || {}).reduce((n, schema) => n + (schema.options?.length || 0), 0), 0), 84);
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
  assert.equal(reducers.reduce((sum, item) => sum + Object.keys(item.parameter_schema || {}).length, 0), 114);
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
  assert.equal(anomalyDetectors.reduce((sum, item) => sum + Object.keys(item.parameter_schema || {}).length, 0), 35);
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
    ok: false, total: 2, missing: [], unknown: expectedIds.filter((id) => id !== "knn").sort(), duplicates: ["knn"],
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
  const counts = knowledgeCoverageCounts(110, runtime);
  assert.deepEqual(counts, {
    registered: 110, selectable: 109, documentedSelectable: 109,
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
  assert.match(renderer, /catalogTaxonomyEntries\(canonicalCatalog\)/);
  assert.match(renderer, /knowledgeCatalogCounts\(canonicalCatalog/);
  assert.match(renderer, /buildKnowledgeCatalog\(state.catalog, allSections, educationalEntries, runtimeArticles, unimplementedReferences, sharedSupervisedOptionGroups, supervisedOptionMappings\)/);
  assert.match(renderer, /catalogEncyclopediaSections\(canonicalCatalog\)/);
  assert.match(renderer, /catalogEncyclopediaSections\(canonicalCatalog\)/);
  assert.match(renderer, /groupKnowledgeCatalog\(filteredCanonical/);
  assert.match(content, /renderKnowledgeEntryHtml/);
  assert.match(content, /renderLegacyKnowledgeSources/);
  assert.match(renderer, /renderKnowledgeEntryHtml\(item\)/);
  assert.match(renderer, /renderLegacyKnowledgeSources\(preservedSources\)/);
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

test("all knowledge sources enter the canonical catalog and the A–S renderer derives from it", () => {
  const registry = expectedIds.map((id) => ({ id, name: id, category: "classification" }));
  const catalog = buildKnowledgeCatalog(registry, encyclopediaSections, educationalEntries, {}, unimplementedReferences);
  const stableIds = new Set(catalog.map((record) => record.identity));
  for (const entry of educationalEntries) {
    if (entry.registry_id) assert.ok(catalog.find((record) => record.runtimeId === entry.registry_id)?.crossReferences?.includes(entry));
    else if (entry.canonical_article_id) assert.ok(catalog.find((record) => record.educationalId === entry.canonical_article_id)?.crossReferences?.includes(entry));
    else assert.ok(catalog.some((record) => record.sourceEntry === entry));
  }
  for (const reference of unimplementedReferences) assert.ok(catalog.some((record) => record.sourceEntry?.name === reference.title), `legacy reference missing: ${reference.title}`);
  for (const item of educationalEntries.filter((entry) => entry.kind === "algorithm" && !entry.registry_id && !entry.canonical_article_id)) {
    assert.ok(catalog.some((record) => record.sourceEntry === item && record.kind === "educational"), `unsupported educational record missing: ${item.name}`);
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
  assert.equal(taxonomyAlgorithms.filter((record) => record.kind === "topic").length, 144);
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

test("A–S family records are searchable and render their original details and support state", () => {
  const registry = expectedIds.map((id) => ({ id, name: id, category: "classification" }));
  const catalog = buildKnowledgeCatalog(registry, encyclopediaSections, educationalEntries, {}, unimplementedReferences);
  const sourceEntries = encyclopediaSections.flatMap((section) => section.groups.flatMap((family) => family.entries));
  assert.equal(sourceEntries.length, 363);
  assert.ok(catalog.every((record) => record.identity));
  const sourceBackedRecords = catalog.filter((record) => record.sourceEntry);
  const renderedSections = catalogEncyclopediaSections(catalog);
  const renderedEntries = renderedSections.flatMap((section) => section.groups.flatMap((family) => family.entries));
  for (const source of sourceEntries) {
    assert.ok(sourceBackedRecords.some((record) => record.sourceEntry === source), `missing canonical source mapping for ${source.name}`);
    assert.ok(renderedEntries.includes(source), `missing Encyclopedia rendering path for ${source.name}`);
  }
  const taxonomy = catalogTaxonomyEntries(catalog);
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

test("Knowledge Center input events search canonical records and render matching hierarchy in both views", async () => {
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
  for (const query of ["Random Forest", "ID3", "C4.5", "Naive Bayes", "Laplace", "LBFGS", "SAGA", "RBF", "XGBoost", "Passive-Aggressive", "Gaussian Process", "PCA", "DBSCAN", "PPO", "scikit-learn"]) {
    input.value = query;
    input.dispatch("input");
    assert.ok(currentResults.length, `no canonical search result for ${query}`);
    assert.ok(rendered, `no rendered result for ${query}`);
    assert.ok(currentResults.every((record) => record.identity && rendered.includes(record.name) || record.kind === "runtime"), `render dropped canonical result for ${query}`);
  }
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
  ];
  const encyclopediaPanel = { hidden: false };
  const taxonomyPanel = { hidden: true };
  let tabRenderCount = 0;
  bindKnowledgeViewTabs(tabs, { encyclopedia: [encyclopediaPanel], taxonomy: taxonomyPanel }, () => { tabRenderCount += 1; render(input.value); });
  input.value = "C4.5";
  tabs[1].listeners.get("click")();
  assert.equal(taxonomyPanel.hidden, false);
  assert.equal(encyclopediaPanel.hidden, true);
  assert.equal(tabs[1].attributes["aria-selected"], "true");
  assert.ok(rendered.includes("C4.5"), "view switch preserves and reapplies the active query");
  tabs[0].listeners.get("click")();
  assert.equal(encyclopediaPanel.hidden, false);
  assert.equal(taxonomyPanel.hidden, true);
  assert.equal(tabRenderCount, 2);

  const page = await readFile(new URL("../static/js/knowledge-center-page.mjs", import.meta.url), "utf8");
  assert.match(page, /bindKnowledgeSearch\(\$\("#knowledgeSearch"\), renderAndLoadDetails\)/);
  assert.match(page, /matchesCatalogSearch\(canonicalSearchRecords\.get\(item\.canonical_id\)\)/);
  assert.match(page, /matchesCatalogSearch\(encyclopediaSearchRecord\(part, entry\)\)/);
  assert.match(page, /if \(activeKnowledgeView === "taxonomy"\)/);
  assert.match(page, /if \(activeKnowledgeView === "encyclopedia"\) renderEncyclopedia\(search\)/);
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
  const result = spawnSync(python, ["-c", "import json; from core.discovery import discover; print(json.dumps(discover(refresh=True)))"], { encoding: "utf8", cwd: process.cwd(), maxBuffer: 4 * 1024 * 1024 });
  assert.equal(result.status, 0, result.stderr);
  const discovery = JSON.parse(result.stdout);
  const runtime = discovery.algorithms.filter((item) => !item.compatibility_alias_of && item.availability !== "unavailable" && item.status !== "invalid");
  const articleMap = Object.fromEntries(Object.entries(algorithmTopics).map(([id, key]) => [id, topics[key]]));
  const catalog = buildKnowledgeCatalog(runtime, encyclopediaSections, educationalEntries, articleMap, unimplementedReferences, sharedSupervisedOptionGroups, supervisedOptionMappings);
  const mapped = catalog.filter((item) => item.kind === "runtime" && item.optionGroups.length);
  for (const item of mapped) for (const group of item.optionGroups) {
    assert.ok(Object.hasOwn(item.registry.parameter_schema || {}, group.parameter), `${item.runtimeId}.${group.parameter} must be exposed in discovery schema`);
    assert.ok(Object.hasOwn(item.registry.implementation_metadata?.native_constructor_defaults || {}, group.parameter), `${item.runtimeId}.${group.parameter} must map to a verified native constructor parameter`);
  }
  const values = mapped.flatMap((item) => item.optionGroups.flatMap((group) => group.values));
  assert.equal(discovery.algorithms.length, 110);
  assert.equal(runtime.length, 109);
  assert.equal(mapped.length, 27);
  assert.equal(values.length, 107);
  assert.equal(values.filter((item) => item.supportStatus === "supported").length, 92);
  assert.equal(values.filter((item) => item.supportStatus === "unsupported").length, 15);
  assert.deepEqual(runtime.map((item) => item.id).sort(), expectedIds.slice().sort());
});

test("Knowledge Center keeps responsive algorithm cards and redirects legacy resource anchors", async () => {
  const page = await readFile(new URL("../static/knowledge-center.html", import.meta.url), "utf8");
  const styles = await readFile(new URL("../static/css/knowledge-center.css", import.meta.url), "utf8");
  const renderer = await readFile(new URL("../static/js/knowledge-center-page.mjs", import.meta.url), "utf8");
  assert.doesNotMatch(page, /data-expand-guide|visualGuideDialog|upload-and-roles\.svg/);
  assert.match(page, /href="\/interactive-demonstrations\.html"/);
  assert.match(renderer, /groupKnowledgeCatalog/);
  assert.match(renderer, /legacyResourceDestinations/);
  assert.match(styles, /grid-template-columns:repeat\(2,minmax\(0,1fr\)\)/);
  assert.match(styles, /@media\(max-width:800px\)/);
  assert.match(styles, /@media\(max-width:520px\)/);
  assert.match(renderer, /knowledgeCatalogIsFresh/);
  assert.match(renderer, /knowledgeCatalogNeedsNativeDefaultRefresh/);
  assert.match(renderer, /not treated as native constructor defaults/);
  assert.match(renderer, /fetchAlgorithms\(\)/);
  assert.doesNotMatch(renderer, /XMLHttpRequest/);
});
