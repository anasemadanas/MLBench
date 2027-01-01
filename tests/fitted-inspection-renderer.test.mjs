import assert from "node:assert/strict";
import test from "node:test";
import { renderFittedInspectionHtml } from "../static/js/utils/fitted-inspection-renderer.mjs";

test("Gaussian process inspector displays initial and optimized kernel summaries and bounded fitted hyperparameter chart", () => {
  const html = renderFittedInspectionHtml({ inspection: {
    algorithm_name: "Gaussian Process Classifier", estimator_class: "sklearn.GaussianProcessClassifier", total_features: 2,
    class_order: ["no", "yes"], feature_names: ["age", "income"], inspection: { gaussian_process: {
      kind: "classification", n_training_rows: 80, n_features: 2, n_targets: null, class_labels: ["no", "yes"], class_count: null,
      multi_class_strategy: "one_vs_rest", log_marginal_likelihood: -3.25,
      configured_kernel: { class_name: "RBF", structure: "RBF(length_scale=1)", hyperparameters: { length_scale: 1 } },
      fitted_kernels: [{ model_index: 0, class_labels: ["no"], n_training_rows: 80, log_marginal_likelihood: -3.25,
        optimized_kernel: { class_name: "RBF", structure: "RBF(length_scale=2.5)", theta: [0.916], hyperparameters: { length_scale: 2.5 } } }],
      uncertainty_visualization: "Unavailable without additional prediction; not computed during inspection.",
      kernel_matrix_visualization: "Unavailable because no bounded fitted kernel matrix was retained; not computed during inspection.",
    } },
  } });
  assert.match(html, /Initial kernel/);
  assert.match(html, /Optimized kernel model 1/);
  assert.match(html, /RBF\(length_scale=2\.5\)/);
  assert.match(html, /Fitted kernel hyperparameters/);
  assert.match(html, /log marginal likelihood/i);
  assert.match(html, /no bounded fitted kernel matrix/);
  assert.doesNotMatch(html, /predict_proba|kernel matrix values/);
});

test("GaussianNB means and variances render labeled heatmaps with exact-value tooltips", () => {
  const html = renderFittedInspectionHtml({ inspection: {
    algorithm_name: "Gaussian Naive Bayes", estimator_class: "sklearn.naive_bayes.GaussianNB",
    class_order: ["declined", "approved"], feature_names: ["age_years", "income_k"], total_features: 2,
    inspection: { theta: [[1, 2], [4, 5]], var: [[.25, .5], [1, 2]], class_prior: [.5, .5] },
  } });
  assert.match(html, /fitted means by class and feature/);
  assert.match(html, /fitted variances by class and feature/);
  assert.match(html, /age_years/);
  assert.match(html, /declined/);
  assert.match(html, /approved · age_years · 4/);
  assert.match(html, /Fitted class priors/);
  assert.match(html, /fill="#fff"/);
});

test("categorical NB, centroid and neighbor summaries remain structured and escape labels", () => {
  const html = renderFittedInspectionHtml({ inspection: {
    algorithm_name: "Inspection <sample>", class_order: ["A", "B"], feature_names: ["feature & one"], total_features: 1,
    inspection: { categorical_conditionals: [{ feature: "color", class_order: ["A", "B"], categories: ["red", "blue"], probabilities: [[.75, .25], [.2, .8]] }],
      centroids: [[0], [1]], neighbor_index: { fitted_sample_count: 40, effective_metric: "euclidean", fit_method: "kd_tree" } },
  } });
  assert.match(html, /Inspection &lt;sample&gt;/);
  assert.match(html, /P\(category \| class\)/);
  assert.match(html, /feature &amp; one/);
  assert.match(html, /Nearest Centroid fitted class centroids/);
  assert.match(html, /fitted sample count/);
});

test("voting and stacking inspection uses the existing bounded fitted architecture renderer", () => {
  const html = renderFittedInspectionHtml({ inspection: { algorithm_name: "Voting Classifier", total_features: 2,
    inspection: { ensemble_architecture: { estimator_class: "VotingClassifier", task: "classification", kind: "voting",
      aggregation: "hard majority vote", components: [{ name: "tree", class_name: "DecisionTreeClassifier", fitted: true }],
      truncated: false, estimator_count_total: 1 } },
  } });
  assert.match(html, /Fitted ensemble architecture/);
  assert.match(html, /ensemble-architecture/);
  assert.match(html, /hard majority vote/);
});
