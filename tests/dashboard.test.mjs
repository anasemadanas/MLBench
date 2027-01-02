import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import {
  DASHBOARD_LIMITS, DASHBOARD_CURRENT_KEY, createDashboardRecord, dashboardCompatibility,
  DASHBOARD_CURRENT_ERROR_KEY, DASHBOARD_SELECTED_KEY, dashboardLeaderboard, dashboardMetricValue, readCurrentDashboardResults, storeCurrentDashboardResult,
  openDashboardInNewTab, consumeDashboardTransfer,
} from "../static/js/utils/dashboard-data.mjs";
import { chartConfig, dashboardChartDefinitions, normalizeEmbeddingAxes, renderChartCard, svgForChart } from "../static/js/utils/dashboard-charts.mjs";
import { addMetricDefinitions, formatMetricValue, metricDefinition, metricDefinitionsForModels, metricExportLabel, metricLabel } from "../static/js/utils/formatters.js";

class MemoryStorage {
  #data = new Map();
  getItem(key) { return this.#data.get(key) ?? null; }
  setItem(key, value) { this.#data.set(key, String(value)); }
  removeItem(key) { this.#data.delete(key); }
}

function result(models, overrides = {}) {
  return { models, runtime_versions: { sklearn: "test" }, ...overrides };
}

test("current dashboard snapshot is bounded, finite, and isolated by paradigm", () => {
  const storage = new MemoryStorage();
  const big = Array.from({ length: 900 }, (_, index) => index);
  const saved = storeCurrentDashboardResult(result([{ algorithm_id: "model_a", algorithm_name: "Model A", status: "success", metrics: { accuracy: 0.8, bad: Number.NaN }, details: { actual: big, predicted: big, visualization_points: big.map((value) => [value, value + 1]), tree_artifact: "too large" }, training_time: 0.2 }]), { paradigm: "supervised", dataset: { rows: 900, columns: 4 } }, storage);
  assert.equal(saved.stored, true);
  const records = readCurrentDashboardResults(storage);
  assert.equal(records.length, 1);
  assert.equal(records[0].result.models[0].predictions.rows.length, DASHBOARD_LIMITS.maxChartPointsPerModel);
  assert.equal(records[0].result.models[0].visualization_points.length, DASHBOARD_LIMITS.maxChartPointsPerModel);
  assert.equal(records[0].result.models[0].metrics.bad, null);
  assert.equal(JSON.stringify(records).includes("tree_artifact"), false);
  storeCurrentDashboardResult(result([{ algorithm_id: "cluster", status: "success", metrics: { silhouette_score: 0.5 } }]), { paradigm: "unsupervised" }, storage);
  assert.equal(readCurrentDashboardResults(storage).length, 2);
  assert.equal(storage.getItem(DASHBOARD_CURRENT_KEY).length < DASHBOARD_LIMITS.maxSessionBytes, true);
});

test("dashboard opens a secure independent tab and transfers a bounded snapshot once without putting data in the URL", () => {
  const sourceSession = new MemoryStorage(); const targetSession = new MemoryStorage(); const local = new MemoryStorage();
  const snapshot = JSON.stringify({ supervised: { source: "current", result: { models: [{ algorithm_id: "safe" }] } } });
  sourceSession.setItem(DASHBOARD_CURRENT_KEY, snapshot);
  let opened;
  const openedOk = openDashboardInNewTab({
    session: sourceSession, local,
    windowRef: { open: (...args) => { opened = args; return null; } },
    selectedIds: ["experiment-1"],
  });
  assert.equal(openedOk, true);
  assert.equal(opened[1], "_blank");
  assert.equal(opened[2], "noopener,noreferrer");
  assert.match(opened[0], /^\/dashboard\.html\?transfer=[a-f0-9]{36}$/);
  assert.equal(opened[0].includes("experiment-1"), false);
  const token = new URL(`http://localhost${opened[0]}`).searchParams.get("transfer");
  assert.equal(consumeDashboardTransfer(token, { session: targetSession, local }), true);
  assert.equal(targetSession.getItem(DASHBOARD_CURRENT_KEY), snapshot);
  assert.deepEqual(JSON.parse(targetSession.getItem(DASHBOARD_SELECTED_KEY)), ["experiment-1"]);
  assert.equal(local.getItem(`mlbench.dashboard.transfer.v1.${token}`), null);
  assert.equal(consumeDashboardTransfer(token, { session: targetSession, local }), false);
});

test("dashboard retains effective parameters, readable explanations, predictions, and inspection IDs", () => {
  const record = createDashboardRecord(result([{
    algorithm_id: "random_forest_clf", algorithm_name: "Random Forest Classifier", status: "success",
    algorithm_configuration: { parameters: { n_estimators: 12 } },
    explainability: { native_importance: { available: true, features: [{ feature: "signal", mean_importance: 0.8 }] } },
    details: { actual: [1, 0], predicted: [1, 1] }, inspection_available: true,
  }], { run_id: "retained-run" }), {
    paradigm: "supervised", config: { evaluation_method: "holdout" }, dataset: { name: "fixture.csv" },
  });
  const model = record.result.models[0];
  assert.equal(record.run_id, "retained-run");
  assert.deepEqual(model.effective_parameters, { n_estimators: 12 });
  assert.equal(model.predictions.rows.length, 2);
  assert.equal(model.feature_importance[0].method, "native feature importance");
  assert.equal(model.inspection_available, true);
});

test("oversized current snapshot reports a safe fallback and leaves prior dashboard data intact", () => {
  const storage = new MemoryStorage();
  storeCurrentDashboardResult(result([{ algorithm_id: "keep", status: "success", metrics: { accuracy: 0.8 } }]), { paradigm: "supervised" }, storage);
  const original = storage.getItem(DASHBOARD_CURRENT_KEY);
  const largeMetrics = Object.fromEntries(Array.from({ length: 100 }, (_, index) => [`field_${index}`, "x".repeat(500)]));
  const oversized = storeCurrentDashboardResult(result(Array.from({ length: 200 }, (_, index) => ({ algorithm_id: `model_${index}`, status: "success", metrics: largeMetrics }))), { paradigm: "unsupervised" }, storage);
  assert.equal(oversized.stored, false);
  assert.match(storage.getItem(DASHBOARD_CURRENT_ERROR_KEY), /4 MiB/);
  assert.equal(storage.getItem(DASHBOARD_CURRENT_KEY), original);
});

test("leaderboard omits unavailable metrics, sorts by metric direction, and refuses incompatible ranks", () => {
  const records = [
    createDashboardRecord(result([{ algorithm_id: "slow", algorithm_name: "Slow", status: "success", metrics: { accuracy: 0.7 }, training_time: 3 }, { algorithm_id: "fast", algorithm_name: "Fast", status: "success", metrics: { accuracy: 0.9 }, training_time: 1 }]), { paradigm: "supervised", config: { task: "classification", evaluation_method: "holdout" }, dataset: { name: "same.csv" }, id: "one", name: "One" }),
    createDashboardRecord(result([{ algorithm_id: "unknown", algorithm_name: "Unknown", status: "success", metrics: { accuracy: null } }]), { paradigm: "supervised", config: { task: "classification", evaluation_method: "holdout" }, dataset: { name: "different.csv" }, id: "two", name: "Two" }),
  ];
  const compatibility = dashboardCompatibility(records);
  assert.equal(compatibility.comparable, false);
  const rows = dashboardLeaderboard(records, "accuracy", { comparable: compatibility.comparable });
  assert.equal(rows[0].algorithm_id, "fast");
  assert.equal(rows[0].rank, null);
  assert.equal(rows[2].metric_value, null);
  assert.equal(dashboardMetricValue(rows[0], "accuracy"), 0.9);
  const byTime = dashboardLeaderboard(records, "accuracy", { comparable: true, sortDirection: "training_time" });
  assert.equal(byTime[0].algorithm_id, "fast");
});

test("only retained supported outputs produce chart definitions and SVG stays local", () => {
  const record = createDashboardRecord(result([
    { algorithm_id: "tree", algorithm_name: "Tree", status: "success", metrics: { accuracy: 0.8 }, training_time: 0.2, fold_results: [{ fold: 1, metrics: { accuracy: 0.7 } }, { fold: 2, metrics: { accuracy: 0.9 } }], details: { actual: [2, 4], predicted: [2.2, 3.8], confusion_matrix: [[2, 0], [0, 2]], labels: ["No", "Yes"], visualization_points: [[0, 1], [1, 0]], episode_rewards: [1, 2], pretraining: { loss_history: [3, 1] }, feature_importance: [{ feature: "x", importance: 0.6 }] } },
  ]), { paradigm: "supervised", id: "current", name: "Current" });
  const definitions = dashboardChartDefinitions([record], "accuracy");
  const ids = new Set(definitions.map((definition) => definition.id));
  for (const id of ["metric-comparison", "fold-distribution", "actual-predicted", "residuals", "confusion-matrix", "embedding", "rl-rewards", "pretraining-loss", "feature-importance"]) assert.equal(ids.has(id), true, id);
  const scatter = definitions.find((definition) => definition.id === "actual-predicted");
  assert.equal(chartConfig(scatter).type, "scatter");
  assert.match(renderChartCard(scatter), /data-chart-render/);
  assert.match(svgForChart({ id: "test", title: "A < B", kind: "bar", labels: ["a"], values: [2] }), /A &lt; B/);
  const noData = createDashboardRecord(result([{ algorithm_id: "plain", status: "success", metrics: { accuracy: 0.5 } }]), { id: "plain" });
  assert.deepEqual(dashboardChartDefinitions([noData], "accuracy").map((definition) => definition.id), ["metric-comparison"]);
});

test("MAPE dashboard values and chart labels retain percentage units without rescaling", () => {
  const record = createDashboardRecord(result([{ algorithm_id: "gamma_reg", algorithm_name: "Gamma Regression", status: "success",
    metrics: { mape: 30.91340183 }, fold_results: [{ fold: 1, metrics: { mape: 30.91340183 } }] }]),
  { paradigm: "supervised", id: "mape-result", name: "MAPE fixture" });
  const definitions = dashboardChartDefinitions([record], "mape");
  assert.equal(definitions.find((item) => item.id === "metric-comparison").title, "MAPE (%) comparison");
  assert.deepEqual(definitions.find((item) => item.id === "metric-comparison").values, [30.91340183]);
  assert.equal(metricLabel("mape"), "MAPE (%)");
  assert.equal(formatMetricValue("mape", 30.91340183), "30.91340%");
  assert.equal(formatMetricValue("mean_absolute_percentage_error", 0.3091340183), "0.30913");
});

test("shared metric contracts distinguish rates, MAPE semantics, target units, and vector metrics", () => {
  assert.equal(metricLabel("accuracy"), "Accuracy (%)");
  assert.equal(formatMetricValue("accuracy", 0.8), "80.00000%");
  assert.equal(formatMetricValue("auc", 0.75), "75.00000%");
  assert.equal(formatMetricValue("balanced_accuracy", 0.68), "68.00000%");
  assert.equal(formatMetricValue("hamming_loss", 0.25), "25.00000%");
  assert.equal(formatMetricValue("mcc", -0.4), "-0.40000");
  assert.equal(formatMetricValue("mape", 12.5), "12.50000%");
  assert.equal(metricDefinition("mape").unit, "percentage; zero-valued targets excluded and counted separately");
  assert.equal(metricLabel("mean_absolute_percentage_error"), "Mean Absolute Percentage Error (ratio)");
  assert.equal(metricExportLabel("accuracy"), "Accuracy [raw ratio 0–1]");
  assert.equal(metricLabel("rmse"), "RMSE (target units)");
  assert.equal(metricDefinition("explained_variance", 0.8).unit, "dimensionless score");
  assert.match(metricLabel("explained_variance", [4, 1]), /per-component feature variance units/);
  assert.equal(formatMetricValue("explained_variance_ratio", [0.8, 0.2]), "[80.00000%, 20.00000%]");
  assert.equal(formatMetricValue("predicted_label_coverage", 0.75), "75.00000%");
  assert.equal(formatMetricValue("outlier_fraction", 0.2), "20.00000%");
  assert.equal(formatMetricValue("success_rate", 0.9), "90.00000%");
  const definitions = metricDefinitionsForModels([
    { algorithm_id: "reg", metrics: { explained_variance: 0.8 } },
    { algorithm_id: "pca", metrics: { explained_variance: [4, 1], explained_variance_ratio: [0.8, 0.2] } },
  ]);
  assert.equal(definitions[0].metrics.explained_variance.unit, "dimensionless score");
  assert.equal(definitions[1].metrics.explained_variance.unit, "per-component feature variance units");
  const raw = { models: [{ algorithm_id: "clf", metrics: { accuracy: 0.8 } }] };
  const exported = addMetricDefinitions(raw);
  assert.equal(exported.models[0].metrics.accuracy, 0.8);
  assert.equal(exported.metric_definitions_by_model[0].metrics.accuracy.unit, "ratio in [0, 1]");
  assert.equal(addMetricDefinitions({ config: {} }).models, undefined);
  assert.equal(formatMetricValue("accuracy", 0), "0.00000%");
  assert.equal(formatMetricValue("accuracy", null), "—");
});

test("probability charts use retained binary scores only, with tie-aware thresholds and sampled disclosure", () => {
  const record = createDashboardRecord(result([{ algorithm_id: "clf", algorithm_name: "Classifier", status: "success", metrics: { positive_class: "yes", roc_auc: 0.75 }, debug_predictions: [
    { actual: "yes", probabilities: { no: 0.2, yes: 0.8 } }, { actual: "no", probabilities: { no: 0.3, yes: 0.7 } },
    { actual: "yes", probabilities: { no: 0.3, yes: 0.7 } }, { actual: "no", probabilities: { no: 0.8, yes: 0.2 } },
  ] }]), { paradigm: "supervised", id: "scores" });
  const definitions = dashboardChartDefinitions([record], "roc_auc");
  const roc = definitions.find((definition) => definition.id === "roc-curve");
  assert.ok(roc);
  assert.match(roc.note, /Positive class: yes/);
  assert.deepEqual(roc.points[0], { x: 0, y: 0 });
  assert.equal(roc.points.length, 4);
  assert.equal(definitions.some((definition) => definition.id === "calibration"), true);
  const gain = definitions.find((definition) => definition.id === "cumulative-gain");
  const lift = definitions.find((definition) => definition.id === "lift-curve");
  assert.deepEqual(gain.points, [{ x: 0, y: 0 }, { x: 0.25, y: 0.5 }, { x: 0.75, y: 1 }, { x: 1, y: 1 }]);
  assert.equal(lift.points[0].y, 2);
  assert.match(lift.note, /Positive class: yes/);
  assert.equal(chartConfig(lift).options.scales.x.max, 1);
});

test("relative radar profile uses only compatible, direction-aware metrics and exports as SVG", () => {
  const build = (id, name, accuracy, f1, auc) => createDashboardRecord(result([{ algorithm_id: id, algorithm_name: name, status: "success", metrics: { accuracy, f1_score: f1, roc_auc: auc } }]), { paradigm: "supervised", config: { task: "classification", evaluation_method: "holdout" }, dataset: { name: "same.csv" }, id, name });
  const definitions = dashboardChartDefinitions([build("a", "A", 0.9, 0.85, 0.95), build("b", "B", 0.7, 0.65, 0.75)], "accuracy");
  const radar = definitions.find((definition) => definition.id === "metric-radar");
  assert.ok(radar);
  assert.deepEqual(radar.labels, ["Accuracy (%)", "F1 Score (%)", "ROC AUC (%)"]);
  assert.equal(chartConfig(radar).type, "radar");
  assert.match(svgForChart(radar), /<polygon/);
  assert.match(radar.note, /no combined score/i);
});

test("all-paradigm dashboard charts preserve bounded fitted outputs and distinct evaluation artifacts", () => {
  const fixtures = [
    ["unsupervised", { algorithm_id: "kmeans", algorithm_name: "K-Means", status: "success", metrics: { number_of_clusters: 2, noise_points: 0, silhouette_score: 0.7 }, details: { labels: [0, 0, 1], visualization_points: [[1, 2], [2, 3], [8, 9]], cluster_centers: [[1.5, 2.5], [8, 9]] } }],
    ["unsupervised", { algorithm_id: "pca", algorithm_name: "PCA", status: "success", metrics: { explained_variance_ratio: [0.8, 0.2] }, details: { transformed_values: [[0, 1], [2, 3]], components: [[0.6, 0.8], [-0.8, 0.6]], explained_variance: [4, 1], explained_variance_ratio: [0.8, 0.2], singular_values: [4, 2] } }],
    ["anomaly_detection", { algorithm_id: "iforest", algorithm_name: "Isolation Forest", status: "success", metrics: { outlier_count: 1, inlier_count: 2 }, details: { labels: [1, 1, -1], anomaly_scores: [-0.4, 0.1, 0.9], anomaly_score_convention: "higher_is_more_anomalous", anomaly_score_threshold: 0.2, anomaly_threshold_source: "negated fitted offset_", visualization_points: [[0, 1], [1, 0], [7, 8]] } }],
    ["semi_supervised", { algorithm_id: "label_prop", algorithm_name: "Label Propagation", status: "success", metrics: { labeled_sample_count: 4, unlabeled_sample_count: 6, evaluated_samples: 3, predicted_label_coverage: 0.75, accuracy: 0.8 }, details: { labels: ["no", "yes"], confusion_matrix: [[2, 1], [0, 2]], training_samples: [{ row_index: 4, input_labeled: true, used_as_training_label: true, label_withheld: false, naturally_unlabeled: false, original_label: "no", inferred_label: null }, { row_index: 5, input_labeled: true, used_as_training_label: false, label_withheld: true, naturally_unlabeled: false, original_label: null, inferred_label: "yes" }], training_samples_source_count: 2, training_samples_sampled: false, evaluation_samples: [{ row_index: 8, evaluation_label: "yes", inferred_label: "no", prediction_covered: true }], evaluation_samples_source_count: 1 } }],
    ["self_supervised", { algorithm_id: "autoencoder", algorithm_name: "Autoencoder", status: "success", metrics: {}, details: { pretraining: { embeddings: [[0.1, 0.2], [0.8, 0.7]], loss_history: [2, 1] } } }],
    ["reinforcement", { algorithm_id: "q_learning", algorithm_name: "Q Learning", status: "success", metrics: {}, details: { episode_rewards: [1, 2], episode_lengths: [4, 3], successes: [1, 0], q_table: [[1, 2], [-1, 0]], evaluation: { episode_rewards: [0, 3] } } }],
  ];
  const records = fixtures.map(([paradigm, model], index) => createDashboardRecord(result([model]), { paradigm, id: `dashboard-fixture-${index}`, name: `Fixture ${index}` }));
  const definitions = dashboardChartDefinitions(records, "accuracy", { comparable: false });
  const ids = new Set(definitions.map((definition) => definition.id));
  for (const id of ["cluster-sizes", "clustering-quality", "cluster-centers", "reduction-explained_variance", "reduction-explained_variance_ratio", "reduction-singular_values", "reduction-components", "reduction-cumulative-explained-variance", "semi-supervised-coverage", "self-supervised-embedding-autoencoder", "rl-episode_rewards-q_learning", "rl-cumulative-rewards-q_learning", "rl-evaluation_episode_rewards-q_learning", "rl-lengths-q_learning", "rl-successes-q_learning", "rl-q-table-q_learning", "anomaly-scores"]) assert.ok([...ids].some((candidate) => candidate === id || candidate.startsWith(`${id}-`)), id);
  const confusion = dashboardChartDefinitions([records[3]], "accuracy").find((item) => item.id === "confusion-matrix");
  assert.match(confusion.html, /Row-normalized/);
  assert.match(confusion.html, /Column-normalized by predicted class/);
  assert.match(confusion.html, /66\.7%/);
  assert.match(confusion.html, /Per-class scores/);
  assert.equal(records[1].result.models[0].scientific_details.components.length, 2);
  assert.deepEqual(records[5].result.models[0].episode_lengths, [4, 3]);
  const anomaly = definitions.find((item) => item.id === "anomaly-scores");
  assert.equal(anomaly.threshold_value, 0.2);
  assert.equal(chartConfig(anomaly).data.datasets.length, 2);
  assert.equal(chartConfig(anomaly).data.datasets[1].label.startsWith("Fitted threshold"), true);
  const semiTable = definitions.find((item) => item.id === "semi-supervised-samples");
  assert.match(semiTable.html, /withheld for training/);
  assert.match(semiTable.html, /Held-out evaluation/);
  assert.match(semiTable.html, /Original label used/);
});

test("regression diagnostics use actual-minus-predicted residuals and retained-population labels", () => {
  const record = createDashboardRecord(result([{ algorithm_id: "reg", algorithm_name: "Regression", status: "success", metrics: { evaluated_samples: 400 }, details: { predicted: Array.from({ length: 400 }, (_, index) => index + (index === 0 ? 0.1 : 0)), actual: Array.from({ length: 400 }, (_, index) => index) } }]), { paradigm: "supervised" });
  const definitions = dashboardChartDefinitions([record], "");
  const actualPredicted = definitions.find((item) => item.id === "actual-predicted");
  const residualPredicted = definitions.find((item) => item.id === "residuals");
  const residualActual = definitions.find((item) => item.id === "residuals-vs-actual");
  assert.deepEqual(actualPredicted.reference_line, [{ x: 0, y: 0 }, { x: 399, y: 399 }]);
  assert.equal(Number(residualPredicted.points[0].y.toFixed(8)), -0.1);
  assert.deepEqual(residualActual.points.slice(0, 2).map(({ x }) => x), [0, 1]);
  assert.ok(definitions.some((item) => item.id === "residual-distribution"));
  assert.match(definitions.find((item) => item.id === "error-quantiles").note, /sampled from 400 evaluated rows/);
  assert.deepEqual(chartConfig(actualPredicted).data.datasets[1].data, actualPredicted.reference_line);
  assert.match(svgForChart(actualPredicted), /stroke-dasharray/);
});

test("embedding axes select actual stored coordinates, reject duplicates, and render bounded 3D SVG", () => {
  assert.deepEqual(normalizeEmbeddingAxes(2), { xAxis: 0, yAxis: 1 });
  assert.deepEqual(normalizeEmbeddingAxes(3, { xAxis: 2, yAxis: 2, zAxis: 2 }), { xAxis: 2, yAxis: 0, zAxis: 1 });
  assert.equal(normalizeEmbeddingAxes(1), null);
  const definition = { id: "embedding", title: "Stored embedding", kind: "scatter", dimension_count: 3, dimensions: [[1, 2, 30], [4, 5, 60], [7, 8, 90]], points: [{ x: 1, y: 2 }] };
  assert.match(renderChartCard(definition), /data-embedding-axis="xAxis"/);
  assert.match(renderChartCard(definition), /data-embedding-axis="zAxis"/);
  const selected = chartConfig(definition, null, { xAxis: 2, yAxis: 0, zAxis: 1 });
  assert.deepEqual(selected.data.datasets[0].data, [{ x: 30, y: 1 }, { x: 60, y: 4 }, { x: 90, y: 7 }]);
  const twoDimensional = svgForChart(definition, { xAxis: 2, yAxis: 0 });
  assert.match(twoDimensional, /Component 3/);
  assert.match(twoDimensional, /Component 1/);
  assert.match(twoDimensional, /30, 1/);
  const view = svgForChart({ ...definition, kind: "scatter3d" }, { xAxis: 2, yAxis: 0, zAxis: 1 });
  assert.match(view, /3D orthographic view/);
  assert.match(view, /Component 3=30/);
  assert.match(view, /No projection or fit was performed/);
  const bounded = createDashboardRecord(result([{ algorithm_id: "pca", status: "success", metrics: {}, details: { transformed_values: Array.from({ length: 420 }, (_, index) => [index, index + 1, index + 2]) } }]), { paradigm: "unsupervised" }).result.models[0];
  assert.equal(bounded.transformed_values.length, DASHBOARD_LIMITS.maxChartPointsPerModel);
  assert.equal(bounded.transformed_values_source_count, 420);
  assert.equal(bounded.transformed_values_sampled, true);
});

test("hierarchy SVG uses native merge distances only when supplied and labels merge-order fallback", () => {
  const tree = { id: "hierarchy", title: "Agglomerative", kind: "hierarchy", hierarchy: { leaf_count: 4, children: [[0, 1], [2, 3], [4, 5]], merge_counts: [2, 2, 4], distances: [0.25, 1.5, 3.0] } };
  const dendrogram = svgForChart(tree);
  assert.match(dendrogram, /Actual estimator merge distance/);
  assert.match(dendrogram, /distance 3/);
  const mergeTree = svgForChart({ ...tree, hierarchy: { ...tree.hierarchy, distances: undefined } });
  assert.match(mergeTree, /Merge order \(not a distance\)/);
  assert.doesNotMatch(mergeTree, /Actual estimator merge distance/);
});

test("historical anomalies without aligned threshold artifacts show no fitted threshold", () => {
  const record = createDashboardRecord(result([{ algorithm_id: "old_iforest", algorithm_name: "Old Isolation Forest", status: "success", metrics: {}, details: { anomaly_scores: [-0.5, 0.1, 0.9] } }]), { paradigm: "anomaly_detection" });
  const chart = dashboardChartDefinitions([record], "").find((item) => item.id === "anomaly-scores");
  assert.ok(chart);
  assert.equal(chart.threshold_value, undefined);
  assert.match(chart.note, /No fitted score threshold is available/);
});

test("historical semi-supervised results retain coverage entry without fabricating aligned masks", () => {
  const record = createDashboardRecord(result([{ algorithm_id: "old_label_prop", algorithm_name: "Label Propagation", status: "success", metrics: { labeled_sample_count: 5, unlabeled_sample_count: 8, evaluated_samples: 2 }, details: { confusion_matrix: [[1, 0], [1, 0]], labels: ["no", "yes"] } }]), { paradigm: "semi_supervised" });
  const definitions = dashboardChartDefinitions([record], "accuracy");
  assert.ok(definitions.some((item) => item.id === "semi-supervised-coverage"));
  assert.equal(definitions.some((item) => item.id === "semi-supervised-samples"), false);
  assert.equal(record.result.models[0].semi_supervised_samples, null);
});

test("eight learning categories keep local dashboard entry points when retained artifacts support them", () => {
  const classification = createDashboardRecord(result([{ algorithm_id: "clf", status: "success", metrics: { accuracy: 0.8 }, details: { confusion_matrix: [[2, 0], [1, 1]], labels: ["n", "y"] } }]), { paradigm: "supervised", id: "classification" });
  const regression = createDashboardRecord(result([{ algorithm_id: "reg", status: "success", metrics: { mape: 12 }, details: { actual: [1, 2], predicted: [1.1, 1.8] } }]), { paradigm: "supervised", id: "regression" });
  const clustering = createDashboardRecord(result([{ algorithm_id: "cluster", status: "success", metrics: { number_of_clusters: 2 }, details: { labels: [0, 1], visualization_points: [[1, 2], [3, 4]] } }]), { paradigm: "unsupervised", id: "clustering" });
  const reduction = createDashboardRecord(result([{ algorithm_id: "pca", status: "success", metrics: {}, details: { transformed_values: [[1, 2], [3, 4]] } }]), { paradigm: "unsupervised", id: "reduction" });
  const anomaly = createDashboardRecord(result([{ algorithm_id: "iforest", status: "success", metrics: {}, details: { anomaly_scores: [-1, 1] } }]), { paradigm: "anomaly_detection", id: "anomaly" });
  const semi = createDashboardRecord(result([{ algorithm_id: "lp", status: "success", metrics: { labeled_sample_count: 1 }, details: {} }]), { paradigm: "semi_supervised", id: "semi" });
  const self = createDashboardRecord(result([{ algorithm_id: "ae", status: "success", metrics: {}, details: { pretraining: { embeddings: [[1, 2], [3, 4]], loss_history: [2, 1] } } }]), { paradigm: "self_supervised", id: "self" });
  const rl = createDashboardRecord(result([{ algorithm_id: "q", status: "success", metrics: {}, details: { episode_rewards: [1, 2], q_table: [[1, 0]] } }]), { paradigm: "reinforcement", id: "rl" });
  const cases = [[classification, "confusion-matrix"], [regression, "actual-predicted"], [clustering, "cluster-sizes"], [reduction, "reduction-embedding"], [anomaly, "anomaly-scores"], [semi, "semi-supervised-coverage"], [self, "self-supervised-embedding"], [rl, "rl-episode_rewards"]];
  for (const [record, expected] of cases) assert.ok(dashboardChartDefinitions([record], "accuracy").some((item) => item.id === expected || item.id.startsWith(`${expected}-`)), `${record.learning_paradigm}: ${expected}`);
});

test("dashboard interactions have no API or estimator execution path", async () => {
  const source = await readFile(new URL("../static/js/dashboard-page.mjs", import.meta.url), "utf8");
  assert.doesNotMatch(source, /\bfetch\s*\(|XMLHttpRequest|\.fit\s*\(|predict_proba\s*\(|\.predict\s*\(/);
  assert.match(source, /listSummaries\(\)/);
  assert.match(source, /storage\.get\(id\)/);
  assert.match(source, /renderRetainedDetails/);
  assert.match(source, /record\.run_id && model\.status === "success" && model\.inspection_available/);
  assert.match(source, /View Forest/);
  assert.match(source, /Retained predictions/);
  assert.match(source, /data-embedding-axis/);
  assert.match(source, /data-embedding-3d/);
  assert.match(source, /updateAxes/);
});
