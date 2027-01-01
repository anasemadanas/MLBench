import test from "node:test";
import assert from "node:assert/strict";
import { analyzeDataset } from "../static/js/utils/dataset-advisor.mjs";

const catalog = { algorithms: [
  { id: "dummy_clf", name: "Dummy Classifier" }, { id: "logistic_regression", name: "Logistic Regression" },
  { id: "random_forest_clf", name: "Random Forest" }, { id: "ridge_regression", name: "Ridge" },
  { id: "random_forest_reg", name: "Random Forest Regressor" }, { id: "kmeans", name: "K-Means" },
  { id: "gaussian_process_clf", name: "Gaussian Process Classifier", cost_metadata: { exclude_from_automatic_selection: true } },
  { id: "gaussian_process_reg", name: "Gaussian Process Regressor", cost_metadata: { exclude_from_automatic_selection: true } },
  { id: "pca", name: "PCA" }, { id: "isolation_forest", name: "Isolation Forest" },
] };
function column(name, detected_type, unique, extras = {}) {
  return { name, detected_type, dtype: detected_type === "Numeric" ? "float64" : "object", non_missing_unique_count: unique, missing_values: 0, class_distribution: { minimum_class_count: unique > 1 ? 10 : 100, imbalance_ratio: 1 }, ...extras };
}
function preview(columns, rows = 100) { return { rows, total_rows: rows, total_columns: columns.length, missing_values: 0, columns, statistics: {}, exploration_sample: { sampled: false } }; }

test("advisor keeps numeric target interpretation explicit and suggests regression candidates after choice", () => {
  const data = preview([column("measurement", "Numeric", 80), column("x", "Numeric", 100)]);
  const undecided = analyzeDataset(data, catalog, { targetColumn: "measurement" });
  assert.equal(undecided.summary.needsChoice, true);
  assert.equal(undecided.summary.task, "");
  const chosen = analyzeDataset(data, catalog, { targetColumn: "measurement", objective: "regression" });
  assert.equal(chosen.summary.task, "regression");
  assert.deepEqual(chosen.candidateAlgorithms.map((item) => item.id), ["ridge_regression", "random_forest_reg"]);
  assert.equal(chosen.evaluation.method, "kfold");
});

test("classification fold recommendation respects rarest class and surfaces imbalance", () => {
  const data = preview([column("class", "Categorical", 2, { class_distribution: { minimum_class_count: 3, imbalance_ratio: 30 } }), column("x", "Numeric", 90)]);
  const analysis = analyzeDataset(data, catalog, { targetColumn: "class", objective: "classification" });
  assert.equal(analysis.summary.maximumStratifiedFolds, 3);
  assert.equal(analysis.evaluation.folds, 3);
  assert.ok(analysis.recommendations.some((item) => item.title.includes("imbalance")));
});

test("Advisor recommendations omit intrinsically high-cost Gaussian processes", () => {
  const analysis = analyzeDataset(preview([column("class", "Categorical", 2), column("x", "Numeric", 60)]), catalog, {
    targetColumn: "class", objective: "classification",
  });
  assert.deepEqual(analysis.candidateAlgorithms.map((item) => item.id), [
    "dummy_clf", "logistic_regression", "random_forest_clf",
  ]);
  assert.equal(analysis.candidateAlgorithms.some((item) => item.id.startsWith("gaussian_process")), false);
});

test("constant, missing, identifier, high-cardinality and preview limits produce evidence-based notes", () => {
  const data = preview([
    column("row_id", "Numeric", 100), column("constant", "Numeric", 1),
    column("category", "Categorical", 120, { missing_values: 2 }),
  ]);
  data.missing_values = 2;
  data.exploration_sample = { sampled: true, rows: 300 };
  const analysis = analyzeDataset(data, catalog, { objective: "clustering" });
  assert.ok(analysis.recommendations.some((item) => item.title.includes("constant")));
  assert.ok(analysis.recommendations.some((item) => item.title.includes("identifier")));
  assert.ok(analysis.recommendations.some((item) => item.title.includes("categorical expansion")));
  assert.ok(analysis.recommendations.some((item) => item.title.includes("sampled")));
  assert.equal(analysis.summary.duplicateRows.includes("Not available"), true);
});

test("target-free tasks do not invent targets, and unknown runtime algorithms are not recommended", () => {
  const data = preview([column("x", "Numeric", 70)]);
  const analysis = analyzeDataset(data, catalog, { objective: "anomaly_detection" });
  assert.equal(analysis.summary.target, null);
  assert.deepEqual(analysis.candidateAlgorithms.map((item) => item.id), ["isolation_forest"]);
  assert.ok(!analysis.candidateAlgorithms.some((item) => item.id === "one_class_svm"));
});

test("advisor rejects malformed preview data", () => {
  assert.throws(() => analyzeDataset({ columns: "bad" }, catalog), /valid dataset preview/);
});
