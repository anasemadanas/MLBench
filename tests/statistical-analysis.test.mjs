import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import {
  STATISTICAL_LIMITS, availableStatisticalMetrics, buildMeasurementMatrix,
  compatibleEvaluationRecords, descriptiveStatistics, evaluationSignature,
  projectAnalysisRecord, statisticalRequestPayload,
} from "../static/js/utils/statistical-analysis-data.mjs";

function experiment(id, dataset, models, overrides = {}) {
  return {
    id, name: id, learning_paradigm: "supervised",
    dataset: { name: dataset, rows: 100, columns: 5 },
    configuration: { task: "classification", target: "label", evaluation_method: "stratified_k_fold", n_splits: 5, random_state: 42, metric_average: "macro" },
    runtime_versions: { sklearn: "1.8" },
    result: { models }, ...overrides,
  };
}

function model(id, value, status = "success") {
  return { algorithm_id: id, algorithm_name: id.toUpperCase(), status, metrics: { accuracy: value, roc_auc: value - 0.05, error_text: "not a numeric metric" }, details: { raw_data: Array(1000).fill("omitted"), prediction_values: Array(1000).fill(1) } };
}

test("metric list is direction-aware and projection excludes raw results and artifacts", () => {
  const record = projectAnalysisRecord(experiment("e1", "data-a.csv", [model("a", 0.9)]));
  assert.deepEqual(availableStatisticalMetrics([record]), ["accuracy", "roc_auc"]);
  assert.equal(record.result.models[0].metrics.error_text, undefined);
  assert.equal(record.result.models[0].details, undefined);
  assert.equal(JSON.stringify(record).includes("raw_data"), false);
});

test("independent datasets form blocks while duplicate runs for one dataset become ambiguous", () => {
  const records = [
    experiment("run-a1", "data-a.csv", [model("a", 0.9), model("b", 0.8)]),
    experiment("run-a2", "data-a.csv", [model("a", 0.91)]),
    experiment("run-b", "data-b.csv", [model("a", 0.7), model("b", 0.65)]),
  ].map(projectAnalysisRecord);
  const matrix = buildMeasurementMatrix(records, ["a", "b"], "accuracy");
  assert.equal(matrix.blocks.length, 2);
  assert.equal(matrix.blocks[0].values.a, null);
  assert.equal(matrix.blocks[0].cells.a.status, "ambiguous");
  assert.equal(matrix.blocks[0].values.b, 0.8);
  assert.equal(matrix.blocks[1].values.a, 0.7);
  assert.equal(matrix.blocks[1].values.b, 0.65);
  assert.equal(matrix.incomplete_block_count, 1);
  assert.equal(matrix.compatibility.compatible, true);
});

test("evaluation signature warns on mismatched settings and fingerprint groups same underlying dataset", () => {
  const one = projectAnalysisRecord(experiment("e1", "different-name.csv", [model("a", 0.9)], { dataset: { name: "different-name.csv", fingerprint: "sha256:same" } }));
  const two = projectAnalysisRecord(experiment("e2", "original-name.csv", [model("b", 0.8)], { dataset: { name: "original-name.csv", fingerprint: "sha256:same" } }));
  const matching = buildMeasurementMatrix([one, two], ["a", "b"], "accuracy");
  assert.equal(matching.blocks.length, 1);
  assert.equal(matching.blocks[0].values.a, 0.9);
  assert.equal(matching.blocks[0].values.b, 0.8);
  const incompatible = projectAnalysisRecord(experiment("e3", "data-c.csv", [model("a", 0.8)], { configuration: { task: "classification", target: "other", evaluation_method: "holdout", random_state: 3 } }));
  assert.equal(compatibleEvaluationRecords([one, incompatible]).compatible, false);
  assert.notEqual(evaluationSignature(one), evaluationSignature(incompatible));
});

test("records with unknown evaluation or target definitions cannot enable inference", () => {
  const complete = projectAnalysisRecord(experiment("e1", "data-a.csv", [model("a", 0.9)]));
  const unknownTarget = projectAnalysisRecord(experiment("e2", "data-b.csv", [model("a", 0.8)], { configuration: { task: "classification", evaluation_method: "stratified_k_fold" } }));
  assert.equal(compatibleEvaluationRecords([complete, unknownTarget]).compatible, false);
  assert.match(compatibleEvaluationRecords([complete, unknownTarget]).differences[0], /lack a known/);
});

test("different hyperparameter search procedures are incompatible comparison blocks", () => {
  const first = projectAnalysisRecord(experiment("e1", "data-a.csv", [model("a", 0.9)], { configuration: { task: "classification", target: "label", evaluation_method: "stratified_k_fold", n_splits: 5, optimization: { enabled: true, method: "random_search", scoring: "accuracy", n_iter: 10, search_space: { max_depth: [2, 3] } } } }));
  const second = projectAnalysisRecord(experiment("e2", "data-b.csv", [model("a", 0.8)], { configuration: { task: "classification", target: "label", evaluation_method: "stratified_k_fold", n_splits: 5, optimization: { enabled: true, method: "random_search", scoring: "accuracy", n_iter: 20, search_space: { max_depth: [2, 3, 4] } } } }));
  assert.equal(compatibleEvaluationRecords([first, second]).compatible, false);
});

test("descriptive statistics include available count and omit missing values without zero filling", () => {
  const matrix = buildMeasurementMatrix([
    experiment("a", "a.csv", [model("a", 0.9), model("b", null)]),
    experiment("b", "b.csv", [model("a", 0.7), model("b", 0.5)]),
    experiment("c", "c.csv", [model("a", 0.8), model("b", 0.6, "failed")]),
  ].map(projectAnalysisRecord), ["a", "b"], "accuracy");
  const [a, b] = descriptiveStatistics(matrix);
  assert.equal(a.n, 3);
  assert.ok(Math.abs(a.mean - 0.8) < 1e-12);
  assert.equal(b.n, 1);
  assert.equal(b.missing, 2);
  assert.equal(b.standard_deviation, null);
});

test("statistical request contains only bounded numeric blocks and explicit acknowledgements", () => {
  const records = Array.from({ length: 12 }, (_, index) => experiment("e" + index, "data-" + index + ".csv", [model("a", 0.9), model("b", 0.8)])).map(projectAnalysisRecord);
  const matrix = buildMeasurementMatrix(records, ["a", "b"], "accuracy");
  assert.equal(matrix.blocks.length, STATISTICAL_LIMITS.maxExperiments);
  const payload = statisticalRequestPayload(matrix, { test: "wilcoxon", alpha: 0.05, alternative: "two-sided", correction: "holm", independenceAcknowledged: true, normalityAcknowledged: false, exclusionsAcknowledged: false });
  assert.equal(payload.blocks.length, STATISTICAL_LIMITS.maxExperiments);
  assert.equal(Object.keys(payload.blocks[0]).sort().join(","), "id,label,values");
  assert.equal(payload.normality_acknowledged, false);
  assert.equal(JSON.stringify(payload).includes("prediction_values"), false);
});

test("page has one explicit bounded analysis request and no training, data upload, or polling path", async () => {
  const source = await readFile(new URL("../static/js/statistical-analysis-page.mjs", import.meta.url), "utf8");
  assert.equal((source.match(/csrfFetch\(/g) || []).length, 1);
  assert.match(source, /csrfFetch\(\"\/api\/statistical-analysis\"/);
  assert.doesNotMatch(source, /XMLHttpRequest|predict_proba|\.fit\s*\(|\.predict\s*\(|setInterval|poll/i);
  assert.match(source, /function runAnalysis/);
  assert.match(source, /"#normalityAck"/);
  assert.match(source, /disabled = test === "friedman_nemenyi"/);
  assert.match(source, /function buildPValueHeatmapSvg/);
  assert.match(source, /function downloadPng/);
  assert.match(source, /image\/svg\+xml/);
});
