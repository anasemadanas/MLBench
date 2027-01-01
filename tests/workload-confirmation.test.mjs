import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { canonicalConfiguration, configurationDigest, lightweightPreset, maximumFeasibleInnerFolds, sampledClassCounts, targetRecommendation } from "../static/js/utils/workload-confirmation.mjs";

test("configuration confirmation digest is stable and bound to workload settings", async () => {
  const config = { algorithms: ["forest"], evaluation_method: "kfold", n_splits: 5, test_size: 0.2 };
  const digest = await configurationDigest(config);
  assert.equal(digest, await configurationDigest({ test_size: 0.2, n_splits: 5, evaluation_method: "kfold", algorithms: ["forest"] }));
  assert.notEqual(digest, await configurationDigest({ ...config, n_splits: 4 }));
  assert.equal(canonicalConfiguration({ threshold: 1e-6 }), '{"threshold":"0.000001"}');
  assert.equal(canonicalConfiguration({ threshold: 1.2e-7 }), '{"threshold":"1.2e-7"}');
  assert.equal(canonicalConfiguration({ threshold: 1e21 }), '{"threshold":"1e+21"}');
});

test("configuration digest falls back when Web Crypto is unavailable on an HTTP origin", async () => {
  const digest = await configurationDigest({ n: 1 }, null);
  assert.equal(digest, "fnv1a64:b1a0f7bfb8e012ce");
});

test("lightweight preset proposes bounded changes without mutating the source config", () => {
  const source = {
    evaluation_method: "repeated_kfold", n_splits: 8, repeats: 5,
    algorithm_params: { random_forest_clf: { n_estimators: 300 } },
    optimization: { method: "grid_search", cv: 5, n_iter: 20, parameter_spaces: { random_forest_clf: { max_depth: [1, 2, 3, 4] } } },
    explainability: { permutation_importance: true },
  };
  const original = structuredClone(source);
  const proposal = lightweightPreset(source);
  assert.deepEqual(source, original);
  assert.equal(proposal.config.n_splits, 3);
  assert.equal(proposal.config.repeats, 2);
  assert.equal(proposal.config.algorithm_params.random_forest_clf.n_estimators, 50);
  assert.equal(proposal.config.optimization.cv, 2);
  assert.equal(proposal.config.optimization.n_iter, 3);
  assert.equal(proposal.config.optimization.parameter_spaces.random_forest_clf.max_depth.length, 3);
  assert.equal(proposal.config.explainability.permutation_importance, false);
  assert.ok(proposal.changes.length >= 6);
});

test("classification diagnostics preserve class labels and identify numeric targets", () => {
  const column = { name: "measure", detected_type: "Numeric", non_missing_unique_count: 80 };
  assert.equal(targetRecommendation(column, 100).kind, "regression");
  const distribution = { class_distribution: { available: true, truncated: false, top_values: [
    { value: "rare", count: 3 }, { value: "common", count: 97 },
  ] } };
  assert.deepEqual(sampledClassCounts(distribution, 20, 2), [
    { label: "rare", before: 3, after: 2 }, { label: "common", before: 97, after: 18 },
  ]);
});

test("nested search fold recommendation uses outer training class counts and skips constrained splitters", () => {
  assert.equal(maximumFeasibleInnerFolds([20, 6], "stratified_kfold", 5, 0.2, 70), 4);
  assert.equal(maximumFeasibleInnerFolds([20, 6], "holdout", 5, 0.25, 70), 4);
  assert.equal(maximumFeasibleInnerFolds([20, 6], "repeated_random_split", 5, 0.2, 70), 4);
  assert.equal(maximumFeasibleInnerFolds([20, 6], "time_series_split", 5, 0.2, 70), null);
  assert.equal(maximumFeasibleInnerFolds([20, 6], "group_kfold", 5, 0.2, 70), null);
});

test("confirmation and preset dialogs are local and do not invoke API helpers", () => {
  const app = readFileSync(new URL("../static/js/app.js", import.meta.url), "utf8");
  const dialog = app.slice(app.indexOf("function openDecisionDialog("), app.indexOf("function applyBenchmarkConfiguration("));
  const preset = app.slice(app.indexOf("async function requestLightweightPreset("), app.indexOf("async function confirmHighWorkload("));
  assert.match(dialog, /\.showModal\(\)/);
  assert.match(dialog, /data-decision/);
  assert.doesNotMatch(dialog, /fetch\(|postJson\(|runPythonBenchmark\(|previewDataset\(/);
  assert.doesNotMatch(preset, /fetch\(|postJson\(|runPythonBenchmark\(|previewDataset\(/);
  const wrapper = app.slice(app.indexOf("async function runBenchmark()"), app.indexOf("async function runBenchmarkFlow()"));
  assert.match(wrapper, /catch \(error\)/);
  assert.match(wrapper, /Could not prepare the benchmark/);
  assert.match(wrapper, /state\.decisionPending = false/);
  assert.ok(app.indexOf('decision === "cancel"') < app.indexOf('$("runBenchmark").disabled = true;'));
});

test("run controls exist for all five paradigms and non-supervised locks restore button state", () => {
  const pages = readFileSync(new URL("../static/js/paradigm-pages.js", import.meta.url), "utf8");
  const lock = readFileSync(new URL("../static/js/utils/paradigm-workflow.mjs", import.meta.url), "utf8");
  for (const id of ["runBenchmark", "runUnsupervised", "runSemi", "runSSL", "runRL"]) {
    const source = id === "runBenchmark" ? readFileSync(new URL("../static/js/app.js", import.meta.url), "utf8") : pages;
    assert.match(source, new RegExp(`(?:\\$\\("${id}"\\)|getElementById\\("${id}"\\))\\.addEventListener\\("click"`));
  }
  assert.match(lock, /if \(state\.running\) return false/);
  assert.match(lock, /finally \{\s*state\.running = false;\s*button\.disabled = false;/);
});
