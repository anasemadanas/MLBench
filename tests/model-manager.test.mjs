import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

const page = await readFile(new URL("../static/js/model-manager-page.mjs", import.meta.url), "utf8");
const html = await readFile(new URL("../static/model-manager.html", import.meta.url), "utf8");
const table = await readFile(new URL("../static/js/data-table.mjs", import.meta.url), "utf8");
const explainabilityView = await readFile(new URL("../static/js/utils/explainability-view.mjs", import.meta.url), "utf8");

test("Model Manager loads one combined model/capability response and trains only on explicit submit", () => {
  assert.equal((page.match(/api\("\/api\/models"\)/g) || []).length, 1);
  assert.match(page, /submitBackgroundJob\("train_final"/);
  assert.match(page, /addEventListener\("submit", train\)/);
  assert.doesNotMatch(page, /addEventListener\("input",\s*singlePredict\)/);
  assert.match(html, /Model Manager/);
  assert.match(html, /Train selected final model/);
});

test("prediction and exports remain explicit and local after their single required request", () => {
  assert.match(page, /addEventListener\("submit", singlePredict\)/);
  assert.match(page, /addEventListener\("submit", batchPredict\)/);
  assert.match(page, /mountDataTable\(tableHost/);
  assert.match(page, /derivePredictionRows\(rawRows\)/);
  assert.match(table, /export-selected-csv/);
  assert.doesNotMatch(page, /downloadText\("mlbench_predictions\.csv"/);
  assert.match(page, /exportSchema\(\)/);
  assert.match(page, /exportPython\(\)/);
  assert.match(page, /exportRequirements\(\)/);
  assert.match(page, /scipy==/);
  assert.doesNotMatch(page, /api\/models\/import/);
  assert.match(page, /Pickle artifacts can execute code|trusted pickle/i);
  assert.match(page, /Save the trusted downloaded model artifact in this folder as model\.pkl/);
});

test("fitted inspection and neighbor queries load only from explicit Model Manager actions", () => {
  assert.match(page, /addEventListener\("click",\s*\(\) => openModelInspection\(model\.model_id\)\)/);
  assert.match(page, /\?include_inspection=true/);
  assert.match(page, /addEventListener\("click",\s*\(event\) => singlePredict\(event, true\)\)/);
  assert.match(page, /include_neighbors: includeNeighbors/);
  assert.match(page, /neighbor_count: 10/);
  assert.match(html, /Inspect fitted model/);
  assert.match(html, /Inspect nearest neighbors/);
});

test("explainability uses the combined discovery matrix and requests work only after explicit submit", () => {
  assert.match(page, /payload\.explainability\?\.algorithms/);
  assert.match(page, /addEventListener\("click", runExplanation\)/);
  assert.match(page, /showModal\(\)/);
  assert.match(page, /submitBackgroundJob\("explain"/);
  assert.match(page, /explanationCache\.has\(key\)/);
  assert.match(html, /Explain retained model/);
  assert.match(html, /Reset to defaults/);
  assert.match(html, /<dialog id="explanation-config-dialog"/);
  assert.match(html, /not causation/i);
  assert.match(explainabilityView, /result\.interpretation/);
  assert.equal((page.match(/api\("\/api\/models"\)/g) || []).length, 1);
});

test("high workload confirmation happens before a request and is configuration-bound", () => {
  const confirmIndex = page.indexOf("window.confirm(");
  const requestIndex = page.indexOf('submitBackgroundJob("train_final"');
  assert.ok(confirmIndex >= 0 && requestIndex > confirmIndex);
  assert.match(page, /configuration_digest: digest/);
  assert.match(page, /No model training started/);
  assert.match(page, /serverWorkloadEstimate = \{ fitUnits: error\.payload\.estimated_fit_units, digest \}/);
});
