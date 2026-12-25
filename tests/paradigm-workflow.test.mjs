import assert from "node:assert/strict";
import test from "node:test";
import { algorithmsForParadigm, commitParadigmImport, createParadigmState, paradigmFilename, runWithLock } from "../static/js/utils/paradigm-workflow.mjs";

test("page workflow state is isolated when one paradigm changes", () => {
  const state = createParadigmState({
    supervised: { datasetId: "supervised-dataset", result: null },
    unsupervised: { datasetId: null, result: null },
    semi_supervised: { datasetId: "semi-dataset", result: null },
    self_supervised: { datasetId: "ssl-dataset", result: null },
    reinforcement: { environment: { type: "GridWorld", rows: 4, columns: 4 } },
  });
  state.unsupervised.datasetId = "unsupervised-dataset";
  state.self_supervised.result = { learning_paradigm: "self_supervised" };
  state.reinforcement.environment.rows = 7;

  assert.equal(state.supervised.datasetId, "supervised-dataset");
  assert.equal(state.unsupervised.datasetId, "unsupervised-dataset");
  assert.equal(state.semi_supervised.datasetId, "semi-dataset");
  assert.equal(state.self_supervised.datasetId, "ssl-dataset");
  assert.equal(state.reinforcement.environment.rows, 7);
  assert.equal(state.semi_supervised.environment, undefined);
  assert.equal(state.supervised.result, null);
});

test("per-paradigm export names are explicit and validated", () => {
  assert.equal(paradigmFilename("supervised", "config"), "supervised_config.json");
  assert.equal(paradigmFilename("self_supervised", "results"), "self_supervised_results.json");
  assert.throws(() => paradigmFilename("unknown", "results"), /Unknown learning paradigm/);
  assert.throws(() => paradigmFilename("reinforcement", "dataset"), /File kind/);
});

test("algorithm choices are restricted to the active paradigm and task", () => {
  const algorithms = [
    { id: "knn", task: "classification" },
    { id: "label_spreading", task: "classification", paradigm: "semi_supervised" },
    { id: "linear_autoencoder", task: "reconstruction", paradigm: "self_supervised" },
    { id: "q_learning", task: "value_based", paradigm: "reinforcement" },
  ];

  assert.deepEqual(algorithmsForParadigm(algorithms, "supervised", "classification"), [algorithms[0]]);
  assert.deepEqual(algorithmsForParadigm(algorithms, "semi_supervised", "classification"), [algorithms[1]]);
  assert.deepEqual(algorithmsForParadigm(algorithms, "reinforcement", "classification"), []);
});

test("rejected imports leave the existing page state unchanged", () => {
  const state = createParadigmState({
    unsupervised: { config: { learning_paradigm: "unsupervised", algorithms: ["kmeans"] } },
  });
  const previous = structuredClone(state.unsupervised.config);
  assert.throws(() => commitParadigmImport(
    state,
    "unsupervised",
    "config",
    { learning_paradigm: "reinforcement" },
    { valid: false, learning_paradigm: "reinforcement" },
  ), /Import validation failed/);
  assert.deepEqual(state.unsupervised.config, previous);
});

test("page execution locks prevent duplicate submissions and restore controls", async () => {
  const state = createParadigmState({ unsupervised: {} }).unsupervised;
  const button = { disabled: false, textContent: "Run Selected Algorithms" };
  let release;
  let calls = 0;
  const pending = new Promise((resolve) => { release = resolve; });
  const first = runWithLock(state, button, "Running algorithms…", "Run Selected Algorithms", async () => {
    calls += 1;
    await pending;
  });

  assert.equal(button.disabled, true);
  assert.equal(button.textContent, "Running algorithms…");
  assert.equal(await runWithLock(state, button, "Running algorithms…", "Run Selected Algorithms", () => {
    calls += 1;
  }), false);
  release();
  assert.equal(await first, true);
  assert.equal(calls, 1);
  assert.equal(state.running, false);
  assert.equal(button.disabled, false);
  assert.equal(button.textContent, "Run Selected Algorithms");
});
