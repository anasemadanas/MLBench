import assert from "node:assert/strict";
import test from "node:test";
import {
  availableConfigurationAlgorithms,
  configurationCopyLabel,
  copyConfigurationSearchSpace,
  createConfigurationInstance,
  defaultSelectedAlgorithmIds,
  defaultConfigurationParameters,
  duplicateConfigurationInstance,
  removeConfigurationInstance,
  removeConfigurationSearchSpace,
  removeSelectionVariantInstances,
} from "../static/js/utils/configuration-instances.mjs";
import { readFile } from "node:fs/promises";

let idCounter = 0;
const nextId = () => `cfg_test_${++idCounter}`;

function catalog() {
  return [
    { id: "ridge_regression", name: "Ridge Regression", availability: "available" },
    { id: "gaussian_process_reg", name: "Gaussian Process Regressor", availability: "available" },
    { id: "retired", availability: "unavailable" },
  ];
}

test("Add removes an estimator from candidates and Remove restores it without changing selection", () => {
  const selected = ["ridge_regression", "gaussian_process_reg"];
  let instances = [];
  assert.deepEqual(availableConfigurationAlgorithms(catalog(), selected, instances).map((item) => item.id), selected);
  instances = [createConfigurationInstance("ridge_regression", { solver: "svd" }, nextId)];
  assert.deepEqual(availableConfigurationAlgorithms(catalog(), selected, instances).map((item) => item.id), ["gaussian_process_reg"]);
  instances = removeConfigurationInstance(instances, instances[0].instance_id);
  assert.deepEqual(availableConfigurationAlgorithms(catalog(), selected, instances).map((item) => item.id), selected);
  assert.deepEqual(selected, ["ridge_regression", "gaussian_process_reg"]);
});

test("Duplicate creates a stable independent instance while preserving parameters and label", () => {
  const source = createConfigurationInstance("ridge_regression", { solver: "svd", search: { alpha: [0.1, 1] } }, nextId);
  source.label = "SVD variant";
  const copy = duplicateConfigurationInstance(source, nextId);
  assert.notEqual(copy.instance_id, source.instance_id);
  assert.equal(copy.algorithm_id, source.algorithm_id);
  assert.equal(copy.label, "SVD variant copy");
  assert.deepEqual(copy.parameters, source.parameters);
  copy.parameters.search.alpha.push(10);
  assert.deepEqual(source.parameters.search.alpha, [0.1, 1]);
  assert.deepEqual(availableConfigurationAlgorithms(catalog(), [source.algorithm_id], [source, copy]), []);
});

test("duplicate names stay readable and gain unique copy numbers", () => {
  const first = { algorithm_id: "adaboost_clf", label: "AdaBoost Classifier copy" };
  const second = { algorithm_id: "adaboost_clf", label: "AdaBoost Classifier copy 2" };
  assert.equal(configurationCopyLabel("AdaBoost Classifier copy copy", [first, second], "adaboost_clf"), "AdaBoost Classifier copy 3");
  const original = createConfigurationInstance("adaboost_clf", {}, nextId);
  original.label = "AdaBoost Classifier";
  const copy = duplicateConfigurationInstance(original, nextId, [first, second]);
  assert.equal(copy.label, "AdaBoost Classifier copy 3");
});

test("standalone additional configuration panel is removed while saved instances and high-cost workflow remain", async () => {
  const app = await readFile(new URL("../static/js/app.js", import.meta.url), "utf8");
  assert.match(app, /state\.algorithmInstances = Array\.isArray\(config\.algorithm_instances\)/);
  assert.match(app, /const instances = structuredClone\(state\.algorithmInstances\)/);
  assert.match(app, /createAlgorithmVariantInstance\(algorithm/);
  assert.match(app, /selection_variant_key/);
  assert.match(app, /copyConfigurationSearchSpace\(spaces, sourceId, instance\.algorithm_id, instance\.instance_id\)/);
  assert.match(app, /removeInstanceSearchSpaces\(\[existing\]\)/);
  assert.match(app, /cost_metadata\?\.level !== "intrinsic"/);
  assert.match(app, /cost_metadata\?\.level === "intrinsic"/);
  assert.match(app, /defaultSelectedAlgorithmIds\(currentAlgorithms\(\)\)/);
  const html = await readFile(new URL("../static/index.html", import.meta.url), "utf8");
  assert.doesNotMatch(html, /Additional configurations|configurationInstancesTitle|configurationInstances"/i);
  assert.match(html, /id="highCostSection"/);
  assert.match(html, /id="highCostAlgorithmArea"/);
  assert.match(app, /algorithm_instances/);
});


test("search spaces are copied into independent instance keys and removed with the instance", () => {
  const spaces = { ridge_regression: { alpha: [0.1, 1] }, cfg_original: { alpha: [2, 3] } };
  const added = copyConfigurationSearchSpace(spaces, "", "ridge_regression", "cfg_added");
  assert.deepEqual(added.cfg_added, { alpha: [0.1, 1] });
  const copied = copyConfigurationSearchSpace(added, "cfg_original", "ridge_regression", "cfg_duplicate");
  assert.deepEqual(copied.cfg_duplicate, { alpha: [2, 3] });
  copied.cfg_duplicate.alpha.push(4);
  assert.deepEqual(copied.cfg_original.alpha, [2, 3]);
  const removed = removeConfigurationSearchSpace(copied, "cfg_duplicate");
  assert.equal(Object.hasOwn(removed, "cfg_duplicate"), false);
  assert.deepEqual(removed.cfg_original.alpha, [2, 3]);
});


test("Add starts from estimator catalog defaults independently of edited primary values", () => {
  const algorithm = { id: "ridge_regression", parameters: { solver: "auto", alpha: 1 } };
  const defaults = defaultConfigurationParameters(algorithm);
  const instance = createConfigurationInstance(algorithm.id, defaults, nextId);
  algorithm.parameters.alpha = 9;
  assert.deepEqual(instance.parameters, { solver: "auto", alpha: 1 });
});

test("Select All retains only ordinary defaults and removes selected parameter modes", () => {
  const catalog = [
    { id: "logistic_regression", availability: "available" },
    { id: "gaussian_process_reg", availability: "available", cost_metadata: { exclude_from_automatic_selection: true } },
    { id: "unavailable", availability: "unavailable" },
  ];
  assert.deepEqual(defaultSelectedAlgorithmIds(catalog), ["logistic_regression"]);
  const saved = { instance_id: "cfg_saved12", algorithm_id: "ridge_regression", label: "Saved", parameters: { solver: "svd" } };
  const variant = { instance_id: "cfg_variant12", algorithm_id: "ridge_regression", selection_variant_key: "ridge:solver:svd", parameters: { solver: "svd" } };
  assert.deepEqual(removeSelectionVariantInstances([saved, variant]), [saved]);
});

test("variant change and duplication handlers preserve the active dataset and column roles", async () => {
  const { runInNewContext } = await import("node:vm");
  const { createAlgorithmVariantInstance } = await import("../static/js/utils/algorithm-selection.mjs");
  const app = await readFile(new URL("../static/js/app.js", import.meta.url), "utf8");
  const algorithm = { id: "logistic_regression", name: "Logistic Regression",
    parameters: { solver: "auto", C: 1 }, parameter_schema: { solver: { options: ["auto", "lbfgs", "saga"] } } };
  const roles = { x: "num", label: "target_clf" };
  const state = { selected: [], algorithmInstances: [], algorithmParams: {}, task: "classification",
    datasetId: "existing-dataset", roles };
  const area = { querySelectorAll: () => [] };
  let serial = 0;
  const confirmations = [];
  const fixture = {
    state, confirm: (message) => { confirmations.push(message); return true; }, prompt: () => "SAGA tuned",
    canonicalConfiguration: (value) => JSON.stringify(value), currentAlgorithms: () => [algorithm], $: (id) => id === "algorithmSelectionArea" ? area : { classList: { toggle() {} } },
    renderAlgorithmFamilies() {}, updateSelectedConfigurationCount() {}, updateEvaluationControls() {}, updateWorkloadEstimate() {},
    createAlgorithmVariantInstance, duplicateConfigurationInstance, removeConfigurationInstance, removeInstanceSearchSpaces() {},
    addAlgorithmInstance: (instance) => state.algorithmInstances.push(instance),
    newConfigurationInstanceId: () => "cfg_fixture_" + ++serial,
    showMessage: (message) => assert.fail(message),
  };
  runInNewContext(app.slice(app.indexOf("function renderAlgorithms()"), app.indexOf("function updateSelectedConfigurationCount()")) + "\nrenderAlgorithms();", fixture);
  const row = (solver) => ({
    checked: true, matches: (selector) => selector === "[data-selection-variant]",
    dataset: { variantAlgorithm: algorithm.id, variantParameter: "solver", variantValue: JSON.stringify(solver),
      variantKey: algorithm.id + ':solver:' + JSON.stringify(solver) },
  });
  const lbfgs = row("lbfgs");
  const saga = row("saga");
  area.onchange({ target: lbfgs });
  area.onchange({ target: saga });
  area.onchange({ target: saga });
  assert.deepEqual(state.algorithmInstances.map((item) => item.parameters.solver), ["lbfgs", "saga"]);
  const original = state.algorithmInstances[1];
  const button = { dataset: { duplicateVariant: saga.dataset.variantKey }, closest: () => null,
    parentElement: { querySelector: () => null } };
  area.onclick({ target: { closest: (selector) => selector === "[data-duplicate-configuration]" ? button : null } });
  const copy = state.algorithmInstances[2];
  assert.notEqual(copy.instance_id, original.instance_id);
  assert.match(confirmations[0], /same effective parameters and search space/);
  assert.equal(copy.selection_variant_key, undefined);
  assert.equal(copy.parameters.solver, "saga");
  area.onclick({ target: { closest: (selector) => selector === "[data-rename-configuration]"
    ? { dataset: { renameConfiguration: copy.instance_id } } : null } });
  assert.equal(copy.label, "SAGA tuned");
  assert.equal(state.algorithmInstances.find((item) => item.instance_id === copy.instance_id), copy);
  area.onclick({ target: { closest: (selector) => selector === "[data-delete-configuration]"
    ? { dataset: { deleteConfiguration: copy.instance_id } } : null } });
  assert.match(confirmations[1], /Delete configuration/);
  assert.equal(state.algorithmInstances.some((item) => item.instance_id === copy.instance_id), false);
  lbfgs.checked = false;
  area.onchange({ target: lbfgs });
  assert.deepEqual(state.algorithmInstances.map((item) => item.instance_id), [original.instance_id]);
  assert.equal(state.datasetId, "existing-dataset");
  assert.strictEqual(state.roles, roles);
});
