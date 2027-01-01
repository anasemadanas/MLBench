import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

test("algorithm catalog callers share one request and JSON export stays local", async () => {
  const source = await readFile(new URL("../static/js/api/benchmark-api.js", import.meta.url), "utf8");
  const moduleUrl = new URL(`../static/js/api/benchmark-api.js?test=shared-${Date.now()}`, import.meta.url).href;
  const previousFetch = globalThis.fetch;
  let requestCount = 0;
  globalThis.fetch = async () => {
    requestCount += 1;
    return new Response(JSON.stringify({ algorithms: [{ id: "knn" }] }), {
      headers: { "Content-Type": "application/json" },
    });
  };
  try {
    const api = await import(moduleUrl);
    const [first, second] = await Promise.all([api.algorithms(), api.algorithms()]);
    assert.equal(requestCount, 1);
    assert.strictEqual(first, second);

    const response = await api.exportParadigmFile("self_supervised", "config", {
      algorithms: ["linear_autoencoder"],
      label: "données",
    });
    const text = await response.text();
    assert.equal(requestCount, 1);
    assert.equal(response.headers.get("content-type"), "application/json");
    assert.equal(
      response.headers.get("content-disposition"),
      'attachment; filename="self_supervised_config.json"',
    );
    assert.deepEqual(JSON.parse(text), {
      algorithms: ["linear_autoencoder"],
      label: "données",
      learning_paradigm: "self_supervised",
      schema_version: "1.0",
    });
    assert.match(text, /\n  "algorithms"/);
    await assert.rejects(
      api.exportParadigmFile("supervised", "config", { value: Number.NaN }),
      /finite numbers/,
    );
    await assert.rejects(
      api.exportParadigmFile("supervised", "config", { algorithms: ["ransac_reg"], algorithm_params: { ransac_reg: { max_trials: Number.POSITIVE_INFINITY } } }),
      /finite numbers/,
    );
    const ransacExport = await api.exportParadigmFile("supervised", "config", {
      algorithms: ["ransac_reg"], algorithm_params: { ransac_reg: { max_trials: 37, min_samples: null } },
    });
    assert.deepEqual(JSON.parse(await ransacExport.text()).algorithm_params, {
      ransac_reg: { max_trials: 37, min_samples: null },
    });
  } finally {
    globalThis.fetch = previousFetch;
  }
});

test("dataset editor request uses one GET with include_data=true and the active paradigm/id", async () => {
  const source = await readFile(new URL("../static/js/api/benchmark-api.js", import.meta.url), "utf8");
  const moduleUrl = new URL(`../static/js/api/benchmark-api.js?test=dataset-${Date.now()}`, import.meta.url).href;
  const previousFetch = globalThis.fetch;
  const requests = [];
  globalThis.fetch = async (url, options) => {
    requests.push({ url, options });
    return new Response(JSON.stringify({ dataset_id: "dataset-123", editor_data: { columns: ["x"], rows: [[1]] }, preview: { rows: 1 } }), { headers: { "Content-Type": "application/json" } });
  };
  try {
    const api = await import(moduleUrl);
    const result = await api.getDataset("dataset-123", "semi_supervised", { includeData: true });
    assert.equal(result.dataset_id, "dataset-123");
    assert.equal(requests.length, 1);
    assert.equal(requests[0].url, "/api/paradigms/semi_supervised/datasets/dataset-123?include_data=true");
    assert.equal(requests[0].options.credentials, "same-origin");
  } finally {
    globalThis.fetch = previousFetch;
  }
});

test("benchmark report defers artifact requests until a tree section is near view", async () => {
  const source = await readFile(new URL("../static/js/benchmark-report-page.js", import.meta.url), "utf8");
  const start = source.indexOf("async function loadVisualizationData() {");
  const end = source.indexOf("\nfunction render()", start);
  const inventory = source.slice(start, end);
  assert.doesNotMatch(inventory, /fetchTree\(/);
  assert.match(source, /new IntersectionObserver/);
  assert.match(source, /rootMargin: "250px"/);
  assert.match(source, /const treeRequests = new Map\(\)/);
});

test("API errors identify the actual method and endpoint without exposing request data", async () => {
  const moduleUrl = new URL(`../static/js/api/benchmark-api.js?test=error-context-${Date.now()}`, import.meta.url).href;
  const previousFetch = globalThis.fetch;
  const previousDocument = globalThis.document;
  globalThis.document = { cookie: "mlbench_csrf=test-token" };
  globalThis.fetch = async () => new Response(JSON.stringify({ error: "Method not allowed." }), {
    status: 405, statusText: "Method Not Allowed", headers: { "Content-Type": "application/json" },
  });
  try {
    const api = await import(moduleUrl);
    await assert.rejects(api.postJson("/api/example", { secret: "hidden" }), (error) => {
      assert.match(error.message, /Method not allowed/);
      assert.equal(error.status, 405);
      assert.equal(error.method, "POST");
      assert.equal(error.url, "/api/example");
      assert.doesNotMatch(error.message, /hidden/);
      return true;
    });
  } finally {
    globalThis.fetch = previousFetch;
    if (previousDocument === undefined) delete globalThis.document;
    else globalThis.document = previousDocument;
  }
});

test("dataset and job requests reject null and malformed responses with safe messages", async () => {
  const fetchBefore = globalThis.fetch;
  const documentBefore = globalThis.document;
  globalThis.document = { cookie: "mlbench_csrf=test-token" };
  const api = await import("../static/js/api/benchmark-api.js");
  try {
    for (const body of ["null", "<html>", '{"error":null}', '{"error":{}}']) {
      globalThis.fetch = async () => new Response(body, { status: 404 });
      await assert.rejects(api.getDataset("expired"), { message: /server rejected/, status: 404 });
    }
    globalThis.fetch = async () => new Response("null");
    await assert.rejects(api.getDataset("missing"), /invalid response/);
    globalThis.fetch = async () => Response.json({ job: null });
    await assert.rejects(api.submitBackgroundJob("supervised", { dataset_id: "active" }), /valid job ID/);
  } finally {
    globalThis.fetch = fetchBefore;
    globalThis.document = documentBefore;
  }
});

test("Run waits for a pending saved dataset and uses the returned ID without reupload", async () => {
  const { runInNewContext } = await import("node:vm");
  const app = await readFile(new URL("../static/js/app.js", import.meta.url), "utf8");
  const state = { roles: {}, selected: ["svm"], algorithmInstances: [], task: "classification" };
  const messages = [];
  let resolveDataset;
  let requests = 0;
  const sandbox = {
    state, datasetMutationSequence: 0, taskSequence: 0, ROLE_OPTIONS: [["num"], ["target_clf"]],
    localStorage: { getItem: (key) => key.endsWith("Id") ? "saved-id" : '{"roles":{"x":"num","y":"target_clf"}}' },
    getDataset: (id) => {
      assert.equal(id, "saved-id");
      requests++;
      return new Promise((resolve) => { resolveDataset = resolve; });
    },
    showMessage: (message) => messages.push(message),
    supervisedDatasetWorkspace: { hasUnsavedChanges: () => false },
    renderColumns() {}, showDatasetPreview() {}, persistDatasetSession() {},
    $: () => ({ value: "holdout" }),
  };
  const restore = app.slice(app.indexOf("async function restoreDatasetSession()"), app.indexOf("function showDatasetPreview("));
  const gate = app.slice(app.indexOf("async function runBenchmarkFlow()"), app.indexOf('  if (!state.selected.length && !state.algorithmInstances.length) return showMessage'));
  runInNewContext(restore + gate + "\n return state.datasetId; }\nthis.restore = restoreDatasetSession; this.gate = runBenchmarkFlow;", sandbox);
  const pending = sandbox.restore();
  await sandbox.gate();
  assert.match(messages.at(-1), /finish loading/);
  resolveDataset({ dataset_id: "saved-id", columns: [{ name: "x" }, { name: "y" }], rows: 40, filename: "saved.csv" });
  await pending;
  assert.equal(await sandbox.gate(), "saved-id");
  assert.deepEqual(Object.entries(state.roles), [["x", "num"], ["y", "target_clf"]]);
  assert.equal(requests, 1);
  assert.equal(state.file, null);
});

test("Run submits classification and regression roles with the existing dataset and renders background results", async () => {
  const { runInNewContext } = await import("node:vm");
  const app = await readFile(new URL("../static/js/app.js", import.meta.url), "utf8");
  const flow = app.slice(app.indexOf("async function runBenchmarkFlow()"), app.indexOf('$("csvFile").addEventListener'));
  for (const task of ["classification", "regression"]) {
    const requests = [], rendered = [], messages = [];
    const state = { task, roles: { x: "num", y: task === "classification" ? "target_clf" : "target_reg" },
      selected: [task === "classification" ? "knn" : "knn_reg"], algorithmInstances: [], datasetId: "existing-id",
      columnInfo: [{ name: "x" }, { name: "y" }], datasetInfo: { total_rows: 40, filename: "sample.csv" },
      workloadEstimate: { fitUnits: 1, exceedsLimit: false, overSoftLimit: false, warnings: [] }, workloadLimits: {}, runPending: false };
    const elements = new Map();
    const sandbox = { state, datasetMutationSequence: 0, runSequence: 0, activeRunController: null,
      supervisedDatasetWorkspace: { hasUnsavedChanges: () => false },
      $: (id) => { if (!elements.has(id)) elements.set(id, { value: id === "evaluationMethod" ? "holdout" : "", classList: { add() {}, remove() {} } }); return elements.get(id); },
      updateRowLimitControl: () => "", targetRecommendation: () => null,
      buildConfig: () => ({ task, roles: structuredClone(state.roles), algorithms: state.selected, evaluation_method: "holdout" }),
      validateDatasetConfiguration: () => ({ errors: [], warnings: [], recommendations: [] }), currentAlgorithms: () => [],
      canonicalConfiguration: () => "same", configurationDigest: async () => "digest", clearResultViews() {},
      showMessage: (message) => messages.push(message), AbortController, JSON, structuredClone,
      submitBackgroundJob: async (operation, payload) => { requests.push({ operation, payload }); return { job: { job_id: "job-1" } }; },
      waitForBackgroundResult: async () => ({ status: "completed", result: { models: [{ name: "KNN" }] } }), getBackgroundJob() {},
      sessionStorage: { setItem() {} }, resultsRenderer: { renderResults: (result) => rendered.push(result) }, storeCurrentDashboardResult() {},
    };
    runInNewContext(flow + "\nthis.runFlow = runBenchmarkFlow;", sandbox);
    await sandbox.runFlow();
    await sandbox.runFlow();
    assert.equal(requests.length, 2);
    assert.equal(requests[0].payload.dataset_id, "existing-id");
    assert.deepEqual(requests[0].payload.config.roles, state.roles);
    assert.equal(rendered.length, 2);
    assert.match(messages.at(-1), /completed/i);
  }
});
