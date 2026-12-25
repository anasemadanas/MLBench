import { preview as previewDataset, benchmark as runPythonBenchmark, getDataset, health, algorithms as fetchAlgorithms, postJson, validateParadigmImport, exportParadigmFile } from "./api/benchmark-api.js";
import { escapeHtml, metric } from "./utils/formatters.js";
import { downloadResponse } from "./utils/downloads.js";
import { createSupervisedResultsRenderer } from "./supervised-results.mjs";
import { isValidConfusionMatrix, confusionMatrixFor } from "./utils/model-normalizers.js";
import { algorithmIdentifier, findModelByAlgorithmId } from "./utils/algorithm-association.mjs";
import { benchmarkOutcome } from "./utils/benchmark-outcome.mjs";
import { isSupportedDatasetFile } from "./utils/file-types.js";
import { algorithmsForParadigm as catalogAlgorithmsForParadigm, readAlgorithmParameters, renderAlgorithmFamilies, selectedAlgorithmIds } from "./utils/algorithm-selection.mjs";

const ROLE_OPTIONS = [
  ["num", "Feature · Numeric (num)"],
  ["cat", "Feature · Categorical (cat)"],
  ["drop", "Ignore column (drop)"],
  ["target_clf", "Target · Classification"],
  ["target_reg", "Target · Regression"]
];

const state = {
  file: null,
  datasetId: null,
  uploadPending: false,
  runPending: false,
  headers: [],
  columnInfo: [],
  datasetInfo: null,
  sample: [],
  roles: {},
  task: "classification",
  selected: [],
  algorithmParams: {},
  result: null,
  importedConfigExtras: {},
  algorithms: { classification: [], regression: [] }
};

let runSequence = 0;
let taskSequence = 0;
let datasetMutationSequence = 0;
let activeRunController = null;

const $ = (id) => document.getElementById(id);

function showMessage(message, tone = "info") {
  const banner = $("statusBanner");
  const textEl = $("runMessage");
  if (!message) {
    banner.classList.add("hidden");
    textEl.textContent = "";
    return;
  }

  banner.classList.remove(
    "hidden",
    "bg-sky-500/10", "border-sky-500/30", "text-sky-200",
    "bg-emerald-500/10", "border-emerald-500/30", "text-emerald-200",
    "bg-amber-500/10", "border-amber-500/30", "text-amber-200",
    "bg-rose-500/10", "border-rose-500/30", "text-rose-200"
  );

  if (tone === "success") {
    banner.classList.add("bg-emerald-500/10", "border-emerald-500/30", "text-emerald-200");
  } else if (tone === "warn") {
    banner.classList.add("bg-amber-500/10", "border-amber-500/30", "text-amber-200");
  } else if (tone === "error") {
    banner.classList.add("bg-rose-500/10", "border-rose-500/30", "text-rose-200");
  } else {
    banner.classList.add("bg-sky-500/10", "border-sky-500/30", "text-sky-200");
  }
  textEl.textContent = message;
}

function formatTime(value) {
  if (value === null || value === undefined || value === "" || !Number.isFinite(Number(value))) return "—";
  const seconds = Number(value);
  return seconds < 1 ? `${(seconds * 1000).toFixed(2)} ms` : `${seconds.toFixed(2)} s`;
}

function detailMetric(value) {
  return value === null || value === undefined || value === "" ? "—" : metric(value);
}

function formatMeanStd(value, std, percentage = false, digits = 3) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "—";
  const mean = Number(value);
  const format = (number) => percentage ? `${(number * 100).toFixed(2)}%` : Number(number).toFixed(digits);
  if (std === null || std === undefined || !Number.isFinite(Number(std))) return format(mean);
  return `${format(mean)} ± ${format(Number(std))}`;
}

const resultsRenderer = createSupervisedResultsRenderer({
  state,
  $,
  escapeHtml,
  metric,
  isValidConfusionMatrix,
  confusionMatrixFor,
  algorithmIdentifier,
  findModelByAlgorithmId,
  algorithmName,
  formatTime,
  detailMetric,
  formatMeanStd,
  showMessage,
  Chart: globalThis.Chart,
});

async function checkServer() {
  const badge = $("serverStatus");
  try {
    await health();
    badge.textContent = "Server connected";
    badge.className = "inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold bg-emerald-500/15 text-emerald-300 border border-emerald-500/30";
  } catch {
    badge.textContent = "Server unavailable";
    badge.className = "inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold bg-rose-500/15 text-rose-300 border border-rose-500/30";
  }
}

function currentAlgorithms() {
  return state.algorithms[state.task] || [];
}

function algorithmName(id) {
  for (const algorithms of Object.values(state.algorithms)) {
    const match = algorithms.find((algorithm) => algorithm.id === id);
    if (match) return match.name;
  }
  return id;
}

function persistDatasetSession() {
  if (!state.datasetId) return;
  try {
    localStorage.setItem("mlBenchmarkDatasetId", state.datasetId);
    localStorage.setItem("mlBenchmarkDatasetState", JSON.stringify({ task: state.task, roles: state.roles }));
  } catch {
    showMessage("The dataset is saved on the server, but browser storage is unavailable; refresh restoration may not work.", "warn");
  }
}

async function restoreDatasetSession() {
  const datasetSequenceAtStart = datasetMutationSequence;
  const taskSequenceAtStart = taskSequence;
  let datasetId;
  try { datasetId = localStorage.getItem("mlBenchmarkDatasetId"); } catch { return; }
  if (!datasetId) return;
  try {
    const preview = await getDataset(datasetId);
    if (datasetSequenceAtStart !== datasetMutationSequence) return;
    const saved = JSON.parse(localStorage.getItem("mlBenchmarkDatasetState") || "{}");
    if (taskSequenceAtStart === taskSequence && ["classification", "regression"].includes(saved.task)) setTask(saved.task);
    state.file = null;
    state.datasetId = preview.dataset_id;
    state.headers = preview.columns.map((column) => column.name);
    state.columnInfo = preview.columns || [];
    state.datasetInfo = { filename: preview.filename, total_rows: preview.total_rows ?? preview.rows, total_columns: preview.total_columns ?? preview.columns.length, missing_values: preview.missing_values };
    state.sample = preview.sample || [];
    const allowedRoles = new Set(ROLE_OPTIONS.map(([role]) => role));
    state.roles = Object.fromEntries(Object.entries(saved.roles || {}).filter(([column, role]) => state.headers.includes(column) && allowedRoles.has(role)));
    const matchingTarget = state.task === "classification" ? "target_clf" : "target_reg";
    const targets = Object.entries(state.roles).filter(([, role]) => role === "target_clf" || role === "target_reg");
    if (targets.length !== 1 || targets[0][1] !== matchingTarget) autoDetectRoles();
    else renderColumns();
    showDatasetPreview(preview);
    persistDatasetSession();
    showMessage(`Restored "${preview.filename}" from this browser's saved dataset.`, "success");
  } catch (err) {
    if (datasetSequenceAtStart !== datasetMutationSequence) return;
    if (err.status === 404) {
      try { localStorage.removeItem("mlBenchmarkDatasetId"); localStorage.removeItem("mlBenchmarkDatasetState"); } catch { /* storage may be unavailable */ }
      clearDatasetState(false);
      showMessage("The previously saved dataset is no longer available. Upload it again to continue.", "warn");
    } else {
      showMessage(`Could not restore the saved dataset: ${err.message}`, "error");
    }
  }
}

function showDatasetPreview(preview) {
  $("datasetMeta").textContent = `Active Source: ${preview.filename} (${preview.rows} rows, ${preview.total_columns ?? preview.columns.length} columns)`;
  const summary = $("datasetSummary");
  summary.classList.remove("hidden");
  summary.innerHTML = `
    <span class="px-3 py-1 rounded-full text-xs font-semibold bg-sky-500/15 text-sky-300 border border-sky-500/30">${escapeHtml(preview.filename)}</span>
    <span class="px-3 py-1 rounded-full text-xs font-semibold bg-slate-800 text-slate-200 border border-slate-700">${escapeHtml(preview.format)} | ${preview.rows} rows | ${preview.total_columns ?? preview.columns.length} cols</span>
    <span class="px-3 py-1 rounded-full text-xs font-semibold bg-amber-500/15 text-amber-300 border border-amber-500/30">${preview.missing_values} missing</span>
  `;
}

async function refreshAlgorithms() {
  const data = await fetchAlgorithms();
  const all = data.algorithms || [];
  state.algorithms = {};
  for (const task of ["classification", "regression"]) state.algorithms[task] = catalogAlgorithmsForParadigm(all, "supervised", task);
  state.selected = currentAlgorithms().filter((item) => item.availability !== "unavailable").map((item) => item.id);
  renderAlgorithms();
}

function detectHint(header, sample) {
  const column = state.columnInfo.find((item) => item.name === header);
  if (column) {
    return { hint: column.detected_type || "Categorical", role: column.detected_type === "Numeric" ? "num" : "cat" };
  }
  const values = sample.map((row) => row[header]).filter((v) => v !== null && v !== undefined && String(v).trim() !== "");
  if (!values.length) return { hint: "empty", role: "drop" };
  const numericCount = values.filter((v) => Number.isFinite(Number(v))).length;
  const ratio = numericCount / values.length;
  const uniq = new Set(values.map((v) => String(v).trim())).size;
  if (ratio >= 0.9) return { hint: `numeric (${uniq} unique)`, role: "num" };
  return { hint: `categorical (${uniq} unique)`, role: "cat" };
}

function renderDatasetSummary() {
  const rowLimitError = updateRowLimitControl();
  $("rowLimitMessage").textContent = rowLimitError;
  const area = $("datasetStats");
  if (!state.datasetInfo) { area.innerHTML = ""; return; }
  const targetEntry = Object.entries(state.roles).find(([, role]) => role === "target_clf" || role === "target_reg");
  const target = targetEntry?.[0] || "Not assigned";
  const targetRole = targetEntry?.[1];
  const targetColumn = state.columnInfo.find((column) => column.name === target);
  const featureCount = Object.values(state.roles).filter((role) => role === "num" || role === "cat").length;
  let status = "Ready to benchmark";
  if (!targetEntry) status = "Assign a target";
  else if ((state.task === "classification" && targetRole !== "target_clf") || (state.task === "regression" && targetRole !== "target_reg")) status = "Target task mismatch";
  else if (!featureCount) status = "Assign at least one feature";
  else if ((state.task === "regression" ? targetColumn?.numeric_value_count : state.datasetInfo.total_rows - (targetColumn?.missing_values || 0)) < 4) status = "Fewer than 4 valid target rows";
  else if (state.task === "classification" && ((targetColumn?.non_missing_unique_count || 0) < 2 || (targetColumn?.minimum_class_count || 0) < 2)) status = "Insufficient class samples";
  const cards = [
    ["Total rows", state.datasetInfo.total_rows], ["Total columns", state.datasetInfo.total_columns],
    ["Features", featureCount], ["Missing values", state.datasetInfo.missing_values],
    ["Target", target], ["Task / Status", `${state.task} · ${status}`]
  ];
  area.innerHTML = cards.map(([label, value]) => `<div class="rounded-xl border border-slate-800 bg-slate-950/60 px-3 py-2 min-w-0"><div class="text-[10px] uppercase tracking-wide text-slate-500">${escapeHtml(label)}</div><div class="mt-1 truncate text-xs font-semibold text-slate-200" title="${escapeHtml(value)}">${escapeHtml(value)}</div></div>`).join("");
}

function autoDetectRoles() {
  if (!state.headers.length) return;
  const targetRole = state.task === "classification" ? "target_clf" : "target_reg";
  state.roles = {};
  state.headers.forEach((header, idx) => {
    if (idx === state.headers.length - 1) {
      state.roles[header] = targetRole;
    } else {
      state.roles[header] = detectHint(header, state.sample).role;
    }
  });
  renderColumns();
  persistDatasetSession();
  showMessage("Auto-detected column types and assigned the last column as target.", "info");
}

async function handleDatasetUpload(file) {
  if (!file) {
    showMessage("Choose a dataset file to upload.", "warn");
    return;
  }
  const uploadSequence = ++datasetMutationSequence;
  state.uploadPending = true;
  cancelActiveBenchmark();
  clearResultViews();
  if (!isSupportedDatasetFile(file.name)) {
    clearDatasetState();
    showMessage(`Unsupported file format for "${file.name}". Choose a CSV, JSON, TXT, or XLSX dataset.`, "error");
    return;
  }
  showMessage(`Uploading "${file.name}"…`, "info");
  try {
    const preview = await previewDataset(file, "supervised");
    if (uploadSequence !== datasetMutationSequence) return;
    if (!preview || !Array.isArray(preview.columns) || !preview.columns.length || !preview.dataset_id) {
      throw new Error("The server response did not include a valid dataset ID and column list.");
    }
    state.uploadPending = false;
    state.file = file;
    state.datasetId = preview.dataset_id || null;
    state.headers = preview.columns.map((c) => c.name);
    state.columnInfo = preview.columns || [];
    state.datasetInfo = { filename: preview.filename, total_rows: preview.total_rows ?? preview.rows, total_columns: preview.total_columns ?? preview.columns.length, missing_values: preview.missing_values };
    state.sample = preview.sample || [];

    showDatasetPreview(preview);
    autoDetectRoles();
    persistDatasetSession();
    $("csvFile").value = "";
    showMessage(`Dataset uploaded successfully: "${preview.filename || file.name}" (${preview.rows} rows, ${state.headers.length} columns).`, "success");
  } catch (err) {
    if (uploadSequence !== datasetMutationSequence) return;
    state.uploadPending = false;
    clearDatasetState();
    showMessage(err.message || "Failed to preview dataset.", "error");
  }
}

function clearDatasetState(clearStorage = true) {
  datasetMutationSequence += 1;
  state.uploadPending = false;
  cancelActiveBenchmark();
  clearResultViews();
  state.file = null;
  state.datasetId = null;
  state.headers = [];
  state.columnInfo = [];
  state.datasetInfo = null;
  state.sample = [];
  state.roles = {};
  $("csvFile").value = "";
  $("datasetSummary").classList.add("hidden");
  $("datasetMeta").textContent = "No dataset selected. Upload a CSV, JSON, TXT, or XLSX file.";
  if (clearStorage) {
    try { localStorage.removeItem("mlBenchmarkDatasetId"); localStorage.removeItem("mlBenchmarkDatasetState"); } catch { /* storage may be unavailable */ }
  }
  renderColumns();
}

function renderColumns() {
  renderDatasetSummary();
  const area = $("columnArea");
  if (!state.headers.length) {
    area.className = "rounded-xl border border-slate-800 bg-slate-950/50 p-6 text-center text-sm text-slate-400";
    area.textContent = "Upload a dataset to inspect sample values and assign each column's role.";
    return;
  }

  area.className = "block w-full overflow-x-auto rounded-xl border border-slate-800";
  area.innerHTML = `
    <table class="w-full text-left border-collapse text-sm">
      <thead class="bg-slate-950/80 text-slate-300 text-xs uppercase tracking-wider border-b border-slate-800">
        <tr>
          <th class="py-3 px-4">Column</th>
          <th class="py-3 px-4">Detected Type</th>
          <th class="py-3 px-4">Assigned Role</th>
          <th class="py-3 px-4">Values</th>
        </tr>
      </thead>
      <tbody class="divide-y divide-slate-800/80">
        ${state.headers.map((header, idx) => {
          const details = state.columnInfo.find((item) => item.name === header) || {};
          const samples = (details.distinct_values || state.sample.slice(0, 3).map((r) => r[header] ?? "(missing)")).join(" · ") + (details.distinct_values_truncated ? " · …" : "");
          const info = detectHint(header, state.sample);
          const role = state.roles[header] || info.role;
          return `
            <tr class="hover:bg-slate-800/40 transition">
              <td class="py-3 px-4 font-semibold text-white max-w-48 truncate" title="${escapeHtml(header)}">${escapeHtml(header)}</td>
              <td class="py-3 px-4 text-xs text-slate-300">${escapeHtml(details.detected_type || info.hint)}</td>
              <td class="py-3 px-4">
                <select data-col="${escapeHtml(header)}" class="bg-slate-950 border border-slate-700 rounded-lg px-3 py-1.5 text-xs font-semibold text-sky-300 focus:outline-none focus:border-sky-500">
                  ${ROLE_OPTIONS.map(([val, lbl]) => `<option value="${val}" ${val === role ? "selected" : ""}>${lbl}</option>`).join("")}
                </select>
              </td>
              <td class="py-3 px-4 font-mono text-xs text-slate-300 max-w-sm truncate" title="${escapeHtml(samples)}">${escapeHtml(samples || "(no values)")}</td>
            </tr>
          `;
        }).join("")}
      </tbody>
    </table>
  `;

  area.querySelectorAll("select").forEach((sel) => {
    sel.addEventListener("change", (e) => {
      const column = e.target.dataset.col;
      const role = e.target.value;
      if (role === "target_clf" || role === "target_reg") {
        const task = role === "target_clf" ? "classification" : "regression";
        if (state.task !== task) setTask(task);
        Object.keys(state.roles).forEach((name) => {
          if (name !== column && (state.roles[name] === "target_clf" || state.roles[name] === "target_reg")) {
            state.roles[name] = detectHint(name, state.sample).role;
          }
        });
      }
      state.roles[column] = role;
      renderColumns();
      persistDatasetSession();
    });
  });
}

function renderAlgorithms() {
  renderAlgorithmFamilies($("algorithmArea"), currentAlgorithms(), {
    paradigm: "supervised",
    category: state.task,
    selected: state.selected,
    parameterValues: state.algorithmParams,
  });
  $("algorithmArea").onchange = () => {
    state.selected = selectedAlgorithmIds($("algorithmArea"));
    $("selectedCount").textContent = `${state.selected.length} selected`;
    updateEvaluationControls();
  };
  $("algorithmArea").oninput = () => {
    Object.assign(state.algorithmParams, readAlgorithmParameters(
      $("algorithmArea"),
      currentAlgorithms().map((item) => item.id)
    ));
  };
  $("selectedCount").textContent = `${state.selected.length} selected`;
}

function setTask(task) {
  if (!["classification", "regression"].includes(task) || task === state.task) return;
  taskSequence += 1;
  cancelActiveBenchmark();
  state.task = task;
  updateEvaluationControls();
  $("modeBadge").textContent = `Mode: ${task === "classification" ? "Classification" : "Regression"}`;
  document.querySelectorAll(".segment").forEach((btn) => {
    const active = btn.dataset.task === task;
    btn.className = active
      ? "segment px-3.5 py-1.5 rounded-lg text-xs font-bold transition bg-sky-500 text-slate-950"
      : "segment px-3.5 py-1.5 rounded-lg text-xs font-bold transition text-slate-400 hover:text-white";
  });
  state.selected = currentAlgorithms().filter((item) => item.availability !== "unavailable").map((item) => item.id);
  clearResultViews();
  state.headers.forEach((h) => {
    if (state.roles[h] === "target_clf" || state.roles[h] === "target_reg") {
      state.roles[h] = task === "classification" ? "target_clf" : "target_reg";
    }
  });
  renderColumns();
  renderAlgorithms();
  persistDatasetSession();
}

function cancelActiveBenchmark() {
  runSequence += 1;
  if (activeRunController) activeRunController.abort();
  activeRunController = null;
  state.runPending = false;
  const button = $("runBenchmark");
  if (button) {
    button.disabled = false;
    button.innerHTML = "<span>Run Selected Algorithms</span>";
  }
}

function clearResultViews() {
  state.result = null;
  $("resultsSummary").classList.add("hidden");
  $("resultsSummary").innerHTML = "";
  $("winnerBadge").textContent = "Best Model: -";
  $("exportResults").disabled = true;
  $("generateReport").disabled = true;
  $("comparisonArea").innerHTML = `<div class="p-6 text-center text-sm text-slate-400">Run a benchmark or upload results.json to compare model rankings.</div>`;
  resultsRenderer.reset();
}

function buildConfig() {
  return {
    ...state.importedConfigExtras,
    schema_version: "1.0",
    learning_paradigm: "supervised",
    task: state.task,
    roles: state.roles,
    algorithms: state.selected,
    evaluation_method: $("evaluationMethod").value,
    n_splits: Number($("foldCount").value),
    repeats: Number($("repeatCount").value),
    training_size: Number($("trainingSize").value),
    test_size: Number($("testSize").value),
    random_state: Number($("randomState").value),
    max_rows: $("maxRows").value,
    custom_max_rows: $("customMaxRows").value === "" ? null : Number($("customMaxRows").value),
    debug_details: $("debugDetails").checked,
    auc_aggregation: $("aucAggregation").value,
    algorithm_params: readAlgorithmParameters($("algorithmArea"), state.selected)
  };
}

function updateRowLimitControl() {
  const custom = $("maxRows").value === "Custom";
  $("customMaxRowsControl").classList.toggle("hidden", !custom);
  const message = $("rowLimitMessage");
  const summary = $("rowLimitSummary");
  message.textContent = "";
  if (!state.datasetInfo) {
    summary.textContent = "Upload a dataset to see the number of rows used.";
    return "";
  }

  const available = Number(state.datasetInfo.total_rows);
  let selected = available;
  if (custom) {
    const raw = $("customMaxRows").value.trim();
    if (!/^\d+$/.test(raw) || !Number.isSafeInteger(Number(raw)) || Number(raw) < 1) {
      summary.textContent = `Using — of ${available.toLocaleString()} rows`;
      return "Custom Row Limit must be a positive whole number.";
    }
    selected = Number(raw);
  } else if ($("maxRows").value !== "All rows") {
    selected = Number($("maxRows").value);
  }

  if (!Number.isSafeInteger(selected) || selected < 1) {
    summary.textContent = `Using — of ${available.toLocaleString()} rows`;
    return "Row Limit must be a positive whole number.";
  }
  const effectiveSelected = Math.min(selected, available);
  if (selected > available) {
    summary.textContent = `Using all ${available.toLocaleString()} available rows (limit: ${selected.toLocaleString()})`;
  } else if (!custom && $("maxRows").value === "All rows") {
    summary.textContent = `Using all ${available.toLocaleString()} rows`;
  } else {
    summary.textContent = `Using ${selected.toLocaleString()} of ${available.toLocaleString()} rows`;
  }
  const method = $("evaluationMethod").value;
  const minimumRows = ["kfold", "stratified_kfold", "repeated_kfold"].includes(method)
    ? Number($("foldCount").value)
    : 4;
  if (effectiveSelected < minimumRows) {
    return `${method === "kfold" || method === "stratified_kfold" || method === "repeated_kfold" ? `${minimumRows} folds require at least ${minimumRows} rows` : "The selected evaluation requires at least 4 rows"}. Increase the Row Limit.`;
  }
  return "";
}

function updateEvaluationControls() {
  const stratifiedOption = $("evaluationMethod").querySelector('option[value="stratified_kfold"]');
  stratifiedOption.disabled = state.task !== "classification";
  if (state.task !== "classification" && $("evaluationMethod").value === "stratified_kfold") {
    $("evaluationMethod").value = "kfold";
  }
  const method = $("evaluationMethod").value;
  const crossValidation = method !== "holdout";
  const foldEvaluation = ["kfold", "stratified_kfold", "repeated_kfold"].includes(method);
  const repeated = ["repeated_random_split", "repeated_kfold"].includes(method);
  $("foldCountControl").classList.toggle("hidden", !foldEvaluation);
  $("repeatCountControl").classList.toggle("hidden", !repeated);
  $("trainingSizeControl").classList.toggle("hidden", method !== "repeated_random_split");
  $("testSplitControl").classList.toggle("hidden", crossValidation);
  $("aucAggregationControl").classList.toggle("hidden", state.task !== "classification");
  const rowLimitError = updateRowLimitControl();
  $("rowLimitMessage").textContent = rowLimitError;
}

async function runBenchmark() {
  if (state.runPending) return;
  if (state.uploadPending) return showMessage("Wait for the selected dataset to finish loading.", "warn");
  if (!state.datasetId && !state.file) return showMessage("Upload a CSV, JSON, TXT, or XLSX dataset first.", "warn");
  if (!state.selected.length) return showMessage("Select at least one algorithm.", "warn");
  const rowLimitError = updateRowLimitControl();
  $("rowLimitMessage").textContent = rowLimitError;
  if (rowLimitError) return showMessage(rowLimitError, "error");

  const targetRoles = state.task === "classification" ? ["target", "target_clf"] : ["target", "target_reg"];
  const targetCount = Object.values(state.roles).filter((role) => targetRoles.includes(role)).length;
  if (targetCount !== 1) return showMessage(`Assign exactly one ${state.task} target column.`, "warn");
  const featureCount = Object.values(state.roles).filter((role) => role === "num" || role === "cat").length;
  if (featureCount < 1) return showMessage("Assign at least one column as a numeric or categorical feature.", "warn");

  state.runPending = true;
  $("runBenchmark").disabled = true;
  $("runBenchmark").innerHTML = "<span>Running models...</span>";
  clearResultViews();
  showMessage("Sending dataset to local Python server and evaluating models...", "info");
  const requestId = ++runSequence;
  const taskAtStart = state.task;
  const datasetAtStart = state.datasetId;
  const controller = new AbortController();
  activeRunController = controller;

  try {
    const benchmarkConfig = JSON.parse(JSON.stringify(buildConfig()));
    const datasetName = state.datasetInfo?.filename || state.file?.name || null;
    const payload = await runPythonBenchmark(state.file, state.datasetId, benchmarkConfig, controller.signal);
    if (requestId !== runSequence || taskAtStart !== state.task || datasetAtStart !== state.datasetId) return;
    payload.report_metadata = { dataset_name: datasetName, configuration: benchmarkConfig };
    state.result = payload;
    resultsRenderer.renderResults(payload);
    const outcome = benchmarkOutcome(payload.models);
    showMessage(outcome.message, outcome.tone);
  } catch (err) {
    if (requestId === runSequence && err.name !== "AbortError") showMessage(err.message || "Benchmark failed.", "error");
  } finally {
    if (requestId === runSequence) {
      activeRunController = null;
      state.runPending = false;
      $("runBenchmark").disabled = false;
      $("runBenchmark").innerHTML = "<span>Run Selected Algorithms</span>";
    }
  }
}

$("csvFile").addEventListener("change", (e) => handleDatasetUpload(e.target.files[0]));
$("resultsJsonFile").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    const parsed = JSON.parse(await file.text());
    const validated = await validateParadigmImport("supervised", "results", parsed);
    if (!validated?.valid) throw new Error("The result file could not be validated for Supervised.");
    resultsRenderer.renderResults(parsed);
    state.result = parsed;
    showMessage(`Imported results from "${file.name}".`, "success");
  } catch (err) {
    showMessage(err.message || "Invalid results.json file.", "error");
  }
  e.target.value = "";
});

document.querySelectorAll(".segment").forEach((btn) => {
  btn.addEventListener("click", () => setTask(btn.dataset.task));
});
$("autoDetectBtn").addEventListener("click", autoDetectRoles);
$("selectAll").addEventListener("click", () => {
  state.selected = currentAlgorithms().filter((item) => item.availability !== "unavailable").map((item) => item.id);
  renderAlgorithms();
});
$("clearAll").addEventListener("click", () => {
  state.selected = [];
  renderAlgorithms();
});
$("presetClfBtn").addEventListener("click", () => setTask("classification"));
$("presetRegBtn").addEventListener("click", () => setTask("regression"));
$("evaluationMethod").addEventListener("change", updateEvaluationControls);
$("maxRows").addEventListener("change", updateEvaluationControls);
$("customMaxRows").addEventListener("input", updateEvaluationControls);
updateEvaluationControls();
$("runBenchmark").addEventListener("click", runBenchmark);
$("exportConfig").addEventListener("click", async () => {
  try {
    const response = await exportParadigmFile("supervised", "config", buildConfig());
    await downloadResponse(response, "supervised_config.json");
  } catch (error) { showMessage(error.message, "error"); }
});
$("importConfig").addEventListener("click", () => $("configFile").click());
$("configFile").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    const parsed = JSON.parse(await file.text());
    const validation = await validateParadigmImport("supervised", "config", parsed);
    if (!validation?.valid) throw new Error("The config file could not be validated for Supervised.");
    const cfg = validation.payload;
    if (!["classification", "regression"].includes(cfg.task)) throw new Error("Config task must be classification or regression.");
    state.importedConfigExtras = Object.fromEntries(Object.entries(cfg).filter(([key]) => ![
      "schema_version", "learning_paradigm", "paradigm", "task", "roles", "algorithms",
      "evaluation_method", "n_splits", "folds", "repeats", "training_size", "test_size",
      "random_state", "max_rows", "custom_max_rows", "debug_details", "auc_aggregation",
      "algorithm_params",
    ].includes(key)));
    setTask(cfg.task);
    state.roles = cfg.roles || state.roles;
    state.selected = (cfg.algorithms || []).filter((id) => currentAlgorithms().some((a) => a.id === id && a.availability !== "unavailable"));
    state.algorithmParams = structuredClone(cfg.algorithm_params || {});
    const holdoutOptions = [0.2, 0.3, 0.34];
    const importedTestSize = Number(cfg.test_size ?? 0.2);
    $("testSize").value = String(holdoutOptions.reduce((best, value) => Math.abs(value - importedTestSize) < Math.abs(best - importedTestSize) ? value : best, holdoutOptions[0]));
    $("randomState").value = cfg.random_state ?? 42;
    const importedLimit = String(cfg.max_rows ?? "All rows");
    if (["All rows", "100", "200", "500", "1000", "Custom"].includes(importedLimit)) {
      $("maxRows").value = importedLimit;
      if (importedLimit === "Custom") $("customMaxRows").value = cfg.custom_max_rows ?? "";
    } else if (/^\d+$/.test(importedLimit)) {
      // Older config files supported larger numeric row caps. Keep them as custom limits.
      $("maxRows").value = "Custom";
      $("customMaxRows").value = importedLimit;
    } else {
      $("maxRows").value = "All rows";
      $("customMaxRows").value = "";
    }
    if (importedLimit !== "Custom" && ["All rows", "100", "200", "500", "1000"].includes(importedLimit)) {
      $("customMaxRows").value = cfg.custom_max_rows ?? "";
    }
    $("evaluationMethod").value = ["holdout", "kfold", "stratified_kfold", "repeated_random_split", "repeated_kfold"].includes(cfg.evaluation_method) ? cfg.evaluation_method : (cfg.task === "classification" ? "stratified_kfold" : "kfold");
    $("foldCount").value = [5, 10].includes(Number(cfg.n_splits)) ? String(Number(cfg.n_splits)) : "5";
    $("repeatCount").value = Number.isInteger(Number(cfg.repeats)) && Number(cfg.repeats) >= 2 && Number(cfg.repeats) <= 100 ? String(Number(cfg.repeats)) : "10";
    $("trainingSize").value = Number.isFinite(Number(cfg.training_size)) && Number(cfg.training_size) >= 10 && Number(cfg.training_size) <= 90 ? String(Number(cfg.training_size)) : "70";
    $("aucAggregation").value = ["pooled_oof", "mean_valid_folds"].includes(cfg.auc_aggregation) ? cfg.auc_aggregation : "pooled_oof";
    $("debugDetails").checked = cfg.debug_details === true;
    updateEvaluationControls();
    renderColumns();
    renderAlgorithms();
    showMessage("Configuration imported.", "success");
  } catch (err) {
    showMessage(err.message || "Invalid config.json file.", "error");
  }
  e.target.value = "";
});
$("exportResults").addEventListener("click", () => {
  if (!state.result) return;
  exportParadigmFile("supervised", "results", state.result).then(async (response) => {
    await downloadResponse(response, "supervised_results.json");
  }).catch((error) => showMessage(error.message, "error"));
});
async function generateBenchmarkReport() {
  if (!state.result) return showMessage("Run a benchmark or upload results.json before generating a report.", "warn");
  const reportTab = window.open("about:blank", "_blank");
  if (!reportTab) return showMessage("The report tab was blocked. Allow pop-ups for this local app and try again.", "error");
  showMessage("Preparing the report from the selected benchmark results...", "info");
  try {
    const payload = await postJson("/api/reports", {
      result: state.result,
      metadata: state.result.report_metadata || {},
    });
    reportTab.location.replace(`/benchmark-report.html?report_id=${encodeURIComponent(payload.report_id)}`);
    showMessage("The report is opening in a new tab.", "success");
  } catch (error) {
    reportTab.close();
    showMessage(error.message || "The report could not be created.", "error");
  }
}
$("generateReport").addEventListener("click", generateBenchmarkReport);
$("dismissBannerBtn").addEventListener("click", () => showMessage(""));
$("detailAlgoSelect").addEventListener("change", resultsRenderer.renderAlgorithmDetail);
$("comparisonArea").addEventListener("click", (event) => {
  const button = event.target.closest("[data-tree-visualization]");
  if (!button || !state.result?.run_id) return;
  const algorithmId = button.dataset.treeVisualization;
  const params = new URLSearchParams({
    run_id: state.result.run_id,
    algorithm_id: algorithmId
  });
  window.open(`/tree-visualization.html?${params}`, "_blank", "noopener,noreferrer");
});

checkServer();
renderAlgorithms();
refreshAlgorithms().catch((err) => showMessage(`Could not load the built-in algorithm list: ${err.message}`, "error"));
restoreDatasetSession();
