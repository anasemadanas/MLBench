import { preview as previewDataset, submitBackgroundJob, getBackgroundJob, getDataset, health, algorithms as fetchAlgorithms, postJson, validateParadigmImport, exportParadigmFile } from "./api/benchmark-api.js";
import { escapeHtml, metric } from "./utils/formatters.js";
import { downloadResponse } from "./utils/downloads.js";
import { openDashboardInNewTab } from "./utils/dashboard-data.mjs";
import { createSupervisedResultsRenderer } from "./supervised-results.mjs";
import { isValidConfusionMatrix, confusionMatrixFor } from "./utils/model-normalizers.js";
import { algorithmIdentifier, findModelByAlgorithmId } from "./utils/algorithm-association.mjs";
import { benchmarkOutcome } from "./utils/benchmark-outcome.mjs";
import { waitForBackgroundResult } from "./utils/background-job.mjs";
import { isSupportedDatasetFile } from "./utils/file-types.js";
import { algorithmsForParadigm as catalogAlgorithmsForParadigm, algorithmVariantKey, applyVariantWorkloadCosts, createAlgorithmVariantInstance, readAlgorithmParameters, readParameterOwner, removeCanonicalNativeDefaultInstances, renderAlgorithmFamilies, selectableParameterVariants, selectedAlgorithmIds } from "./utils/algorithm-selection.mjs";
import { estimateBenchmarkWorkload } from "./utils/workload-estimate.mjs";
import { canonicalConfiguration, configurationDigest, lightweightPreset, maximumFeasibleInnerFolds, sampledClassCounts, targetRecommendation } from "./utils/workload-confirmation.mjs";
import { renderDataExplorer, renderPreviewHistogram, exportDataExplorerJson, exportDataExplorerCsv } from "./utils/data-explorer.mjs";
import { FEATURE_RANKING_EXPLANATIONS, FEATURE_RANKING_METHODS, exportFeatureRankingCsv, exportFeatureRankingJson, rankFeatures, scoreFeatureRanking } from "./utils/feature-ranking.mjs";
import { mountDataTable } from "./data-table.mjs";
import { downloadPng, downloadSvg } from "./tree-visualization-renderer.js";
import { mountDatasetWorkspace } from "./dataset-workspace.js";
import { mountPythonCodeGenerator, registerPythonCodeGeneratorContext } from "./python-code-generator.js";
import { registerExperimentContext } from "./experiment-history.js";
import { removeCurrentDashboardResult, storeCurrentDashboardResult } from "./utils/dashboard-data.mjs";
import { SUPERVISED_DEFAULTS, resetConfigurationControls } from "./utils/configuration-defaults.mjs";
import { copyConfigurationSearchSpace, defaultSelectedAlgorithmIds, duplicateConfigurationInstance, removeConfigurationInstance, removeSelectionVariantInstances } from "./utils/configuration-instances.mjs";
import { validateDatasetConfiguration } from "./utils/dataset-configuration-validation.mjs";

const ROLE_OPTIONS = [
  ["num", "Feature · Numeric (num)"],
  ["cat", "Feature · Categorical (cat)"],
  ["kernel_id", "Precomputed kernel · Sample ID"],
  ["kernel", "Precomputed kernel · Value (numeric)"],
  ["group", "Group · Split only"],
  ["time", "Time · Split only"],
  ["split", "Fold · Predefined split only"],
  ["drop", "Ignore column (drop)"],
  ["target_clf", "Target · Classification"],
  ["target_reg", "Target · Regression"]
];

const state = {
  file: null,
  externalTestFile: null,
  datasetId: null,
  uploadPending: false,
  restorePending: false,
  datasetUnavailable: false,
  runPending: false,
  decisionPending: false,
  headers: [],
  columnInfo: [],
  datasetInfo: null,
  preview: null,
  sample: [],
  roles: {},
  task: "classification",
  selected: [],
  algorithmParams: {},
  algorithmInstances: [],
  algorithmInstancesByTask: { classification: [], regression: [] },
  result: null,
  importedConfigExtras: {},
  workloadLimits: { soft_fit_units: 5000, hard_fit_units: 15000 },
  workloadEstimate: null,
  originalPresetConfig: null,
  serverWorkloadEstimate: null,
  algorithms: { classification: [], regression: [] }
};
const requestedQuery = new URLSearchParams(window.location.search);
const inspectionWindows = new Map();

document.addEventListener("click", (event) => {
  const link = event.target.closest?.("a[href]");
  if (!link) return;
  let destination;
  try { destination = new URL(link.href, window.location.href); } catch { return; }
  if (destination.origin !== window.location.origin || destination.pathname !== "/dashboard.html") return;
  event.preventDefault();
  const selectedIds = (() => {
    try { return JSON.parse(sessionStorage.getItem("mlbench.dashboard.selected-experiments.v1") || "[]"); }
    catch { return []; }
  })();
  if (!openDashboardInNewTab({ selectedIds })) window.open("/dashboard.html", "_blank", "noopener,noreferrer");
});

let runSequence = 0;
let taskSequence = 0;
let datasetMutationSequence = 0;
let activeRunController = null;
let explorerSortDescending = false;
let featureRankingResult = null;
let featureRankingConfiguredTask = null;
let featureRankingDatasetId = null;
const featureRankingSelected = new Set();

const $ = (id) => document.getElementById(id);

const supervisedDatasetWorkspace = mountDatasetWorkspace($("supervisedDatasetWorkspace"), {
  paradigm: "supervised",
  getDatasetId: () => state.datasetId,
  getFilename: () => state.datasetInfo?.filename || state.file?.name || "dataset.csv",
  getTargetColumn: () => Object.entries(state.roles).find(([, role]) =>
    role === (state.task === "classification" ? "target_clf" : "target_reg"))?.[0] || null,
  getTask: () => state.task,
  onApplied: ({ preview, datasetId, file }) => {
    if (!validDatasetPreview(preview) || preview.dataset_id !== datasetId) throw new Error("The server did not return the applied dataset. Try applying the changes again.");
    datasetMutationSequence += 1;
    state.uploadPending = false;
    state.datasetUnavailable = false;
    cancelActiveBenchmark();
    const previousRoles = state.roles;
    state.datasetId = datasetId;
    state.file = file || null;
    state.externalTestFile = null;
    $("externalTestDataset").value = "";
    state.headers = preview.columns.map((column) => column.name);
    state.columnInfo = preview.columns || [];
    state.datasetInfo = {
      filename: preview.filename,
      total_rows: preview.total_rows ?? preview.rows,
      total_columns: preview.total_columns ?? preview.columns.length,
      missing_values: preview.missing_values,
    };
    state.sample = preview.sample || [];
    state.roles = Object.fromEntries(state.headers.map((column) => [
      column,
      previousRoles[column] || detectHint(column, state.sample).role,
    ]));
    clearResultViews();
    showDatasetPreview(preview);
    renderColumns();
    persistDatasetSession();
    updateWorkloadEstimate();
    const targets = Object.values(state.roles).filter((role) => role === "target_clf" || role === "target_reg");
    showMessage(targets.length === 1
      ? "Modified dataset applied. Review feature and target roles before running a new benchmark."
      : "Modified dataset applied. Assign exactly one target and review feature roles before benchmarking.", targets.length === 1 ? "success" : "warn");
  },
  onDeleted: (datasetId) => {
    if (state.datasetId !== datasetId) return;
    clearDatasetState();
    showMessage("The selected dataset was deleted. Choose or upload a dataset to continue.", "warn");
  },
});

registerPythonCodeGeneratorContext("supervised", (source) => {
  if (source === "result" && !state.result) throw new Error("Run a benchmark or import results before generating from results.");
  return {
    config: buildConfig(),
    result: source === "result" ? state.result : null,
    catalog: [...state.algorithms.classification, ...state.algorithms.regression],
    context: {
      datasetFilename: state.datasetInfo?.filename || state.file?.name || "dataset.csv",
      externalTestFilename: state.externalTestFile?.name || "external_test.csv",
    },
  };
});
registerExperimentContext("supervised", () => ({
  config: state.result ? (state.result.report_metadata?.configuration || state.result.configuration || null) : buildConfig(),
  result: state.result,
  catalog: [...state.algorithms.classification, ...state.algorithms.regression],
  isAlgorithmCompatible: (id, config) => (state.algorithms[config.task] || []).some((algorithm) => algorithm.id === id),
  validateConfig: validateSavedSupervisedConfig,
  dataset: {
    name: state.datasetInfo?.filename || state.file?.name || null,
    rows: state.datasetInfo?.total_rows ?? null,
    columns: state.datasetInfo?.total_columns ?? null,
  },
  features: state.headers,
  restore: applySavedSupervisedConfig,
}));
mountPythonCodeGenerator($("pythonCodeDialog"));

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
  state.restorePending = true;
  try {
    const preview = await getDataset(datasetId);
    if (datasetSequenceAtStart !== datasetMutationSequence) return;
    if (!validDatasetPreview(preview) || preview.dataset_id !== datasetId) throw new Error("The server did not return a valid saved dataset.");
    let saved = {};
    try { saved = JSON.parse(localStorage.getItem("mlBenchmarkDatasetState") || "{}") || {}; } catch { /* Use detected roles. */ }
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
    if ([403, 404, 410].includes(err.status)) {
      try { localStorage.removeItem("mlBenchmarkDatasetId"); localStorage.removeItem("mlBenchmarkDatasetState"); } catch { /* storage may be unavailable */ }
      clearDatasetState(false);
      state.datasetUnavailable = true;
      showMessage("The previously saved dataset is no longer available. Upload it again to continue.", "warn");
    } else {
      showMessage(`Could not restore the saved dataset: ${err.message}`, "error");
    }
  } finally { state.restorePending = false; }
}

function validDatasetPreview(preview) {
  return typeof preview?.dataset_id === "string" && Boolean(preview.dataset_id.trim()) &&
    Array.isArray(preview.columns) && preview.columns.length > 0 &&
    preview.columns.every((column) => typeof column?.name === "string");
}

function showDatasetPreview(preview) {
  state.preview = preview;
  $("datasetMeta").textContent = `Active Source: ${preview.filename} (${preview.rows} rows, ${preview.total_columns ?? preview.columns.length} columns)`;
  const summary = $("datasetSummary");
  summary.classList.remove("hidden");
  const stats = Object.entries(preview.statistics || {}).slice(0, 4).map(([name, item]) =>
    item.kind === "numeric"
      ? `${escapeHtml(name)}: mean ${item.mean == null ? "—" : Number(item.mean).toPrecision(4)}, median ${item.median == null ? "—" : Number(item.median).toPrecision(4)}`
      : `${escapeHtml(name)}: ${item.distinct} unique, ${escapeHtml(item.top_values?.[0]?.value || "no values")} most common`
  );
  const histogramHtml = renderPreviewHistogram(preview.statistics);
  summary.innerHTML = `
    <span class="px-3 py-1 rounded-full text-xs font-semibold bg-sky-500/15 text-sky-300 border border-sky-500/30">${escapeHtml(preview.filename)}</span>
    <span class="px-3 py-1 rounded-full text-xs font-semibold bg-slate-800 text-slate-200 border border-slate-700">${escapeHtml(preview.format)} | ${preview.rows} rows | ${preview.total_columns ?? preview.columns.length} cols</span>
    <span class="px-3 py-1 rounded-full text-xs font-semibold bg-amber-500/15 text-amber-300 border border-amber-500/30">${preview.missing_values} missing</span>
    ${stats.length ? `<span class="basis-full text-xs text-slate-400">Summary: ${stats.join(" · ")}</span>` : ""}
    ${histogramHtml}
  `;
  const previewSection = $("datasetPreviewTableSection");
  const previewRows = Array.isArray(preview.sample) ? preview.sample : [];
  previewSection.classList.toggle("hidden", !previewRows.length);
  if (previewRows.length) {
    $("datasetPreviewTableTitle").textContent = `Dataset preview · first ${previewRows.length} of ${Number(preview.total_rows ?? preview.rows).toLocaleString()} rows. Column summaries above use the full dataset.`;
    mountDataTable($("datasetPreviewTable"), {
      visualize: true,
      columns: (preview.columns || []).map((column) => ({
        key: column.name,
        label: column.name,
        type: column.detected_type === "Numeric" ? "numeric" : column.dtype === "bool" ? "boolean" : "categorical",
        role: state.roles[column.name] === "target_clf" || state.roles[column.name] === "target_reg" ? "target" : "feature",
      })),
      rows: previewRows,
      getValue: (row, column) => row[column.key],
      getRowId: (_row, index) => index,
      getRowLabel: (_row, index) => String(index + 1),
      onStatus: (message) => showMessage(message, "info"),
    });
  }
  const explorer = $("dataExplorer");
  explorer.classList.remove("hidden");
  const numeric = (preview.exploration_sample?.columns || []).map((name) =>
    `<option value="${escapeHtml(name)}">${escapeHtml(name)}</option>`).join("");
  const columnOptions = (preview.columns || []).map((column) =>
    `<option value="${escapeHtml(column.name)}">${escapeHtml(column.name)}</option>`).join("");
  $("explorerColumn").innerHTML = columnOptions;
  $("explorerX").innerHTML = numeric;
  $("explorerY").innerHTML = numeric;
  const classTargets = (preview.ranking_sample?.columns || []).filter((name) => preview.columns.find((column) => column.name === name)?.detected_type === "Categorical");
  $("explorerClassTarget").innerHTML = classTargets.map((name) => "<option value=\"" + escapeHtml(name) + "\">" + escapeHtml(name) + "</option>").join("");
  const assignedClassTarget = Object.entries(state.roles).find(([, role]) => role === "target_clf")?.[0];
  if (assignedClassTarget && classTargets.includes(assignedClassTarget)) $("explorerClassTarget").value = assignedClassTarget;
  if (numeric) $("explorerY").selectedIndex = Math.min(1, preview.exploration_sample.columns.length - 1);
  $("featureRanking").classList.remove("hidden");
  configureFeatureRanking(preview);
  if (explorer.open) renderDataExplorerView();
  updateWorkloadEstimate();
}

function renderDataExplorerView() {
  if (!state.preview) return;
  const mode = $("explorerMode").value;
  const scatter = mode === "scatter";
  $("explorerClassTargetControl").classList.toggle("hidden", mode !== "class_conditioned");
  $("explorerXControl").classList.toggle("hidden", !scatter);
  $("explorerYControl").classList.toggle("hidden", !scatter);
  $("explorerColumn").disabled = ["correlation", "spearman", "kendall", "association"].includes(mode);
  $("dataExplorerView").innerHTML = renderDataExplorer(state.preview, {
    column: $("explorerColumn").value,
    mode,
    xColumn: $("explorerX").value,
    yColumn: $("explorerY").value,
    classTarget: $("explorerClassTarget").value,
    filter: $("explorerFilter").value,
    sortBy: $("explorerSortBy").value,
    sortDescending: explorerSortDescending,
    task: state.task,
    targetColumn: Object.entries(state.roles).find(([, role]) => role === (state.task === "classification" ? "target_clf" : "target_reg"))?.[0],
  });
}

function configureFeatureRanking(preview) {
  const sample = preview?.ranking_sample;
  const target = $("rankingTarget");
  if (!sample?.columns?.length) { $("runFeatureRanking").disabled = true; $("rankingStatus").textContent = "This preview has no bounded mixed-type ranking sample. Reload the dataset."; return; }
  $("runFeatureRanking").disabled = false;
  const sameDataset = featureRankingDatasetId === (preview.dataset_id || preview.filename);
  if (!sameDataset) featureRankingSelected.clear();
  featureRankingDatasetId = preview.dataset_id || preview.filename;
  const previousTarget = target.value;
  const configuredTarget = Object.entries(state.roles).find(([, role]) => role === (state.task === "classification" ? "target_clf" : "target_reg"))?.[0];
  target.innerHTML = "<option value=\"\">Choose target from sample</option>" + sample.columns.map((name) => "<option value=\"" + escapeHtml(name) + "\">" + escapeHtml(name) + "</option>").join("");
  const chosenTarget = sample.columns.includes(configuredTarget) ? configuredTarget : sameDataset && sample.columns.includes(previousTarget) ? previousTarget : configuredTarget ? "" : sample.columns.at(-1);
  target.value = chosenTarget;
  const classTarget = Object.entries(state.roles).find(([, role]) => role === "target_clf")?.[0];
  if (classTarget && [...$("explorerClassTarget").options].some((option) => option.value === classTarget)) $("explorerClassTarget").value = classTarget;
  $("rankingTask").value = state.task;
  updateRankingMethods();
  if (configuredTarget && !sample.columns.includes(configuredTarget)) $("rankingStatus").textContent = "The active target is outside the bounded first 50 columns. Choose a target present in the sample; no substitute was selected.";
}

function updateRankingMethods() {
  const task = $("rankingTask").value;
  if (task !== featureRankingConfiguredTask) {
    featureRankingConfiguredTask = task;
    const role = task === "classification" ? "target_clf" : "target_reg";
    const configuredTarget = Object.entries(state.roles).find(([, value]) => value === role)?.[0];
    if (configuredTarget && [...$("rankingTarget").options].some((option) => option.value === configuredTarget)) $("rankingTarget").value = configuredTarget;
  }
  const methods = FEATURE_RANKING_METHODS[task] || [];
  const selected = new Set([...$("rankingMethods").selectedOptions].map((option) => option.value));
  const labels = { information_gain: "Information Gain", gain_ratio: "Gain Ratio", gini_gain: "Gini Reduction", anova_f: "ANOVA F", chi2: "Chi-square", mutual_information: "Mutual Information (discrete)", regression_f: "Regression F", pearson: "Pearson r", spearman: "Spearman rho", variance: "Variance", missing_rate: "Missing rate", cardinality: "Cardinality", entropy: "Entropy", redundancy: "Max |Pearson r|" };
  $("rankingMethods").innerHTML = methods.map((method) => "<option value=\"" + method + "\">" + labels[method] + "</option>").join("");
  for (const option of $("rankingMethods").options) option.selected = selected.has(option.value);
  if (![...$("rankingMethods").selectedOptions].length) {
    const preferred = task === "classification" ? ["information_gain", "anova_f", "chi2"] : task === "regression" ? ["regression_f", "pearson", "spearman"] : methods;
    for (const option of $("rankingMethods").options) option.selected = preferred.includes(option.value);
  }
  $("rankingTargetControl").classList.toggle("hidden", task === "unsupervised");
  const chosen = [...$("rankingMethods").selectedOptions].map((option) => option.value);
  $("rankingBinsControl").classList.toggle("hidden", task !== "classification" || !chosen.some((method) => ["information_gain", "gain_ratio", "gini_gain", "mutual_information"].includes(method)));
  $("rankingSortScore").innerHTML = chosen.map((method) => "<option value=\"" + method + "\">" + labels[method] + "</option>").join("");
  $("rankingExplanation").textContent = chosen.map((method) => FEATURE_RANKING_EXPLANATIONS[method]).join(" ");
  featureRankingResult = null;
  renderFeatureRankingResults();
  $("rankingStatus").textContent = "Choose the target and scores, then calculate. Sorting and filtering reuse the result.";
}

function renderFeatureRankingResults() {
  const result = featureRankingResult;
  const enabled = Boolean(result);
  for (const id of ["rankingExportCsv", "rankingExportJson", "rankingCopyFeatures"]) $(id).disabled = !enabled;
  if (!result) { $("rankingResults").innerHTML = ""; return; }
  const method = $("rankingSortScore").value || result.methods[0];
  const query = $("rankingFilter").value.trim().toLocaleLowerCase();
  const limit = Math.max(1, Math.min(50, Number($("rankingTopCount").value) || 10));
  const rows = rankFeatures(result, method).filter((item) => item.feature.toLocaleLowerCase().includes(query)).slice(0, limit);
  const headers = ["Select", "Rank", "Feature", "Type", "Missing %", ...result.methods.map((score) => score.replaceAll("_", " "))];
  const body = rows.map((item) => "<tr><td><input type=\"checkbox\" data-ranking-feature=\"" + escapeHtml(item.feature) + "\" aria-label=\"Select " + escapeHtml(item.feature) + "\" " + (featureRankingSelected.has(item.feature) ? "checked" : "") + "></td><td>" + item.rank + "</td><th dir=\"auto\">" + escapeHtml(item.feature) + "</th><td>" + escapeHtml(item.type) + "</td><td>" + (item.missingRatio == null ? "—" : (item.missingRatio * 100).toFixed(1) + "%") + "</td>" + result.methods.map((score) => {
    const entry = item.scores[score] || {};
    const value = entry.value === Infinity ? "∞" : entry.value == null || !Number.isFinite(entry.value) ? "—" : Number(entry.value).toPrecision(5);
    return "<td title=\"" + escapeHtml(entry.status || "Unavailable") + "; n=" + escapeHtml(entry.n ?? "—") + "\">" + value + "<span class=\"block text-[10px] text-slate-500\">" + escapeHtml(entry.status || "Unavailable") + "</span></td>";
  }).join("") + "</tr>").join("");
  $("rankingStatus").textContent = (result.sampled ? "Random bounded sample: " : "All rows: ") + result.rowsUsed + " of " + result.totalRows + " rows, " + result.columnsUsed + " columns." + (result.columnsTruncated ? " Only the first 50 available columns are included." : "") + (result.targetClassesFull != null && result.targetClassesSampled < result.targetClassesFull ? " The sample contains " + result.targetClassesSampled + " of " + result.targetClassesFull + " target classes." : "") + " Scores can be optimistic when used for feature choice before evaluation.";
  $("rankingResults").innerHTML = "<div class=\"table-wrap\"><table><thead><tr>" + headers.map((header) => "<th>" + escapeHtml(header) + "</th>").join("") + "</tr></thead><tbody>" + (body || "<tr><td colspan=\"" + headers.length + "\">No matching features.</td></tr>") + "</tbody></table></div>";
}

function calculateFeatureRanking() {
  if (!state.preview) return;
  try {
    featureRankingResult = scoreFeatureRanking(state.preview, { task: $("rankingTask").value, target: $("rankingTarget").value,
      methods: [...$("rankingMethods").selectedOptions].map((option) => option.value), discretizationBins: Number($("rankingBins").value || 0) });
    featureRankingSelected.clear();
    renderFeatureRankingResults();
  } catch (error) {
    featureRankingResult = null;
    renderFeatureRankingResults();
    $("rankingStatus").textContent = error.message || "Feature ranking failed.";
  }
}

function downloadLocalText(text, filename, type) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
}

async function refreshAlgorithms() {
  const data = await fetchAlgorithms();
  state.workloadLimits = data.workload_limits || state.workloadLimits;
  const all = data.algorithms || [];
  state.algorithms = {};
  for (const task of ["classification", "regression"]) state.algorithms[task] = catalogAlgorithmsForParadigm(all, "supervised", task);
  state.selected = defaultSelectedAlgorithmIds(currentAlgorithms());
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
  const targetNumericRaw = targetColumn?.numeric_value_count;
  const targetNumericCount = targetNumericRaw !== null && targetNumericRaw !== undefined && targetNumericRaw !== ""
    ? Number(targetNumericRaw)
    : NaN;
  const targetMissingCount = Number.isSafeInteger(Number(targetColumn?.missing_values)) ? Number(targetColumn.missing_values) : 0;
  const usableRegressionTargets = Number.isSafeInteger(targetNumericCount) && targetNumericCount >= 0
    ? Math.min(state.datasetInfo.total_rows, targetNumericCount)
    : Math.max(0, state.datasetInfo.total_rows - targetMissingCount);
  let status = "Ready to benchmark";
  if (!targetEntry) status = "Assign a target";
  else if ((state.task === "classification" && targetRole !== "target_clf") || (state.task === "regression" && targetRole !== "target_reg")) status = "Target task mismatch";
  else if (!featureCount) status = "Assign at least one feature";
  else if (state.task === "regression" && targetColumn && usableRegressionTargets < 4) status = "Fewer than 4 usable target rows in preview";
  else if (state.task === "classification" && state.datasetInfo.total_rows - (targetColumn?.missing_values || 0) < 4) status = "Fewer than 4 valid target rows";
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
  featureRankingResult = null;
  featureRankingSelected.clear();
  state.headers.forEach((header, idx) => {
    if (idx === state.headers.length - 1) {
      state.roles[header] = targetRole;
    } else {
      state.roles[header] = detectHint(header, state.sample).role;
    }
  });
  renderColumns();
  if (state.preview) configureFeatureRanking(state.preview);
  persistDatasetSession();
  showMessage("Auto-detected column types and assigned the last column as target.", "info");
}

async function handleDatasetUpload(file) {
  if (!file) {
    showMessage("Choose a dataset file to upload.", "warn");
    return;
  }
  if (supervisedDatasetWorkspace.hasUnsavedChanges() && !window.confirm("The dataset editor has unapplied changes. Uploading another dataset will discard those browser-only changes. Continue?")) {
    $("csvFile").value = "";
    return;
  }
  const uploadSequence = ++datasetMutationSequence;
  state.uploadPending = true;
  cancelActiveBenchmark();
  clearResultViews();
  if (!isSupportedDatasetFile(file.name)) {
    state.uploadPending = false;
    $("csvFile").value = "";
    showMessage(`Unsupported file format for "${file.name}". Choose a CSV, JSON, TXT, or XLSX dataset.`, "error");
    return;
  }
  showMessage(`Uploading "${file.name}"…`, "info");
  try {
    const preview = await previewDataset(file, "supervised");
    if (uploadSequence !== datasetMutationSequence) return;
    if (!validDatasetPreview(preview)) {
      throw new Error("The server response did not include a valid dataset ID and column list.");
    }
    state.uploadPending = false;
    state.datasetUnavailable = false;
    state.file = file;
    state.externalTestFile = null;
    $("externalTestDataset").value = "";
    state.datasetId = preview.dataset_id || null;
    supervisedDatasetWorkspace.refreshDatasetState();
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
    $("csvFile").value = "";
    showMessage(err.message || "Failed to preview dataset.", "error");
  }
}

function clearDatasetState(clearStorage = true) {
  datasetMutationSequence += 1;
  state.uploadPending = false;
  cancelActiveBenchmark();
  clearResultViews();
  state.file = null;
  state.externalTestFile = null;
  $("externalTestDataset").value = "";
  state.datasetId = null;
  supervisedDatasetWorkspace.refreshDatasetState();
  state.headers = [];
  state.columnInfo = [];
  state.datasetInfo = null;
  state.preview = null;
  state.sample = [];
  state.roles = {};
  featureRankingResult = null;
  featureRankingSelected.clear();
  $("csvFile").value = "";
  $("datasetSummary").classList.add("hidden");
  $("dataExplorer").classList.add("hidden");
  $("dataExplorerView").innerHTML = "";
  $("rankingResults").innerHTML = "";
  $("runFeatureRanking").disabled = true;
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
      $("targetRoleMessage").classList.add("hidden");
      renderColumns();
      if (state.preview) configureFeatureRanking(state.preview);
      supervisedDatasetWorkspace.refreshQuality();
      persistDatasetSession();
    });
  });
}

function renderAlgorithms() {
  const algorithms = currentAlgorithms();
  const selectionArea = $("algorithmSelectionArea");
  const normalAlgorithms = algorithms.filter((item) => item.cost_metadata?.level !== "intrinsic");
  const highCostAlgorithms = algorithms.filter((item) => item.cost_metadata?.level === "intrinsic");
  renderAlgorithmFamilies($("algorithmArea"), normalAlgorithms, {
    paradigm: "supervised",
    category: state.task,
    selected: state.selected,
    parameterValues: state.algorithmParams,
    instances: state.algorithmInstances,
    allowDuplication: true,
  });
  renderAlgorithmFamilies($("highCostAlgorithmArea"), highCostAlgorithms, {
    paradigm: "supervised",
    category: state.task,
    selected: state.selected,
    parameterValues: state.algorithmParams,
    instances: state.algorithmInstances,
    allowDuplication: true,
  });
  $("highCostSection").classList.toggle("hidden", highCostAlgorithms.length === 0);
  const editorSelector = "[data-variant-parameter-owner], [data-instance-owner-key]";
  function editorFor(instance) {
    return Array.from(selectionArea.querySelectorAll(editorSelector)).find((owner) =>
      instance.selection_variant_key ? owner.dataset.variantOwnerKey === instance.selection_variant_key
        : owner.dataset.instanceOwnerKey === instance.instance_id);
  }

  function syncParents() {
    selectionArea.querySelectorAll("[data-algorithm-selection]").forEach((parent) => {
      const hasVariants = state.algorithmInstances.some((item) => item.algorithm_id === parent.value);
      parent.indeterminate = hasVariants && !state.selected.includes(parent.value);
    });
    selectionArea.querySelectorAll("[data-family-card]").forEach((card) => {
      const ids = Array.from(card.querySelectorAll("[data-algorithm-selection]"), (input) => input.value);
      const count = ids.filter((id) => state.selected.includes(id)).length +
        state.algorithmInstances.filter((instance) => ids.includes(instance.algorithm_id)).length;
      const label = card.querySelector("[data-family-selection-count]");
      if (label) label.textContent = `${count} selected`;
    });
  }
  syncParents();

  selectionArea.onchange = ({ target }) => {
    if (target.matches("[data-algorithm-selection]")) {
      const selectedId = target.value;
      state.selected = selectedAlgorithmIds(selectionArea);
      if (!target.checked) {
        const removed = state.algorithmInstances.filter((item) => item.algorithm_id === target.value);
        removeInstanceSearchSpaces(removed);
        state.algorithmInstances = state.algorithmInstances.filter((item) => item.algorithm_id !== target.value);
      }
      renderAlgorithms();
      Array.from(selectionArea.querySelectorAll("[data-algorithm-selection]"))
        .find((input) => input.value === selectedId)?.focus();
      return;
    } else if (target.matches("[data-selection-variant]")) {
      const existing = state.algorithmInstances.find((item) => item.selection_variant_key === target.dataset.variantKey);
      try {
        if (target.dataset.nativeDefault === "true" && !existing) {
          const base = document.getElementById(`${target.dataset.variantAlgorithm}-selection`);
          if (base) base.checked = target.checked;
          state.selected = selectedAlgorithmIds(selectionArea);
          syncParents();
          updateSelectedConfigurationCount();
          updateEvaluationControls();
          return;
        }
        if (target.checked && !existing) {
          const algorithm = algorithms.find((item) => item.id === target.dataset.variantAlgorithm);
          const value = JSON.parse(target.dataset.variantValue);
          const instance = createAlgorithmVariantInstance(algorithm, target.dataset.variantParameter, value, newConfigurationInstanceId);
          const owner = editorFor(instance);
          if (owner) instance.parameters = readParameterOwner(owner);
          addAlgorithmInstance(instance, "", target.dataset.variantParameter);
          const defaults = { ...algorithm.default_parameters, ...algorithm.parameters };
          if (defaults[target.dataset.variantParameter] === value) {
            const base = document.getElementById(`${algorithm.id}-selection`);
            if (base?.checked && !Object.hasOwn(state.algorithmParams, algorithm.id)) {
              base.checked = false;
              base.dispatchEvent(new Event("change", { bubbles: true }));
            }
          }
        } else if (!target.checked && existing) {
          removeInstanceSearchSpaces([existing]);
          state.algorithmInstances = removeConfigurationInstance(state.algorithmInstances, existing.instance_id);
        }
      } catch (error) {
        target.checked = Boolean(existing);
        showMessage(error.message, "error");
        target.dispatchEvent(new Event("change", { bubbles: true }));
      }
    } else if (target.matches("[data-saved-instance-selection]") && !target.checked) {
      const existing = state.algorithmInstances.find((item) => item.instance_id === target.dataset.instanceId);
      if (existing) removeInstanceSearchSpaces([existing]);
      state.algorithmInstances = removeConfigurationInstance(state.algorithmInstances, target.dataset.instanceId);
      target.closest("[data-custom-configuration]")?.remove();
    } else {
      if (target.matches("[data-parameter], [data-parameter-mode], [data-parameter-native]")) selectionArea.oninput({ target });
      return;
    }
    updateSelectedConfigurationCount();
    syncParents();
    updateEvaluationControls();
  };

  selectionArea.onclick = (event) => {
    const renameButton = event.target.closest("[data-rename-configuration]");
    const deleteButton = event.target.closest("[data-delete-configuration]");
    if (renameButton) {
      const instance = state.algorithmInstances.find((item) => item.instance_id === renameButton.dataset.renameConfiguration);
      if (!instance) return;
      const updated = globalThis.prompt?.("Configuration name", instance.label || instance.algorithm_id);
      if (updated == null) return;
      const label = updated.trim();
      if (!label || label.length > 120) return showMessage("Configuration name must contain 1 to 120 characters.", "warn");
      instance.label = label;
      renderAlgorithms();
      updateSelectedConfigurationCount();
      syncParents();
      return;
    }
    if (deleteButton) {
      const instanceId = deleteButton.dataset.deleteConfiguration;
      const instance = state.algorithmInstances.find((item) => item.instance_id === instanceId);
      if (!instance || !globalThis.confirm?.(`Delete configuration '${instance.label || instance.algorithm_id}'?`)) return;
      removeInstanceSearchSpaces([instance]);
      state.algorithmInstances = removeConfigurationInstance(state.algorithmInstances, instanceId);
      renderAlgorithms();
      updateSelectedConfigurationCount();
      updateEvaluationControls();
      syncParents();
      return;
    }
    const button = event.target.closest("[data-duplicate-configuration]");
    if (!button) return;
    try {
      const existing = state.algorithmInstances.find((item) =>
        item.instance_id === button.dataset.duplicateInstance ||
        (button.dataset.duplicateVariant && item.selection_variant_key === button.dataset.duplicateVariant));
      const row = button.closest("[data-variant-option]");
      const variant = row?.querySelector("[data-selection-variant]");
      const algorithmId = existing?.algorithm_id || variant?.dataset.variantAlgorithm || button.dataset.duplicateAlgorithm;
      const algorithm = algorithms.find((item) => item.id === algorithmId);
      const owner = existing ? editorFor(existing) : button.parentElement.querySelector(`:scope > [data-parameter-owner], :scope > [data-variant-parameter-owner]`);
      const source = existing || (variant
        ? createAlgorithmVariantInstance(algorithm, variant.dataset.variantParameter, JSON.parse(variant.dataset.variantValue), newConfigurationInstanceId)
        : { algorithm_id: algorithmId, label: algorithm.name, parameters: {} });
      const sourceParameters = owner ? readParameterOwner(owner) : source.parameters || {};
      const sourceSpace = state.optimization?.parameter_spaces?.[existing?.instance_id] ||
        state.optimization?.parameter_spaces?.[algorithmId] || {};
      const identical = state.algorithmInstances.some((item) => item.algorithm_id === algorithmId &&
        canonicalConfiguration(item.parameters || {}) === canonicalConfiguration(sourceParameters) &&
        canonicalConfiguration(state.optimization?.parameter_spaces?.[item.instance_id] ||
          state.optimization?.parameter_spaces?.[algorithmId] || {}) === canonicalConfiguration(sourceSpace));
      if (identical && globalThis.confirm && !globalThis.confirm("This configuration has the same effective parameters and search space as an active configuration. Create another independent fit anyway?")) return;
      const copy = duplicateConfigurationInstance({ ...source, parameters: sourceParameters }, newConfigurationInstanceId, state.algorithmInstances);
      delete copy.selection_variant_key;
      addAlgorithmInstance(copy, existing?.instance_id);
      const familyId = button.closest("[data-family-card]")?.dataset.familyCard;
      renderAlgorithms();
      Array.from(selectionArea.querySelectorAll("[data-family-card]"))
        .find((card) => card.dataset.familyCard === familyId)?.querySelector("[data-variant-toggle]")?.focus();
    } catch (error) { showMessage(error.message, "error"); }
  };

  selectionArea.oninput = ({ target }) => {
    if (!target.closest("[data-parameter-owner], [data-variant-parameter-owner]")) return;
    try {
      Object.assign(state.algorithmParams, readAlgorithmParameters(selectionArea, algorithms.map((item) => item.id)));
      for (const instance of state.algorithmInstances) {
        const owner = editorFor(instance);
        if (owner) instance.parameters = readParameterOwner(owner);
      }
      updateWorkloadEstimate();
    } catch (error) { showMessage(error.message, "error"); }
  };
  updateSelectedConfigurationCount();
  updateWorkloadEstimate();
}

function updateSelectedConfigurationCount() {
  const count = state.selected.length + state.algorithmInstances.length;
  $("selectedCount").textContent = `${count} configuration${count === 1 ? "" : "s"} selected`;
}

function setTask(task) {
  if (!["classification", "regression"].includes(task) || task === state.task) return;
  state.algorithmInstancesByTask[state.task] = structuredClone(state.algorithmInstances);
  taskSequence += 1;
  cancelActiveBenchmark();
  state.task = task;
  state.algorithmInstances = structuredClone(state.algorithmInstancesByTask[task] || []);
  updateEvaluationControls();
  $("modeBadge").textContent = `Mode: ${task === "classification" ? "Classification" : "Regression"}`;
  document.querySelectorAll(".segment").forEach((btn) => {
    const active = btn.dataset.task === task;
    btn.className = active
      ? "segment px-3.5 py-1.5 rounded-lg text-xs font-bold transition bg-sky-500 text-slate-950"
      : "segment px-3.5 py-1.5 rounded-lg text-xs font-bold transition text-slate-400 hover:text-white";
  });
  state.selected = defaultSelectedAlgorithmIds(currentAlgorithms());
  clearResultViews();
  state.headers.forEach((h) => {
    if (state.roles[h] === "target_clf" || state.roles[h] === "target_reg") {
      state.roles[h] = task === "classification" ? "target_clf" : "target_reg";
    }
  });
  renderColumns();
  if (state.preview) configureFeatureRanking(state.preview);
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
  removeCurrentDashboardResult("supervised");
  $("resultsSummary").classList.add("hidden");
  $("resultsSummary").innerHTML = "";
  $("winnerBadge").textContent = "Best Model: -";
  $("exportResults").disabled = true;
  $("generateReport").disabled = true;
  $("comparisonArea").innerHTML = `<div class="p-6 text-center text-sm text-slate-400">Run a benchmark or upload results.json to compare model rankings.</div>`;
  resultsRenderer.reset();
}

function buildConfig() {
  const instances = structuredClone(state.algorithmInstances);
  const owners = Array.from($("algorithmSelectionArea").querySelectorAll("[data-variant-parameter-owner], [data-instance-owner-key]"));
  for (const instance of instances) {
    const owner = owners.find((item) => instance.selection_variant_key
      ? item.dataset.variantOwnerKey === instance.selection_variant_key : item.dataset.instanceOwnerKey === instance.instance_id);
    if (owner) instance.parameters = readParameterOwner(owner);
  }
  const algorithms = [...new Set([...state.selected, ...instances.map((item) => item.algorithm_id)])];
  let parameterSpaces = {};
  if ($("optimizationMethod").value !== "none") {
    parameterSpaces = JSON.parse($("optimizationSpaces").value || "{}");
    if (parameterSpaces && typeof parameterSpaces === "object" && !Array.isArray(parameterSpaces)) {
      for (const id of algorithms) {
        if (!state.selected.includes(id)) delete parameterSpaces[id];
      }
    }
  }
  return {
    ...state.importedConfigExtras,
    schema_version: "1.0",
    learning_paradigm: "supervised",
    task: state.task,
    roles: state.roles,
    algorithms,
    ...(instances.length ? { primary_algorithms: [...state.selected] } : {}),
    ...(instances.length ? { algorithm_instances: instances } : {}),
    evaluation_method: $("evaluationMethod").value,
    n_splits: selectedFoldCount(),
    p_out: Number($("leaveP").value),
    group_p_out: Number($("leaveGroupsP").value),
    time_gap: Number($("timeGap").value),
    time_test_size: $("timeTestSize").value ? Number($("timeTestSize").value) : null,
    repeats: Number($("repeatCount").value),
    training_size: Number($("trainingSize").value),
    test_size: Number($("testSize").value),
    random_state: Number($("randomState").value),
    max_rows: $("maxRows").value,
    custom_max_rows: $("customMaxRows").value === "" ? null : Number($("customMaxRows").value),
    debug_details: $("debugDetails").checked,
    explainability: { permutation_importance: $("permutationImportance").checked },
    auc_aggregation: $("aucAggregation").value,
    metric_average: $("metricAverage").value,
    positive_class: $("positiveClass").value.trim() || null,
    preprocessing: {
      numeric_imputation: $("numericImputation").value,
      numeric_fill_value: Number($("numericFillValue").value),
      categorical_imputation: $("categoricalImputation").value,
      categorical_fill_value: $("categoricalFillValue").value,
      missing_indicators: $("missingIndicators").checked,
      scaling: $("featureScaling").value,
      row_normalization: $("rowNormalization").value,
      numeric_transform: $("numericTransform").value,
      power_method: $("powerMethod").value,
      quantile_output: $("quantileOutput").value,
      quantile_n_quantiles: Number($("quantileCount").value),
      clip_quantile: Number($("clipQuantile").value),
      encoding: $("categoricalEncoding").value,
      imputation_neighbors: Number($("imputationNeighbors").value),
      imputation_max_iter: Number($("imputationMaxIter").value),
      discretization: $("discretization").value,
      discretization_bins: Number($("discretizationBins").value),
      target_encoder_cv: Number($("targetEncoderCv").value),
      max_categories: Number($("maxCategories").value),
      hashing_features: Number($("hashingFeatures").value),
      min_category_frequency: Number($("minCategoryFrequency").value),
      feature_extraction: $("featureExtraction").value,
      polynomial_degree: Number($("polynomialDegree").value),
      polynomial_interaction_only: $("polynomialInteractionOnly").checked,
      feature_components: Number($("featureComponents").value),
    },
    feature_selection: {
      method: $("featureSelection").value,
      ...( $("featureSelection").value === "k_best" ? {
        k: Number($("featureSelectionK").value),
        score: $("featureSelectionScore").value,
      } : {}),
      ...( $("featureSelection").value === "variance" ? {
        threshold: Number($("featureSelectionThreshold").value),
      } : {}),
      ...( $("featureSelection").value === "percentile" ? {
        percentile: Number($("featureSelectionPercentile").value),
        score: $("featureSelectionScore").value,
      } : {}),
      ...(["fpr", "fdr", "fwe"].includes($("featureSelection").value) ? {
        alpha: Number($("featureSelectionAlpha").value),
        score: $("featureSelectionScore").value,
      } : {}),
      ...(["select_from_model", "rfe"].includes($("featureSelection").value) ? {
        max_features: Number($("featureSelectionMax").value),
      } : {}),
      ...( $("featureSelection").value === "rfe" ? {
        step: Number($("featureSelectionStep").value),
      } : {}),
    },
    algorithm_params: readAlgorithmParameters($("algorithmSelectionArea"), state.selected),
    optimization: $("optimizationMethod").value === "none" ? null : {
      method: $("optimizationMethod").value,
      cv: Number($("optimizationCv").value),
      n_iter: Number($("optimizationNIter").value),
      scoring: $("optimizationScoring").value || null,
      parameter_spaces: parameterSpaces
    }
  };
}

function newConfigurationInstanceId() {
  const suffix = globalThis.crypto?.randomUUID?.().replaceAll("-", "") || `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 12)}`;
  return `cfg_${suffix}`;
}

function addAlgorithmInstance(instance, sourceId = "", definingParameter = null) {
  if (state.algorithmInstances.length >= 32) throw new Error("Select at most 32 variant or custom configurations.");
  try {
    const spaces = JSON.parse($("optimizationSpaces").value || "{}");
    const updated = copyConfigurationSearchSpace(spaces, sourceId, instance.algorithm_id, instance.instance_id);
    const instanceSpace = updated[instance.instance_id];
    if (definingParameter && instanceSpace) {
      delete instanceSpace[definingParameter];
      if (!Object.keys(instanceSpace).length) delete updated[instance.instance_id];
    }
    $("optimizationSpaces").value = JSON.stringify(updated, null, 2);
  } catch { /* Preserve invalid search text for Run validation. */ }
  state.algorithmInstances.push(instance);
}

function removeInstanceSearchSpaces(instances) {
  try {
    const spaces = JSON.parse($("optimizationSpaces").value || "{}");
    for (const instance of instances) delete spaces[instance.instance_id];
    $("optimizationSpaces").value = JSON.stringify(spaces, null, 2);
  } catch { /* Preserve malformed text for the existing configuration validator. */ }
}

function selectedFoldCount() {
  return $("foldCount").value === "custom"
    ? Number($("customFoldCount").value)
    : Number($("foldCount").value);
}

function applySavedSupervisedConfig(config) {
  if (!["classification", "regression"].includes(config.task)) throw new Error("Saved supervised task must be classification or regression.");
  if (Array.isArray(config.algorithm_instances) && config.algorithm_instances.length > 32) throw new Error("This saved experiment contains more than 32 variant or custom configurations.");
  setTask(config.task);
  state.roles = structuredClone(config.roles || {});
  state.selected = structuredClone(config.primary_algorithms || config.algorithms || config.selected_algorithms || []);
  state.algorithmParams = structuredClone(config.algorithm_params || {});
  state.algorithmInstances = Array.isArray(config.algorithm_instances)
    ? structuredClone(config.algorithm_instances) : [];
  state.algorithmInstances = removeCanonicalNativeDefaultInstances(state.selected, state.algorithmInstances, currentAlgorithms());
  const knownModes = new Set(currentAlgorithms().flatMap((algorithm) =>
    selectableParameterVariants(algorithm).map(({ parameter, value }) => algorithmVariantKey(algorithm.id, parameter, value))));
  const restoredModes = new Set();
  for (const instance of state.algorithmInstances) {
    if (!instance.selection_variant_key) continue;
    if (!knownModes.has(instance.selection_variant_key) || restoredModes.has(instance.selection_variant_key)) {
      delete instance.selection_variant_key;
    } else restoredModes.add(instance.selection_variant_key);
  }
  state.algorithmInstancesByTask[config.task] = structuredClone(state.algorithmInstances);
  state.importedConfigExtras = Object.fromEntries(Object.entries(config).filter(([key]) => ![
    "schema_version", "learning_paradigm", "paradigm", "task", "roles", "algorithms", "selected_algorithms",
    "evaluation_method", "n_splits", "folds", "repeats", "training_size", "test_size", "random_state",
    "max_rows", "custom_max_rows", "debug_details", "auc_aggregation", "metric_average", "positive_class",
    "algorithm_params", "algorithm_instances", "primary_algorithms", "optimization", "preprocessing", "feature_selection", "explainability", "workload_confirmation",
  ].includes(key)));
  const direct = {
    evaluation_method: "evaluationMethod", n_splits: "foldCount", p_out: "leaveP", group_p_out: "leaveGroupsP",
    time_gap: "timeGap", time_test_size: "timeTestSize", repeats: "repeatCount", training_size: "trainingSize",
    test_size: "testSize", random_state: "randomState", max_rows: "maxRows", custom_max_rows: "customMaxRows",
    debug_details: "debugDetails", auc_aggregation: "aucAggregation", metric_average: "metricAverage", positive_class: "positiveClass",
  };
  for (const [key, id] of Object.entries(direct)) {
    if (config[key] === undefined || !$(id)) continue;
    if ($(id).type === "checkbox") $(id).checked = Boolean(config[key]);
    else $(id).value = config[key] ?? "";
  }
  const preprocessing = config.preprocessing || {};
  for (const [key, id] of Object.entries({
    numeric_imputation: "numericImputation", numeric_fill_value: "numericFillValue",
    categorical_imputation: "categoricalImputation", categorical_fill_value: "categoricalFillValue",
    missing_indicators: "missingIndicators", scaling: "featureScaling",
    row_normalization: "rowNormalization", numeric_transform: "numericTransform",
    power_method: "powerMethod", quantile_output: "quantileOutput",
    quantile_n_quantiles: "quantileCount", clip_quantile: "clipQuantile",
    encoding: "categoricalEncoding", imputation_neighbors: "imputationNeighbors",
    imputation_max_iter: "imputationMaxIter", discretization: "discretization",
    discretization_bins: "discretizationBins", target_encoder_cv: "targetEncoderCv",
    max_categories: "maxCategories", hashing_features: "hashingFeatures", min_category_frequency: "minCategoryFrequency",
    feature_extraction: "featureExtraction", polynomial_degree: "polynomialDegree",
    polynomial_interaction_only: "polynomialInteractionOnly", feature_components: "featureComponents",
  })) {
    if (preprocessing[key] === undefined) continue;
    if ($(id).type === "checkbox") $(id).checked = Boolean(preprocessing[key]);
    else $(id).value = preprocessing[key];
  }
  const selection = config.feature_selection || {};
  const selectionValues = { method: "featureSelection", k: "featureSelectionK", score: "featureSelectionScore", threshold: "featureSelectionThreshold", percentile: "featureSelectionPercentile", alpha: "featureSelectionAlpha", max_features: "featureSelectionMax", step: "featureSelectionStep" };
  for (const [key, id] of Object.entries(selectionValues)) if (selection[key] !== undefined) $(id).value = selection[key];
  const optimization = config.optimization || null;
  $("optimizationMethod").value = optimization?.method || "none";
  if (optimization) {
    $("optimizationCv").value = optimization.cv ?? 3;
    $("optimizationNIter").value = optimization.n_iter ?? 10;
    $("optimizationScoring").value = optimization.scoring || "";
    $("optimizationSpaces").value = JSON.stringify(optimization.parameter_spaces || {}, null, 2);
  }
  $("permutationImportance").checked = Boolean(config.explainability?.permutation_importance);
  updateEvaluationControls();
  renderAlgorithms();
  persistDatasetSession();
  showMessage("Saved configuration applied locally. Confirm the current dataset and settings before running.", "warn");
}

function applyAdvisorPlan(plan) {
  if (!plan || plan.paradigm !== "supervised" || plan.dataset_id !== state.datasetId) throw new Error("The Advisor plan no longer matches the active supervised dataset. Re-analyze the current dataset.");
  const previous = buildConfig();
  try { sessionStorage.setItem("mlbench.advisor.previous-supervised.v1", JSON.stringify(previous)); } catch { /* The plan can still be applied for this page lifetime. */ }
  const merged = { ...previous, ...plan.config, task: plan.task, learning_paradigm: "supervised" };
  if (plan.config.preprocessing) merged.preprocessing = { ...previous.preprocessing, ...plan.config.preprocessing };
  if (plan.config.roles) merged.roles = { ...previous.roles, ...plan.config.roles };
  applySavedSupervisedConfig(merged);
  $("advisorRestore").classList.remove("hidden");
  return merged;
}

$("advisorRestore").addEventListener("click", () => {
  try {
    const previous = JSON.parse(sessionStorage.getItem("mlbench.advisor.previous-supervised.v1") || "null");
    if (!previous) throw new Error("No previous configuration snapshot is available in this browser session.");
    applySavedSupervisedConfig(previous);
    sessionStorage.removeItem("mlbench.advisor.previous-supervised.v1");
    $("advisorRestore").classList.add("hidden");
  } catch (error) { showMessage(`Could not restore previous settings: ${error.message}`, "error"); }
});

async function consumeAdvisorPlan() {
  let plan;
  try { plan = JSON.parse(localStorage.getItem("mlBenchmark:advisor:pending") || "null"); } catch { plan = null; }
  if (!plan) return;
  try {
    if (plan.paradigm === "supervised") {
      applyAdvisorPlan(plan);
      localStorage.removeItem("mlBenchmark:advisor:pending");
      if (plan.quick_benchmark) await runBenchmark();
    }
  } catch (error) { showMessage(`Advisor configuration was not applied: ${error.message}`, "error"); }
}

function validateSavedSupervisedConfig(config) {
  const values = [
    ["evaluationMethod", config.evaluation_method], ["maxRows", config.max_rows], ["aucAggregation", config.auc_aggregation],
    ["metricAverage", config.metric_average], ["featureSelection", config.feature_selection?.method],
    ["optimizationMethod", config.optimization?.method || "none"],
    ["numericImputation", config.preprocessing?.numeric_imputation], ["categoricalImputation", config.preprocessing?.categorical_imputation],
    ["featureScaling", config.preprocessing?.scaling], ["categoricalEncoding", config.preprocessing?.encoding],
    ["discretization", config.preprocessing?.discretization], ["featureSelectionScore", config.feature_selection?.score],
  ];
  const issues = [];
  for (const [id, value] of values) {
    if (value === undefined || value === null) continue;
    const control = $(id);
    const customRowLimit = id === "maxRows" && /^\d+$/.test(String(value));
    if (control?.tagName === "SELECT" && !customRowLimit && !Array.from(control.options).some((option) => option.value === String(value))) issues.push(`${id}=${value}`);
  }
  return issues;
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

  const totalRows = state.datasetInfo?.total_rows;
  if (!Number.isSafeInteger(totalRows) || totalRows < 0) {
    summary.textContent = "Full dataset row count is unavailable; the server will validate the authoritative dataset.";
    return "";
  }
  const available = totalRows;
  if (available === 0) {
    summary.textContent = "The selected dataset is empty.";
    return "The selected dataset contains no rows. Select another dataset or restore a non-empty version.";
  }
  if (["group_kfold", "stratified_group_kfold", "group_shuffle_split", "leave_one_group_out", "leave_p_groups_out", "time_series_split", "predefined_split"].includes($("evaluationMethod").value) && $("maxRows").value !== "All rows") {
    summary.textContent = `Using all ${available.toLocaleString()} rows`;
    return "Group, time-series, and predefined splits require All rows. Select the group, time, or split role in the data table.";
  }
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
  const minimumRows = ["kfold", "stratified_kfold", "repeated_kfold", "group_kfold", "stratified_group_kfold", "time_series_split"].includes(method)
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
  const stratifiedGroupOption = $("evaluationMethod").querySelector('option[value="stratified_group_kfold"]');
  const stratifiedShuffleOption = $("evaluationMethod").querySelector('option[value="stratified_shuffle_split"]');
  stratifiedGroupOption.disabled = state.task !== "classification";
  stratifiedShuffleOption.disabled = state.task !== "classification";
  if (state.task !== "classification" && $("evaluationMethod").value === "stratified_group_kfold") {
    $("evaluationMethod").value = "group_kfold";
  }
  if (state.task !== "classification" && $("evaluationMethod").value === "stratified_shuffle_split") {
    $("evaluationMethod").value = "shuffle_split";
  }
  const method = $("evaluationMethod").value;
  const crossValidation = method !== "holdout";
  const foldEvaluation = ["kfold", "stratified_kfold", "repeated_kfold", "group_kfold", "stratified_group_kfold", "time_series_split"].includes(method);
  const repeated = ["repeated_random_split", "repeated_kfold", "shuffle_split", "stratified_shuffle_split", "group_shuffle_split"].includes(method);
  $("leavePControl").classList.toggle("hidden", method !== "leave_p_out");
  $("leaveGroupsPControl").classList.toggle("hidden", method !== "leave_p_groups_out");
  $("timeSeriesControl").classList.toggle("hidden", method !== "time_series_split");
  $("externalTestControl").classList.toggle("hidden", method !== "external_test");
  const optimize = $("optimizationMethod").value !== "none";
  $("optimizationSettings").classList.toggle("hidden", !optimize);
  $("optimizationSpacesControl").classList.toggle("hidden", !optimize);
  $("optimizationHelp").classList.toggle("hidden", !optimize);
  $("foldCountControl").classList.toggle("hidden", !foldEvaluation);
  $("customFoldCount").classList.toggle("hidden", !foldEvaluation || $("foldCount").value !== "custom");
  $("repeatCountControl").classList.toggle("hidden", !repeated);
  $("trainingSizeControl").classList.toggle("hidden", method !== "repeated_random_split");
  $("testSplitControl").classList.toggle("hidden", crossValidation && !["shuffle_split", "stratified_shuffle_split", "group_shuffle_split"].includes(method));
  $("aucAggregationControl").classList.toggle("hidden", state.task !== "classification");
  $("metricAverageControl").classList.toggle("hidden", state.task !== "classification");
  $("positiveClassControl").classList.toggle("hidden", state.task !== "classification");
  const selectionMethod = $("featureSelection").value;
  $("featureSelectionKControl").classList.toggle("hidden", selectionMethod !== "k_best");
  $("featureSelectionScoreControl").classList.toggle("hidden", !["k_best", "percentile", "fpr", "fdr", "fwe"].includes(selectionMethod));
  $("featureSelectionAlphaControl").classList.toggle("hidden", !["fpr", "fdr", "fwe"].includes(selectionMethod));
  const chiSquareOption = $("featureSelectionScore").querySelector('option[value="chi2"]');
  if (chiSquareOption) chiSquareOption.disabled = state.task !== "classification";
  if (state.task !== "classification" && $("featureSelectionScore").value === "chi2") $("featureSelectionScore").value = "f";
  $("featureSelectionThresholdControl").classList.toggle("hidden", selectionMethod !== "variance");
  $("featureSelectionPercentileControl").classList.toggle("hidden", selectionMethod !== "percentile");
  $("featureSelectionMaxControl").classList.toggle("hidden", !["select_from_model", "rfe"].includes(selectionMethod));
  $("featureSelectionStepControl").classList.toggle("hidden", selectionMethod !== "rfe");
  const numericImputation = $("numericImputation").value;
  $("imputationNeighborsControl").classList.toggle("hidden", numericImputation !== "knn");
  $("imputationMaxIterControl").classList.toggle("hidden", numericImputation !== "iterative");
  $("numericFillValueControl").classList.toggle("hidden", numericImputation !== "constant");
  $("categoricalFillValueControl").classList.toggle("hidden", $("categoricalImputation").value !== "constant");
  $("powerMethodControl").classList.toggle("hidden", $("numericTransform").value !== "power");
  $("quantileOutputControl").classList.toggle("hidden", $("numericTransform").value !== "quantile");
  $("quantileCountControl").classList.toggle("hidden", $("numericTransform").value !== "quantile");
  const extraction = $("featureExtraction").value;
  $("polynomialDegreeControl").classList.toggle("hidden", extraction !== "polynomial");
  $("polynomialInteractionControl").classList.toggle("hidden", extraction !== "polynomial");
  $("featureComponentsControl").classList.toggle("hidden", !["pca", "truncated_svd"].includes(extraction));
  $("targetEncoderCvControl").classList.toggle("hidden", $("categoricalEncoding").value !== "target");
  $("discretizationBinsControl").classList.toggle("hidden", $("discretization").value === "none");
  $("maxCategoriesControl").classList.toggle("hidden", $("categoricalEncoding").value !== "onehot");
  $("minCategoryFrequencyControl").classList.toggle("hidden", $("categoricalEncoding").value !== "onehot");
  $("hashingFeaturesControl").classList.toggle("hidden", $("categoricalEncoding").value !== "hashing");
  const rowLimitError = updateRowLimitControl();
  $("rowLimitMessage").textContent = rowLimitError;
  updateWorkloadEstimate();
}

function updateWorkloadEstimate() {
  const output = $("workloadEstimate");
  if (!output) return;
  const availableRows = Number(state.datasetInfo?.total_rows || 0);
  if (!availableRows || (!state.selected.length && !state.algorithmInstances.length)) {
    applyVariantWorkloadCosts($("algorithmSelectionArea"), null, {
      warningFitUnits: state.workloadLimits.high_cost_warning_fit_units,
      softFitLimit: state.workloadLimits.soft_fit_units,
    });
    output.textContent = "Select algorithms and a dataset to estimate evaluation workload locally.";
    return;
  }
  const targetName = Object.entries(state.roles || {}).find(([, role]) => ["target", "target_clf", "target_reg"].includes(role))?.[0];
  const targetColumn = state.columnInfo.find((column) => column.name === targetName);
  const rawNumericTargetRows = targetColumn?.numeric_value_count;
  const numericTargetRows = state.task === "regression" && rawNumericTargetRows !== null && rawNumericTargetRows !== undefined && rawNumericTargetRows !== ""
    ? Number(rawNumericTargetRows)
    : NaN;
  let rows = Number.isSafeInteger(numericTargetRows) && numericTargetRows >= 0
    ? Math.min(availableRows, numericTargetRows)
    : availableRows;
  const rowLimit = $("maxRows").value;
  if (rowLimit === "Custom") {
    const custom = Number($("customMaxRows").value);
    if (custom > 0) rows = Math.min(rows, custom);
  } else if (rowLimit !== "All rows" && Number(rowLimit) > 0) {
    rows = Math.min(rows, Number(rowLimit));
  }
  const method = $("evaluationMethod").value;
  const searchMethod = $("optimizationMethod").value;
  let optimization = null;
  if (searchMethod !== "none") {
    try {
      optimization = {
        method: searchMethod,
        cv: Number($("optimizationCv").value),
        n_iter: Number($("optimizationNIter").value),
        parameter_spaces: JSON.parse($("optimizationSpaces").value || "{}"),
      };
    } catch {
      output.textContent = "Enter valid parameter-space JSON to estimate workload.";
      return;
    }
  }
  const precomputedKernel = Object.values(state.algorithmParams || {}).some((parameters) => parameters?.kernel === "precomputed") ||
    (state.algorithmInstances || []).some((instance) => instance.parameters?.kernel === "precomputed") ||
    Object.values(optimization?.parameter_spaces || {}).some((space) => Array.isArray(space?.kernel) && space.kernel.includes("precomputed"));
  const estimate = estimateBenchmarkWorkload({
    algorithms: currentAlgorithms(), selected: state.selected,
    algorithmParams: state.algorithmParams, evaluationMethod: method,
    algorithmInstances: state.algorithmInstances,
    folds: selectedFoldCount(), repeats: Number($("repeatCount").value),
    rows,
    featureSelection: {
      method: $("featureSelection").value,
      step: Number($("featureSelectionStep").value || 0.2),
    },
    preprocessing: {
      numeric_imputation: $("numericImputation").value,
      numeric_fill_value: Number($("numericFillValue").value || 0),
      imputation_max_iter: Number($("imputationMaxIter").value || 5),
      categorical_imputation: $("categoricalImputation").value,
      categorical_fill_value: $("categoricalFillValue").value,
      missing_indicators: $("missingIndicators").checked,
      scaling: $("featureScaling").value,
      row_normalization: $("rowNormalization").value,
      numeric_transform: $("numericTransform").value,
      power_method: $("powerMethod").value,
      quantile_output: $("quantileOutput").value,
      quantile_n_quantiles: Number($("quantileCount").value || 100),
      clip_quantile: Number($("clipQuantile").value || 0),
      encoding: $("categoricalEncoding").value,
      max_categories: Number($("maxCategories").value || 1000),
      hashing_features: Number($("hashingFeatures").value || 256),
      min_category_frequency: Number($("minCategoryFrequency").value || 1),
      feature_extraction: $("featureExtraction").value,
      polynomial_degree: Number($("polynomialDegree").value || 2),
      polynomial_interaction_only: $("polynomialInteractionOnly").checked,
      feature_components: Number($("featureComponents").value || 2),
      target_encoder_cv: Number($("targetEncoderCv").value || 5),
      discretization: $("discretization").value,
      discretization_bins: Number($("discretizationBins").value || 5),
    },
    numericFeatures: precomputedKernel
      ? Object.values(state.roles).filter((role) => role === "kernel").length
      : Object.values(state.roles).filter((role) => role === "num").length,
    categoricalFeatures: precomputedKernel ? 0 : Object.values(state.roles).filter((role) => role === "cat").length,
    precomputedKernel,
    targetClassCount: state.task === "classification"
      ? Number(state.columnInfo.find((column) => state.roles[column.name] === "target_clf" || state.roles[column.name] === "target")?.non_missing_unique_count || 1) : 1,
    categoricalFeatureStats: state.columnInfo.filter((column) => state.roles[column.name] === "cat").map((column) => ({
      unique: column.non_missing_unique_count, missing: column.missing_values > 0,
    })),
    explainability: $("permutationImportance").checked,
    testSize: Number($("testSize").value || 0.2),
    trainingSize: Number($("trainingSize").value || 70),
    pOut: method === "leave_p_groups_out" ? Number($("leaveGroupsP").value) : Number($("leaveP").value),
    optimization,
    softFitLimit: state.workloadLimits.soft_fit_units,
    hardFitLimit: state.workloadLimits.hard_fit_units,
    gaussianProcessWorkLimit: state.workloadLimits.gaussian_process_work,
    gaussianProcessKernelBytesLimit: state.workloadLimits.gaussian_process_kernel_bytes,
    highCostWarningFitUnits: state.workloadLimits.high_cost_warning_fit_units,
    includeDetails: true,
  });
  if (!estimate) {
    state.workloadEstimate = null;
    applyVariantWorkloadCosts($("algorithmSelectionArea"), null, {
      warningFitUnits: state.workloadLimits.high_cost_warning_fit_units,
      softFitLimit: state.workloadLimits.soft_fit_units,
    });
    output.textContent = "Select algorithms and a dataset to estimate evaluation workload locally.";
    return;
  }
  state.workloadEstimate = estimate;
  applyVariantWorkloadCosts($("algorithmSelectionArea"), estimate, {
    warningFitUnits: state.workloadLimits.high_cost_warning_fit_units,
    softFitLimit: state.workloadLimits.soft_fit_units,
  });
  const upperBound = ["leave_one_group_out", "leave_p_groups_out", "predefined_split"].includes(method)
    ? " Row-based upper bound for this split type."
    : "";
  const polynomialSummary = estimate.polynomialExpandedFeatures
    ? ` Polynomial expansion: up to ${estimate.polynomialExpandedFeatures.toLocaleString()} output columns, ${(estimate.polynomialExpansionBytes / (1024 ** 2)).toFixed(1)} MiB of conservative dense temporaries, and ${estimate.polynomialExpansionWork.toLocaleString()} operation-proxy units.` : "";
  output.textContent = estimate.exceedsLimit || estimate.overHardLimit || estimate.preprocessingWorkUnits > 5000 || estimate.explanationPredictionEvaluations > 50_000_000
    ? `Estimated workload exceeds a mandatory server limit. Hard fit limit: ${state.workloadLimits.hard_fit_units.toLocaleString()}; reduce algorithms, folds/repeats, ensemble sizes, or search candidates. Other preprocessing and explanation caps cannot be confirmed away.${polynomialSummary}${upperBound}`
    : `Local estimate: ${estimate.fitUnits.toLocaleString()} estimator-fit workload units (an estimate, not a count of actual fit calls; ${state.workloadLimits.soft_fit_units.toLocaleString()} recommended, ${state.workloadLimits.hard_fit_units.toLocaleString()} hard), ${estimate.preprocessingWorkUnits.toLocaleString()} million preprocessing work units, and ${estimate.explanationPredictionEvaluations.toLocaleString()} held-out prediction evaluations across ${estimate.outerSplits.toLocaleString()} outer split(s). Includes feature selection, ensemble trees, Stacking inner fits, and requested permutation importance; server limits are enforced before training.${polynomialSummary}${upperBound}`;
}

function openDecisionDialog(title, detail, actions) {
  const dialog = $("benchmarkDecisionDialog");
  $("benchmarkDecisionTitle").textContent = title;
  $("benchmarkDecisionDetail").textContent = detail;
  const buttons = $("benchmarkDecisionActions");
  buttons.innerHTML = actions.map(({ value, label, primary }) =>
    `<button type="button" data-decision="${escapeHtml(value)}" class="rounded-lg px-3 py-2 text-sm font-semibold ${primary ? "bg-emerald-400 text-slate-950" : "border border-slate-700 text-slate-200"}">${escapeHtml(label)}</button>`
  ).join("");
  return new Promise((resolve) => {
    const finish = (value) => {
      dialog.removeEventListener("cancel", onCancel);
      buttons.removeEventListener("click", onClick);
      dialog.close();
      resolve(value);
    };
    const onCancel = () => finish("cancel");
    const onClick = (event) => {
      const button = event.target.closest("[data-decision]");
      if (button) finish(button.dataset.decision);
    };
    dialog.addEventListener("cancel", onCancel, { once: true });
    buttons.addEventListener("click", onClick);
    dialog.showModal();
  });
}

function applyBenchmarkConfiguration(config) {
  $("evaluationMethod").value = config.evaluation_method;
  const requestedFolds = Number(config.n_splits || 5);
  $("foldCount").value = [2, 3, 5, 10].includes(requestedFolds) ? String(requestedFolds) : "custom";
  $("customFoldCount").value = String(requestedFolds);
  $("repeatCount").value = config.repeats;
  $("optimizationMethod").value = config.optimization?.method || "none";
  if (config.optimization) {
    $("optimizationCv").value = config.optimization.cv;
    $("optimizationNIter").value = config.optimization.n_iter;
    $("optimizationSpaces").value = JSON.stringify(config.optimization.parameter_spaces || {}, null, 2);
  }
  $("permutationImportance").checked = Boolean(config.explainability?.permutation_importance);
  if (config.feature_selection?.step !== undefined) $("featureSelectionStep").value = config.feature_selection.step;
  state.algorithmParams = structuredClone(config.algorithm_params || {});
  if (Array.isArray(config.algorithm_instances)) state.algorithmInstances = structuredClone(config.algorithm_instances);
  renderAlgorithms();
  updateEvaluationControls();
}

async function requestLightweightPreset(config) {
  const proposal = lightweightPreset(config);
  if (!proposal.changes.length) {
    showMessage("The current configuration has no supported lightweight preset changes.", "warn");
    return false;
  }
  const summary = proposal.changes.map(({ path, from, to }) => `${path}: ${JSON.stringify(from)} → ${JSON.stringify(to)}`).join("\n");
  if (await openDecisionDialog("Review lightweight preset changes", summary, [
    { value: "apply", label: "Apply Preset & Continue", primary: true },
    { value: "cancel", label: "Cancel" },
  ]) !== "apply") return false;
  state.originalPresetConfig = structuredClone(config);
  $("restoreBenchmarkPreset").classList.remove("hidden");
  applyBenchmarkConfiguration(proposal.config);
  return true;
}

async function confirmHighWorkload(config, estimate) {
  const soft = state.workloadLimits.soft_fit_units;
  const hard = state.workloadLimits.hard_fit_units;
  const abovePercent = Math.max(0, (estimate.fitUnits - soft) / soft * 100);
  const contributors = (estimate.contributors || []).slice(0, 5).map((item) => {
    const instance = state.algorithmInstances.find((entry) => entry.instance_id === item.id);
    return `${instance?.label || algorithmName(instance?.algorithm_id || item.id)}: ${item.fitUnits.toLocaleString()} fits`;
  }).join("\n");
  const warnings = (estimate.warnings || []).map((warning) => `Warning: ${warning}`).join("\n");
  const detail = [
    `Estimated estimator-fit workload units: ${estimate.fitUnits.toLocaleString()} (workload proxy, not an actual fit-call count)`,
    `Recommended soft limit: ${soft.toLocaleString()} · hard limit: ${hard.toLocaleString()}`,
    `${abovePercent.toFixed(1)}% above the recommended limit`,
    `Selected configurations: ${(config.primary_algorithms || config.algorithms).length + (config.algorithm_instances?.length || 0)} · evaluation: ${config.evaluation_method} · folds: ${["kfold", "stratified_kfold", "repeated_kfold", "group_kfold", "stratified_group_kfold", "time_series_split"].includes(config.evaluation_method) ? config.n_splits : "not applicable"} · repeats: ${["repeated_random_split", "repeated_kfold", "shuffle_split", "stratified_shuffle_split", "group_shuffle_split"].includes(config.evaluation_method) ? config.repeats : 1}`,
    `Search candidates: ${estimate.searchCandidateCount || 0}`,
    `Main contributors:\n${contributors || "No single dominant contributor"}`,
    `Estimated feature matrix: ${(estimate.memoryEstimateBytes / (1024 ** 2)).toFixed(1)} MiB`,
    estimate.polynomialExpandedFeatures ? `Polynomial expansion: up to ${estimate.polynomialExpandedFeatures.toLocaleString()} output columns, ${(estimate.polynomialExpansionBytes / (1024 ** 2)).toFixed(1)} MiB conservative dense temporary estimate, ${estimate.polynomialExpansionWork.toLocaleString()} operation-proxy units` : "",
    warnings,
    "The hard limit and memory estimate are server protections, not a guarantee of available host capacity.",
  ].filter(Boolean).join("\n\n");
  return openDecisionDialog("High workload confirmation", detail, [
    { value: "confirm", label: "Confirm & Run Benchmark", primary: true },
    { value: "preset", label: "Use Lightweight Preset" },
    { value: "cancel", label: "Cancel" },
  ]);
}

async function runBenchmark() {
  if (state.runPending || state.decisionPending) return;
  state.decisionPending = true;
  try {
    await runBenchmarkFlow();
  } catch (error) {
    showMessage(`Could not prepare the benchmark: ${error?.message || "Unknown frontend error."}`, "error");
  } finally {
    state.decisionPending = false;
    if (state.runPending && !activeRunController) {
      state.runPending = false;
      $("runBenchmark").disabled = false;
      $("runBenchmark").innerHTML = "<span>Run Selected Algorithms</span>";
    }
  }
}

async function runBenchmarkFlow() {
  if (state.runPending) return;
  const datasetSequenceAtStart = datasetMutationSequence;
  if (supervisedDatasetWorkspace.hasUnsavedChanges()) return showMessage("Apply or discard the dataset editor changes before running a benchmark.", "warn");
  if (state.uploadPending || state.restorePending) return showMessage("Wait for the selected dataset to finish loading.", "warn");
  if (!state.datasetId) return showMessage(state.datasetUnavailable
    ? "The saved dataset is no longer available to this session. Select an accessible dataset or upload it again."
    : "Upload a CSV, JSON, TXT, or XLSX dataset or select a saved dataset first.", "warn");
  if (!state.selected.length && !state.algorithmInstances.length) return showMessage("Select at least one algorithm or variant.", "warn");
  if ($("evaluationMethod").value === "external_test" && !state.externalTestFile) {
    return showMessage("Choose an external test dataset.", "warn");
  }
  const rowLimitError = updateRowLimitControl();
  $("rowLimitMessage").textContent = rowLimitError;
  if (rowLimitError) return showMessage(rowLimitError, "error");

  const targetRoles = state.task === "classification" ? ["target", "target_clf"] : ["target", "target_reg"];
  const targetCount = Object.values(state.roles).filter((role) => targetRoles.includes(role)).length;
  if (targetCount !== 1) {
    const message = `In Assigned Role, choose exactly one ${state.task} target column.`;
    $("targetRoleMessage").textContent = message;
    $("targetRoleMessage").classList.remove("hidden");
    return showMessage(message, "warn");
  }
  $("targetRoleMessage").classList.add("hidden");
  const featureCount = Object.values(state.roles).filter((role) => role === "num" || role === "cat").length;
  if (featureCount < 1) return showMessage("Assign at least one column as a numeric or categorical feature.", "warn");

  const targetName = Object.entries(state.roles).find(([, role]) => targetRoles.includes(role))?.[0];
  const targetColumn = state.columnInfo.find((column) => column.name === targetName);
  const recommendation = state.task === "classification"
    ? targetRecommendation(targetColumn, state.datasetInfo?.total_rows || 0)
    : null;
  if (recommendation) {
    const numericSuggestion = recommendation.kind === "regression";
    const decision = await openDecisionDialog(
      numericSuggestion ? "Review numeric target" : "Review possible identifier target",
      numericSuggestion
        ? `Target “${recommendation.name}” has ${recommendation.unique.toLocaleString()} distinct numeric values in ${state.datasetInfo.total_rows.toLocaleString()} rows. If it represents a continuous measurement, Regression may be more suitable. This check is advisory; no task or setting will change unless selected.`
        : `Target “${recommendation.name}” has ${recommendation.unique.toLocaleString()} distinct values across ${state.datasetInfo.total_rows.toLocaleString()} rows and resembles an identifier. Inspect the class distribution before proceeding.`,
      numericSuggestion
        ? [{ value: "regression", label: "Switch to Regression", primary: true }, { value: "continue", label: "Keep Classification" }, { value: "cancel", label: "Cancel" }]
        : [{ value: "edit", label: "Edit Target" }, { value: "continue", label: "Keep Classification", primary: true }, { value: "cancel", label: "Cancel" }],
    );
    if (decision === "regression") { setTask("regression"); return; }
    if (decision === "cancel" || decision === "edit") return;
  }

  const classDistribution = targetColumn?.class_distribution;
  if (state.task === "classification" && classDistribution?.available && !classDistribution.truncated) {
    const originalClasses = classDistribution.top_values || [];
    const rowLimitValue = $("maxRows").value;
    const requestedRows = rowLimitValue === "All rows" ? state.datasetInfo.total_rows
      : rowLimitValue === "Custom" ? Number($("customMaxRows").value) : Number(rowLimitValue);
    const usedRows = Math.min(state.datasetInfo.total_rows, requestedRows || state.datasetInfo.total_rows);
    const estimatedSample = sampledClassCounts(targetColumn, usedRows, 2);
    const expectedCounts = estimatedSample?.map(({ after }) => after) || originalClasses.map(({ count }) => Number(count));
    const smallestSelectedClass = expectedCounts.length ? Math.min(...expectedCounts) : 0;
    const method = $("evaluationMethod").value;
    const stratified = ["stratified_kfold", "repeated_kfold"].includes(method);
    const requestedFolds = selectedFoldCount();
    const requiredClassRows = stratified ? requestedFolds : 2;
    const originalMinimumForSampling = Number(classDistribution.minimum_class_count || 0);
    const needsMoreRowsForRowLimit = usedRows < state.datasetInfo.total_rows &&
      usedRows < originalClasses.length * requiredClassRows && originalMinimumForSampling >= requiredClassRows;
    if (needsMoreRowsForRowLimit) {
      const choice = await openDecisionDialog(
        "Row limit cannot preserve the required class rows",
        `The selected row limit allows ${usedRows.toLocaleString()} rows, but this classification setup needs at least ${originalClasses.length * (stratified ? requestedFolds : 2)} rows to retain all ${originalClasses.length} classes. No rows will be duplicated or classes removed. Choose All Rows or edit the target/evaluation settings.`,
        [{ value: "all_rows", label: "Use All Rows", primary: true }, { value: "edit", label: "Edit Settings" }, { value: "cancel", label: "Cancel" }],
      );
      if (choice === "all_rows") {
        $("maxRows").value = "All rows";
        updateEvaluationControls();
      } else return;
    }
    if (!stratified && smallestSelectedClass < 2) {
      const insufficient = originalClasses.filter(({ count }) => Number(count) < 2)
        .map(({ value, count }) => `${value}: ${count}`).join(", ");
      const choice = await openDecisionDialog(
        "Classification needs at least two rows per class",
        `${usedRows < state.datasetInfo.total_rows ? "The selected rows cannot preserve every class." : "The original dataset contains a rare class."} Insufficient class(es): ${insufficient || "class counts are unavailable"}. Holdout and cross-validation need enough examples to train and evaluate every class. Review the target or add labeled examples; confirmation cannot make this configuration valid.`,
        [{ value: "edit", label: "Edit Target / Evaluation", primary: true }, { value: "cancel", label: "Cancel" }],
      );
      if (choice !== "edit") return;
      return;
    }
    if (stratified && smallestSelectedClass > 0 && smallestSelectedClass < requestedFolds) {
      const labelCounts = (estimatedSample || originalClasses.map(({ value, count }) => ({ label: value, after: count })))
        .filter(({ after }) => Number(after) < requestedFolds)
        .map(({ label, after }) => `${label}: ${after}`)
        .join(", ");
      const originalMinimum = originalMinimumForSampling;
      const rowLimitCausedConstraint = usedRows < state.datasetInfo.total_rows && originalMinimum >= requestedFolds;
      const detail = `${rowLimitCausedConstraint ? "The requested row limit" : "The original target distribution"} cannot support ${requestedFolds} stratified folds. Smallest selected class: ${smallestSelectedClass}; maximum feasible folds: ${smallestSelectedClass}. Insufficient classes: ${labelCounts || "unavailable"}.${rowLimitCausedConstraint ? " Increase the row limit or use all rows." : " A row limit cannot fix genuinely rare classes; reduce folds or choose a valid evaluation method."}`;
      const actions = smallestSelectedClass >= 2
        ? [{ value: "folds", label: `Use ${smallestSelectedClass} Folds`, primary: true }, ...(rowLimitCausedConstraint ? [{ value: "all_rows", label: "Use All Rows" }] : []), { value: "edit", label: "Edit Settings" }, { value: "cancel", label: "Cancel" }]
        : [{ value: "edit", label: "Edit Target / Evaluation" }, { value: "cancel", label: "Cancel" }];
      const choice = await openDecisionDialog("Stratified folds need more class rows", detail, actions);
      if (choice === "folds") {
        const feasible = Math.min(20, smallestSelectedClass);
        $("foldCount").value = [2, 3, 5, 10].includes(feasible) ? String(feasible) : "custom";
        $("customFoldCount").value = String(feasible);
        updateEvaluationControls();
      } else if (choice === "all_rows") {
        $("maxRows").value = "All rows";
        updateEvaluationControls();
      } else return;
    }
    if ($("optimizationMethod").value !== "none") {
      const classCountsForSearch = estimatedSample?.map(({ after }) => Number(after)) || originalClasses.map(({ count }) => Number(count));
      const maxInnerFolds = maximumFeasibleInnerFolds(
        classCountsForSearch, method, selectedFoldCount(), Number($("testSize").value || 0.2), Number($("trainingSize").value || 70),
      );
      const requestedInnerFolds = Number($("optimizationCv").value);
      if (maxInnerFolds !== null && requestedInnerFolds > maxInnerFolds) {
        const choice = await openDecisionDialog(
          "Nested search needs fewer inner folds",
          `From the selected class counts and outer evaluation, the smallest outer training class is estimated to have ${maxInnerFolds} rows. Inner stratified search currently requests ${requestedInnerFolds} folds. This estimate applies only to the listed stratified/holdout split methods; the server checks the actual rows in every outer fold before fitting.`,
          maxInnerFolds >= 2
            ? [{ value: "inner_folds", label: `Use ${maxInnerFolds} Inner Folds`, primary: true }, { value: "edit", label: "Edit Settings" }, { value: "cancel", label: "Cancel" }]
            : [{ value: "edit", label: "Edit Target / Outer Evaluation", primary: true }, { value: "cancel", label: "Cancel" }],
        );
        if (choice === "inner_folds") {
          $("optimizationCv").value = String(Math.min(10, maxInnerFolds));
          updateEvaluationControls();
        } else return;
      }
    }
  }

  const validationConfig = buildConfig();
  const validation = validateDatasetConfiguration(validationConfig, {
    total_rows: state.datasetInfo?.total_rows,
    columns: state.columnInfo,
  }, [...currentAlgorithms()], "supervised", { skipClassDistribution: true });
  if (validation.errors.length) return showMessage(validation.errors.join("\n"), "error");
  const notices = [...validation.warnings, ...validation.recommendations];
  if (notices.length) {
    const choice = await openDecisionDialog(
      "Review dataset and configuration",
      notices.join("\n\n"),
      [{ value: "continue", label: "Continue with this configuration", primary: true }, { value: "edit", label: "Edit settings" }, { value: "cancel", label: "Cancel" }],
    );
    if (choice !== "continue") return;
  }

  let currentConfig = JSON.parse(JSON.stringify(buildConfig()));
  let estimate = state.workloadEstimate;
  if (!estimate) return showMessage("The local workload estimate is unavailable. Correct the configuration before running.", "error");
  const localConfigurationKey = canonicalConfiguration(currentConfig);
  if (state.serverWorkloadEstimate?.configurationKey === localConfigurationKey) {
    estimate = {
      ...estimate,
      fitUnits: Math.max(estimate.fitUnits, state.serverWorkloadEstimate.fitUnits),
      warnings: [...(estimate.warnings || []), "The server previously calculated a higher workload for this exact configuration."],
    };
    estimate.overSoftLimit = estimate.fitUnits > state.workloadLimits.soft_fit_units;
    estimate.overHardLimit = estimate.fitUnits > state.workloadLimits.hard_fit_units;
    estimate.exceedsLimit = estimate.exceedsLimit || estimate.overHardLimit || estimate.preprocessingWorkUnits === null ||
      estimate.preprocessingWorkUnits > 5000 || estimate.explanationPredictionEvaluations > 50_000_000;
    state.workloadEstimate = estimate;
  } else state.serverWorkloadEstimate = null;
  if (estimate.exceedsLimit) return showMessage("This configuration exceeds a mandatory workload limit. Reduce the workload; confirmation cannot override the limit.", "error");
  let workloadAccepted = false;
  let selectedHighCost = currentAlgorithms().some((item) =>
    item.cost_metadata?.requires_workload_confirmation &&
    (state.selected.includes(item.id) || state.algorithmInstances.some((instance) => instance.algorithm_id === item.id)));
  const hasPrecomputedKernel = () => Object.values(currentConfig.algorithm_params || {}).some((parameters) => parameters?.kernel === "precomputed") ||
    (currentConfig.algorithm_instances || []).some((instance) => instance.parameters?.kernel === "precomputed") ||
    Object.values(currentConfig.optimization?.parameter_spaces || {}).some((space) => Array.isArray(space?.kernel) && space.kernel.includes("precomputed"));
  selectedHighCost = selectedHighCost || hasPrecomputedKernel();
  while (estimate.overSoftLimit || selectedHighCost) {
    const decision = await confirmHighWorkload(currentConfig, estimate);
    if (decision === "cancel") return;
    if (decision === "preset") {
      const applied = await requestLightweightPreset(currentConfig);
      if (!applied) return;
      updateWorkloadEstimate();
      currentConfig = JSON.parse(JSON.stringify(buildConfig()));
      estimate = state.workloadEstimate;
      selectedHighCost = currentAlgorithms().some((item) =>
        item.cost_metadata?.requires_workload_confirmation &&
        (state.selected.includes(item.id) || state.algorithmInstances.some((instance) => instance.algorithm_id === item.id)));
      selectedHighCost = selectedHighCost || hasPrecomputedKernel();
      if (!estimate || estimate.exceedsLimit) return showMessage("The lightweight preset still exceeds a mandatory workload limit. Adjust settings before running.", "error");
      continue;
    }
    workloadAccepted = true;
    break;
  }
  const confirmationDigest = await configurationDigest(currentConfig);
  const latestConfig = JSON.parse(JSON.stringify(buildConfig()));
  if (await configurationDigest(latestConfig) !== confirmationDigest) {
    updateWorkloadEstimate();
    showMessage("The configuration changed while the dialog was open. Review the updated workload and run again.", "warn");
    return;
  }
  currentConfig.workload_confirmation = {
    accepted: workloadAccepted,
    estimated_fit_units: estimate.fitUnits,
    configuration_digest: confirmationDigest,
  };
  const submittedConfigurationDigest = confirmationDigest;
  if (datasetSequenceAtStart !== datasetMutationSequence) return showMessage("The active dataset changed. Review its column roles and run again.", "warn");

  state.runPending = true;
  $("runBenchmark").disabled = true;
  $("runBenchmark").innerHTML = "<span>Running models...</span>";
  clearResultViews();
  showMessage("Submitting benchmark to the bounded background queue…", "info");
  const requestId = ++runSequence;
  const taskAtStart = state.task;
  const datasetAtStart = state.datasetId;
  const controller = new AbortController();
  activeRunController = controller;

  try {
    const benchmarkConfig = currentConfig;
    const datasetName = state.datasetInfo?.filename || state.file?.name || null;
    if (!datasetAtStart) throw new Error("Upload and save the supervised dataset before queuing a background job.");
    let testDatasetId = null;
    if (benchmarkConfig.evaluation_method === "external_test" && state.externalTestFile) {
      const testPreview = await previewDataset(state.externalTestFile, "supervised");
      if (!validDatasetPreview(testPreview)) throw new Error("The external dataset could not be saved. Select it again and retry.");
      testDatasetId = testPreview.dataset_id;
    }
    if (requestId !== runSequence || controller.signal.aborted) return;
    const submitted = await submitBackgroundJob("supervised", {
      dataset_id: datasetAtStart, test_dataset_id: testDatasetId, config: benchmarkConfig,
    }, controller.signal);
    try { sessionStorage.setItem("mlbench.jobs.last.v1", submitted.job.job_id); } catch { /* Polling does not require storage. */ }
    const job = await waitForBackgroundResult(submitted.job.job_id, (id) => getBackgroundJob(id, controller.signal), {
      onStatus: (current) => {
        if (requestId === runSequence) showMessage(`Benchmark ${current.status}: ${current.stage || "waiting for worker"}. Job Manager remains available for queue controls.`, "info");
      },
    });
    if (requestId !== runSequence) return;
    state.result = job.result;
    resultsRenderer.renderResults(job.result);
    storeCurrentDashboardResult(job.result, {
      paradigm: "supervised",
      config: job.result.report_metadata?.configuration || job.result.configuration || benchmarkConfig,
      dataset: {
        name: datasetName,
        rows: state.datasetInfo?.total_rows ?? null,
        columns: state.datasetInfo?.total_columns ?? null,
      },
    });
    showMessage("Benchmark completed. Detailed results are displayed in this page; the Analytics Dashboard is optional.", "success");
  } catch (err) {
    if (requestId === runSequence && err.name !== "AbortError") {
      if (err.payload?.code === "workload_estimate_mismatch" && Number.isInteger(err.payload.estimated_fit_units)) {
        state.serverWorkloadEstimate = {
          fitUnits: err.payload.estimated_fit_units,
          configurationKey: canonicalConfiguration(latestConfig),
          submittedDigest: submittedConfigurationDigest,
        };
        showMessage(`No models were started. The server estimated ${err.payload.estimated_fit_units.toLocaleString()} fit units, higher than the browser estimate. Press Run again to review and confirm this exact configuration, or reduce its workload.`, "warn");
      } else showMessage(err.message || "Benchmark failed.", "error");
    }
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
$("externalTestDataset").addEventListener("change", (e) => {
  state.externalTestFile = e.target.files[0] || null;
  if (state.externalTestFile) showMessage(`External test dataset selected: ${state.externalTestFile.name}.`, "info");
});
$("resultsJsonFile").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    const parsed = JSON.parse(await file.text());
    const validated = await validateParadigmImport("supervised", "results", parsed);
    if (!validated?.valid) throw new Error("The result file could not be validated for Supervised.");
    resultsRenderer.renderResults(parsed);
    state.result = parsed;
    storeCurrentDashboardResult(parsed, {
      paradigm: "supervised", config: parsed.report_metadata?.configuration || parsed.configuration || buildConfig(),
      dataset: { name: parsed.report_metadata?.dataset_name || parsed.dataset?.name || state.datasetInfo?.filename || null,
        rows: parsed.report_metadata?.dataset_rows ?? state.datasetInfo?.total_rows ?? null,
        columns: parsed.report_metadata?.dataset_columns ?? state.datasetInfo?.total_columns ?? null },
    });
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
  state.selected = defaultSelectedAlgorithmIds(currentAlgorithms());
  removeInstanceSearchSpaces(state.algorithmInstances.filter((instance) => instance.selection_variant_key));
  state.algorithmInstances = removeSelectionVariantInstances(state.algorithmInstances);
  renderAlgorithms();
});
$("clearAll").addEventListener("click", () => {
  state.selected = [];
  removeInstanceSearchSpaces(state.algorithmInstances);
  state.algorithmInstances = [];
  renderAlgorithms();
});
$("presetClfBtn").addEventListener("click", () => setTask("classification"));
$("presetRegBtn").addEventListener("click", () => setTask("regression"));
$("evaluationMethod").addEventListener("change", updateEvaluationControls);
$("optimizationMethod").addEventListener("change", updateEvaluationControls);
$("permutationImportance").addEventListener("change", updateEvaluationControls);
$("featureSelection").addEventListener("change", updateEvaluationControls);
for (const id of ["numericImputation", "categoricalImputation", "categoricalEncoding", "discretization", "numericTransform", "featureExtraction"]) {
  $(id).addEventListener("change", updateEvaluationControls);
}
$("maxRows").addEventListener("change", updateEvaluationControls);
$("customMaxRows").addEventListener("input", updateEvaluationControls);
for (const id of ["foldCount", "customFoldCount", "repeatCount", "leaveP", "leaveGroupsP", "trainingSize", "testSize", "timeGap", "timeTestSize", "optimizationCv", "optimizationNIter", "optimizationSpaces", "imputationNeighbors", "imputationMaxIter", "targetEncoderCv", "maxCategories", "discretizationBins", "featureSelectionK", "featureSelectionThreshold", "featureSelectionPercentile", "featureSelectionAlpha", "featureSelectionMax", "featureSelectionStep", "numericFillValue", "categoricalFillValue", "quantileCount", "clipQuantile", "minCategoryFrequency", "polynomialDegree", "featureComponents"]) {
  $(id).addEventListener("input", updateEvaluationControls);
}
updateEvaluationControls();
$("runBenchmark").addEventListener("click", runBenchmark);
$("resetBenchmarkDefaults").addEventListener("click", () => {
  resetConfigurationControls($, SUPERVISED_DEFAULTS);
  $("evaluationMethod").value = state.task === "classification" ? "stratified_kfold" : "kfold";
  state.algorithmParams = {};
  state.importedConfigExtras = {};
  updateEvaluationControls();
  renderAlgorithms();
  updateWorkloadEstimate();
  showMessage("Application defaults restored. Selected algorithms, dataset, and column roles were preserved.", "info");
});
$("restoreBenchmarkPreset").addEventListener("click", () => {
  if (!state.originalPresetConfig) return;
  applyBenchmarkConfiguration(state.originalPresetConfig);
  state.originalPresetConfig = null;
  $("restoreBenchmarkPreset").classList.add("hidden");
  showMessage("Restored the configuration from before the lightweight preset.", "success");
});
$("dataExplorer").addEventListener("toggle", () => {
  if ($("dataExplorer").open) renderDataExplorerView();
});
$("rankingTask").addEventListener("change", updateRankingMethods);
$("rankingMethods").addEventListener("change", updateRankingMethods);
$("rankingTarget").addEventListener("change", () => { featureRankingResult = null; renderFeatureRankingResults(); $("rankingStatus").textContent = "Target changed; calculate scores again."; });
$("rankingBins").addEventListener("change", () => { featureRankingResult = null; renderFeatureRankingResults(); $("rankingStatus").textContent = "Discretization changed; calculate scores again."; });
$("runFeatureRanking").addEventListener("click", calculateFeatureRanking);
$("rankingSortScore").addEventListener("change", renderFeatureRankingResults);
$("rankingFilter").addEventListener("input", renderFeatureRankingResults);
$("rankingTopCount").addEventListener("input", renderFeatureRankingResults);
$("rankingResults").addEventListener("change", (event) => {
  const feature = event.target?.dataset?.rankingFeature;
  if (!feature) return;
  if (event.target.checked) featureRankingSelected.add(feature); else featureRankingSelected.delete(feature);
  renderFeatureRankingResults();
});
$("rankingExportCsv").addEventListener("click", () => {
  if (featureRankingResult) downloadLocalText(exportFeatureRankingCsv(featureRankingResult), "feature_ranking.csv", "text/csv;charset=utf-8");
});
$("rankingExportJson").addEventListener("click", () => {
  if (!featureRankingResult) return;
  const explanations = Object.fromEntries(featureRankingResult.methods.map((method) => [method, FEATURE_RANKING_EXPLANATIONS[method]]));
  const payload = JSON.parse(exportFeatureRankingJson(featureRankingResult));
  downloadLocalText(JSON.stringify({ ...payload, explanations }, null, 2), "feature_ranking.json", "application/json;charset=utf-8");
});
$("rankingCopyFeatures").addEventListener("click", async () => {
  if (!featureRankingSelected.size) { $("rankingStatus").textContent = "Select one or more feature rows first."; return; }
  const names = [...featureRankingSelected].join("\n");
  try { await navigator.clipboard.writeText(names); $("rankingStatus").textContent = "Feature names copied locally. Dataset and benchmark settings were not changed."; }
  catch { $("rankingStatus").textContent = "Clipboard is unavailable. Selected feature names: " + names; }
});
for (const id of ["explorerColumn", "explorerMode", "explorerX", "explorerY", "explorerClassTarget"]) {
  $(id).addEventListener("change", renderDataExplorerView);
}
$("explorerFilter").addEventListener("input", renderDataExplorerView);
$("explorerSortBy").addEventListener("change", renderDataExplorerView);
$("explorerSortDirection").addEventListener("click", () => {
  explorerSortDescending = !explorerSortDescending;
  $("explorerSortDirection").textContent = explorerSortDescending ? "Descending" : "Ascending";
  renderDataExplorerView();
});
$("explorerExportJson").addEventListener("click", () => {
  if (state.preview) downloadLocalText(exportDataExplorerJson(state.preview), "dataset_summary.json", "application/json;charset=utf-8");
});
$("explorerExportCsv").addEventListener("click", () => {
  if (state.preview) downloadLocalText(exportDataExplorerCsv(state.preview), "dataset_summary.csv", "text/csv;charset=utf-8");
});
$("explorerExportSvg").addEventListener("click", () => {
  const chart = $("dataExplorerView").querySelector("svg");
  if (!chart) return showMessage("Select a chart view before exporting SVG.", "warn");
  downloadSvg(chart.outerHTML, "data_explorer_chart.svg");
});
$("explorerExportPng").addEventListener("click", async () => {
  const chart = $("dataExplorerView").querySelector("svg");
  if (!chart) return showMessage("Select a chart view before exporting PNG.", "warn");
  try {
    await downloadPng(chart.outerHTML, "data_explorer_chart.png");
  } catch (error) {
    showMessage(error.message || "Could not export the chart as PNG.", "error");
  }
});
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
      "metric_average", "positive_class", "algorithm_params", "optimization",
      "preprocessing", "feature_selection", "explainability",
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
    const methods = ["holdout", "kfold", "stratified_kfold", "repeated_random_split", "repeated_kfold", "group_kfold", "stratified_group_kfold", "shuffle_split", "stratified_shuffle_split", "group_shuffle_split", "leave_one_group_out", "leave_p_groups_out", "time_series_split", "leave_one_out", "leave_p_out", "predefined_split", "external_test"];
    $("evaluationMethod").value = methods.includes(cfg.evaluation_method) ? cfg.evaluation_method : (cfg.task === "classification" ? "stratified_kfold" : "kfold");
    const savedFolds = Number(cfg.n_splits || 5);
    $("foldCount").value = [2, 3, 5, 10].includes(savedFolds) ? String(savedFolds) : "custom";
    $("customFoldCount").value = String(savedFolds);
    $("leaveP").value = Number.isInteger(Number(cfg.p_out)) && Number(cfg.p_out) >= 1 ? String(Number(cfg.p_out)) : "1";
    $("leaveGroupsP").value = Number.isInteger(Number(cfg.group_p_out)) && Number(cfg.group_p_out) >= 1 ? String(Number(cfg.group_p_out)) : "1";
    $("timeGap").value = Number.isInteger(Number(cfg.time_gap)) && Number(cfg.time_gap) >= 0 ? String(Number(cfg.time_gap)) : "0";
    $("timeTestSize").value = Number.isInteger(Number(cfg.time_test_size)) && Number(cfg.time_test_size) >= 1 ? String(Number(cfg.time_test_size)) : "";
    $("repeatCount").value = Number.isInteger(Number(cfg.repeats)) && Number(cfg.repeats) >= 2 && Number(cfg.repeats) <= 100 ? String(Number(cfg.repeats)) : "10";
    $("trainingSize").value = Number.isFinite(Number(cfg.training_size)) && Number(cfg.training_size) >= 10 && Number(cfg.training_size) <= 90 ? String(Number(cfg.training_size)) : "70";
    $("aucAggregation").value = ["pooled_oof", "mean_valid_folds"].includes(cfg.auc_aggregation) ? cfg.auc_aggregation : "pooled_oof";
    $("metricAverage").value = ["weighted", "macro", "micro", "binary"].includes(cfg.metric_average) ? cfg.metric_average : "weighted";
    $("positiveClass").value = cfg.positive_class == null ? "" : String(cfg.positive_class);
    const preprocessing = cfg.preprocessing || {};
    $("numericImputation").value = ["median", "mean", "most_frequent", "constant", "knn", "iterative"].includes(preprocessing.numeric_imputation) ? preprocessing.numeric_imputation : "median";
    $("numericFillValue").value = Number.isFinite(Number(preprocessing.numeric_fill_value)) ? String(Number(preprocessing.numeric_fill_value)) : "0";
    $("categoricalImputation").value = ["most_frequent", "constant"].includes(preprocessing.categorical_imputation) ? preprocessing.categorical_imputation : "most_frequent";
    $("categoricalFillValue").value = typeof preprocessing.categorical_fill_value === "string" && preprocessing.categorical_fill_value.length <= 128 ? preprocessing.categorical_fill_value : "missing";
    $("missingIndicators").checked = preprocessing.missing_indicators === true;
    $("featureScaling").value = ["auto", "standard", "none", "minmax", "robust", "maxabs"].includes(preprocessing.scaling) ? preprocessing.scaling : "auto";
    $("rowNormalization").value = ["none", "l1", "l2", "max"].includes(preprocessing.row_normalization) ? preprocessing.row_normalization : "none";
    $("numericTransform").value = ["none", "log1p", "signed_log1p", "power", "quantile"].includes(preprocessing.numeric_transform) ? preprocessing.numeric_transform : "none";
    $("powerMethod").value = preprocessing.power_method === "box-cox" ? "box-cox" : "yeo-johnson";
    $("quantileOutput").value = preprocessing.quantile_output === "normal" ? "normal" : "uniform";
    $("quantileCount").value = Number.isInteger(Number(preprocessing.quantile_n_quantiles)) && Number(preprocessing.quantile_n_quantiles) >= 10 && Number(preprocessing.quantile_n_quantiles) <= 1000 ? String(Number(preprocessing.quantile_n_quantiles)) : "100";
    $("clipQuantile").value = Number.isFinite(Number(preprocessing.clip_quantile)) && Number(preprocessing.clip_quantile) >= 0 && Number(preprocessing.clip_quantile) < 0.5 ? String(Number(preprocessing.clip_quantile)) : "0";
    $("categoricalEncoding").value = ["onehot", "ordinal", "target", "frequency", "count", "hashing"].includes(preprocessing.encoding) ? preprocessing.encoding : "onehot";
    $("featureExtraction").value = ["none", "polynomial", "pca", "truncated_svd"].includes(preprocessing.feature_extraction) ? preprocessing.feature_extraction : "none";
    $("polynomialDegree").value = Number.isInteger(Number(preprocessing.polynomial_degree)) && Number(preprocessing.polynomial_degree) >= 2 && Number(preprocessing.polynomial_degree) <= 3 ? String(Number(preprocessing.polynomial_degree)) : "2";
    $("polynomialInteractionOnly").checked = preprocessing.polynomial_interaction_only === true;
    $("featureComponents").value = Number.isInteger(Number(preprocessing.feature_components)) && Number(preprocessing.feature_components) >= 1 && Number(preprocessing.feature_components) <= 500 ? String(Number(preprocessing.feature_components)) : "2";
    $("imputationNeighbors").value = Number.isInteger(Number(preprocessing.imputation_neighbors)) && Number(preprocessing.imputation_neighbors) >= 1 && Number(preprocessing.imputation_neighbors) <= 20 ? String(Number(preprocessing.imputation_neighbors)) : "5";
    $("imputationMaxIter").value = Number.isInteger(Number(preprocessing.imputation_max_iter)) && Number(preprocessing.imputation_max_iter) >= 1 && Number(preprocessing.imputation_max_iter) <= 5 ? String(Number(preprocessing.imputation_max_iter)) : "5";
    $("discretization").value = ["none", "uniform", "quantile", "kmeans"].includes(preprocessing.discretization) ? preprocessing.discretization : "none";
    $("discretizationBins").value = Number.isInteger(Number(preprocessing.discretization_bins)) && Number(preprocessing.discretization_bins) >= 2 && Number(preprocessing.discretization_bins) <= 64 ? String(Number(preprocessing.discretization_bins)) : "5";
    $("targetEncoderCv").value = Number.isInteger(Number(preprocessing.target_encoder_cv)) && Number(preprocessing.target_encoder_cv) >= 2 && Number(preprocessing.target_encoder_cv) <= 10 ? String(Number(preprocessing.target_encoder_cv)) : "5";
    $("maxCategories").value = Number.isInteger(Number(preprocessing.max_categories)) && Number(preprocessing.max_categories) >= 2 && Number(preprocessing.max_categories) <= 1000 ? String(Number(preprocessing.max_categories)) : "1000";
    $("hashingFeatures").value = Number.isInteger(Number(preprocessing.hashing_features)) && Number(preprocessing.hashing_features) >= 8 && Number(preprocessing.hashing_features) <= 20000 ? String(Number(preprocessing.hashing_features)) : "256";
    $("minCategoryFrequency").value = Number.isInteger(Number(preprocessing.min_category_frequency)) && Number(preprocessing.min_category_frequency) >= 1 && Number(preprocessing.min_category_frequency) <= 1000 ? String(Number(preprocessing.min_category_frequency)) : "1";
    const featureSelection = cfg.feature_selection || {};
    $("featureSelection").value = ["none", "variance", "k_best", "percentile", "fpr", "fdr", "fwe", "select_from_model", "rfe"].includes(featureSelection.method) ? featureSelection.method : "none";
    $("featureSelectionK").value = Number.isInteger(Number(featureSelection.k)) && Number(featureSelection.k) > 0 ? String(Number(featureSelection.k)) : "10";
    $("featureSelectionThreshold").value = Number.isFinite(Number(featureSelection.threshold)) && Number(featureSelection.threshold) >= 0 ? String(Number(featureSelection.threshold)) : "0";
    $("featureSelectionScore").value = ["mutual_info", "chi2"].includes(featureSelection.score) ? featureSelection.score : "f";
    $("featureSelectionPercentile").value = Number.isInteger(Number(featureSelection.percentile)) && Number(featureSelection.percentile) >= 1 && Number(featureSelection.percentile) <= 100 ? String(Number(featureSelection.percentile)) : "20";
    $("featureSelectionAlpha").value = Number.isFinite(Number(featureSelection.alpha)) && Number(featureSelection.alpha) > 0 && Number(featureSelection.alpha) <= 1 ? String(Number(featureSelection.alpha)) : "0.05";
    $("featureSelectionMax").value = Number.isInteger(Number(featureSelection.max_features)) && Number(featureSelection.max_features) >= 1 && Number(featureSelection.max_features) <= 200 ? String(Number(featureSelection.max_features)) : "10";
    $("featureSelectionStep").value = Number.isFinite(Number(featureSelection.step)) && Number(featureSelection.step) >= 0.05 && Number(featureSelection.step) <= 0.5 ? String(Number(featureSelection.step)) : "0.2";
    const optimization = cfg.optimization;
    const searchMethods = ["grid_search", "random_search", "successive_halving_grid", "successive_halving_random"];
    $("optimizationMethod").value = searchMethods.includes(optimization?.method) ? optimization.method : "none";
    $("optimizationCv").value = Number.isInteger(Number(optimization?.cv)) && Number(optimization.cv) >= 2 && Number(optimization.cv) <= 10 ? String(Number(optimization.cv)) : "3";
    $("optimizationNIter").value = Number.isInteger(Number(optimization?.n_iter)) && Number(optimization.n_iter) >= 1 && Number(optimization.n_iter) <= 100 ? String(Number(optimization.n_iter)) : "10";
    $("optimizationScoring").value = typeof optimization?.scoring === "string" ? optimization.scoring : "";
    $("optimizationSpaces").value = JSON.stringify(optimization?.parameter_spaces || {}, null, 2);
    $("debugDetails").checked = cfg.debug_details === true;
    $("permutationImportance").checked = cfg.explainability?.permutation_importance === true;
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
    });
    reportTab.location.replace(`/benchmark-report.html?report_id=${encodeURIComponent(payload.report_id)}`);
    showMessage("The report is opening in a new tab.", "success");
  } catch (error) {
    reportTab.close();
    showMessage(error.message || "The report could not be created.", "error");
  }
}
$("generateReport").addEventListener("click", generateBenchmarkReport);
$("openModelManager")?.addEventListener("click", () => {
  if (!Array.isArray(state.result?.models) || !state.result.models.some((model) => model?.status === "success")) {
    showMessage("Complete a benchmark with at least one successful algorithm before training a final model.", "warn");
    return;
  }
  if (!state.datasetId) {
    showMessage("The selected dataset is not retained on the server. Upload or restore it before training a final model.", "warn");
    return;
  }
  const config = buildConfig();
  const benchmarkModels = (state.result?.models || []).filter((model) => config.algorithms.includes(model.algorithm || model.algorithm_id)).map((model) => ({
    algorithm: model.algorithm || model.algorithm_id,
    status: model.status,
    metrics: model.metrics,
  }));
  const draft = {
    dataset_id: state.datasetId,
    dataset_name: state.datasetInfo?.filename || "Uploaded dataset",
    dataset_rows: state.datasetInfo?.total_rows || null,
    target_class_count: state.task === "classification"
      ? Number(state.columnInfo.find((column) => state.roles[column.name] === "target_clf" || state.roles[column.name] === "target")?.non_missing_unique_count || 1) : 1,
    benchmark_successful_algorithms: benchmarkModels.filter((model) => model.status === "success").map((model) => model.algorithm),
    config,
    benchmark_result: benchmarkModels.length ? {
      evaluation_method: config.evaluation_method,
      models: benchmarkModels,
    } : null,
  };
  try {
    sessionStorage.setItem("mlbench.model-manager.draft.v1", JSON.stringify(draft));
    window.location.assign("/model-manager.html");
  } catch {
    showMessage("The reviewed model configuration could not be stored for the Model Manager. Check browser storage and try again.", "error");
  }
});
$("dismissBannerBtn").addEventListener("click", () => showMessage(""));
$("detailAlgoSelect").addEventListener("change", resultsRenderer.renderAlgorithmDetail);
$("comparisonArea").addEventListener("click", (event) => {
  const button = event.target.closest("[data-tree-visualization]");
  if (!button || !state.result?.run_id) return;
  const algorithmId = button.dataset.configurationInstanceId || button.dataset.treeVisualization;
  const params = new URLSearchParams({
    run_id: state.result.run_id,
    algorithm_id: algorithmId
  });
  const targetName = `mlbench-inspection-${state.result.run_id}-${algorithmId}`.replace(/[^a-zA-Z0-9_-]/g, "_");
  let inspectionWindow = inspectionWindows.get(targetName);
  if (!inspectionWindow || inspectionWindow.closed) {
    inspectionWindow = window.open(`/tree-visualization.html?${params}`, targetName);
    if (!inspectionWindow) return;
    inspectionWindow.opener = null;
    inspectionWindows.set(targetName, inspectionWindow);
  }
  inspectionWindow.focus();
});

checkServer();
renderAlgorithms();
Promise.allSettled([refreshAlgorithms(), restoreDatasetSession()]).then(async (results) => {
  for (const item of results) if (item.status === "rejected") showMessage(`Workspace restore failed: ${item.reason?.message || item.reason}`, "error");
  if (requestedQuery.get("task") && ["classification", "regression"].includes(requestedQuery.get("task"))) setTask(requestedQuery.get("task"));
  await consumeAdvisorPlan();
  const requestedJobId = requestedQuery.get("job_id");
  if (requestedJobId && !requestedQuery.get("paradigm")) {
    try {
      const job = await waitForBackgroundResult(requestedJobId, getBackgroundJob, {
        onStatus: (current) => showMessage(`Benchmark ${current.status}: ${current.stage || "waiting for worker"}.`, "info"),
      });
      if (job.operation !== "supervised") throw new Error("This job is not a supervised benchmark.");
      state.result = job.result;
      resultsRenderer.renderResults(job.result);
      storeCurrentDashboardResult(job.result, {
        paradigm: "supervised",
        config: job.result.report_metadata?.configuration || job.result.configuration || buildConfig(),
        dataset: {
          name: job.result.report_metadata?.dataset_name || state.datasetInfo?.filename || null,
          rows: job.result.report_metadata?.dataset_rows ?? state.datasetInfo?.total_rows ?? null,
          columns: job.result.report_metadata?.dataset_columns ?? state.datasetInfo?.total_columns ?? null,
        },
      });
      showMessage("Detailed supervised results opened from the retained background job.", "success");
    } catch (error) { showMessage(`Could not open detailed job results: ${error.message}`, "error"); }
  }
  const tool = requestedQuery.get("tool");
  if (tool === "cleaning") await supervisedDatasetWorkspace.openEditor();
  if (tool === "code") $("pythonCodeDialog").showModal();
  if (tool === "ranking") {
    $("dataExplorer").classList.remove("hidden");
    $("dataExplorer").open = true;
    $("featureRanking").open = true;
    $("featureRanking").scrollIntoView({ block: "start" });
  }
  if (location.hash === "#dataExplorer") { $("dataExplorer").open = true; $("dataExplorer").scrollIntoView({ block: "start" }); }
});
try {
  const completedJobResult = sessionStorage.getItem("mlbench.jobs.supervised-result.v1");
  if (completedJobResult) {
    sessionStorage.removeItem("mlbench.jobs.supervised-result.v1");
    state.result = JSON.parse(completedJobResult);
    resultsRenderer.renderResults(state.result);
    showMessage("Opened completed background-job results in the existing supervised result views.", "success");
  }
} catch (error) {
  showMessage(`The completed result could not be restored in the existing result views: ${error.message}`, "error");
}
