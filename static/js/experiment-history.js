import { createExperimentId, createExperimentRecord, compareExperiments, EXPERIMENT_LIMITS, migrateExperimentRecord, summarizeExperiment } from "./utils/experiment-schema.mjs";
import { createExperimentStorage } from "./utils/experiment-storage.mjs";
import { registerPythonCodeGeneratorContext } from "./python-code-generator.js";
import { escapeHtml, formatMetricValue, metricDefinition, metricDefinitionsForModels, metricExportLabel, metricLabel } from "./utils/formatters.js";
import { openDashboardInNewTab } from "./utils/dashboard-data.mjs";

const contexts = new Map();
const storage = createExperimentStorage();
let mounted = false;
let currentRecord = null;

export function registerExperimentContext(paradigm, provider) {
  if (typeof provider !== "function") throw new TypeError("Experiment context provider must be a function.");
  contexts.set(paradigm, provider);
}

const localDownload = (value, filename, type) => {
  const blob = new Blob([value], { type });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 0);
};

const safeFileName = (name) => String(name || "experiment").replace(/[^a-zA-Z0-9_-]+/g, "_").slice(0, 80) || "experiment";

export function mountExperimentHistory(panels, catalogProvider = () => []) {
  if (mounted) return;
  mounted = true;
  const panel = document.createElement("section");
  panel.dataset.paradigmPanel = "experiment-history";
  panel.className = "hidden space-y-5";
  panel.innerHTML = `
    <section class="rounded-2xl border border-slate-800 bg-slate-900 p-5 space-y-4">
      <div class="flex flex-wrap items-start justify-between gap-3"><div><h2 class="text-xl font-bold text-white">Experiment History</h2><p class="mt-1 text-sm text-slate-400">Saved locally in this browser. Dataset files and fitted models are never stored here.</p></div><div class="flex flex-wrap gap-2"><button type="button" data-history-dashboard class="rounded-lg border border-sky-500/30 px-3 py-2 text-xs text-sky-300">Open Dashboard</button><button type="button" data-history-statistics class="rounded-lg border border-amber-500/30 px-3 py-2 text-xs text-amber-300">Statistical Analysis</button><button type="button" data-history-backup class="rounded-lg border border-slate-700 px-3 py-2 text-xs">Export Backup</button><button type="button" data-history-import-trigger class="rounded-lg border border-slate-700 px-3 py-2 text-xs">Import JSON</button><input data-history-import type="file" accept=".json,application/json" class="hidden"><button type="button" data-history-compare class="rounded-lg border border-sky-500/30 px-3 py-2 text-xs text-sky-300">Compare Selected</button><button type="button" data-history-export-selected class="rounded-lg border border-slate-700 px-3 py-2 text-xs">Export Selected</button><button type="button" data-history-delete-selected class="rounded-lg border border-rose-500/30 px-3 py-2 text-xs text-rose-300">Delete Selected</button></div></div>
      <div class="flex flex-wrap items-center gap-3 rounded-xl border border-slate-800 bg-slate-950/60 p-3 text-xs"><span data-history-storage>Loading local storage…</span><span class="text-slate-500">Limits: ${EXPERIMENT_LIMITS.maxRecords} records · 5 MiB each · 50 MiB total</span></div>
      <div class="grid gap-2 md:grid-cols-5"><label class="text-xs text-slate-400">Search<input data-history-search type="search" class="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white" placeholder="Name or tag"></label><label class="text-xs text-slate-400">Paradigm<select data-history-paradigm class="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"><option value="">All paradigms</option><option>supervised</option><option>unsupervised</option><option>semi_supervised</option><option>self_supervised</option><option>reinforcement</option></select></label><label class="text-xs text-slate-400">Dataset<input data-history-dataset type="search" class="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white" placeholder="Dataset name"></label><label class="text-xs text-slate-400">Algorithm<input data-history-algorithm type="search" class="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white" placeholder="Algorithm ID or name"></label><label class="text-xs text-slate-400">Sort<select data-history-sort class="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"><option value="modified_desc">Recently modified</option><option value="created_desc">Recently created</option><option value="name_asc">Name</option></select></label></div>
      <p data-history-status class="text-sm text-slate-300" role="status"></p>
      <div class="overflow-x-auto rounded-xl border border-slate-800"><table class="w-full min-w-[780px] text-left text-sm"><thead class="bg-slate-950 text-xs uppercase text-slate-500"><tr><th class="p-3"><input data-history-select-all type="checkbox" aria-label="Select all visible experiments"></th><th class="p-3">Experiment</th><th class="p-3">Paradigm / Dataset</th><th class="p-3">Algorithms</th><th class="p-3">Updated</th><th class="p-3">Actions</th></tr></thead><tbody data-history-rows></tbody></table></div>
      <div class="flex items-center justify-between text-xs"><button type="button" data-history-prev class="rounded-lg border border-slate-700 px-3 py-2">Previous</button><span data-history-page></span><button type="button" data-history-next class="rounded-lg border border-slate-700 px-3 py-2">Next</button></div>
    </section>
    <section data-history-detail class="hidden rounded-2xl border border-slate-800 bg-slate-900 p-5 space-y-4"></section>
    <section data-history-compare class="hidden rounded-2xl border border-slate-800 bg-slate-900 p-5 space-y-3"></section>`;
  panels.appendChild(panel);

  const rows = panel.querySelector("[data-history-rows]");
  const status = panel.querySelector("[data-history-status]");
  const detailPane = panel.querySelector("[data-history-detail]");
  const comparePane = panel.querySelector("[data-history-compare]");
  let summaries = [];
  let selected = new Set();
  let pageNumber = 0;
  let loadedDetails = new Map();

  registerPythonCodeGeneratorContext("saved_experiment", () => {
    if (!currentRecord) throw new Error("Open a saved experiment first.");
    const config = currentRecord.configuration;
    return {
      config,
      result: { configuration: config, runtime_versions: currentRecord.runtime_versions, models: currentRecord.result.models },
      catalog: catalogProvider(),
      context: { datasetFilename: currentRecord.dataset?.name || "dataset.csv", runtimeVersions: currentRecord.runtime_versions },
    };
  });

  function visibleSummaries() {
    const query = panel.querySelector("[data-history-search]").value.trim().toLowerCase();
    const paradigm = panel.querySelector("[data-history-paradigm]").value;
    const dataset = panel.querySelector("[data-history-dataset]").value.trim().toLowerCase();
    const algorithm = panel.querySelector("[data-history-algorithm]").value.trim().toLowerCase();
    const filtered = summaries.filter((record) => {
      if (paradigm && record.learning_paradigm !== paradigm) return false;
      if (dataset && !String(record.dataset?.name || "").toLowerCase().includes(dataset)) return false;
      if (algorithm && !(record.algorithms || []).some((item) => String(item).toLowerCase().includes(algorithm)) && !(record.metrics || []).some((item) => String(item.name || "").toLowerCase().includes(algorithm))) return false;
      const searchable = [record.name, record.description, record.dataset?.name, ...(record.tags || []), ...(record.algorithms || []), ...(record.metrics || []).map((item) => item.name)].join(" ").toLowerCase();
      return !query || searchable.includes(query);
    });
    const sort = panel.querySelector("[data-history-sort]").value;
    if (sort.startsWith("metric:")) {
      const [, metricName, direction] = sort.split(":");
      const valuesFor = (record) => (record.metrics || []).map((item) => Number(item.metrics?.[metricName])).filter(Number.isFinite);
      const valueFor = (record) => {
        const values = valuesFor(record);
        return values.length ? (direction === "asc" ? Math.min(...values) : Math.max(...values)) : (direction === "asc" ? Number.POSITIVE_INFINITY : Number.NEGATIVE_INFINITY);
      };
      filtered.sort((a, b) => direction === "desc" ? valueFor(b) - valueFor(a) : valueFor(a) - valueFor(b));
    } else filtered.sort((a, b) => sort === "name_asc" ? a.name.localeCompare(b.name) : sort === "created_desc" ? String(b.created_at).localeCompare(String(a.created_at)) : String(b.modified_at).localeCompare(String(a.modified_at)));
    return filtered;
  }

  function renderList() {
    const all = visibleSummaries();
    const pages = Math.max(1, Math.ceil(all.length / EXPERIMENT_LIMITS.pageSize));
    pageNumber = Math.min(pageNumber, pages - 1);
    const slice = all.slice(pageNumber * EXPERIMENT_LIMITS.pageSize, (pageNumber + 1) * EXPERIMENT_LIMITS.pageSize);
    rows.innerHTML = slice.length ? slice.map((record) => `<tr class="border-t border-slate-800 align-top"><td class="p-3"><input type="checkbox" data-history-check="${escapeHtml(record.id)}" ${selected.has(record.id) ? "checked" : ""} aria-label="Select ${escapeHtml(record.name)}"></td><td class="p-3"><button type="button" data-history-open="${escapeHtml(record.id)}" class="font-semibold text-sky-300 hover:text-sky-200">${record.favorite ? "★ " : ""}${escapeHtml(record.name)}</button><p class="mt-1 max-w-sm truncate text-xs text-slate-500">${escapeHtml(record.description || record.tags?.join(", ") || "No description")}</p></td><td class="p-3 text-xs text-slate-300">${escapeHtml(record.learning_paradigm)}<br><span class="text-slate-500">${escapeHtml(record.dataset?.name || "No dataset")}</span></td><td class="p-3 text-xs text-slate-300">${escapeHtml((record.algorithms || []).length)} algorithms</td><td class="p-3 text-xs text-slate-400">${escapeHtml(new Date(record.modified_at).toLocaleString())}<br>${(record.bytes / 1024).toFixed(1)} KiB</td><td class="p-3"><div class="flex flex-wrap gap-1"><button type="button" data-history-restore="${escapeHtml(record.id)}" class="rounded border border-slate-700 px-2 py-1 text-xs">Restore</button><button type="button" data-history-duplicate="${escapeHtml(record.id)}" class="rounded border border-slate-700 px-2 py-1 text-xs">Duplicate</button><button type="button" data-history-favorite="${escapeHtml(record.id)}" class="rounded border border-slate-700 px-2 py-1 text-xs">${record.favorite ? "Unfavorite" : "Favorite"}</button><button type="button" data-history-delete="${escapeHtml(record.id)}" class="rounded border border-rose-500/30 px-2 py-1 text-xs text-rose-300">Delete</button></div></td></tr>`).join("") : `<tr><td colspan="6" class="p-8 text-center text-sm text-slate-500">${summaries.length ? "No experiments match these filters." : "No saved experiments yet. Save results from any learning page after a run or result import."}</td></tr>`;
    panel.querySelector("[data-history-page]").textContent = `Page ${pageNumber + 1} of ${pages} · ${all.length} matching`;
    panel.querySelector("[data-history-prev]").disabled = pageNumber === 0;
    panel.querySelector("[data-history-next]").disabled = pageNumber >= pages - 1;
    const bytes = summaries.reduce((sum, item) => sum + (Number(item.bytes) || 0), 0);
    panel.querySelector("[data-history-storage]").textContent = `${summaries.length} / ${EXPERIMENT_LIMITS.maxRecords} records · ${(bytes / 1024 / 1024).toFixed(2)} / 50 MiB`;
  }

  async function refresh() {
    try {
      summaries = await storage.listSummaries();
      const sortControl = panel.querySelector("[data-history-sort]");
      const currentSort = sortControl.value;
      const metricNames = [...new Set(summaries.flatMap((record) => (record.metrics || []).flatMap((item) => Object.entries(item.metrics || {}).filter(([, value]) => typeof value === "number" && Number.isFinite(value)).map(([name]) => name))))];
      const lowerBetter = /^(mse|mean_squared_error|rmse|root_mean_squared_error|mae|mean_absolute_error|median_absolute_error|mean_absolute_percentage_error|log_loss|brier_score_loss|davies_bouldin|calinski_harabasz_inverse)$/i;
      sortControl.innerHTML = `<option value="modified_desc">Recently modified</option><option value="created_desc">Recently created</option><option value="name_asc">Name</option>${metricNames.map((name) => `<option value="metric:${escapeHtml(name)}:${lowerBetter.test(name) ? "asc" : "desc"}">${escapeHtml(name)} · best first</option>`).join("")}`;
      sortControl.value = [...sortControl.options].some((option) => option.value === currentSort) ? currentSort : "modified_desc";
      renderList(); status.textContent = "";
    }
    catch (error) { status.textContent = error.message; status.className = "text-sm text-rose-300"; }
  }

  async function openDetail(id) {
    try {
      const record = loadedDetails.get(id) || await storage.get(id);
      if (!record) throw new Error("This experiment is no longer available in local storage.");
      loadedDetails.set(id, record);
      currentRecord = record;
      const metricRows = record.result.models.map((model) => `<tr class="border-t border-slate-800"><td class="p-2">${escapeHtml(model.algorithm_name)}</td><td class="p-2">${escapeHtml(model.status)}</td><td class="p-2 font-mono text-xs">${escapeHtml(Object.entries(model.metrics || {}).map(([name, value]) => `${metricLabel(name, value)}: ${formatMetricValue(name, value)}`).join(" · "))}</td><td class="p-2">${escapeHtml(model.training_time ?? "—")}</td><td class="p-2">${escapeHtml(model.prediction_time ?? "—")}</td></tr>`).join("");
      const modelDetails = record.result.models.filter((model) => model.error || model.confusion_matrix || model.feature_importance?.length || model.visualization_summary).map((model) => `<details class="rounded border border-slate-800 p-3"><summary class="cursor-pointer text-xs text-slate-300">${escapeHtml(model.algorithm_name)} · retained diagnostics</summary><pre class="mt-2 max-h-64 overflow-auto whitespace-pre-wrap text-xs text-slate-400">${escapeHtml(JSON.stringify({ error: model.error, confusion_matrix: model.confusion_matrix, feature_importance: model.feature_importance, visualization_summary: model.visualization_summary }, null, 2))}</pre></details>`).join("");
      const issues = modelRestoreIssues(record, catalogProvider());
      detailPane.innerHTML = `<div class="flex flex-wrap items-start justify-between gap-3"><div><h2 class="text-lg font-bold">${escapeHtml(record.name)}</h2><p class="text-xs text-slate-500">${escapeHtml(record.learning_paradigm)} · ${escapeHtml(record.dataset?.name || "No dataset")} · schema ${record.schema_version} · <a class="text-sky-400 hover:underline" href="/knowledge-center.html#topic/metrics">Metric guide</a></p></div><button type="button" data-history-close-detail class="rounded border border-slate-700 px-3 py-1 text-xs">Close</button></div>
        <div class="grid gap-2 md:grid-cols-2"><label class="text-xs text-slate-400">Name<input data-edit-name value="${escapeHtml(record.name)}" maxlength="160" class="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"></label><label class="text-xs text-slate-400">Tags (comma separated)<input data-edit-tags value="${escapeHtml((record.tags || []).join(", "))}" class="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"></label><label class="text-xs text-slate-400 md:col-span-2">Description<textarea data-edit-description maxlength="4000" class="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white">${escapeHtml(record.description || "")}</textarea></label><label class="text-xs text-slate-400 md:col-span-2">Notes<textarea data-edit-notes maxlength="10000" class="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white">${escapeHtml(record.notes || "")}</textarea></label></div>
        <div class="flex flex-wrap gap-2"><button type="button" data-history-save-metadata="${escapeHtml(id)}" class="rounded bg-sky-500 px-3 py-2 text-xs font-semibold text-slate-950">Save details</button><button type="button" data-history-restore="${escapeHtml(id)}" class="rounded border border-slate-700 px-3 py-2 text-xs">Restore configuration</button><button type="button" data-generate-python="saved_experiment" data-code-source="result" data-filename="${escapeHtml(safeFileName(record.name))}" class="rounded border border-violet-500/30 px-3 py-2 text-xs text-violet-300">Generate Python / Notebook / Requirements</button><button type="button" data-history-export="${escapeHtml(id)}" class="rounded border border-slate-700 px-3 py-2 text-xs">Export JSON</button></div>
        <p class="text-xs text-amber-300">Restoring only applies configuration in this browser. Dataset IDs may expire; no dataset is uploaded and no model is retrained.</p>
        ${issues.length ? `<div class="rounded border border-amber-500/30 bg-amber-500/5 p-3 text-xs text-amber-200">Restore checks: ${issues.map(escapeHtml).join(" · ")}</div>` : ""}
        <div class="overflow-x-auto"><table class="w-full min-w-[700px] text-left text-xs"><thead class="text-slate-500"><tr><th class="p-2">Algorithm</th><th class="p-2">Status</th><th class="p-2">Metrics</th><th class="p-2">Train time</th><th class="p-2">Predict time</th></tr></thead><tbody>${metricRows || `<tr><td class="p-3 text-slate-500">No model summaries were recorded.</td></tr>`}</tbody></table></div>
        <details><summary class="cursor-pointer text-sm text-slate-300">Configuration and provenance</summary><pre class="mt-2 max-h-96 overflow-auto rounded bg-slate-950 p-3 text-xs text-slate-400">${escapeHtml(JSON.stringify({ configuration: record.configuration, algorithm_provenance: record.algorithm_provenance, runtime_versions: record.runtime_versions }, null, 2))}</pre></details>
        ${modelDetails ? `<div class="space-y-2"><h3 class="text-sm font-semibold">Retained diagnostics</h3>${modelDetails}</div>` : ""}<p class="text-xs text-slate-500">Per-fold score summaries and bounded diagnostic summaries are retained. Server-side tree artifacts may have expired and are not stored locally.</p>`;
      detailPane.classList.remove("hidden");
    } catch (error) { status.textContent = error.message; status.className = "text-sm text-rose-300"; }
  }

  function modelRestoreIssues(record, catalog) {
    const issues = [];
    const byId = new Map((catalog || []).map((algorithm) => [algorithm.id, algorithm]));
    for (const id of record.configuration.algorithms || record.configuration.selected_algorithms || []) if (catalog?.length && !byId.has(id)) issues.push(`algorithm ${id} is no longer in the registry`);
    for (const [id, parameters] of Object.entries(record.configuration.algorithm_params || {})) {
      const algorithm = byId.get(id);
      if (!algorithm) continue;
      for (const [key, value] of Object.entries(parameters || {})) {
        const schema = algorithm.parameter_schema?.[key];
        if (algorithm.parameter_schema && !schema) { issues.push(`${id}.${key} is no longer supported`); continue; }
        if (!schema) continue;
        if (Array.isArray(schema.options) && !schema.options.some((option) => String(option) === String(value))) issues.push(`${id}.${key} value is no longer allowed`);
        const minimum = Number(schema.minimum ?? schema.min);
        const maximum = Number(schema.maximum ?? schema.max);
        if (typeof value === "number" && Number.isFinite(minimum) && value < minimum) issues.push(`${id}.${key} is below the current minimum`);
        if (typeof value === "number" && Number.isFinite(maximum) && value > maximum) issues.push(`${id}.${key} exceeds the current maximum`);
        if (schema.type === "integer" && typeof value === "number" && !Number.isInteger(value)) issues.push(`${id}.${key} is no longer an integer`);
      }
    }
    return issues;
  }

  async function persistRecord(record) {
    const summary = await storage.save(record, { allowUpdate: true });
    loadedDetails.set(record.id, record);
    const index = summaries.findIndex((item) => item.id === summary.id);
    if (index >= 0) summaries[index] = summary; else summaries.unshift(summary);
    renderList();
    return summary;
  }

  async function saveCurrent(paradigm) {
    try {
      const provider = contexts.get(paradigm);
      if (!provider) throw new Error(`No local experiment context is available for ${paradigm}.`);
      const current = provider();
      if (!current.result) throw new Error("Run or import results before saving an experiment.");
      if (!current.config) throw new Error("These results do not contain their original configuration. Import or restore the matching configuration before saving, so the history record remains accurate.");
      const record = createExperimentRecord({ config: current.config, result: current.result, dataset: current.dataset, catalog: current.catalog || catalogProvider() });
      await persistRecord(record);
      status.textContent = `Saved “${record.name}” locally. No request or additional training was performed.`;
      status.className = "text-sm text-emerald-300";
    } catch (error) { status.textContent = error.message; status.className = "text-sm text-rose-300"; }
  }

  async function restore(id, duplicate = false) {
    try {
      const record = loadedDetails.get(id) || await storage.get(id);
      if (!record) throw new Error("This experiment is no longer available.");
      const provider = contexts.get(record.learning_paradigm);
      if (!provider) throw new Error(`The ${record.learning_paradigm} page is not available in this application version.`);
      const current = provider();
      const issues = modelRestoreIssues(record, current.catalog || catalogProvider());
      const selected = record.configuration.algorithms || record.configuration.selected_algorithms || [];
      const incompatibleAlgorithms = selected.filter((id) => current.isAlgorithmCompatible && !current.isAlgorithmCompatible(id, record.configuration));
      const configIssues = current.validateConfig ? current.validateConfig(record.configuration) : [];
      if (configIssues.length) throw new Error(`Configuration was not applied because these settings are not supported by the current UI: ${configIssues.join("; ")}.`);
      if (issues.some((item) => item.startsWith("algorithm "))) throw new Error(`Configuration was not applied: ${issues.join("; ")}. Keep the saved result, or edit the configuration manually.`);
      if (incompatibleAlgorithms.length) throw new Error(`Configuration was not applied because these algorithms are incompatible with the saved task settings: ${incompatibleAlgorithms.join(", ")}.`);
      const currentFeatures = new Set((current.features || []).map(String));
      const savedFeatures = [...(record.configuration.feature_columns || []), ...Object.entries(record.configuration.roles || {}).filter(([, role]) => ["num", "cat", "group", "time", "split", "target_clf", "target_reg", "target"].includes(role)).map(([name]) => name)];
      const missingFeatures = savedFeatures.filter((name) => currentFeatures.size && !currentFeatures.has(name));
      if (missingFeatures.length) throw new Error(`Configuration was not applied because current data is missing columns: ${missingFeatures.join(", ")}. Open the saved result without data, or load the matching dataset and retry.`);
      const parameterIssues = issues.filter((item) => !item.startsWith("algorithm "));
      if (parameterIssues.length) throw new Error(`Configuration was not applied because saved parameters no longer match the registry: ${parameterIssues.join("; ")}. Edit them manually after restoring a compatible configuration.`);
      const config = structuredClone(record.configuration);
      if (duplicate) {
        config.algorithms = selected.slice();
        status.textContent = `Configuration duplicated from “${record.name}”. Review it on the ${record.learning_paradigm} page; no benchmark was started.`;
      } else status.textContent = `Configuration restored from “${record.name}”. Review the dataset and settings before running; no dataset was uploaded and no benchmark was started.`;
      await current.restore(config);
      if (record.learning_paradigm !== "supervised") document.querySelector(`[data-paradigm-page="${record.learning_paradigm.replaceAll("_", "-")}"]`)?.click();
      status.className = "text-sm text-emerald-300";
    } catch (error) { status.textContent = error.message; status.className = "text-sm text-rose-300"; }
  }

  function exportJson(records, filename) {
    const spacing = records.length === 1 ? 2 : 0;
    const metric_definitions_by_model = records.flatMap((record) => metricDefinitionsForModels(record.result.models).map((item) => ({ experiment_id: record.id, ...item })));
    localDownload(`${JSON.stringify({ schema_version: 1, metric_definitions_by_model, experiments: records }, null, spacing)}\n`, filename, "application/json;charset=utf-8");
  }

  async function showComparison() {
    try {
      if (selected.size < 2) throw new Error("Select at least two saved experiments to compare.");
      if (selected.size > EXPERIMENT_LIMITS.maxComparisons) throw new Error(`Choose no more than ${EXPERIMENT_LIMITS.maxComparisons} experiments for one comparison.`);
      const ids = [...selected].slice(0, EXPERIMENT_LIMITS.maxComparisons);
      const records = await Promise.all(ids.map((id) => loadedDetails.get(id) || storage.get(id)));
      if (records.some((record) => !record)) throw new Error("One selected experiment is no longer available.");
      const comparison = compareExperiments(records);
      const metricNames = [...new Set(comparison.algorithmRows.flatMap((row) => Object.keys(row.metrics || {})))];
      comparePane.innerHTML = `<div class="flex flex-wrap justify-between gap-2"><h2 class="text-lg font-bold">Experiment Comparison</h2><div class="flex gap-2"><button type="button" data-history-compare-json class="rounded border border-slate-700 px-3 py-1 text-xs">Export JSON</button><button type="button" data-history-compare-csv class="rounded border border-slate-700 px-3 py-1 text-xs">Export CSV</button><button type="button" data-history-close-compare class="rounded border border-slate-700 px-3 py-1 text-xs">Close</button></div></div><p class="text-xs text-amber-300">${escapeHtml(comparison.warning)}</p>${comparison.configurationDifferences.length ? `<details><summary class="cursor-pointer text-xs text-slate-300">Configuration differences</summary><pre class="mt-2 overflow-auto rounded bg-slate-950 p-3 text-xs text-slate-400">${escapeHtml(JSON.stringify(comparison.configurationDifferences, null, 2))}</pre></details>` : ""}<div class="overflow-x-auto"><table class="w-full min-w-[700px] text-left text-xs"><thead><tr><th class="p-2">Experiment</th><th class="p-2">Algorithm</th><th class="p-2">Status</th>${metricNames.map((name) => `<th class="p-2">${escapeHtml(metricLabel(name))}</th>`).join("")}<th class="p-2">Train s</th><th class="p-2">Predict s</th><th class="p-2">Fold mean ± SD</th></tr></thead><tbody>${comparison.algorithmRows.map((row) => `<tr class="border-t border-slate-800"><td class="p-2">${escapeHtml(row.experiment_name)}</td><td class="p-2">${escapeHtml(row.algorithm_name)}</td><td class="p-2">${escapeHtml(row.status)}</td>${metricNames.map((name) => `<td class="p-2">${formatMetricValue(name, row.metrics?.[name])}</td>`).join("")}<td class="p-2">${escapeHtml(row.training_time ?? "—")}</td><td class="p-2">${escapeHtml(row.prediction_time ?? "—")}</td><td class="p-2">${escapeHtml(Object.entries(row.fold_statistics).map(([name, value]) => `${metricLabel(name)}: ${formatMetricValue(name, value.mean, 4)} ± ${formatMetricValue(name, value.standard_deviation, 4)} (n=${value.n})`).join(" · ") || "—")}</td></tr>`).join("")}</tbody></table></div><p class="text-xs text-slate-500">Metric direction is shown in rankings where supported. No statistical significance is inferred.</p>${comparison.best.length ? `<ul class="text-xs text-slate-300">${comparison.best.map((item) => `<li>${escapeHtml(metricLabel(item.metric))} (${escapeHtml(item.direction)}): ${escapeHtml(item.top.algorithm_name)} · ${formatMetricValue(item.metric, item.value)}</li>`).join("")}</ul>` : ""}`;
      comparePane.dataset.comparison = JSON.stringify(comparison);
      comparePane.dataset.recordIds = JSON.stringify(ids);
      comparePane.classList.remove("hidden");
    } catch (error) { status.textContent = error.message; status.className = "text-sm text-rose-300"; }
  }

  panel.addEventListener("input", (event) => {
    if (event.target.matches("[data-history-search], [data-history-dataset], [data-history-algorithm]")) { pageNumber = 0; renderList(); }
  });
  panel.addEventListener("change", (event) => {
    if (event.target.matches("[data-history-paradigm], [data-history-sort]")) { pageNumber = 0; renderList(); }
    if (event.target.matches("[data-history-check]")) { event.target.checked ? selected.add(event.target.dataset.historyCheck) : selected.delete(event.target.dataset.historyCheck); }
  });
  panel.addEventListener("click", async (event) => {
    const button = event.target.closest("button");
    if (!button) return;
    const id = button.dataset.historyOpen || button.dataset.historyRestore || button.dataset.historyDuplicate || button.dataset.historyFavorite || button.dataset.historyDelete || button.dataset.historySaveMetadata || button.dataset.historyExport;
    if (button.hasAttribute("data-history-open")) return openDetail(id);
    if (button.hasAttribute("data-history-restore")) return restore(id);
    if (button.hasAttribute("data-history-duplicate")) return restore(id, true);
    if (button.hasAttribute("data-history-favorite")) {
      const record = await storage.get(id);
      if (record) { record.favorite = !record.favorite; record.modified_at = new Date().toISOString(); await persistRecord(record); }
      return;
    }
    if (button.hasAttribute("data-history-delete")) {
      if (!window.confirm("Delete this saved experiment from this browser? This cannot be undone.")) return;
      await storage.remove([id]); selected.delete(id); loadedDetails.delete(id); if (currentRecord?.id === id) { currentRecord = null; detailPane.classList.add("hidden"); } return refresh();
    }
    if (button.hasAttribute("data-history-save-metadata")) {
      const record = loadedDetails.get(id) || await storage.get(id);
      record.name = detailPane.querySelector("[data-edit-name]").value.trim();
      record.description = detailPane.querySelector("[data-edit-description]").value;
      record.notes = detailPane.querySelector("[data-edit-notes]").value;
      record.tags = [...new Set(detailPane.querySelector("[data-edit-tags]").value.split(",").map((tag) => tag.trim()).filter(Boolean))].slice(0, 30);
      record.modified_at = new Date().toISOString();
      await persistRecord(record); currentRecord = record; return openDetail(id);
    }
    if (button.hasAttribute("data-history-export")) { const record = loadedDetails.get(id) || await storage.get(id); if (record) exportJson([record], `${safeFileName(record.name)}.json`); return; }
    if (button.hasAttribute("data-history-close-detail")) { detailPane.classList.add("hidden"); return; }
    if (button.hasAttribute("data-history-close-compare")) { comparePane.classList.add("hidden"); return; }
    if (button.hasAttribute("data-history-compare-json")) {
      const comparison = JSON.parse(comparePane.dataset.comparison);
      const metric_definitions_by_model = metricDefinitionsForModels(comparison.algorithmRows);
      localDownload(`${JSON.stringify({ ...comparison, metric_definitions_by_model }, null, 2)}\n`, "experiment_comparison.json", "application/json;charset=utf-8"); return;
    }
    if (button.hasAttribute("data-history-compare-csv")) {
      const comparison = JSON.parse(comparePane.dataset.comparison);
      const names = [...new Set(comparison.algorithmRows.flatMap((row) => Object.keys(row.metrics || {})))];
      const csvCell = (value) => `"${String(value ?? "").replaceAll('"', '""')}"`;
      const lines = [["experiment", "algorithm", "status", ...names.map(metricExportLabel), "metric_definitions_json", "training_time (seconds)", "prediction_time (seconds)"], ...comparison.algorithmRows.map((row) => [row.experiment_name, row.algorithm_name, row.status, ...names.map((name) => row.metrics?.[name] ?? ""), JSON.stringify(Object.fromEntries(Object.entries(row.metrics || {}).map(([name, value]) => [name, metricDefinition(name, value)]))), row.training_time ?? "", row.prediction_time ?? ""])].map((line) => line.map(csvCell).join(",")).join("\r\n");
      localDownload(`${lines}\r\n`, "experiment_comparison.csv", "text/csv;charset=utf-8"); return;
    }
    if (button.hasAttribute("data-history-prev")) { pageNumber = Math.max(0, pageNumber - 1); renderList(); return; }
    if (button.hasAttribute("data-history-next")) { pageNumber += 1; renderList(); return; }
    if (button.hasAttribute("data-history-compare")) return showComparison();
    if (button.hasAttribute("data-history-delete-selected")) {
      const ids = [...selected];
      if (!ids.length) { status.textContent = "Select experiments first."; return; }
      if (!window.confirm(`Delete ${ids.length} selected experiment(s) from this browser? This cannot be undone.`)) return;
      await storage.remove(ids); ids.forEach((item) => { selected.delete(item); loadedDetails.delete(item); }); return refresh();
    }
    if (button.hasAttribute("data-history-export-selected")) {
      const records = await Promise.all([...selected].map((item) => loadedDetails.get(item) || storage.get(item)));
      return exportJson(records.filter(Boolean), "mlbench_selected_experiments.json");
    }
    if (button.hasAttribute("data-history-backup")) {
      const records = await Promise.all(summaries.map((item) => storage.get(item.id)));
      return exportJson(records.filter(Boolean), "mlbench_experiment_history_backup.json");
    }
    if (button.hasAttribute("data-history-import-trigger")) { panel.querySelector("[data-history-import]").click(); return; }
  });

  panel.querySelector("[data-history-select-all]").addEventListener("change", (event) => {
    const visible = visibleSummaries().slice(pageNumber * EXPERIMENT_LIMITS.pageSize, (pageNumber + 1) * EXPERIMENT_LIMITS.pageSize);
    visible.forEach((item) => event.target.checked ? selected.add(item.id) : selected.delete(item.id));
    renderList();
  });
  panel.querySelector("[data-history-import]").addEventListener("change", async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    try {
      if (file.size > EXPERIMENT_LIMITS.maxAggregateBytes) throw new Error("Import file exceeds the 50 MiB history limit.");
      const parsed = JSON.parse(await file.text());
      if (parsed && Array.isArray(parsed.experiments) && parsed.schema_version !== 1) throw new Error("Unsupported experiment backup schema version.");
      const raw = Array.isArray(parsed.experiments) ? parsed.experiments : parsed.experiment ? [parsed.experiment] : [parsed];
      if (raw.length > EXPERIMENT_LIMITS.maxRecords) throw new Error(`An import can contain at most ${EXPERIMENT_LIMITS.maxRecords} records.`);
      const imported = raw.map(migrateExperimentRecord);
      const existingIds = new Set(summaries.map((item) => item.id));
      const observedIds = new Set();
      const duplicates = [];
      for (const record of imported) {
        if (existingIds.has(record.id) || observedIds.has(record.id)) duplicates.push(record);
        observedIds.add(record.id);
      }
      const duplicateMode = duplicates.length > 0 && window.confirm(`${duplicates.length} duplicate ID(s) were found in the import or local history. Import them as new IDs? Choose Cancel to skip duplicate IDs.`);
      const plannedIds = new Set(existingIds);
      const willImport = [];
      for (const record of imported) {
        if (plannedIds.has(record.id)) { if (duplicateMode) willImport.push(record); }
        else { willImport.push(record); plannedIds.add(record.id); }
      }
      const aggregateAfterImport = summaries.reduce((sum, item) => sum + (Number(item.bytes) || 0), 0) + willImport.reduce((sum, item) => sum + jsonBytes(item), 0);
      if (summaries.length + willImport.length > EXPERIMENT_LIMITS.maxRecords) throw new Error(`Import would exceed the ${EXPERIMENT_LIMITS.maxRecords} record limit. Delete or export records first.`);
      if (aggregateAfterImport > EXPERIMENT_LIMITS.maxAggregateBytes) throw new Error("Import would exceed the 50 MiB local storage limit. Delete records or import fewer experiments.");
      let importedCount = 0;
      const savedImportIds = new Set();
      for (const record of imported) {
        if (existingIds.has(record.id) || savedImportIds.has(record.id)) {
          if (!duplicateMode) continue;
          do { record.id = createExperimentId(); } while (existingIds.has(record.id) || savedImportIds.has(record.id));
          record.created_at = new Date().toISOString();
          record.modified_at = record.created_at;
        }
        await storage.save(record);
        existingIds.add(record.id);
        savedImportIds.add(record.id);
        importedCount += 1;
      }
      await refresh();
      status.textContent = `Imported ${importedCount} experiment record(s) locally.`;
      status.className = "text-sm text-emerald-300";
    } catch (error) { status.textContent = error.message || "Could not import experiment JSON."; status.className = "text-sm text-rose-300"; }
    finally { event.target.value = ""; }
  });

  document.addEventListener("click", (event) => {
    if (event.target.closest("[data-history-dashboard]")) {
      openDashboardInNewTab({ selectedIds: [...selected].slice(0, EXPERIMENT_LIMITS.maxComparisons) });
      return;
    }
    if (event.target.closest("[data-history-statistics]")) {
      try { sessionStorage.setItem("mlbench.statistical.selected-experiments.v1", JSON.stringify([...selected].slice(0, EXPERIMENT_LIMITS.maxComparisons))); }
      catch { /* The analysis page can still select local experiment records after navigation. */ }
      window.location.href = "/statistical-analysis.html";
      return;
    }
    const saveButton = event.target.closest("[data-save-experiment]");
    if (saveButton) saveCurrent(saveButton.dataset.saveExperiment);
    if (event.target.closest("[data-paradigm-page='experiment-history']")) refresh();
  });

  refresh();
}

