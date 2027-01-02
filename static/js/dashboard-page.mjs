import {
  DASHBOARD_CURRENT_KEY, DASHBOARD_CURRENT_ERROR_KEY, DASHBOARD_LIMITS, DASHBOARD_SELECTED_KEY,
  createDashboardRecord, dashboardCompatibility, dashboardLeaderboard, numericMetricNames, readCurrentDashboardError,
  readCurrentDashboardResults, consumeDashboardTransfer,
} from "./utils/dashboard-data.mjs";
import { createExperimentStorage } from "./utils/experiment-storage.mjs";
import { accountInfo } from "./auth-client.mjs";
import { chartConfig, dashboardChartDefinitions, normalizeEmbeddingAxes, renderChartCard, svgForChart } from "./utils/dashboard-charts.mjs";
import { updateRenderedChartTheme } from "./utils/theme-chart-config.mjs";
import { formatMetricValue, metricDefinition, metricDefinitionsForModels, metricExportLabel, metricLabel } from "./utils/formatters.js";

const $ = (selector) => document.querySelector(selector);
const state = { summaries: [], records: [], selected: new Set(), charts: new Map(), definitions: new Map(), catalog: [], preferences: {}, observer: null };
const PREF_KEY = "mlbench.dashboard.preferences.v1";
const esc = (value) => String(value ?? "").replace(/[&<>\"']/g, (character) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" })[character]);
const finite = (value) => typeof value === "number" && Number.isFinite(value);

const transferUrl = new URL(window.location.href);
const transferToken = transferUrl.searchParams.get("transfer");
if (transferToken) {
  consumeDashboardTransfer(transferToken);
  transferUrl.searchParams.delete("transfer");
  window.history.replaceState(null, "", `${transferUrl.pathname}${transferUrl.search}${transferUrl.hash}`);
}

function readPreferences() {
  try {
    const value = JSON.parse(localStorage.getItem(PREF_KEY) || "{}");
    return value && typeof value === "object" && !Array.isArray(value) ? value : {};
  } catch { return {}; }
}
function savePreferences() { try { localStorage.setItem(PREF_KEY, JSON.stringify(state.preferences)); } catch { status("Browser storage is unavailable; this view's preferences will not persist.", true); } }
function status(message, error = false) { const element = $("#dashboardStatus"); element.textContent = message; element.classList.toggle("error", error); }
function selectedCurrent() { return readCurrentDashboardResults().filter((record) => state.selected.has(record.id)); }

async function initializeSources() {
  await accountInfo();
  state.preferences = readPreferences();
  try { const catalog = JSON.parse(sessionStorage.getItem("mlbench.knowledge.algorithm-catalog.v1") || "[]"); state.catalog = Array.isArray(catalog) ? catalog.slice(0, 200) : []; } catch { state.catalog = []; }
  const current = readCurrentDashboardResults();
  const storage = createExperimentStorage();
  try { state.summaries = await storage.listSummaries(); }
  catch (error) { state.summaries = []; status(`Saved experiment history could not be read: ${error.message}`, true); }
  const requested = (() => { try { const ids = JSON.parse(sessionStorage.getItem(DASHBOARD_SELECTED_KEY) || "[]"); return Array.isArray(ids) ? ids : []; } catch { return []; } })();
  state.selected = new Set(requested.filter((id) => state.summaries.some((summary) => summary.id === id)).slice(0, DASHBOARD_LIMITS.maxExperiments));
  if (!state.selected.size) current.slice(0, DASHBOARD_LIMITS.maxExperiments).forEach((record) => state.selected.add(record.id));
  renderSources(current);
  if (!current.length && !state.summaries.length) {
    const message = readCurrentDashboardError() || "No current or saved benchmark results are available yet.";
    status(message, Boolean(readCurrentDashboardError()));
  } else status(`${current.length} current result source(s), ${state.summaries.length} locally saved experiment(s). Select up to ${DASHBOARD_LIMITS.maxExperiments} results to view.`);
  renderMetricOptions([...current]);
  await loadSelected();
}

function renderSources(current = readCurrentDashboardResults()) {
  const root = $("#sourceList");
  const currentHtml = current.map((record) => `<label class="source-item"><input type="checkbox" data-source-id="${esc(record.id)}" ${state.selected.has(record.id) ? "checked" : ""}><span><strong>${esc(record.name)}</strong><small>Current · ${esc(record.learning_paradigm)} · ${record.result.models.length} model(s)</small></span></label>`).join("");
  const savedHtml = state.summaries.map((summary) => `<label class="source-item"><input type="checkbox" data-source-id="${esc(summary.id)}" ${state.selected.has(summary.id) ? "checked" : ""}><span><strong>${esc(summary.name)}</strong><small>Saved · ${esc(summary.learning_paradigm)} · ${esc(summary.dataset?.name || "dataset unavailable")} · ${summary.model_count} model(s)</small></span></label>`).join("");
  root.innerHTML = currentHtml + savedHtml || `<p class="empty">Run a benchmark or save an experiment to begin.</p>`;
  root.querySelectorAll("[data-source-id]").forEach((input) => input.addEventListener("change", () => {
    if (input.checked && !state.selected.has(input.dataset.sourceId) && state.selected.size >= DASHBOARD_LIMITS.maxExperiments) { input.checked = false; status(`Select at most ${DASHBOARD_LIMITS.maxExperiments} experiments to keep the dashboard bounded.`, true); return; }
    if (input.checked) state.selected.add(input.dataset.sourceId); else state.selected.delete(input.dataset.sourceId);
  }));
}

function renderMetricOptions(records) {
  const metrics = new Set(numericMetricNames(records));
  if (records.some((record) => record.result.models.some((model) => finite(model.training_time)))) metrics.add("training_time");
  if (records.some((record) => record.result.models.some((model) => finite(model.prediction_time)))) metrics.add("prediction_time");
  const select = $("#metricSelect"); const previous = state.preferences.metric || select.value;
  select.innerHTML = [...metrics].sort().map((metric) => `<option value="${esc(metric)}">${esc(metricLabel(metric))}</option>`).join("") || `<option value="">No numeric metrics retained</option>`;
  if ([...metrics].includes(previous)) select.value = previous;
}

async function loadSelected() {
  const current = readCurrentDashboardResults();
  const ids = [...state.selected].slice(0, DASHBOARD_LIMITS.maxExperiments);
  const records = current.filter((record) => ids.includes(record.id));
  const savedIds = ids.filter((id) => !records.some((record) => record.id === id));
  if (savedIds.length) {
    const storage = createExperimentStorage();
    for (const id of savedIds) {
      try {
        const saved = await storage.get(id);
        if (!saved) { status(`Saved experiment ${id} was deleted or is unavailable. Uncheck it and retry.`, true); continue; }
        const projection = createDashboardRecord(saved.result, { paradigm: saved.learning_paradigm, config: saved.configuration, dataset: saved.dataset, id: saved.id, name: saved.name });
        projection.source = "saved"; records.push(projection);
      } catch (error) { status(error.message, true); }
    }
  }
  state.records = records.slice(0, DASHBOARD_LIMITS.maxExperiments);
  try { sessionStorage.setItem(DASHBOARD_SELECTED_KEY, JSON.stringify(state.records.map((record) => record.id))); } catch { /* Optional launch preference. */ }
  renderMetricOptions(state.records);
  renderDashboard();
  if (state.records.length) status(`Loaded ${state.records.length} selected result(s) from browser-local storage. Dashboard interactions do not call the MLBench API or fit models.`);
  else status("Select one or more current or saved experiments, then choose Load selected.");
}

function metric() { return $("#metricSelect").value; }
function leaderboard() {
  const family = $("#familySelect").value;
  const ids = [...document.querySelectorAll("[data-algorithm-filter]:checked")].map((input) => input.value);
  return dashboardLeaderboard(state.records, metric(), { comparable: dashboardCompatibility(state.records).comparable, search: $("#leaderboardSearch").value, family, algorithmIds: ids, topN: Number($("#topN").value) || 0, sortDirection: $("#sortDirection").value === "default" ? null : $("#sortDirection").value, catalog: state.catalog });
}

function renderKpis(rows) {
  const models = state.records.flatMap((record) => record.result.models.map((model) => ({ record, model })));
  const success = models.filter(({ model }) => model.status === "success").length;
  const times = models.map(({ model }) => model.training_time).filter(finite);
  const best = rows.find((row) => row.rank !== null);
  const fastestTraining = models.filter(({ model }) => model.status === "success" && finite(model.training_time)).sort((a, b) => a.model.training_time - b.model.training_time)[0];
  const fastestPrediction = models.filter(({ model }) => model.status === "success" && finite(model.prediction_time)).sort((a, b) => a.model.prediction_time - b.model.prediction_time)[0];
  const dimensions = state.records.map((record) => `${record.dataset?.rows ?? "?"} × ${record.dataset?.columns ?? "?"}`).join("; ") || "—";
  const strategy = [...new Set(state.records.map((record) => record.configuration?.evaluation_method || record.configuration?.evaluation?.method).filter(Boolean))].join(", ") || "Not recorded";
  const folds = [...new Set(state.records.map((record) => record.configuration?.n_splits || record.configuration?.evaluation?.n_splits).filter((value) => Number.isFinite(Number(value))))].join(", ") || "Not recorded";
  const cards = [["Experiments", state.records.length, "Selected local records"], ["Selected algorithms", new Set(models.map(({ model }) => model.algorithm_id)).size, "Distinct registered algorithm IDs"], ["Successful / failed", `${success} / ${models.length - success}`, "Failed or incomplete results are retained"], ["Best recorded metric", best ? `${formatMetricValue(metric(), best.metric_value)} · ${best.algorithm_name}` : "—", metric() ? metricLabel(metric()) : "No metric selected"], ["Fastest training", fastestTraining ? `${fastestTraining.model.training_time.toFixed(5)} s · ${fastestTraining.model.algorithm_name}` : "—", "Recorded per-model value"], ["Fastest prediction", fastestPrediction ? `${fastestPrediction.model.prediction_time.toFixed(5)} s · ${fastestPrediction.model.algorithm_name}` : "—", "Recorded per-model value"], ["Dataset dimensions", dimensions, "Metadata only; datasets are not loaded"], ["Evaluation", strategy, `Folds: ${folds}`], ["Total recorded training time", times.length ? `${times.reduce((sum, value) => sum + value, 0).toFixed(3)} s` : "—", "Sum of model training times, not total benchmark duration"], ["Learning paradigms", [...new Set(state.records.map((record) => record.learning_paradigm))].join(", ") || "—", "Mixed paradigms are not ranked together"]];
  $("#kpis").innerHTML = cards.map(([label, value, hint]) => `<article class="kpi"><span>${esc(label)}</span><strong>${esc(value)}</strong><small>${esc(hint)}</small></article>`).join("");
}

function renderLeaderboard() {
  const rows = leaderboard();
  const displayedRows = rows.slice(0, DASHBOARD_LIMITS.maxLeaderboardRows);
  const headers = ["Rank", "Algorithm", "Experiment", "Paradigm", metric() ? metricLabel(metric()) : "Metric", "Fold mean ± SD", "Training (s)", "Prediction (s)", "Status"];
  $("#leaderboard thead").innerHTML = `<tr>${headers.map((header) => `<th>${esc(header)}</th>`).join("")}</tr>`;
  $("#leaderboard tbody").innerHTML = displayedRows.map((row) => {
    const foldValues = (row.fold_results || []).map((fold) => fold.metrics?.[metric()]).filter(finite);
    const foldMean = foldValues.length ? foldValues.reduce((sum, value) => sum + value, 0) / foldValues.length : null;
    const foldStd = foldValues.length ? Math.sqrt(foldValues.reduce((sum, value) => sum + (value - foldMean) ** 2, 0) / foldValues.length) : null;
    return `<tr><td>${row.rank ?? "—"}</td><td>${esc(row.algorithm_name)}</td><td>${esc(row.experiment_name)}</td><td>${esc(row.learning_paradigm)}</td><td>${formatMetricValue(metric(), row.metric_value, 6)}</td><td>${foldValues.length ? `${formatMetricValue(metric(), foldMean)} ± ${formatMetricValue(metric(), foldStd, 4)} (n=${foldValues.length})` : "—"}</td><td>${finite(row.training_time) ? row.training_time.toFixed(5) : "—"}</td><td>${finite(row.prediction_time) ? row.prediction_time.toFixed(5) : "—"}</td><td>${esc(row.status)}</td></tr>`;
  }).join("") || `<tr><td colspan="9">No rows match the current filters.</td></tr>`;
  if (rows.length > displayedRows.length) $("#leaderboard tbody").insertAdjacentHTML("beforeend", `<tr><td colspan="9">Displayed the first ${displayedRows.length} of ${rows.length} filtered rows. CSV export includes every filtered row.</td></tr>`);
  return displayedRows;
}

function detailPairs(value, prefix = "", pairs = [], depth = 0) {
  if (pairs.length >= 32 || depth > 2 || !value || typeof value !== "object") return pairs;
  for (const [key, item] of Object.entries(value)) {
    const label = prefix ? `${prefix} · ${key}` : key;
    if (finite(item)) pairs.push([label, Number(item.toPrecision(5)).toString()]);
    else if (item === null) pairs.push([label, "Not available"]);
    else if (["string", "boolean"].includes(typeof item)) pairs.push([label, String(item)]);
    else if (Array.isArray(item)) {
      if (item.every((entry) => ["string", "number", "boolean"].includes(typeof entry))) pairs.push([label, item.slice(0, 12).join(", ") + (item.length > 12 ? ` … (${item.length} values)` : "")]);
      else if (item.length) pairs.push([label, `${item.length} retained rows`]);
    } else if (item && typeof item === "object") detailPairs(item, label, pairs, depth + 1);
    if (pairs.length >= 32) break;
  }
  return pairs;
}

function inspectionLabel(id) {
  if (["decision_tree_clf", "decision_tree_reg", "decision_tree_id3", "categorical_id3"].includes(id)) return "View Tree";
  if (["random_forest_clf", "random_forest_reg", "extra_trees_clf", "extra_trees_reg"].includes(id)) return "View Forest";
  if (["bagging_clf", "bagging_reg", "adaboost_clf", "adaboost_reg", "gradient_boosting_clf", "gradient_boosting_reg"].includes(id)) return "View Ensemble Trees";
  if (id.includes("naive_bayes") || id.endsWith("_nb")) return "View Probabilities";
  if (id.startsWith("mlp_")) return "View Neural Network";
  if (["kmeans", "minibatch_kmeans"].includes(id)) return "View Centroids";
  if (["agglomerative", "hdbscan"].includes(id)) return "View Dendrogram";
  if (["pca", "kernel_pca", "fast_ica", "truncated_svd", "nmf"].includes(id)) return "View Components";
  if (["q_learning", "sarsa"].includes(id)) return "View Q-Table";
  if (["svm", "nu_svc", "svr", "nu_svr", "one_class_svm"].includes(id)) return "View Support Vectors";
  if (["logistic_regression", "ridge_regression", "lasso", "elastic_net", "bayesian_ridge", "linear_svc", "linear_svr", "sgd_clf", "sgd_reg"].includes(id)) return "View Coefficients";
  return "View Fitted Model";
}

function renderRetainedDetails() {
  const records = visibleRecords();
  const models = records.flatMap((record) => record.result.models.map((model) => ({ record, model }))).slice(0, 100);
  const host = $("#retainedDetails");
  host.innerHTML = models.map(({ record, model }) => {
    const metrics = detailPairs(model.metrics);
    const parameters = Object.keys(model.effective_parameters || {}).length
      ? model.effective_parameters : record.configuration?.algorithm_params?.[model.algorithm_id] || {};
    const config = detailPairs(parameters, "Parameter");
    const predictions = model.predictions?.rows || [];
    const predictionRows = predictions.slice(0, 20).map((row) => `<tr><td>${esc(row.row_index ?? "—")}</td><td>${esc(row.actual ?? "—")}</td><td>${esc(row.predicted ?? "—")}</td><td>${esc(Array.isArray(row.probabilities) ? row.probabilities.slice(0, 5).map((value) => finite(value) ? value.toPrecision(4) : "—").join(", ") : "—")}</td></tr>`).join("");
    const importanceRows = (model.feature_importance || []).slice(0, 20).map((item) => `<tr><td>${esc(item.feature || item.name || item.label || "Feature")}${item.output ? ` · ${esc(item.output)}` : ""}</td><td>${esc(item.importance ?? item.value ?? item.mean_coefficient ?? item.mean_importance ?? "—")}</td><td>${esc(item.method || model.explainability_method || "reported value")}</td></tr>`).join("");
    const inspection = record.run_id && model.status === "success" && model.inspection_available
      ? `<a class="detail-action" href="/tree-visualization.html?run_id=${encodeURIComponent(record.run_id)}&amp;algorithm_id=${encodeURIComponent(model.algorithm_id)}" target="_blank" rel="noopener noreferrer">${esc(inspectionLabel(model.algorithm_id))}</a>`
      : "";
    const metricHtml = metrics.map(([label, value]) => `<div><dt>${esc(label)}</dt><dd>${esc(value)}</dd></div>`).join("");
    const parameterHtml = config.map(([label, value]) => `<div><dt>${esc(label)}</dt><dd>${esc(value)}</dd></div>`).join("");
    const predictionHtml = predictionRows ? `<div class="detail-table-scroll"><h4>Retained predictions${model.predictions.sampled ? ` · sampled ${model.predictions.source_count} rows` : ""}</h4><table><thead><tr><th>Row</th><th>Actual</th><th>Predicted</th><th>Class probabilities</th></tr></thead><tbody>${predictionRows}</tbody></table></div>` : `<p class="muted">No prediction rows were retained with this experiment.</p>`;
    const importanceHtml = importanceRows ? `<div class="detail-table-scroll"><h4>Feature importance and coefficients</h4><table><thead><tr><th>Feature</th><th>Value</th><th>Method</th></tr></thead><tbody>${importanceRows}</tbody></table></div>` : "";
    return `<details class="result-detail"><summary><span>${esc(model.algorithm_name)}</span><small>${esc(record.name)} · ${esc(record.learning_paradigm)} · ${esc(model.status)}</small></summary><p class="detail-dataset">Dataset: ${esc(record.dataset?.name || "not recorded")} · ${esc(record.dataset?.rows ?? "?")} rows · ${esc(record.dataset?.columns ?? "?")} columns</p><dl class="detail-values">${metricHtml || "<div><dt>Metrics</dt><dd>No finite metrics retained</dd></div>"}</dl><details class="nested-detail"><summary>Effective parameters and evaluation configuration</summary><dl class="detail-values">${parameterHtml || ""}${detailPairs(record.configuration).map(([label, value]) => `<div><dt>${esc(label)}</dt><dd>${esc(value)}</dd></div>`).join("")}</dl></details>${predictionHtml}${importanceHtml}${inspection}</details>`;
  }).join("") || `<p class="empty">No retained model details match the selected experiments and algorithm filters.</p>`;
  if (state.records.flatMap((record) => record.result.models).length > models.length) {
    host.insertAdjacentHTML("beforeend", `<p class="muted">Showing the first ${models.length} model detail cards to keep rendering bounded.</p>`);
  }
}

function populateFilters() {
  const families = [...new Set(state.records.flatMap((record) => record.result.models.map((model) => state.catalog.find((item) => item.id === model.algorithm_id)?.family_name || model.algorithm_name)))].sort();
  const family = $("#familySelect"); const old = family.value;
  family.innerHTML = `<option value="">All families</option>${families.map((item) => `<option value="${esc(item)}">${esc(item)}</option>`).join("")}`;
  if (families.includes(old)) family.value = old;
  const algorithms = new Map(state.records.flatMap((record) => record.result.models.map((model) => [model.algorithm_id, model.algorithm_name])));
  const prior = new Map([...document.querySelectorAll("[data-algorithm-filter]")].map((input) => [input.value, input.checked]));
  $("#algorithmFilter").innerHTML = [...algorithms].map(([id, name]) => `<label><input type="checkbox" data-algorithm-filter value="${esc(id)}" ${!prior.has(id) || prior.get(id) ? "checked" : ""}> ${esc(name)}</label>`).join("");
}

function visibleRecords() {
  const checked = new Set([...document.querySelectorAll("[data-algorithm-filter]:checked")].map((input) => input.value));
  return state.records.map((record) => ({ ...record, result: { ...record.result, models: record.result.models.filter((model) => checked.has(model.algorithm_id)) } }));
}

function closeCharts() { for (const chart of state.charts.values()) chart.destroy(); state.charts.clear(); state.observer?.disconnect(); state.observer = null; }
function renderCard(card, force = false) {
  if (card.dataset.rendered === "true" && !force) return;
  const definition = state.definitions.get(card.dataset.chartId); const visual = card.querySelector("[data-chart-visual]");
  if (!definition || !visual) return;
  const previous = state.charts.get(definition.id); if (previous) { previous.destroy(); state.charts.delete(definition.id); }
  const axes = normalizeEmbeddingAxes(definition.dimension_count, Object.fromEntries([...card.querySelectorAll("[data-embedding-axis]")].map((input) => [input.dataset.embeddingAxis, Number(input.value)])));
  const show3d = Boolean(card.querySelector("[data-embedding-3d]")?.checked && axes?.zAxis !== undefined);
  if (definition.kind === "hierarchy" || show3d) {
    const svg = definition.kind === "hierarchy" ? svgForChart(definition) : svgForChart({ ...definition, kind: "scatter3d" }, axes);
    visual.innerHTML = svg || `<p class="empty">This retained visualization is unavailable or malformed.</p>`;
    const png = card.querySelector("[data-chart-png]"); if (png) { png.disabled = true; png.title = "Use SVG export for this vector visualization."; }
    card.dataset.rendered = "true";
    return;
  }
  const png = card.querySelector("[data-chart-png]"); if (png) { png.disabled = false; png.title = "Download PNG"; }
  visual.innerHTML = `<canvas aria-label="${esc(definition.title)}" role="img"></canvas>`;
  const canvas = visual.querySelector("canvas");
  if (canvas && globalThis.Chart) {
    try { state.charts.set(definition.id, new Chart(canvas, chartConfig(definition, state.preferences.chartType, axes))); card.dataset.rendered = "true"; }
    catch (error) { card.querySelector(".chart-note").textContent = `Chart could not be rendered: ${error.message}`; }
  }
}
function renderCharts() {
  closeCharts();
  const definitions = dashboardChartDefinitions(visibleRecords(), metric(), { comparable: dashboardCompatibility(state.records).comparable, topN: Number($("#topN").value) || 20 });
  const enabled = Array.isArray(state.preferences.sections) ? new Set(state.preferences.sections) : null;
  const ordered = Array.isArray(state.preferences.order) ? [...definitions].sort((a, b) => state.preferences.order.indexOf(a.id) - state.preferences.order.indexOf(b.id)) : definitions;
  state.definitions = new Map(ordered.map((definition) => [definition.id, definition]));
  const visible = enabled ? ordered.filter((definition) => enabled.has(definition.id)) : ordered;
  $("#chartSections").innerHTML = visible.map(renderChartCard).join("") || `<p class="empty">No retained data supports a chart for these selected results. No predictions or visualizations will be regenerated.</p>`;
  $("#sectionPreferences").innerHTML = ordered.map((definition, index) => `<div class="pref-row"><label><input type="checkbox" data-section-toggle value="${esc(definition.id)}" ${!enabled || enabled.has(definition.id) ? "checked" : ""}> ${esc(definition.title)}</label><div><button type="button" data-move-section="up" data-index="${index}" ${index === 0 ? "disabled" : ""}>↑</button><button type="button" data-move-section="down" data-index="${index}" ${index === ordered.length - 1 ? "disabled" : ""}>↓</button></div></div>`).join("") || `<p class="empty">Select result data to see supported sections.</p>`;
  if ("IntersectionObserver" in globalThis) {
    state.observer = new IntersectionObserver((entries) => entries.forEach((entry) => { if (entry.isIntersecting) { renderCard(entry.target); state.observer.unobserve(entry.target); } }), { rootMargin: "180px" });
    document.querySelectorAll(".chart-card:not([data-rendered=true]) canvas").forEach((canvas) => state.observer.observe(canvas.closest(".chart-card")));
  }
  document.querySelectorAll("[data-chart-render]").forEach((button) => button.addEventListener("click", () => renderCard(button.closest(".chart-card"))));
  document.querySelectorAll(".chart-card").forEach((card) => {
    const axisInputs = [...card.querySelectorAll("[data-embedding-axis]")];
    if (!axisInputs.length) return;
    axisInputs.forEach((input) => { input.dataset.validAxis = input.value; });
    axisInputs.forEach((input) => {
      for (const option of input.options) option.disabled = axisInputs.some((other) => other !== input && other.value === option.value);
    });
    const updateAxes = (changed) => {
      const values = axisInputs.map((input) => input.value);
      if (new Set(values).size !== values.length) changed.value = changed.dataset.validAxis;
      axisInputs.forEach((input) => {
        input.dataset.validAxis = input.value;
        for (const option of input.options) option.disabled = axisInputs.some((other) => other !== input && other.value === option.value);
      });
      renderCard(card, true);
    };
    axisInputs.forEach((input) => input.addEventListener("change", () => updateAxes(input)));
    card.querySelector("[data-embedding-3d]")?.addEventListener("change", () => renderCard(card, true));
  });
  document.querySelectorAll("[data-chart-fullscreen]").forEach((button) => button.addEventListener("click", async () => { const card = button.closest(".chart-card"); renderCard(card); try { await card.requestFullscreen?.(); } catch { status("Fullscreen mode is unavailable in this browser.", true); } }));
  document.querySelectorAll("[data-chart-png]").forEach((button) => button.addEventListener("click", () => { const card = button.closest(".chart-card"); renderCard(card); const canvas = card.querySelector("canvas"); if (canvas) download(`${card.dataset.chartId}.png`, canvas.toDataURL("image/png"), "image/png"); else status("PNG export is available for chart canvases; this result is a table.", true); }));
  document.querySelectorAll("[data-chart-svg]").forEach((button) => button.addEventListener("click", () => { const card = button.closest(".chart-card"); const definition = state.definitions.get(card.dataset.chartId); if (definition?.kind !== "table") { const axes = normalizeEmbeddingAxes(definition.dimension_count, Object.fromEntries([...card.querySelectorAll("[data-embedding-axis]")].map((input) => [input.dataset.embeddingAxis, Number(input.value)]))); const output = card.querySelector("[data-embedding-3d]")?.checked ? svgForChart({ ...definition, kind: "scatter3d" }, axes) : svgForChart(definition, axes); download(`${definition.id}.svg`, output, "image/svg+xml;charset=utf-8"); } else status("SVG export is available for charts; this result is a table.", true); }));
  document.querySelectorAll("[data-section-toggle]").forEach((input) => input.addEventListener("change", () => { state.preferences.sections = [...document.querySelectorAll("[data-section-toggle]:checked")].map((item) => item.value); savePreferences(); renderCharts(); }));
  document.querySelectorAll("[data-move-section]").forEach((button) => button.addEventListener("click", () => { const order = [...state.definitions.keys()]; const index = Number(button.dataset.index); const target = button.dataset.moveSection === "up" ? index - 1 : index + 1; [order[index], order[target]] = [order[target], order[index]]; state.preferences.order = order; savePreferences(); renderCharts(); }));
}

function renderDashboard() {
  const compatibility = dashboardCompatibility(state.records);
  const warning = $("#compatibilityWarning"); warning.hidden = !state.records.length; warning.textContent = state.records.length ? compatibility.warning : "Select experiment results to populate the dashboard.";
  populateFilters();
  const rows = renderLeaderboard(); renderKpis(rows); renderCharts();
  renderRetainedDetails();
  $("#layoutMode").value = state.preferences.layout || "detailed";
  $("#chartType").value = state.preferences.chartType || "default";
  document.body.classList.toggle("compact", $("#layoutMode").value === "compact");
}

function download(name, contents, type) { const url = URL.createObjectURL(new Blob([contents], { type })); const anchor = document.createElement("a"); anchor.href = url; anchor.download = name; anchor.click(); setTimeout(() => URL.revokeObjectURL(url), 1000); }
function csv(rows, fields) { const quote = (value) => `"${String(value ?? "").replaceAll('"', '""')}"`; return [fields.map((field) => quote(field.label)).join(","), ...rows.map((row) => fields.map((field) => quote(field.value(row))).join(","))].join("\r\n"); }
function exportLeaderboard() {
  const selectedMetric = metric();
  const rows = leaderboard().map((row) => {
    const values = (row.fold_results || []).map((fold) => fold.metrics?.[selectedMetric]).filter(finite);
    const mean = values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
    const std = values.length ? Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length) : null;
    return { ...row, fold_mean: mean, fold_standard_deviation: std, fold_count: values.length };
  });
  const unitLabel = selectedMetric ? metricExportLabel(selectedMetric, rows[0]?.metric_value) : "metric (unit not selected)";
  download("mlbench-dashboard-leaderboard.csv", csv(rows, [
    { label: "rank", value: (row) => row.rank }, { label: "algorithm_id", value: (row) => row.algorithm_id },
    { label: "algorithm", value: (row) => row.algorithm_name }, { label: "experiment", value: (row) => row.experiment_name },
    { label: "paradigm", value: (row) => row.learning_paradigm }, { label: unitLabel, value: (row) => row.metric_value },
    { label: `fold_mean [${unitLabel}]`, value: (row) => row.fold_mean },
    { label: `fold_population_sd [${unitLabel}]`, value: (row) => row.fold_standard_deviation },
    { label: "fold_count (valid finite folds)", value: (row) => row.fold_count },
    { label: "training_time (seconds)", value: (row) => row.training_time },
    { label: "prediction_time (seconds)", value: (row) => row.prediction_time }, { label: "status", value: (row) => row.status },
  ]), "text/csv;charset=utf-8");
}
function exportComparison() {
  const rows = state.records.flatMap((record) => record.result.models.map((model) => ({ record, model })));
  download("mlbench-dashboard-comparison.csv", csv(rows, [
    { label: "experiment", value: ({ record }) => record.name }, { label: "paradigm", value: ({ record }) => record.learning_paradigm },
    { label: "algorithm_id", value: ({ model }) => model.algorithm_id }, { label: "algorithm", value: ({ model }) => model.algorithm_name },
    { label: "status", value: ({ model }) => model.status },
    { label: "metrics_json (raw numeric values)", value: ({ model }) => JSON.stringify(model.metrics) },
    { label: "metric_definitions_json", value: ({ model }) => JSON.stringify(Object.fromEntries(Object.entries(model.metrics || {}).map(([name, value]) => [name, metricDefinition(name, value)]))) },
    { label: "training_time (seconds)", value: ({ model }) => model.training_time },
    { label: "prediction_time (seconds)", value: ({ model }) => model.prediction_time },
  ]), "text/csv;charset=utf-8");
}
function bind() {
  $("#loadExperiments").addEventListener("click", loadSelected);
  ["#metricSelect", "#familySelect", "#leaderboardSearch", "#topN", "#sortDirection"].forEach((selector) => $(selector).addEventListener("input", () => { state.preferences.metric = metric(); savePreferences(); renderDashboard(); }));
  $("#algorithmFilter").addEventListener("change", renderDashboard);
  $("#layoutMode").addEventListener("change", () => { state.preferences.layout = $("#layoutMode").value; savePreferences(); document.body.classList.toggle("compact", state.preferences.layout === "compact"); });
  $("#chartType").addEventListener("change", () => { state.preferences.chartType = $("#chartType").value; if (state.preferences.chartType === "default") delete state.preferences.chartType; savePreferences(); renderCharts(); });
  $("#dashboardReset").addEventListener("click", () => { state.preferences = {}; try { localStorage.removeItem(PREF_KEY); } catch { /* Optional preference reset. */ } renderDashboard(); });
  $("#dashboardPrint").addEventListener("click", () => window.print());
  $("#dashboardExportJson").addEventListener("click", () => {
    const metric_definitions_by_model = state.records.flatMap((record) => metricDefinitionsForModels(record.result.models).map((item) => ({ experiment_id: record.id, ...item })));
    download("mlbench-dashboard-summary.json", JSON.stringify({ exported_at: new Date().toISOString(), metric_definitions_by_model, compatibility: dashboardCompatibility(state.records), leaderboard: leaderboard(), experiments: state.records.map((record) => ({ id: record.id, name: record.name, source: record.source, paradigm: record.learning_paradigm, dataset: record.dataset, configuration: record.configuration, models: record.result.models })) }, null, 2), "application/json;charset=utf-8");
  });
  $("#exportLeaderboard").addEventListener("click", exportLeaderboard); $("#exportComparison").addEventListener("click", exportComparison);
  window.addEventListener("beforeprint", () => document.querySelectorAll(".chart-card").forEach(renderCard));
  window.addEventListener("mlbench-theme-change", (event) => {
    document.querySelectorAll('.chart-card[data-rendered="true"]').forEach((card) => {
      const chart = state.charts.get(card.dataset.chartId);
      if (chart) updateRenderedChartTheme(chart, event.detail?.theme);
      else renderCard(card, true);
    });
  });
}

if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", () => { bind(); initializeSources(); }, { once: true });
else { bind(); initializeSources(); }
