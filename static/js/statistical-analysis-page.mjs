import { DASHBOARD_CURRENT_KEY, readCurrentDashboardResults } from "./utils/dashboard-data.mjs";
import { createExperimentStorage } from "./utils/experiment-storage.mjs";
import { accountInfo, csrfFetch } from "./auth-client.mjs";
import { metricDirection } from "./utils/experiment-schema.mjs";
import { themeAwareChartConfig, themeAwareSvg } from "./utils/theme-chart-config.mjs";
import {
  STATISTICAL_LIMITS, availableStatisticalMetrics, buildMeasurementMatrix,
  descriptiveStatistics, projectAnalysisRecord, statisticalRequestPayload,
} from "./utils/statistical-analysis-data.mjs";

const $ = (selector) => document.querySelector(selector);
const state = { summaries: [], records: [], selected: new Set(), matrix: null, analysis: null, settings: null, charts: new Map(), observer: null };
const SELECTED_KEY = "mlbench.statistical.selected-experiments.v1";
const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (character) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" })[character]);
const finite = (value) => typeof value === "number" && Number.isFinite(value);

function status(message, error = false) {
  const element = $("#status");
  element.textContent = message;
  element.classList.toggle("error", error);
}

function invalidateAnalysis() {
  state.analysis = null;
  state.settings = null;
  $("#resultSection").hidden = true;
  disposeCharts();
}

function renderSources() {
  const current = readCurrentDashboardResults();
  const currentHtml = current.map((record) => "<label class=\"source-item\"><input type=\"checkbox\" data-record-id=\"" + esc(record.id) + "\" " + (state.selected.has(record.id) ? "checked" : "") + "><span><strong>" + esc(record.name) + "</strong><small>Current · " + esc(record.learning_paradigm) + " · " + record.result.models.length + " model(s) · " + esc(record.dataset?.name || "dataset identity unavailable") + "</small></span></label>").join("");
  const savedHtml = state.summaries.map((record) => "<label class=\"source-item\"><input type=\"checkbox\" data-record-id=\"" + esc(record.id) + "\" " + (state.selected.has(record.id) ? "checked" : "") + "><span><strong>" + esc(record.name) + "</strong><small>Saved/imported · " + esc(record.learning_paradigm) + " · " + esc(record.dataset?.name || "dataset identity unavailable") + " · " + record.model_count + " model(s)</small></span></label>").join("");
  $("#recordChoices").innerHTML = currentHtml + savedHtml || "<p class=\"empty\">No current or locally saved experiments are available.</p>";
  document.querySelectorAll("[data-record-id]").forEach((input) => input.addEventListener("change", () => {
    if (input.checked && !state.selected.has(input.dataset.recordId) && state.selected.size >= STATISTICAL_LIMITS.maxExperiments) {
      input.checked = false;
      status("Select at most " + STATISTICAL_LIMITS.maxExperiments + " experiment records to keep the matrix bounded.", true);
      return;
    }
    if (input.checked) state.selected.add(input.dataset.recordId); else state.selected.delete(input.dataset.recordId);
    invalidateAnalysis();
  }));
}

async function initialize() {
  await accountInfo();
  const current = readCurrentDashboardResults();
  try { state.summaries = await createExperimentStorage().listSummaries(); }
  catch (error) { state.summaries = []; status("Saved experiment summaries are unavailable: " + error.message, true); }
  let requested = [];
  try { const value = JSON.parse(sessionStorage.getItem(SELECTED_KEY) || "[]"); if (Array.isArray(value)) requested = value; } catch { /* Local preselection is optional. */ }
  const validRequested = requested.filter((id) => state.summaries.some((summary) => summary.id === id));
  state.selected = new Set(validRequested.slice(0, STATISTICAL_LIMITS.maxExperiments));
  renderSources();
  status(current.length + " current result source(s), " + state.summaries.length + " saved/imported experiment(s). Select up to " + STATISTICAL_LIMITS.maxExperiments + " records.");
  if (state.selected.size) await loadRecords();
  bind();
}

async function loadRecords() {
  const current = readCurrentDashboardResults();
  const ids = [...state.selected].slice(0, STATISTICAL_LIMITS.maxExperiments);
  const records = current.filter((record) => ids.includes(record.id)).map(projectAnalysisRecord);
  const savedIds = ids.filter((id) => !records.some((record) => record.id === id));
  const storage = createExperimentStorage();
  for (const id of savedIds) {
    try {
      const record = await storage.get(id);
      if (record) records.push(projectAnalysisRecord({ ...record, source: "saved" }));
      else status("Saved experiment " + id + " is no longer present. Uncheck it and reload.", true);
    } catch (error) { status(error.message, true); }
  }
  state.records = records;
  try { sessionStorage.setItem(SELECTED_KEY, JSON.stringify(records.map((record) => record.id))); } catch { /* Optional page selection only. */ }
  fillSelectors();
  renderMatrix();
  invalidateAnalysis();
  status("Loaded " + records.length + " local record(s). No dataset, prediction, or fitted model was requested.");
}

function fillSelectors() {
  const metrics = availableStatisticalMetrics(state.records);
  const oldMetric = $("#metric").value;
  $("#metric").innerHTML = metrics.map((name) => "<option value=\"" + esc(name) + "\">" + esc(name) + " · " + metricDirection(name) + " is better</option>").join("") || "<option value=\"\">No finite registered metric</option>";
  if (metrics.includes(oldMetric)) $("#metric").value = oldMetric;
  const algorithms = new Map();
  for (const record of state.records) for (const model of record.result?.models || []) if (model.algorithm_id && !algorithms.has(model.algorithm_id)) algorithms.set(model.algorithm_id, model.algorithm_name || model.algorithm_id);
  const old = new Set([...$("#algorithmSelect").selectedOptions].map((option) => option.value));
  $("#algorithmSelect").innerHTML = [...algorithms].map(([id, name]) => "<option value=\"" + esc(id) + "\" " + (!old.size || old.has(id) ? "selected" : "") + ">" + esc(name) + "</option>").join("");
  const selected = [...$("#algorithmSelect").selectedOptions];
  if (selected.length > STATISTICAL_LIMITS.maxAlgorithms) selected.slice(STATISTICAL_LIMITS.maxAlgorithms).forEach((option) => { option.selected = false; });
}

function selectedAlgorithms() { return [...$("#algorithmSelect").selectedOptions].map((option) => option.value); }

function renderMatrix() {
  const ids = selectedAlgorithms();
  const metric = $("#metric").value;
  state.matrix = buildMeasurementMatrix(state.records, ids, metric);
  const matrix = state.matrix;
  const signatures = matrix.compatibility;
  const warning = $("#compatibility");
  const warnings = [];
  if (!signatures.compatible) warnings.push("Selected experiment evaluation configurations are incompatible: " + signatures.differences.join("; ") + ". Statistical inference is disabled until a compatible set is selected.");
  if (matrix.unavailable_records.length) warnings.push(matrix.unavailable_records.length + " selected record(s) lack a dataset identity and cannot define dataset blocks.");
  if (matrix.blocks.length > 1) warnings.push("Dataset identity uses an existing fingerprint when available, otherwise the stored file name. Independence cannot be proved by MLBench; user attestation is required.");
  warning.hidden = !warnings.length;
  warning.textContent = warnings.join(" ");
  const stats = descriptiveStatistics(matrix);
  const headers = ["Dataset block", ...ids.map((id) => matrix.algorithm_names[id]), "Block status"];
  $("#measurementMatrix thead").innerHTML = "<tr>" + headers.map((item) => "<th>" + esc(item) + "</th>").join("") + "</tr>";
  const rows = matrix.blocks.map((block) => {
    const cells = ids.map((id) => {
      const cell = block.cells[id];
      return "<td class=\"" + (cell.status === "ambiguous" ? "ambiguous" : cell.status === "missing" ? "missing" : "") + "\" title=\"" + esc(cell.reason || "") + "\">" + (finite(cell.value) ? cell.value.toPrecision(7) : cell.status === "ambiguous" ? "Ambiguous" : "Missing / failed") + "</td>";
    });
    const complete = ids.length >= 2 && ids.every((id) => finite(block.values[id]));
    return "<tr><th>" + esc(block.label) + "</th>" + cells.join("") + "<td>" + (complete ? "Complete" : "Incomplete") + "</td></tr>";
  }).join("");
  const summary = stats.map((item) => "<tr><th>" + esc(item.algorithm_name) + " · descriptive only</th><td>n=" + item.n + "</td><td>mean " + (finite(item.mean) ? item.mean.toPrecision(6) : "—") + "</td><td>median " + (finite(item.median) ? item.median.toPrecision(6) : "—") + "</td><td>SD " + (finite(item.standard_deviation) ? item.standard_deviation.toPrecision(5) : "—") + "</td><td>missing " + item.missing + "</td></tr>").join("");
  $("#measurementMatrix tbody").innerHTML = (rows || "<tr><td colspan=\"" + Math.max(2, headers.length) + "\">Select and load records to show dataset-level measurements.</td></tr>") + (summary ? "<tr><th colspan=\"" + headers.length + "\">Descriptive summaries across available dataset blocks (not inferential results)</th></tr>" + summary : "");
  $("#exclusionAckRow").hidden = matrix.incomplete_block_count === 0;
  $("#exclusionAck").checked = false;
  updateGuidance();
}

function updateGuidance() {
  const ids = selectedAlgorithms();
  const test = $("#test").value;
  $("#correction").disabled = test === "friedman_nemenyi";
  $("#correction").setAttribute("aria-describedby", test === "friedman_nemenyi" ? "testGuidance" : "");
  const matrix = state.matrix;
  const tTest = test === "paired_t" || test === "pairwise_t";
  $("#normalityAckRow").hidden = !tTest;
  const incomplete = matrix?.incomplete_block_count || 0;
  const completePairs = [];
  for (let left = 0; left < ids.length; left++) for (let right = left + 1; right < ids.length; right++) completePairs.push(matrix?.blocks.filter((block) => finite(block.values[ids[left]]) && finite(block.values[ids[right]])).length || 0);
  const completeAll = matrix?.blocks.filter((block) => ids.length >= 2 && ids.every((id) => finite(block.values[id]))).length || 0;
  let explanation = "Descriptive summaries remain available even when inference is unavailable. A dataset block is the independent unit; folds and repeated CV runs do not increase n.";
  if (!matrix?.compatibility.compatible) explanation += " Resolve the compatibility warning before testing.";
  else if (ids.length < 2 || ids.length > STATISTICAL_LIMITS.maxAlgorithms) explanation += " Select 2 to " + STATISTICAL_LIMITS.maxAlgorithms + " algorithms.";
  else if ((test === "wilcoxon" || test === "paired_t") && ids.length !== 2) explanation += " This test requires exactly two algorithms.";
  else if (test === "friedman_nemenyi" && ids.length < 3) explanation += " Friedman/Nemenyi requires at least three algorithms.";
  else if ((matrix?.blocks.length || 0) < 2) explanation += " At least two distinct dataset identities are required.";
  else if ((test === "wilcoxon" || test === "paired_t") && (completePairs[0] || 0) < 2) explanation += " This paired test needs at least two complete independent dataset blocks.";
  else if (test === "friedman_nemenyi" && completeAll < 2) explanation += " Friedman/Nemenyi needs at least two complete dataset blocks across every selected algorithm.";
  else if (test === "friedman_nemenyi" && $("#alternative").value !== "two-sided") explanation += " Friedman/Nemenyi is omnibus and two-sided; choose Two-sided alternative.";
  else if ((test === "pairwise_wilcoxon" || test === "pairwise_t") && !completePairs.some((count) => count >= 2)) explanation += " No selected algorithm pair has two complete independent dataset blocks.";
  else explanation += " " + (test === "paired_t" || test === "pairwise_t" ? "Paired t assumes approximately normal independent dataset-level score differences." : test.includes("wilcoxon") ? "Wilcoxon assumes a symmetric distribution of independent dataset-level paired differences." : "Friedman/Nemenyi requires complete matched blocks; Friedman uses a chi-square approximation and Nemenyi uses the studentized-range approximation.");
  if (incomplete) explanation += " " + incomplete + " incomplete block(s) are visible. Complete-case inference requires the separate exclusion acknowledgement.";
  $("#testGuidance").textContent = explanation;
  const invalidCount = ids.length < 2 || ids.length > STATISTICAL_LIMITS.maxAlgorithms ||
    ((test === "wilcoxon" || test === "paired_t") && (ids.length !== 2 || (completePairs[0] || 0) < 2)) ||
    (test === "friedman_nemenyi" && (ids.length < 3 || completeAll < 2)) ||
    ((test === "pairwise_wilcoxon" || test === "pairwise_t") && !completePairs.some((count) => count >= 2)) ||
    (test === "friedman_nemenyi" && $("#alternative").value !== "two-sided");
  $("#runAnalysis").disabled = !matrix || matrix.blocks.length < 2 || !matrix.compatibility.compatible || invalidCount || !$("#independenceAck").checked || (incomplete > 0 && !$("#exclusionAck").checked);
  if (tTest && !$("#normalityAck").checked) $("#runAnalysis").disabled = true;
}

function matrixPayload() {
  const matrix = state.matrix;
  return statisticalRequestPayload(matrix, {
    test: $("#test").value,
    alpha: $("#alpha").value,
    alternative: $("#alternative").value,
    correction: $("#test").value === "friedman_nemenyi" ? "none" : $("#correction").value,
    independenceAcknowledged: $("#independenceAck").checked,
    normalityAcknowledged: $("#normalityAck").checked,
    exclusionsAcknowledged: $("#exclusionAck").checked,
  });
}

async function runAnalysis() {
  if ($("#runAnalysis").disabled || $("#runAnalysis").dataset.running === "true") return;
  const button = $("#runAnalysis");
  const payload = matrixPayload();
  button.dataset.running = "true"; button.disabled = true; button.textContent = "Calculating…";
  try {
    const response = await csrfFetch("/api/statistical-analysis", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
    const output = await response.json();
    if (!response.ok) throw new Error(output.error || "The server rejected this analysis configuration.");
    state.analysis = output; state.settings = payload;
    renderAnalysis();
    status("Analysis complete over " + (typeof output.effective_n === "number" ? output.effective_n : "pair-specific") + " independent dataset block(s). No training or prediction was performed.");
  } catch (error) {
    status(error.message || "Statistical analysis failed.", true);
  } finally {
    button.dataset.running = "false"; button.textContent = "Run statistical analysis"; updateGuidance();
  }
}

function pText(value) { return finite(value) ? value.toPrecision(5) : "Unavailable"; }
function fmt(value, digits = 5) { return finite(value) ? value.toPrecision(digits) : "—"; }

function renderAnalysis() {
  const output = state.analysis;
  $("#resultSection").hidden = false;
  const p = output.p_value;
  const pairwiseTest = output.test.startsWith("pairwise_");
  const significance = pairwiseTest ? "Read pair-specific adjusted p-values" : finite(p) ? (p < output.alpha ? "Reject H₀ at this α" : "Do not reject H₀") : "Inference unavailable";
  const cards = [
    ["Test", output.test, output.method_detail || output.correction],
    ["Metric", output.metric, output.metric_direction + " is better"],
    ["Raw p-value", pairwiseTest ? "Pair-specific" : pText(p), significance],
    ["Significance level", output.alpha, "A non-significant result is not evidence of equivalence"],
    ["Effective independent n", typeof output.effective_n === "number" ? output.effective_n : JSON.stringify(output.effective_n), "Dataset blocks; never CV folds"],
    ["Effect size", output.effect_size ? output.effect_size.name + ": " + fmt(output.effect_size.value) : "See pairwise table", "Magnitude depends on the stated effect measure"],
  ];
  $("#resultSummary").innerHTML = "<div class=\"stat-result-grid\">" + cards.map((card) => "<article><span>" + esc(card[0]) + "</span><strong class=\"" + (card[0] === "Raw p-value" ? (finite(p) && p < output.alpha ? "stat-significant" : "stat-not-significant") : "") + "\">" + esc(card[1]) + "</strong><small>" + esc(card[2]) + "</small></article>").join("") + "</div><p class=\"muted\"><strong>H₀:</strong> " + esc(output.hypotheses?.null || "Unavailable") + "<br><strong>H₁:</strong> " + esc(output.hypotheses?.alternative || "Unavailable") + "</p>";
  const warningList = [...(output.warnings || []), ...(output.excluded_incomplete_blocks || []).map((item) => "Excluded incomplete block: " + item.label + " (" + item.reason + ").")];
  $("#resultWarnings").innerHTML = warningList.map((message) => "<p>" + esc(message) + "</p>").join("");
  let tables = "";
  if (output.average_ranks?.length) tables += "<h3>Average algorithm ranks (1 is best)</h3><div class=\"stat-table-scroll\"><table><thead><tr><th>Algorithm</th><th>Average rank</th></tr></thead><tbody>" + output.average_ranks.map((row) => "<tr><td>" + esc(state.matrix.algorithm_names[row.algorithm_id] || row.algorithm_id) + "</td><td>" + fmt(row.average_rank) + "</td></tr>").join("") + "</tbody></table></div>";
  if (output.pairwise?.length) tables += "<h3>Pairwise results</h3><div class=\"stat-table-scroll\"><table><thead><tr><th>Algorithm A</th><th>Algorithm B</th><th>n</th><th>Statistic</th><th>Raw p</th><th>Adjusted p</th><th>Difference A−B / rank diff</th><th>Effect size</th><th>Configured CI</th><th>Exclusions / availability</th></tr></thead><tbody>" + output.pairwise.map((row) => {
    const interval = row.confidence_interval ? "[" + fmt(row.confidence_interval.lower) + ", " + fmt(row.confidence_interval.upper) + "]" : "—";
    const effect = row.effect_size ? row.effect_size.name + ": " + fmt(row.effect_size.value) : "—";
    const difference = row.mean_difference_a_minus_b ?? row.mean_rank_difference_a_minus_b;
    const error = row.unavailable_reason || (row.excluded_blocks?.length ? row.excluded_blocks.length + " block(s) omitted for this pair" : "");
    return "<tr><td>" + esc(state.matrix.algorithm_names[row.algorithm_a] || row.algorithm_a) + "</td><td>" + esc(state.matrix.algorithm_names[row.algorithm_b] || row.algorithm_b) + "</td><td>" + esc(row.n ?? "—") + "</td><td>" + fmt(row.statistic) + "</td><td>" + pText(row.p_value) + "</td><td>" + pText(row.adjusted_p_value) + "</td><td>" + fmt(difference) + "</td><td>" + esc(effect) + "</td><td>" + esc(interval) + "</td><td>" + esc(error) + "</td></tr>";
  }).join("") + "</tbody></table></div>";
  if (output.critical_difference) tables += "<p class=\"muted\">Nemenyi critical difference at α=" + esc(output.critical_difference.alpha) + ": " + fmt(output.critical_difference.value) + ". This CD is not used for Holm-adjusted comparisons.</p>";
  $("#analysisTables").innerHTML = tables || "<p class=\"empty\">No inferential statistic is available. Descriptive measurements remain in the matrix.</p>";
  renderCharts();
}

function disposeCharts() {
  state.observer?.disconnect(); state.observer = null;
  for (const chart of state.charts.values()) chart.destroy();
  state.charts.clear();
}

function card(id, title, note, body) {
  return "<article class=\"chart-card stat-chart-card\" data-stat-chart=\"" + esc(id) + "\" data-rendered=\"false\"><div class=\"chart-head\"><h3>" + esc(title) + "</h3><div class=\"chart-actions\"><button type=\"button\" data-stat-render>Render</button><button type=\"button\" data-stat-fullscreen>Fullscreen</button><button type=\"button\" data-stat-png>PNG</button><button type=\"button\" data-stat-svg>SVG</button></div></div>" + body + "<p class=\"stat-chart-note\">" + esc(note) + "</p></article>";
}

function chartConfigBase(definition) {
  const color = "#38bdf8";
  if (definition.type === "scatter") return { type: "scatter", data: { datasets: definition.datasets }, options: { responsive: true, maintainAspectRatio: false, animation: false, scales: { x: { title: { display: true, text: definition.xTitle || "Dataset block" }, ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } }, y: { title: { display: true, text: definition.yTitle || "Observed score / difference" }, ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } } }, plugins: { legend: { labels: { color: "#cbd5e1" } } } } };
  return { type: definition.type || "bar", data: { labels: definition.labels, datasets: definition.datasets.map((dataset) => ({ ...dataset, backgroundColor: dataset.backgroundColor || color, borderColor: dataset.borderColor || color, pointRadius: dataset.pointRadius ?? 3, tension: 0.12 })) }, options: { responsive: true, maintainAspectRatio: false, animation: false, plugins: { legend: { labels: { color: "#cbd5e1" } } }, scales: { x: { ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } }, y: { ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } } } } };
}

function chartConfig(definition) { return themeAwareChartConfig(chartConfigBase(definition)); }

function buildCdSvg(output) {
  const pairs = output.pairwise || [];
  const ranks = output.average_ranks || [];
  if (!output.critical_difference || !finite(output.p_value) || output.p_value >= output.alpha || ranks.length < 3 || pairs.length !== ranks.length * (ranks.length - 1) / 2 || pairs.some((row) => !finite(row.p_value))) return null;
  const isDifferent = new Map(pairs.map((row) => [[row.algorithm_a, row.algorithm_b].sort().join("|"), row.p_value < output.alpha]));
  const canJoin = (a, b) => !isDifferent.get([a.algorithm_id, b.algorithm_id].sort().join("|"));
  const cliques = [];
  for (let mask = 1; mask < (1 << ranks.length); mask++) {
    const group = ranks.filter((_, index) => mask & (1 << index));
    if (group.length < 2 || !group.every((a, index) => group.slice(index + 1).every((b) => canJoin(a, b)))) continue;
    const maximal = !ranks.some((candidate) => !group.includes(candidate) && group.every((member) => canJoin(candidate, member)));
    if (maximal) cliques.push(group);
  }
  const sorted = [...ranks].sort((a, b) => a.average_rank - b.average_rank);
  const width = 940; const left = 250; const right = 890; const axisY = 72; const scale = (right - left) / Math.max(1, ranks.length - 1);
  const pos = (rank) => left + (rank - 1) * scale;
  const height = 170 + sorted.length * 22;
  const axis = "<line x1=\"" + left + "\" y1=\"" + axisY + "\" x2=\"" + right + "\" y2=\"" + axisY + "\" stroke=\"#cbd5e1\" stroke-width=\"2\"/><text x=\"" + left + "\" y=\"55\" fill=\"#cbd5e1\">rank 1 · best</text><text x=\"" + (right - 65) + "\" y=\"55\" fill=\"#cbd5e1\">rank k</text>";
  const points = sorted.map((row, index) => "<line x1=\"" + pos(row.average_rank) + "\" x2=\"" + pos(row.average_rank) + "\" y1=\"" + (axisY - 7) + "\" y2=\"" + (axisY + 7) + "\" stroke=\"#f8fafc\" stroke-width=\"2\"/><text x=\"15\" y=\"" + (axisY + 32 + index * 20) + "\" fill=\"#e2e8f0\">" + esc(state.matrix.algorithm_names[row.algorithm_id] || row.algorithm_id) + " (R̄=" + row.average_rank.toFixed(2) + ")</text>").join("");
  const shownCliques = cliques.slice(0, 10);
  const bars = shownCliques.map((group, index) => "<line x1=\"" + Math.min(...group.map((item) => pos(item.average_rank))) + "\" x2=\"" + Math.max(...group.map((item) => pos(item.average_rank))) + "\" y1=\"" + (axisY + 14 + index * 7) + "\" y2=\"" + (axisY + 14 + index * 7) + "\" stroke=\"#38bdf8\" stroke-width=\"5\"/>").join("");
  return "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 " + width + " " + height + "\"><rect width=\"100%\" height=\"100%\" fill=\"#0f172a\"/>" + axis + points + bars + "<text x=\"15\" y=\"" + (height - 15) + "\" fill=\"#94a3b8\" font-size=\"12\">Groups connected by bars are not significantly different by Nemenyi at the selected α." + (cliques.length > shownCliques.length ? " Only first 10 nonsignificant groups are rendered." : "") + "</text></svg>";
}

function buildPValueHeatmapSvg(output, valid) {
  const algorithms = output.algorithms || [];
  const cell = 76; const left = 210; const top = 112;
  const width = left + algorithms.length * cell + 24; const height = top + algorithms.length * cell + 24;
  const pairFor = (a, b) => valid.find((row) => (row.algorithm_a === a && row.algorithm_b === b) || (row.algorithm_a === b && row.algorithm_b === a));
  const header = algorithms.map((id, index) => "<text x=\"" + (left + index * cell + cell / 2) + "\" y=\"" + (top - 10) + "\" text-anchor=\"middle\" fill=\"#cbd5e1\" font-size=\"10\">" + esc((state.matrix.algorithm_names[id] || id).slice(0, 13)) + "</text>").join("");
  const rows = algorithms.map((id, row) => {
    const label = "<text x=\"12\" y=\"" + (top + row * cell + cell / 2 + 4) + "\" fill=\"#e2e8f0\" font-size=\"11\">" + esc((state.matrix.algorithm_names[id] || id).slice(0, 27)) + "</text>";
    const cells = algorithms.map((other, column) => {
      const x = left + column * cell; const y = top + row * cell;
      if (id === other) return "<rect x=\"" + x + "\" y=\"" + y + "\" width=\"" + (cell - 3) + "\" height=\"" + (cell - 3) + "\" fill=\"#1e293b\"/><text x=\"" + (x + cell / 2) + "\" y=\"" + (y + cell / 2 + 4) + "\" text-anchor=\"middle\" fill=\"#94a3b8\" font-size=\"12\">—</text>";
      const pair = pairFor(id, other); const p = pair?.adjusted_p_value ?? pair?.p_value;
      const fill = finite(p) && p < output.alpha ? "#7f1d35" : "#0c4a6e";
      return "<rect x=\"" + x + "\" y=\"" + y + "\" width=\"" + (cell - 3) + "\" height=\"" + (cell - 3) + "\" fill=\"" + (pair && finite(p) ? fill : "#1e293b") + "\"/><text x=\"" + (x + cell / 2) + "\" y=\"" + (y + cell / 2 + 4) + "\" text-anchor=\"middle\" fill=\"#f8fafc\" font-size=\"12\">" + (pair && finite(p) ? p.toFixed(3) : "n/a") + "</text>";
    }).join("");
    return label + cells;
  }).join("");
  return "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" + width + "\" height=\"" + height + "\" viewBox=\"0 0 " + width + " " + height + "\"><rect width=\"100%\" height=\"100%\" fill=\"#0f172a\"/><text x=\"12\" y=\"28\" fill=\"#f8fafc\" font-family=\"sans-serif\" font-size=\"16\">Pairwise p-value heatmap · adjusted values when present</text><text x=\"12\" y=\"52\" fill=\"#94a3b8\" font-size=\"11\">Pink: p &lt; α=" + output.alpha + " · Blue: not significant · n/a: unavailable</text>" + header + rows + "</svg>";
}

function svgForBase(definition) {
  if (definition.svg) return definition.svg;
  const width = 900; const height = 360; const pad = 45;
  const points = definition.datasets?.flatMap((dataset) => dataset.data || []) || [];
  const values = points.map((point) => point.y).filter(finite);
  if (!values.length) return "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"900\" height=\"360\"><text x=\"20\" y=\"30\">No finite data to plot</text></svg>";
  const xValues = points.map((point) => point.x).filter(finite);
  const xMin = Math.min(...xValues); const xRange = Math.max(...xValues) - xMin || 1;
  const yMin = Math.min(...values); const yRange = Math.max(...values) - yMin || 1;
  const marks = (definition.datasets || []).flatMap((dataset) => (dataset.data || []).slice(0, 200).filter((point) => finite(point.x) && finite(point.y)).map((point) => "<circle cx=\"" + (pad + (point.x - xMin) / xRange * (width - 2 * pad)) + "\" cy=\"" + (height - pad - (point.y - yMin) / yRange * (height - 2 * pad)) + "\" r=\"3\" fill=\"" + (dataset.borderColor || "#38bdf8") + "\"/>")).join("");
  return "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" + width + "\" height=\"" + height + "\" viewBox=\"0 0 " + width + " " + height + "\"><rect width=\"100%\" height=\"100%\" fill=\"#0f172a\"/><path d=\"M" + pad + " " + pad + "V" + (height - pad) + "H" + (width - pad) + "\" fill=\"none\" stroke=\"#64748b\"/>" + marks + "<text x=\"" + pad + "\" y=\"22\" fill=\"#e2e8f0\" font-family=\"sans-serif\" font-size=\"14\">" + esc(definition.title) + "</text></svg>";
}

function svgFor(definition) { return themeAwareSvg(svgForBase(definition)); }

function renderCharts() {
  if (!state.analysis || !state.matrix) return;
  disposeCharts();
  const output = state.analysis;
  const definitions = [];
  if (output.average_ranks?.length) definitions.push({ id: "average-ranks", title: "Average algorithm ranks", note: "Lower average rank is better; one rank per independent dataset block.", type: "bar", labels: output.average_ranks.map((row) => state.matrix.algorithm_names[row.algorithm_id] || row.algorithm_id), datasets: [{ label: "Average rank", data: output.average_ranks.map((row) => row.average_rank) }] });
  if (output.pairwise?.length) {
    const names = output.pairwise.map((row) => (state.matrix.algorithm_names[row.algorithm_a] || row.algorithm_a) + " vs " + (state.matrix.algorithm_names[row.algorithm_b] || row.algorithm_b));
    if (output.pairwise.some((row) => finite(row.effect_size?.value))) definitions.push({ id: "effect-size", title: "Pairwise effect sizes", note: "Effect measures differ by test and must be read with their labels in the results table.", type: "bar", labels: names, datasets: [{ label: "Effect size", data: output.pairwise.map((row) => row.effect_size?.value ?? null) }] });
    const valid = output.pairwise.filter((row) => finite(row.p_value));
    if (valid.length) {
      const header = "<thead><tr><th>Algorithm</th>" + output.algorithms.map((id) => "<th>" + esc(state.matrix.algorithm_names[id] || id) + "</th>").join("") + "</tr></thead>";
      const body = output.algorithms.map((algorithm) => "<tr><th>" + esc(state.matrix.algorithm_names[algorithm] || algorithm) + "</th>" + output.algorithms.map((other) => {
        if (algorithm === other) return "<td>—</td>";
        const matching = valid.find((row) => (row.algorithm_a === algorithm && row.algorithm_b === other) || (row.algorithm_a === other && row.algorithm_b === algorithm));
        const p = matching?.adjusted_p_value ?? matching?.p_value;
        return "<td" + (matching && finite(p) ? " style=\"background-color:" + (p < output.alpha ? "rgba(251,113,133,0.34)" : "rgba(56,189,248,0.10)") + "\"" : "") + ">" + (matching ? fmt(p, 4) : "Unavailable") + "</td>";
      }).join("") + "</tr>").join("");
      definitions.push({ id: "p-value-heatmap", title: "Pairwise p-value heatmap", note: "Adjusted p-values are shown when present; diagonal and unavailable pairs are blank. This is not a probability that the null is true.", html: "<div class=\"stat-table-scroll\"><table><tbody>" + header + body + "</tbody></table></div>", svg: buildPValueHeatmapSvg(output, valid) });
    }
  }
  const blocks = state.matrix.blocks;
  const scoreDatasets = state.matrix.algorithms.map((algorithm, index) => ({ label: state.matrix.algorithm_names[algorithm] || algorithm, data: blocks.map((block) => finite(block.values[algorithm]) ? { x: index + 1, y: block.values[algorithm] } : null).filter(Boolean), borderColor: ["#38bdf8", "#c084fc", "#34d399", "#fbbf24", "#fb7185", "#22d3ee", "#a3e635", "#f472b6", "#60a5fa", "#f97316"][index % 10] }));
  if (scoreDatasets.some((dataset) => dataset.data.length)) definitions.push({ id: "score-distribution", title: "Dataset-level score distribution", note: "One point per retained dataset block; this does not treat folds as independent.", type: "scatter", datasets: scoreDatasets, xTitle: "Algorithm index", yTitle: state.matrix.metric + " score" });
  const pair = output.pairwise?.[0];
  if (pair && ["wilcoxon", "paired_t"].includes(pair.test)) {
    const rows = blocks.filter((block) => finite(block.values[pair.algorithm_a]) && finite(block.values[pair.algorithm_b]));
    const values = rows.map((block, index) => ({ x: index + 1, y: block.values[pair.algorithm_a] - block.values[pair.algorithm_b] }));
    definitions.push({ id: "paired-differences", title: "Paired dataset-level differences", note: "Raw A−B difference by independent dataset block; positive values favor A only for higher-is-better metrics.", type: "scatter", datasets: [{ label: "A−B", data: values, borderColor: "#38bdf8" }], xTitle: "Complete dataset block index", yTitle: "Raw metric difference A−B" });
    if (pair.confidence_interval && finite(pair.mean_difference_a_minus_b)) {
      const ci = pair.confidence_interval; const low = finite(ci.lower) ? ci.lower : pair.mean_difference_a_minus_b; const high = finite(ci.upper) ? ci.upper : pair.mean_difference_a_minus_b;
      const minimum = Math.min(low, high, 0); const maximum = Math.max(low, high, 0); const range = maximum - minimum || 1;
      const x = (value) => 80 + (value - minimum) / range * 740;
      const y = 105;
      const lowLabel = finite(ci.lower) ? fmt(low) : "−∞"; const highLabel = finite(ci.upper) ? fmt(high) : "+∞";
      const arrows = (!finite(ci.lower) ? "<path d=\"M" + x(low) + " " + y + " l10 -6 v12 z\" fill=\"#38bdf8\"/>" : "") + (!finite(ci.upper) ? "<path d=\"M" + x(high) + " " + y + " l-10 -6 v12 z\" fill=\"#38bdf8\"/>" : "");
      const svg = "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 900 190\"><rect width=\"100%\" height=\"100%\" fill=\"#0f172a\"/><line x1=\"" + x(0) + "\" y1=\"45\" x2=\"" + x(0) + "\" y2=\"145\" stroke=\"#64748b\" stroke-dasharray=\"5 4\"/><line x1=\"" + x(low) + "\" y1=\"" + y + "\" x2=\"" + x(high) + "\" y2=\"" + y + "\" stroke=\"#38bdf8\" stroke-width=\"5\"/>" + arrows + "<circle cx=\"" + x(pair.mean_difference_a_minus_b) + "\" cy=\"" + y + "\" r=\"7\" fill=\"#f8fafc\"/><text x=\"80\" y=\"35\" fill=\"#e2e8f0\">Mean A−B and " + ((1 - output.alpha) * 100).toFixed(0) + "% paired t interval</text><text x=\"" + x(low) + "\" y=\"130\" fill=\"#94a3b8\">" + lowLabel + "</text><text x=\"" + x(high) + "\" y=\"130\" fill=\"#94a3b8\">" + highLabel + "</text><text x=\"" + x(0) + "\" y=\"165\" fill=\"#94a3b8\">zero difference</text></svg>";
      definitions.push({ id: "confidence-interval", title: "Paired t confidence interval", note: ci.method + ". This interval estimates mean difference, not a prediction interval.", svg });
    }
  }
  const cd = buildCdSvg(output);
  if (cd) definitions.push({ id: "critical-difference", title: "Nemenyi Critical Difference Diagram", note: "Shown only after a significant Friedman omnibus result, with complete blocks, valid Nemenyi p-values and a finite CD. Connected groups are not significantly different at α.", svg: cd });
  $("#charts").innerHTML = definitions.map((definition) => card(definition.id, definition.title, definition.note, definition.html || (definition.svg ? themeAwareSvg(definition.svg) : "<div class=\"chart-wrap\"><canvas aria-label=\"" + esc(definition.title) + "\" role=\"img\"></canvas></div>"))).join("") || "<p class=\"empty\">No inferential visualizations are available. Descriptive matrix values remain visible.</p>";
  state.chartDefinitions = new Map(definitions.map((definition) => [definition.id, definition]));
  if ("IntersectionObserver" in globalThis) {
    state.observer = new IntersectionObserver((entries) => entries.forEach((entry) => { if (entry.isIntersecting) { renderCard(entry.target); state.observer.unobserve(entry.target); } }), { rootMargin: "160px" });
    document.querySelectorAll(".stat-chart-card canvas").forEach((canvas) => state.observer.observe(canvas.closest(".stat-chart-card")));
  }
  document.querySelectorAll("[data-stat-render]").forEach((button) => button.addEventListener("click", () => renderCard(button.closest(".stat-chart-card"))));
  document.querySelectorAll("[data-stat-fullscreen]").forEach((button) => button.addEventListener("click", async () => { const host = button.closest(".stat-chart-card"); renderCard(host); try { await host.requestFullscreen?.(); } catch { status("Fullscreen is not available in this browser.", true); } }));
  document.querySelectorAll("[data-stat-png]").forEach((button) => button.addEventListener("click", () => { const host = button.closest(".stat-chart-card"); renderCard(host); downloadPng(host); }));
  document.querySelectorAll("[data-stat-svg]").forEach((button) => button.addEventListener("click", () => { const definition = state.chartDefinitions.get(button.closest(".stat-chart-card").dataset.statChart); const svg = themeAwareSvg(definition.svg || svgForBase(definition)); download(definition.id + ".svg", svg, "image/svg+xml;charset=utf-8"); }));
}

function renderCard(host) {
  if (host.dataset.rendered === "true") return;
  const definition = state.chartDefinitions.get(host.dataset.statChart);
  const canvas = host.querySelector("canvas");
  if (!canvas) { host.dataset.rendered = "true"; return; }
  if (!globalThis.Chart) { host.querySelector(".stat-chart-note").textContent = "Chart.js is not available; the saved numeric result remains available for CSV/JSON."; return; }
  try { state.charts.set(definition.id, new Chart(canvas, chartConfig(definition))); host.dataset.rendered = "true"; }
  catch (error) { host.querySelector(".stat-chart-note").textContent = "Chart render failed: " + error.message; }
}

function csv(rows, fields) {
  const quote = (value) => "\"" + String(value ?? "").replaceAll("\"", "\"\"") + "\"";
  return [fields.map((field) => quote(field.label)).join(","), ...rows.map((row) => fields.map((field) => quote(field.value(row))).join(","))].join("\r\n");
}

function download(name, body, mime) {
  const url = URL.createObjectURL(new Blob([body], { type: mime }));
  const anchor = document.createElement("a"); anchor.href = url; anchor.download = name; anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function downloadPng(host) {
  const canvas = host.querySelector("canvas");
  if (canvas) { download(host.dataset.statChart + ".png", canvas.toDataURL("image/png"), "image/png"); return; }
  const definition = state.chartDefinitions.get(host.dataset.statChart);
  const svg = themeAwareSvg(definition.svg || svgForBase(definition));
  const image = new Image();
  const objectUrl = URL.createObjectURL(new Blob([svg], { type: "image/svg+xml;charset=utf-8" }));
  image.onload = () => {
    const ratio = image.naturalWidth && image.naturalHeight ? image.naturalWidth / image.naturalHeight : 2;
    const raster = document.createElement("canvas"); raster.width = 1800; raster.height = Math.max(600, Math.round(1800 / ratio));
    const context = raster.getContext("2d");
    if (!context) { URL.revokeObjectURL(objectUrl); status("This browser cannot create a local PNG canvas.", true); return; }
    context.fillStyle = "#0f172a"; context.fillRect(0, 0, raster.width, raster.height);
    context.drawImage(image, 0, 0, raster.width, raster.height);
    raster.toBlob((blob) => { URL.revokeObjectURL(objectUrl); if (blob) download(host.dataset.statChart + ".png", blob, "image/png"); else status("The browser could not rasterize this local SVG.", true); }, "image/png");
  };
  image.onerror = () => { URL.revokeObjectURL(objectUrl); status("The local SVG could not be converted to PNG.", true); };
  image.src = objectUrl;
}

function exportMatrix() {
  const matrix = state.matrix;
  if (!matrix) return;
  const fields = [{ label: "dataset_block", value: (row) => row.label }, ...matrix.algorithms.map((id) => ({ label: matrix.algorithm_names[id] || id, value: (row) => row.values[id] }))];
  download("mlbench-statistical-measurement-matrix.csv", csv(matrix.blocks, fields), "text/csv;charset=utf-8");
}

function exportPairs() {
  if (!state.analysis) return;
  const rows = state.analysis.pairwise || [];
  const keys = ["algorithm_a", "algorithm_b", "test", "n", "effective_n_nonzero", "statistic", "p_value", "adjusted_p_value", "mean_difference_a_minus_b", "mean_rank_difference_a_minus_b", "zero_differences", "tied_absolute_differences"];
  download("mlbench-statistical-pairwise.csv", csv(rows, keys.map((key) => ({ label: key, value: (row) => row[key] }))), "text/csv;charset=utf-8");
}

function exportRanks() {
  if (!state.analysis) return;
  download("mlbench-statistical-ranks.csv", csv(state.analysis.average_ranks || [], [{ label: "algorithm_id", value: (row) => row.algorithm_id }, { label: "algorithm", value: (row) => state.matrix.algorithm_names[row.algorithm_id] || row.algorithm_id }, { label: "average_rank", value: (row) => row.average_rank }, { label: "rank_one_is_best", value: (row) => row.rank_one_is_better }]), "text/csv;charset=utf-8");
}

function exportReport() {
  const body = { exported_at: new Date().toISOString(), settings: state.settings, assumptions: state.analysis?.warnings || [], measurement_matrix: state.matrix, analysis: state.analysis };
  download("mlbench-statistical-analysis.json", JSON.stringify(body, null, 2), "application/json;charset=utf-8");
}

function bind() {
  $("#loadRecords").addEventListener("click", loadRecords);
  $("#metric").addEventListener("change", () => { renderMatrix(); invalidateAnalysis(); });
  $("#algorithmSelect").addEventListener("change", () => { renderMatrix(); invalidateAnalysis(); });
  ["#test", "#alpha", "#alternative", "#correction"].forEach((selector) => $(selector).addEventListener("change", () => { invalidateAnalysis(); updateGuidance(); }));
  ["#independenceAck", "#exclusionAck", "#normalityAck"].forEach((selector) => $(selector).addEventListener("change", updateGuidance));
  $("#runAnalysis").addEventListener("click", runAnalysis);
  $("#exportMatrix").addEventListener("click", exportMatrix);
  $("#exportPairs").addEventListener("click", exportPairs);
  $("#exportRanks").addEventListener("click", exportRanks);
  $("#exportReport").addEventListener("click", exportReport);
  $("#printReport").addEventListener("click", () => window.print());
  window.addEventListener("beforeprint", () => document.querySelectorAll(".stat-chart-card").forEach(renderCard));
  window.addEventListener("mlbench-theme-change", () => { if (state.analysis && state.matrix) renderCharts(); });
}

if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", initialize, { once: true });
else initialize();
