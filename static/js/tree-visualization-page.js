import { buildTreeSvg, buildSupportVectorHeatmap, buildCategoricalConditionalHeatmaps, buildBoostingSummaryChart, buildAgglomerativeHierarchyChart, calculateTreeLayout, downloadPng, downloadSvg } from "./tree-visualization-renderer.js";
import { buildEnsembleSvg } from "./ensemble-inspection-renderer.mjs";
import { renderFittedInspectionHtml } from "./utils/fitted-inspection-renderer.mjs";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const runId = params.get("run_id");
const algorithmId = params.get("algorithm_id");
let hasMultipleTrees = false;
let isForest = false;
const state = { context: null, contextCount: 0, treeIndex: 0, artifact: null, treeCount: 0, currentView: "visual", layout: null, viewBox: null, baseViewBox: null };

function updateTreeControls() {
  const treeArtifact = Boolean(state.artifact?.tree);
  $("treeControl").classList.toggle("hidden", state.currentView !== "visual" || !treeArtifact || !hasMultipleTrees);
  document.querySelectorAll("[data-tree-only]").forEach((element) => element.classList.toggle("hidden", state.currentView !== "visual" || !treeArtifact));
  $("contextControl").classList.toggle("hidden", state.currentView !== "visual" || state.contextCount < 2);
}

function selectInspectorView(view) {
  state.currentView = view;
  const visual = view === "visual";
  $("workspace").classList.toggle("hidden", !visual);
  $("importancePanel").classList.toggle("hidden", !visual || !$("importanceList").childElementCount);
  for (const name of ["details", "parameters", "json"]) {
    $(`${name}TabPanel`).classList.toggle("hidden", view !== name);
  }
  for (const tab of document.querySelectorAll("[role=tab][data-view]")) {
    tab.setAttribute("aria-selected", String(tab.dataset.view === view));
  }
  updateTreeControls();
}

for (const tab of document.querySelectorAll("[role=tab][data-view]")) {
  tab.addEventListener("click", () => selectInspectorView(tab.dataset.view));
}

function renderSummaryPanels(artifact, details) {
  const content = $("detailsContent");
  content.replaceChildren();
  const fields = [
    ["Algorithm", artifact.algorithm_name || details.algorithm_name || artifact.algorithm_id || "Fitted model"],
    ["Estimator", details.estimator_class || "Not recorded"],
    ["Implementation", details.implementation || "Not recorded"],
    ["Provenance", artifact.provenance || "Retained fitted evaluation estimator"],
    ["Features", Array.isArray(details.feature_names) ? details.feature_names.join(", ") : "Not recorded"],
  ];
  const table = document.createElement("table");
  const body = document.createElement("tbody");
  for (const [label, value] of fields) {
    const row = document.createElement("tr");
    const heading = document.createElement("th"); heading.textContent = label;
    const cell = document.createElement("td"); cell.textContent = String(value);
    row.append(heading, cell); body.append(row);
  }
  table.append(body); content.append(table);
  const inspection = details.inspection || {};
  const architecture = inspection.ensemble_architecture;
  if (architecture) {
    const title = document.createElement("h3"); title.textContent = "Fitted ensemble components"; content.append(title);
    const componentTable = document.createElement("table");
    const componentBody = document.createElement("tbody");
    const header = document.createElement("tr");
    for (const label of ["Name", "Fitted estimator", "Fitted", "Weight / stage"]) {
      const cell = document.createElement("th"); cell.textContent = label; header.append(cell);
    }
    componentBody.append(header);
    for (const component of architecture.components || []) {
      const row = document.createElement("tr");
      for (const value of [component.name, component.class_name, component.fitted ? "Yes" : "No",
        component.weight !== undefined ? `weight ${component.weight}` : component.stage !== undefined ? `stage ${component.stage}` : "—"]) {
        const cell = document.createElement("td"); cell.textContent = String(value); row.append(cell);
      }
      componentBody.append(row);
    }
    if (architecture.final_estimator) {
      const row = document.createElement("tr");
      for (const value of [architecture.final_estimator.name, architecture.final_estimator.class_name, architecture.final_estimator.fitted ? "Yes" : "No", "final estimator"]) {
        const cell = document.createElement("td"); cell.textContent = String(value); row.append(cell);
      }
      componentBody.append(row);
    }
    componentTable.append(componentBody); content.append(componentTable);
    const aggregation = document.createElement("p"); aggregation.textContent = `Aggregation: ${architecture.aggregation || "Not recorded"}`; content.append(aggregation);
    if (architecture.truncated) {
      const note = document.createElement("p"); note.className = "muted";
      note.textContent = `The retained component summary is bounded; total estimator count: ${architecture.estimator_count_total ?? architecture.components.length}.`;
      content.append(note);
    }
  }
  for (const [key, value] of Object.entries(inspection)) {
    if (key === "ensemble_architecture" || key === "estimator_parameters") continue;
    const section = document.createElement("details");
    const summary = document.createElement("summary"); summary.textContent = key.replaceAll("_", " ");
    const pre = document.createElement("pre"); pre.textContent = JSON.stringify(value, null, 2);
    section.append(summary, pre); content.append(section);
  }
  const paramsBody = $("parametersContent"); paramsBody.replaceChildren();
  const parameterTable = document.createElement("table");
  const parameterRows = Object.entries(inspection.estimator_parameters || {});
  for (const [name, value] of parameterRows) {
    const row = document.createElement("tr");
    const key = document.createElement("th"); key.textContent = name;
    const cell = document.createElement("td"); cell.textContent = typeof value === "string" ? value : JSON.stringify(value);
    row.append(key, cell); parameterTable.append(row);
  }
  if (parameterRows.length) paramsBody.append(parameterTable);
  else { const empty = document.createElement("p"); empty.className = "empty-state"; empty.textContent = "Estimator parameters were not retained for this artifact."; paramsBody.append(empty); }
  $("technicalJson").textContent = JSON.stringify(artifact, null, 2);
}

function setStatus(message, tone = "") {
  const status = $("runStatus");
  status.textContent = message;
  status.className = `status${tone ? ` ${tone}` : ""}`;
}

async function requestJson(url) {
  const response = await fetch(url);
  let payload = {};
  try { payload = await response.json(); } catch { /* An empty server response is shown as a request error. */ }
  if (!response.ok) throw new Error(`GET ${url} failed with HTTP ${response.status}${response.statusText ? ` ${response.statusText}` : ""}.${typeof payload.error === "string" && payload.error.trim() ? ` ${payload.error.trim()}` : ""}`);
  return payload;
}

function endpoint(context, treeIndex) {
  const query = new URLSearchParams({
    repeat: String(context.repeat),
    fold: String(context.fold),
  });
  if (treeIndex !== null) query.set("tree_index", String(treeIndex));
  return `/api/visualizations/${encodeURIComponent(runId)}/${encodeURIComponent(algorithmId)}?${query}`;
}

function renderImportance(items) {
  const panel = $("importancePanel");
  const list = $("importanceList");
  panel.classList.toggle("hidden", !Array.isArray(items) || !items.length);
  if (!Array.isArray(items) || !items.length) return;
  const sorted = [...(items || [])].sort((a, b) => Number(b.importance || 0) - Number(a.importance || 0));
  const maximum = Math.max(0, ...sorted.map((item) => Number(item.importance || 0)));
  list.replaceChildren();
  for (const item of sorted) {
    const row = document.createElement("li");
    row.className = "importance-row";
    const name = document.createElement("span");
    name.className = "importance-name";
    name.textContent = item.feature;
    name.title = item.feature;
    const track = document.createElement("span");
    track.className = "importance-track";
    const fill = document.createElement("span");
    fill.className = "importance-fill";
    fill.style.display = "block";
    fill.style.width = `${maximum > 0 ? (Number(item.importance) / maximum) * 100 : 0}%`;
    track.append(fill);
    const value = document.createElement("span");
    value.className = "importance-value";
    value.textContent = Number(item.importance || 0).toFixed(4);
    row.append(name, track, value);
    list.append(row);
  }
}

function addDetail(label, value) {
  const wrapper = document.createElement("div");
  const term = document.createElement("dt");
  term.textContent = label;
  const description = document.createElement("dd");
  description.textContent = value;
  wrapper.append(term, description);
  $("nodeDetails").append(wrapper);
}

function inspectNode(node, selectedElement) {
  document.querySelectorAll(".tree-node.is-selected").forEach((item) => item.classList.remove("is-selected"));
  selectedElement?.classList.add("is-selected");
  $("nodeDetails").replaceChildren();
  $("inspectorHint").textContent = `Node ${node.id}${node.is_leaf ? " · leaf" : " · split"}`;
  if (!node.is_leaf) {
    addDetail("Split feature", node.feature);
    if (node.categorical) {
      addDetail("Split type", "Categorical multiway ID3 split");
      addDetail("Branches", (node.children || []).map((branch) => branch.branch_value).join("\n"));
    } else {
      addDetail("Condition", `${node.feature} ≤ ${node.threshold}`);
    }
  } else {
    const prediction = state.artifact.task === "classification" ? node.predicted_class : node.predicted_value;
    addDetail("Prediction", String(prediction));
  }
  addDetail("Criterion", state.artifact.criterion);
  addDetail("Impurity", String(node.impurity));
  addDetail("Samples", String(node.samples));
  addDetail("Weighted samples", String(node.weighted_samples));
  if (node.class_distribution) {
    const values = Object.entries(node.class_distribution).map(([label, count]) => `${label}: ${count}`).join("\n");
    addDetail("Class distribution", values || "No class values");
  }
}

function updateViewBox(svg) {
  if (state.viewBox) svg.setAttribute("viewBox", state.viewBox.join(" "));
}

function setupInteractions(svg, tree) {
  state.layout = calculateTreeLayout(tree);
  state.baseViewBox = [0, 0, state.layout.width, state.layout.height];
  state.viewBox = [...state.baseViewBox];
  updateViewBox(svg);

  const zoomBy = (factor, center) => {
    const [x, y, width, height] = state.viewBox;
    const nextWidth = Math.max(state.layout.width / 40, Math.min(state.layout.width * 4, width * factor));
    const nextHeight = Math.max(state.layout.height / 40, Math.min(state.layout.height * 4, height * factor));
    const cx = center?.x ?? x + width / 2;
    const cy = center?.y ?? y + height / 2;
    const ratio = nextWidth / width;
    state.viewBox = [cx - (cx - x) * ratio, cy - (cy - y) * ratio, nextWidth, nextHeight];
    updateViewBox(svg);
  };

  let drag = null;
  svg.addEventListener("pointerdown", (event) => {
    if (event.target.closest(".tree-node")) return;
    drag = { x: event.clientX, y: event.clientY, viewBox: [...state.viewBox] };
    svg.setPointerCapture(event.pointerId);
  });
  svg.addEventListener("pointermove", (event) => {
    if (!drag) return;
    const rect = svg.getBoundingClientRect();
    const [x, y, width, height] = drag.viewBox;
    state.viewBox = [
      x - ((event.clientX - drag.x) / rect.width) * width,
      y - ((event.clientY - drag.y) / rect.height) * height,
      width,
      height,
    ];
    updateViewBox(svg);
  });
  svg.addEventListener("pointerup", () => { drag = null; });
  svg.addEventListener("pointercancel", () => { drag = null; });
  svg.addEventListener("wheel", (event) => {
    event.preventDefault();
    const rect = svg.getBoundingClientRect();
    const [x, y, width, height] = state.viewBox;
    const center = {
      x: x + ((event.clientX - rect.left) / rect.width) * width,
      y: y + ((event.clientY - rect.top) / rect.height) * height,
    };
    zoomBy(event.deltaY < 0 ? 0.85 : 1.18, center);
  }, { passive: false });
  svg.addEventListener("click", (event) => {
    const group = event.target.closest(".tree-node");
    if (!group) return;
    const node = state.artifact.tree.nodes.find((item) => Number(item.id) === Number(group.dataset.nodeId));
    if (node) inspectNode(node, group);
  });
  svg.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    const group = event.target.closest(".tree-node");
    if (!group) return;
    event.preventDefault();
    group.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  $("zoomIn").onclick = () => zoomBy(0.8);
  $("zoomOut").onclick = () => zoomBy(1.25);
  $("fitTree").onclick = () => {
    state.viewBox = [...state.baseViewBox];
    updateViewBox(svg);
  };
  for (const id of ["zoomIn", "zoomOut", "fitTree", "exportSvg", "exportPng"]) $(id).disabled = false;
}

function addSvgChart(parent, title, svgMarkup, description) {
  if (!svgMarkup) return null;
  const section = document.createElement("section");
  section.className = "panel inspection-chart";
  const heading = document.createElement("h2"); heading.textContent = title;
  const note = document.createElement("p"); note.className = "text-xs text-slate-400"; note.textContent = description;
  const chart = document.createElement("div"); chart.className = "inspection-chart-canvas"; chart.innerHTML = svgMarkup;
  const actions = document.createElement("div"); actions.className = "inspection-chart-actions";
  const fileStem = title.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "fitted-chart";
  const exportMarkup = () => chart.querySelector("svg").outerHTML.replace(/(<svg\b[^>]*>)/i, '$1<rect width="100%" height="100%" fill="#020617"/>');
  for (const [label, action] of [
    ["Expand", () => { section.classList.toggle("expanded"); actions.firstChild.textContent = section.classList.contains("expanded") ? "Close expanded view" : "Expand"; }],
    ["Export SVG", () => downloadSvg(exportMarkup(), `${fileStem}.svg`)],
    ["Export PNG", () => downloadPng(exportMarkup(), `${fileStem}.png`)],
  ]) {
    const button = document.createElement("button"); button.type = "button"; button.textContent = label;
    button.addEventListener("click", async () => { try { await action(); } catch (error) { setStatus(error.message, "error"); } });
    actions.append(button);
  }
  section.append(heading, note, actions, chart); parent.append(section);
  return section;
}

function inspectionCharts(details) {
  const data = details.inspection || {};
  const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[ch]);
  const finiteMatrix = (value) => Array.isArray(value) && value.length <= 100
    && value.every((row) => Array.isArray(row) && row.length <= 2_000 && row.every((item) => typeof item === "number" && Number.isFinite(item)))
    && value.reduce((size, row) => size + row.length, 0) <= 2_000;
  const svg = (inner, height = 250) => `<svg viewBox="0 0 760 ${height}" role="img" class="min-w-[600px] max-w-full rounded-lg bg-slate-950 p-2" xmlns="http://www.w3.org/2000/svg">${inner}</svg>`;
  const output = [];

  const probability = data.feature_log_prob || data.feature_log_likelihood || data.complement_feature_weights;
  for (const chart of buildCategoricalConditionalHeatmaps(data)) {
    output.push([chart.title, chart.markup, chart.description]);
  }
  const boosting = buildBoostingSummaryChart(data.boosting_summary);
  if (boosting) output.push(["Histogram boosting stages", boosting.markup, boosting.description]);
  if (finiteMatrix(probability) && probability.length && probability[0].length) {
    const rows = probability.slice(0, 30), cols = Math.min(80, rows[0].length), cellW = 20, cellH = 22;
    const values = rows.flatMap((row) => row.slice(0, cols).map(Number));
    const lo = Math.min(...values), hi = Math.max(...values), span = hi - lo || 1;
    const marks = rows.flatMap((row, r) => row.slice(0, cols).map((v, c) => {
      const intensity = Math.round((Number(v) - lo) / span * 210);
      return `<rect x="${105 + c * cellW}" y="${24 + r * cellH}" width="${cellW - 1}" height="${cellH - 1}" fill="rgb(${35 + intensity},${85 + Math.round(intensity * .45)},${170 - Math.round(intensity * .55)})"><title>${esc(details.class_order?.[r] ?? `Class ${r + 1}`)}, ${esc(details.feature_names?.[c] ?? `Feature ${c + 1}`)}: ${Number(v).toPrecision(4)}</title></rect>`;
    })).join("");
    const labels = rows.map((_, i) => `<text x="98" y="${38 + i * cellH}" text-anchor="end" fill="#cbd5e1" font-size="10">${esc(details.class_order?.[i] ?? `Class ${i + 1}`)}</text>`).join("");
    const featureLabels = Array.from({ length: cols }, (_, i) => `<text transform="translate(${110 + i * cellW} ${32 + rows.length * cellH}) rotate(45)" fill="#cbd5e1" font-size="9">${esc(details.feature_names?.[i] ?? `Feature ${i + 1}`)}</text>`).join("");
    const chartWidth = 115 + cols * cellW;
    output.push(["Naive Bayes fitted likelihood heatmap", `<svg viewBox="0 0 ${chartWidth} ${112 + rows.length * cellH}" role="img" class="min-w-[600px] max-w-full rounded-lg bg-slate-950 p-2" style="min-width:${chartWidth}px" xmlns="http://www.w3.org/2000/svg"><text x="105" y="15" fill="#94a3b8" font-size="10">Fitted feature</text>${labels}${featureLabels}${marks}</svg>`, "Fitted class-by-feature log likelihood or complement weights. Feature and class labels are shown; colors are relative within this matrix and are not predicted sample probabilities."]);
  } else if (Array.isArray(probability) && probability.length && Array.isArray(probability[0])
      && Array.isArray(probability[0][0])) {
    let cellsUsed = 0;
    for (const [featureIndex, matrix] of probability.slice(0, 25).entries()) {
      if (!finiteMatrix(matrix) || !matrix.length || !matrix[0].length || cellsUsed >= 2_000) continue;
      const rows = matrix.slice(0, 30), cols = Math.min(80, rows[0].length, 2_000 - cellsUsed), cellW = Math.min(11, 700 / cols), cellH = 18;
      cellsUsed += rows.length * cols;
      const vals = rows.flatMap((row) => row.slice(0, cols).map(Number)), lo = Math.min(...vals), hi = Math.max(...vals), span = hi - lo || 1;
      const marks = rows.flatMap((row, r) => row.slice(0, cols).map((v, c) => {
        const intensity = Math.round((Number(v) - lo) / span * 210);
        return `<rect x="${45 + c * cellW}" y="${24 + r * cellH}" width="${cellW + 0.4}" height="${cellH - 1}" fill="rgb(${35 + intensity},${85 + Math.round(intensity * .45)},${170 - Math.round(intensity * .55)})"><title>${esc(details.class_order?.[r] ?? `Class ${r + 1}`)}, category ${c}: ${Number(v).toPrecision(4)}</title></rect>`;
      })).join("");
      const labels = rows.map((_, i) => `<text x="2" y="${37 + i * cellH}" fill="#cbd5e1" font-size="10">${esc(details.class_order?.[i] ?? `Class ${i + 1}`)}</text>`).join("");
      output.push([`Categorical Naive Bayes · ${esc(details.feature_names?.[featureIndex] ?? `Feature ${featureIndex + 1}`)}`, svg(`${labels}${marks}`, 30 + rows.length * cellH), "Fitted class-by-category log likelihoods. Category indices follow the estimator's encoded category order."]);
    }
  } else if (finiteMatrix(data.theta) && data.theta.length && data.theta[0].length) {
    const rows = data.theta.slice(0, 30), cols = Math.min(80, rows[0].length), cellW = Math.min(11, 700 / cols), cellH = 18;
    const values = rows.flatMap((row) => row.slice(0, cols).map(Number));
    const lo = Math.min(...values), hi = Math.max(...values), span = hi - lo || 1;
    const marks = rows.flatMap((row, r) => row.slice(0, cols).map((v, c) => `<rect x="${45 + c * cellW}" y="${24 + r * cellH}" width="${cellW + 0.4}" height="${cellH - 1}" fill="rgb(${35 + Math.round((Number(v) - lo) / span * 210)},130,180)"/>`)).join("");
    const labels = rows.map((_, i) => `<text x="2" y="${37 + i * cellH}" fill="#cbd5e1" font-size="10">${esc(details.class_order?.[i] ?? `Class ${i + 1}`)}</text>`).join("");
    output.push(["Gaussian Naive Bayes class means", svg(`${labels}${marks}`, 30 + rows.length * cellH), "Heatmap of fitted per-class feature means. Variances remain available in the fitted detail table."]);
  }

  const coefficients = data.coef;
  if (Array.isArray(coefficients) && coefficients.length) {
    const row = Array.isArray(coefficients[0]) ? coefficients[0] : coefficients;
    const values = row.slice(0, 30).map(Number).filter(Number.isFinite);
    if (values.length) {
      const max = Math.max(1e-12, ...values.map(Math.abs));
      const bars = values.map((v, i) => {
        const y = 24 + i * 21, width = Math.abs(v) / max * 250;
        return `<text x="0" y="${y + 13}" fill="#cbd5e1" font-size="10">${esc(details.feature_names?.[i] ?? `Feature ${i + 1}`)}</text><rect x="280" y="${y}" width="${width}" height="14" fill="${v < 0 ? "#fb923c" : "#38bdf8"}"/><text x="${286 + width}" y="${y + 11}" fill="#e2e8f0" font-size="10">${v.toPrecision(4)}</text>`;
      }).join("");
      output.push(["Linear model coefficients", svg(bars, 30 + values.length * 21), "First fitted output only; values correspond to estimator-input features and are not back-transformed to original feature scales."]);
    }
  }

  const supportVectors = buildSupportVectorHeatmap(data, details.feature_names || []);
  if (supportVectors) output.push(["Support vectors · retained estimator feature values", supportVectors.markup, supportVectors.description]);

  const network = data.network_layers;
  if (Array.isArray(network?.dimensions) && network.dimensions.length >= 2 && network.dimensions.length <= 12) {
    const dims = network.dimensions.map((n) => Math.max(1, Math.min(12, Number(n) || 1)));
    const width = 760, height = 280, left = 45, gap = (width - 90) / Math.max(1, dims.length - 1);
    const positions = dims.map((count, layer) => Array.from({ length: count }, (_, node) => [left + layer * gap, 25 + (height - 50) * (node + 1) / (count + 1)]));
    const edges = positions.slice(0, -1).flatMap((layer, li) => layer.flatMap(([x1, y1]) => positions[li + 1].map(([x2, y2]) => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#475569" stroke-width="1"/>`))).join("");
    const nodes = positions.flatMap((layer, li) => layer.map(([x, y]) => `<circle cx="${x}" cy="${y}" r="6" fill="#38bdf8"><title>${li === 0 ? "Input" : li === positions.length - 1 ? "Output" : `Hidden ${li}`} layer · ${network.dimensions[li]} fitted dimensions</title></circle>`)).join("");
    const layerLabels = positions.map((layer, li) => `<text x="${layer[0][0]}" y="${height - 5}" text-anchor="middle" fill="#cbd5e1" font-size="10">${li === 0 ? "In" : li === positions.length - 1 ? "Out" : `H${li}`} · ${network.dimensions[li]}</text>`).join("");
    output.push(["MLP fitted architecture", svg(`${edges}${nodes}${layerLabels}`, height), `Layer dimensions and activation ${esc(network.activations || "not retained")}; edges show connectivity only, not learned weight magnitude.`]);
  }

  if (finiteMatrix(data.cluster_centers) && data.cluster_centers.length && data.cluster_centers[0].length >= 2) {
    const centers = data.cluster_centers.slice(0, 100), xs = centers.map((r) => Number(r[0])), ys = centers.map((r) => Number(r[1]));
    const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
    const sx = (v) => 40 + (v - minX) / (maxX - minX || 1) * 680, sy = (v) => 220 - (v - minY) / (maxY - minY || 1) * 180;
    const marks = centers.map((r, i) => `<circle cx="${sx(Number(r[0]))}" cy="${sy(Number(r[1]))}" r="6" fill="hsl(${i * 137.5 % 360} 75% 60%)"><title>Cluster ${i}: ${r.slice(0, 2).map(Number).join(", ")}</title></circle>`).join("");
    output.push(["Cluster centroids", svg(`${marks}<text x="350" y="245" fill="#cbd5e1" font-size="11">${esc(details.feature_names?.[0] || "Feature 1")}</text><text x="8" y="16" fill="#cbd5e1" font-size="11">${esc(details.feature_names?.[1] || "Feature 2")}</text>`), "First two estimator-space features; higher dimensions are omitted from this view."]);
  }

  if (finiteMatrix(data.components) && data.components.length && data.components[0].length) {
    const row = data.components[0].slice(0, 40).map(Number), max = Math.max(1e-12, ...row.map(Math.abs));
    const bars = row.map((v, i) => `<rect x="${40 + i * (680 / row.length)}" y="${120 - v / max * 90}" width="${Math.max(2, 650 / row.length)}" height="${Math.abs(v / max * 90)}" fill="${v < 0 ? "#fb923c" : "#38bdf8"}"/>`).join("");
    const ratios = Array.isArray(data.explained_variance_ratio) ? data.explained_variance_ratio.slice(0, 40).map(Number) : [];
    const variance = ratios.map((v, i) => `<rect x="${40 + i * (680 / Math.max(1, ratios.length))}" y="${220 - v * 180}" width="${Math.max(2, 650 / Math.max(1, ratios.length))}" height="${v * 180}" fill="#34d399"><title>Component ${i + 1}: ${(v * 100).toFixed(2)}%</title></rect>`).join("");
    output.push([ratios.length ? "Fitted component loadings and explained variance" : "Fitted component loadings", svg(`<line x1="35" y1="120" x2="725" y2="120" stroke="#64748b"/>${bars}<line x1="35" y1="220" x2="725" y2="220" stroke="#64748b"/>${variance}${ratios.length ? '<text x="40" y="145" fill="#cbd5e1" font-size="11">Explained variance ratio by component</text>' : ""}<text x="40" y="16" fill="#cbd5e1" font-size="11">Component 1 loadings</text>`, 250), ratios.length ? "Loadings show the first retained component and the fitted explained-variance ratio." : "The fitted estimator exposes components but does not expose explained-variance ratios."]);
  }

  if (finiteMatrix(data.q_table) && data.q_table.length && data.q_table[0].length) {
    const rows = data.q_table.slice(0, 20), cols = Math.min(20, rows[0].length), cellW = 30, cellH = 24;
    const vals = rows.flatMap((r) => r.slice(0, cols).map(Number)), max = Math.max(1e-12, ...vals.map(Math.abs));
    const marks = rows.flatMap((r, y) => r.slice(0, cols).map((v, x) => {
      const positive = Number(v) >= 0, alpha = Math.abs(Number(v)) / max;
      return `<rect x="${50 + x * cellW}" y="${25 + y * cellH}" width="${cellW - 1}" height="${cellH - 1}" fill="${positive ? `rgba(52,211,153,${0.15 + 0.8 * alpha})` : `rgba(251,146,60,${0.15 + 0.8 * alpha})`}"><title>State ${y}, action ${x}: ${Number(v).toPrecision(5)}</title></rect><text x="${50 + x * cellW + 2}" y="${42 + y * cellH}" fill="#f8fafc" font-size="8">${Number(v).toPrecision(2)}</text>`;
    })).join("");
    output.push(["Q-table heatmap", svg(marks, 35 + rows.length * cellH), "Retained state-action values only. Green indicates positive and orange negative values; no episodes were run for this view."]);
  }

  const hierarchy = buildAgglomerativeHierarchyChart(data);
  if (hierarchy) output.push([hierarchy.title, hierarchy.markup, hierarchy.description]);
  return output;
}

function renderGenericInspection(artifact, details) {
  const viewport = $("treeViewport");
  viewport.classList.add("generic-inspection");
  viewport.replaceChildren();
  const note = document.createElement("p");
  note.className = "empty-state";
  note.textContent = `Source: ${artifact.provenance || "fitted estimator"}. This view uses retained fitted attributes only; it does not fit or predict. Tree toolbar controls apply to hierarchical trees; each fitted chart has its own Expand and Export actions.`;
  viewport.append(note);
  const architecture = details.inspection?.ensemble_architecture;
  const architectureSvg = buildEnsembleSvg(architecture);
  if (architectureSvg) addSvgChart(viewport, `${architecture.estimator_class} fitted architecture`, architectureSvg,
    `${architecture.aggregation}. Showing retained fitted estimator components; this diagram does not imply component internals beyond the data listed in Model Details.`);
  const charts = inspectionCharts(details);
  for (const [title, markup, description] of charts) addSvgChart(viewport, title, markup, description);
  const inspection = details.inspection || {};
  const sharedFittedView = inspection.gaussian_process || inspection.theta || inspection.var_ || inspection.centroids_;
  if (sharedFittedView) {
    const summary = document.createElement("div");
    summary.className = "fitted-inspection-shared";
    summary.innerHTML = renderFittedInspectionHtml({ inspection: details });
    viewport.append(summary);
  }
  if (!architectureSvg && !charts.length && !sharedFittedView) {
    const unavailable = document.createElement("p");
    unavailable.className = "empty-state";
    unavailable.textContent = "No visualization can be built from the fitted attributes retained for this estimator. Review Model Details and Parameters for the available data.";
    viewport.append(unavailable);
  }
  if (details.truncated || (details.truncated_fields || []).length) {
    const warning = document.createElement("p"); warning.className = "status warn";
    warning.textContent = `Truncated for resource limits: ${(details.truncated_fields || []).join(", ") || "feature list"}.`;
    viewport.append(warning);
  }
}

function renderArtifact(artifact) {
  state.artifact = artifact;
  const details = artifact.inspection_summary;
  const algorithmName = artifact.algorithm_name || details?.algorithm_name || artifact.algorithm_id || details?.algorithm_id || algorithmId || "Fitted model";
  renderSummaryPanels(artifact, details || {});
  selectInspectorView("visual");
  if (artifact.inspection_summary && !artifact.tree) {
    $("pageTitle").textContent = `${algorithmName} · Fitted Model Inspector`;
    $("pageSubtitle").textContent = `${algorithmName} · ${artifact.provenance || "fitted estimator"}`;
    $("treeControl").classList.add("hidden");
    $("treeViewport").replaceChildren();
    renderGenericInspection(artifact, details);
    $("treeMeta").textContent = `repeat ${artifact.repeat} · fold ${artifact.fold} · fitted estimator attributes only`;
    $("inspectorTitle").textContent = "Available fitted details";
    $("inspectorHint").textContent = "No model fitting or prediction was performed for this view.";
    const download = document.createElement("button");
    download.type = "button";
    download.textContent = "Export JSON";
    download.addEventListener("click", () => {
      const url = URL.createObjectURL(new Blob([JSON.stringify(artifact, null, 2)], { type: "application/json" }));
      const link = document.createElement("a"); link.href = url; link.download = `${artifact.algorithm_id}-inspection.json`; link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
    $("nodeDetails").append(download);
    for (const id of ["zoomIn", "zoomOut", "fitTree", "exportSvg", "exportPng"]) $(id).disabled = true;
    updateTreeControls();
    for (const id of ["zoomIn", "zoomOut", "fitTree", "exportSvg", "exportPng"]) $(id).title = "Tree controls apply to hierarchical trees; fitted charts have their own Expand and Export actions.";
    $("importancePanel").classList.add("hidden");
    setStatus("Loaded a bounded summary from the fitted evaluation estimator.", "success");
    return;
  }
  const tree = artifact.tree;
  if (!tree || !Array.isArray(tree.nodes)) throw new Error("The saved visualization does not contain a readable fitted tree.");
  const viewport = $("treeViewport");
  viewport.classList.remove("generic-inspection");
  viewport.innerHTML = buildTreeSvg(tree, artifact);
  const svg = viewport.querySelector("svg");
  setupInteractions(svg, tree);
  const ensembleArchitecture = buildEnsembleSvg(details?.inspection?.ensemble_architecture);
  document.querySelector("#ensembleArchitectureChart")?.remove();
  if (ensembleArchitecture) {
    const chart = addSvgChart(document.querySelector(".tree-panel"), `${algorithmName} ensemble architecture`, ensembleArchitecture,
      "Fitted component structure from retained estimator metadata. Use the tree selector above to inspect individual fitted trees.");
    if (chart) chart.id = "ensembleArchitectureChart";
  }
  const treeSummary = tree.categorical
    ? ` · ${tree.total_node_count ?? tree.nodes.length} fitted nodes · ${tree.root_branch_count ?? childEntries(tree.nodes.find((node) => Number(node.id) === Number(tree.root)) || {}).length} root branches${tree.truncated ? " · some branches or nodes omitted by the display limit" : ""}`
    : "";
  $("treeMeta").textContent = `${artifact.tree_semantics || artifact.criterion} · repeat ${artifact.repeat} · fold ${artifact.fold}${hasMultipleTrees ? ` · estimator ${artifact.selected_tree_index}` : ""}${treeSummary}`;
  $("pageTitle").textContent = isForest ? "Forest Explorer" : hasMultipleTrees ? "Ensemble Tree Explorer" : "Decision Tree Explorer";
  $("pageSubtitle").textContent = `${algorithmName} · ${artifact.evaluation_method}`;
  renderImportance(artifact.feature_importances);
  $("exportSvg").onclick = () => {
    try {
      downloadSvg(svg, `${algorithmId}-tree-${artifact.selected_tree_index}.svg`);
      setStatus("SVG export downloaded.", "success");
    } catch (error) {
      setStatus(error.message, "error");
    }
  };
  $("exportPng").onclick = async () => {
    try {
      await downloadPng(svg, `${algorithmId}-tree-${artifact.selected_tree_index}.png`);
      setStatus("PNG export downloaded.", "success");
    } catch (error) {
      setStatus(error.message, "error");
    }
  };
  const countNote = hasMultipleTrees
    ? ` Showing ${artifact.visualizable_tree_count ?? artifact.tree_count} of ${artifact.estimator_count_total ?? artifact.tree_count} trained estimators${artifact.tree_count_truncated ? " (visualization cap reached)" : ""}.`
    : "";
  setStatus(`Showing the fitted tree from repeat ${artifact.repeat}, fold ${artifact.fold}.${countNote}`, "success");
}

async function loadArtifact() {
  if (!state.context) return;
  setStatus("Loading the saved fitted tree…");
  for (const id of ["zoomIn", "zoomOut", "fitTree", "exportSvg", "exportPng"]) $(id).disabled = true;
  try {
    const index = hasMultipleTrees ? state.treeIndex : null;
    const artifact = await requestJson(endpoint(state.context, index));
    state.treeCount = Number(artifact.tree_count) || 0;
    hasMultipleTrees = Boolean(artifact.tree && state.treeCount > 1);
    isForest = /forest|extra trees/i.test(artifact.algorithm_name || "") || ["random_forest_clf", "random_forest_reg", "extra_trees_clf", "extra_trees_reg"].includes(artifact.algorithm_id);
    renderArtifact(artifact);
    if (hasMultipleTrees) {
      const treeSelect = $("treeSelect");
      const oldValue = treeSelect.value;
      treeSelect.replaceChildren();
      for (let treeIndex = 0; treeIndex < artifact.tree_count; treeIndex += 1) {
        const option = document.createElement("option");
        option.value = String(treeIndex);
        option.textContent = `Tree ${treeIndex}`;
        treeSelect.append(option);
      }
      treeSelect.value = String(Math.min(Number(oldValue || state.treeIndex), artifact.tree_count - 1));
      treeSelect.disabled = artifact.tree_count < 2;
      state.treeIndex = Number(treeSelect.value || 0);
    }
  } catch (error) {
    $("treeViewport").innerHTML = "";
    $("treeViewport").append(Object.assign(document.createElement("p"), { className: "empty-state", textContent: error.message }));
    setStatus(error.message, "error");
  }
}

async function loadContexts() {
  if (!runId || !algorithmId) {
    setStatus("This page needs a benchmark run and algorithm. Open it from a successful benchmark result.", "error");
    return;
  }
  try {
    const data = await requestJson(`/api/visualizations/${encodeURIComponent(runId)}/${encodeURIComponent(algorithmId)}`);
    const contexts = Array.isArray(data.contexts) ? data.contexts : [];
    if (!contexts.length) throw new Error("No saved fitted model details are available for this benchmark. It may have expired; run the benchmark again.");
    const selector = $("contextSelect");
    state.contextCount = contexts.length;
    updateTreeControls();
    selector.replaceChildren();
    for (const context of contexts) {
      const option = document.createElement("option");
      option.value = `${context.repeat}:${context.fold}`;
      option.textContent = context.repeat ? `Repeat ${context.repeat} · Fold ${context.fold}` : `Fold ${context.fold}`;
      selector.append(option);
    }
    const requested = `${params.get("repeat") ?? ""}:${params.get("fold") ?? ""}`;
    if (contexts.some((context) => `${context.repeat}:${context.fold}` === requested)) selector.value = requested;
    selector.disabled = contexts.length < 2;
    state.context = contexts.find((context) => `${context.repeat}:${context.fold}` === selector.value) || contexts[0];
    selector.value = `${state.context.repeat}:${state.context.fold}`;
    selector.addEventListener("change", () => {
      const [repeat, fold] = selector.value.split(":").map(Number);
      state.context = { repeat, fold };
      state.treeIndex = 0;
      if (hasMultipleTrees) $("treeSelect").value = "0";
      loadArtifact();
    });
    if (hasMultipleTrees) {
      $("treeSelect").disabled = true;
      $("treeSelect").addEventListener("change", () => {
        state.treeIndex = Number($("treeSelect").value);
        loadArtifact();
      });
    }
    await loadArtifact();
  } catch (error) {
    setStatus(error.message, "error");
  }
}

loadContexts();
