import { buildTreeSvg, calculateTreeLayout, downloadPng, downloadSvg } from "./tree-visualization-renderer.js";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const runId = params.get("run_id");
const algorithmId = params.get("algorithm_id");
const isForest = algorithmId?.startsWith("random_forest_") === true;
const state = { context: null, treeIndex: 0, artifact: null, layout: null, viewBox: null, baseViewBox: null };

function setStatus(message, tone = "") {
  const status = $("runStatus");
  status.textContent = message;
  status.className = `status${tone ? ` ${tone}` : ""}`;
}

async function requestJson(url) {
  const response = await fetch(url);
  let payload = {};
  try { payload = await response.json(); } catch { /* An empty server response is shown as a request error. */ }
  if (!response.ok) throw new Error(payload.error || `Unable to load visualization (${response.status}).`);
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
  panel.classList.toggle("hidden", !isForest);
  if (!isForest) return;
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
    addDetail("Condition", `${node.feature} ≤ ${node.threshold}`);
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

function renderArtifact(artifact) {
  state.artifact = artifact;
  const tree = artifact.tree;
  if (!tree || !Array.isArray(tree.nodes)) throw new Error("The saved visualization does not contain a readable fitted tree.");
  const viewport = $("treeViewport");
  viewport.innerHTML = buildTreeSvg(tree, artifact);
  const svg = viewport.querySelector("svg");
  setupInteractions(svg, tree);
  $("treeMeta").textContent = `${artifact.task} · ${artifact.criterion} · repeat ${artifact.repeat} · fold ${artifact.fold}${isForest ? ` · tree ${artifact.selected_tree_index}` : ""}`;
  $("pageTitle").textContent = isForest ? "Random Forest Explorer" : "Decision Tree Explorer";
  $("pageSubtitle").textContent = `${artifact.algorithm_id} · ${artifact.evaluation_method}`;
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
  setStatus(`Showing the fitted tree from repeat ${artifact.repeat}, fold ${artifact.fold}.`, "success");
}

async function loadArtifact() {
  if (!state.context) return;
  setStatus("Loading the saved fitted tree…");
  for (const id of ["zoomIn", "zoomOut", "fitTree", "exportSvg", "exportPng"]) $(id).disabled = true;
  try {
    const index = isForest ? state.treeIndex : null;
    const artifact = await requestJson(endpoint(state.context, index));
    renderArtifact(artifact);
    if (isForest) {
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
  $("treeControl").classList.toggle("hidden", !isForest);
  try {
    const data = await requestJson(`/api/visualizations/${encodeURIComponent(runId)}/${encodeURIComponent(algorithmId)}`);
    const contexts = Array.isArray(data.contexts) ? data.contexts : [];
    if (!contexts.length) throw new Error("No saved fitted tree is available for this benchmark. It may have expired; run the benchmark again.");
    const selector = $("contextSelect");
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
      if (isForest) $("treeSelect").value = "0";
      loadArtifact();
    });
    if (isForest) {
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
