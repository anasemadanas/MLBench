import {
  predictionCsv,
  printReport,
  renderBenchmarkReport,
  renderForestVisualization,
} from "./benchmark-report-renderer.mjs";
import { buildTreeSvg } from "./tree-visualization-renderer.js";

const $ = (id) => document.getElementById(id);
const reportId = new URLSearchParams(location.search).get("report_id");
let bundle = null;
let visualizations = {};

function setStatus(message, tone = "") {
  const status = $("reportStatus");
  status.textContent = message;
  status.className = `report-status${tone ? ` ${tone}` : ""}`;
}

async function requestJson(url) {
  const response = await fetch(url);
  let payload = {};
  try {
    payload = await response.json();
  } catch {
    payload = {};
  }
  if (!response.ok) {
    throw new Error(payload.error || `Unable to load report data (${response.status}).`);
  }
  return payload;
}

function reportModels() {
  const result = bundle?.report?.result || {};
  const models = Array.isArray(result.models) ? result.models : result.results;
  return Array.isArray(models) ? models : [];
}

function algorithmId(model, index) {
  return String(model.algorithm || model.algorithm_id || model.id || `algorithm-${index + 1}`);
}

function treeEndpoint(id, context, treeIndex) {
  const query = new URLSearchParams({
    repeat: String(context.repeat ?? 0),
    fold: String(context.fold),
    tree_index: String(treeIndex),
  });
  return `/api/visualizations/${encodeURIComponent(bundle.report.result.run_id)}/${encodeURIComponent(id)}?${query}`;
}

async function fetchTree(id, context, treeIndex) {
  return requestJson(treeEndpoint(id, context, treeIndex));
}

async function loadVisualizationData() {
  const contextsByAlgorithm = bundle.visualization_contexts || {};
  const models = reportModels();
  const runId = bundle.report?.result?.run_id;
  for (let index = 0; index < models.length; index += 1) {
    const model = models[index];
    const id = algorithmId(model, index);
    if (model.status !== "success" || !runId || !id.startsWith("decision_tree_") && !id.startsWith("random_forest_")) continue;
    const contexts = Array.isArray(contextsByAlgorithm[id]) ? contextsByAlgorithm[id] : [];
    visualizations[id] = { contexts };
    if (!contexts.length) continue;

    if (id.startsWith("decision_tree_")) {
      const artifacts = [];
      for (const context of contexts) {
        try {
          const artifact = await fetchTree(id, context, 0);
          artifacts.push({ context, artifact });
        } catch (error) {
          artifacts.push({ context, error: error.message });
        }
      }
      visualizations[id].artifacts = artifacts;
    } else {
      const context = contexts[0];
      try {
        visualizations[id].current = { context, artifact: await fetchTree(id, context, 0) };
      } catch (error) {
        visualizations[id].current = { context, error: error.message };
      }
    }
  }
}

function render() {
  $("reportContent").innerHTML = renderBenchmarkReport(bundle, visualizations, buildTreeSvg);
  document.title = `Benchmark Report - ${bundle.report?.metadata?.dataset_name || "ML Benchmark Studio"}`;
}

async function changeForestSelection(event) {
  const contextSelect = event.target.closest("[data-forest-context]");
  const indexSelect = event.target.closest("[data-forest-index]");
  if (!contextSelect && !indexSelect) return;
  const id = (contextSelect || indexSelect).dataset.forestContext || (contextSelect || indexSelect).dataset.forestIndex;
  const visualization = visualizations[id];
  if (!visualization) return;

  const selectedContext = contextSelect
    ? contextSelect.value.split(":").map(Number)
    : [Number(visualization.current?.context?.repeat ?? 0), Number(visualization.current?.context?.fold)];
  const context = visualization.contexts.find((item) =>
    Number(item.repeat ?? 0) === selectedContext[0] && Number(item.fold) === selectedContext[1]
  );
  if (!context) return;
  const treeIndex = indexSelect ? Number(indexSelect.value) : 0;
  setStatus("Loading the selected fitted forest tree...");
  try {
    const artifact = await fetchTree(id, context, treeIndex);
    visualization.current = { context, artifact };
    render();
    setStatus(`Showing tree ${artifact.selected_tree_index} from repeat ${context.repeat}, fold ${context.fold}.`, "success");
  } catch (error) {
    visualization.current = { context, error: error.message };
    render();
    setStatus(error.message, "error");
  }
}

function downloadPredictions(event) {
  const button = event.target.closest("[data-prediction-download]");
  if (!button) return;
  const id = button.dataset.predictionDownload;
  const model = reportModels().find((item, index) => algorithmId(item, index) === id);
  if (!model) {
    setStatus("Prediction data is unavailable for this algorithm.", "error");
    return;
  }
  const blob = new Blob([predictionCsv(model)], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `${id}-predictions.csv`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}

async function loadReport() {
  if (!reportId) {
    setStatus("This page needs a report identifier. Generate it from the benchmark results page.", "error");
    $("reportContent").textContent = "No report identifier was provided.";
    return;
  }
  setStatus("Loading the selected benchmark results...");
  try {
    bundle = await requestJson(`/api/reports/${encodeURIComponent(reportId)}`);
    await loadVisualizationData();
    render();
    setStatus("Report preview is ready. Choose Save as PDF from the Download PDF print dialog.", "success");
  } catch (error) {
    $("reportContent").textContent = error.message;
    setStatus(error.message, "error");
  }
}

$("downloadPdf").addEventListener("click", () => {
  setStatus("In the print dialog, choose Save as PDF.");
  try {
    printReport(window);
  } catch (error) {
    setStatus(error.message, "error");
  }
});
$("printReport").addEventListener("click", () => {
  try {
    printReport(window);
  } catch (error) {
    setStatus(error.message, "error");
  }
});
$("reportContent").addEventListener("change", (event) => {
  changeForestSelection(event);
});
$("reportContent").addEventListener("click", downloadPredictions);

loadReport();
