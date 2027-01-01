import {
  predictionCsv,
  printReport,
  renderBenchmarkReport,
  renderForestVisualization,
} from "./benchmark-report-renderer.mjs";
import { buildTreeSvg, downloadPng, downloadSvg } from "./tree-visualization-renderer.js";

const $ = (id) => document.getElementById(id);
const reportId = new URLSearchParams(location.search).get("report_id");
let bundle = null;
let visualizations = {};
let treeObserver = null;
const treeRequests = new Map();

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
    throw new Error(`GET ${url} failed with HTTP ${response.status}${response.statusText ? ` ${response.statusText}` : ""}.${typeof payload.error === "string" && payload.error.trim() ? ` ${payload.error.trim()}` : ""}`);
  }
  return payload;
}

function reportModels() {
  const result = bundle?.report?.result || {};
  const models = Array.isArray(result.models) ? result.models : result.results;
  return Array.isArray(models) ? models : [];
}

function algorithmId(model, index) {
  return String(model.configuration_instance_id || model.algorithm || model.algorithm_id || model.id || `algorithm-${index + 1}`);
}

function registryAlgorithmId(model, index) {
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

function fetchTree(id, context, treeIndex) {
  const url = treeEndpoint(id, context, treeIndex);
  if (treeRequests.has(url)) return treeRequests.get(url);
  const pending = requestJson(url).finally(() => treeRequests.delete(url));
  treeRequests.set(url, pending);
  return pending;
}

async function loadVisualizationData() {
  const contextsByAlgorithm = bundle.visualization_contexts || {};
  const models = reportModels();
  const runId = bundle.report?.result?.run_id;
  for (let index = 0; index < models.length; index += 1) {
    const model = models[index];
    const id = algorithmId(model, index);
    const registryId = registryAlgorithmId(model, index);
    if (model.status !== "success" || !runId || !registryId.startsWith("decision_tree_") && !registryId.startsWith("random_forest_")) continue;
    const contexts = Array.isArray(contextsByAlgorithm[id]) ? contextsByAlgorithm[id] : [];
    visualizations[id] = { contexts };
  }
}

function render() {
  $("reportContent").innerHTML = renderBenchmarkReport(bundle, visualizations, buildTreeSvg);
  document.title = `Benchmark Report - ${bundle.report?.metadata?.dataset_name || "ML Benchmark Studio"}`;
  observeTreeSections();
}

async function loadVisualization(id, context, treeIndex = 0) {
  const visualization = visualizations[id];
  if (!visualization || !context) return;
  const sequence = (visualization.requestSequence || 0) + 1;
  visualization.requestSequence = sequence;
  visualization.loading = true;
  visualization.current = { context, loading: true };
  render();
  try {
    const artifact = await fetchTree(id, context, treeIndex);
    if (visualization.requestSequence !== sequence) return;
    visualization.current = { context, artifact };
    visualization.loading = false;
    render();
  } catch (error) {
    if (visualization.requestSequence !== sequence) return;
    visualization.current = { context, error: error.message };
    visualization.loading = false;
    render();
  }
}

function observeTreeSections() {
  if (treeObserver) treeObserver.disconnect();
  const sections = $("reportContent").querySelectorAll("[data-tree-algorithm]");
  if (!sections.length) return;
  const start = (section) => {
    const id = section.dataset.treeAlgorithm;
    const visualization = visualizations[id];
    if (visualization?.contexts?.length && !visualization.current && !visualization.loading) {
      loadVisualization(id, visualization.contexts[0], 0);
    }
  };
  if (typeof IntersectionObserver !== "function") {
    sections.forEach(start);
    return;
  }
  treeObserver = new IntersectionObserver((entries, observer) => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      observer.unobserve(entry.target);
      start(entry.target);
    }
  }, { rootMargin: "250px" });
  sections.forEach((section) => treeObserver.observe(section));
}

async function preparePrintableTreeVisualizations() {
  for (let index = 0; index < reportModels().length; index += 1) {
    const model = reportModels()[index];
    const id = algorithmId(model, index);
    const visualization = visualizations[id];
    if (!visualization?.contexts?.length) continue;
    if (id.startsWith("decision_tree_")) {
      visualization.printAll = true;
      const artifacts = [];
      for (const context of visualization.contexts) {
        const cached = visualization.artifacts?.find((item) =>
          Number(item.context?.repeat ?? 0) === Number(context.repeat ?? 0) && Number(item.context?.fold) === Number(context.fold)
        );
        const current = visualization.current?.artifact &&
          Number(visualization.current.context?.repeat ?? 0) === Number(context.repeat ?? 0) &&
          Number(visualization.current.context?.fold) === Number(context.fold)
          ? visualization.current : null;
        if (cached || current) artifacts.push(cached || current);
        else {
          try {
            artifacts.push({ context, artifact: await fetchTree(id, context, 0) });
          } catch (error) {
            artifacts.push({ context, error: error.message });
          }
        }
      }
      visualization.artifacts = artifacts;
      visualization.current = artifacts.find((item) => item.artifact) || null;
    } else if (id.startsWith("random_forest_") && !visualization.current?.artifact) {
      try {
        const context = visualization.contexts[0];
        visualization.current = { context, artifact: await fetchTree(id, context, 0) };
      } catch (error) {
        visualization.current = { context: visualization.contexts[0], error: error.message };
      }
    }
  }
  render();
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
  await loadVisualization(id, context, treeIndex);
  if (visualization.current?.artifact) {
    setStatus(`Showing tree ${visualization.current.artifact.selected_tree_index} from repeat ${context.repeat}, fold ${context.fold}.`, "success");
  } else if (visualization.current?.error) setStatus(visualization.current.error, "error");
}

async function changeDecisionTreeSelection(event) {
  const selector = event.target.closest("[data-tree-context]");
  if (!selector) return false;
  const id = selector.dataset.treeContext;
  const [repeat, fold] = selector.value.split(":").map(Number);
  const context = visualizations[id]?.contexts?.find((item) =>
    Number(item.repeat ?? 0) === repeat && Number(item.fold) === fold
  );
  if (context) {
    setStatus("Loading the selected fitted decision tree...");
    await loadVisualization(id, context, 0);
    const outcome = visualizations[id]?.current;
    setStatus(outcome?.error || `Showing fitted tree for repeat ${repeat}, fold ${fold}.`, outcome?.error ? "error" : "success");
  }
  return true;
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

$("downloadPdf").addEventListener("click", async () => {
  setStatus("In the print dialog, choose Save as PDF.");
  try {
    await preparePrintableTreeVisualizations();
    printReport(window);
  } catch (error) {
    setStatus(error.message, "error");
  }
});
$("printReport").addEventListener("click", async () => {
  try {
    await preparePrintableTreeVisualizations();
    printReport(window);
  } catch (error) {
    setStatus(error.message, "error");
  }
});
$("reportContent").addEventListener("change", (event) => {
  if (event.target.closest("[data-tree-context]")) {
    changeDecisionTreeSelection(event);
  } else {
    changeForestSelection(event);
  }
});
$("reportContent").addEventListener("click", downloadPredictions);
$("reportContent").addEventListener("click", async (event) => {
  const button = event.target.closest("[data-chart-export]");
  if (!button) return;
  const chart = button.closest(".chart-export")?.querySelector("svg");
  if (!chart) return;
  const title = (chart.getAttribute("aria-label") || "benchmark-chart")
    .toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 64) || "benchmark-chart";
  try {
    const filename = title + (button.dataset.chartExport === "png" ? ".png" : ".svg");
    if (button.dataset.chartExport === "png") await downloadPng(chart, filename);
    else downloadSvg(chart, filename);
    setStatus(button.dataset.chartExport.toUpperCase() + " chart downloaded locally.", "success");
  } catch (error) {
    setStatus(error.message || "Chart export failed.", "error");
  }
});

loadReport();
