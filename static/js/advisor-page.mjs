import { algorithms, getDataset } from "./api/benchmark-api.js";
import { analyzeDataset } from "./utils/dataset-advisor.mjs";
import { estimateBenchmarkWorkload } from "./utils/workload-estimate.mjs";
import { escapeHtml } from "./utils/formatters.js";

const $ = (id) => document.getElementById(id);
const choices = [];
let result;
let catalog;
let plan;
let datasetPreview;
const dismissed = new Set();
const safe = (value) => escapeHtml(String(value ?? ""));

function loadDatasetReferences() {
  const seen = new Set();
  const push = (paradigm, saved, slot = "training") => {
    if (!saved?.dataset_id || seen.has(`${paradigm}:${saved.dataset_id}`)) return;
    seen.add(`${paradigm}:${saved.dataset_id}`);
    choices.push({ paradigm, id: saved.dataset_id, filename: saved.filename || "Saved dataset", rows: saved.total_rows || null, slot });
  };
  try { push("supervised", { dataset_id: localStorage.getItem("mlBenchmarkDatasetId"), filename: JSON.parse(localStorage.getItem("mlBenchmarkDatasetState") || "{}").filename || "Supervised dataset" }); } catch { /* Ignore corrupt local state. */ }
  for (const paradigm of ["unsupervised", "semi_supervised", "self_supervised"]) {
    try { push(paradigm, JSON.parse(localStorage.getItem(`mlBenchmark:${paradigm}:dataset`) || "null")); } catch { /* Ignore corrupt local state. */ }
  }
  try { push("self_supervised", JSON.parse(localStorage.getItem("mlBenchmark:self_supervised:evaluationDataset") || "null"), "evaluation"); } catch { /* Ignore corrupt local state. */ }
  const select = $("datasetChoice");
  select.innerHTML = choices.length ? choices.map((item, index) => `<option value="${index}">${safe(item.filename)} · ${safe(item.paradigm.replaceAll("_", " "))}${item.slot === "evaluation" ? " · downstream evaluation" : ""}</option>`).join("") : '<option value="">No saved dataset references in this browser</option>';
}

function renderTargetOptions(preview) {
  const target = $("targetColumn");
  const previous = target.value;
  target.innerHTML = '<option value="">None selected</option>' + preview.columns.map((column) => `<option value="${safe(encodeURIComponent(column.name))}">${safe(column.name)} · ${safe(column.detected_type || column.dtype || "unknown")}</option>`).join("");
  target.value = Array.from(target.options).some((option) => option.value === previous) ? previous : "";
}

function renderAnalysis() {
  const summary = result.summary;
  const output = $("advisorOutput");
  output.classList.remove("hidden");
  output.innerHTML = `<article class="rounded-2xl border border-slate-800 bg-slate-900 p-5"><h2 class="text-lg font-bold">Dataset facts · ${safe(summary.taskName)}</h2><dl class="mt-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">${[["Rows", summary.rows], ["Columns", summary.columns], ["Numeric / categorical", `${summary.numericFeatures} / ${summary.categoricalFeatures}`], ["Missing values", summary.missingValues], ["Estimated transformed width", `about ${summary.transformedFeatureEstimate.toLocaleString()}`], ["Target", summary.target || "Not selected"], ["Target distinct values", summary.targetUniqueValues ?? "—"], ["Maximum stratified folds", summary.maximumStratifiedFolds ?? "Not applicable"]].map(([label, value]) => `<div class="rounded-xl bg-slate-950 p-3"><dt class="text-xs text-slate-500">${safe(label)}</dt><dd class="mt-1 font-semibold">${safe(value)}</dd></div>`).join("")}</dl>${summary.classDistribution.length ? `<p class="mt-3 text-sm text-slate-300">Target class distribution (top values): ${summary.classDistribution.map((item) => `${safe(item.value)}: ${safe(item.count)}`).join(" · ")}${summary.classDistributionTruncated ? " · truncated; exact class counts still inform feasibility when available" : ""}</p>` : ""}<p class="mt-3 text-xs text-slate-500">Duplicate-row count: ${safe(summary.duplicateRows)} ${summary.sampledNumericExploration ? ` Numeric chart data uses ${safe(datasetPreview.exploration_sample.rows_used || 0)} sampled rows; full summary fields remain exact.` : ""}</p>${summary.needsChoice ? '<p class="mt-3 rounded-lg border border-amber-500/40 p-3 text-sm text-amber-200">The numeric target is ambiguous. Choose Classification or Regression explicitly before applying recommendations.</p>' : ""}</article>
    <article class="rounded-2xl border border-slate-800 bg-slate-900 p-5"><h2 class="font-bold">Cleaning and evaluation recommendations</h2><div class="mt-3 space-y-2">${result.recommendations.filter((item) => !dismissed.has(item.id)).map((item) => `<div class="rounded-xl border border-slate-700 p-3"><div class="flex justify-between gap-3"><h3 class="font-semibold">${safe(item.title)}</h3><button data-dismiss="${safe(item.id)}" class="text-xs text-slate-400">Dismiss</button></div><p class="mt-1 text-xs text-sky-200">Evidence: ${safe(item.evidence)}</p><p class="mt-1 text-sm">Suggested action: ${safe(item.action)}</p><p class="mt-1 text-xs text-slate-400">${safe(item.reason)} ${safe(item.limitation)}</p></div>`).join("") || '<p class="text-sm text-slate-400">No rule-based cleaning warnings were found from available preview metadata.</p>'}</div><p class="mt-3 text-sm text-slate-300">Evaluation suggestion: ${safe(result.evaluation.method)}${result.evaluation.folds ? ` · ${safe(result.evaluation.folds)} folds` : ""} · ${safe(result.evaluation.metric)}</p><p class="mt-2 text-xs text-slate-400">Fold-local preprocessing suggestions: ${safe(JSON.stringify(result.preprocessing))}. These are proposals, not yet applied.</p></article>
    <article class="rounded-2xl border border-slate-800 bg-slate-900 p-5"><h2 class="font-bold">Diverse compatible candidates</h2><p class="mt-1 text-xs text-slate-400">Registry compatibility only; candidates are not accuracy or runtime rankings.</p><div class="mt-3 grid gap-3 md:grid-cols-2">${result.candidateAlgorithms.map((item) => `<label class="flex gap-3 rounded-xl border border-slate-700 p-3"><input type="checkbox" data-candidate="${safe(item.id)}" checked class="mt-1"><span><strong>${safe(item.name)}</strong><span class="ml-2 text-xs text-sky-300">${safe(item.category)}</span><span class="ml-2 text-xs text-emerald-300">${safe(item.cost)}</span><span class="mt-1 block text-sm text-slate-300">${safe(item.explanation)}</span><span class="mt-1 block text-xs text-slate-400">${safe(item.compatibility)}</span><span class="mt-1 block text-xs text-slate-500">${safe(item.limitation)}</span></span></label>`).join("") || '<p class="text-sm text-slate-400">Choose an objective and review available algorithms in its existing page.</p>'}</div><div class="mt-4 flex gap-2"><button id="previewChanges" class="rounded-xl bg-sky-500 px-4 py-2 font-semibold text-slate-950">Preview configuration changes</button><a href="/index.html?tool=cleaning" class="rounded-xl border border-slate-700 px-4 py-2">Open Data Cleaning</a></div></article>`;
  output.querySelectorAll("[data-dismiss]").forEach((button) => button.addEventListener("click", () => { dismissed.add(button.dataset.dismiss); renderAnalysis(); }));
  $("previewChanges").addEventListener("click", openPreview);
}

function candidateSelection() { return Array.from(document.querySelectorAll("[data-candidate]:checked"), (input) => input.dataset.candidate); }
function rolePatch(targetColumn, task) {
  const saved = JSON.parse(localStorage.getItem("mlBenchmarkDatasetState") || "{}");
  const roles = { ...(saved.roles || {}) };
  if (targetColumn) for (const [name, role] of Object.entries(roles)) if (role === "target_clf" || role === "target_reg") delete roles[name];
  if (targetColumn) roles[targetColumn] = task === "regression" ? "target_reg" : "target_clf";
  return roles;
}
function configurationPlan({ algorithmsOnly = false, preprocessingOnly = false, evaluationOnly = false, quickBenchmark = false } = {}) {
  const selectedDataset = choices[Number($("datasetChoice").value)];
  const targetColumn = decodeURIComponent($("targetColumn").value || "");
  const task = result.summary.task || $("objective").value;
  const config = { task };
  if (!preprocessingOnly && !evaluationOnly) config.algorithms = candidateSelection();
  if (!algorithmsOnly && !evaluationOnly) config.roles = rolePatch(targetColumn, task);
  if (!algorithmsOnly && !evaluationOnly) config.preprocessing = Object.fromEntries(Object.entries(result.preprocessing).filter(([key]) => key !== "metric_note" && key !== "objective_note" && key !== "scaling_note"));
  if (!algorithmsOnly && !preprocessingOnly && ["classification", "regression"].includes(task)) {
    config.evaluation_method = result.evaluation.method;
    config.n_splits = result.evaluation.folds || undefined;
    config.metric_recommendation = result.evaluation.metric;
  }
  return { dataset_id: selectedDataset.id, paradigm: selectedDataset.paradigm, task, slot: selectedDataset.slot, config, quick_benchmark: quickBenchmark };
}
function openPreview() {
  if (!result.summary.task) { $("status").textContent = "Choose an objective before previewing candidate configuration."; return; }
  plan = configurationPlan();
  const lines = [`Task: ${plan.task}`, `Selected candidates: ${plan.config.algorithms?.join(", ") || "unchanged"}`, `Target roles: ${JSON.stringify(plan.config.roles || "unchanged")}`, `Preprocessing patch: ${JSON.stringify(plan.config.preprocessing || "unchanged")}`, `Evaluation patch: ${plan.config.evaluation_method || "unchanged"} ${plan.config.n_splits || ""}`];
  if (plan.paradigm === "supervised" && plan.config.algorithms.length) {
    const selectedAlgorithms = catalog.algorithms.filter((item) => plan.config.algorithms.includes(item.id));
    const estimate = estimateBenchmarkWorkload({ algorithms: selectedAlgorithms, selected: plan.config.algorithms, rows: Number(datasetPreview.total_rows || datasetPreview.rows), numericFeatures: result.summary.numericFeatures, categoricalFeatures: result.summary.categoricalFeatures, evaluationMethod: plan.config.evaluation_method || "holdout", folds: plan.config.n_splits || 5, repeats: 1, preprocessing: plan.config.preprocessing || {}, includeDetails: true });
    if (estimate) lines.push(`Estimated estimator-fit units: ${estimate.fitUnits}; contributors: ${(estimate.contributors || []).slice(0, 3).map((item) => `${item.id}=${item.fitUnits}`).join(", ") || "not available"}`, `Estimated dense feature storage: ${estimate.memoryEstimateBytes ? (estimate.memoryEstimateBytes / 1048576).toFixed(1) + " MiB" : "not available"}; warnings: ${(estimate.warnings || []).join(" ") || "none from local estimator"}`);
  }
  $("changePreview").innerHTML = lines.map((line) => `<p class="rounded-lg bg-slate-950 p-2">${safe(line)}</p>`).join("");
  $("previewPanel").classList.remove("hidden");
  $("quickBenchmark").disabled = !["classification", "regression"].includes(plan.task) || plan.paradigm !== "supervised";
}
function applyPlan(mode, quick = false) {
  const base = configurationPlan({ algorithmsOnly: mode === "algorithms", preprocessingOnly: mode === "preprocessing", evaluationOnly: mode === "evaluation", quickBenchmark: quick });
  if (base.slot === "evaluation") { $("status").textContent = "This is a downstream evaluation dataset. Select the self-supervised pretraining dataset to apply algorithm and feature configuration."; return; }
  if (!base.config.algorithms?.length && !["preprocessing", "evaluation"].includes(mode)) { $("status").textContent = "Select at least one compatible candidate before applying algorithm recommendations."; return; }
  const target = decodeURIComponent($("targetColumn").value || "");
  const selected = choices[Number($("datasetChoice").value)];
  if (selected.paradigm === "supervised") base.config.roles = rolePatch(target, base.task);
  localStorage.setItem("mlBenchmark:advisor:pending", JSON.stringify(base));
  const url = selected.paradigm === "supervised" ? `/index.html?task=${encodeURIComponent(base.task)}&advisor=1` : `/index.html?paradigm=${encodeURIComponent(selected.paradigm)}&task_type=${encodeURIComponent(base.task)}&advisor=1`;
  location.assign(url);
}

loadDatasetReferences();
$("analyze").addEventListener("click", async () => {
  const selected = choices[Number($("datasetChoice").value)];
  if (!selected) { $("status").textContent = "No saved dataset reference is available. Upload a dataset in the existing workspace first."; return; }
  $("analyze").disabled = true; $("status").textContent = "Loading bounded dataset preview and runtime catalog…";
  try {
    [datasetPreview, catalog] = await Promise.all([getDataset(selected.id, selected.paradigm), algorithms()]);
    renderTargetOptions(datasetPreview);
    result = analyzeDataset(datasetPreview, catalog, { objective: $("objective").value, targetColumn: decodeURIComponent($("targetColumn").value || "") });
    $("status").textContent = `Analyzed ${datasetPreview.filename || selected.filename}; no upload, training, or prediction was performed.`;
    renderAnalysis();
  } catch (error) { $("status").textContent = error.message; }
  finally { $("analyze").disabled = false; }
});
$("objective").addEventListener("change", () => { if (datasetPreview) { result = analyzeDataset(datasetPreview, catalog, { objective: $("objective").value, targetColumn: decodeURIComponent($("targetColumn").value || "") }); renderAnalysis(); } });
$("targetColumn").addEventListener("change", () => { if (datasetPreview) { result = analyzeDataset(datasetPreview, catalog, { objective: $("objective").value, targetColumn: decodeURIComponent($("targetColumn").value || "") }); renderAnalysis(); } });
$("advisorOutput").addEventListener("click", (event) => { if (event.target.id === "previewChanges") return; });
document.querySelectorAll("[data-apply]").forEach((button) => button.addEventListener("click", () => applyPlan(button.dataset.apply)));
$("cancelPreview").addEventListener("click", () => $("previewPanel").classList.add("hidden"));
$("quickBenchmark").addEventListener("click", () => {
  const next = configurationPlan({ quickBenchmark: true });
  const selected = choices[Number($("datasetChoice").value)];
  if (!selected || selected.paradigm !== "supervised" || !["classification", "regression"].includes(next.task)) return;
  const algorithmsSelected = catalog.algorithms.filter((item) => next.config.algorithms.includes(item.id));
  const estimate = estimateBenchmarkWorkload({ algorithms: algorithmsSelected, selected: next.config.algorithms, rows: Number(datasetPreview.total_rows || datasetPreview.rows), numericFeatures: result.summary.numericFeatures, categoricalFeatures: result.summary.categoricalFeatures, evaluationMethod: next.config.evaluation_method || "holdout", folds: next.config.n_splits || 5, repeats: 1, preprocessing: next.config.preprocessing || {}, includeDetails: true });
  const soft = Number(catalog.workload_limits?.soft_fit_units || 5000); const hard = Number(catalog.workload_limits?.hard_fit_units || 15000);
  if (!estimate || estimate.fitUnits > hard) { $("status").textContent = `Quick Benchmark estimate ${estimate?.fitUnits ?? "unavailable"} exceeds the hard limit ${hard}; choose fewer candidates or simpler evaluation.`; return; }
  const more = Math.max(0, Math.round((estimate.fitUnits - soft) / soft * 100));
  if (!window.confirm(`Quick Benchmark review\n\nAlgorithms: ${next.config.algorithms.join(", ")}\nEstimated fit units: ${estimate.fitUnits}\nSoft / hard limits: ${soft} / ${hard}\nAbove recommended limit: ${more}%\nEvaluation: ${next.config.evaluation_method || "holdout"} · ${next.config.n_splits || 1} folds\nContributors: ${(estimate.contributors || []).slice(0, 3).map((item) => `${item.id} ${item.fitUnits}`).join(", ")}\nWarnings: ${(estimate.warnings || []).join(" ") || "none reported"}\n\nNo model has been trained yet. Continue to the existing benchmark, review settings, then explicitly run?`)) return;
  applyPlan("all", true);
});
