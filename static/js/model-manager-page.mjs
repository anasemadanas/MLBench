import { estimateBenchmarkWorkload } from "./utils/workload-estimate.mjs";
import { derivePredictionRows, mountDataTable } from "./data-table.mjs";
import { configurationDigest } from "./utils/workload-confirmation.mjs";
import { csrfFetch } from "./auth-client.mjs";
import { submitBackgroundJob } from "./api/benchmark-api.js";
import { renderExplanation } from "./utils/explainability-view.mjs";
import { buildTreeSvg } from "./tree-visualization-renderer.js";
import { renderFittedInspectionHtml } from "./utils/fitted-inspection-renderer.mjs";

const $ = (selector) => document.querySelector(selector);
const status = $("#status");
let catalog = [];
let limits = {};
let models = [];
let currentModel = null;
let draft = null;
let busy = false;
let serverWorkloadEstimate = null;
let explanationByAlgorithm = new Map();
const explanationCache = new Map();

function say(message, tone = "") {
  status.textContent = message;
  status.className = `status${tone ? ` ${tone}` : ""}`;
}

async function api(url, options = {}) {
  const method = String(options.method || "GET").toUpperCase();
  const response = await csrfFetch(url, options);
  let payload;
  try { payload = await response.json(); } catch { payload = {}; }
  if (!response.ok) {
    const error = new Error(`${method} ${url} failed with HTTP ${response.status}${response.statusText ? ` ${response.statusText}` : ""}.${typeof payload.error === "string" && payload.error.trim() ? ` ${payload.error.trim()}` : ""}`);
    error.payload = payload;
    error.status = response.status;
    error.method = method;
    error.url = url;
    throw error;
  }
  return payload;
}

function node(tag, value = "", className = "") {
  const item = document.createElement(tag);
  if (value !== undefined && value !== null) item.textContent = String(value);
  if (className) item.className = className;
  return item;
}

function downloadText(filename, content, type = "application/json") {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const anchor = node("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function readDraft() {
  try {
    const parsed = JSON.parse(sessionStorage.getItem("mlbench.model-manager.draft.v1") || "null");
    if (parsed && typeof parsed.dataset_id === "string" && parsed.config && parsed.config.learning_paradigm === "supervised") return parsed;
  } catch { /* Invalid browser state is not used for training. */ }
  return null;
}

function capabilityRows() {
  const filter = $("#capability-filter").value;
  const body = $("#capability-list");
  body.replaceChildren();
  const visible = catalog.filter((item) => filter === "all" || item.learning_paradigm === filter);
  for (const item of visible) {
    const row = node("tr");
    const fields = [
      `${item.algorithm_name} (${item.algorithm_id})`, `${item.learning_paradigm} / ${item.task || "—"}`,
      item.model_export_supported ? "Supported" : "No", item.prediction_supported ? "Supported" : "No",
      item.probability_supported ? "Supported" : "No", item.transformation_supported ? "Supported" : "No",
      item.anomaly_scoring_method ? "Native method" : "No",
      (explanationByAlgorithm.get(item.algorithm_id)?.methods || []).join("; ") || (explanationByAlgorithm.get(item.algorithm_id)?.limitations || ["Unavailable"]).join(" "),
      item.limitations || "—",
    ];
    fields.splice(7, 0, item.inspection_capabilities?.benchmark_inspection ? "Fitted estimator summary" : item.inspection_capabilities?.result_inspection ? "Retained benchmark data" : "Unavailable");
    for (let i = 0; i < fields.length; i += 1) {
      const cell = node("td", fields[i], i > 1 && i < 7 ? (fields[i] === "Supported" || fields[i] === "Native method" ? "success-pill" : "unsupported") : "");
      row.append(cell);
    }
    body.append(row);
  }
  $("#capability-summary").textContent = `${visible.length} of ${catalog.length} discovered algorithms. Product export and prediction support is explicitly limited to supported built-in supervised estimators.`;
}

function initCapabilities() {
  const paradigms = [...new Set(catalog.map((item) => item.learning_paradigm).filter(Boolean))].sort();
  for (const paradigm of paradigms) $("#capability-filter").append(new Option(paradigm.replaceAll("_", " "), paradigm));
  capabilityRows();
  const select = $("#train-algorithm");
  select.replaceChildren();
  const selected = new Set(draft?.benchmark_successful_algorithms || []);
  const available = catalog.filter((item) => item.model_export_supported && selected.has(item.algorithm_id));
  for (const item of available) select.append(new Option(`${item.algorithm_name} · ${item.algorithm_id}`, item.algorithm_id));
  $("#train-button").disabled = !draft || available.length === 0;
  if (!draft) $("#training-context").textContent = "No reviewed benchmark context is available. Open Model Manager from a completed supervised benchmark to train a final model.";
  else if (!available.length) $("#training-context").textContent = "The reviewed selection has no compatible built-in supervised model. Select a supported classification or regression algorithm on the benchmark page.";
  else $("#training-context").textContent = `Training data: ${draft.dataset_name || "Uploaded dataset"}. The benchmark result is retained only as labeled evidence; final-model training metrics will not replace it.`;
  updateWorkloadPreview();
}

function selectedTrainingConfig() {
  const id = $("#train-algorithm").value;
  if (!draft || !id) return null;
  const original = structuredClone(draft.config);
  original.algorithms = [id];
  original.algorithm_params = { [id]: original.algorithm_params?.[id] || {} };
  if (original.optimization) {
    original.optimization.parameter_spaces = { [id]: original.optimization.parameter_spaces?.[id] || {} };
    if (!Object.keys(original.optimization.parameter_spaces[id]).length) original.optimization = null;
  }
  original.workload_confirmation = undefined;
  delete original.workload_confirmation;
  return original;
}

function workloadEstimate(config) {
  const id = config.algorithms[0];
  const totalRows = Number(draft?.dataset_rows || 100);
  const rowSetting = config.max_rows;
  const selectedRows = rowSetting === "All rows" || rowSetting === "All" || rowSetting == null
    ? totalRows
    : rowSetting === "Custom" ? Math.min(totalRows, Number(config.custom_max_rows || totalRows)) : Math.min(totalRows, Number(rowSetting) || totalRows);
  const roles = config.roles || {};
  const numericFeatures = Object.values(roles).filter((role) => role === "num").length;
  const categoricalFeatures = Object.values(roles).filter((role) => role === "cat").length;
  return estimateBenchmarkWorkload({
    algorithms: catalog,
    selected: [id],
    algorithmParams: config.algorithm_params || {},
    evaluationMethod: "holdout",
    folds: Number(config.n_splits || 5),
    repeats: Number(config.repeats || 1),
    rows: selectedRows,
    targetClassCount: Number(draft?.target_class_count || 1),
    optimization: config.optimization || null,
    featureSelection: config.feature_selection || {},
    preprocessing: config.preprocessing || {},
    numericFeatures,
    categoricalFeatures,
    softFitLimit: limits.soft_fit_units || 5000,
    hardFitLimit: limits.hard_fit_units || 15000,
    gaussianProcessWorkLimit: limits.gaussian_process_work || 2_000_000_000,
    gaussianProcessKernelBytesLimit: limits.gaussian_process_kernel_bytes || 256 * 1024 * 1024,
    highCostWarningFitUnits: limits.high_cost_warning_fit_units || 500,
    includeDetails: true,
  });
}

function updateWorkloadPreview() {
  const config = selectedTrainingConfig();
  if (!config) { $("#workload-preview").textContent = "Select a supervised algorithm from the reviewed benchmark configuration."; return; }
  const estimate = workloadEstimate(config);
  if (!estimate) { $("#workload-preview").textContent = "A bounded workload estimate is not available for this configuration; training will remain blocked."; return; }
  const parts = [`Estimated estimator-fit units: ${estimate.fitUnits.toLocaleString()}`, `recommended limit ${Number(limits.soft_fit_units || 5000).toLocaleString()}`, `hard limit ${Number(limits.hard_fit_units || 15000).toLocaleString()}`];
  if (estimate.contributors?.length) parts.push(`largest contributor: ${estimate.contributors[0].id} (${estimate.contributors[0].fitUnits.toLocaleString()})`);
  if (estimate.searchCandidateCount) parts.push(`${estimate.searchCandidateCount} search candidates × ${config.optimization.cv} internal folds`);
  if (estimate.warnings?.length) parts.push(...estimate.warnings);
  if (estimate.overHardLimit || estimate.exceedsLimit) parts.push("This configuration is above a hard computational guard and cannot run.");
  $("#workload-preview").textContent = parts.join(" · ");
}

function renderModels() {
  const query = $("#model-search").value.trim().toLowerCase();
  const visible = models.filter((model) => `${model.name} ${model.algorithm_name} ${model.algorithm_id} ${model.dataset?.name}`.toLowerCase().includes(query));
  $("#model-count").textContent = `${visible.length} visible · ${models.length} retained · process memory and TTL bounded`;
  const list = $("#model-list");
  list.replaceChildren();
  if (!visible.length) { list.append(node("p", models.length ? "No retained model matches this search." : "No final models have been retained in this browser session.", "muted")); return; }
  for (const model of visible) {
    const row = node("div", undefined, "model-row");
    const summary = node("div");
    summary.append(node("strong", model.name));
    summary.append(node("span", `${model.algorithm_name} · ${model.task} · ${model.dataset?.name || "dataset"} · ${(Number(model.artifact_size_bytes || 0) / 1024).toFixed(1)} KiB`, "muted"));
    summary.append(node("span", `Expires ${model.expires_at || "at configured TTL"}`, "muted"));
    const actions = node("div", undefined, "actions");
    const view = node("button", "Details / predict", "button");
    view.type = "button";
    view.addEventListener("click", () => openModel(model.model_id));
    const inspect = node("button", "Inspect fitted model", "button");
    inspect.type = "button";
    inspect.addEventListener("click", () => openModelInspection(model.model_id));
    actions.append(view, inspect);
    if (explanationByAlgorithm.get(model.algorithm_id)?.supported) {
      const explain = node("button", "Explain model", "button primary"); explain.type = "button";
      explain.addEventListener("click", () => openExplanation(model)); actions.append(explain);
    }
    row.append(summary, actions);
    list.append(row);
  }
}

function metadataForExport(model) {
  const copy = structuredClone(model);
  return copy;
}

function renderDetail(model) {
  currentModel = model;
  $("inspect-neighbors").hidden = !["KNeighborsClassifier", "KNeighborsRegressor"].includes(model.implementation_provenance?.class);
  $("#model-detail").hidden = false;
  $("#detail-title").textContent = model.name;
  $("#detail-subtitle").textContent = `${model.algorithm_name} · ${model.task} · ${model.model_id}`;
  $("#model-metadata").textContent = JSON.stringify(metadataForExport(model), null, 2);
  const methods = explanationByAlgorithm.get(model.algorithm_id)?.methods || [];
  const explainButton = $("#explain-model");
  explainButton.disabled = !methods.length;
  explainButton.title = methods.length ? methods.join(" · ") : (explanationByAlgorithm.get(model.algorithm_id)?.limitations || ["No supported retained-model explanation method."]).join(" ");
  $("#explanation-workspace").hidden = true;
  $("#explanation-class-field").hidden = model.task !== "classification";
  const classSelect = $("#explanation-class"); classSelect.replaceChildren();
  for (const label of model.target?.class_labels || []) classSelect.append(new Option(String(label), String(label)));
  $("#explanation-sample").max = String(Math.max(0, Number(model.dataset?.rows || 1) - 1));
  $("#explanation-features").max = String(Math.max(1, Math.min(100, model.features?.length || 1)));
  const hasShap = methods.some((method) => method.startsWith("SHAP"));
  const hasLime = methods.some((method) => method.startsWith("LIME"));
  $("#explanation-method").replaceChildren(new Option("SHAP", "shap"), new Option("LIME", "lime"));
  $("#explanation-method").querySelector('[value="shap"]').disabled = !hasShap;
  $("#explanation-method").querySelector('[value="lime"]').disabled = !hasLime;
  $("#explanation-method").value = hasShap ? "shap" : "lime";
  const shapOption = (text) => methods.some((method) => method.toLowerCase().includes(text));
  $("#explanation-shap-method").querySelector('[value="tree"]').disabled = !shapOption("treeexplainer");
  $("#explanation-shap-method").querySelector('[value="linear"]').disabled = !shapOption("linearexplainer");
  $("#explanation-shap-method").querySelector('[value="model_agnostic"]').disabled = !shapOption("model-agnostic");
  $("#explanation-shap-method").value = "auto";
  $("#shap-method-field").hidden = !hasShap;
  $("#explanation-result").replaceChildren();
  const form = $("#single-inputs");
  form.replaceChildren();
  for (const feature of model.features || []) {
    const label = node("label", undefined);
    label.append(node("span", `${feature.name} · ${feature.type}${feature.input_type === "number" && feature.type === "categorical" ? " (numeric category)" : ""}`));
    const input = feature.input_type === "boolean" ? node("select") : node("input");
    input.name = feature.name;
    input.dataset.kind = feature.type;
    input.dataset.inputType = feature.input_type || feature.type;
    if (feature.input_type === "boolean") {
      input.append(new Option("Missing", ""), new Option("True", "true"), new Option("False", "false"));
    } else {
      input.type = feature.input_type === "number" || feature.type === "numeric" ? "number" : "text";
      if (input.type === "number") input.step = "any";
      input.autocomplete = "off";
    }
    label.append(input);
    form.append(label);
  }
  $("#prediction-output").hidden = true;
}

function openExplanation(model) {
  if (!model || !explanationByAlgorithm.get(model.algorithm_id)?.supported) {
    say((explanationByAlgorithm.get(model?.algorithm_id)?.limitations || ["No supported retained-model explanation method."]).join(" "), "error");
    return;
  }
  renderDetail(model);
  $("#explanation-workspace").hidden = false;
  resetExplanation();
  $("#model-detail").scrollIntoView({ behavior: "smooth", block: "start" });
}

function explanationConfig() {
  const config = {
    method: $("#explanation-method").value,
    shap_method: $("#explanation-shap-method").value,
    sample_index: Number($("#explanation-sample").value),
    background_size: Number($("#explanation-background").value),
    explained_count: Number($("#explanation-count").value),
    evaluation_budget: Number($("#explanation-budget").value),
    perturbations: Number($("#explanation-perturbations").value),
    max_features: Number($("#explanation-features").value),
    random_seed: Number($("#explanation-seed").value),
  };
  if (currentModel?.task === "classification" && $("#explanation-class").value !== "") config.class_label = $("#explanation-class").value;
  return config;
}

function resetExplanation() {
  const methods = explanationByAlgorithm.get(currentModel?.algorithm_id)?.methods || [];
  $("#explanation-method").value = methods.some((method) => method.startsWith("SHAP")) ? "shap" : "lime";
  $("#explanation-shap-method").value = "auto";
  $("#explanation-sample").value = "0";
  $("#explanation-background").value = "20";
  $("#explanation-count").value = "2";
  $("#explanation-budget").value = "256";
  $("#explanation-perturbations").value = "500";
  $("#explanation-features").value = String(Math.min(20, currentModel?.features?.length || 20));
  $("#explanation-seed").value = "42";
}

async function runExplanation(event) {
  event.preventDefault();
  if (busy || !currentModel) return;
  const form = $("#explanation-form");
  if (!form.reportValidity()) return;
  const config = explanationConfig();
  const key = `${currentModel.model_id}:${JSON.stringify(config)}`;
  const target = $("#explanation-result");
  if (explanationCache.has(key)) {
    renderExplanation(target, explanationCache.get(key), downloadText);
    $("#explanation-status").textContent = "Reused the explanation loaded for this unchanged configuration; no request was sent.";
    return;
  }
  busy = true;
  const button = $("#run-explanation");
  button.disabled = true; button.textContent = "Queueing…";
  $("#explanation-status").textContent = "Submitting a bounded explanation job…";
  $("#explanation-status").className = "muted";
  try {
    const submitted = await submitBackgroundJob("explain", { model_id: currentModel.model_id, config });
    window.location.assign(`/jobs.html?job_id=${encodeURIComponent(submitted.job.job_id)}`);
  } catch (error) {
    $("#explanation-status").textContent = error.message;
    $("#explanation-status").className = "status error";
  } finally {
    busy = false; button.disabled = false; button.textContent = "Run explanation";
  }
}

async function openModel(modelId) {
  try {
    say("Loading model metadata…");
    const payload = await api(`/api/models/${encodeURIComponent(modelId)}`);
    renderDetail(payload.model);
    $("model-inspection").hidden = true;
    say("Model metadata loaded. Prediction and downloads occur only after explicit actions.", "success");
    $("#model-detail").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) { say(error.message, "error"); }
}

async function openModelInspection(modelId) {
  try {
    say("Loading fitted model inspection…");
    const payload = await api(`/api/models/${encodeURIComponent(modelId)}?include_inspection=true`);
    renderDetail(payload.model);
    const target = $("model-inspection");
    target.hidden = false;
    renderModelInspection(target, payload.inspection);
    say("Fitted model details loaded from the retained final model.", "success");
    $("model-detail").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) { say(error.message, "error"); }
}

async function inspectCurrentModel() {
  if (!currentModel) return;
  const target = $("model-inspection");
  target.hidden = false;
  target.textContent = "Loading fitted attributes…";
  try {
    const payload = await api(`/api/models/${encodeURIComponent(currentModel.model_id)}?include_inspection=true`);
    renderModelInspection(target, payload.inspection);
  } catch (error) { target.textContent = error.message; }
}

function renderModelInspection(target, inspection) {
  target.replaceChildren();
  const artifact = inspection?.tree_data;
  const tree = artifact?.trees?.[0];
  if (tree?.nodes?.length) {
    const heading = node("h3", `${artifact.task === "regression" ? "Regression" : "Classification"} tree`);
    const visual = node("div", "", "model-tree-visualization overflow-auto rounded border border-slate-700 bg-slate-950 p-2");
    visual.innerHTML = buildTreeSvg(tree, { feature_names: artifact.feature_names || [] });
    target.append(heading, visual);
    const technical = document.createElement("details");
    const summary = node("summary", "Technical inspection data");
    const pre = node("pre", JSON.stringify(inspection, null, 2), "mt-2 max-h-96 overflow-auto whitespace-pre-wrap text-xs");
    technical.append(summary, pre);
    target.append(technical);
    return;
  }
  target.innerHTML = renderFittedInspectionHtml({ inspection });
}

function outputTable(payload) {
  const target = $("#prediction-output");
  target.replaceChildren();
  target.hidden = false;
  target.append(node("p", `${payload.row_count || 1} prediction(s) · ${payload.model_id}`));
  const rawRows = payload.rows || [{ row: 1, prediction: payload.prediction, class_probabilities: payload.class_probabilities, decision_scores: payload.decision_scores, features: payload.input_features }];
  const rows = derivePredictionRows(rawRows);
  const featureNames = Object.keys(rawRows[0]?.features || payload.input_features || {}).map((name) => `feature:${name}`);
  const classes = payload.class_order || Object.keys(rawRows[0]?.class_probabilities || {});
  const decisionLabels = Object.keys(rawRows[0]?.decision_scores || {});
  const keys = ["row", ...featureNames, ...(rawRows.some((row) => Object.hasOwn(row, "actual")) ? ["actual"] : []), "predicted", ...(rawRows.some((row) => Object.hasOwn(row, "correct")) ? ["correct"] : []), ...(payload.task === "regression" && rawRows.some((row) => Object.hasOwn(row, "actual")) ? ["residual", "absolute_error", "squared_error"] : []), ...classes.map((label) => `P(${label})`), ...decisionLabels.map((label) => `Score(${label})`)];
  const columns = [...new Set(keys)].map((key) => ({
    key,
    label: key === "row" ? "Source row" : key === "actual" ? (payload.target_column || "Actual target") : key === "predicted" ? "Predicted" : key === "correct" ? "Correct?" : key.startsWith("P(") ? key : key.startsWith("Score(") ? key : key.startsWith("feature:") ? key.slice(8) : key,
    type: key === "correct" ? "boolean" : key.startsWith("P(") ? "probability" : typeof rows[0]?.[key] === "number" ? "numeric" : "categorical",
    role: key === "actual" ? "target" : key === "predicted" ? "predicted" : key === "correct" || key === "residual" || key === "absolute_error" || key === "squared_error" ? "derived" : key.startsWith("P(") ? "probability" : featureNames.includes(key) ? "feature" : "meta",
  }));
  const tableHost = node("div"); target.append(tableHost);
  mountDataTable(tableHost, { columns, rows, visualize: true, getValue: (row, column) => row[column.key], getRowId: (_row, index) => rawRows[index]?.row ?? index, getRowLabel: (row) => String(row.row ?? "—") });
  if (payload.probability_unavailable_reason) target.append(node("p", payload.probability_unavailable_reason, "muted"));
  if (payload.decision_score_unavailable_reason) target.append(node("p", payload.decision_score_unavailable_reason, "muted"));
  if (payload.columns_reordered) target.append(node("p", "Input features were aligned by schema; source row order is preserved.", "muted"));
  if (Array.isArray(payload.neighbors)) {
    target.append(node("h3", `Native nearest neighbors · ${payload.neighbor_settings?.distance_method || "estimator metric"} · weights ${payload.neighbor_settings?.weights || "—"}`));
    const neighborHost = node("div"); target.append(neighborHost);
    const neighborRows = payload.neighbors.map((neighbor) => ({ index: neighbor.index, distance: neighbor.distance, target_or_label: neighbor.target_or_label ?? "Unavailable" }));
    mountDataTable(neighborHost, { columns: [{ key: "index", label: "Fitted training index", type: "numeric", role: "meta" }, { key: "distance", label: "Distance", type: "numeric", role: "derived" }, { key: "target_or_label", label: "Target / label", type: "categorical", role: "target" }], rows: neighborRows, visualize: true, getValue: (row, column) => row[column.key], getRowId: (row) => row.index, getRowLabel: (row) => String(row.index) });
  } else if (payload.neighbors_unavailable_reason) target.append(node("p", payload.neighbors_unavailable_reason, "muted"));
}

function exportSchema() {
  downloadText(`${currentModel.model_id}_feature_schema.json`, JSON.stringify({ model_id: currentModel.model_id, feature_order: currentModel.feature_order, features: currentModel.features, target: currentModel.target }, null, 2));
}

function exportPython() {
  const script = `"""Trusted MLBench inference example. Load only a model artifact you trust."""\nimport pickle\nimport pandas as pd\n\n# Save the trusted downloaded model artifact in this folder as model.pkl.\nwith open("model.pkl", "rb") as artifact_file:\n    pipeline = pickle.load(artifact_file)\n\n# Provide one row with these exact feature names and compatible values.\nrow = {${currentModel.features.map((item) => `${JSON.stringify(item.name)}: None`).join(", ")}}\nfeatures = pd.DataFrame([row], columns=${JSON.stringify(currentModel.feature_order)})\nprediction = pipeline.predict(features)[0]\nprint(prediction)\n`;
  downloadText(`${currentModel.model_id}_predict.py`, script, "text/x-python;charset=utf-8");
}

function exportRequirements() {
  const versions = currentModel.runtime_versions || {};
  const lines = [`# Python ${versions.python || "version recorded in the MLBench metadata"}; load only trusted pickle files.`, `numpy==${versions.numpy || ""}`, `pandas==${versions.pandas || ""}`, `scikit-learn==${versions.scikit_learn || ""}`, `scipy==${versions.scipy || ""}`].filter((line) => !line.endsWith("=="));
  if ((currentModel.implementation_provenance || {}).implementation === "custom") lines.push("# Custom MLBench algorithms may require a compatible MLBench source checkout.");
  downloadText(`${currentModel.model_id}_requirements.txt`, `${lines.join("\n")}\n`, "text/plain;charset=utf-8");
}

async function train(event) {
  event.preventDefault();
  if (busy || !draft) return;
  const id = $("#train-algorithm").value;
  const config = selectedTrainingConfig();
  const estimate = workloadEstimate(config);
  if (!estimate || estimate.overHardLimit || estimate.exceedsLimit) {
    say("This configuration exceeds a hard workload or preprocessing guard. Reduce its cost on the benchmark page.", "error");
    return;
  }
  const digest = await configurationDigest(config);
  const serverUnits = serverWorkloadEstimate?.digest === digest ? serverWorkloadEstimate.fitUnits : null;
  const fitUnits = Math.max(estimate.fitUnits, Number(serverUnits) || 0);
  if (fitUnits > Number(limits.hard_fit_units || 15000)) {
    say(`The server estimates ${fitUnits.toLocaleString()} fit units, above the hard limit. Reduce ensemble/search cost before training.`, "error");
    return;
  }
  const candidateCount = estimate.searchCandidateCount || 0;
  const contributors = (estimate.contributors || []).slice(0, 4).map((item) => `${item.id}: ${item.fitUnits}`).join(", ") || id;
  const requiresExplicitConfirmation = catalog.find((item) => item.id === id)?.cost_metadata?.requires_workload_confirmation === true;
  if (fitUnits > Number(limits.soft_fit_units || 5000) || requiresExplicitConfirmation) {
    const highCostNote = requiresExplicitConfirmation ? "\n\nGaussian-process fitting uses dense kernel storage and cubic training work. This is an explicit high-cost model selection." : "";
    const accepted = window.confirm(`Train one final ${id} model?\n\nEstimated estimator-fit units: ${fitUnits}\nRecommended limit: ${limits.soft_fit_units}\nHard limit: ${limits.hard_fit_units}\nSearch candidates: ${candidateCount}\nInternal search folds: ${config.optimization?.cv || 0}\nWorkload contributors: ${contributors}${highCostNote}\n\nThis confirms the exact reviewed configuration. Server limits remain authoritative.`);
    if (!accepted) { say("Final-model training cancelled."); return; }
    config.workload_confirmation = {
      accepted: true,
      estimated_fit_units: fitUnits,
      configuration_digest: digest,
    };
  }
  busy = true;
  const button = $("#train-button"); button.disabled = true; button.textContent = "Training…";
  try {
    const submitted = await submitBackgroundJob("train_final", {
      algorithm_id: id, dataset_id: draft.dataset_id, config, name: $("#train-name").value,
      description: $("#train-description").value, benchmark_result: draft.benchmark_result,
    });
    window.location.assign(`/jobs.html?job_id=${encodeURIComponent(submitted.job.job_id)}`);
  } catch (error) {
    if (error.payload?.code === "workload_estimate_mismatch") {
      serverWorkloadEstimate = { fitUnits: error.payload.estimated_fit_units, digest };
      say(`${error.message} No model training started. Submit again to review confirmation using the server estimate for this unchanged configuration.`, "error");
    }
    else say(error.message, "error");
  } finally {
    busy = false; button.disabled = false; button.textContent = "Train selected final model";
  }
}

async function singlePredict(event, includeNeighbors = false) {
  event.preventDefault();
  if (busy || !currentModel) return;
  const values = {};
  for (const input of $("#single-inputs").querySelectorAll("input")) {
    const raw = input.value;
    values[input.name] = raw === "" ? null : input.dataset.inputType === "boolean" ? raw === "true" : input.dataset.inputType === "number" || input.dataset.kind === "numeric" ? Number(raw) : raw;
    if (typeof values[input.name] === "number" && !Number.isFinite(values[input.name])) { say(`Feature ${input.name} must be finite.`, "error"); return; }
  }
  busy = true;
  try {
    const result = await api(`/api/models/${encodeURIComponent(currentModel.model_id)}/predict`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ values, include_neighbors: includeNeighbors, neighbor_count: 10 }) });
    result.input_features = values; result.task = currentModel.task; result.target_column = currentModel.target;
    outputTable(result); say(includeNeighbors ? "Prediction and bounded native neighbor inspection completed." : "Prediction completed.", "success");
  }
  catch (error) { say(error.message, "error"); }
  finally { busy = false; }
}

async function batchPredict(event) {
  event.preventDefault();
  if (busy || !currentModel) return;
  const file = $("#batch-file").files[0];
  if (!file) { say("Choose a CSV or Excel file.", "error"); return; }
  if (file.size > 8 * 1024 * 1024) { say("Batch file exceeds 8 MiB. Reduce the file size before sending it.", "error"); return; }
  const form = new FormData(); form.append("dataset", file); form.append("include_features", "true");
  if ($("#reference-target").value.trim()) form.append("target_column", $("#reference-target").value.trim());
  busy = true;
  try { outputTable(await api(`/api/models/${encodeURIComponent(currentModel.model_id)}/predict-batch`, { method: "POST", body: form })); say("Batch prediction completed. CSV export is generated locally.", "success"); }
  catch (error) { say(error.message, "error"); }
  finally { busy = false; }
}

async function editModel() {
  if (!currentModel) return;
  const name = window.prompt("Model name", currentModel.name);
  if (name === null) return;
  const description = window.prompt("Model description", currentModel.description || "");
  if (description === null) return;
  try {
    const payload = await api(`/api/models/${encodeURIComponent(currentModel.model_id)}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name, description }) });
    currentModel = payload.model; models = models.map((item) => item.model_id === currentModel.model_id ? currentModel : item); renderModels(); renderDetail(currentModel); say("Model details updated.", "success");
  } catch (error) { say(error.message, "error"); }
}

async function deleteModel() {
  if (!currentModel || !window.confirm(`Permanently delete ${currentModel.name}? This cannot be undone.`)) return;
  try {
    await api(`/api/models/${encodeURIComponent(currentModel.model_id)}`, { method: "DELETE" });
    models = models.filter((item) => item.model_id !== currentModel.model_id); currentModel = null; $("#model-detail").hidden = true; renderModels(); say("Model deleted.", "success");
  } catch (error) { say(error.message, "error"); }
}

async function initialize() {
  draft = readDraft();
  $("#capability-filter").addEventListener("change", capabilityRows);
  $("#model-search").addEventListener("input", renderModels);
  $("#train-algorithm").addEventListener("change", updateWorkloadPreview);
  $("#train-form").addEventListener("submit", train);
  $("#single-predict-form").addEventListener("submit", singlePredict);
  $("#inspect-neighbors").addEventListener("click", (event) => singlePredict(event, true));
  $("#batch-predict-form").addEventListener("submit", batchPredict);
  $("#explain-model").addEventListener("click", () => openExplanation(currentModel));
  $("#run-explanation").addEventListener("click", runExplanation);
  $("#explanation-form").addEventListener("submit", (event) => event.preventDefault());
  $("#configure-explanation").addEventListener("click", () => $("#explanation-config-dialog").showModal());
  $("#apply-explanation-settings").addEventListener("click", () => { if ($("#explanation-form").reportValidity()) $("#explanation-config-dialog").close(); });
  $("#reset-explanation").addEventListener("click", resetExplanation);
  $("#close-explanation").addEventListener("click", () => $("#explanation-config-dialog").close());
  $("#explanation-method").addEventListener("change", () => { $("#shap-method-field").hidden = $("#explanation-method").value !== "shap"; });
  $("#close-detail").addEventListener("click", () => { $("#model-detail").hidden = true; currentModel = null; });
  $("#download-artifact").addEventListener("click", () => { if (currentModel) window.location.assign(`/api/models/${encodeURIComponent(currentModel.model_id)}/download`); });
  $("#export-metadata").addEventListener("click", () => currentModel && downloadText(`${currentModel.model_id}_metadata.json`, JSON.stringify(currentModel, null, 2)));
  $("#export-schema").addEventListener("click", () => currentModel && exportSchema());
  $("#export-python").addEventListener("click", () => currentModel && exportPython());
  $("#export-requirements").addEventListener("click", () => currentModel && exportRequirements());
  $("#edit-model").addEventListener("click", editModel);
  $("#delete-model").addEventListener("click", deleteModel);
  try {
    const payload = await api("/api/models");
    models = payload.models || []; catalog = payload.capabilities || []; limits = payload.limits || {};
    explanationByAlgorithm = new Map((payload.explainability?.algorithms || []).map((item) => [item.algorithm_id, item]));
    initCapabilities(); renderModels();
    say(`Loaded ${catalog.length} algorithm capability records and ${models.length} retained models with one discovery request.`, "success");
  } catch (error) { say(error.message, "error"); $("#train-button").disabled = true; }
}

initialize();
