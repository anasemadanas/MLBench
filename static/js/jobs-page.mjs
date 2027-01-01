import { csrfFetch } from "./auth-client.mjs";
import { storeCurrentDashboardResult } from "./utils/dashboard-data.mjs";

const $ = (selector) => document.querySelector(selector);
const jobsNode = $("#jobs");
const statusNode = $("#status");
const selectedNode = $("#selected");
let pollTimer = null;
let pollDelay = 1500;
let selectedId = new URLSearchParams(location.search).get("job_id");

async function api(url, options = {}) {
  const method = String(options.method || "GET").toUpperCase();
  const response = await csrfFetch(url, options);
  let body = {};
  try { body = await response.json(); } catch { /* Show the server's HTTP status below. */ }
  if (!response.ok) throw new Error(`${method} ${url} failed with HTTP ${response.status}${response.statusText ? ` ${response.statusText}` : ""}.${typeof body.error === "string" && body.error.trim() ? ` ${body.error.trim()}` : ""}`);
  return body;
}

function button(label, action, tone = "") {
  const element = document.createElement("button");
  element.type = "button";
  element.textContent = label;
  element.className = `rounded-lg border border-slate-700 px-3 py-2 text-sm ${tone}`;
  element.addEventListener("click", action);
  return element;
}

function displayName(model) {
  const name = model.algorithm_name || model.name || model.algorithm || model.algorithm_id;
  return typeof name === "string" && name.trim()
    ? (name.includes("_") ? name.replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase()) : name)
    : "Unknown algorithm";
}

function metricEntries(value, prefix = "", output = []) {
  if (!value || typeof value !== "object" || output.length >= 16) return output;
  for (const [key, item] of Object.entries(value)) {
    const label = prefix ? `${prefix} · ${key}` : key;
    if (typeof item === "number" && Number.isFinite(item)) output.push([label, Number(item.toPrecision(5)).toString()]);
    else if (typeof item === "string" || typeof item === "boolean") output.push([label, String(item)]);
    else if (Array.isArray(item) && item.every((entry) => ["string", "number", "boolean"].includes(typeof entry))) output.push([label, item.slice(0, 12).join(", ")]);
    else if (item && typeof item === "object" && !Array.isArray(item)) metricEntries(item, label, output);
    if (output.length >= 16) break;
  }
  return output;
}

function renderModelSummary(model) {
  const article = document.createElement("article");
  article.className = "min-w-0 rounded-lg border border-slate-800 bg-slate-950/60 p-3";
  const header = document.createElement("div");
  header.className = "flex min-w-0 flex-wrap items-baseline justify-between gap-2";
  const title = document.createElement("h4");
  title.className = "min-w-0 break-words font-semibold";
  title.textContent = displayName(model);
  const state = document.createElement("span");
  state.className = model.status === "success" ? "shrink-0 text-xs text-emerald-300" : "shrink-0 text-xs text-rose-300";
  state.textContent = model.status || "unknown";
  header.append(title, state);
  article.append(header);

  const metrics = metricEntries(model.metrics);
  if (metrics.length) {
    const grid = document.createElement("dl");
    grid.className = "mt-3 grid min-w-0 grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3";
    for (const [label, value] of metrics) {
      const item = document.createElement("div"); item.className = "min-w-0 rounded border border-slate-800 px-2 py-1.5";
      const term = document.createElement("dt"); term.className = "break-words text-[10px] uppercase text-slate-500"; term.textContent = label;
      const description = document.createElement("dd"); description.className = "break-words text-sm text-slate-100"; description.textContent = value;
      item.append(term, description); grid.append(item);
    }
    article.append(grid);
  } else {
    const empty = document.createElement("p"); empty.className = "mt-2 text-xs text-slate-500"; empty.textContent = "No finite metric values were retained."; article.append(empty);
  }
  if (model.error) {
    const error = document.createElement("p"); error.className = "mt-2 break-words text-sm text-rose-300"; error.textContent = model.error; article.append(error);
  }
  const parameters = model.algorithm_configuration?.parameters || model.configuration?.algorithm_params?.[model.algorithm_id] || model.configuration || {};
  if (Object.keys(parameters).length || (model.details && Object.keys(model.details).length)) {
    const disclosure = document.createElement("details"); disclosure.className = "mt-3 min-w-0 rounded border border-slate-800 p-2";
    const summary = document.createElement("summary"); summary.className = "cursor-pointer text-xs text-sky-300"; summary.textContent = "Configuration and retained details";
    const content = document.createElement("dl"); content.className = "mt-2 grid min-w-0 grid-cols-1 gap-x-4 gap-y-1 text-xs sm:grid-cols-2";
    for (const [label, value] of metricEntries(parameters, "Parameter")) {
      const term = document.createElement("dt"); term.className = "break-words text-slate-500"; term.textContent = label;
      const description = document.createElement("dd"); description.className = "break-words text-slate-200"; description.textContent = value;
      content.append(term, description);
    }
    const predictionRows = model.debug_predictions || model.details?.debug_predictions;
    if (Array.isArray(predictionRows) && predictionRows.length) {
      const preview = document.createElement("p"); preview.className = "mt-2 break-words text-xs text-slate-300";
      preview.textContent = `Retained prediction rows: ${predictionRows.length}; open the originating supervised result view for the complete prediction table.`;
      content.append(preview);
    }
    disclosure.append(summary, content); article.append(disclosure);
  }
  return article;
}

function renderJob(job) {
  const card = document.createElement("article");
  card.className = "rounded-xl border border-slate-800 bg-slate-900 p-4";
  const heading = document.createElement("div");
  heading.className = "flex flex-wrap items-center justify-between gap-3";
  const title = document.createElement("div");
  const name = document.createElement("h3");
  name.className = "font-semibold";
  name.textContent = `${job.operation} · ${job.status}`;
  const detail = document.createElement("p");
  detail.className = "mt-1 text-xs text-slate-400";
  detail.textContent = `${job.stage || "Waiting"} · ${new Date(job.created_at * 1000).toLocaleString()}`;
  title.append(name, detail);
  heading.append(title);
  const actions = document.createElement("div");
  actions.className = "flex flex-wrap gap-2";
  actions.append(button("Open", () => { selectedId = job.job_id; history.replaceState(null, "", `?job_id=${encodeURIComponent(selectedId)}`); loadSelected(); }));
  if (["queued", "running"].includes(job.status)) actions.append(button("Cancel", () => act(job.job_id, "cancel"), "text-rose-300"));
  if (["failed", "cancelled"].includes(job.status)) actions.append(button("Retry", () => act(job.job_id, "retry"), "text-amber-300"));
  if (["completed", "failed", "cancelled", "expired"].includes(job.status)) actions.append(button("Delete", () => act(job.job_id, "delete")));
  heading.append(actions);
  card.append(heading);
  if (Number.isInteger(job.total_units) && job.total_units > 0) {
    const progress = document.createElement("p");
    progress.className = "mt-3 text-xs text-slate-400";
    progress.textContent = `${job.completed_units ?? 0} / ${job.total_units} reported work units`;
    card.append(progress);
  }
  jobsNode.append(card);
}

async function listJobs() {
  const data = await api("/api/jobs");
  jobsNode.replaceChildren();
  if (!data.jobs.length) {
    const empty = document.createElement("p"); empty.className = "text-sm text-slate-400";
    empty.textContent = "No retained jobs in this account or browser session."; jobsNode.append(empty);
  } else data.jobs.forEach(renderJob);
  const active = data.jobs.some((job) => ["queued", "running", "cancelling"].includes(job.status));
  statusNode.textContent = `Process-local workers: ${data.limits.workers}; pending queue bound: ${data.limits.queued}; completed records expire after ${Math.round(data.limits.retention_seconds / 60)} minutes.`;
  if (active) schedulePoll();
}

function schedulePoll() {
  clearTimeout(pollTimer);
  pollTimer = setTimeout(async () => {
    try {
      if (selectedId) await loadSelected();
      await listJobs();
      pollDelay = Math.min(10000, Math.ceil(pollDelay * 1.5));
    }
    catch (error) { statusNode.textContent = error.message; pollDelay = Math.min(10000, pollDelay * 2); schedulePoll(); }
  }, pollDelay);
}

async function act(jobId, action) {
  try {
    if (action === "delete") await api(`/api/jobs/${encodeURIComponent(jobId)}`, { method: "DELETE" });
    else await api(`/api/jobs/${encodeURIComponent(jobId)}/${action}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    await listJobs();
    if (selectedId === jobId && action === "delete") selectedNode.classList.add("hidden");
  } catch (error) { statusNode.textContent = error.message; }
}

async function loadSelected() {
  if (!selectedId) return;
  try {
    const { job } = await api(`/api/jobs/${encodeURIComponent(selectedId)}?include_result=1`);
    selectedNode.replaceChildren(); selectedNode.classList.remove("hidden");
    const title = document.createElement("h2"); title.className = "text-xl font-semibold"; title.textContent = `${job.operation} · ${job.status}`;
    const stage = document.createElement("p"); stage.className = "mt-2 text-sm text-slate-300"; stage.textContent = job.stage || "Queued";
    selectedNode.append(title, stage);
    if (job.error) { const error = document.createElement("p"); error.className = "mt-3 text-sm text-rose-300"; error.textContent = job.error; selectedNode.append(error); }
    if (job.error_details) {
      const details = document.createElement("p"); details.className = "mt-2 text-xs text-amber-300";
      details.textContent = job.error_details.code === "workload_estimate_mismatch"
        ? `No training started. The server calculated ${Number(job.error_details.estimated_fit_units || 0).toLocaleString()} fit units. Return to Benchmark to review and confirm the current configuration, or reduce its workload.`
        : JSON.stringify(job.error_details);
      selectedNode.append(details);
      if (job.error_details.code === "workload_estimate_mismatch") {
        const link = document.createElement("a"); link.href = "/"; link.className = "mt-2 inline-block text-sm text-sky-300 underline"; link.textContent = "Return to Benchmark"; selectedNode.append(link);
      }
    }
    if (job.result) {
      const result = job.result;
      if (job.operation === "explain") {
        const target = document.createElement("div"); target.className = "mt-4"; selectedNode.append(target);
        const { renderExplanation } = await import("./utils/explainability-view.mjs");
        const downloadText = (filename, content, type = "application/json") => {
          const blob = new Blob([content], { type }); const link = document.createElement("a");
          link.href = URL.createObjectURL(blob); link.download = filename; link.click();
          setTimeout(() => URL.revokeObjectURL(link.href), 1000);
        };
        renderExplanation(target, result, downloadText);
      }
      if (job.operation === "train_final" && result.model) {
        const link = document.createElement("a"); link.href = "/model-manager.html"; link.className = "mt-4 inline-block rounded-lg border border-cyan-700 px-3 py-2 text-sm text-cyan-300"; link.textContent = `Open retained model: ${result.model.name || result.model.model_id}`; selectedNode.append(link);
      }
      if (Array.isArray(result.models)) {
        const paradigm = ({ supervised: "supervised", unsupervised: "unsupervised", semi_supervised: "semi_supervised", self_supervised: "self_supervised", reinforcement: "reinforcement" })[job.operation];
        if (paradigm) storeCurrentDashboardResult(result, { paradigm, config: result.configuration || {}, dataset: {} });
        if (job.operation !== "supervised") {
          const { paradigmVisuals } = await import("./utils/paradigm-result-visuals.mjs");
          const visualHost = document.createElement("div"); visualHost.className = "mt-4 grid gap-3 md:grid-cols-2";
          for (const model of result.models.slice(0, 12)) {
            for (const markup of paradigmVisuals(model).slice(0, 3)) {
              const chart = document.createElement("div"); chart.innerHTML = markup; visualHost.append(chart);
            }
          }
          if (visualHost.childElementCount) selectedNode.append(visualHost);
        }
        const rows = document.createElement("div"); rows.className = "mt-4 grid min-w-0 gap-3";
        for (const model of result.models.slice(0, 100)) {
          rows.append(renderModelSummary(model));
        }
        selectedNode.append(rows);
        if (paradigm) {
          const link = document.createElement("a"); link.href = "/dashboard.html"; link.className = "mt-4 inline-block rounded-lg border border-emerald-700 px-3 py-2 text-sm text-emerald-300"; link.textContent = "Open existing Analytics Dashboard"; selectedNode.append(link);
        }
        const task = result.task_type === "regression" ? "regression" : "classification";
        const resultParadigm = job.operation === "supervised" ? null : job.operation;
        const resultUrl = resultParadigm === null
          ? `/?task=${encodeURIComponent(task)}&job_id=${encodeURIComponent(job.job_id)}`
          : `/?paradigm=${encodeURIComponent(resultParadigm)}&job_id=${encodeURIComponent(job.job_id)}`;
        selectedNode.append(button("Open detailed result views", () => location.assign(resultUrl), "text-sky-300"));
      }
      const technical = document.createElement("details"); technical.className = "mt-4 rounded-lg border border-slate-700 p-3";
      const summary = document.createElement("summary"); summary.className = "cursor-pointer text-sm text-slate-300"; summary.textContent = "Technical JSON";
      const pre = document.createElement("pre"); pre.className = "mt-3 max-h-96 overflow-auto bg-slate-950 p-3 text-xs"; pre.textContent = JSON.stringify(result, null, 2);
      technical.append(summary, pre); selectedNode.append(technical);
      const download = button("Download result JSON", () => {
        const blob = new Blob([JSON.stringify(result, null, 2)], { type: "application/json" });
        const link = document.createElement("a"); link.href = URL.createObjectURL(blob); link.download = `mlbench_${job.job_id}.json`; link.click(); setTimeout(() => URL.revokeObjectURL(link.href), 1000);
      }); selectedNode.append(download);
    }
    if (["queued", "running", "cancelling"].includes(job.status)) schedulePoll();
  } catch (error) { selectedNode.classList.remove("hidden"); selectedNode.textContent = error.message; }
}

await listJobs();
await loadSelected();
