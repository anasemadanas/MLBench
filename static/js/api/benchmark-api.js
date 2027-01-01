import { csrfFetch } from "../auth-client.mjs";

async function request(url, options) {
  const method = String(options?.method || "GET").toUpperCase();
  let response;
  try {
    response = await csrfFetch(url, options);
  } catch (cause) {
    if (cause?.name === "AbortError") throw cause;
    throw Object.assign(new Error("Could not reach the server. Check the connection and try again.", { cause }), { method, url });
  }
  let body;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  if (!response.ok) {
    const detail = typeof body?.error === "string" ? body.error.trim() : "";
    const error = new Error(detail && !/^(null|undefined|\[object Object\])$/i.test(detail)
      ? detail : response.status >= 500 ? "The server could not complete the request. Try again."
        : "The server rejected the request. Check your selection and try again.");
    error.status = response.status;
    error.method = method;
    error.url = url;
    error.payload = body;
    throw error;
  }
  if (!body || typeof body !== "object" || Array.isArray(body)) {
    throw Object.assign(new Error("The server returned an invalid response. Try again."), { method, url, status: response.status });
  }
  return body;
}
export function health() { return request("/api/health"); }
export function postJson(url, payload) {
  return request(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}
export async function submitBackgroundJob(operation, payload, signal) {
  const response = await request("/api/jobs", { method: "POST", signal, headers: { "Content-Type": "application/json" }, body: JSON.stringify({ operation, payload }) });
  if (typeof response.job?.job_id !== "string" || !response.job.job_id.trim()) throw new Error("The server did not return a valid job ID. Check Job Manager before retrying.");
  return response;
}
export async function getBackgroundJob(jobId, signal) {
  const response = await request(`/api/jobs/${encodeURIComponent(jobId)}?include_result=1`, { signal });
  if (!response.job || typeof response.job !== "object") throw new Error("The server returned an invalid background job response.");
  return response.job;
}
export function preview(file, paradigm = "supervised") {
  const form = new FormData();
  form.append("dataset", file);
  form.append("paradigm", paradigm);
  if (paradigm === "supervised") return request("/api/preview", { method: "POST", body: form });
  return request(`/api/paradigms/${encodeURIComponent(paradigm)}/datasets`, { method: "POST", body: form });
}
export function benchmark(file, datasetId, config, signal, externalTestFile = null) { const form = new FormData(); if (datasetId) form.append("dataset_id", datasetId); else if (file) form.append("dataset", file); if (externalTestFile) form.append("test_dataset", externalTestFile); form.append("config", JSON.stringify(config)); return request("/api/benchmark", { method: "POST", body: form, signal }); }
let algorithmsPromise = null;
export function algorithms() {
  if (!algorithmsPromise) {
    algorithmsPromise = request("/api/algorithms").then((catalog) => {
      // The standalone Knowledge Center reuses a compact snapshot from this
      // existing discovery request; it never needs a second API request.
      try {
        const selectable = (catalog.algorithms || []).filter((item) =>
          !item.compatibility_alias_of && item.availability !== "unavailable" && item.status !== "invalid"
        );
        const educationalCatalog = selectable.map((item) => ({
          id: item.id, name: item.name, variant_name: item.variant_name,
          description: item.description, paradigm: item.paradigm || item.learning_paradigm,
          category: item.category || item.task_type, task_type: item.task_type,
          availability: item.availability, status: item.status, implementation_status: item.implementation_status,
          cost_metadata: item.cost_metadata || null,
          family_id: item.family_id, family_name: item.family_name,
          supported_tasks: item.supported_tasks || item.supported_task_types || [],
          parameters: item.parameters || item.default_parameters || {},
          parameter_schema: item.parameter_schema || {},
          implementation_metadata: item.implementation_metadata || null,
        }));
        sessionStorage.setItem("mlbench.knowledge.algorithm-catalog.v1", JSON.stringify(educationalCatalog));
        sessionStorage.setItem("mlbench.knowledge.registry-count.v1", String((catalog.algorithms || []).length));
        sessionStorage.setItem("mlbench.knowledge.installed-versions.v1", JSON.stringify(catalog.installed_versions || {}));
        sessionStorage.setItem("mlbench.knowledge.algorithm-catalog-updated-at.v1", new Date().toISOString());
      } catch {
        // Storage can be disabled or full; the static knowledge pages still work.
      }
      return catalog;
    }).catch((error) => {
      algorithmsPromise = null;
      throw error;
    });
  }
  return algorithmsPromise;
}
export function getDataset(datasetId, paradigm = "supervised", { includeData = false } = {}) {
  const query = includeData ? "?include_data=true" : "";
  return request(`/api/paradigms/${encodeURIComponent(paradigm)}/datasets/${encodeURIComponent(datasetId)}${query}`);
}
export function listSavedDatasets() { return request("/api/datasets"); }
export function deleteSavedDataset(datasetId) { return request(`/api/datasets/${encodeURIComponent(datasetId)}`, { method: "DELETE" }); }
export function validateParadigmImport(paradigm, kind, payload) { return request(`/api/paradigms/${encodeURIComponent(paradigm)}/validate-import`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ kind, payload }) }); }
export async function exportParadigmFile(paradigm, kind, payload) {
  if (kind !== "config" && kind !== "results") {
    throw new Error("Export kind must be config or results.");
  }
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
    throw new Error("Export payload must be a JSON object.");
  }
  const exported = { ...payload, learning_paradigm: paradigm };
  if (!Object.prototype.hasOwnProperty.call(exported, "schema_version")) exported.schema_version = "1.0";
  const body = JSON.stringify(exported, (_key, value) => {
    if (typeof value === "number" && !Number.isFinite(value)) {
      throw new Error("Export data must contain only finite numbers.");
    }
    return value;
  }, 2);
  const filename = `${paradigm}_${kind}.json`;
  return new Response(body, {
    headers: {
      "Content-Type": "application/json",
      "Content-Disposition": `attachment; filename="${filename}"`,
    },
  });
}
export function importReinforcementEnvironment(file) { const form = new FormData(); form.append("environment", file); return request("/api/paradigms/reinforcement/environment", { method: "POST", body: form }); }
