async function request(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch (cause) {
    const error = new Error(`Could not reach the local Flask server while requesting ${url}. Check that the server is running and try again.`);
    error.cause = cause;
    throw error;
  }
  let body;
  try {
    body = await response.json();
  } catch {
    body = {};
  }
  if (!response.ok) {
    const error = new Error(body.error || `The server could not complete the request (${response.status} ${response.statusText || "error"}).`);
    error.status = response.status;
    throw error;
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
export function preview(file, paradigm = "supervised") {
  const form = new FormData();
  form.append("dataset", file);
  form.append("paradigm", paradigm);
  if (paradigm === "supervised") return request("/api/preview", { method: "POST", body: form });
  return request(`/api/paradigms/${encodeURIComponent(paradigm)}/datasets`, { method: "POST", body: form });
}
export function benchmark(file, datasetId, config, signal) { const form = new FormData(); if (datasetId) form.append("dataset_id", datasetId); else if (file) form.append("dataset", file); form.append("config", JSON.stringify(config)); return request("/api/benchmark", { method: "POST", body: form, signal }); }
export function algorithms() { return request("/api/algorithms"); }
export function getDataset(datasetId, paradigm = "supervised") { return request(`/api/paradigms/${encodeURIComponent(paradigm)}/datasets/${encodeURIComponent(datasetId)}`); }
export function validateParadigmImport(paradigm, kind, payload) { return request(`/api/paradigms/${encodeURIComponent(paradigm)}/validate-import`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ kind, payload }) }); }
export async function exportParadigmFile(paradigm, kind, payload) {
  let response;
  try {
    response = await fetch(`/api/paradigms/${encodeURIComponent(paradigm)}/export`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kind, payload }),
    });
  } catch (cause) {
    const error = new Error("Could not reach the local Flask server to export this file.");
    error.cause = cause;
    throw error;
  }
  if (!response.ok) {
    let body = {};
    try { body = await response.json(); } catch { /* Response may be plain text. */ }
    throw new Error(body.error || `The server could not export this file (${response.status}).`);
  }
  return response;
}
export function importReinforcementEnvironment(file) { const form = new FormData(); form.append("environment", file); return request("/api/paradigms/reinforcement/environment", { method: "POST", body: form }); }
