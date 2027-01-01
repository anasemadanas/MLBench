import { csrfFetch } from "./auth-client.mjs";

const state = { spec: null, selected: null };
const byId = (id) => document.getElementById(id);
const methods = new Set(["get", "post", "put", "patch", "delete", "head", "options"]);
const safe = (value) => String(value ?? "");
const jsonText = (value) => JSON.stringify(value ?? {}, null, 2);

function operations() {
  return Object.entries(state.spec.paths).flatMap(([path, item]) => Object.entries(item)
    .filter(([method]) => methods.has(method)).map(([method, operation]) => ({ path, method: method.toUpperCase(), operation })));
}
function addText(parent, tag, value, className) {
  const element = document.createElement(tag);
  element.textContent = safe(value);
  if (className) element.className = className;
  parent.append(element);
  return element;
}
function renderCatalog(query = "") {
  const root = byId("catalog"); root.replaceChildren();
  const needle = query.trim().toLowerCase();
  const groups = new Map();
  for (const entry of operations()) {
    const searchable = `${entry.method} ${entry.path} ${entry.operation.summary} ${entry.operation.description}`.toLowerCase();
    if (needle && !searchable.includes(needle)) continue;
    const tag = entry.operation.tags?.[0] || "Other";
    if (!groups.has(tag)) groups.set(tag, []);
    groups.get(tag).push(entry);
  }
  if (!groups.size) { addText(root, "p", "No endpoints match this search.", "panel muted"); return; }
  for (const [tag, items] of groups) {
    const group = document.createElement("section"); group.className = "panel group";
    addText(group, "h2", `${tag} (${items.length})`);
    for (const entry of items) {
      const button = document.createElement("button"); button.className = "ep"; button.type = "button";
      const verb = document.createElement("span"); verb.className = "verb"; verb.textContent = entry.method;
      button.append(verb, document.createTextNode(entry.path));
      button.addEventListener("click", () => renderOperation(entry)); group.append(button);
    }
    root.append(group);
  }
}
function schemaFor(operation, mediaType) {
  const schema = operation.requestBody?.content?.[mediaType]?.schema;
  return schema?.$ref ? state.spec.components.schemas[schema.$ref.split("/").at(-1)] || {} : schema || {};
}
function exampleFor(operation) {
  const content = operation.requestBody?.content;
  if (!content) return "";
  for (const media of Object.values(content)) if (media.example !== undefined) return jsonText(media.example);
  return jsonText({});
}
function renderOperation(entry) {
  state.selected = entry;
  const root = byId("details"); root.replaceChildren();
  const { path, method, operation } = entry;
  const card = document.createElement("article"); card.className = "endpoint";
  const title = addText(card, "h2", `${method} ${path}`);
  title.append(document.createTextNode(" "));
  const badge = addText(title, "span", operation.operationId || "operation", "badge");
  addText(card, "p", operation.summary, "muted");
  if (operation.description) addText(card, "p", operation.description);
  const params = operation.parameters || [];
  if (params.length) {
    addText(card, "h3", "Parameters");
    const list = document.createElement("ul");
    for (const parameter of params) {
      const row = document.createElement("li");
      row.textContent = `${parameter.name} (${parameter.in}${parameter.required ? ", required" : ""}) — ${parameter.description || JSON.stringify(parameter.schema || {})}`;
      list.append(row);
    }
    card.append(list);
  }
  const requestContent = operation.requestBody?.content || {};
  const mediaType = Object.keys(requestContent)[0];
  if (mediaType) {
    addText(card, "h3", `Request body · ${mediaType}`);
    const schema = schemaFor(operation, mediaType);
    const schemaBox = document.createElement("pre"); schemaBox.textContent = jsonText(schema); card.append(schemaBox);
  }
  addText(card, "h3", "Responses");
  const responseList = document.createElement("ul");
  for (const [code, response] of Object.entries(operation.responses || {})) {
    const li = document.createElement("li");
    li.textContent = `${code} — ${response.description}`;
    responseList.append(li);
    const schema = Object.values(response.content || {}).map((content) => content.schema).find(Boolean);
    const schemaName = schema?.$ref?.split("/").at(-1);
    if (schemaName) {
      const details = document.createElement("details");
      const summary = document.createElement("summary"); summary.textContent = `Response schema: ${schemaName}`;
      const pre = document.createElement("pre"); pre.textContent = jsonText(state.spec.components.schemas[schemaName] || schema);
      details.append(summary, pre); responseList.append(details);
    } else if (schema?.format === "binary") {
      const binary = document.createElement("li"); binary.textContent = "Response body: binary download"; responseList.append(binary);
    }
  }
  card.append(responseList);
  const example = document.createElement("details"); const summary = document.createElement("summary"); summary.textContent = "Representative request example"; example.append(summary);
  const ex = document.createElement("pre"); ex.textContent = mediaType === "multipart/form-data" ? "Multipart form: select the required file field in Try It below." : exampleFor(operation) || "No request body."; example.append(ex); card.append(example);
  const copyRequest = document.createElement("button"); copyRequest.type = "button"; copyRequest.textContent = "Copy request example";
  copyRequest.addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(ex.textContent); copyRequest.textContent = "Copied"; }
    catch { copyRequest.textContent = "Copy unavailable"; }
  }); example.append(copyRequest);
  addText(card, "h3", "Try It (manual; no request is sent until you press Send)");
  const form = document.createElement("form"); form.className = "try-form";
  let bodyEditor = null;
  if (params.some((x) => x.in === "path")) {
    for (const p of params.filter((x) => x.in === "path")) addInput(form, `${p.name} (path)`, p.name, "path", p.required);
  }
  for (const p of params.filter((x) => x.in === "query")) addInput(form, `${p.name} (query)`, p.name, "query", false, p.schema?.default);
  if (mediaType === "multipart/form-data") {
    const props = schemaFor(operation, mediaType).properties || {};
    const required = schemaFor(operation, mediaType).required || [];
    for (const [name, property] of Object.entries(props)) {
      const input = addInput(form, `${name}${property.format === "binary" ? " (file)" : ""}`, name, "form", required.includes(name));
      if (property.format === "binary") input.type = "file";
    }
  } else if (mediaType) {
    const label = document.createElement("label"); label.className = "field"; label.textContent = "JSON request body";
    bodyEditor = document.createElement("textarea"); bodyEditor.rows = 10; bodyEditor.spellcheck = false; bodyEditor.value = exampleFor(operation) || "{}"; label.append(bodyEditor); form.append(label);
  }
  const actions = document.createElement("div"); actions.className = "request-actions";
  const send = document.createElement("button"); send.type = "submit"; send.textContent = "Send request"; actions.append(send); form.append(actions);
  const status = addText(form, "p", "", "status");
  const output = document.createElement("pre"); output.setAttribute("aria-label", "Request response");
  form.addEventListener("submit", async (event) => {
    event.preventDefault(); status.textContent = ""; output.textContent = "";
    const mutating = !["GET", "HEAD", "OPTIONS"].includes(method);
    const computed = /benchmark|train|explain|statistical|reinforcement|unsupervised|semi-supervised|self-supervised/i.test(`${path} ${operation.summary}`);
    if (mutating && !window.confirm(`Send ${method} ${path}?${computed ? " This can start computational work." : " This changes server-side state."} Session, CSRF, ownership, permissions and resource limits still apply.`)) return;
    let url = path;
    for (const p of params.filter((x) => x.in === "path")) {
      const value = form.elements.namedItem(`path:${p.name}`)?.value?.trim();
      if (!value) { status.textContent = `Enter required path parameter: ${p.name}`; return; }
      url = url.replace(`{${p.name}}`, encodeURIComponent(value));
    }
    const query = new URLSearchParams();
    for (const p of params.filter((x) => x.in === "query")) {
      const value = form.elements.namedItem(`query:${p.name}`)?.value;
      if (value !== "") query.set(p.name, value);
    }
    if ([...query].length) url += `?${query}`;
    const options = { method };
    if (mediaType === "multipart/form-data") {
      const data = new FormData();
      for (const [name, property] of Object.entries(schemaFor(operation, mediaType).properties || {})) {
        const input = form.elements.namedItem(`form:${name}`);
        if (input?.type === "file") { if (input.files[0]) data.append(name, input.files[0]); }
        else if (input?.value) data.append(name, input.value);
      }
      options.body = data;
    } else if (bodyEditor) {
      try { options.body = JSON.stringify(JSON.parse(bodyEditor.value)); }
      catch { status.textContent = "Request body is not valid JSON."; return; }
      options.headers = { "Content-Type": "application/json" };
    }
    send.disabled = true; status.textContent = "Sending…";
    try {
      const response = await csrfFetch(url, options);
      const contentType = response.headers.get("content-type") || "";
      let responseText;
      if (contentType.includes("application/octet-stream")) {
        await response.body?.cancel();
        responseText = "Binary download response received. Use a native HTTP client or the Model Manager download control to save the artifact.";
      } else responseText = await response.text();
      status.textContent = `${response.status} ${response.statusText}`;
      output.textContent = responseText ? `${responseText.slice(0, 524288)}${responseText.length > 524288 ? "\n… response display truncated at 512 KiB" : ""}` : "(empty response)";
    } catch (error) { status.textContent = `Request failed: ${error.message}`; }
    finally { send.disabled = false; }
  });
  card.append(form, output); root.append(card);
}
function addInput(parent, labelText, name, prefix, required, value = "") {
  const label = document.createElement("label"); label.className = "field"; label.textContent = labelText;
  const input = document.createElement("input"); input.name = `${prefix}:${name}`; input.required = required; input.value = value ?? "";
  label.append(input); parent.append(label); return input;
}
async function load() {
  try {
    const response = await fetch("/openapi.json", { credentials: "same-origin" });
    if (!response.ok) throw new Error(`OpenAPI request returned ${response.status}`);
    state.spec = await response.json();
    byId("loadState").textContent = `${operations().length} operations loaded · ${state.spec.openapi}`;
    renderCatalog();
    byId("pythonExample").textContent = `import requests\nfrom io import BytesIO\n\nbase = "http://127.0.0.1:5000"  # replace with your MLBench origin\ns = requests.Session()\ns.get(f"{base}/api/auth/me").raise_for_status()\nheaders = {"X-CSRF-Token": s.cookies.get("mlbench_csrf")}\ncatalog = s.get(f"{base}/api/algorithms"); catalog.raise_for_status()\nalgorithm_id = next(a["id"] for a in catalog.json()["algorithms"] if a.get("task_type") == "classification" and a.get("selectable", True))\n\n# Build a tiny, synthetic, balanced dataset and upload it once.\nrows = ["feature_a,feature_b,target"] + [f"{(i % 2) * 10 + i / 100:.2f},{(i % 2) * 10 - i / 100:.2f},{i % 2}" for i in range(20)]\ncsv_data = ("\\n".join(rows) + "\\n").encode("utf-8")\nuploaded = s.post(f"{base}/api/preview", files={"dataset": ("classification.csv", BytesIO(csv_data), "text/csv")}, headers=headers)\nuploaded.raise_for_status(); dataset_id = uploaded.json()["dataset_id"]\nconfig = {"schema_version":"1.0", "learning_paradigm":"supervised", "task":"classification", "roles":{"feature_a":"num", "feature_b":"num", "target":"target_clf"}, "algorithms":[algorithm_id], "evaluation_method":"stratified_kfold", "n_splits":5, "repeats":1, "random_state":42}\n# Review the dataset's actual role mapping and full settings before submission.\njob = s.post(f"{base}/api/jobs", json={"operation":"supervised", "payload":{"dataset_id":dataset_id, "config":config}}, headers=headers)\njob.raise_for_status(); job_id = job.json()["job"]["job_id"]\nstatus = s.get(f"{base}/api/jobs/{job_id}?include_result=1"); status.raise_for_status()\n# Explicit cancellation: s.post(f"{base}/api/jobs/{job_id}/cancel", headers=headers)\n\n# Final training (requires algorithm_id in config.algorithms and a non-empty name).\nfinal = s.post(f"{base}/api/models/train-final", json={"algorithm_id":algorithm_id, "dataset_id":dataset_id, "config":config, "name":"Example model", "description":""}, headers=headers)\nfinal.raise_for_status(); model_id = final.json()["model"]["model_id"]\nprediction = s.post(f"{base}/api/models/{model_id}/predict", json={"values":{"feature_a":0.2,"feature_b":0.7}}, headers=headers); prediction.raise_for_status()\nexplanation = s.post(f"{base}/api/models/{model_id}/explain", json={"config":{"method":"shap","shap_method":"auto","explained_count":1}}, headers=headers); explanation.raise_for_status()`;
    byId("curlExample").textContent = `# Replace origin, file, and placeholders. Never share real session/CSRF values.\ncurl -c cookies.txt http://127.0.0.1:5000/api/auth/me\ncurl -b cookies.txt http://127.0.0.1:5000/api/algorithms\ncurl -b cookies.txt -c cookies.txt -F 'dataset=@classification.csv' http://127.0.0.1:5000/api/preview\n\n# For a mutation, read mlbench_csrf from cookies.txt and send that value in X-CSRF-Token.\ncurl -b cookies.txt -H 'X-CSRF-Token: <csrf-cookie-value>' -H 'Content-Type: application/json' -d '{"operation":"supervised","payload":{"dataset_id":"<owned-dataset-id>","config":{"learning_paradigm":"supervised","task":"classification","roles":{"feature_a":"num","feature_b":"num","target":"target_clf"},"algorithms":["<discovered-algorithm-id>"],"evaluation_method":"stratified_kfold","n_splits":5,"repeats":1,"random_state":42}}}' http://127.0.0.1:5000/api/jobs\ncurl -b cookies.txt 'http://127.0.0.1:5000/api/jobs/<job-id>?include_result=1'\ncurl -b cookies.txt -H 'X-CSRF-Token: <csrf-cookie-value>' -X POST http://127.0.0.1:5000/api/jobs/<job-id>/cancel\ncurl -b cookies.txt -H 'X-CSRF-Token: <csrf-cookie-value>' -H 'Content-Type: application/json' -d '{"algorithm_id":"<algorithm-id>","dataset_id":"<owned-dataset-id>","config":{"learning_paradigm":"supervised","task":"classification","roles":{"feature_a":"num","feature_b":"num","target":"target_clf"},"algorithms":["<algorithm-id>"],"evaluation_method":"stratified_kfold","n_splits":5,"repeats":1,"random_state":42},"name":"Example model","description":""}' http://127.0.0.1:5000/api/models/train-final\ncurl -b cookies.txt -H 'X-CSRF-Token: <csrf-cookie-value>' -H 'Content-Type: application/json' -d '{"values":{"feature_a":0.2,"feature_b":0.7}}' http://127.0.0.1:5000/api/models/<model-id>/predict\ncurl -b cookies.txt -H 'X-CSRF-Token: <csrf-cookie-value>' -H 'Content-Type: application/json' -d '{"config":{"method":"shap","shap_method":"auto","explained_count":1}}' http://127.0.0.1:5000/api/models/<model-id>/explain`;
  } catch (error) { byId("loadState").textContent = `Could not load API specification: ${error.message}`; }
}
byId("search").addEventListener("input", (event) => renderCatalog(event.target.value));
document.addEventListener("click", async (event) => {
  const button = event.target.closest("[data-copy]"); if (!button) return;
  const text = byId(button.dataset.copy)?.textContent || "";
  try { await navigator.clipboard.writeText(text); button.textContent = "Copied"; setTimeout(() => { button.textContent = button.dataset.copy === "pythonExample" ? "Copy Python" : "Copy cURL"; }, 1200); }
  catch { button.textContent = "Copy unavailable"; }
});
load();
