import { deleteSavedDataset, getDataset, listSavedDatasets, preview as uploadDataset } from "./api/benchmark-api.js";
import { escapeHtml } from "./utils/formatters.js";
import { mountDataTable } from "./data-table.mjs";
import {
  EDITOR_LIMITS, addDatasetColumn, appendDatasetRow, applyDatasetEdit, convertDatasetColumn,
  createDatasetModel, datasetQuality, datasetToCsv, datasetToQualityCsv, deleteDatasetColumn,
  deleteDatasetRows, moveDatasetColumn, redoDatasetEdit, removeDuplicateDatasetRows,
  removeMissingDatasetRows, renameDatasetColumn, setDatasetCell, undoDatasetEdit, validateDatasetEditorResponse, datasetEditorRequestError,
} from "./utils/dataset-editor.mjs";

const TYPES = ["numeric", "categorical", "boolean", "date"];
const quote = (value) => `"${String(value ?? "").replaceAll('"', '""')}"`;

function downloadText(text, filename, type) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}

function scalarForType(value, type) {
  if (value === "") return null;
  if (type === "numeric") {
    const numeric = Number(value);
    return Number.isFinite(numeric) ? numeric : String(value);
  }
  if (type === "boolean") {
    const normalized = String(value).trim().toLowerCase();
    if (["true", "1", "yes"].includes(normalized)) return true;
    if (["false", "0", "no"].includes(normalized)) return false;
  }
  if (type === "date") {
    const date = new Date(value);
    if (Number.isFinite(date.getTime())) return date.toISOString();
  }
  return String(value);
}

function identifierEvidenceLabel(column) {
  if (column.identifier) return column.identifierEvidence === "sequential_integer" ? "Potential ID · sequential integer" : "Potential ID · name hint";
  return ({
    selected_target: "Selected target",
    continuous_numeric_measurement: "Continuous numeric · not an ID",
    unique_categorical_ambiguous: "Unique category · review",
    insufficient_evidence: "Insufficient evidence",
  })[column.identifierEvidence] || "Insufficient evidence";
}

export function mountDatasetWorkspace(container, options) {
  const {
    paradigm,
    slot = "primary",
    getDatasetId,
    getFilename = () => "dataset.csv",
    getTargetColumn = () => null,
    getTask = () => "classification",
    onApplied = () => {},
  } = options;
  const storageKey = `mlBenchmark:editor:${paradigm}:${slot}`;
  let model = null;
  let activeId = null;
  let originalId = null;
  let filename = "dataset.csv";
  let selectedCell = null;
  let busy = false;
  let preview = null;

  container.innerHTML = `
    <section class="dataset-workspace mt-4 rounded-xl border border-slate-700 bg-slate-950/60 p-4 space-y-3" aria-label="Dataset management workspace">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div><h3 class="font-semibold text-white">Dataset Editor &amp; Data Quality</h3><p class="mt-1 text-xs text-slate-400">Editing and cleaning are permanent dataset changes. Statistical preprocessing for benchmarks remains training-fold local.</p></div>
        <button type="button" data-action="open" class="rounded-lg bg-sky-500 px-3 py-2 text-xs font-semibold text-slate-950">Open full dataset editor</button>
      </div>
      <p data-role="status" class="text-xs text-slate-300" aria-live="polite">The editor loads complete contents only when opened. Preview samples are not treated as complete datasets.</p>
      <section class="rounded-lg border border-slate-800 p-3 space-y-2" aria-label="Saved dataset storage">
        <div class="flex flex-wrap items-center justify-between gap-2"><h4 class="font-semibold text-white">Saved datasets and storage</h4><button type="button" data-action="refresh-storage" class="secondary-button">Refresh storage</button></div>
        <p data-role="storage-summary" class="text-xs text-slate-300" aria-live="polite">Loading storage usage…</p>
        <p class="text-xs text-amber-300">Deleting a dataset removes its server file. Saved experiment history may still show results, but you will not be able to rerun those experiments from this dataset. Queued or running jobs protect their datasets.</p>
        <div data-role="saved-datasets" class="space-y-2"></div>
      </section>
      <div data-role="workspace" class="hidden space-y-4">
        <div class="flex flex-wrap items-center gap-2 text-xs">
          <span data-role="dirty" class="font-semibold text-slate-300">No unsaved changes</span>
          <span data-role="change-summary" class="text-slate-400"></span>
          <button type="button" data-action="undo" class="secondary-button">Undo</button>
          <button type="button" data-action="redo" class="secondary-button">Redo</button>
          <button type="button" data-action="add-row" class="secondary-button">Add row</button>
          <button type="button" data-action="delete-rows" class="secondary-button">Delete selected rows</button>
          <button type="button" data-action="add-column" class="secondary-button">Add column</button>
          <button type="button" data-action="rename-column" class="secondary-button">Rename column</button>
          <button type="button" data-action="delete-column" class="secondary-button">Delete column</button>
          <label>Move <select data-role="move-column" class="small-select"></select></label>
          <button type="button" data-action="move-left" class="secondary-button" aria-label="Move selected column left">←</button>
          <button type="button" data-action="move-right" class="secondary-button" aria-label="Move selected column right">→</button>
          <button type="button" data-action="discard" class="secondary-button">Discard Changes</button>
          <button type="button" data-action="restore" class="secondary-button">Restore Original Dataset</button>
          <button type="button" data-action="apply" class="rounded-lg bg-emerald-500 px-3 py-2 font-semibold text-slate-950">Apply Changes</button>
        </div>
        <section class="rounded-lg border border-slate-800 p-3 space-y-2" aria-labelledby="qualityHeading">
          <h4 id="qualityHeading" class="font-semibold text-white">Data Quality</h4>
          <div data-role="quality"></div>
        </section>
        <section class="rounded-lg border border-slate-800 p-3 space-y-2" aria-labelledby="cleanHeading">
          <h4 id="cleanHeading" class="font-semibold text-white">Cleaning Tools</h4>
          <div class="flex flex-wrap items-center gap-2 text-xs">
            <label>Column <select data-role="clean-column" class="small-select"></select></label>
            <label>Missing replacement <input data-role="missing-value" class="small-input" placeholder="constant" /></label>
            <button type="button" data-action="replace-missing" class="secondary-button">Replace missing values</button>
            <label>Find <input data-role="replace-from" class="small-input" /></label><label>Replace with <input data-role="replace-to" class="small-input" /></label>
            <button type="button" data-action="replace-values" class="secondary-button">Replace selected-column values</button>
            <button type="button" data-action="trim" class="secondary-button">Trim whitespace</button>
            <button type="button" data-action="normalize-text" class="secondary-button">Normalize categorical text</button>
            <button type="button" data-action="remove-duplicates" class="secondary-button">Remove duplicate rows</button>
            <button type="button" data-action="remove-missing-rows" class="secondary-button">Remove rows with missing values</button>
            <button type="button" data-action="remove-missing-columns" class="secondary-button">Remove columns with missing values</button>
          </div>
          <p class="text-xs text-slate-400">Each operation previews the affected count and asks before changing the working dataset. IQR and Z-score outliers are reported, not removed automatically.</p>
        </section>
        <section class="rounded-lg border border-slate-800 p-3 space-y-2" aria-labelledby="editorHeading">
          <div class="flex flex-wrap items-center gap-2"><h4 id="editorHeading" class="mr-2 font-semibold text-white">Dataset Editor</h4><label class="text-xs">Bulk column <select data-role="bulk-column" class="small-select"></select></label><input data-role="bulk-value" class="small-input" placeholder="value"/><button type="button" data-action="bulk-edit" class="secondary-button">Set selected rows</button><label class="text-xs">Convert selected column to <select data-role="editor-type" class="small-select">${TYPES.map((type) => `<option value="${type}">${type}</option>`).join("")}</select></label><button type="button" data-action="convert-type" class="secondary-button">Convert type</button></div>
          <p class="text-xs text-slate-400">Edit values directly in the table; use Tab or Shift+Tab to move between cells. Copy selected rows or a cell with Ctrl+C, then paste with Ctrl+V. Sorting and filtering affect display only; edits stay local until Apply Changes.</p>
          <div data-role="table" class="max-h-[34rem] overflow-auto rounded-lg border border-slate-800"></div>
        </section>
        <section class="rounded-lg border border-slate-800 p-3 space-y-2" aria-labelledby="historyHeading">
          <div class="flex flex-wrap items-center justify-between gap-2"><h4 id="historyHeading" class="font-semibold text-white">Change History</h4><button type="button" data-action="history-json" class="secondary-button">History JSON</button></div><ol data-role="history" class="list-decimal pl-5 text-xs text-slate-400"></ol>
        </section>
        <section class="rounded-lg border border-slate-800 p-3 space-y-2" aria-labelledby="exportHeading">
          <h4 id="exportHeading" class="font-semibold text-white">Export</h4>
          <div class="flex flex-wrap gap-2"><button type="button" data-action="export-csv" class="secondary-button">Modified dataset CSV</button><button type="button" data-action="quality-json" class="secondary-button">Quality report JSON</button><button type="button" data-action="quality-csv" class="secondary-button">Quality summary CSV</button><button type="button" data-action="history-json" class="secondary-button">Cleaning history JSON</button></div>
        </section>
      </div>
    </section>`;

  const find = (role) => container.querySelector(`[data-role="${role}"]`);
  const setStatus = (message, tone = "info") => {
    const status = find("status");
    status.textContent = message;
    status.className = `text-xs ${tone === "error" ? "text-rose-300" : tone === "success" ? "text-emerald-300" : "text-slate-300"}`;
  };
  const isDirty = () => Boolean(model && (model.undo.length || model.hasUnundoableChanges));

  async function refreshStorage() {
    const summary = find("storage-summary"), list = find("saved-datasets");
    try {
      const result = await listSavedDatasets();
      const usage = result.usage || {};
      const bytes = Number(usage.storage_bytes || 0);
      const globalBytes = Number(usage.global_storage_bytes || 0);
      const formatBytes = (value) => `${(value / (1024 * 1024)).toFixed(2)} MiB`;
      summary.textContent = `Your datasets: ${usage.count || 0}/${usage.max_count_owned || "unlimited"} · logical size ${formatBytes(bytes)}/${usage.max_storage_bytes_owned ? formatBytes(usage.max_storage_bytes_owned) : "unlimited"}. Shared process storage: ${usage.global_count || 0}/${usage.max_count_global || "unlimited"} · physical size ${formatBytes(globalBytes)}/${usage.max_storage_bytes_global ? formatBytes(usage.max_storage_bytes_global) : "unlimited"}.`;
      list.innerHTML = (result.datasets || []).map((item) => {
        const active = item.dataset_id === getDatasetId();
        const kind = item.paradigm === "supervised" ? "Supervised" : item.paradigm.replaceAll("_", " ");
        return `<div class="flex flex-wrap items-center justify-between gap-2 rounded-lg border ${active ? "border-sky-500/60" : "border-slate-800"} p-2 text-xs"><span class="min-w-0"><strong class="text-slate-100">${escapeHtml(item.filename)}</strong> · ${escapeHtml(kind)} · ${(Number(item.size_bytes || 0) / 1024).toFixed(1)} KiB · ${escapeHtml(item.dataset_id.slice(0, 8))}${active ? ' · <span class="text-sky-300">Active</span>' : ""}${item.protected ? ' · <span class="text-amber-300">Used by active job</span>' : ""}</span><span class="flex flex-wrap gap-1">${item.paradigm === paradigm ? `${active ? "" : `<button type="button" data-use-dataset="${escapeHtml(item.dataset_id)}" class="secondary-button">Use dataset</button>`}<button type="button" data-edit-dataset="${escapeHtml(item.dataset_id)}" class="secondary-button">Edit</button>` : ""}<button type="button" data-delete-dataset="${escapeHtml(item.dataset_id)}" ${item.protected ? "disabled" : ""} class="secondary-button" aria-label="Delete ${escapeHtml(item.filename)}">Delete</button></span></div>`;
      }).join("") || '<p class="text-xs text-slate-400">No saved datasets owned by this session or account.</p>';
    } catch (error) { summary.textContent = error.message || "Could not load dataset storage usage."; }
  }

  function selectedColumnIndex() {
    return Number(find("clean-column").value || 0);
  }

  function selectedRowsFromVisible() {
    return [...model.selectedRows].sort((a, b) => a - b);
  }

  function renderSelectors() {
    if (!model) return;
    const options = model.columns.map((column, index) => `<option value="${index}">${escapeHtml(column.name)}</option>`).join("");
    for (const role of ["clean-column", "bulk-column", "move-column"]) {
      const select = find(role);
      const previous = Number(select.value);
      select.innerHTML = options;
      if (model.columns[previous]) select.value = String(previous);
    }
    const type = find("editor-type");
    if (model.columns[Number(find("clean-column").value || 0)]) type.value = model.columns[Number(find("clean-column").value || 0)].type;
  }

  function renderTable() {
    if (!model) return;
    const targetName = getTargetColumn();
    mountDataTable(find("table"), {
      columns: model.columns.map((column, index) => ({
        key: String(index), label: column.name, type: column.type === "numeric" ? "numeric" : column.type,
        role: column.name === targetName ? "target" : "feature", width: 170,
      })),
      rows: model.rows,
      getRowId: (_row, index) => index,
      getRowLabel: (_row, index) => String(index + 1),
      getValue: (row, column) => row[Number(column.key)],
      selectedIds: model.selectedRows,
      onSelectionChange: (selection) => { model.selectedRows = new Set(selection); },
      renderCell: ({ rowIndex, column, value }) => `<input data-cell-row="${rowIndex}" data-cell-column="${Number(column.key)}" value="${escapeHtml(value ?? "")}" class="dataset-editor-cell" aria-label="${escapeHtml(column.label)}, row ${rowIndex + 1}">`,
      onStatus: (message) => setStatus(message, "success"),
    });
    find("change-summary").textContent = `${model.operations.length} recorded operation(s) · undo history ${model.undo.length}/${EDITOR_LIMITS.historyEntries}`;
  }

  function renderQuality() {
    if (!model) return;
    const quality = datasetQuality(model, getTargetColumn(), getTask());
    const columnRows = quality.columnsQuality.map((column) => `<tr class="border-t border-slate-800"><th class="p-2 text-left">${escapeHtml(column.name)}</th><td class="p-2">${column.type}</td><td class="p-2">${column.missing} (${column.missingPercent.toFixed(1)}%)</td><td class="p-2">${column.unique}</td><td class="p-2">${column.constant ? "Warning" : "—"}</td><td class="p-2" title="Dominant value must occur in at least 95% of 20 or more present rows.">${column.nearConstant ? `≥95% (${(column.dominantRatio * 100).toFixed(1)}%)` : "—"}</td><td class="p-2" title="${escapeHtml(column.identifierReason)}">${escapeHtml(identifierEvidenceLabel(column))}</td><td class="p-2">${column.highCardinality ? "High cardinality" : "—"}</td><td class="p-2">${column.invalid}</td><td class="p-2">${column.outlierIqr} / ${column.outlierZ}</td></tr>`).join("");
    const target = quality.classDistribution ? `<p class="mt-2 text-xs text-slate-300">Class counts: ${quality.classDistribution.classes.map((entry) => `${escapeHtml(entry.label)} ${entry.count}`).join(" · ")}${quality.classDistribution.truncated ? " · top 20 shown" : ""} · imbalance ratio ${quality.classDistribution.imbalanceRatio == null ? "—" : quality.classDistribution.imbalanceRatio.toFixed(2)}</p>` : quality.targetStatistics ? `<p class="mt-2 text-xs text-slate-300">Target statistics · valid ${quality.targetStatistics.valid_count} · missing ${quality.targetStatistics.missing_count} · invalid numeric ${quality.targetStatistics.invalid_count} · min ${quality.targetStatistics.minimum ?? "—"} · max ${quality.targetStatistics.maximum ?? "—"} · mean ${quality.targetStatistics.mean ?? "—"} · median ${quality.targetStatistics.median ?? "—"} · std ${quality.targetStatistics.standard_deviation ?? "—"}</p>` : "";
    const leakage = quality.leakageWarnings.length ? `<ul class="mt-2 list-disc pl-5 text-amber-300">${quality.leakageWarnings.map((warning) => `<li>${escapeHtml(warning)}</li>`).join("")}</ul>` : '<p class="mt-2 text-xs text-slate-400">No heuristic leakage warning. This does not prove the absence of target leakage.</p>';
    find("quality").innerHTML = `<p class="text-xs text-slate-300">${quality.rows.toLocaleString()} rows · ${quality.columns} columns · numeric ${quality.typeCounts.numeric} · categorical ${quality.typeCounts.categorical} · boolean ${quality.typeCounts.boolean} · date ${quality.typeCounts.date} · duplicate rows ${quality.duplicateRows} · near-constant columns ${quality.nearConstantColumns.length}</p><div class="max-h-72 overflow-auto"><table class="w-full text-xs"><thead class="sticky top-0 bg-slate-900"><tr>${["Column", "Type", "Missing", "Unique", "Constant", "Near constant", "Identifier", "Cardinality", "Invalid", "Outliers IQR / Z≤|3|"].map((label) => `<th class="p-2 text-left">${label}</th>`).join("")}</tr></thead><tbody>${columnRows}</tbody></table></div>${target}<p class="mt-2 text-xs text-slate-400">Near-constant means one value occurs in ≥95% of at least 20 present rows. Outliers use IQR 1.5× fences and absolute Z-score above 3. Identifier, cardinality, and leakage findings are heuristic warnings, not confirmed defects.</p>${leakage}`;
    return quality;
  }

  function renderHistory() {
    const items = (model?.operations || []).slice(-12).reverse();
    find("history").innerHTML = items.map((item) => `<li>${escapeHtml(item.action)} · ${escapeHtml(item.label)} · ${escapeHtml(item.timestamp)}</li>`).join("") || "<li>No edits recorded.</li>";
    const dirty = isDirty();
    find("dirty").textContent = dirty ? "Unsaved changes" : "No unsaved changes";
    find("dirty").className = `font-semibold ${dirty ? "text-amber-300" : "text-emerald-300"}`;
    container.querySelector('[data-action="undo"]').disabled = !model?.undo.length;
    container.querySelector('[data-action="redo"]').disabled = !model?.redo.length;
    container.querySelector('[data-action="apply"]').disabled = !dirty || busy;
  }

  function renderAll() {
    if (!model) return;
    renderSelectors();
    renderTable();
    renderQuality();
    renderHistory();
  }

  async function fetchEditorData(datasetId) {
    let payload;
    try {
      payload = await getDataset(datasetId, paradigm, { includeData: true });
    } catch (error) {
      throw datasetEditorRequestError(error);
    }
    return validateDatasetEditorResponse(payload, datasetId);
  }

  function restorePersistedOrigin(datasetId) {
    let saved = null;
    try { saved = JSON.parse(localStorage.getItem(storageKey) || "null"); } catch { /* Ignore corrupt editor state. */ }
    if (saved?.activeId === datasetId && typeof saved.originalId === "string") originalId = saved.originalId;
    else originalId = datasetId;
    activeId = datasetId;
    try { localStorage.setItem(storageKey, JSON.stringify({ activeId, originalId })); } catch { /* Editing still works for this page lifetime. */ }
  }

  async function openEditor() {
    const datasetId = getDatasetId();
    if (!datasetId) return setStatus("Upload a tabular dataset on this page before opening the editor.", "error");
    if (busy) return;
    if (model && datasetId === activeId) {
      find("workspace").classList.remove("hidden");
      setStatus("The current dataset is already loaded. Local edits are preserved.", "success");
      return;
    }
    busy = true;
    setStatus("Loading the complete dataset into the bounded browser editor…");
    try {
      if (datasetId !== activeId) restorePersistedOrigin(datasetId);
      const payload = await fetchEditorData(datasetId);
      model = createDatasetModel(payload.editor_data);
      preview = payload.preview;
      filename = payload.filename || getFilename() || "dataset.csv";
      selectedCell = null;
      find("workspace").classList.remove("hidden");
      renderAll();
      setStatus(`Loaded all ${model.rows.length.toLocaleString()} rows and ${model.columns.length} columns. Changes remain in this browser until Apply Changes.`, "success");
    } catch (error) {
      setStatus(error.message || "Could not open the dataset editor.", "error");
    } finally { busy = false; }
  }

  async function reloadDataset(datasetId, restoreOriginal = false) {
    const payload = await fetchEditorData(datasetId);
    model = createDatasetModel(payload.editor_data);
    preview = payload.preview;
    filename = payload.filename || "dataset.csv";
    activeId = datasetId;
    selectedCell = null;
    if (restoreOriginal) originalId = datasetId;
    try { localStorage.setItem(storageKey, JSON.stringify({ activeId, originalId })); } catch { /* Browser storage is optional. */ }
    await onApplied({ preview, datasetId, file: null, restored: true, original: restoreOriginal, edited: false });
    renderAll();
  }

  function mutate(label, actions) {
    applyDatasetEdit(model, label, actions);
    model.selectedRows.clear();
    renderAll();
  }

  async function applyChanges() {
    if (!isDirty() || busy) return;
    const changes = model.operations.filter((operation) => operation.action === "applied").length;
    const summary = `${model.rows.length} rows, ${model.columns.length} columns, ${changes} edit operation(s). The original uploaded dataset will remain available under its original dataset ID.`;
    if (!window.confirm(`Apply these dataset changes?\n\n${summary}`)) return;
    busy = true;
    setStatus("Uploading the modified CSV once and refreshing its dataset ID…");
    renderHistory();
    try {
      const base = filename.replace(/\.[^.]+$/, "") || "dataset";
      const file = new File([datasetToCsv(model)], `${base}_edited.csv`, { type: "text/csv;charset=utf-8" });
      const uploaded = await uploadDataset(file, paradigm);
      if (typeof uploaded?.dataset_id !== "string" || !uploaded.dataset_id.trim() ||
          !Array.isArray(uploaded.columns) || !uploaded.columns.length ||
          uploaded.columns.some((column) => typeof column?.name !== "string")) {
        throw new Error("The server did not return the saved dataset. Your edits are still available. Try applying them again.");
      }
      activeId = uploaded.dataset_id;
      preview = uploaded;
      filename = uploaded.filename || file.name;
      model.undo = []; model.redo = []; model.historyBytes = 0; model.hasUnundoableChanges = false;
      model.operations.push({ label: `Applied dataset as ${activeId}`, timestamp: new Date().toISOString(), action: "committed" });
      model.operations = model.operations.slice(-100);
      try { localStorage.setItem(storageKey, JSON.stringify({ activeId, originalId })); } catch { /* Browser storage is optional. */ }
      await onApplied({ preview: uploaded, datasetId: activeId, file, restored: false, original: false, edited: true });
      renderAll();
      setStatus(`Changes applied. The active dataset now has ID ${activeId}; the original ID ${originalId} is preserved.`, "success");
    } catch (error) {
      setStatus(error.message || "Could not apply dataset changes.", "error");
    } finally { busy = false; renderHistory(); }
  }

  function confirmAndRun(label, count, operation) {
    if (!count) return setStatus(`No ${label.toLowerCase()} were found.`, "success");
    if (!window.confirm(`${label}: ${count}. Apply this change to the working dataset? The original upload is preserved.`)) return;
    try { operation(); setStatus(`${label}: ${count} affected. Review the updated quality summary before applying the dataset.`, "success"); }
    catch (error) { setStatus(error.message, "error"); }
  }

  container.addEventListener("click", async (event) => {
    const button = event.target.closest("[data-action]");
    if (!button) return;
    const action = button.dataset.action;
    if (action === "open") return openEditor();
    if (!model) return;
    try {
      if (action === "undo") {
        if (undoDatasetEdit(model)) { model.selectedRows.clear(); selectedCell = null; renderAll(); }
      } else if (action === "redo") {
        if (redoDatasetEdit(model)) { model.selectedRows.clear(); selectedCell = null; renderAll(); }
      } else if (action === "add-row") { appendDatasetRow(model); renderAll(); }
      else if (action === "delete-rows") {
        const indexes = selectedRowsFromVisible();
        if (!indexes.length) return setStatus("Select rows before deleting them.", "error");
        confirmAndRun("Selected rows to delete", indexes.length, () => {
          deleteDatasetRows(model, indexes);
          model.selectedRows.clear(); selectedCell = null; renderAll();
        });
      } else if (action === "add-column") {
        const name = window.prompt("New column name");
        if (name !== null) { addDatasetColumn(model, name); renderAll(); }
      } else if (action === "rename-column") {
        const index = selectedColumnIndex(), current = model.columns[index]?.name;
        const name = window.prompt("New column name", current);
        if (name !== null) { renameDatasetColumn(model, index, name); renderAll(); }
      } else if (action === "delete-column") {
        const index = selectedColumnIndex(), column = model.columns[index];
        if (!column) return;
        if (window.confirm(`Delete column "${column.name}" and its ${model.rows.length} values? The original upload is preserved.`)) {
          deleteDatasetColumn(model, index); selectedCell = null; renderAll();
        }
      } else if (action === "move-left" || action === "move-right") {
        const from = Number(find("move-column").value);
        if (moveDatasetColumn(model, from, from + (action === "move-left" ? -1 : 1))) { selectedCell = null; renderAll(); }
      } else if (action === "bulk-edit") {
        const indexes = selectedRowsFromVisible(), column = Number(find("bulk-column").value);
        if (!indexes.length) return setStatus("Select rows before bulk editing.", "error");
        const value = scalarForType(find("bulk-value").value, model.columns[column].type);
        mutate(`Bulk edit ${indexes.length} row(s)`, indexes.map((row) => ({ type: "cell", row, column, before: model.rows[row][column], after: value })).filter((item) => !Object.is(item.before, item.after)));
      } else if (action === "convert-type") {
        convertDatasetColumn(model, selectedColumnIndex(), find("editor-type").value);
        renderAll();
      } else if (action === "replace-missing") {
        const column = selectedColumnIndex(), replacement = scalarForType(find("missing-value").value, model.columns[column].type);
        const rows = model.rows.map((row, index) => ({ row, index })).filter(({ row }) => row[column] == null || row[column] === "");
        confirmAndRun("Missing cells to replace", rows.length, () => mutate(`Replace missing values in ${model.columns[column].name}`, rows.map(({ row, index }) => ({ type: "cell", row: index, column, before: row[column], after: replacement }))));
      } else if (action === "replace-values") {
        const column = selectedColumnIndex();
        const from = scalarForType(find("replace-from").value, model.columns[column].type);
        const to = scalarForType(find("replace-to").value, model.columns[column].type);
        const matches = model.rows.map((row, index) => ({ row, index })).filter(({ row }) => Object.is(row[column], from) || String(row[column]) === find("replace-from").value);
        confirmAndRun("Matching cells to replace", matches.length, () => mutate(`Replace values in ${model.columns[column].name}`, matches.map(({ row, index }) => ({ type: "cell", row: index, column, before: row[column], after: to }))));
      } else if (action === "trim" || action === "normalize-text") {
        const normalize = action === "normalize-text";
        const actions = [];
        model.rows.forEach((row, rowIndex) => row.forEach((value, columnIndex) => {
          if (typeof value !== "string") return;
          const after = normalize ? value.trim().replace(/\s+/g, " ").toLocaleLowerCase() : value.trim();
          if (after !== value) actions.push({ type: "cell", row: rowIndex, column: columnIndex, before: value, after });
        }));
        confirmAndRun("Text cells to change", actions.length, () => mutate(normalize ? "Normalize categorical text" : "Trim whitespace", actions));
      } else if (action === "remove-duplicates") {
        const quality = datasetQuality(model);
        confirmAndRun("Duplicate rows to remove", quality.duplicateRows, () => { removeDuplicateDatasetRows(model); model.selectedRows.clear(); selectedCell = null; renderAll(); });
      } else if (action === "remove-missing-rows") {
        const count = model.rows.filter((row) => row.some((value) => value == null || value === "")).length;
        confirmAndRun("Rows containing missing values", count, () => { removeMissingDatasetRows(model); model.selectedRows.clear(); selectedCell = null; renderAll(); });
      } else if (action === "remove-missing-columns") {
        const columns = model.columns.map((column, index) => ({ column, index })).filter(({ index }) => model.rows.some((row) => row[index] == null || row[index] === ""));
        confirmAndRun("Columns containing missing values", columns.length, () => {
          for (const { index } of columns.sort((a, b) => b.index - a.index)) if (model.columns.length > 1) deleteDatasetColumn(model, index);
          model.selectedRows.clear(); selectedCell = null;
          renderAll();
        });
      } else if (action === "discard") {
        if (!isDirty() || !window.confirm("Discard all unapplied changes and reload the active dataset?")) return;
        busy = true; await reloadDataset(activeId); setStatus("Unapplied changes discarded.", "success");
      } else if (action === "restore") {
        if (!originalId || originalId === activeId && !isDirty()) return setStatus("The active dataset is already the original version.");
        if (!window.confirm("Restore the original uploaded dataset and make its original dataset ID active?")) return;
        busy = true; await reloadDataset(originalId, true); setStatus("Original dataset restored. The modified dataset remains stored under its own ID.", "success");
      } else if (action === "apply") await applyChanges();
      else if (action === "export-csv") downloadText(datasetToCsv(model), `${filename.replace(/\.[^.]+$/, "")}_edited.csv`, "text/csv;charset=utf-8");
      else if (action === "quality-json") downloadText(JSON.stringify({ filename, dataset_id: activeId, quality: datasetQuality(model, getTargetColumn()) }, null, 2), "dataset_quality.json", "application/json;charset=utf-8");
      else if (action === "quality-csv") downloadText(datasetToQualityCsv(datasetQuality(model, getTargetColumn())), "dataset_quality.csv", "text/csv;charset=utf-8");
      else if (action === "history-json") downloadText(JSON.stringify({ dataset_id: activeId, original_dataset_id: originalId, operations: model.operations }, null, 2), "dataset_cleaning_history.json", "application/json;charset=utf-8");
    } catch (error) { setStatus(error.message || "The dataset operation failed.", "error"); }
    finally { busy = false; renderHistory(); }
  });

  container.addEventListener("change", (event) => {
    if (!model) return;
    const target = event.target;
    try {
      if (target.matches("[data-cell-row]")) {
        const row = Number(target.dataset.cellRow), column = Number(target.dataset.cellColumn);
        selectedCell = { row, column };
        setDatasetCell(model, row, column, scalarForType(target.value, model.columns[column].type));
        renderAll();
      } else if (target.matches("[data-type-column]")) {
        convertDatasetColumn(model, Number(target.dataset.typeColumn), target.value); renderAll();
      } else if (target === find("clean-column")) {
        find("editor-type").value = model.columns[Number(target.value)]?.type || "categorical";
      }
    } catch (error) { setStatus(error.message || "Invalid value.", "error"); renderAll(); }
    renderHistory();
  });

  container.addEventListener("copy", (event) => {
    if (!model || !event.clipboardData) return;
    const rows = selectedRowsFromVisible();
    const text = rows.length ? [model.columns.map((column) => column.name), ...rows.map((row) => model.rows[row].map((value) => value ?? ""))].map((row) => row.join("\t")).join("\r\n")
      : selectedCell ? String(model.rows[selectedCell.row]?.[selectedCell.column] ?? "") : "";
    if (!text) return;
    event.clipboardData.setData("text/plain", text); event.preventDefault();
  });

  container.addEventListener("paste", (event) => {
    if (!model || !selectedCell || !event.clipboardData) return;
    const text = event.clipboardData.getData("text/plain");
    if (!text.includes("\t") && !text.includes("\n")) return;
    const grid = text.replace(/\r/g, "").replace(/\n$/, "").split("\n").map((line) => line.split("\t"));
    if (selectedCell.row + grid.length > model.rows.length || selectedCell.column + Math.max(...grid.map((row) => row.length)) > model.columns.length) {
      event.preventDefault(); setStatus("Paste would extend beyond existing rows or columns. Add rows or columns first.", "error"); return;
    }
    const actions = [];
    grid.forEach((row, rowOffset) => row.forEach((value, columnOffset) => {
      const rowIndex = selectedCell.row + rowOffset, columnIndex = selectedCell.column + columnOffset;
      const before = model.rows[rowIndex][columnIndex], after = scalarForType(value, model.columns[columnIndex].type);
      if (!Object.is(before, after)) actions.push({ type: "cell", row: rowIndex, column: columnIndex, before, after });
    }));
    event.preventDefault();
    try { mutate(`Paste ${grid.length} row(s)`, actions); setStatus(`Pasted ${grid.length} row(s) locally; no request was sent.`, "success"); }
    catch (error) { setStatus(error.message, "error"); }
  });

  container.addEventListener("focusin", (event) => {
    if (event.target.matches("[data-cell-row]")) selectedCell = { row: Number(event.target.dataset.cellRow), column: Number(event.target.dataset.cellColumn) };
  });

  container.addEventListener("click", async (event) => {
    const refresh = event.target.closest('[data-action="refresh-storage"]');
    if (refresh) { await refreshStorage(); return; }
    const use = event.target.closest("[data-use-dataset]");
    if (use) {
      if (isDirty() && !window.confirm("The editor has unapplied changes. Select another dataset?")) return;
      use.disabled = true;
      try {
        const datasetId = use.dataset.useDataset;
        const selected = await getDataset(datasetId, paradigm);
        await onApplied({ preview: selected, datasetId, file: null, restored: true });
        model = null; preview = null; activeId = null; originalId = null;
        find("workspace").classList.add("hidden");
        setStatus("Saved dataset selected.", "success");
      } catch (error) { setStatus(error.message || "Could not select the saved dataset.", "error"); }
      finally { use.disabled = false; }
      return;
    }
    const edit = event.target.closest("[data-edit-dataset]");
    if (edit) {
      if (isDirty() && !window.confirm("The editor has unapplied changes. Load this saved dataset and discard those browser-only edits?")) return;
      edit.disabled = true;
      try {
        const datasetId = edit.dataset.editDataset;
        const payload = await fetchEditorData(datasetId);
        await onApplied({ preview: payload.preview, datasetId, file: null, restored: true });
        restorePersistedOrigin(datasetId);
        model = createDatasetModel(payload.editor_data);
        preview = payload.preview;
        filename = payload.filename || "dataset.csv";
        selectedCell = null;
        find("workspace").classList.remove("hidden");
        renderAll();
        setStatus(`Loaded all ${model.rows.length.toLocaleString()} rows for editing.`, "success");
      } catch (error) { setStatus(datasetEditorRequestError(error).message || "Could not open this dataset for editing.", "error"); }
      finally { edit.disabled = false; }
      return;
    }
    const button = event.target.closest("[data-delete-dataset]");
    if (!button) return;
    const datasetId = button.dataset.deleteDataset;
    const isCurrent = datasetId === getDatasetId();
    if (!window.confirm(`Delete this saved dataset from server storage?\n\nSaved experiments may keep their results, but cannot be rerun from this dataset. Any browser page selecting it will need another dataset. ${isCurrent ? "This is the currently selected dataset." : ""}`)) return;
    button.disabled = true;
    try {
      await deleteSavedDataset(datasetId);
      if (isCurrent) options.onDeleted?.(datasetId);
      setStatus("Dataset deleted. Saved experiment result history was not changed.", "success");
      await refreshStorage();
    } catch (error) {
      setStatus(error.message || "Could not delete the dataset.", "error");
      await refreshStorage();
    }
  });

  void refreshStorage();

  return {
    openEditor,
    hasUnsavedChanges: isDirty,
    refreshDatasetState() {
      void refreshStorage();
      const datasetId = getDatasetId();
      if (!datasetId && model) {
        model = null; preview = null; activeId = null; originalId = null;
        find("workspace").classList.add("hidden");
        setStatus("Upload a tabular dataset to open the editor.");
        return;
      }
      if (datasetId && datasetId !== activeId && model) {
        model = null; preview = null; activeId = null; originalId = null;
        find("workspace").classList.add("hidden");
        setStatus("The active dataset changed. Open the editor to load its full contents.");
      }
    },
    refreshQuality() { if (model) renderQuality(); },
  };
}
