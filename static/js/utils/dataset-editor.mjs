export const EDITOR_LIMITS = Object.freeze({
  rows: 2000,
  columns: 30,
  cells: 60000,
  historyEntries: 30,
  historyBytes: 4 * 1024 * 1024,
  pageSize: 25,
});

export function validateDatasetEditorResponse(payload, expectedDatasetId) {
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
    throw new Error("The server returned malformed editor data. Close the editor and try again.");
  }
  const editorData = payload.editor_data;
  if (!editorData) {
    if (payload.columns || payload.sample || payload.statistics) {
      throw new Error("The server returned a bounded preview instead of complete editor data. Restart MLBench with the current project source, then reopen the editor. Preview rows were not substituted.");
    }
    throw new Error("The server response is missing complete editor data. Upload this dataset again on the current learning page, then reopen the editor.");
  }
  if (payload.dataset_id !== expectedDatasetId) {
    throw new Error("The server returned data for a different dataset ID. Reload the current dataset before opening the editor.");
  }
  if (!Array.isArray(editorData.columns) || !editorData.columns.length || editorData.columns.some((name) => typeof name !== "string" || !name.trim()) ||
      !Array.isArray(editorData.rows) || editorData.rows.some((row) => !Array.isArray(row) || row.length !== editorData.columns.length) ||
      !payload.preview || typeof payload.preview !== "object") {
    throw new Error("The server returned incomplete or malformed editor data. The editor requires named columns, complete rows, and a preview summary.");
  }
  if (editorData.rows.length > EDITOR_LIMITS.rows || editorData.columns.length > EDITOR_LIMITS.columns || editorData.rows.length * editorData.columns.length > EDITOR_LIMITS.cells) {
    throw new Error(`This dataset exceeds browser editor limits (${EDITOR_LIMITS.rows.toLocaleString()} rows, ${EDITOR_LIMITS.columns} columns, ${EDITOR_LIMITS.cells.toLocaleString()} cells). Use the bounded preview or a smaller dataset.`);
  }
  const expectedRows = payload.preview.total_rows ?? payload.preview.rows;
  const expectedColumns = payload.preview.total_columns ?? payload.preview.columns?.length;
  if ((Number.isInteger(expectedRows) && editorData.rows.length !== expectedRows) ||
      (Number.isInteger(expectedColumns) && editorData.columns.length !== expectedColumns)) {
    throw new Error(`The server response is incomplete (${editorData.rows.length}/${expectedRows ?? "?"} rows, ${editorData.columns.length}/${expectedColumns ?? "?"} columns). Re-upload the dataset on this page and try again.`);
  }
  return payload;
}

export function datasetEditorRequestError(error) {
  if (error?.status === 404) return new Error("This dataset has expired or belongs to another learning page. Upload it again on this page, then reopen the editor.");
  if (error?.status === 413) return new Error(error.message || "This dataset exceeds the browser editor limits. Use the preview or a smaller dataset.");
  if (error?.status >= 500) return new Error("The server failed while loading complete editor data. Retry once the local MLBench server is healthy.");
  return error;
}

const isMissing = (value) => value === null || value === undefined || value === "";
const copyRow = (row) => [...row];

function inferredType(values) {
  const present = values.filter((value) => !isMissing(value));
  if (present.length && present.every((value) => typeof value === "boolean")) return "boolean";
  if (present.length && present.every((value) => typeof value === "number" && Number.isFinite(value))) return "numeric";
  if (present.length && present.every((value) => typeof value === "string" && /^\d{4}-\d{2}-\d{2}(?:T.*)?$/.test(value) && Number.isFinite(Date.parse(value)))) return "date";
  return "categorical";
}

export function createDatasetModel(payload) {
  const columns = payload?.columns;
  const rows = payload?.rows;
  if (!Array.isArray(columns) || !Array.isArray(rows)) throw new Error("The complete dataset response is invalid.");
  if (rows.length > EDITOR_LIMITS.rows || columns.length > EDITOR_LIMITS.columns || rows.length * columns.length > EDITOR_LIMITS.cells) {
    throw new Error(`Editing is limited to ${EDITOR_LIMITS.rows.toLocaleString()} rows, ${EDITOR_LIMITS.columns} columns, and ${EDITOR_LIMITS.cells.toLocaleString()} cells per dataset.`);
  }
  const names = columns.map(String);
  if (new Set(names).size !== names.length || names.some((name) => !name.trim())) throw new Error("Dataset column names must be unique and non-empty to edit this file.");
  if (rows.some((row) => !Array.isArray(row) || row.length !== names.length)) throw new Error("Dataset rows do not match the column count.");
  return {
    columns: names.map((name, index) => ({ name, type: inferredType(rows.map((row) => row[index])) })),
    rows: rows.map(copyRow),
    undo: [],
    redo: [],
    historyBytes: 0,
    hasUnundoableChanges: false,
    operations: [],
    selectedRows: new Set(),
  };
}

function applyAction(model, action, forward) {
  const value = forward ? action.after : action.before;
  switch (action.type) {
    case "cell": model.rows[action.row][action.column] = value; break;
    case "insert_row":
      if (forward) model.rows.splice(action.index, 0, copyRow(action.row));
      else model.rows.splice(action.index, 1);
      break;
    case "remove_row":
      if (forward) model.rows.splice(action.index, 1);
      else model.rows.splice(action.index, 0, copyRow(action.row));
      break;
    case "insert_column":
      if (forward) {
        model.columns.splice(action.index, 0, { ...action.column });
        model.rows.forEach((row, index) => row.splice(action.index, 0, action.values[index]));
      } else {
        model.columns.splice(action.index, 1);
        model.rows.forEach((row) => row.splice(action.index, 1));
      }
      break;
    case "delete_column":
      if (forward) {
        model.columns.splice(action.index, 1);
        model.rows.forEach((row) => row.splice(action.index, 1));
      } else {
        model.columns.splice(action.index, 0, { ...action.column });
        model.rows.forEach((row, index) => row.splice(action.index, 0, action.values[index]));
      }
      break;
    case "rename_column": model.columns[action.index].name = value; break;
    case "column_type": model.columns[action.index].type = value; break;
    case "move_column": {
      const from = forward ? action.from : action.to;
      const to = forward ? action.to : action.from;
      const [column] = model.columns.splice(from, 1);
      model.columns.splice(to, 0, column);
      model.rows.forEach((row) => {
        const [cell] = row.splice(from, 1);
        row.splice(to, 0, cell);
      });
      break;
    }
    default: throw new Error(`Unsupported dataset edit: ${action.type}`);
  }
}

function estimateBytes(value) {
  try { return new TextEncoder().encode(JSON.stringify(value)).length; }
  catch { return EDITOR_LIMITS.historyBytes + 1; }
}

export function applyDatasetEdit(model, label, actions) {
  if (!actions.length) return false;
  const operation = { label, actions, timestamp: new Date().toISOString() };
  const bytes = estimateBytes(operation);
  if (bytes > EDITOR_LIMITS.historyBytes) throw new Error("This edit is too large to keep safely in undo history. Apply smaller changes or export a copy first.");
  actions.forEach((action) => applyAction(model, action, true));
  model.undo.push(operation);
  model.operations.push({ label, timestamp: operation.timestamp, action: "applied" });
  model.operations = model.operations.slice(-100);
  model.historyBytes += bytes;
  model.redo = [];
  while (model.undo.length > EDITOR_LIMITS.historyEntries || model.historyBytes > EDITOR_LIMITS.historyBytes) {
    const removed = model.undo.shift();
    model.historyBytes -= estimateBytes(removed);
    model.hasUnundoableChanges = true;
  }
  return true;
}

export function undoDatasetEdit(model) {
  const operation = model.undo.pop();
  if (!operation) return false;
  [...operation.actions].reverse().forEach((action) => applyAction(model, action, false));
  model.historyBytes -= estimateBytes(operation);
  model.redo.push(operation);
  model.operations.push({ label: operation.label, timestamp: new Date().toISOString(), action: "undone" });
  model.operations = model.operations.slice(-100);
  return true;
}

export function redoDatasetEdit(model) {
  const operation = model.redo.pop();
  if (!operation) return false;
  operation.actions.forEach((action) => applyAction(model, action, true));
  const bytes = estimateBytes(operation);
  model.undo.push(operation);
  model.operations.push({ label: operation.label, timestamp: new Date().toISOString(), action: "redone" });
  model.operations = model.operations.slice(-100);
  model.historyBytes += bytes;
  while (model.undo.length > EDITOR_LIMITS.historyEntries || model.historyBytes > EDITOR_LIMITS.historyBytes) {
    const removed = model.undo.shift();
    model.historyBytes -= estimateBytes(removed);
    model.hasUnundoableChanges = true;
  }
  return true;
}

export function setDatasetCell(model, row, column, value) {
  if (!Number.isInteger(row) || row < 0 || row >= model.rows.length) throw new Error("The selected row no longer exists.");
  if (!Number.isInteger(column) || column < 0 || column >= model.columns.length) throw new Error("The selected column no longer exists.");
  const before = model.rows[row][column];
  if (Object.is(before, value)) return false;
  return applyDatasetEdit(model, "Edit cell", [{ type: "cell", row, column, before, after: value }]);
}

export function appendDatasetRow(model, values = []) {
  if (model.rows.length >= EDITOR_LIMITS.rows || (model.rows.length + 1) * model.columns.length > EDITOR_LIMITS.cells) throw new Error("The browser editing row/cell limit has been reached.");
  const row = model.columns.map((_, index) => values[index] ?? null);
  return applyDatasetEdit(model, "Add row", [{ type: "insert_row", index: model.rows.length, row }]);
}

export function deleteDatasetRows(model, indexes) {
  const actions = [...new Set(indexes)].filter((index) => index >= 0 && index < model.rows.length).sort((a, b) => b - a)
    .map((index) => ({ type: "remove_row", index, row: copyRow(model.rows[index]) }));
  if (!actions.length) return false;
  const operation = { label: `Delete ${actions.length} row(s)`, actions, timestamp: new Date().toISOString() };
  const bytes = estimateBytes(operation);
  if (bytes > EDITOR_LIMITS.historyBytes) throw new Error("Those rows are too large to preserve safely in undo history.");
  actions.forEach((action) => model.rows.splice(action.index, 1));
  model.operations.push({ label: operation.label, timestamp: operation.timestamp, action: "applied" });
  model.operations = model.operations.slice(-100);
  model.undo.push(operation); model.historyBytes += bytes; model.redo = [];
  while (model.undo.length > EDITOR_LIMITS.historyEntries || model.historyBytes > EDITOR_LIMITS.historyBytes) {
    model.historyBytes -= estimateBytes(model.undo.shift());
    model.hasUnundoableChanges = true;
  }
  return true;
}

export function addDatasetColumn(model, name, type = "categorical") {
  const clean = String(name || "").trim();
  if (!clean || model.columns.some((column) => column.name === clean)) throw new Error("Choose a unique, non-empty column name.");
  if (!["numeric", "categorical", "boolean", "date"].includes(type)) throw new Error("Choose a supported data type.");
  if (model.columns.length >= EDITOR_LIMITS.columns || (model.columns.length + 1) * model.rows.length > EDITOR_LIMITS.cells) throw new Error("The browser editing column/cell limit has been reached.");
  const values = model.rows.map(() => null);
  return applyDatasetEdit(model, `Add column ${clean}`, [{ type: "insert_column", index: model.columns.length, column: { name: clean, type }, values }]);
}

export function deleteDatasetColumn(model, index) {
  if (model.columns.length <= 1) throw new Error("A dataset must keep at least one column.");
  if (!model.columns[index]) throw new Error("The selected column no longer exists.");
  const values = model.rows.map((row) => row[index]);
  return applyDatasetEdit(model, `Delete column ${model.columns[index].name}`, [{
    type: "delete_column", index, column: { ...model.columns[index] }, values,
  }]);
}

export function renameDatasetColumn(model, index, name) {
  const clean = String(name || "").trim();
  if (!clean || model.columns.some((column, columnIndex) => columnIndex !== index && column.name === clean)) throw new Error("Choose a unique, non-empty column name.");
  const before = model.columns[index]?.name;
  if (before === undefined) throw new Error("The selected column no longer exists.");
  return applyDatasetEdit(model, `Rename ${before}`, [{ type: "rename_column", index, before, after: clean }]);
}

export function moveDatasetColumn(model, from, to) {
  if (from < 0 || from >= model.columns.length || to < 0 || to >= model.columns.length || from === to) return false;
  return applyDatasetEdit(model, `Move column ${model.columns[from].name}`, [{ type: "move_column", from, to }]);
}

export function convertDatasetColumn(model, index, type) {
  if (!["numeric", "categorical", "boolean", "date"].includes(type)) throw new Error("Choose a supported data type.");
  const column = model.columns[index];
  if (!column) throw new Error("The selected column no longer exists.");
  const actions = [];
  let invalid = 0;
  model.rows.forEach((row, rowIndex) => {
    const before = row[index];
    if (isMissing(before)) return;
    let after;
    if (type === "numeric") {
      after = Number(before);
      if (!Number.isFinite(after)) { invalid += 1; return; }
    } else if (type === "boolean") {
      const value = String(before).trim().toLowerCase();
      if (["true", "1", "yes"].includes(value)) after = true;
      else if (["false", "0", "no"].includes(value)) after = false;
      else { invalid += 1; return; }
    } else if (type === "date") {
      const date = new Date(before);
      if (!Number.isFinite(date.getTime())) { invalid += 1; return; }
      after = date.toISOString();
    } else after = String(before);
    if (!Object.is(before, after)) actions.push({ type: "cell", row: rowIndex, column: index, before, after });
  });
  if (invalid) throw new Error(`${invalid} value(s) cannot be converted to ${type}. No cells were changed.`);
  if (column.type !== type) actions.push({ type: "column_type", index, before: column.type, after: type });
  return applyDatasetEdit(model, `Convert ${column.name} to ${type}`, actions);
}

export function replaceDatasetCells(model, rowIndexes, columnIndex, from, to) {
  const actions = [];
  for (const rowIndex of rowIndexes) {
    const before = model.rows[rowIndex]?.[columnIndex];
    if (Object.is(before, from)) actions.push({ type: "cell", row: rowIndex, column: columnIndex, before, after: to });
  }
  return applyDatasetEdit(model, `Replace ${actions.length} value(s)`, actions);
}

export function removeMissingDatasetRows(model) {
  const rows = model.rows.map((row, index) => ({ row, index })).filter(({ row }) => row.some(isMissing));
  return deleteDatasetRows(model, rows.map(({ index }) => index));
}

export function removeDuplicateDatasetRows(model) {
  const seen = new Set();
  const duplicateIndexes = [];
  model.rows.forEach((row, index) => {
    const key = JSON.stringify(row);
    if (seen.has(key)) duplicateIndexes.push(index);
    else seen.add(key);
  });
  return deleteDatasetRows(model, duplicateIndexes);
}

export function datasetQuality(model, targetColumn = null, task = "classification") {
  const rowCount = model.rows.length;
  const columnCount = model.columns.length;
  const targetIndex = model.columns.findIndex((column) => column.name === targetColumn);
  const columns = model.columns.map((column, index) => {
    const values = model.rows.map((row) => row[index]);
    const present = values.filter((value) => !isMissing(value));
    const valueCounts = new Map();
    for (const value of present) {
      const key = `${typeof value}:${String(value)}`;
      valueCounts.set(key, (valueCounts.get(key) || 0) + 1);
    }
    const unique = new Set(valueCounts.keys());
    let invalid = 0;
    let outlierIqr = 0;
    let outlierZ = 0;
    const numeric = column.type === "numeric" ? present.map(Number).filter(Number.isFinite) : [];
    if (column.type === "numeric") {
      numeric.sort((a, b) => a - b);
      invalid = present.length - numeric.length;
      if (numeric.length) {
        const quantile = (q) => {
          const point = (numeric.length - 1) * q;
          const low = Math.floor(point), high = Math.ceil(point);
          return numeric[low] + (numeric[high] - numeric[low]) * (point - low);
        };
        const q1 = quantile(0.25), q3 = quantile(0.75), iqr = q3 - q1;
        outlierIqr = numeric.filter((value) => value < q1 - 1.5 * iqr || value > q3 + 1.5 * iqr).length;
        const mean = numeric.reduce((sum, value) => sum + value, 0) / numeric.length;
        const sd = Math.sqrt(numeric.reduce((sum, value) => sum + (value - mean) ** 2, 0) / numeric.length);
        outlierZ = sd ? numeric.filter((value) => Math.abs((value - mean) / sd) > 3).length : 0;
      }
    } else if (column.type === "boolean") {
      invalid = present.filter((value) => typeof value !== "boolean").length;
    } else if (column.type === "date") {
      invalid = present.filter((value) => !Number.isFinite(new Date(value).getTime())).length;
    }
    const uniqueCount = unique.size;
    const uniqueRatio = uniqueCount / Math.max(1, present.length);
    const dominantRatio = present.length ? Math.max(0, ...valueCounts.values()) / present.length : 0;
    const identifierName = /(^|[\s_-])(id|identifier|uuid|key)([\s_-]|$)/i.test(column.name);
    const sequence = present.map(Number);
    const sequentialInteger = column.type === "numeric" && present.length >= 3 && present.length === rowCount && numeric.length === present.length &&
      numeric.every(Number.isInteger) && uniqueCount === rowCount &&
      (sequence.every((value, position) => value === sequence[0] + position) ||
        sequence.every((value, position) => value === sequence[0] - position));
    const isTarget = index === targetIndex;
    const identifier = !isTarget && (identifierName || sequentialInteger);
    const identifierEvidence = isTarget ? "selected_target" : identifierName ? "identifier_name" :
      sequentialInteger ? "sequential_integer" :
        column.type === "numeric" && uniqueRatio >= 0.98 ? "continuous_numeric_measurement" :
          column.type === "categorical" && uniqueRatio >= 0.98 ? "unique_categorical_ambiguous" : "insufficient_evidence";
    const identifierReason = isTarget ? "Selected target columns are not flagged as input identifiers." :
      identifierName ? "The column name explicitly indicates an identifier." :
        sequentialInteger ? "Values form a unique sequential integer series in row order." :
          identifierEvidence === "continuous_numeric_measurement" ? "High numeric uniqueness alone is insufficient evidence that this is an identifier." :
            identifierEvidence === "unique_categorical_ambiguous" ? "The categorical values are nearly unique; inspect their meaning before treating this as an identifier." :
              "Available name, type, and value patterns do not provide enough evidence to identify this column.";
    return {
      name: column.name, type: column.type, missing: rowCount - present.length,
      missingPercent: rowCount ? ((rowCount - present.length) / rowCount) * 100 : 0,
      unique: uniqueCount, uniqueRatio, constant: present.length > 0 && uniqueCount <= 1,
      identifier, identifierEvidence, identifierReason,
      highCardinality: column.type === "categorical" && uniqueCount >= 20 && uniqueRatio >= 0.5,
      nearConstant: present.length >= 20 && uniqueCount > 1 && dominantRatio >= 0.95,
      dominantRatio,
      invalid, outlierIqr, outlierZ,
    };
  });
  const duplicates = new Set();
  const seen = new Set();
  model.rows.forEach((row, index) => {
    const key = JSON.stringify(row);
    if (seen.has(key)) duplicates.add(index);
    else seen.add(key);
  });
  let classDistribution = null;
  let targetStatistics = null;
  const leakageWarnings = [];
  if (targetIndex >= 0) {
    if (task === "classification") {
      const counts = new Map();
      for (const row of model.rows) if (!isMissing(row[targetIndex])) counts.set(String(row[targetIndex]), (counts.get(String(row[targetIndex])) || 0) + 1);
      const ordered = [...counts.entries()].sort((a, b) => b[1] - a[1]);
      classDistribution = { classes: ordered.slice(0, 20).map(([label, count]) => ({ label, count })), imbalanceRatio: ordered.length && ordered.at(-1)[1] ? ordered[0][1] / ordered.at(-1)[1] : null, truncated: ordered.length > 20 };
    } else if (task === "regression") {
      const presentTargetValues = model.rows.map((row) => row[targetIndex]).filter((value) => !isMissing(value));
      const values = presentTargetValues.filter((value) => typeof value !== "boolean" && Number.isFinite(Number(value))).map(Number);
      const sorted = [...values].sort((a, b) => a - b);
      const quantile = (fraction) => {
        if (!sorted.length) return null;
        const position = (sorted.length - 1) * fraction;
        const low = Math.floor(position), high = Math.ceil(position);
        return sorted[low] + (sorted[high] - sorted[low]) * (position - low);
      };
      const mean = values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
      targetStatistics = { valid_count: values.length, missing_count: rowCount - presentTargetValues.length,
        invalid_count: presentTargetValues.length - values.length,
        minimum: sorted.length ? sorted[0] : null, maximum: sorted.length ? sorted.at(-1) : null,
        mean, median: quantile(0.5), standard_deviation: values.length > 1
          ? Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (values.length - 1)) : null };
    }
    for (let index = 0; index < model.columns.length; index += 1) {
      if (index === targetIndex) continue;
      if (model.rows.every((row) => Object.is(row[index], row[targetIndex]))) leakageWarnings.push(`${model.columns[index].name} exactly duplicates the selected target; verify that it is not target leakage.`);
      else if (/target|label|outcome|result/i.test(model.columns[index].name)) leakageWarnings.push(`${model.columns[index].name} has a target-like name; inspect it for possible leakage.`);
    }
  }
  return {
    rows: rowCount, columns: columnCount,
    typeCounts: Object.fromEntries(["numeric", "categorical", "boolean", "date"].map((type) => [type, model.columns.filter((column) => column.type === type).length])),
    duplicateRows: duplicates.size,
    columnsQuality: columns,
    constantColumns: columns.filter((column) => column.constant).map((column) => column.name),
    identifierColumns: columns.filter((column) => column.identifier).map((column) => column.name),
    highCardinalityColumns: columns.filter((column) => column.highCardinality).map((column) => column.name),
    nearConstantColumns: columns.filter((column) => column.nearConstant).map((column) => column.name),
    invalidColumns: columns.filter((column) => column.invalid).map((column) => ({ name: column.name, count: column.invalid })),
    classDistribution, targetStatistics, leakageWarnings,
  };
}

export function datasetToCsv(model) {
  const quote = (value) => `"${String(value ?? "").replaceAll('"', '""')}"`;
  return [model.columns.map((column) => quote(column.name)).join(","), ...model.rows.map((row) => row.map(quote).join(","))].join("\r\n");
}

export function datasetToQualityCsv(quality) {
  const fields = ["name", "type", "missing", "missing_percent", "unique", "constant", "near_constant", "dominant_value_ratio", "potential_identifier", "identifier_evidence", "identifier_reason", "high_cardinality", "invalid", "iqr_outliers", "zscore_outliers"];
  const quote = (value) => `"${String(value ?? "").replaceAll('"', '""')}"`;
  return [fields.map(quote).join(","), ...quality.columnsQuality.map((column) => [column.name, column.type, column.missing, column.missingPercent, column.unique, column.constant, column.nearConstant, column.dominantRatio, column.identifier, column.identifierEvidence, column.identifierReason, column.highCardinality, column.invalid, column.outlierIqr, column.outlierZ].map(quote).join(","))].join("\r\n");
}
