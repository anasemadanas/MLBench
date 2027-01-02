import assert from "node:assert/strict";
import test from "node:test";
import { readFile } from "node:fs/promises";
import {
  EDITOR_LIMITS, addDatasetColumn, appendDatasetRow, convertDatasetColumn, createDatasetModel,
  datasetQuality, datasetToCsv, datasetToQualityCsv, deleteDatasetColumn, deleteDatasetRows,
  moveDatasetColumn, removeDuplicateDatasetRows, removeMissingDatasetRows, renameDatasetColumn,
  setDatasetCell, undoDatasetEdit, redoDatasetEdit, validateDatasetEditorResponse, datasetEditorRequestError,
} from "../static/js/utils/dataset-editor.mjs";

const sample = () => createDatasetModel({
  columns: ["x", "group", "target"],
  rows: [[1, " A ", "yes"], [2, "B", "no"], [2, "B", "no"], [null, "C", "no"], [100, "D", "yes"]],
});

test("editor response validation accepts complete data and never substitutes preview rows", () => {
  const payload = { dataset_id: "dataset-123", editor_data: { columns: ["x", "label"], rows: [[1, "a"], [2, "b"]] }, preview: { rows: 2, total_rows: 2, total_columns: 2, columns: [{ name: "x" }, { name: "label" }] } };
  assert.strictEqual(validateDatasetEditorResponse(payload, "dataset-123"), payload);
  assert.throws(() => validateDatasetEditorResponse({ dataset_id: "dataset-123", columns: [{ name: "x" }], sample: [[1]], rows: 2 }, "dataset-123"), /bounded preview instead of complete editor data/);
  assert.throws(() => validateDatasetEditorResponse(payload, "dataset-other"), /different dataset ID/);
  assert.throws(() => validateDatasetEditorResponse({ ...payload, editor_data: { ...payload.editor_data, rows: [[1, "a"]] } }, "dataset-123"), /response is incomplete/);
  assert.throws(() => validateDatasetEditorResponse({ ...payload, editor_data: { columns: ["x"], rows: Array(EDITOR_LIMITS.rows + 1).fill([1]) } }, "dataset-123"), /exceeds browser editor limits/);
});

test("editor GET failures identify expired datasets, size limits, and server outages", () => {
  assert.match(datasetEditorRequestError({ status: 404, message: "missing" }).message, /expired or belongs to another learning page/);
  assert.equal(datasetEditorRequestError({ status: 413, message: "The complete editor data exceeds the 4 MiB response limit." }).message, "The complete editor data exceeds the 4 MiB response limit.");
  assert.match(datasetEditorRequestError({ status: 503, message: "offline" }).message, /server failed while loading complete editor data/);
  const network = new Error("network unavailable");
  assert.strictEqual(datasetEditorRequestError(network), network);
});

test("cells, rows, columns, renames, and order support bounded undo and redo", () => {
  const model = sample();
  setDatasetCell(model, 0, 1, "A");
  assert.equal(model.rows[0][1], "A");
  undoDatasetEdit(model);
  assert.equal(model.rows[0][1], " A ");
  redoDatasetEdit(model);
  assert.equal(model.rows[0][1], "A");

  appendDatasetRow(model, [3, "C", "yes"]);
  assert.equal(model.rows.length, 6);
  undoDatasetEdit(model);
  assert.equal(model.rows.length, 5);

  addDatasetColumn(model, "active", "boolean");
  setDatasetCell(model, 0, 3, true);
  renameDatasetColumn(model, 3, "enabled");
  moveDatasetColumn(model, 3, 0);
  assert.deepEqual(model.columns.map((column) => column.name), ["enabled", "x", "group", "target"]);
  undoDatasetEdit(model);
  undoDatasetEdit(model);
  assert.equal(model.columns[3].name, "active");
  redoDatasetEdit(model);
  assert.equal(model.columns[3].name, "enabled");
  deleteDatasetColumn(model, 3);
  assert.equal(model.columns.length, 3);
  undoDatasetEdit(model);
  assert.equal(model.columns[3].name, "enabled");
  assert.ok(model.undo.length <= EDITOR_LIMITS.historyEntries);
});

test("type conversion validates all values before changing any cell", () => {
  const model = sample();
  model.columns[1].type = "categorical";
  assert.throws(() => convertDatasetColumn(model, 1, "numeric"), /cannot be converted to numeric/);
  assert.equal(model.columns[1].type, "categorical");
  assert.equal(model.rows[0][1], " A ");
  convertDatasetColumn(model, 2, "categorical");
  assert.equal(model.columns[2].type, "categorical");

  const typed = createDatasetModel({ columns: ["value"], rows: [["1"], ["2.5"], [null]] });
  convertDatasetColumn(typed, 0, "numeric");
  assert.deepEqual(typed.rows, [[1], [2.5], [null]]);
  undoDatasetEdit(typed);
  assert.deepEqual(typed.rows, [["1"], ["2.5"], [null]]);
});

test("cell and added-column operations reject invalid coordinates and data types", () => {
  const model = sample();
  assert.throws(() => setDatasetCell(model, 0, 3, "outside"), /selected column no longer exists/);
  assert.throws(() => setDatasetCell(model, -1, 0, "outside"), /selected row no longer exists/);
  assert.throws(() => addDatasetColumn(model, "unsupported", "duration"), /supported data type/);
  assert.equal(model.columns.length, 3);
  assert.deepEqual(model.rows[0], [1, " A ", "yes"]);
});

test("duplicate and missing-value cleaning is explicit and undoable", () => {
  const model = sample();
  assert.equal(datasetQuality(model).duplicateRows, 1);
  removeDuplicateDatasetRows(model);
  assert.equal(model.rows.length, 4);
  undoDatasetEdit(model);
  assert.equal(model.rows.length, 5);
  removeMissingDatasetRows(model);
  assert.equal(model.rows.length, 4);
  undoDatasetEdit(model);
  assert.equal(model.rows.length, 5);
});

test("quality report identifies missing, constant, ID, cardinality, outlier, and leakage warnings", () => {
  const model = createDatasetModel({
    columns: ["record_id", "measure", "constant", "category", "target", "target_copy", "near_constant"],
    rows: Array.from({ length: 30 }, (_, index) => [index + 1, index === 29 ? 1000 : index, "same", `value-${index}`, index % 2 ? "yes" : "no", index % 2 ? "yes" : "no", index ? "common" : "rare"]),
  });
  model.columns[0].type = "numeric";
  model.columns[1].type = "numeric";
  model.columns[2].type = "categorical";
  model.columns[3].type = "categorical";
  model.columns[4].type = "categorical";
  model.columns[5].type = "categorical";
  model.columns[6].type = "categorical";
  const quality = datasetQuality(model, "target");
  assert.equal(quality.rows, 30);
  assert.ok(quality.identifierColumns.includes("record_id"));
  assert.ok(quality.constantColumns.includes("constant"));
  assert.ok(quality.highCardinalityColumns.includes("category"));
  assert.ok(quality.nearConstantColumns.includes("near_constant"));
  assert.equal(quality.columnsQuality.find((column) => column.name === "near_constant").dominantRatio, 29 / 30);
  assert.ok(quality.columnsQuality.find((column) => column.name === "measure").outlierIqr > 0);
  assert.ok(quality.leakageWarnings.some((message) => message.includes("target_copy")));
  assert.equal(quality.classDistribution.classes.length, 2);
  assert.match(datasetToQualityCsv(quality), /"near_constant","dominant_value_ratio"/);
});

test("task-aware target quality uses bounded class counts and numeric regression statistics", () => {
  const classification = createDatasetModel({ columns: ["x", "target"], rows: [[1, "a"], [2, "b"], [3, "a"]] });
  assert.deepEqual(datasetQuality(classification, "target", "classification").classDistribution.classes,
    [{ label: "a", count: 2 }, { label: "b", count: 1 }]);
  assert.equal(datasetQuality(classification, "target", "unsupervised").classDistribution, null);

  const regression = createDatasetModel({ columns: ["x", "target"], rows: [[1, 10], [2, 20], [3, null], [4, "bad"]] });
  regression.columns[1].type = "numeric";
  const quality = datasetQuality(regression, "target", "regression");
  assert.equal(quality.classDistribution, null);
  assert.deepEqual(quality.targetStatistics, {
    valid_count: 2, missing_count: 1, invalid_count: 1, minimum: 10, maximum: 20, mean: 15,
    median: 15, standard_deviation: Math.sqrt(50),
  });
});

test("identifier warnings distinguish sequential IDs, continuous measurements, ambiguous categories, and targets", () => {
  const model = createDatasetModel({
    columns: ["row_number", "measurement", "station_code", "target", "ordinary"],
    rows: Array.from({ length: 12 }, (_, index) => [index + 1, index * index + index / 10, `site-${index}`, `outcome-${index}`, "same"]),
  });
  const quality = datasetQuality(model, "target");
  const byName = Object.fromEntries(quality.columnsQuality.map((column) => [column.name, column]));
  assert.equal(byName.row_number.identifier, true);
  assert.equal(byName.row_number.identifierEvidence, "sequential_integer");
  assert.equal(byName.measurement.identifier, false);
  assert.equal(byName.measurement.identifierEvidence, "continuous_numeric_measurement");
  assert.equal(byName.station_code.identifier, false);
  assert.equal(byName.station_code.identifierEvidence, "unique_categorical_ambiguous");
  assert.equal(byName.target.identifier, false);
  assert.equal(byName.target.identifierEvidence, "selected_target");
  assert.equal(byName.ordinary.identifierEvidence, "insufficient_evidence");
  assert.match(datasetToQualityCsv(quality), /"identifier_evidence","identifier_reason"/);
});

test("CSV export quotes values and the editor module has no request or training path", async () => {
  const model = createDatasetModel({ columns: ["name", "score"], rows: [["A, \"B\"", 1], ["line\nnext", null]] });
  assert.equal(datasetToCsv(model), '"name","score"\r\n"A, ""B""","1"\r\n"line\nnext",""');
  const workspace = await readFile(new URL("../static/js/dataset-workspace.js", import.meta.url), "utf8");
  assert.doesNotMatch(workspace, /\bfetch\s*\(/);
  assert.doesNotMatch(workspace, /XMLHttpRequest|setInterval/);
  assert.match(workspace, /uploadDataset\(file, paradigm\)/);
  assert.match(workspace, /getDataset\(datasetId, paradigm, \{ includeData: true \}\)/);
  assert.equal((workspace.match(/getDataset\(datasetId, paradigm, \{ includeData: true \}\)/g) || []).length, 1);
  assert.equal((workspace.match(/uploadDataset\(file, paradigm\)/g) || []).length, 1);
  assert.match(workspace, /async function openEditor\(\)/);
  assert.match(workspace, /async function applyChanges\(\)/);
  assert.match(workspace, /Edit values directly in the table; use Tab or Shift\+Tab/);
  assert.match(workspace, /getRowId: \(_row, index\) => index/);
  assert.match(workspace, /data-cell-row="\$\{rowIndex\}" data-cell-column="\$\{Number\(column\.key\)\}"/);
  const table = await readFile(new URL("../static/js/data-table.mjs", import.meta.url), "utf8");
  assert.match(table, /const shown = indices\.slice/);
  assert.match(table, /options\.renderCell\(\{ row, rowIndex, rowId: getId\(row, rowIndex\), column, value \}\)/);
  assert.match(workspace, /deleteDatasetRows\(model, indexes\);\s*model\.selectedRows\.clear\(\);\s*selectedCell = null;\s*renderAll\(\);/);
  assert.match(workspace, /undoDatasetEdit\(model\).*?renderAll\(\);/s);
  assert.match(workspace, /appendDatasetRow\(model\); renderAll\(\)/);
  assert.match(workspace, /renameDatasetColumn\(model, index, name\); renderAll\(\)/);
  assert.match(workspace, /moveDatasetColumn\(model, from, from \+ .*?renderAll\(\)/s);
  const styles = await readFile(new URL("../static/css/components.css", import.meta.url), "utf8");
  assert.match(styles, /\.small-input,\.small-select[^\{]*\{[^}]*background:var\(--deep\)[^}]*color:var\(--text\)/s);
  assert.match(styles, /\.secondary-button:hover:not\(:disabled\)/);
  assert.match(styles, /:focus-visible/);
  assert.match(styles, /\.dataset-editor-cell:focus-visible[^\{]*\{[^}]*outline:2px solid var\(--accent\)/s);
  assert.match(styles, /\.small-input:hover:not\(:disabled\),\.small-select:hover:not\(:disabled\)/);
});

test("saved dataset workspace exposes owned load/edit/delete actions and shared dark control styles", async () => {
  const workspace = await readFile(new URL("../static/js/dataset-workspace.js", import.meta.url), "utf8");
  const index = await readFile(new URL("../static/index.html", import.meta.url), "utf8");
  const styles = await readFile(new URL("../static/css/components.css", import.meta.url), "utf8");
  assert.match(workspace, /data-use-dataset/);
  assert.match(workspace, /data-edit-dataset/);
  assert.match(workspace, /data-delete-dataset/);
  assert.match(workspace, /item\.dataset_id === getDatasetId\(\)/);
  assert.match(workspace, /if \(!isDirty\(\) \|\| busy\) return/);
  assert.match(index, /href="\/css\/components\.css"/);
  assert.match(styles, /\.dataset-workspace input:not\(\[type=checkbox\]\):not\(\[type=radio\]\)/);
  assert.match(styles, /\.dataset-workspace select option/);
  assert.match(styles, /\.dataset-workspace .*:focus-visible/);
});
