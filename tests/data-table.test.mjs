import assert from "node:assert/strict";
import test from "node:test";
import { derivePredictionRows, safeCsvCell, tableVisualization } from "../static/js/data-table.mjs";
import { svgForChart } from "../static/js/utils/dashboard-charts.mjs";
import { readFile } from "node:fs/promises";

test("prediction rows preserve source identity and align actual, class probabilities, and decision scores", () => {
  const rows = derivePredictionRows([
    { row: 12, features: { signal: 1.25 }, actual: "yes", prediction: "yes", class_probabilities: { no: 0.1, yes: 0.9 }, decision_scores: { yes: 2.4 } },
    { row: 18, features: { signal: null }, actual: "no", prediction: "yes", class_probabilities: { no: 0.8, yes: 0.2 } },
  ]);
  assert.equal(rows[0].row, 12);
  assert.equal(rows[0]["feature:signal"], 1.25);
  assert.equal(rows[0].actual, "yes");
  assert.equal(rows[0].predicted, "yes");
  assert.equal(rows[0].correct, true);
  assert.equal(rows[0]["P(yes)"], 0.9);
  assert.equal(rows[0]["Score(yes)"], 2.4);
  assert.equal(rows[1].correct, false);
  assert.equal(rows[1]["feature:signal"], null);
});

test("regression residuals use actual minus predicted without losing numeric precision", () => {
  const [row] = derivePredictionRows([{ row: 4, features: { x: 2 }, actual: 10.125, prediction: 8.5 }]);
  assert.equal(row.residual, 1.625);
  assert.equal(row.absolute_error, 1.625);
  assert.equal(row.squared_error, 1.625 ** 2);
});

test("CSV cells quote values and neutralize spreadsheet formulas without altering numeric negatives", () => {
  assert.equal(safeCsvCell("=cmd|x"), "\"'=cmd|x\"");
  assert.equal(safeCsvCell("  +SUM(A1:A2)"), "\"'  +SUM(A1:A2)\"");
  assert.equal(safeCsvCell(-2.5), "\"-2.5\"");
  assert.equal(safeCsvCell('a,"b"'), '"a,""b"""');
});

test("shared table keeps rendering bounded and local with selected CSV and JSON exports", async () => {
  const source = await readFile(new URL("../static/js/data-table.mjs", import.meta.url), "utf8");
  assert.match(source, /const PAGE_SIZE = 100/);
  assert.match(source, /export-selected-csv/);
  assert.match(source, /export-selected-json/);
  assert.doesNotMatch(source, /\bfetch\s*\(|XMLHttpRequest|WebSocket/);
});

test("table charts use supplied rows, preserve negative values, and ignore missing numeric cells", () => {
  const columns = [{ key: "actual", label: "Actual", type: "numeric" }, { key: "residual", label: "Residual", type: "numeric" }, { key: "class", label: "Class", type: "categorical" }];
  const rows = [{ actual: 1, residual: -2, class: "yes" }, { actual: 2, residual: 3, class: "no" }, { actual: 3, residual: null, class: "yes" }];
  const scatter = tableVisualization(rows, columns, "scatter", "actual", "residual");
  assert.deepEqual(scatter.points, [{ x: 1, y: -2 }, { x: 2, y: 3 }]);
  const grouped = tableVisualization(rows, columns, "scatter", "actual", "residual", "class");
  assert.deepEqual(grouped.points.map((point) => point.group), ["yes", "no"]);
  assert.match(svgForChart(grouped), /yes: \(1, -2\)/);
  assert.equal(tableVisualization(rows.slice(1), columns, "frequency", "class").values.reduce((a, b) => a + b, 0), 2);
  const histogram = tableVisualization(rows, columns, "histogram", "residual");
  assert.equal(histogram.values.reduce((a, b) => a + b, 0), 2);
  const svg = svgForChart({ kind: "bar", title: "Signed metric", labels: ["A", "B"], values: [-2, 3] });
  assert.match(svg, /A: -2/);
  assert.match(svg, /B: 3/);
  assert.match(svg, /y1="[\d.]+" x2="862" y2="[\d.]+" stroke="#94a3b8"/);
});
