import assert from "node:assert/strict";
import test from "node:test";
import { readFile } from "node:fs/promises";
import {
  exportDataExplorerCsv, exportDataExplorerJson, renderDataExplorer, renderPreviewHistogram,
} from "../static/js/utils/data-explorer.mjs";

const preview = {
  filename: "sample.csv", total_rows: 4, total_columns: 4,
  columns: [
    { name: "z_score", dtype: "float64", detected_type: "Numeric", missing_values: 1, missing_ratio: 0.25, non_missing_unique_count: 3,
      class_distribution: { top_values: [{ value: "1", count: 2 }, { value: "2", count: 1 }], other_count: 0, truncated: false, minimum_class_count: 1, maximum_class_count: 2, imbalance_ratio: 2 } },
    { name: "group", dtype: "str", detected_type: "Categorical", missing_values: 0, missing_ratio: 0, non_missing_unique_count: 2,
      class_distribution: { top_values: [{ value: "a", count: 3 }, { value: "b", count: 1 }], other_count: 0, truncated: false, minimum_class_count: 1, maximum_class_count: 3, imbalance_ratio: 3 } },
    { name: "pair", dtype: "str", detected_type: "Categorical", missing_values: 0, missing_ratio: 0, non_missing_unique_count: 2,
      class_distribution: { top_values: [{ value: "x", count: 2 }, { value: "y", count: 2 }], other_count: 0, truncated: false, minimum_class_count: 2, maximum_class_count: 2, imbalance_ratio: 1 } },
    { name: "a_score", dtype: "float64", detected_type: "Numeric", missing_values: 0, missing_ratio: 0, non_missing_unique_count: 4,
      class_distribution: { top_values: [], minimum_class_count: 0, maximum_class_count: 0, imbalance_ratio: null } },
  ],
  statistics: {
    z_score: { kind: "numeric", count: 3, mean: 2, std: 1, min: 1, q25: 1.5, median: 2, q75: 2.5, max: 3, outlier_count_iqr_1_5: 0,
      histogram_bins: [{ start: 1, end: 2, count: 2 }, { start: 2, end: 3, count: 1 }] },
    group: { kind: "categorical", count: 4, distinct: 2, top_values: [{ value: "a", count: 3 }, { value: "b", count: 1 }], other_count: 0 },
  },
  exploration_sample: { sampled: true, total_rows: 100, rows_used: 4, columns: ["z_score", "a_score"], values: [[1, 2], [2, 4], [3, 6], [4, 8]] },
  ranking_sample: { sampled: true, total_rows: 100, rows_used: 4, columns: ["z_score", "group", "pair", "a_score"], values: [[1, "a", "x", 2], [2, "a", "x", 4], [3, "b", "y", 6], [4, "b", "y", 8]] },
};

test("preview summary histogram consumes the API statistics object schema", async () => {
  const statistics = {
    category: { kind: "categorical", histogram: undefined },
    measure: { kind: "numeric", histogram: [2, 1, 0], histogram_bins: [
      { start: 0, end: 1, count: 2 }, { start: 1, end: 2, count: 1 }, { start: 2, end: 3, count: 0 },
    ] },
    constant: { kind: "numeric", histogram: [3], histogram_bins: [{ start: 5, end: 5, count: 3 }] },
  };
  const firstHistogram = Object.entries(statistics).find(([, item]) => item.kind === "numeric" && item.histogram?.length);
  assert.throws(() => firstHistogram[1].map((count) => count), /map is not a function/);
  const html = renderPreviewHistogram(statistics);
  assert.match(html, /Histogram for measure/);
  assert.equal((html.match(/title="\d+ rows"/g) || []).length, 3);
  assert.match(renderPreviewHistogram({ category: statistics.category }), /^$/);
  const application = await readFile(new URL("../static/js/app.js", import.meta.url), "utf8");
  assert.match(application, /renderPreviewHistogram\(preview\.statistics\)/);
});

test("data explorer renders bounded histogram, box plot, class distribution, scatter, and correlation locally", () => {
  assert.match(renderDataExplorer(preview, { column: "z_score" }), /Numeric histogram/);
  assert.match(renderDataExplorer(preview, { column: "z_score" }), /mean 2\.000/);
  assert.match(renderDataExplorer(preview, { column: "z_score", mode: "box" }), /1\.5 × IQR fences/);
  assert.match(renderDataExplorer(preview, { column: "group", mode: "classes", task: "classification", targetColumn: "group" }), /imbalance ratio 3/);
  const scatter = renderDataExplorer(preview, { mode: "scatter", xColumn: "z_score", yColumn: "a_score" });
  assert.match(scatter, /sampled row pairs/);
  assert.match(scatter, /Association does not imply causation/);
  const matrix = renderDataExplorer(preview, { mode: "correlation" });
  assert.match(matrix, /Pearson correlation uses at most 4 sampled rows/);
  assert.match(matrix, /Correlation does not imply causation/);
  assert.match(renderDataExplorer(preview, { mode: "spearman" }), /Spearman rank correlation/);
  assert.match(renderDataExplorer(preview, { mode: "kendall" }), /Kendall tau-b/);
  assert.match(renderDataExplorer(preview, { mode: "association" }), /Cramér's V/);
  assert.match(renderDataExplorer(preview, { mode: "association" }), /association does not imply causation/);
  assert.match(renderDataExplorer(preview, { mode: "class_conditioned", column: "z_score", classTarget: "group", task: "classification" }), /Sampled class-conditioned summaries/);
});

test("class counts are limited to an active classification target", () => {
  const classification = renderDataExplorer(preview, { column: "group", mode: "classes", task: "classification", targetColumn: "group" });
  assert.match(classification, /imbalance ratio 3/);
  const regression = renderDataExplorer(preview, { column: "z_score", mode: "classes", task: "regression", targetColumn: "z_score" });
  assert.match(regression, /shown only for the selected classification target/);
  assert.doesNotMatch(regression, /Class counts: min/);
  assert.match(renderDataExplorer(preview, { column: "group", task: "unsupervised" }), /No non-missing class values/);
});

test("column filtering and sorting are client-side and summaries are locally exportable", () => {
  const filtered = renderDataExplorer(preview, { filter: "score", sortBy: "name" });
  assert.ok(filtered.indexOf("a_score") < filtered.indexOf("z_score"));
  assert.doesNotMatch(filtered, /<th dir="auto">group<\/th>/);
  const descending = renderDataExplorer(preview, { sortBy: "name", sortDescending: true });
  assert.ok(descending.indexOf("z_score") < descending.indexOf("a_score"));
  assert.match(exportDataExplorerJson(preview), /"exploration_sample"/);
  const csv = exportDataExplorerCsv(preview);
  assert.match(csv, /"name","dtype","detected_type"/);
  assert.match(csv, /"z_score","float64","Numeric"/);
});

test("explorer renderer has no network or training dependency", async () => {
  const source = await readFile(new URL("../static/js/utils/data-explorer.mjs", import.meta.url), "utf8");
  assert.doesNotMatch(source, /\bfetch\s*\(/);
  assert.doesNotMatch(source, /XMLHttpRequest|benchmark\s*\(/);
  const app = await readFile(new URL("../static/js/app.js", import.meta.url), "utf8");
  assert.match(app, /addEventListener\("toggle", \(\) => \{\s*if \(\$\("dataExplorer"\)\.open\) renderDataExplorerView\(\);/);
  assert.match(app, /explorerExportJson"\)\.addEventListener\("click", \(\) => \{\s*if \(state\.preview\) downloadLocalText/);
  assert.match(app, /explorerExportPng"\)\.addEventListener\("click", async \(\) =>/);
});
