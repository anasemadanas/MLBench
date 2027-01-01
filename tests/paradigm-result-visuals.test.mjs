import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { paradigmVisuals } from "../static/js/utils/paradigm-result-visuals.mjs";

test("reinforcement reward and Q-table charts use readable bounded geometry", () => {
  const charts = paradigmVisuals({ status: "success", details: {
    episode_rewards: [1, 2, 3], q_table: Array.from({ length: 20 }, (_, row) => [row, -row]),
  }, metrics: {} });
  const rewards = charts.find((chart) => chart.includes("Reinforcement reward progression"));
  const qTable = charts.find((chart) => chart.includes("Retained Q-table"));
  assert.match(rewards, /viewBox="0 0 640 320"/);
  const height = Number(qTable.match(/viewBox="0 0 640 (\d+)"/)?.[1]);
  const lastRow = Number(qTable.match(/<rect x="72" y="(\d+)"[^>]*><title>state 19/)?.[1]);
  assert.ok(lastRow + 26 < height, "the final state must remain inside the Q-table viewBox");
  assert.match(qTable, /State 19/);
  assert.match(qTable, /Action indices/);
});

test("existing paradigm result values produce local graphical SVG without fitting", () => {
  const models = [
    { status: "success", algorithm_id: "kmeans", details: { labels: [0, 0, 1, -1], visualization_points: [[0, 0], [1, 1], [4, 4], [8, 8]] }, metrics: { silhouette_score: 0.7 } },
    { status: "success", algorithm_id: "pca", details: { transformed_values: [[0, 0], [1, 2], [3, 1]] }, metrics: { explained_variance_ratio: [0.8, 0.2] } },
    { status: "success", algorithm_id: "isolation_forest", details: { anomaly_scores: [-1, -0.5, 0.3], visualization_points: [[1, 2], [2, 1], [5, 7]], labels: [1, 1, -1] }, metrics: {} },
    { status: "success", algorithm_id: "q_learning", details: { q_table: [[1, 2], [-1, 0]], moving_average_rewards: [0, 1, 2] }, metrics: {} },
    { status: "success", algorithm_id: "label_propagation", details: { confusion_matrix: [[4, 1], [0, 5]], labels: ["a", "b"] }, metrics: { accuracy: 0.9 } },
    { status: "success", algorithm_id: "ssl", details: { pretraining: { embeddings: [[1, 0], [0, 1]], loss_history: [2, 1] } }, metrics: {} },
  ];
  for (const model of models) assert.ok(paradigmVisuals(model).some((markup) => markup.startsWith("<svg")));
  assert.deepEqual(paradigmVisuals({ status: "error", details: { labels: [1] } }), []);
  assert.deepEqual(paradigmVisuals({ status: "success", details: {} }), []);
});

test("visual labels are escaped and non-finite or empty data is omitted safely", () => {
  const charts = paradigmVisuals({ status: "success", details: { labels: ["<img>", "<img>"], visualization_points: [[1, 2], [2, 3], [NaN, Infinity]] }, metrics: {} });
  assert.ok(charts.length);
  assert.doesNotMatch(charts.join(""), /<img>/);
  assert.match(charts.join(""), /&lt;img&gt;/);
  assert.deepEqual(paradigmVisuals({ status: "success", details: { anomaly_scores: [NaN, Infinity] } }), []);
});

test("paradigm result page keeps full JSON secondary and uses graphical results locally", async () => {
  const source = await readFile(new URL("../static/js/paradigm-pages.js", import.meta.url), "utf8");
  assert.match(source, /paradigmVisuals\(model\)/);
  assert.match(source, /Full serialized JSON · technical view/);
  assert.doesNotMatch(source, /fetch\([^)]*visual/i);
});
