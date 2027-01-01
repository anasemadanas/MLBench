import test from "node:test";
import assert from "node:assert/strict";
import { explanationChartSpecs, explanationCsv } from "../static/js/utils/explainability-view.mjs";

test("SHAP charts use returned values for importance, local, summary, waterfall, dependence, and heatmap views", () => {
  const result = {
    method: "shap", output_space: "class probability", samples: [{ sample_index: 3, prediction: "yes", output_value: 0.8, baseline: 0.5,
      features: [{ name: "signal", value: 2, contribution: 0.2 }, { name: "group", value: "a", contribution: 0.1 }] }],
    global_importance: [{ name: "signal", mean_abs_contribution: 0.2 }],
    summary: [{ name: "signal", values: [0.2, -0.1], feature_values: [2, 3] }],
  };
  const specs = explanationChartSpecs(result);
  assert.deepEqual(specs.map((item) => item.kind), ["bar", "signed", "waterfall", "beeswarm", "heatmap", "scatter"]);
  assert.equal(specs.find((item) => item.kind === "waterfall").baseline, 0.5);
  assert.deepEqual(specs.find((item) => item.kind === "heatmap").features[0].values, [0.2, -0.1]);
});

test("LIME renders local contributions only and exports quoted contribution data", () => {
  const result = { method: "lime", output_space: "class probability", samples: [{ sample_index: 4, prediction: "yes",
    features: [{ condition: 'signal > "0"', contribution: 0.3 }] }], global_importance: [], summary: [] };
  assert.deepEqual(explanationChartSpecs(result).map((item) => item.kind), ["bar"]);
  const csv = explanationCsv(result);
  assert.ok(csv.includes('"signal > ""0"""'));
  assert.ok(csv.includes('"0.3","yes"'));
});
