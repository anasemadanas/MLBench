import test from "node:test";
import assert from "node:assert/strict";

import { buildEnsembleSvg } from "../static/js/ensemble-inspection-renderer.mjs";

test("voting diagram maps named estimators through weighted aggregation to output", () => {
  const svg = buildEnsembleSvg({
    estimator_class: "VotingRegressor", kind: "voting", aggregation: "weighted arithmetic mean",
    components: [
      { name: "ridge", class_name: "Ridge", fitted: true, weight: 0.25 },
      { name: "forest", class_name: "ExtraTreesRegressor", fitted: true, weight: 0.75 },
    ],
  });
  assert.match(svg, /data-node-id="component-0"/);
  assert.match(svg, /ridge: Ridge/);
  assert.match(svg, /ExtraTreesRegressor/);
  assert.match(svg, /weighted arithmetic mean/);
  assert.match(svg, /data-node-id="output"/);
  assert.equal((svg.match(/class="architecture-edge"/g) || []).length, 5);
});

test("stacking diagram shows out-of-fold meta features and fitted final estimator", () => {
  const svg = buildEnsembleSvg({
    estimator_class: "StackingRegressor", kind: "stacking", aggregation: "out-of-fold base-estimator outputs feed the fitted final estimator",
    passthrough: true,
    components: [{ name: "ridge", class_name: "Ridge", fitted: true }, { name: "knn", class_name: "KNeighborsRegressor", fitted: true }],
    final_estimator: { name: "final_estimator", class_name: "Ridge", fitted: true },
  });
  assert.match(svg, /Meta features/);
  assert.match(svg, /Base outputs \+ original features/);
  assert.match(svg, /passthrough features/);
  assert.match(svg, /final_estimator: Ridge/);
  assert.match(svg, /Model output/);
  assert.ok((svg.match(/class="architecture-edge"/g) || []).length >= 5);
});

test("boosting stages are identified and rendering remains bounded", () => {
  const components = Array.from({ length: 25 }, (_, index) => ({
    name: `stage_${index + 1}`, class_name: "DecisionTreeRegressor", stage: index + 1,
  }));
  const svg = buildEnsembleSvg({ estimator_class: "GradientBoostingRegressor", kind: "boosting", components });
  assert.match(svg, /Stage 1: DecisionTreeRegressor/);
  assert.match(svg, /5 fitted component\(s\) omitted/);
  assert.ok((svg.match(/class="architecture-node"/g) || []).length <= 22);
  const canvasHeight = Number(svg.match(/viewBox="0 0 \d+ (\d+)"/)?.[1]);
  const outputY = Number(svg.match(/data-node-id="output"[\s\S]*?<rect x="\d+" y="(\d+)"/)?.[1]);
  assert.ok(outputY + 78 <= canvasHeight, "the final stage output must fit inside the SVG");
  assert.doesNotMatch(svg, /C\d+ \d+,/);
  assert.match(svg, /d="M380 \d+ V\d+"/);
});

test("unavailable architecture is not fabricated and labels are XML escaped", () => {
  assert.equal(buildEnsembleSvg(null), null);
  const svg = buildEnsembleSvg({ kind: "voting", estimator_class: "VotingRegressor", aggregation: "mean", components: [{ name: "<unsafe>", class_name: "Ridge" }] });
  assert.match(svg, /&lt;unsafe&gt;/);
  assert.doesNotMatch(svg, /<unsafe>/);
});
