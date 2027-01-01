import test from "node:test";
import assert from "node:assert/strict";

import { estimateBenchmarkWorkload } from "../static/js/utils/workload-estimate.mjs";

const algorithms = [{ id: "logistic_regression", name: "Logistic Regression", parameters: {}, default_parameters: {} }];

test("configuration instances count independently in local workload estimates", () => {
  const estimate = estimateBenchmarkWorkload({
    algorithms,
    selected: ["logistic_regression"],
    algorithmParams: { logistic_regression: { solver: "lbfgs" } },
    algorithmInstances: [{ instance_id: "cfg_saga1234", algorithm_id: "logistic_regression", parameters: { solver: "saga" } }],
    evaluationMethod: "stratified_kfold",
    folds: 5,
    rows: 60,
    includeDetails: true,
  });
  assert.equal(estimate.fitUnits, 10);
  assert.equal(estimate.outerSplits, 5);
  assert.deepEqual(estimate.contributors.map((item) => item.id).sort(), ["cfg_saga1234", "logistic_regression"]);
});

test("custom fold count and instances both affect search workload", () => {
  const estimate = estimateBenchmarkWorkload({
    algorithms,
    selected: ["logistic_regression"],
    algorithmInstances: [{ instance_id: "cfg_saga1234", algorithm_id: "logistic_regression", parameters: { solver: "saga" } }],
    evaluationMethod: "kfold",
    folds: 7,
    rows: 70,
    optimization: { method: "grid_search", cv: 2, n_iter: 2, parameter_spaces: { "cfg_saga1234": { C: [0.5, 1] } } },
    includeDetails: true,
  });
  assert.equal(estimate.outerSplits, 7);
  assert.equal(estimate.fitUnits, 42);
  assert.equal(estimate.searchCandidateCount, 2);
});
