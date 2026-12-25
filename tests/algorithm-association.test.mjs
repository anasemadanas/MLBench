import test from "node:test";
import assert from "node:assert/strict";

import { algorithmIdentifier, findModelByAlgorithmId } from "../static/js/utils/algorithm-association.mjs";

test("algorithm detail lookup follows stable IDs after result reordering", () => {
  const models = [
    { algorithmId: "decision_tree_id3", name: "Decision Tree", confusion_matrix: [[3, 2], [3, 6]] },
    { algorithmId: "naive_bayes", name: "Naive Bayes", confusion_matrix: [[4, 1], [4, 5]] },
  ];
  const reordered = [models[1], models[0]];

  assert.equal(findModelByAlgorithmId(reordered, "decision_tree_id3").confusion_matrix[0][0], 3);
  assert.equal(findModelByAlgorithmId(reordered, "naive_bayes").confusion_matrix[0][0], 4);
  assert.equal(findModelByAlgorithmId(reordered, "missing"), null);
});

test("algorithm IDs are normalized from backend result identifiers", () => {
  assert.equal(algorithmIdentifier({ algorithm: "naive_bayes" }), "naive_bayes");
  assert.equal(algorithmIdentifier({ algorithm_id: "custom_model" }), "custom_model");
  assert.equal(algorithmIdentifier({}, 2), "model-2");
});
