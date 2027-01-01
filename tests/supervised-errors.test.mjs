import test from "node:test";
import assert from "node:assert/strict";

import {
  inspectionActionFor,
  matchPredictionRecords,
  createSupervisedResultsRenderer,
  renderAlgorithmErrorDetails,
  formatPercentPointsMeanStd,
  evaluationAggregationLabel,
} from "../static/js/supervised-results.mjs";
import {
  algorithmIdentifier,
  findModelByAlgorithmId,
} from "../static/js/utils/algorithm-association.mjs";

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (character) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  })[character]);
}

test("inspection actions retain tree controls and use algorithm-specific labels", () => {
  const runId = "run-1";
  const action = (algorithmId, available = true) => inspectionActionFor({ algorithmId, status: "success", inspectionAvailable: available }, runId);
  assert.deepEqual(action("decision_tree_clf"), { id: "decision_tree_clf", label: "View Tree", available: true, reason: "" });
  assert.equal(action("decision_tree_id3").label, "View Tree");
  assert.equal(action("random_forest_clf").label, "View Forest");
  assert.equal(action("extra_trees_reg").label, "View Forest");
  assert.equal(action("bagging_clf").label, "View Ensemble Trees");
  assert.equal(action("naive_bayes").label, "View Probabilities");
  assert.equal(action("linear_regression").label, "View Equation");
  assert.equal(action("svm").label, "View Support Vectors");
  assert.equal(action("mlp_clf").label, "View Neural Network");
  assert.equal(action("kmeans").label, "View Centroids");
  assert.equal(action("agglomerative").label, "View Dendrogram");
  assert.equal(action("pca").label, "View Components");
  assert.equal(action("q_learning").label, "View Q-Table");
  assert.match(action("decision_tree_clf", false).reason, /not retained or has expired/);
  assert.equal(inspectionActionFor({ algorithmId: "decision_tree_clf", status: "error" }, runId), null);
  assert.equal(inspectionActionFor({ algorithmId: "decision_tree_clf", status: "success" }, null), null);
});

test("prediction comparison requires identical fold and source-row identities with matching targets", () => {
  const model = (algorithmId, debug_predictions) => ({ algorithmId, status: "success", debug_predictions });
  const first = model("a", [
    { fold: 1, row_index: 4, actual: "yes", predicted: "yes" },
    { fold: 2, row_index: 8, actual: "no", predicted: "no" },
  ]);
  const second = model("b", [
    { fold: 1, row_index: 4, actual: "yes", predicted: "no" },
    { fold: 2, row_index: 8, actual: "no", predicted: "no" },
  ]);
  const differentPartition = model("c", [{ fold: 1, row_index: 4, actual: "yes", predicted: "yes" }]);
  const differentTarget = model("d", [
    { fold: 1, row_index: 4, actual: "no", predicted: "no" },
    { fold: 2, row_index: 8, actual: "no", predicted: "no" },
  ]);
  const matched = matchPredictionRecords([first, second, differentPartition, differentTarget]);
  assert.deepEqual(matched.compatible.map(({ model: item }) => item.algorithmId), ["a", "b"]);
  assert.equal(matched.base.byKey.size, 2);
  assert.equal(matched.excludedCount, 2);
});

test("algorithm error details show each safe message without exposing tracebacks", () => {
  const html = renderAlgorithmErrorDetails([
    {
      algorithmId: "knn",
      name: "K-Nearest Neighbors",
      status: "error",
      error: "K must be positive.",
      traceback: "ValueError: K must be positive.\n<script>alert(1)</script>",
    },
    {
      algorithmId: "logistic_regression",
      name: "Logistic Regression",
      status: "error",
      error: "Invalid input.",
      traceback: "",
    },
  ], escapeHtml);

  assert.match(html, /K-Nearest Neighbors/);
  assert.match(html, /K must be positive\./);
  assert.match(html, /Logistic Regression/);
  assert.match(html, /Invalid input\./);
  assert.doesNotMatch(html, /<details/);
  assert.doesNotMatch(html, /alert/);
  assert.doesNotMatch(html, /<script>/);
});

test("algorithm error details are omitted when all algorithms succeeded", () => {
  assert.equal(renderAlgorithmErrorDetails([
    { algorithmId: "knn", name: "K-Nearest Neighbors", status: "success" },
  ], escapeHtml), "");
});

  test("all-failed supervised results surface messages in the panel and inspector", () => {
    const elements = new Map();
    const createElement = () => {
      const classes = new Set();
      return {
        classList: {
          add: (...names) => names.forEach((name) => classes.add(name)),
          remove: (...names) => names.forEach((name) => classes.delete(name)),
          toggle: (name, force) => {
            if (force) classes.add(name);
            else classes.delete(name);
          },
          contains: (name) => classes.has(name),
        },
        innerHTML: "",
        textContent: "",
        value: "",
        disabled: false,
        options: [],
        appendChild(option) { this.options.push(option); },
        getContext() { return {}; },
      };
    };
    const getElement = (id) => {
      if (!elements.has(id)) elements.set(id, createElement());
      return elements.get(id);
    };
    const renderer = createSupervisedResultsRenderer({
      state: { task: "classification" },
      $: getElement,
      escapeHtml,
      metric: String,
      isValidConfusionMatrix: () => false,
      confusionMatrixFor: () => [],
      algorithmIdentifier,
      findModelByAlgorithmId,
      algorithmName: (id) => id,
      formatTime: () => "—",
      detailMetric: (value) => String(value ?? "—"),
      formatMeanStd: (value) => String(value ?? "—"),
      showMessage() {},
      Chart: class {},
    });

    const previousDocument = globalThis.document;
    globalThis.document = { createElement: () => ({}) };
    try {
      renderer.renderResults({
        task: "classification",
        models: [{
          algorithm: "knn",
          name: "K-Nearest Neighbors",
          status: "error",
          error: "K must be positive.",
          traceback: "ValueError: K must be positive.",
        }],
      });

      assert.equal(getElement("algorithmErrors").classList.contains("hidden"), false);
      assert.match(getElement("algorithmErrors").innerHTML, /K must be positive\./);
      assert.equal(getElement("detailAlgoSelect").value, "knn");
      assert.match(getElement("detailPanelBody").innerHTML, /K must be positive\./);
      assert.doesNotMatch(getElement("detailPanelBody").innerHTML, /Traceback details/);
    } finally {
      if (previousDocument === undefined) delete globalThis.document;
      else globalThis.document = previousDocument;
    }
  });

test("regression details use scatter diagnostics and summarize valid fold metrics", () => {
  const elements = new Map();
  const getElement = (id) => {
    if (!elements.has(id)) elements.set(id, {
      classList: { add() {}, remove() {}, toggle() {} },
      innerHTML: "", textContent: "", value: "", disabled: false,
      options: [], appendChild(option) { this.options.push(option); },
      insertAdjacentHTML(_position, html) { this.innerHTML += html; },
      getContext() { return {}; },
    });
    return elements.get(id);
  };
  const renderer = createSupervisedResultsRenderer({
      state: { task: "regression" }, $: getElement, escapeHtml, metric: String,
    isValidConfusionMatrix: () => false, confusionMatrixFor: () => [],
    algorithmIdentifier, findModelByAlgorithmId, algorithmName: (id) => id,
    formatTime: () => "—", detailMetric: (value) => String(value ?? "—"),
    formatMeanStd: (value, std, percentage = false, digits = 3) => value == null ? "—" : `${percentage ? `${(Number(value) * 100).toFixed(2)}%` : Number(value).toFixed(digits)}${std == null ? "" : ` ± ${percentage ? `${(Number(std) * 100).toFixed(2)}%` : Number(std).toFixed(digits)}`}`, showMessage() {},
    Chart: class { destroy() {} },
  });
  const previousDocument = globalThis.document;
  globalThis.document = { createElement: () => ({}) };
  try {
    renderer.renderResults({ task: "regression", evaluation_method: "kfold", models: [{
      algorithm: "linear_regression", name: "Linear Regression", status: "success",
      rank: 1,
      metrics: { r2: 0.8, rmse: 1.2, mae: 1, mse: 1.44, mape: 30.91340183 },
      details: { actual: [1, 2], predicted: [1.2, 1.8] },
      fold_results: [
        { fold: 1, metrics: { evaluated_samples: 2, r2: 0.5, mae: 1, mse: 2, rmse: Math.sqrt(2), mape: 30 } },
        { fold: 2, metrics: { evaluated_samples: 2, r2: 0.9, mae: 0.5, mse: 0.5, rmse: Math.sqrt(0.5), mape: 31.82680366 } },
      ],
    }, {
      algorithm: "decision_tree_reg", name: "Decision Tree Regressor — Native", status: "success", rank: 2,
      metrics: { r2: 0, rmse: 0, mae: 0, mse: 0, mape: 0 }, metrics_std: {}, details: {}, fold_results: [],
    }, {
      algorithm: "ridge_regression", name: "Ridge Regression — Incomplete", status: "success", rank: null,
      metrics: { r2: null, rmse: null, mae: null, mse: null, mape: null }, metrics_std: {}, details: {}, fold_results: [],
    }] });
    const html = getElement("detailPanelBody").innerHTML;
    const ranking = getElement("comparisonArea").innerHTML;
    assert.match(ranking, /30\.91%/);
    assert.match(ranking, /0\.00%/);
    assert.match(ranking, /N\/A/);
    assert.match(ranking, /text-right tabular-nums/);
    assert.match(ranking, /whitespace-normal break-words/);
    assert.doesNotMatch(ranking, /3091\.34%/);
    assert.match(html, /MAPE \(%\): 30\.91%/);
    assert.match(html, /Actual vs Predicted/);
    assert.match(html, /Residuals vs Predicted/);
    assert.match(html, /pooled out-of-fold predictions/);
    assert.match(html, /Population SD/);
    assert.match(html, />Mean</);
    assert.doesNotMatch(html, /Mean ± SD/);
    assert.match(html, /<th scope="row" class="sticky left-0 z-10 whitespace-nowrap bg-slate-900 px-3 py-2 text-left">Mean<\/th>/);
    assert.match(html, /0\.700/);
    assert.match(html, /0\.200/);
    assert.match(html, /30\.91%/);
    assert.match(html, /30\.00%/);
  } finally {
    if (previousDocument === undefined) delete globalThis.document;
    else globalThis.document = previousDocument;
  }
});

test("MAPE values already expressed in percent points are formatted without rescaling", () => {
  assert.equal(formatPercentPointsMeanStd(30.91340183, null), "30.91%");
  assert.equal(formatPercentPointsMeanStd(35.7876, null), "35.79%");
  assert.equal(formatPercentPointsMeanStd(30.91340183, 0.9142031), "30.91% ± 0.91%");
  assert.equal(formatPercentPointsMeanStd(null, null), "—");
});

test("evaluation aggregation labels distinguish pooled OOF, holdout, and repeat means", () => {
  assert.match(evaluationAggregationLabel({ evaluation_method: "kfold" }), /pooled out-of-fold predictions/);
  assert.match(evaluationAggregationLabel({ evaluation_method: "holdout" }), /not pooled out-of-fold scores/);
  assert.match(evaluationAggregationLabel({ evaluation_method: "repeated_kfold" }), /arithmetic means across successful repeats/);
});
