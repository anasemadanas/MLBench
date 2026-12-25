import test from "node:test";
import assert from "node:assert/strict";

import {
  createSupervisedResultsRenderer,
  renderAlgorithmErrorDetails,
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

test("algorithm error details show each message and an escaped, collapsed traceback", () => {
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
  assert.match(html, /<details/);
  assert.match(html, /&lt;script&gt;alert\(1\)&lt;\/script&gt;/);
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
      assert.match(getElement("detailPanelBody").innerHTML, /Traceback details/);
    } finally {
      if (previousDocument === undefined) delete globalThis.document;
      else globalThis.document = previousDocument;
    }
  });
