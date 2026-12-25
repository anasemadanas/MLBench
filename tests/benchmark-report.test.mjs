import test from "node:test";
import assert from "node:assert/strict";

import {
  predictionCsv,
  printReport,
  renderBenchmarkReport,
} from "../static/js/benchmark-report-renderer.mjs";

const svg = (tree, metadata) =>
  `<svg data-tree="${tree.nodes.length}" data-task="${metadata.task}"></svg>`;

function classificationBundle() {
  return {
    generated_at: "2026-03-01T10:00:00Z",
    metadata: {
      dataset_name: "customers.csv",
      configuration: { algorithm_params: {} },
    },
    visualization_contexts: {
      decision_tree_clf: [{ repeat: 0, fold: 1 }],
      random_forest_clf: [{ repeat: 0, fold: 1 }],
    },
    report: {
      result: {
        run_id: "run-classification",
        task: "classification",
        target: "segment",
        evaluation_method: "holdout",
        test_size: 0.25,
        random_state: 17,
        rows_used: 40,
        original_rows: 44,
        evaluated_samples: 10,
        feature_columns: ["age", "income"],
        models: [
          {
            algorithm: "decision_tree_clf",
            name: "Decision Tree",
            status: "success",
            rank: 1,
            algorithm_configuration: {
              available: true,
              parameters: { criterion: "gini", max_depth: 3 },
            },
            metrics: { accuracy: 0.9, precision: 0.9, recall: 0.9, f1_score: 0.9, auc: 0.95 },
            details: {
              labels: ["no", "yes"],
              confusion_matrix: [[5, 0], [1, 4]],
              actual: ["no", "yes"],
              predicted: ["no", "no"],
            },
            debug_predictions: [
              { fold: 1, actual: "no", predicted: "no", probabilities: { no: 0.9, yes: 0.1 } },
              { fold: 1, actual: "yes", predicted: "no", probabilities: { no: 0.7, yes: 0.3 } },
            ],
            training_time: 0.1,
            prediction_time: 0.01,
            fold_results: [{ fold: 1, metrics: { accuracy: 0.9 } }],
          },
          {
            algorithm: "broken_model",
            name: "Broken Model",
            status: "error",
            error: "Fit failed",
            metrics: {},
            details: {},
          },
        ],
      },
    },
  };
}

test("classification reports include run comparison, failures, metrics, confusion matrix, ROC, and predictions", () => {
  const tree = { root: 0, nodes: [{ id: 0, is_leaf: true, predicted_class: "no" }] };
  const visualizations = {
    decision_tree_clf: {
      contexts: [{ repeat: 0, fold: 1 }],
      artifacts: [{ context: { repeat: 0, fold: 1 }, artifact: { task: "classification", criterion: "gini", tree } }],
    },
    random_forest_clf: {
      contexts: [],
      current: null,
    },
  };
  const html = renderBenchmarkReport(classificationBundle(), visualizations, svg);

  assert.match(html, /ML Benchmark Studio/);
  assert.match(html, /customers\.csv/);
  assert.match(html, /Overall Comparison/);
  assert.match(html, /Broken Model/);
  assert.match(html, /Confusion Matrix/);
  assert.match(html, /ROC Curve/);
  assert.match(html, /Prediction Details/);
  assert.match(html, /Fitted tree — Fold 1/);
  assert.match(html, /Criterion: gini/);
  assert.match(html, /Fit failed/);
});

test("regression reports use exact predictions for actual-versus-predicted and residual charts", () => {
  const bundle = classificationBundle();
  bundle.report.result.task = "regression";
  bundle.report.result.evaluation_method = "kfold";
  bundle.report.result.n_splits = 2;
  bundle.report.result.models = [{
    algorithm: "linear_regression",
    name: "Linear Regression",
    status: "success",
    metrics: { r2: 0.8, mae: 1.2, mse: 2, rmse: Math.sqrt(2), mape: 12.5 },
    details: { actual: [2, 4, 8], predicted: [3, 3, 7] },
    fold_results: [{ fold: 1, metrics: { r2: 0.7, mae: 1.5 } }],
  }];
  const html = renderBenchmarkReport(bundle, {}, svg);

  assert.match(html, /Actual vs Predicted/);
  assert.match(html, /Residual Analysis/);
  assert.match(html, /MAPE \(%\)/);
  assert.match(html, /12\.50%/);
  assert.match(html, /Individual Fold Results/);
});

test("all supported evaluation strategies are identified from the stored result", () => {
  const cases = [
    ["holdout", /Holdout/],
    ["kfold", /K-Fold/],
    ["stratified_kfold", /Stratified K-Fold/],
    ["repeated_random_split", /Repeated Random Split/],
    ["repeated_kfold", /Repeated K-Fold/],
  ];
  for (const [method, expected] of cases) {
    const bundle = classificationBundle();
    bundle.report.result.evaluation_method = method;
    bundle.report.result.n_splits = method.includes("kfold") ? 3 : null;
    bundle.report.result.repeats = method.startsWith("repeated") ? 2 : undefined;
    bundle.report.result.training_size = method === "repeated_random_split" ? 70 : undefined;
    bundle.report.result.train_rows = 28;
    bundle.report.result.test_rows = 12;
    const html = renderBenchmarkReport(bundle, {}, svg);
    assert.match(html, expected);
  }
});

test("repeated strategies show exact repeat and fold results without filling missing metrics", () => {
  for (const evaluation_method of ["repeated_random_split", "repeated_kfold"]) {
    const bundle = classificationBundle();
    const model = bundle.report.result.models[0];
    bundle.report.result.evaluation_method = evaluation_method;
    bundle.report.result.repeats = 2;
    bundle.report.result.n_splits = evaluation_method === "repeated_kfold" ? 2 : null;
    model.metrics_std = { accuracy: 0.05 };
    model.repeat_results = [{
      repeat: 1,
      random_state: 17,
      status: "success",
      metrics: { accuracy: 0.9 },
      details: { labels: ["no", "yes"], confusion_matrix: [[2, 0], [1, 1]] },
      fold_results: [{ fold: 1, metrics: { accuracy: 0.9 } }],
    }];
    const html = renderBenchmarkReport(bundle, {}, svg);

    assert.match(html, /Individual Repeat Results/);
    assert.match(html, /Repeat 1/);
    assert.match(html, /Fold 1/);
    assert.match(html, /Unavailable/);
  }
});

test("random forest report distinguishes one selected tree and ranks feature importance", () => {
  const bundle = classificationBundle();
  bundle.report.result.models = [{
    algorithm: "random_forest_clf",
    name: "Random Forest",
    status: "success",
    metrics: { accuracy: 0.8 },
    details: {},
  }];
  bundle.visualization_contexts = {
    random_forest_clf: [{ repeat: 1, fold: 2 }],
  };
  const artifact = {
    task: "classification",
    criterion: "gini",
    tree_count: 7,
    selected_tree_index: 2,
    tree: { root: 0, nodes: [{ id: 0, is_leaf: true, predicted_class: "yes" }] },
    feature_importances: [
      { feature: "less-important", importance: 0.2 },
      { feature: "most-important", importance: 0.8 },
    ],
  };
  const html = renderBenchmarkReport(bundle, {
    random_forest_clf: {
      contexts: [{ repeat: 1, fold: 2 }],
      current: { context: { repeat: 1, fold: 2 }, artifact },
    },
  }, svg);

  assert.match(html, /7 estimators/);
  assert.match(html, /individual tree, not the complete forest/i);
  assert.ok(html.indexOf("most-important") < html.indexOf("less-important"));
  assert.match(html, /Tree 2/);
  assert.match(html, /Feature Importance/);
  assert.match(html, /data-tree="1"/);
  assert.doesNotMatch(html, /treeSvgBuilder is not a function/);
});

test("report rendering escapes user-provided strings and exposes exact prediction CSV data", () => {
  const bundle = classificationBundle();
  bundle.metadata.dataset_name = "<img src=x>";
  const html = renderBenchmarkReport(bundle, {}, svg);
  const csv = predictionCsv(bundle.report.result.models[0]);

  assert.match(html, /&lt;img src=x&gt;/);
  assert.doesNotMatch(html, /<img src=x>/);
  assert.match(csv, /actual,predicted/);
  assert.match(csv, /"no","no"/);
});

test("PDF and print actions delegate to the browser print dialog", () => {
  let printCalls = 0;
  printReport({ print() { printCalls += 1; } });
  assert.equal(printCalls, 1);
});
