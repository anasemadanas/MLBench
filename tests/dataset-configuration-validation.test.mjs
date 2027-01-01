import assert from "node:assert/strict";
import test from "node:test";
import { validateDatasetConfiguration } from "../static/js/utils/dataset-configuration-validation.mjs";

const columns = [
  { name: "x", detected_type: "Numeric", missing_values: 0, non_missing_unique_count: 20 },
  { name: "kind", detected_type: "Categorical", missing_values: 0, non_missing_unique_count: 3 },
  { name: "label", detected_type: "Categorical", missing_values: 0, non_missing_unique_count: 2,
    class_distribution: { available: true, truncated: false, top_values: [{ value: "a", count: 10 }, { value: "b", count: 10 }], imbalance_ratio: 1 } },
];
const dataset = { total_rows: 20, columns };

function algorithm(id, taskType = "classification", parameters = {}) {
  return { id, name: id, task_type: taskType, paradigm: "supervised", parameters, parameter_schema: {} };
}

test("rejects KNN neighbors above estimated training-fold size", () => {
  const result = validateDatasetConfiguration({ algorithms: ["knn"], evaluation_method: "stratified_kfold", n_splits: 5, roles: { x: "num", kind: "cat", label: "target_clf" }, algorithm_params: { knn: { n_neighbors: 17 } } }, dataset, [algorithm("knn", "classification", { n_neighbors: 5 })]);
  assert.match(result.errors.join(" "), /knn.*n_neighbors.*17 neighbors.*16 rows/);
});

test("checks dimensionality against effective one-hot feature count and search candidates", () => {
  const pca = algorithm("pca", "dimensionality_reduction", { n_components: 2 });
  pca.parameter_schema = { n_components: { type: "integer", minimum: 1, maximum: 20 } };
  const result = validateDatasetConfiguration({ algorithms: ["pca"], task_type: "dimensionality_reduction", reference_column: "label", algorithm_params: { pca: { n_components: 5 } }, optimization: { parameter_spaces: { pca: { n_components: [2, 30] } } }, preprocessing: { encoding: "onehot", max_categories: 10 } }, dataset, [pca], "unsupervised");
  assert.match(result.errors.join(" "), /effective preprocessing configuration estimates 4 features/);
  assert.match(result.errors.join(" "), /candidate larger than the 20 effective rows/);
});

test("rejects impossible stratified class counts and missing time role locally", () => {
  const sparse = { ...dataset, columns: columns.map((column) => column.name === "label" ? { ...column, class_distribution: { available: true, truncated: false, top_values: [{ value: "a", count: 3 }, { value: "b", count: 17 }] } } : column) };
  const result = validateDatasetConfiguration({ algorithms: ["tree"], evaluation_method: "stratified_kfold", n_splits: 5, roles: { x: "num", kind: "cat", label: "target_clf" } }, sparse, [algorithm("tree")]);
  assert.match(result.errors.join(" "), /smallest known class has 3 rows/);
  const temporal = validateDatasetConfiguration({ algorithms: ["tree"], evaluation_method: "time_series_split", n_splits: 3, roles: { x: "num", label: "target_reg" }, max_rows: 10 }, dataset, [algorithm("tree", "regression")]);
  assert.match(temporal.errors.join(" "), /requires a chronological time column/);
  assert.match(temporal.errors.join(" "), /must use the full ordered\/grouped dataset/);
});

test("rejects preprocessing incompatible with nonnegative estimators and provides imbalance guidance", () => {
  const target = { ...columns[2], class_distribution: { available: true, truncated: false, imbalance_ratio: 12, top_values: [{ value: "a", count: 1 }, { value: "b", count: 19 }] } };
  const catalogEntry = { ...algorithm("multinomial_nb"), preprocessing_mode: "nonnegative" };
  const result = validateDatasetConfiguration({ algorithms: ["multinomial_nb"], roles: { x: "num", kind: "cat", label: "target_clf" }, preprocessing: { encoding: "target", scaling: "standard" } }, { ...dataset, columns: [...columns.slice(0, 2), target] }, [catalogEntry]);
  assert.equal(result.errors.length, 2);
  assert.equal(result.recommendations.length, 1);
  assert.match(result.warnings.join(" "), /imbalance ratio of 12/);
});

test("does not invent warnings when metadata is unavailable", () => {
  const result = validateDatasetConfiguration({ algorithms: ["kmeans"] }, {}, [algorithm("kmeans", "clustering")], "unsupervised");
  assert.deepEqual(result.warnings, []);
});

test("uses finite numeric target counts for regression and does not treat unavailable counts as zero", () => {
  const regressor = algorithm("dummy_reg", "regression");
  const config = { task: "regression", algorithms: ["dummy_reg"], roles: { x: "num", demand: "target_reg" }, evaluation_method: "holdout" };
  const knownFinite = { total_rows: 20, columns: [
    { name: "x", detected_type: "Numeric", missing_values: 0 },
    { name: "demand", detected_type: "Numeric", missing_values: 0, numeric_value_count: 3 },
  ] };
  const rejected = validateDatasetConfiguration(config, knownFinite, [regressor]);
  assert.match(rejected.errors.join(" "), /Only 3 usable target rows are indicated by the available dataset preview/);

  const unavailable = { ...knownFinite, columns: knownFinite.columns.map((column) => column.name === "demand" ? { ...column, numeric_value_count: null } : column) };
  const uncertain = validateDatasetConfiguration(config, unavailable, [regressor]);
  assert.doesNotMatch(uncertain.errors.join(" "), /target rows/);
});

test("distinguishes full datasets, valid row limits, incomplete preview metadata, and real empty targets", () => {
  const config = { task: "regression", algorithms: ["dummy_reg"], roles: { x: "num", demand: "target_reg" }, evaluation_method: "holdout", max_rows: "All rows" };
  const regressor = algorithm("dummy_reg", "regression");
  const full = { total_rows: 100, columns: [
    { name: "x", detected_type: "Numeric", missing_values: 0 },
    { name: "demand", detected_type: "Numeric", missing_values: 0, numeric_value_count: 100 },
  ] };
  assert.equal(validateDatasetConfiguration(config, full, [regressor]).errors.length, 0);
  assert.equal(validateDatasetConfiguration({ ...config, max_rows: 20 }, full, [regressor]).errors.length, 0);
  const incomplete = { columns: [{ name: "x" }, { name: "demand", numeric_value_count: null }] };
  assert.doesNotMatch(validateDatasetConfiguration(config, incomplete, [regressor]).errors.join(" "), /effective row|usable target rows/);
  const empty = { ...full, total_rows: 100, columns: full.columns.map((column) => column.name === "demand" ? { ...column, numeric_value_count: 0 } : column) };
  assert.match(validateDatasetConfiguration(config, empty, [regressor]).errors.join(" "), /0 usable target rows/);
  assert.match(validateDatasetConfiguration({ ...config, max_rows: 0 }, full, [regressor]).errors.join(" "), /row limit.*greater than zero/);
  assert.match(validateDatasetConfiguration({ ...config, max_rows: "Custom", custom_max_rows: null }, full, [regressor]).errors.join(" "), /custom row limit is missing or invalid/);
});

test("validates semi-supervised target roles and binary-only metric averaging", () => {
  const badSemi = validateDatasetConfiguration({ algorithms: ["label_spreading"], roles: { x: "num", label: "drop" } }, dataset, [algorithm("label_spreading")], "semi_supervised");
  assert.match(badSemi.errors.join(" "), /requires exactly one classification target/);
  const multiclass = { ...dataset, columns: [...columns.slice(0, 2), { ...columns[2], class_distribution: { available: true, truncated: false, top_values: [{ value: "a", count: 7 }, { value: "b", count: 7 }, { value: "c", count: 6 }] } }] };
  const metric = validateDatasetConfiguration({ algorithms: ["tree"], roles: { x: "num", kind: "cat", label: "target_clf" }, metric_average: "binary" }, multiclass, [algorithm("tree")]);
  assert.match(metric.errors.join(" "), /binary averaging requires exactly two target classes/);
});

test("warns on all-missing effective features without silently choosing an imputer", () => {
  const allMissing = { ...dataset, columns: [{ name: "empty", detected_type: "Numeric", missing_values: 20, non_missing_unique_count: 0 }] };
  const result = validateDatasetConfiguration({ algorithms: ["tree"], roles: { empty: "num" }, preprocessing: { numeric_imputation: "median" } }, allMissing, [algorithm("tree")]);
  assert.match(result.warnings.join(" "), /empty contain no observed values/);
  assert.equal(result.errors.length, 0);
});

test("warns when a forest intentionally samples one row and may remain a stump", () => {
  const forest = algorithm("random_forest_reg", "regression", { max_samples: null, min_samples_split: 2 });
  forest.parameter_schema = {
    max_samples: { type: "count_fraction", nullable: true, default_mode: "none", minimum: 1, maximum: "training_samples", fraction_maximum: 1 },
    min_samples_split: { type: "count_fraction", default_mode: "count", minimum: 2, maximum: 10000, fraction_maximum: 1 },
  };
  const result = validateDatasetConfiguration({
    task: "regression", algorithms: ["random_forest_reg"], roles: { x: "num", label: "target_reg" },
    algorithm_params: { random_forest_reg: { max_samples: { __mlbench_numeric_mode__: "count", value: 1 } } },
  }, dataset, [forest]);
  assert.equal(result.errors.length, 0);
  assert.match(result.warnings.join(" "), /max_samples.*one sampled row.*single-node trees/);
});

test("keeps the default None max_samples valid without bootstrap but rejects an explicit sample override", () => {
  const forest = algorithm("random_forest_reg", "regression", { max_samples: null, min_samples_split: 2 });
  forest.parameter_schema = {
    max_samples: { type: "count_fraction", nullable: true, default_mode: "none", minimum: 1, maximum: "training_samples", fraction_maximum: 1, requires: { bootstrap: [true] } },
    bootstrap: { type: "checkbox" },
  };
  const base = { task: "regression", algorithms: ["random_forest_reg"], roles: { x: "num", label: "target_reg" } };
  const defaults = validateDatasetConfiguration({ ...base, algorithm_params: { random_forest_reg: { bootstrap: false, max_samples: { __mlbench_numeric_mode__: "none", value: null } } } }, dataset, [forest]);
  assert.equal(defaults.errors.length, 0);
  const explicit = validateDatasetConfiguration({ ...base, algorithm_params: { random_forest_reg: { bootstrap: false, max_samples: { __mlbench_numeric_mode__: "count", value: 3 } } } }, dataset, [forest]);
  assert.match(explicit.errors.join(" "), /random_forest_reg.*max_samples.*requires bootstrap to be true/);
});

test("validates ensemble choice-list arrays element by element without scalar enum coercion", () => {
  const schema = {
    base_estimators: {
      type: "choice_list", minimum_items: 2, maximum_items: 4,
      options: ["logistic_regression", "decision_tree_clf", "naive_bayes", "knn"],
    },
  };
  const stacking = algorithm("stacking_clf", "classification", {
    base_estimators: ["logistic_regression", "decision_tree_clf"],
  });
  stacking.parameter_schema = schema;
  const base = {
    task: "classification", algorithms: ["stacking_clf"],
    roles: { x: "num", label: "target_clf" }, evaluation_method: "holdout",
  };
  const selected = validateDatasetConfiguration({
    ...base,
    algorithm_params: { stacking_clf: { base_estimators: ["logistic_regression", "naive_bayes", "knn"] } },
  }, dataset, [stacking]);
  assert.equal(selected.errors.length, 0);
  const defaultSelection = validateDatasetConfiguration(base, dataset, [stacking]);
  assert.equal(defaultSelection.errors.length, 0);

  for (const [value, expected] of [
    ["knn", /base_estimators.*list of supported choices/],
    [[], /base_estimators.*2–4 choices/],
    [["knn", "knn"], /base_estimators.*duplicate choices/],
    [["knn", "missing_estimator"], /base_estimators.*only supported choices/],
    [["knn", 4], /base_estimators.*only supported choices/],
  ]) {
    const result = validateDatasetConfiguration({
      ...base, algorithm_params: { stacking_clf: { base_estimators: value } },
    }, dataset, [stacking]);
    assert.match(result.errors.join(" "), expected);
  }
});

test("accepts default list-valued compositions for all Voting and Stacking estimators", () => {
  const configurations = [
    ["voting_clf", "classification", ["logistic_regression", "naive_bayes"]],
    ["stacking_clf", "classification", ["logistic_regression", "naive_bayes"]],
    ["voting_reg", "regression", ["ridge_regression", "linear_regression"]],
    ["stacking_reg", "regression", ["ridge_regression", "linear_regression"]],
  ];
  for (const [id, task, defaults] of configurations) {
    const entry = algorithm(id, task, { base_estimators: defaults });
    entry.parameter_schema = {
      base_estimators: { type: "choice_list", minimum_items: 2, maximum_items: 4, options: [...defaults, "extra_component"] },
    };
    const result = validateDatasetConfiguration({
      task, algorithms: [id], roles: { x: "num", label: task === "classification" ? "target_clf" : "target_reg" }, evaluation_method: "holdout",
    }, dataset, [entry]);
    assert.deepEqual(result.errors, [], `${id} default composition should remain valid`);
  }
});
