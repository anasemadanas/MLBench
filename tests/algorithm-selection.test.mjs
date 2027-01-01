import assert from "node:assert/strict";
import test from "node:test";
import {
  groupAlgorithmFamilies,
  readAlgorithmParameters,
  algorithmVariantKey,
  createAlgorithmVariantInstance,
  removeAlgorithmVariantInstance,
  removeCanonicalNativeDefaultInstances,
  selectableParameterVariants,
  renderAlgorithmFamilies,
  selectedAlgorithmIds,
  createFamilyDropdownState,
  toggleFamilyDropdown,
  applyVariantWorkloadCosts,
  parseParameterRequirements,
} from "../static/js/utils/algorithm-selection.mjs";

const catalog = [
  {
    id: "naive_bayes",
    family_id: "naive_bayes",
    family_name: "Naive Bayes",
    variant_id: "gaussian",
    variant_name: "Gaussian",
    paradigm: "supervised",
    category: "classification",
    description: "Gaussian classifier.",
    implementation_status: "implemented",
    availability: "available",
    parameters: {},
  },
  {
    id: "categorical_naive_bayes",
    family_id: "naive_bayes",
    family_name: "Naive Bayes",
    variant_id: "categorical",
    variant_name: "Categorical",
    paradigm: "supervised",
    category: "classification",
    description: "Categorical classifier.",
    implementation_status: "implemented",
    availability: "available",
    parameters: { alpha: 1 },
  },
  ...[
    ["multinomial_nb", "multinomial", "Multinomial"],
    ["bernoulli_nb", "bernoulli", "Bernoulli"],
    ["complement_nb", "complement", "Complement"],
    ["categorical_nb", "categorical_sklearn", "Categorical (scikit-learn)"],
  ].map(([id, variant_id, variant_name]) => ({
    id, family_id: "naive_bayes", family_name: "Naive Bayes", variant_id, variant_name,
    paradigm: "supervised", category: "classification", implementation_status: "implemented",
    availability: "available", status: "enabled",
    parameters: id === "multinomial_nb" ? { class_prior: null } : {},
    parameter_schema: id === "multinomial_nb" ? { class_prior: { type: "json", label: "Class priors" } } : {},
  })),
  {
    id: "planned_variant",
    family_id: "naive_bayes",
    family_name: "Naive Bayes",
    variant_id: "planned",
    variant_name: "Planned only",
    paradigm: "supervised",
    category: "classification",
    description: "Unavailable metadata entry.",
    implementation_status: "unimplemented",
    availability: "unavailable",
    parameters: {},
  },
  {
    id: "kmeans",
    family_id: "kmeans",
    family_name: "K-Means",
    variant_id: "default",
    variant_name: "Default",
    paradigm: "unsupervised",
    category: "clustering",
    implementation_status: "implemented",
    availability: "available",
    parameters: { n_clusters: 3 },
  },
  {
    id: "knn",
    name: "K-Nearest Neighbors",
    family_id: "knn",
    family_name: "K-Nearest Neighbors",
    variant_id: "default",
    variant_name: "Default",
    paradigm: "supervised",
    category: "classification",
    implementation_status: "implemented",
    availability: "available",
    parameters: { n_neighbors: 5 },
    implementation_metadata: {
      library: "scikit-learn",
      module: "sklearn.neighbors",
      class: "KNeighborsClassifier",
      implementation: "native",
    },
    parameter_schema: {
      n_neighbors: {
        type: "integer",
        label: "K",
        minimum: 1,
        maximum: "training_samples",
      },
    },
  },
];

test("algorithm variants group by backend family while paradigms remain independent", () => {
  const families = groupAlgorithmFamilies(catalog, "supervised", "classification");
  const naiveBayes = families.find((family) => family.familyId === "naive_bayes");
  assert.equal(families.length, 2);
  assert.equal(naiveBayes.familyName, "Naive Bayes");
  assert.deepEqual(naiveBayes.variants.map((variant) => variant.id), [
    "naive_bayes",
    "categorical_naive_bayes",
    "multinomial_nb",
    "bernoulli_nb",
    "complement_nb",
    "categorical_nb",
    "planned_variant",
  ]);
  assert.equal(groupAlgorithmFamilies(catalog, "unsupervised", "clustering")[0].variants[0].id, "kmeans");
  assert.equal(groupAlgorithmFamilies(catalog, "reinforcement").length, 0);
});

test("all six Naive Bayes variants render as selectable choices in one family", () => {
  const container = { innerHTML: "" };
  renderAlgorithmFamilies(container, catalog, { paradigm: "supervised", category: "classification" });
  const ids = [...container.innerHTML.matchAll(/data-algorithm-selection value="([^"]+)/g)].map((match) => match[1]);
  assert.deepEqual(ids.filter((id) => id.includes("nb") || id === "naive_bayes" || id === "categorical_naive_bayes"), [
    "naive_bayes", "categorical_naive_bayes", "multinomial_nb", "bernoulli_nb", "complement_nb", "categorical_nb",
  ]);
});

test("JSON array parameters such as Naive Bayes class priors reach request config", () => {
  const prior = { dataset: { parameter: "class_prior", parameterType: "json" }, type: "text", value: "[0.25, 0.75]" };
  const selection = { value: "multinomial_nb", parentElement: { querySelectorAll: () => [prior] } };
  const container = { querySelectorAll: (selector) => selector === "[data-algorithm-selection]" ? [selection] : [] };
  assert.deepEqual(readAlgorithmParameters(container, ["multinomial_nb"]), {
    multinomial_nb: { class_prior: [0.25, 0.75] },
  });
});

test("bounded ensemble composition renders grouped multi-select controls and preserves selected IDs", () => {
  const container = { innerHTML: "" };
  const algorithm = {
    id: "voting_clf", name: "Voting Classifier", family_id: "voting_clf",
    paradigm: "supervised", category: "classification", implementation_status: "implemented",
    availability: "available", default_parameters: { weights: null },
    parameters: { base_estimators: ["logistic_regression", "naive_bayes"] },
    parameter_schema: {
      base_estimators: { type: "choice_list", section: "Basic", minimum_items: 2, maximum_items: 4,
        options: ["logistic_regression", "naive_bayes"], option_labels: { logistic_regression: "Logistic Regression" } },
      weights: { type: "json", section: "Advanced", nullable: true },
    },
  };
  renderAlgorithmFamilies(container, [algorithm], {
    paradigm: "supervised", category: "classification", selected: ["voting_clf"],
  });
  assert.match(container.innerHTML, /data-parameter-section="Basic"/);
  assert.match(container.innerHTML, /data-parameter-section="Advanced"/);
  assert.match(container.innerHTML, /<select multiple data-parameter="base_estimators"/);
  assert.match(container.innerHTML, /Logistic Regression/);

  const selection = { value: "voting_clf", parentElement: {
    querySelectorAll: () => [{ dataset: { parameter: "base_estimators", parameterType: "choice_list" },
      multiple: true, selectedOptions: [{ value: "logistic_regression" }, { value: "naive_bayes" }] }],
  } };
  assert.deepEqual(readAlgorithmParameters({
    querySelectorAll: (selector) => selector === "[data-algorithm-selection]" ? [selection] : [],
  }, ["voting_clf"]), { voting_clf: { base_estimators: ["logistic_regression", "naive_bayes"] } });
});

test("K-Means n_init control preserves native auto and integer JSON types", () => {
  const kmeans = {
    id: "kmeans", family_id: "kmeans", family_name: "K-Means", variant_id: "default", variant_name: "Default",
    paradigm: "unsupervised", category: "clustering", implementation_status: "implemented", availability: "available",
    default_parameters: { n_init: "auto" }, parameters: { n_init: "auto" },
    parameter_schema: { n_init: { type: "integer_or_auto", minimum: 1, help: "auto or positive integer" } },
  };
  const container = { innerHTML: "" };
  renderAlgorithmFamilies(container, [kmeans], { paradigm: "unsupervised", category: "clustering" });
  assert.match(container.innerHTML, /data-parameter-type="integer_or_auto"/);
  assert.match(container.innerHTML, /placeholder="auto or positive integer"/);
  const read = (value) => {
    const input = { dataset: { parameter: "n_init", parameterType: "integer_or_auto" }, type: "text", value };
    const selection = { value: "kmeans", parentElement: { querySelectorAll: () => [input] } };
    return readAlgorithmParameters({ querySelectorAll: (selector) => selector === "[data-algorithm-selection]" ? [selection] : [] }, ["kmeans"]);
  };
  assert.deepEqual(read("auto"), { kmeans: { n_init: "auto" } });
  assert.deepEqual(read("2"), { kmeans: { n_init: 2 } });
  assert.throws(() => read("2.5"), /positive integer/);
});

test("JSON prior parameters render as editable text controls", () => {
  const container = { innerHTML: "" };
  renderAlgorithmFamilies(container, catalog, { paradigm: "supervised", category: "classification" });
  assert.match(container.innerHTML, /data-parameter-type="json"/);
  assert.match(container.innerHTML, /placeholder="JSON array, object, scalar, or null"/);
});

test("JSON object defaults and saved values remain editable without coercion", () => {
  const metricParams = {
    id: "knn", family_id: "knn", family_name: "KNN", variant_id: "default",
    paradigm: "supervised", category: "classification", implementation_status: "implemented", availability: "available",
    default_parameters: { metric_params: { VI: [[1, 0], [0, 1]] } },
    parameters: { metric_params: { VI: [[1, 0], [0, 1]] } },
    parameter_schema: { metric_params: { type: "json", nullable: true, label: "Metric parameters" } },
  };
  const container = { innerHTML: "" };
  renderAlgorithmFamilies(container, [metricParams], { paradigm: "supervised", category: "classification" });
  assert.match(container.innerHTML, /data-default="\{&quot;VI&quot;:\[\[1,0\],\[0,1\]\]\}"/);
  assert.match(container.innerHTML, /value="\{&quot;VI&quot;:\[\[1,0\],\[0,1\]\]\}"/);
  const input = { dataset: { parameter: "metric_params", parameterType: "json" }, type: "text", value: '{"VI":[[1,0],[0,1]]}' };
  const selection = { value: "knn", parentElement: { querySelectorAll: () => [input] } };
  assert.deepEqual(readAlgorithmParameters({ querySelectorAll: (selector) => selector === "[data-algorithm-selection]" ? [selection] : [] }, ["knn"]), {
    knn: { metric_params: { VI: [[1, 0], [0, 1]] } },
  });
});

test("duplicate family variants are rejected instead of displayed twice", () => {
  assert.throws(() => groupAlgorithmFamilies([
    catalog[0],
    { ...catalog[1], variant_id: "gaussian" },
  ], "supervised", "classification"), /Duplicate variant/);
});

test("unimplemented variants are omitted and implemented variants keep stable IDs", () => {
  const container = { innerHTML: "" };
  renderAlgorithmFamilies(container, catalog, {
    paradigm: "supervised",
    category: "classification",
    selected: ["naive_bayes", "planned_variant"],
  });
  assert.match(container.innerHTML, /value="naive_bayes"[^>]*checked/);
  assert.doesNotMatch(container.innerHTML, /planned_variant|Not implemented/);
  assert.match(container.innerHTML, /Gaussian classifier\./);
  const gaussian = container.innerHTML.slice(
    container.innerHTML.indexOf('value="naive_bayes"'),
    container.innerHTML.indexOf('value="categorical_naive_bayes"'),
  );
  const categorical = container.innerHTML.slice(
    container.innerHTML.indexOf('value="categorical_naive_bayes"'),
    container.innerHTML.length,
  );
  assert.doesNotMatch(gaussian, /data-parameter="alpha"/);
  assert.match(categorical, /data-parameter="alpha"/);
});

test("variant menus and parameter controls stay compact until opened", () => {
  const familyContainer = { innerHTML: "" };
  renderAlgorithmFamilies(familyContainer, catalog, {
    paradigm: "supervised",
    category: "classification",
    selected: ["naive_bayes"],
  });
  assert.match(familyContainer.innerHTML, /data-variant-toggle/);
  assert.match(familyContainer.innerHTML, /data-variant-menu class="[^"]*hidden/);
  assert.match(familyContainer.innerHTML, /data-config-panel class="[^"]*hidden/);
  assert.doesNotMatch(familyContainer.innerHTML, /<details[^>]* open/);

  const singleContainer = { innerHTML: "" };
  renderAlgorithmFamilies(singleContainer, [catalog.find((algorithm) => algorithm.id === "knn")], {
    paradigm: "supervised",
    category: "classification",
    selected: ["knn"],
  });
  assert.doesNotMatch(singleContainer.innerHTML, /data-variant-toggle/);
  assert.match(singleContainer.innerHTML, /K-Nearest Neighbors/);
  assert.match(singleContainer.innerHTML, /data-config-panel class="[^"]*hidden/);
  assert.match(singleContainer.innerHTML, /data-parameter="n_neighbors"[^>]*min="1" step="1"/);
  assert.match(singleContainer.innerHTML, />K</);
  assert.match(singleContainer.innerHTML, /data-parameter-reset/);
  assert.match(singleContainer.innerHTML, /data-default="5"/);
  assert.match(singleContainer.innerHTML, /data-implementation-details/);
  assert.match(singleContainer.innerHTML, /sklearn\.neighbors\.KNeighborsClassifier/);
});

test("conditional estimator settings declare their dependency in the control markup", () => {
  const container = { innerHTML: "" };
  renderAlgorithmFamilies(container, [{
    id: "svm",
    family_id: "svm",
    family_name: "SVM",
    variant_id: "default",
    paradigm: "supervised",
    category: "classification",
    implementation_status: "implemented",
    availability: "available",
    parameters: { kernel: "rbf", degree: 3 },
    parameter_schema: {
      kernel: { type: "string", options: ["linear", "rbf", "poly"] },
      degree: { type: "integer", default: 3, minimum: 1, requires: { kernel: ["poly"] } },
    },
  }], { paradigm: "supervised", category: "classification", selected: ["svm"] });
  assert.match(container.innerHTML, /data-requires="\{&quot;all&quot;:\{&quot;kernel&quot;:\[&quot;poly&quot;\]\}\}"/);
  assert.match(container.innerHTML, /data-default="3"/);
});

test("conditional requirements normalize absent groups and reject explicitly malformed groups", () => {
  assert.deepEqual(parseParameterRequirements('{"all":{"kernel":["poly"]}}'), {
    all: { kernel: ["poly"] }, any: {},
  });
  assert.deepEqual(parseParameterRequirements('{"any":{"base_estimators":["knn"]}}'), {
    all: {}, any: { base_estimators: ["knn"] },
  });
  assert.deepEqual(parseParameterRequirements('{"all":{"nullable_controller":[null]},"any":{"strategy":["native"]}}'), {
    all: { nullable_controller: [null] }, any: { strategy: ["native"] },
  }, "null remains a valid allowed parameter value");
  assert.deepEqual(parseParameterRequirements('{"solver":["sgd"]}'), {
    all: { solver: ["sgd"] }, any: {},
  }, "legacy ungrouped dependencies remain supported as all-of requirements");
  assert.throws(() => parseParameterRequirements('{"all":{"kernel":["poly"]},"any":null}'), /requirement 'any' must be an object/);
  assert.throws(() => parseParameterRequirements('{"all":{"kernel":[]}}'), /non-empty list of allowed values/);
});

test("reset defaults restores parameter values without requesting an API", () => {
  const inputs = [
    { type: "number", dataset: { default: "5" }, value: "99" },
    { type: "checkbox", dataset: { default: "false" }, checked: true },
    { type: "number", dataset: { default: "" }, value: "0.75" },
  ];
  const panel = { dispatchEvent() {} };
  const owner = {
    querySelectorAll: () => inputs,
    querySelector: () => panel,
  };
  const resetButton = { closest: () => owner };
  const container = {
    innerHTML: "",
    dataset: {},
    querySelectorAll: () => [],
    addEventListener() {},
  };
  renderAlgorithmFamilies(container, [{
    id: "knn",
    family_id: "knn",
    family_name: "KNN",
    variant_id: "default",
    paradigm: "supervised",
    category: "classification",
    implementation_status: "implemented",
    availability: "available",
    parameters: { n_neighbors: 5 },
  }], { paradigm: "supervised", category: "classification" });
  container.onclick({ target: { closest: (selector) => selector === "[data-parameter-reset]" ? resetButton : null } });
  assert.equal(inputs[0].value, "5");
  assert.equal(inputs[1].checked, false);
  assert.equal(inputs[2].value, "");
});

test("Reset Defaults keeps the selected variant's defining solver", () => {
  const solver = { dataset: { default: "lbfgs" }, value: "saga", type: "select-one" };
  const panel = { dispatchEvent() {} };
  const owner = {
    dataset: { variantDefinitionParam: "solver", variantDefinitionValue: '"saga"' },
    querySelectorAll: () => [solver],
    querySelector: (selector) => selector === '[data-parameter="solver"]' ? solver : panel,
  };
  const resetButton = { closest: () => owner };
  const container = { innerHTML: "", dataset: {}, querySelectorAll: () => [], addEventListener() {} };
  renderAlgorithmFamilies(container, [{
    id: "logistic_regression", name: "Logistic Regression", family_id: "linear", family_name: "Linear",
    paradigm: "supervised", category: "classification", implementation_status: "implemented", availability: "available",
    parameters: { solver: "lbfgs" }, parameter_schema: { solver: { type: "string", options: ["lbfgs", "saga"] } },
  }], { paradigm: "supervised", category: "classification" });
  container.onclick({ target: { closest: (selector) => selector === "[data-parameter-reset]" ? resetButton : null } });
  assert.equal(solver.value, "saga");
});

test("Configure panels float outside scrollable variant menus without clipping", () => {
  const classes = new Set(["hidden"]);
  const panel = { classList: { contains: (name) => classes.has(name), add: (name) => classes.add(name), toggle: (name, force) => force ? classes.add(name) : classes.delete(name) }, style: {} };
  const owner = { querySelector: () => panel };
  const button = { closest: () => owner, getBoundingClientRect: () => ({ left: 40, bottom: 120 }), setAttribute() {} };
  const container = { innerHTML: "", dataset: {}, querySelectorAll: () => [], addEventListener() {} };
  renderAlgorithmFamilies(container, [{
    id: "logistic_regression", name: "Logistic Regression", family_id: "linear", family_name: "Linear",
    paradigm: "supervised", category: "classification", implementation_status: "implemented", availability: "available",
    parameters: { solver: "lbfgs" }, parameter_schema: { solver: { type: "string", options: ["lbfgs", "saga"] } },
  }], { paradigm: "supervised", category: "classification" });
  container.onclick({ target: { closest: (selector) => selector === "[data-config-toggle]" ? button : null } });
  assert.equal(classes.has("hidden"), false);
  assert.equal(panel.style.position, "fixed");
  assert.equal(panel.style.left, "40px");
  assert.equal(panel.style.top, "124px");
});

test("reset restores multi-select native composition locally", () => {
  const options = [{ value: "a", selected: false }, { value: "b", selected: false }, { value: "c", selected: true }];
  const input = { multiple: true, options, dataset: { default: '["a","b"]' } };
  const panel = { dispatchEvent() {} };
  const owner = { querySelectorAll: () => [input], querySelector: () => panel };
  const button = { closest: () => owner };
  const container = { innerHTML: "", dataset: {}, querySelectorAll: () => [], addEventListener() {} };
  renderAlgorithmFamilies(container, [{
    id: "voting_clf", family_id: "voting", family_name: "Voting", variant_id: "classifier",
    paradigm: "supervised", category: "classification", implementation_status: "implemented",
    availability: "available", parameters: { base_estimators: ["a", "b"] },
    parameter_schema: { base_estimators: { type: "choice_list", minimum_items: 2, maximum_items: 2, options: ["a", "b", "c"] } },
  }], { paradigm: "supervised", category: "classification" });
  container.onclick({ target: { closest: (selector) => selector === "[data-parameter-reset]" ? button : null } });
  assert.deepEqual(options.map((option) => option.selected), [true, true, false]);
});

test("Random Forest Regressor exposes its native zero leaf-weight default and bound", () => {
  const container = { innerHTML: "" };
  const algorithm = {
    id: "random_forest_reg",
    family_id: "random_forest",
    family_name: "Random Forest",
    variant_id: "regressor",
    paradigm: "supervised",
    category: "regression",
    implementation_status: "implemented",
    availability: "available",
    parameters: { min_weight_fraction_leaf: 0.0 },
    parameter_schema: {
      min_weight_fraction_leaf: { type: "number", label: "Minimum leaf weight", minimum: 0, maximum: 0.5 },
    },
  };
  renderAlgorithmFamilies(container, [algorithm], { paradigm: "supervised", category: "regression" });
  assert.match(container.innerHTML, /data-parameter="min_weight_fraction_leaf"[^>]*data-default="0"/);
  assert.match(container.innerHTML, /data-parameter="min_weight_fraction_leaf"[^>]*min="0" max="0\.5"/);
});

test("count and fraction estimator values keep explicit JSON semantic tags", () => {
  const container = { innerHTML: "" };
  const algorithm = {
    id: "random_forest_reg", family_id: "rf", family_name: "Random Forest", variant_id: "regressor",
    paradigm: "supervised", category: "regression", implementation_status: "implemented", availability: "available",
    parameters: { max_samples: null, max_features: 1.0 },
    parameter_schema: {
      max_samples: { type: "count_fraction", default_mode: "none", nullable: true, minimum: 1, maximum: "training_samples" },
      max_features: { type: "count_fraction", default_mode: "fraction", nullable: true, minimum: 1, maximum: "features" },
    },
  };
  renderAlgorithmFamilies(container, [algorithm], { paradigm: "supervised", category: "regression" });
  assert.match(container.innerHTML, /data-parameter-mode data-default-mode="none"/);
  assert.match(container.innerHTML, /data-parameter-mode data-default-mode="fraction"/);
  assert.match(container.innerHTML, /option value="none"[^>]*>Default \/ None/);
  const control = { querySelector: () => ({ value: "fraction" }) };
  const sample = { dataset: { parameter: "max_samples", parameterType: "count_fraction" }, type: "number", value: "1", closest: () => control };
  const selection = { value: "random_forest_reg", parentElement: { querySelectorAll: () => [sample] } };
  const read = () => readAlgorithmParameters({ querySelectorAll: (selector) => selector === "[data-algorithm-selection]" ? [selection] : [] }, ["random_forest_reg"]);
  assert.deepEqual(read().random_forest_reg.max_samples, { __mlbench_numeric_mode__: "fraction", value: 1 });
  control.querySelector = () => ({ value: "count" });
  assert.deepEqual(read().random_forest_reg.max_samples, { __mlbench_numeric_mode__: "count", value: 1 });
});

test("reset restores native count/fraction mode and clears stale values locally", () => {
  const mode = { value: "count", dataset: { defaultMode: "none" } };
  const native = { value: "log2", dataset: { defaultNative: "sqrt" }, options: [{ value: "sqrt" }, { value: "log2" }] };
  const label = { querySelector: (selector) => selector === "[data-parameter-mode]" ? mode : selector === "[data-parameter-native]" ? native : null };
  const input = { type: "number", dataset: { default: "", defaultMode: "none" }, value: "1", closest: () => label };
  const owner = { querySelectorAll: () => [input], querySelector: () => ({ dispatchEvent() {} }) };
  const resetButton = { closest: () => owner };
  const container = { innerHTML: "", dataset: {}, querySelectorAll: () => [], addEventListener() {} };
  renderAlgorithmFamilies(container, [{
    id: "random_forest_reg", family_id: "rf", family_name: "Random Forest", variant_id: "regressor",
    paradigm: "supervised", category: "regression", implementation_status: "implemented", availability: "available",
    parameters: { max_samples: null, max_features: 1.0 },
    parameter_schema: {
      max_samples: { type: "count_fraction", default_mode: "none", nullable: true },
      max_features: { type: "count_fraction", default_mode: "fraction" },
    },
  }], { paradigm: "supervised", category: "regression" });
  container.onclick({ target: { closest: (selector) => selector === "[data-parameter-reset]" ? resetButton : null } });
  assert.equal(mode.value, "none");
  assert.equal(input.value, "");
  assert.equal(native.value, "sqrt");
});

test("RANSAC Configure and Reset preserve native None without exposing infinite defaults", () => {
  const container = { innerHTML: "", dataset: {}, querySelectorAll: () => [], addEventListener() {} };
  const ransac = {
    id: "ransac_reg", family_id: "ransac_reg", family_name: "RANSAC Regression", variant_id: "default",
    paradigm: "supervised", category: "regression", implementation_status: "implemented", availability: "available",
    default_parameters: { max_trials: 100, stop_probability: 0.99, loss: "absolute_error" },
    parameters: { min_samples: null, residual_threshold: null },
    parameter_schema: {
      min_samples: { type: "count_fraction", default_mode: "none", nullable: true, minimum: 1, maximum: "training_samples" },
      residual_threshold: { type: "number", nullable: true, minimum: 0 },
    },
  };
  renderAlgorithmFamilies(container, [ransac], { paradigm: "supervised", category: "regression", selected: ["ransac_reg"] });
  assert.match(container.innerHTML, /data-parameter-reset/);
  assert.match(container.innerHTML, /data-parameter-mode data-default-mode="none"/);
  assert.doesNotMatch(container.innerHTML, /data-parameter="(?:max_skips|stop_n_inliers|stop_score)"/);

  const mode = { value: "fraction", dataset: { defaultMode: "none" } };
  const control = { querySelector: (selector) => selector === "[data-parameter-mode]" ? mode : null };
  const input = { type: "number", dataset: { parameter: "min_samples", parameterType: "count_fraction", default: "", defaultMode: "none" }, value: "0.5", closest: () => control };
  const selection = { value: "ransac_reg", parentElement: { querySelectorAll: () => [input] } };
  const read = () => readAlgorithmParameters({ querySelectorAll: (selector) => selector === "[data-algorithm-selection]" ? [selection] : [] }, ["ransac_reg"]);
  assert.deepEqual(read().ransac_reg.min_samples, { __mlbench_numeric_mode__: "fraction", value: 0.5 });

  const owner = { querySelectorAll: () => [input], querySelector: () => ({ dispatchEvent() {} }) };
  const reset = { closest: () => owner };
  container.onclick({ target: { closest: (selector) => selector === "[data-parameter-reset]" ? reset : null } });
  assert.equal(mode.value, "none");
  assert.equal(input.value, "");
  assert.deepEqual(read().ransac_reg.min_samples, { __mlbench_numeric_mode__: "none", value: null });
});

test("parameter values stay attached to their implementation ID", () => {
  const alpha = { dataset: { parameter: "alpha" }, type: "number", value: "2.5" };
  const variant = {
    value: "categorical_naive_bayes",
    parentElement: { querySelectorAll: () => [alpha] },
  };
  const container = {
    querySelectorAll: (selector) => selector === "[data-algorithm-selection]" ? [variant] : [],
  };
  assert.deepEqual(readAlgorithmParameters(container, ["categorical_naive_bayes"]), {
    categorical_naive_bayes: { alpha: 2.5 },
  });
  assert.deepEqual(selectedAlgorithmIds({
    querySelectorAll: () => [{ value: "categorical_naive_bayes" }],
  }), ["categorical_naive_bayes"]);
});

test("an explicit nullable parameter override is displayed instead of the native default", () => {
  const nullable = {
    ...catalog[0],
    id: "example_nullable",
    parameters: { min_categories: 4 },
    parameter_schema: { min_categories: { type: "integer", nullable: true } },
  };
  const container = { innerHTML: "" };
  renderAlgorithmFamilies(container, [nullable], {
    paradigm: "supervised", category: "classification", selected: [nullable.id],
    parameterValues: { [nullable.id]: { min_categories: null } },
  });
  assert.match(container.innerHTML, /data-parameter="min_categories"[^>]*value=""/);
});

test("parameter controls merge native defaults with documented discovery overrides", () => {
  const container = { innerHTML: "" };
  renderAlgorithmFamilies(container, [{
    ...catalog[0], id: "defaults_merge", default_parameters: { n_neighbors: 5, metric: "minkowski" },
    parameters: { metric: "euclidean" },
    parameter_schema: { n_neighbors: { type: "integer", minimum: 1 }, metric: { type: "string", options: ["minkowski", "euclidean"] } },
  }], { paradigm: "supervised", category: "classification", selected: ["defaults_merge"] });
  assert.match(container.innerHTML, /data-parameter="n_neighbors"[^>]*value="5"/);
  assert.match(container.innerHTML, /data-parameter="metric"[^>]*data-default="euclidean"[^>]*>[\s\S]*<option value="euclidean" selected/);
});

test("Bagging Configure shows native max_samples None and restores it without a request", () => {
  const container = { innerHTML: "", dataset: {}, querySelectorAll: () => [], addEventListener() {} };
  const bagging = {
    ...catalog[0], id: "bagging_reg", family_id: "bagging", family_name: "Bagging",
    default_parameters: { max_samples: null, max_features: 1.0 },
    parameters: { max_samples: null, max_features: 1.0 },
    parameter_schema: {
      max_samples: { type: "count_fraction", label: "Samples per estimator", default_mode: "none", nullable: true, minimum: 1, maximum: "training_samples" },
      max_features: { type: "count_fraction", label: "Features per estimator", default_mode: "fraction", minimum: 1, maximum: "features" },
    },
  };
  renderAlgorithmFamilies(container, [bagging], {
    paradigm: "supervised", category: "classification", selected: [bagging.id],
  });
  assert.match(container.innerHTML, /data-parameter="max_samples"[^>]*data-default=""[^>]*data-default-mode="none"[^>]*value=""/);
  assert.match(container.innerHTML, /<option value="none" selected>Default \/ None<\/option>/);
  assert.match(container.innerHTML, /data-parameter="max_features"[^>]*data-default-mode="fraction"[^>]*value="1"/);

  const sampleMode = { value: "count", dataset: { defaultMode: "none" } };
  const featureMode = { value: "count", dataset: { defaultMode: "fraction" } };
  const sample = { type: "number", value: "1", dataset: { default: "", defaultMode: "none" }, closest: () => ({ querySelector: (selector) => selector === "[data-parameter-mode]" ? sampleMode : null }) };
  const features = { type: "number", value: "3", dataset: { default: "1", defaultMode: "fraction" }, closest: () => ({ querySelector: (selector) => selector === "[data-parameter-mode]" ? featureMode : null }) };
  const panel = { dispatchEvent() {} };
  const owner = {
    querySelectorAll: () => [sample, features],
    querySelector: (selector) => selector === "[data-config-panel]" ? panel : null,
  };
  const resetButton = { closest: () => owner };
  container.onclick({ target: { closest: (selector) => selector === "[data-parameter-reset]" ? resetButton : null } });
  assert.equal(sampleMode.value, "none");
  assert.equal(sample.value, "");
  assert.equal(featureMode.value, "fraction");
  assert.equal(features.value, "1");
});

test("legacy compatibility aliases are hidden and tree criteria use a parameter selector", () => {
  const tree = [
    {
      id: "decision_tree_clf",
      family_id: "decision_tree",
      family_name: "Decision Tree",
      variant_id: "cart",
      variant_name: "CART",
      paradigm: "supervised",
      category: "classification",
      implementation_status: "implemented",
      availability: "available",
      parameters: { criterion: "gini" },
      parameter_schema: {
        criterion: { type: "string", label: "Criterion", options: ["gini", "entropy"] },
      },
    },
    {
      id: "decision_tree_id3",
      family_id: "decision_tree",
      family_name: "Decision Tree",
      variant_id: "legacy_entropy",
      compatibility_alias_of: "decision_tree_clf",
      paradigm: "supervised",
      category: "classification",
      implementation_status: "implemented",
      availability: "available",
      parameters: {},
    },
    {
      id: "categorical_id3",
      family_id: "decision_tree",
      family_name: "Decision Tree",
      variant_id: "categorical_id3",
      paradigm: "supervised",
      category: "classification",
      implementation_status: "implemented",
      availability: "available",
      parameters: {},
    },
  ];
  const families = groupAlgorithmFamilies(tree, "supervised", "classification");
  assert.equal(families.length, 1);
  assert.deepEqual(families[0].variants.map((item) => item.id), [
    "decision_tree_clf",
    "categorical_id3",
  ]);
  const container = { innerHTML: "" };
  renderAlgorithmFamilies(container, tree, {
    paradigm: "supervised",
    category: "classification",
    selected: ["decision_tree_clf"],
  });
  assert.match(container.innerHTML, /<select data-parameter="criterion"/);
  assert.match(container.innerHTML, /<option value="entropy"/);
  assert.doesNotMatch(container.innerHTML, /decision_tree_id3/);
});

test("intrinsically high-cost algorithms show a text warning and retain native configuration controls", () => {
  const expensive = [{
    id: "gaussian_process_clf", name: "Gaussian Process Classifier", family_id: "gaussian_process_clf",
    family_name: "Gaussian Process Classifier", paradigm: "supervised", category: "classification",
    implementation_status: "implemented", availability: "available", cost_metadata: {
      level: "intrinsic", high_cost: true, requires_workload_confirmation: true,
      explanation: "Dense kernel storage grows quadratically with rows; fit work grows cubically.",
    }, parameters: { kernel: "native", kernel_parameters: {} }, parameter_schema: {
      kernel: { type: "string", options: ["native", "rbf"] },
      kernel_parameters: { type: "json" },
    },
  }];
  const container = { innerHTML: "" };
  renderAlgorithmFamilies(container, expensive, { paradigm: "supervised", category: "classification", selected: [] });
  assert.match(container.innerHTML, /cost-option--high/);
  assert.match(container.innerHTML, /Gaussian Process Classifier/);
  assert.doesNotMatch(container.innerHTML, /bg-red-|bg-orange-|High Computational Cost<\/span>/);
  assert.match(container.innerHTML, /High computational cost\./);
  assert.match(container.innerHTML, /quadratically with rows/);
  assert.match(container.innerHTML, /data-parameter="kernel_parameters"/);
  assert.doesNotMatch(container.innerHTML, /checked/);
});


test("family cards show full variant names and live selected counts without hiding Configure controls", () => {
  const variants = ["forest_alpha", "forest_beta"].map((id, index) => ({
    id, name: index ? "Extraordinarily Long Randomized Forest Regressor" : "Extraordinarily Long Randomized Forest Classifier",
    family_id: "forest", family_name: "Forests and Randomized Trees", variant_id: id,
    paradigm: "supervised", category: "classification", implementation_status: "implemented",
    availability: "available", parameters: { max_depth: 0 }, parameter_schema: { max_depth: { type: "integer", default: 0 } },
  }));
  const container = { innerHTML: "", dataset: {}, querySelectorAll: () => [] };
  renderAlgorithmFamilies(container, variants, { paradigm: "supervised", category: "classification" });
  assert.match(container.innerHTML, /Forests and Randomized Trees/);
  assert.match(container.innerHTML, /0 selected/);
  for (const variant of variants) assert.match(container.innerHTML, new RegExp(variant.name));
  assert.match(container.innerHTML, /data-variant-menu/);
  assert.match(container.innerHTML, /aria-label="Configure/);
});

test("solver variants are selectable independently, preserve native parameters, and remove by stable key", () => {
  const algorithm = {
    id: "logistic_regression", name: "Logistic Regression", family_id: "linear", family_name: "Linear Models",
    paradigm: "supervised", category: "classification", availability: "available", implementation_status: "implemented",
    parameters: { solver: "lbfgs", C: 2, max_iter: 100 },
    parameter_schema: { solver: { type: "string", label: "Solver", options: ["lbfgs", "liblinear", "saga"] }, C: { type: "number", default: 1 } },
  };
  const modes = selectableParameterVariants(algorithm);
  assert.deepEqual(modes.map((item) => item.value), ["lbfgs", "liblinear", "saga"]);
  let sequence = 0;
  const first = createAlgorithmVariantInstance(algorithm, "solver", "liblinear", () => `cfg_variant_${++sequence}`);
  const second = createAlgorithmVariantInstance(algorithm, "solver", "saga", () => `cfg_variant_${++sequence}`);
  assert.equal(first.algorithm_id, algorithm.id);
  assert.equal(first.label, "Logistic Regression — Liblinear");
  assert.equal(first.parameters.solver, "liblinear");
  assert.equal(first.parameters.C, 2);
  assert.equal(second.parameters.solver, "saga");
  second.parameters.C = 4;
  assert.equal(first.parameters.C, 2);
  assert.deepEqual(removeAlgorithmVariantInstance([first, second], algorithmVariantKey(algorithm.id, "solver", "liblinear")), [second]);
  const container = { innerHTML: "", dataset: {}, querySelectorAll: () => [] };
  renderAlgorithmFamilies(container, [algorithm], { paradigm: "supervised", category: "classification" });
  assert.match(container.innerHTML, /data-selection-variant/);
  assert.match(container.innerHTML, /native default: Solver: lbfgs/);
  assert.match(container.innerHTML, /data-variant-definition-param="solver"/);
  assert.match(container.innerHTML, /SAGA/);
});



test("configuration-dependent cost remains a contextual warning outside the high-cost section", () => {
  const estimator = [{
    id: "ransac_reg", name: "RANSAC Regressor", family_id: "ransac_reg", family_name: "RANSAC Regression",
    paradigm: "supervised", category: "regression", implementation_status: "implemented", availability: "available",
    cost_metadata: { level: "configuration_dependent", high_cost: false, explanation: "Cost grows with trials and rows." },
    parameters: { max_trials: 100 }, parameter_schema: { max_trials: { type: "integer", default: 100 } },
  }];
  const container = { innerHTML: "" };
  renderAlgorithmFamilies(container, estimator, { paradigm: "supervised", category: "regression" });
  assert.match(container.innerHTML, /RANSAC Regressor/);
  assert.match(container.innerHTML, /data-cost-warning/);
  assert.match(container.innerHTML, /Cost grows with trials and rows/);
  assert.match(container.innerHTML, /cost-option--elevated/);
  assert.doesNotMatch(container.innerHTML, /border-red-800/);
});

test("thin cost-warning borders and explanations render across all eight learning categories", () => {
  const categories = [
    ["supervised", "classification", "logistic_regression"],
    ["supervised", "regression", "quantile_reg"],
    ["unsupervised", "clustering", "bisecting_kmeans"],
    ["unsupervised", "dimensionality_reduction", "incremental_pca"],
    ["unsupervised", "anomaly_detection", "local_outlier_factor"],
    ["semi_supervised", "classification", "label_propagation"],
    ["self_supervised", "reconstruction", "linear_autoencoder"],
    ["reinforcement", "value_based", "q_learning"],
  ];
  for (const [paradigm, category, id] of categories) {
    const algorithm = { id, name: id, paradigm, category, family_id: id, family_name: id,
      implementation_status: "implemented", availability: "available", parameters: {}, parameter_schema: {},
      cost_metadata: { level: "configuration_dependent", explanation: `${id} workload depends on configuration.` } };
    const container = { innerHTML: "" };
    renderAlgorithmFamilies(container, [algorithm], { paradigm, category });
    assert.match(container.innerHTML, /data-cost-warning/, id);
    assert.match(container.innerHTML, /cost-option--elevated/, id);
    assert.match(container.innerHTML, new RegExp(`${id} workload depends on configuration`), id);
  }
});

test("QuantileRegressor receives its configuration-dependent cost warning", () => {
  const estimator = [{ id: "quantile_reg", name: "Quantile Regression", family_id: "quantile_reg",
    family_name: "Quantile Regression", paradigm: "supervised", category: "regression",
    implementation_status: "implemented", availability: "available",
    cost_metadata: { level: "configuration_dependent", explanation: "Linear-programming work and dense design-matrix memory grow with rows, transformed width, iterations, and search repeats." },
    parameters: { max_iter: 1000 }, parameter_schema: {} }];
  const container = { innerHTML: "" };
  renderAlgorithmFamilies(container, estimator, { paradigm: "supervised", category: "regression" });
  assert.match(container.innerHTML, /cost-option--elevated/);
  assert.match(container.innerHTML, /Linear-programming work and dense design-matrix memory/);
});

test("Logistic LBFGS and SAGA and SVC RBF and Linear are direct checkbox options", () => {
  const catalog = [
    { id: "logistic_regression", name: "Logistic Regression", parameters: { solver: "auto", C: 1 },
      parameter_schema: { solver: { options: ["auto", "lbfgs", "saga"] } } },
    { id: "svm", name: "Support Vector Classifier", parameters: { kernel: "rbf", C: 1 },
      parameter_schema: { kernel: { options: ["rbf", "linear", "poly", "sigmoid"] } } },
  ].map((item) => ({ paradigm: "supervised", category: "classification", ...item }));
  let sequence = 0;
  const modes = [[catalog[0], "solver", "lbfgs"], [catalog[0], "solver", "saga"],
    [catalog[1], "kernel", "rbf"], [catalog[1], "kernel", "linear"]];
  const instances = modes.map(([algorithm, axis, value]) =>
    createAlgorithmVariantInstance(algorithm, axis, value, () => "cfg_choice_" + ++sequence));
  assert.deepEqual(instances.map((item) => item.label), [
    "Logistic Regression — LBFGS", "Logistic Regression — SAGA",
    "Support Vector Classifier — RBF", "Support Vector Classifier — Linear",
  ]);
  instances[0].parameters.C = 3;
  assert.equal(instances[1].parameters.C, 1);
  const container = { innerHTML: "" };
  const options = { paradigm: "supervised", instances, allowDuplication: true };
  renderAlgorithmFamilies(container, catalog, options);
  assert.doesNotMatch(container.innerHTML, /<details[^>]*>[^<]*<summary[^>]*>[^<]*variants/);
  assert.match(container.innerHTML, /id="svm-kernel-rbf"[^>]*checked/);
  assert.match(container.innerHTML, /id="svm-kernel-linear"[^>]*checked/);
  assert.match(container.innerHTML, /RBF · Native default/);
  assert.match(container.innerHTML, /data-duplicate-variant/);
  const remaining = removeAlgorithmVariantInstance(instances, instances[0].selection_variant_key);
  renderAlgorithmFamilies(container, catalog, { ...options, instances: remaining });
  assert.doesNotMatch(container.innerHTML, /id="logistic_regression-solver-lbfgs"[^>]*checked/);
  assert.match(container.innerHTML, /id="logistic_regression-solver-saga"[^>]*checked/);
  assert.equal(remaining.length, 3);
});

test("parent selection and a native-default variant restore as one canonical configuration", () => {
  const catalog = [
    ["gamma_reg", "solver", "auto"], ["logistic_regression", "solver", "auto"],
    ["knn_reg", "algorithm", "auto"], ["svm", "kernel", "rbf"],
    ["ridge_regression", "solver", "auto"], ["mlp_reg", "solver", "adam"],
  ].map(([id, parameter, nativeValue]) => ({
    id, name: id, paradigm: "supervised", category: "regression",
    default_parameters: { [parameter]: nativeValue, alpha: 1 },
    parameters: { [parameter]: nativeValue, alpha: 1 },
    parameter_schema: { [parameter]: { options: [nativeValue, "alternate"] } },
  }));
  const ids = catalog.map((item) => item.id);
  const staleNativeInstances = catalog.map((algorithm, index) => {
    const [parameter, value] = Object.entries(algorithm.parameters)[0];
    return { instance_id: `legacy_${index}`, algorithm_id: algorithm.id,
      selection_variant_key: algorithmVariantKey(algorithm.id, parameter, value),
      parameters: { ...algorithm.parameters } };
  });
  const distinct = { instance_id: "custom", algorithm_id: "gamma_reg", parameters: { solver: "lbfgs", alpha: 2 } };
  const intentionalDuplicate = { instance_id: "explicit-copy", algorithm_id: "gamma_reg", parameters: { solver: "auto", alpha: 1 } };
  const kept = removeCanonicalNativeDefaultInstances(ids, [...staleNativeInstances, distinct, intentionalDuplicate], catalog);
  assert.deepEqual(kept, [distinct, intentionalDuplicate]);
  assert.equal(removeCanonicalNativeDefaultInstances(["gamma_reg"], [distinct], catalog).length, 1);
});

test("Extra Tree criterion and splitter variants render directly; HGB classifier has no false loss variant", () => {
  const extraTree = {
    id: "extra_tree_clf", name: "Extra Tree Classifier", paradigm: "supervised", category: "classification",
    availability: "available", implementation_status: "implemented",
    default_parameters: { criterion: "gini", splitter: "random" }, parameters: { criterion: "gini", splitter: "random" },
    parameter_schema: {
      criterion: { type: "string", label: "Criterion", options: ["gini", "entropy", "log_loss"] },
      splitter: { type: "string", label: "Splitter", options: ["best", "random"] },
    },
  };
  const modes = selectableParameterVariants(extraTree);
  assert.ok(modes.some((item) => item.parameter === "criterion" && item.value === "entropy"));
  assert.ok(modes.some((item) => item.parameter === "splitter" && item.value === "best"));
  const container = { innerHTML: "" };
  renderAlgorithmFamilies(container, [extraTree], { paradigm: "supervised", category: "classification" });
  assert.match(container.innerHTML, /Criterion variants/);
  assert.match(container.innerHTML, /Splitter variants/);
  assert.match(container.innerHTML, /Native default/);

  const histogram = {
    ...extraTree, id: "hist_gradient_boosting_clf", name: "Histogram Gradient Boosting Classifier",
    default_parameters: { loss: "log_loss" }, parameters: { loss: "log_loss" },
    parameter_schema: { loss: { type: "string", label: "Loss", options: ["log_loss"] } },
  };
  assert.deepEqual(selectableParameterVariants(histogram), []);
});

test("nullable JSON defaults render as null and preserve structured and string values", () => {
  const algorithm = { id: "knn_reg", name: "KNN", paradigm: "supervised", category: "regression",
    parameters: { metric_params: null, metric: "minkowski", enabled: true, n_neighbors: 5 },
    parameter_schema: { metric_params: { type: "json", nullable: true }, metric: { type: "string" },
      enabled: { type: "checkbox" }, n_neighbors: { type: "integer" } } };
  const container = { innerHTML: "" };
  renderAlgorithmFamilies(container, [algorithm], { paradigm: "supervised", category: "regression" });
  assert.match(container.innerHTML, /data-parameter="metric_params"[^>]*data-default="" value=""/);
  assert.doesNotMatch(container.innerHTML, /data-parameter="metric_params"[^>]*value="&quot;&quot;"/);
  const input = { dataset: { parameter: "metric_params", parameterType: "json" }, type: "text", value: "" };
  const selection = { value: "knn_reg", parentElement: { querySelectorAll: () => [input] } };
  const read = () => readAlgorithmParameters({ querySelectorAll: () => [selection] }, ["knn_reg"]).knn_reg.metric_params;
  assert.equal(read(), null);
  input.value = "{}";
  assert.deepEqual(read(), {});
  input.value = '""';
  assert.equal(read(), "");
});

test("precomputed SVM is an explicit advanced kernel variant with dataset contract help", () => {
  const algorithm = { id: "svm", name: "SVC", family_id: "svm", family_name: "Support Vector Machines",
    paradigm: "supervised", category: "classification", implementation_status: "implemented", availability: "available",
    parameters: { kernel: "rbf", C: 1 }, default_parameters: { kernel: "rbf", C: 1 },
    parameter_schema: { kernel: { type: "string", label: "Kernel", options: ["linear", "rbf", "precomputed"],
      help: "Assign kernel sample IDs and kernel values." }, C: { type: "number" } } };
  const variants = selectableParameterVariants(algorithm);
  assert.ok(variants.some((variant) => variant.parameter === "kernel" && variant.value === "precomputed"));
  const container = { innerHTML: "" };
  renderAlgorithmFamilies(container, [algorithm], { paradigm: "supervised", category: "classification", selected: ["svm"] });
  assert.match(container.innerHTML, /Advanced input · explicit confirmation/);
  assert.match(container.innerHTML, /border-violet-500\/70/);
  assert.match(container.innerHTML, /kernel::&lt;sample-id&gt;/);
  const precomputedInput = container.innerHTML.match(/<input[^>]*data-selection-variant[^>]*data-variant-value="&quot;precomputed&quot;"[^>]*>/)?.[0] || "";
  assert.ok(precomputedInput);
  assert.doesNotMatch(precomputedInput, / checked /);
});

test("family dropdown state permits one open group and survives only valid rerenders", () => {
  const state = createFamilyDropdownState();
  assert.equal(state.toggle("linear"), "linear");
  assert.equal(state.toggle("tree"), "tree");
  assert.equal(state.current(), "tree");
  assert.equal(state.retain(["linear", "tree"]), "tree");
  assert.equal(state.toggle("tree"), null);
  state.toggle("neighbors");
  assert.equal(state.retain(["linear"]), null);
  state.toggle("ensemble");
  state.close();
  assert.equal(state.current(), null);
});

test("family menu rendering keeps exactly one family open and toggles the active family closed", () => {
  const makeClassList = () => {
    const classes = new Set(["hidden"]);
    return { classes, add: (name) => classes.add(name), remove: (name) => classes.delete(name) };
  };
  const cards = ["trees", "neighbors"].map((id) => {
    const menu = { classList: makeClassList() };
    const toggle = { attributes: {}, setAttribute(name, value) { this.attributes[name] = value; } };
    return { dataset: { familyCard: id }, menu, toggle,
      querySelector: (selector) => selector === "[data-variant-menu]" ? menu : toggle };
  });
  const container = { querySelectorAll: (selector) => selector === "[data-family-card]" ? cards
    : selector === "[data-variant-menu]" ? cards.map((card) => card.menu)
      : cards.map((card) => card.toggle) };
  const state = createFamilyDropdownState();
  toggleFamilyDropdown(container, state, "trees");
  assert.equal(cards[0].menu.classList.classes.has("hidden"), false);
  assert.equal(cards[0].toggle.attributes["aria-expanded"], "true");
  toggleFamilyDropdown(container, state, "neighbors");
  assert.equal(cards[0].menu.classList.classes.has("hidden"), true);
  assert.equal(cards[0].toggle.attributes["aria-expanded"], "false");
  assert.equal(cards[1].menu.classList.classes.has("hidden"), false);
  toggleFamilyDropdown(container, state, "neighbors");
  assert.equal(cards[1].menu.classList.classes.has("hidden"), true);
});

test("variant cost metadata renders at the option and local workload updates its level", () => {
  const logistic = { id: "logistic_regression", name: "Logistic Regression", family_id: "logistic_regression",
    paradigm: "supervised", category: "classification", implementation_status: "implemented", availability: "available",
    parameters: { solver: "auto" }, parameter_schema: { solver: { label: "Solver", options: ["auto", "lbfgs", "newton-cholesky"] } },
    cost_metadata: { level: "ordinary", variant_options: [
      { parameter: "solver", value: "newton-cholesky", level: "configuration_dependent", explanation: "Dense Hessian memory grows quadratically." },
    ] } };
  const container = { innerHTML: "" };
  renderAlgorithmFamilies(container, [logistic], { paradigm: "supervised", category: "classification" });
  assert.match(container.innerHTML, /data-variant-option[^>]*data-base-cost-level="configuration_dependent"/);
  assert.match(container.innerHTML, /data-cost-indicator="elevated"/);
  assert.match(container.innerHTML, /Dense Hessian memory grows quadratically/);
  assert.doesNotMatch(container.innerHTML.match(/<div data-family-card[^>]*>/)?.[0] || "", /cost-option--/);

  const classes = new Set();
  const indicator = { dataset: {}, classList: { toggle: (name, enabled) => enabled ? classes.add(name) : classes.delete(name) } };
  const costItem = { dataset: { baseCostLevel: "ordinary", costAlgorithm: "logistic_regression", costConfigurationId: "" },
    classList: { toggle: (name, enabled) => enabled ? classes.add(name) : classes.delete(name) },
    querySelector: () => indicator };
  const liveContainer = { querySelectorAll: () => [costItem] };
  applyVariantWorkloadCosts(liveContainer, { contributors: [{ id: "logistic_regression", fitUnits: 550 }] },
    { warningFitUnits: 500, softFitLimit: 5000 });
  assert.equal(costItem.dataset.costLevel, "elevated");
  assert.equal(indicator.dataset.costIndicator, "elevated");
  applyVariantWorkloadCosts(liveContainer, { contributors: [{ id: "logistic_regression", fitUnits: 6000 }] },
    { warningFitUnits: 500, softFitLimit: 5000 });
  assert.equal(costItem.dataset.costLevel, "high");
  assert.equal(classes.has("cost-option--high"), true);
  applyVariantWorkloadCosts(liveContainer, null, { warningFitUnits: 500, softFitLimit: 5000 });
  assert.equal(costItem.dataset.costLevel, "ordinary");
  assert.equal(classes.has("cost-option--high"), false);
});

test("categorical estimators disclose continuous/high-cardinality compatibility and explicit fold-local discretization", () => {
  for (const id of ["categorical_id3", "categorical_naive_bayes"]) {
    const algorithm = { id, name: id, paradigm: "supervised", category: "classification", availability: "available", parameters: {} };
    const container = { innerHTML: "" };
    renderAlgorithmFamilies(container, [algorithm], { paradigm: "supervised", category: "classification" });
    assert.match(container.innerHTML, /data-compatibility-warning/);
    assert.match(container.innerHTML, /high-cardinality/);
    assert.match(container.innerHTML, /fold-local discretization/);
    assert.match(container.innerHTML, /will not change it automatically/);
  }
});
