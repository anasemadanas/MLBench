import assert from "node:assert/strict";
import test from "node:test";
import {
  groupAlgorithmFamilies,
  readAlgorithmParameters,
  renderAlgorithmFamilies,
  selectedAlgorithmIds,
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
    "planned_variant",
  ]);
  assert.equal(groupAlgorithmFamilies(catalog, "unsupervised", "clustering")[0].variants[0].id, "kmeans");
  assert.equal(groupAlgorithmFamilies(catalog, "reinforcement").length, 0);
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
  assert.doesNotMatch(familyContainer.innerHTML, /<details/);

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
