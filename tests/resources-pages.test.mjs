import test from "node:test";
import assert from "node:assert/strict";
import { access, readFile } from "node:fs/promises";
import { demoDefinitions, datasetTutorials, parameterOptionRecords } from "../static/js/knowledge-content.mjs";
import { renderDemo } from "../static/js/knowledge-demos.mjs";
import { encyclopediaSections, encyclopediaCounts } from "../static/js/knowledge-encyclopedia.mjs";

const pageFiles = [
  ["libraries", "library-directory.html"],
  ["mathematics", "mathematical-foundations.html"],
  ["demonstrations", "interactive-demonstrations.html"],
  ["datasets", "dataset-tutorials.html"],
  ["advanced", "advanced-methods.html"],
];

test("dedicated Resources pages share one lazy local renderer and do not introduce API calls", async () => {
  const renderer = await readFile(new URL("../static/js/resources-page.mjs", import.meta.url), "utf8");
  const nav = await readFile(new URL("../static/js/top-navigation.mjs", import.meta.url), "utf8");
  const knowledgePage = await readFile(new URL("../static/knowledge-center.html", import.meta.url), "utf8");
  const knowledgeRenderer = await readFile(new URL("../static/js/knowledge-center-page.mjs", import.meta.url), "utf8");
  for (const [key, file] of pageFiles) {
    await access(new URL(`../static/${file}`, import.meta.url));
    const page = await readFile(new URL(`../static/${file}`, import.meta.url), "utf8");
    assert.match(page, new RegExp(`data-resource-page="${key}"`));
    assert.match(page, /resources-page\.css/);
  }
  for (const label of ["Knowledge Center", "Library Directory", "Mathematical Foundations", "Interactive Demonstrations", "Dataset Tutorials", "Advanced Methods"]) assert.ok(nav.includes(label));
  assert.match(renderer, /import\("\.\/knowledge-libraries\.mjs"\)/);
  assert.match(renderer, /import\("\.\/knowledge-encyclopedia\.mjs"\)/);
  assert.match(renderer, /import\("\.\/knowledge-content\.mjs"\)/);
  assert.doesNotMatch(renderer, /\bfetch\s*\(|XMLHttpRequest|benchmark\s*\(|\.fit\s*\(/);
  assert.match(renderer, /does not upload a dataset or submit a benchmark/);
  assert.match(renderer, /entry\.variants, entry\.description, entry\.implementation, entry\.objective, entry\.cost, entry\.library_availability, entry\.support_status, \...\(entry\.references \|\| \[\]\)/);
  for (const link of ["library-directory", "mathematical-foundations", "interactive-demonstrations", "dataset-tutorials", "advanced-methods"]) assert.ok(knowledgePage.includes(`href="/${link}.html"`), `Knowledge Center should link to ${link}`);
  assert.doesNotMatch(knowledgePage, /id="libraryList"|id="datasetTutorialList"|id="demoList"|id="learningPathList"|id="comparisonGuideList"/);
  assert.doesNotMatch(knowledgeRenderer, /from "\.\/knowledge-libraries\.mjs"|knowledge-demos\.mjs|function renderDatasetTutorials/);
  assert.match(knowledgeRenderer, /legacyResourceDestinations/);
  assert.match(knowledgeRenderer, /legacyGuideDestinations/);
});

test("dataset tutorials cover all eight executable categories and existing specialized fixtures", async () => {
  assert.ok(datasetTutorials.length >= 15);
  for (const category of ["Classification", "Regression", "Clustering", "Dimensionality reduction", "Anomaly detection", "Semi-supervised", "Self-supervised", "Reinforcement"]) {
    assert.ok(datasetTutorials.some((item) => item.paradigm.toLowerCase().includes(category.toLowerCase())), `missing ${category}`);
  }
  for (const item of datasetTutorials) {
    assert.ok(item.file && item.roles && item.recipe && item.evaluation && item.interpret, `${item.paradigm} tutorial fields`);
    for (const file of item.file.split(/\s+and\s+/)) await access(new URL(`../${file}`, import.meta.url));
  }
  assert.ok(datasetTutorials.some((item) => /precomputed.kernel/i.test(item.paradigm)));
  assert.ok(datasetTutorials.some((item) => /group-aware|temporal/i.test(item.paradigm)));
});

test("Mathematical Foundations includes distinct numerical solvers with explicit support and references", () => {
  const section = encyclopediaSections.find((item) => item.id === "foundations");
  const entries = section.groups.flatMap((group) => group.entries);
  const names = new Set(entries.map((entry) => entry.name));
  for (const name of ["Gaussian Elimination", "Gauss-Jordan Elimination", "LU Decomposition", "Cholesky Decomposition", "Jacobi Iteration", "Gauss-Seidel Iteration", "Successive Over-Relaxation", "Conjugate Gradient", "GMRES", "LSQR and LSMR", "Bisection", "False Position", "Fixed-Point Iteration", "Newton-Raphson", "Secant Method"]) assert.ok(names.has(name), `missing ${name}`);
  const numerical = entries.filter((entry) => ["Gaussian Elimination", "Gauss-Jordan Elimination", "LU Decomposition", "Cholesky Decomposition", "Jacobi Iteration", "Gauss-Seidel Iteration", "Successive Over-Relaxation", "Conjugate Gradient", "GMRES", "LSQR and LSMR", "Bisection", "False Position", "Fixed-Point Iteration", "Newton-Raphson", "Secant Method"].includes(entry.name));
  assert.ok(numerical.every((entry) => entry.support_status === "unsupported" && entry.references.length && entry.description && entry.variants && entry.objective && entry.cost));
  assert.ok(encyclopediaCounts.topics >= 323);
});

class DemoHost {
  constructor() { this.controls = new DemoControls(); this.result = { textContent: "", innerHTML: "" }; this.innerHTML = ""; }
  querySelector(selector) {
    if (selector === "[data-controls]") return this.controls;
    if (selector === "[data-output]") return this.result;
    const match = selector.match(/\[data-value=['"]?([^\]'\"]+)/);
    return match ? this.controls.inputs.get(match[1]) || null : null;
  }
}
class DemoControls {
  constructor() { this.inputs = new Map(); this.innerHTML = ""; }
  set innerHTML(html) {
    this._html = html;
    this.inputs.clear();
    for (const match of html.matchAll(/data-value="([^\"]+)"\s+value="([^\"]+)"/g)) this.inputs.set(match[1], { value: match[2] });
  }
  get innerHTML() { return this._html; }
  addEventListener() {}
}

test("every listed deterministic demonstration renders locally with finite bounded output", () => {
  assert.equal(demoDefinitions.length, 25);
  const ids = new Set();
  for (const [id] of demoDefinitions) {
    assert.ok(!ids.has(id), `duplicate demo ${id}`);
    ids.add(id);
    const host = new DemoHost();
    renderDemo(id, host);
    assert.ok(host.result.textContent.length > 15, `${id} should render a worked result`);
    assert.doesNotMatch(host.result.textContent, /NaN|Infinity|undefined demonstration/);
  }
  const linear = new DemoHost(); renderDemo("linear-system", linear);
  assert.match(linear.result.textContent, /solution x=1\.60000, y=1\.80000/);
  const root = new DemoHost(); renderDemo("root-finding", root);
  assert.match(root.result.textContent, /bracket is preserved/);
  const sarsa = new DemoHost(); renderDemo("sarsa", sarsa);
  assert.match(sarsa.result.textContent, /next action actually selected/);
});

test("option-level statuses remain typed and explicit for supported, restricted, unsupported, deprecated, and inapplicable values", () => {
  const options = parameterOptionRecords({
    options: ["native", "bounded", true], restricted_options: ["bounded"],
    unsupported_options: ["callable"], deprecated_options: ["legacy"],
    not_applicable_options: ["precomputed"],
    option_restrictions: { bounded: "dense memory guard applies" },
  });
  assert.deepEqual(options.map(({ value, status }) => [value, status]), [
    ["native", "supported"], ["bounded", "supported with restrictions"], [true, "supported"],
    ["callable", "unsupported"], ["legacy", "deprecated"], ["precomputed", "not applicable"],
  ]);
  assert.match(options.find((item) => item.value === "bounded").description, /memory guard/);
});
