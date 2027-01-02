import assert from "node:assert/strict";
import test from "node:test";
import { exportFeatureRankingCsv, exportFeatureRankingJson, rankFeatures, scoreFeatureRanking } from "../static/js/utils/feature-ranking.mjs";

function preview(columns, values, stats = {}, extras = {}) {
  return {
    dataset_id: "ranking-fixture", total_rows: values.length, columns: columns.map(([name, type, missing_ratio = 0]) => ({
      name, detected_type: type, missing_ratio, non_missing_unique_count: new Set(values.map((row) => row[columns.findIndex((item) => item[0] === name)]).filter((value) => value != null)).size,
    })),
    statistics: stats,
    ranking_sample: { sampled: false, total_rows: values.length, rows_used: values.length, columns: columns.map(([name]) => name), values, ...extras },
  };
}

test("classification discrete information gain, gain ratio, Gini and mutual information match exact counts", () => {
  const data = preview([ ["perfect", "Categorical"], ["independent", "Categorical"], ["target", "Categorical"] ], [
    ["a", "a", "no"], ["a", "b", "no"], ["b", "a", "yes"], ["b", "b", "yes"],
  ]);
  const result = scoreFeatureRanking(data, { task: "classification", target: "target", methods: ["information_gain", "gain_ratio", "gini_gain", "mutual_information"] });
  const perfect = result.rankings[0].scores;
  assert.equal(perfect.information_gain.value, 1);
  assert.equal(perfect.gain_ratio.value, 1);
  assert.equal(perfect.gini_gain.value, 0.5);
  assert.equal(perfect.mutual_information.value, 1);
  const independent = result.rankings[1].scores;
  assert.equal(independent.information_gain.value, 0);
  assert.equal(independent.gain_ratio.value, 0);
});

test("numeric classification scores use ANOVA and nonnegative or categorical chi-square semantics", () => {
  const data = preview([ ["measure", "Numeric"], ["negative", "Numeric"], ["category", "Categorical"], ["target", "Categorical"] ], [
    [0, -2, "a", "no"], [0, -1, "a", "no"], [10, 1, "b", "yes"], [10, 2, "b", "yes"],
  ]);
  const result = scoreFeatureRanking(data, { task: "classification", target: "target", methods: ["anova_f", "chi2"] });
  assert.equal(result.rankings[0].scores.anova_f.value, Infinity);
  assert.equal(result.rankings[0].scores.anova_f.status, "Perfect within-class separation (F = ∞)");
  assert.equal(result.rankings[1].scores.chi2.value, null);
  assert.match(result.rankings[1].scores.chi2.status, /requires nonnegative/);
  assert.ok(result.rankings[2].scores.chi2.value > 0);
  assert.equal(result.rankings[2].scores.anova_f.value, null);
});

test("numeric information gain requires explicit quantile bins and tied scores sort by feature name", () => {
  const data = preview([ ["z_feature", "Numeric"], ["a_feature", "Numeric"], ["target", "Categorical"] ], [
    [0, 0, "no"], [1, 1, "no"], [9, 9, "yes"], [10, 10, "yes"],
  ]);
  const unavailable = scoreFeatureRanking(data, { task: "classification", target: "target", methods: ["information_gain"] });
  assert.match(unavailable.rankings[0].scores.information_gain.status, /explicit numeric quantile bins/);
  const binned = scoreFeatureRanking(data, { task: "classification", target: "target", methods: ["information_gain"], discretizationBins: 2 });
  assert.equal(binned.rankings[0].scores.information_gain.value, 1);
  assert.deepEqual(rankFeatures(binned, "information_gain").map((row) => row.feature), ["a_feature", "z_feature"]);
  assert.throws(() => scoreFeatureRanking(data, { task: "classification", target: "target", methods: ["information_gain"], discretizationBins: 1 }), /from 2 to 10/);
});

test("regression F, Pearson and tie-aware Spearman match a perfect linear reference", () => {
  const data = preview([ ["x", "Numeric"], ["step", "Numeric"], ["category", "Categorical"], ["target", "Numeric"] ], [
    [1, 1, "a", 3], [2, 1, "b", 6], [3, 2, "a", 9], [4, 2, "b", 12],
  ]);
  const result = scoreFeatureRanking(data, { task: "regression", target: "target", methods: ["regression_f", "pearson", "spearman"] });
  assert.equal(result.rankings[0].scores.pearson.value, 1);
  assert.equal(result.rankings[0].scores.spearman.value, 1);
  assert.equal(result.rankings[0].scores.regression_f.value, Infinity);
  assert.ok(Math.abs(result.rankings[1].scores.spearman.value - 4 / Math.sqrt(20)) < 1e-12);
  assert.equal(result.rankings[2].scores.pearson.status, "Not applicable: numeric feature required");
});

test("finite ANOVA F follows between/within mean-square degrees of freedom", () => {
  const data = preview([ ["x", "Numeric"], ["target", "Categorical"] ], [[1, "a"], [2, "a"], [3, "b"], [4, "b"]]);
  const score = scoreFeatureRanking(data, { task: "classification", target: "target", methods: ["anova_f"] }).rankings[0].scores.anova_f;
  assert.equal(score.value, 8);
  assert.equal(score.n, 4);
});

test("unsupervised indicators use exact full-dataset summaries and keep predictive claims absent", () => {
  const data = preview([ ["x", "Numeric", 0.25], ["x_copy", "Numeric"], ["category", "Categorical"], ["constant", "Numeric"] ], [
    [1, 1, "a", 4], [2, 2, "a", 4], [3, 3, "b", 4], [null, 4, "b", 4],
  ], {
    x: { kind: "numeric", count: 3, population_variance: 2 / 3, missing_count: 1, missing_ratio: 0.25, distinct: 3 },
    x_copy: { kind: "numeric", count: 4, population_variance: 1.25, missing_count: 0, missing_ratio: 0, distinct: 4 },
    category: { kind: "categorical", count: 4, entropy_bits: 1, distinct: 2 },
    constant: { kind: "numeric", count: 4, population_variance: 0, missing_count: 0, missing_ratio: 0, distinct: 1 },
  });
  const result = scoreFeatureRanking(data, { task: "unsupervised", methods: ["variance", "missing_rate", "cardinality", "entropy", "redundancy"] });
  const x = result.rankings.find((row) => row.feature === "x");
  assert.equal(x.scores.variance.value, 2 / 3);
  assert.equal(x.scores.missing_rate.value, 0.25);
  assert.equal(x.scores.cardinality.value, 3);
  assert.equal(x.scores.redundancy.value, 1);
  assert.equal(result.rankings.find((row) => row.feature === "category").scores.entropy.value, 1);
  assert.equal(result.target, null);
});

test("missing, constant, malformed, unsupported and bounded samples receive explicit statuses", () => {
  const data = preview([ ["constant", "Numeric"], ["x", "Numeric"], ["target", "Numeric"] ], [
    [1, null, 0], [1, 2, 1], [1, 3, null],
  ]);
  const result = scoreFeatureRanking(data, { task: "regression", target: "target", methods: ["pearson"] });
  assert.equal(result.rankings[0].scores.pearson.value, null);
  assert.equal(result.rankings[1].scores.pearson.n, 1);
  assert.equal(rankFeatures(result, "pearson").length, 2);
  assert.throws(() => scoreFeatureRanking(data, { task: "regression", target: "target", methods: ["information_gain"] }), /supported/);
  assert.throws(() => scoreFeatureRanking({ ...data, ranking_sample: { ...data.ranking_sample, values: [[1]] } }, { task: "regression", target: "target", methods: ["pearson"] }), /malformed/);
  const tooManyRows = { ...data, ranking_sample: { ...data.ranking_sample, rows_used: 301, values: Array(301).fill([1, 2, 3]) } };
  assert.throws(() => scoreFeatureRanking(tooManyRows, { task: "regression", target: "target", methods: ["pearson"] }), /safety bounds/);
});

test("ranking exports raw scores and statuses without combining scales", () => {
  const data = preview([ ["f,1", "Numeric"], ["target", "Numeric"] ], [[1, 2], [2, 4], [3, 6]]);
  const result = scoreFeatureRanking(data, { task: "regression", target: "target", methods: ["pearson", "regression_f"] });
  const csv = exportFeatureRankingCsv(result);
  assert.match(csv, /"pearson_score","pearson_status","pearson_n"/);
  assert.match(csv, /"f,1"/);
  assert.doesNotMatch(csv, /combined|average score/i);
});

test("cache returns isolated results and exports infinity explicitly without CSV formula injection", () => {
  const data = preview([ ["=feature", "Numeric"], ["target", "Categorical"] ], [[0, "a"], [0, "a"], [1, "b"], [1, "b"]]);
  const first = scoreFeatureRanking(data, { task: "classification", target: "target", methods: ["anova_f"] });
  first.rankings[0].scores.anova_f.value = 42;
  const second = scoreFeatureRanking(data, { task: "classification", target: "target", methods: ["anova_f"] });
  assert.equal(second.rankings[0].scores.anova_f.value, Infinity);
  const json = exportFeatureRankingJson(second);
  assert.match(json, /"value": "Infinity"/);
  assert.match(json, /"value_kind": "positive_infinity"/);
  assert.match(exportFeatureRankingCsv(second), /"'=feature"/);
});

test("a new immutable dataset identity invalidates cached ranking scores", () => {
  const firstData = preview([ ["x", "Numeric"], ["target", "Numeric"] ], [[1, 1], [2, 2], [3, 3], [4, 4]]);
  firstData.dataset_id = "rank-cache-v1";
  const first = scoreFeatureRanking(firstData, { task: "regression", target: "target", methods: ["pearson"] });
  assert.equal(first.rankings[0].scores.pearson.value, 1);
  const secondData = preview([ ["x", "Numeric"], ["target", "Numeric"] ], [[1, 4], [2, 3], [3, 2], [4, 1]]);
  secondData.dataset_id = "rank-cache-v2";
  const second = scoreFeatureRanking(secondData, { task: "regression", target: "target", methods: ["pearson"] });
  assert.equal(second.rankings[0].scores.pearson.value, -1);
});

test("ranking UI is explicit, local, bounded and separate from benchmark fitting", async () => {
  const app = await (await import("node:fs/promises")).readFile(new URL("../static/js/app.js", import.meta.url), "utf8");
  const html = await (await import("node:fs/promises")).readFile(new URL("../static/index.html", import.meta.url), "utf8");
  const moduleSource = await (await import("node:fs/promises")).readFile(new URL("../static/js/utils/feature-ranking.mjs", import.meta.url), "utf8");
  const navigation = await (await import("node:fs/promises")).readFile(new URL("../static/js/top-navigation.mjs", import.meta.url), "utf8");
  const knowledge = await (await import("node:fs/promises")).readFile(new URL("../static/js/knowledge-content.mjs", import.meta.url), "utf8");
  assert.match(html, /id="featureRanking"/);
  assert.match(html, /Calculate selected scores/);
  assert.match(app, /scoreFeatureRanking\(state\.preview/);
  assert.match(app, /if \(tool === "ranking"\)/);
  assert.match(navigation, /Data Explorer & Feature Ranking.*index\.html\?tool=ranking/);
  assert.match(navigation, /targetTool === currentTool/);
  assert.match(knowledge, /Continuous MI, ReliefF\/RReliefF and FCBF are unsupported/);
  assert.match(knowledge, /fold-local feature selection/);
  assert.doesNotMatch(moduleSource, /\bfetch\s*\(|XMLHttpRequest|benchmark\s*\(/);
});
