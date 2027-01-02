const MAX_ROWS = 300;
const MAX_FEATURES = 50;
const MAX_DISCRETE_CATEGORIES = 20;
const cache = new Map();

export const FEATURE_RANKING_METHODS = Object.freeze({
  classification: ["information_gain", "gain_ratio", "gini_gain", "anova_f", "chi2", "mutual_information"],
  regression: ["regression_f", "pearson", "spearman"],
  unsupervised: ["variance", "missing_rate", "cardinality", "entropy", "redundancy"],
});

export const FEATURE_RANKING_EXPLANATIONS = Object.freeze({
  information_gain: "Target entropy reduction from a discrete feature; numeric features require explicit quantile bins. Range 0 to target entropy, bits.",
  gain_ratio: "Information gain divided by feature entropy; numeric features require explicit quantile bins. Range 0–1.",
  gini_gain: "Target Gini impurity reduction from a discrete feature; numeric features require explicit quantile bins. Range 0–1.",
  anova_f: "One-way ANOVA between-class / within-class mean-square ratio for numeric features; nonnegative and unbounded.",
  chi2: "Pearson contingency chi-square for discrete features, or sklearn-compatible class-wise nonnegative feature sums for numeric features. Nonnegative and unbounded; negative numeric values are not applicable.",
  mutual_information: "Exact discrete mutual information, equal to information gain here. Numeric features require explicit quantile bins; this is not continuous MI estimation.",
  regression_f: "Univariate regression F statistic derived from Pearson r; numeric features only, nonnegative and unbounded.",
  pearson: "Linear association with a numeric target over pairwise complete rows; range −1 to 1.",
  spearman: "Pearson correlation of average ranks (ties receive midranks); monotone association, range −1 to 1.",
  variance: "Population variance of finite numeric values in the full dataset; numeric features only, nonnegative and scale-dependent.",
  missing_rate: "Full-dataset fraction of missing rows; descriptive quality indicator, range 0–1. Higher means more missingness.",
  cardinality: "Full-dataset distinct non-missing value count; descriptive only, no predictive meaning.",
  entropy: "Shannon entropy in bits from full-dataset categorical frequencies; descriptive only.",
  redundancy: "Largest absolute Pearson correlation with another numeric feature in the bounded sample; higher suggests pairwise redundancy, not causation.",
});

const present = (value) => value !== null && value !== undefined && value !== "";
const finite = (value) => present(value) && typeof value !== "boolean" && Number.isFinite(Number(value));
const label = (value) => `${typeof value}:${String(value)}`;

function entropy(counts) {
  const total = counts.reduce((sum, count) => sum + count, 0);
  if (!total) return null;
  return -counts.reduce((sum, count) => {
    if (!count) return sum;
    const probability = count / total;
    return sum + probability * Math.log2(probability);
  }, 0);
}

function midranks(values) {
  const ordered = values.map((value, index) => ({ value, index })).sort((a, b) => a.value - b.value || a.index - b.index);
  const ranks = Array(values.length);
  for (let start = 0; start < ordered.length;) {
    let end = start + 1;
    while (end < ordered.length && ordered[end].value === ordered[start].value) end += 1;
    const rank = (start + 1 + end) / 2;
    for (let index = start; index < end; index += 1) ranks[ordered[index].index] = rank;
    start = end;
  }
  return ranks;
}

function pearson(xs, ys) {
  if (xs.length < 2 || xs.length !== ys.length) return null;
  const scaleX = Math.max(...xs.map(Math.abs)), scaleY = Math.max(...ys.map(Math.abs));
  if (!scaleX || !scaleY) return null;
  const scaledX = xs.map((value) => value / scaleX), scaledY = ys.map((value) => value / scaleY);
  const meanX = scaledX.reduce((sum, value) => sum + value, 0) / scaledX.length;
  const meanY = scaledY.reduce((sum, value) => sum + value, 0) / scaledY.length;
  let covariance = 0, varianceX = 0, varianceY = 0;
  for (let index = 0; index < scaledX.length; index += 1) {
    const dx = scaledX[index] - meanX, dy = scaledY[index] - meanY;
    covariance += dx * dy; varianceX += dx * dx; varianceY += dy * dy;
  }
  const denominator = Math.sqrt(varianceX * varianceY);
  return denominator > 0 ? covariance / denominator : null;
}

function completePairs(sample, featureIndex, targetIndex, numericFeature = false, numericTarget = false) {
  const pairs = [];
  for (const row of sample.values || []) {
    const feature = row[featureIndex], target = row[targetIndex];
    if (!present(feature) || !present(target)) continue;
    if (numericFeature && !finite(feature) || numericTarget && !finite(target)) continue;
    pairs.push([numericFeature ? Number(feature) : feature, numericTarget ? Number(target) : target]);
  }
  return pairs;
}

function discretizeNumeric(values, bins) {
  const sorted = [...values].sort((a, b) => a - b);
  const thresholds = [];
  for (let index = 1; index < bins; index += 1) {
    const position = Math.min(sorted.length - 1, Math.ceil(index * sorted.length / bins));
    const lower = sorted[position - 1], upper = sorted[position];
    if (lower !== upper) thresholds.push(lower / 2 + upper / 2);
  }
  return values.map((value) => {
    let index = 0;
    while (index < thresholds.length && value > thresholds[index]) index += 1;
    return `bin:${index}`;
  });
}

function groupedCounts(featureValues, targetValues) {
  const targets = new Map();
  const groups = new Map();
  for (let index = 0; index < targetValues.length; index += 1) {
    const featureKey = label(featureValues[index]);
    const targetKey = label(targetValues[index]);
    targets.set(targetKey, (targets.get(targetKey) || 0) + 1);
    if (!groups.has(featureKey)) groups.set(featureKey, new Map());
    const counts = groups.get(featureKey);
    counts.set(targetKey, (counts.get(targetKey) || 0) + 1);
  }
  return { targets, groups };
}

function discreteScore(method, featureValues, targetValues) {
  const { targets, groups } = groupedCounts(featureValues, targetValues);
  if (groups.size <= 1) return { value: 0, status: "Constant feature", n: targetValues.length };
  if (groups.size > MAX_DISCRETE_CATEGORIES) return { value: null, status: `Not applicable: >${MAX_DISCRETE_CATEGORIES} sampled categories`, n: targetValues.length };
  const targetCounts = [...targets.values()];
  const targetEntropy = entropy(targetCounts);
  if (targetEntropy === 0) return { value: 0, status: "Constant target", n: targetValues.length };
  const total = targetValues.length;
  let conditionalEntropy = 0, weightedGini = 0, splitEntropy = 0;
  for (const countsMap of groups.values()) {
    const counts = [...countsMap.values()];
    const groupSize = counts.reduce((sum, count) => sum + count, 0);
    const weight = groupSize / total;
    conditionalEntropy += weight * entropy(counts);
    weightedGini += weight * (1 - counts.reduce((sum, count) => sum + (count / groupSize) ** 2, 0));
    splitEntropy -= weight * Math.log2(weight);
  }
  const informationGain = Math.max(0, targetEntropy - conditionalEntropy);
  const value = method === "gini_gain"
    ? (1 - targetCounts.reduce((sum, count) => sum + (count / total) ** 2, 0)) - weightedGini
    : method === "gain_ratio" ? (splitEntropy > 0 ? informationGain / splitEntropy : null) : informationGain;
  return { value, status: value == null ? "Undefined: zero split entropy" : "Available", n: total };
}

function anovaF(values, targets) {
  if (values.length < 2) return { value: null, status: "Insufficient complete observations", n: values.length };
  const groups = new Map();
  for (let index = 0; index < values.length; index += 1) {
    const key = label(targets[index]);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(values[index]);
  }
  if (groups.size < 2) return { value: null, status: "Insufficient target classes", n: values.length };
  if (groups.size >= values.length) return { value: null, status: "Insufficient residual degrees of freedom", n: values.length };
  const scale = Math.max(...values.map(Math.abs)) || 1;
  const mean = values.reduce((sum, value) => sum + value / scale, 0) / values.length;
  let between = 0, within = 0;
  for (const group of groups.values()) {
    const normalized = group.map((value) => value / scale);
    const groupMean = normalized.reduce((sum, value) => sum + value, 0) / normalized.length;
    between += group.length * (groupMean - mean) ** 2;
    within += normalized.reduce((sum, value) => sum + (value - groupMean) ** 2, 0);
  }
  if (within === 0) return { value: Infinity, status: "Perfect within-class separation (F = ∞)", n: values.length };
  const value = (between / (groups.size - 1)) / (within / (values.length - groups.size));
  return { value, status: "Available", n: values.length };
}

function categoricalChiSquare(features, targets) {
  const { targets: targetCounts, groups } = groupedCounts(features, targets);
  if (groups.size <= 1) return { value: 0, status: "Constant feature", n: targets.length };
  if (groups.size > MAX_DISCRETE_CATEGORIES) return { value: null, status: `Not applicable: >${MAX_DISCRETE_CATEGORIES} sampled categories`, n: targets.length };
  const total = targets.length;
  let statistic = 0;
  for (const group of groups.values()) {
    const groupTotal = [...group.values()].reduce((sum, count) => sum + count, 0);
    for (const [target, targetTotal] of targetCounts) {
      const expected = groupTotal * targetTotal / total;
      const observed = group.get(target) || 0;
      if (expected > 0) statistic += (observed - expected) ** 2 / expected;
    }
  }
  return { value: statistic, status: "Available", n: total };
}

function numericChiSquare(values, targets) {
  if (values.some((value) => value < 0)) return { value: null, status: "Not applicable: numeric chi-square requires nonnegative values", n: values.length };
  const scale = Math.max(...values.map(Math.abs)) || 1;
  const classes = new Map();
  for (let index = 0; index < values.length; index += 1) {
    const key = label(targets[index]);
    const aggregate = classes.get(key) || { count: 0, sum: 0 };
    aggregate.count += 1; aggregate.sum += values[index] / scale; classes.set(key, aggregate);
  }
  const total = values.reduce((sum, value) => sum + value / scale, 0);
  if (!total) return { value: null, status: "Undefined: all feature values are zero", n: values.length };
  let statistic = 0;
  for (const { count, sum } of classes.values()) {
    const expected = count * total / values.length;
    statistic += (sum - expected) ** 2 / expected;
  }
  return { value: statistic, status: "Available", n: values.length };
}

function classificationScore(method, feature, featureIndex, targetIndex, sample, bins) {
  const numeric = feature.detected_type === "Numeric";
  const pairs = completePairs(sample, featureIndex, targetIndex, numeric, false);
  if (!pairs.length) return { value: null, status: "No complete feature/target rows", n: 0 };
  const features = pairs.map(([value]) => value);
  const targets = pairs.map(([, value]) => value);
  if (method === "anova_f") {
    if (!numeric) return { value: null, status: "Not applicable: numeric feature required", n: pairs.length };
    return anovaF(features, targets);
  }
  if (method === "chi2") return numeric ? numericChiSquare(features, targets) : categoricalChiSquare(features, targets);
  if (numeric && !bins) return { value: null, status: "Not applicable: choose explicit numeric quantile bins", n: pairs.length };
  const discrete = numeric ? discretizeNumeric(features, bins) : features;
  return discreteScore(method === "mutual_information" ? "information_gain" : method, discrete, targets);
}

function regressionScore(method, feature, featureIndex, targetIndex, sample) {
  if (feature.detected_type !== "Numeric") return { value: null, status: "Not applicable: numeric feature required", n: 0 };
  const pairs = completePairs(sample, featureIndex, targetIndex, true, true);
  const xs = pairs.map(([value]) => value), ys = pairs.map(([, value]) => value);
  if (method === "regression_f" && pairs.length <= 2) return { value: null, status: "Insufficient residual degrees of freedom", n: pairs.length };
  const r = pearson(xs, ys);
  if (r == null) return { value: null, status: "Undefined: insufficient rows or constant feature/target", n: pairs.length };
  if (method === "pearson") return { value: r, status: "Available", n: pairs.length };
  if (method === "spearman") {
    const value = pearson(midranks(xs), midranks(ys));
    return { value, status: value == null ? "Undefined: constant ranks" : "Available", n: pairs.length };
  }
  const rSquared = r * r;
  return { value: rSquared === 1 ? Infinity : rSquared / (1 - rSquared) * (pairs.length - 2),
    status: rSquared === 1 ? "Perfect linear relation (F = ∞)" : "Available", n: pairs.length };
}

function unsupervisedScore(method, feature, statistics, sample, featureIndex) {
  const stats = statistics[feature.name] || {};
  if (method === "variance") return feature.detected_type === "Numeric"
    ? { value: stats.population_variance ?? null, status: stats.population_variance == null ? "Undefined: fewer than one finite value" : "Available", n: stats.count ?? 0 }
    : { value: null, status: "Not applicable: numeric feature required", n: stats.count ?? 0 };
  if (method === "missing_rate") return { value: stats.missing_ratio ?? feature.missing_ratio ?? null, status: "Available; full dataset", n: stats.missing_count == null ? 0 : (sample.total_rows ?? 0) };
  if (method === "cardinality") return { value: stats.distinct ?? feature.non_missing_unique_count ?? null, status: "Available; full dataset", n: stats.count ?? 0 };
  if (method === "entropy") return feature.detected_type === "Categorical"
    ? { value: stats.entropy_bits ?? null, status: stats.entropy_bits == null ? "Unavailable above category-count guard or empty" : "Available; full dataset", n: stats.count ?? 0 }
    : { value: null, status: "Not applicable: categorical feature required", n: stats.count ?? 0 };
  if (feature.detected_type !== "Numeric") return { value: null, status: "Not applicable: numeric feature required", n: 0 };
  const columns = sample.columns || [];
  let maximum = null;
  for (let index = 0; index < columns.length; index += 1) {
    if (index === featureIndex || sample.column_types?.[index] !== "Numeric") continue;
    const pairs = completePairs(sample, featureIndex, index, true, true);
    const value = pearson(pairs.map(([x]) => x), pairs.map(([, y]) => y));
    if (value != null && (maximum == null || Math.abs(value) > maximum)) maximum = Math.abs(value);
  }
  return { value: maximum, status: maximum == null ? "No other variable numeric feature with defined Pearson correlation" : "Available; maximum sampled |Pearson r|", n: sample.rows_used ?? 0 };
}

export function scoreFeatureRanking(preview, { task = "classification", target = "", methods = [], discretizationBins = 0 } = {}) {
  const sample = preview?.ranking_sample;
  if (!sample || !Array.isArray(sample.columns) || !Array.isArray(sample.values)) throw new Error("A bounded ranking sample is unavailable. Reload the dataset preview.");
  if (sample.values.length > MAX_ROWS || sample.columns.length > MAX_FEATURES || sample.values.some((row) => !Array.isArray(row) || row.length !== sample.columns.length)) {
    throw new Error("The ranking sample is malformed or exceeds its safety bounds.");
  }
  const allowed = FEATURE_RANKING_METHODS[task];
  if (!allowed || !Array.isArray(methods) || !methods.length || methods.some((method) => !allowed.includes(method))) throw new Error("Select one or more methods supported for this analysis type.");
  const targetIndex = task === "unsupervised" ? -1 : sample.columns.indexOf(target);
  if (task !== "unsupervised" && targetIndex < 0) throw new Error("Select a target column present in the bounded ranking sample.");
  if (task !== "unsupervised" && (sample.truncated_columns || []).includes(target)) throw new Error("The target has values longer than the 256-character sample bound; scoring it would alter category identity.");
  const bins = Number(discretizationBins);
  if (bins && (!Number.isInteger(bins) || bins < 2 || bins > 10)) throw new Error("Quantile bins must be an integer from 2 to 10.");
  const cacheKey = JSON.stringify([preview.dataset_id || preview.filename, task, target, [...methods].sort(), bins, sample.rows_used, sample.columns]);
  if (cache.has(cacheKey)) return structuredClone(cache.get(cacheKey));
  const columns = preview.columns.filter((column) => sample.columns.includes(column.name));
  if (task === "regression" && preview.columns.find((column) => column.name === target)?.detected_type !== "Numeric") {
    throw new Error("Regression scoring requires a numeric target.");
  }
  const rankings = columns.filter((feature) => feature.name !== target).map((feature) => {
    const featureIndex = sample.columns.indexOf(feature.name);
    const scores = {};
    for (const method of methods) {
      scores[method] = (sample.truncated_columns || []).includes(feature.name)
        ? { value: null, status: "Not applicable: sampled cell text exceeded 256 characters", n: 0 }
        : task === "unsupervised"
        ? unsupervisedScore(method, feature, preview.statistics || {}, { ...sample, column_types: sample.columns.map((name) => preview.columns.find((item) => item.name === name)?.detected_type) }, featureIndex)
        : task === "classification"
          ? classificationScore(method, feature, featureIndex, targetIndex, sample, bins)
          : regressionScore(method, feature, featureIndex, targetIndex, sample);
      if (Number.isNaN(scores[method].value)) scores[method] = { ...scores[method], value: null, status: "Undefined: numerical calculation was non-finite" };
    }
    return { feature: feature.name, type: feature.detected_type, missingRatio: feature.missing_ratio ?? null, scores };
  });
  const result = {
    task, target: task === "unsupervised" ? null : target, methods: [...methods], rowsUsed: sample.rows_used,
    totalRows: sample.total_rows, sampled: Boolean(sample.sampled), columnsUsed: sample.columns.length,
    columnsTruncated: Boolean(sample.columns_truncated), truncatedColumns: sample.truncated_columns || [],
    targetClassesSampled: task === "classification" ? new Set(sample.values.map((row) => row[targetIndex]).filter(present).map(label)).size : null,
    targetClassesFull: task === "classification" ? (preview.columns.find((column) => column.name === target)?.non_missing_unique_count ?? null) : null,
    discretizationBins: bins || null, rankings,
  };
  cache.set(cacheKey, result);
  if (cache.size > 24) cache.delete(cache.keys().next().value);
  return structuredClone(result);
}

export function rankFeatures(result, method, descending = true) {
  const direction = descending ? -1 : 1;
  return [...(result?.rankings || [])].sort((left, right) => {
    const a = left.scores?.[method]?.value, b = right.scores?.[method]?.value;
    const aDefined = typeof a === "number" && !Number.isNaN(a), bDefined = typeof b === "number" && !Number.isNaN(b);
    if (aDefined !== bDefined) return aDefined ? -1 : 1;
    if (aDefined && a !== b) return (a - b) * direction;
    return left.feature.localeCompare(right.feature, undefined, { numeric: true, sensitivity: "base" });
  }).map((row, index) => ({ ...row, rank: index + 1 }));
}

export function exportFeatureRankingCsv(result) {
  const quote = (value) => {
    let text = value == null ? "" : String(value);
    if (typeof value === "string" && /^[\s\u0000-\u001f]*[=+@-]/.test(text)) text = "'" + text;
    return `"${text.replaceAll('"', '""')}"`;
  };
  const methods = result.methods || [];
  const header = ["feature", "type", "missing_ratio", ...methods.flatMap((method) => [`${method}_score`, `${method}_status`, `${method}_n`])];
  const rows = (result.rankings || []).map((item) => [item.feature, item.type, item.missingRatio,
    ...methods.flatMap((method) => [item.scores[method]?.value, item.scores[method]?.status, item.scores[method]?.n])]);
  return [header.map(quote).join(","), ...rows.map((row) => row.map(quote).join(","))].join("\r\n");
}

export function exportFeatureRankingJson(result) {
  return JSON.stringify({
    ...result,
    rankings: (result.rankings || []).map((item) => ({
      ...item,
      scores: Object.fromEntries(Object.entries(item.scores || {}).map(([method, score]) => [method, {
        ...score,
        value: score.value === Infinity ? "Infinity" : Number.isFinite(score.value) ? score.value : null,
        value_kind: score.value === Infinity ? "positive_infinity" : Number.isFinite(score.value) ? "finite" : "undefined",
      }])),
    })),
  }, null, 2);
}
