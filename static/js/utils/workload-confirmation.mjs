export function canonicalConfiguration(config) {
  if (Array.isArray(config)) return `[${config.map(canonicalConfiguration).join(",")}]`;
  if (config && typeof config === "object") {
    return `{${Object.keys(config).sort().map((key) => `${JSON.stringify(key)}:${canonicalConfiguration(config[key])}`).join(",")}}`;
  }
  if (typeof config === "number") return JSON.stringify(String(config));
  return JSON.stringify(config);
}

export async function configurationDigest(config, cryptoApi = globalThis.crypto) {
  const bytes = new TextEncoder().encode(canonicalConfiguration(config));
  if (cryptoApi?.subtle) {
    const digest = await cryptoApi.subtle.digest("SHA-256", bytes);
    return Array.from(new Uint8Array(digest), (value) => value.toString(16).padStart(2, "0")).join("");
  }
  // Non-cryptographic fallback keeps configuration confirmation usable on LAN HTTP origins.
  let hash = 0xcbf29ce484222325n;
  for (const byte of bytes) {
    hash ^= BigInt(byte);
    hash = BigInt.asUintN(64, hash * 0x100000001b3n);
  }
  return `fnv1a64:${hash.toString(16).padStart(16, "0")}`;
}

export function lightweightPreset(config) {
  const proposed = structuredClone(config);
  const changes = [];
  const set = (path, current, next, assign) => {
    if (current === next) return;
    assign(next);
    changes.push({ path, from: current, to: next });
  };
  if (["kfold", "stratified_kfold", "repeated_kfold", "stratified_group_kfold", "time_series_split"].includes(proposed.evaluation_method)) {
    set("Outer folds", proposed.n_splits, Math.min(Number(proposed.n_splits || 5), 3), (value) => { proposed.n_splits = value; });
  }
  if (["repeated_random_split", "repeated_kfold", "shuffle_split", "stratified_shuffle_split", "group_shuffle_split"].includes(proposed.evaluation_method)) {
    set("Repeats", proposed.repeats, Math.min(Number(proposed.repeats || 2), 2), (value) => { proposed.repeats = value; });
  }
  for (const [id, parameters] of Object.entries(proposed.algorithm_params || {})) {
    if (Number(parameters.n_estimators) > 50) {
      set(`${id}.n_estimators`, parameters.n_estimators, 50, (value) => { parameters.n_estimators = value; });
    }
    if (Number(parameters.cv) > 2 && id.startsWith("stacking_")) {
      set(`${id}.cv`, parameters.cv, 2, (value) => { parameters.cv = value; });
    }
  }
  for (const instance of proposed.algorithm_instances || []) {
    const parameters = instance.parameters || {};
    if (Number(parameters.n_estimators) > 50) {
      set(`${instance.label || instance.algorithm_id}.n_estimators`, parameters.n_estimators, 50, (value) => { parameters.n_estimators = value; });
    }
    if (Number(parameters.cv) > 2 && String(instance.algorithm_id || "").startsWith("stacking_")) {
      set(`${instance.label || instance.algorithm_id}.cv`, parameters.cv, 2, (value) => { parameters.cv = value; });
    }
  }
  if (proposed.optimization) {
    set("Search CV", proposed.optimization.cv, Math.min(Number(proposed.optimization.cv || 3), 2), (value) => { proposed.optimization.cv = value; });
    set("Search iterations", proposed.optimization.n_iter, Math.min(Number(proposed.optimization.n_iter || 10), 3), (value) => { proposed.optimization.n_iter = value; });
    for (const [id, space] of Object.entries(proposed.optimization.parameter_spaces || {})) {
      for (const [parameter, values] of Object.entries(space || {})) {
        if (Array.isArray(values) && values.length > 3) {
          set(`${id} search ${parameter} candidates`, values.length, 3, () => { space[parameter] = values.slice(0, 3); });
        }
      }
    }
  }
  if (proposed.feature_selection?.method === "rfe" && Number(proposed.feature_selection.step) < 0.5) {
    set("RFE step", proposed.feature_selection.step, 0.5, (value) => { proposed.feature_selection.step = value; });
  }
  if (proposed.explainability?.permutation_importance) {
    set("Permutation importance", true, false, (value) => { proposed.explainability.permutation_importance = value; });
  }
  return { config: proposed, changes };
}

export function targetRecommendation(column, rowCount) {
  if (!column || !rowCount) return null;
  const unique = Number(column.non_missing_unique_count || 0);
  const ratio = unique / Math.max(1, rowCount);
  const numeric = column.detected_type === "Numeric";
  const identifierName = /(^|[\s_-])(id|identifier|uuid|key)([\s_-]|$)/i.test(column.name || "");
  if (unique >= 20 && ratio >= 0.95 && (!numeric || identifierName)) {
    return { kind: "identifier", unique, ratio, name: column.name };
  }
  if (numeric && unique >= Math.max(20, Math.ceil(rowCount * 0.2))) {
    return { kind: "regression", unique, ratio, name: column.name };
  }
  return null;
}

export function sampledClassCounts(column, sampleSize, minimumPerClass = 1) {
  const distribution = column?.class_distribution;
  if (!distribution?.available || distribution.truncated || !Array.isArray(distribution.top_values)) return null;
  const classes = distribution.top_values;
  const total = classes.reduce((sum, item) => sum + Number(item.count || 0), 0);
  if (!classes.length || sampleSize >= total || sampleSize < classes.length * minimumPerClass) return null;
  const ideal = classes.map((item) => sampleSize * Number(item.count) / total);
  const counts = classes.map((item, index) => Math.min(Number(item.count), Math.max(minimumPerClass, Math.floor(ideal[index]))));
  while (counts.reduce((sum, value) => sum + value, 0) > sampleSize) {
    const candidates = counts.map((value, index) => ({ value, index })).filter(({ value }) => value > minimumPerClass);
    if (!candidates.length) return null;
    candidates.sort((left, right) => (right.value - ideal[right.index]) - (left.value - ideal[left.index]));
    counts[candidates[0].index] -= 1;
  }
  while (counts.reduce((sum, value) => sum + value, 0) < sampleSize) {
    const candidates = counts.map((value, index) => ({ value, index })).filter(({ value, index }) => value < Number(classes[index].count));
    if (!candidates.length) return null;
    candidates.sort((left, right) => (ideal[right.index] - right.value) - (ideal[left.index] - left.value));
    counts[candidates[0].index] += 1;
  }
  return classes.map((item, index) => ({ label: item.value, before: Number(item.count), after: counts[index] }));
}

export function maximumFeasibleInnerFolds(classCounts, evaluationMethod, outerFolds, testSize, trainingSize) {
  if (!Array.isArray(classCounts) || !classCounts.length || classCounts.some((count) => !Number.isFinite(Number(count)) || Number(count) < 1)) return null;
  const smallest = Math.min(...classCounts.map(Number));
  if (["stratified_kfold", "repeated_kfold"].includes(evaluationMethod)) {
    return smallest - Math.ceil(smallest / Number(outerFolds));
  }
  if (["holdout", "stratified_shuffle_split"].includes(evaluationMethod)) {
    return Math.floor(smallest * (1 - Number(testSize)));
  }
  if (evaluationMethod === "repeated_random_split") return Math.floor(smallest * Number(trainingSize) / 100);
  if (evaluationMethod === "external_test") return smallest;
  return null;
}
