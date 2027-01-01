import { metricDirection } from "./experiment-schema.mjs";

export const STATISTICAL_LIMITS = Object.freeze({ maxExperiments: 10, maxAlgorithms: 10, maxDatasetBlocks: 50, maxPairwise: 45 });
const finite = (value) => typeof value === "number" && Number.isFinite(value);

function stable(value) {
  if (Array.isArray(value)) return "[" + value.map(stable).join(",") + "]";
  if (value && typeof value === "object") return "{" + Object.keys(value).sort().map((key) => JSON.stringify(key) + ":" + stable(value[key])).join(",") + "}";
  return JSON.stringify(value ?? null);
}

function targetDefinition(record) {
  const config = record.configuration || {};
  if (config.target_column !== undefined) return { target_column: config.target_column };
  if (config.target !== undefined) return { target: config.target };
  const role = Object.entries(config.roles || {}).find(([, value]) => String(value).startsWith("target"));
  return role ? { target_column: role[0], target_role: role[1] } : null;
}

export function evaluationSignature(record) {
  const config = record.configuration || {};
  const optimization = config.optimization || {};
  const optimizationSemantics = optimization.enabled ? {
    enabled: true,
    method: optimization.method || optimization.strategy || null,
    scoring: optimization.scoring || null,
    cv: optimization.cv || optimization.n_splits || null,
    repeats: optimization.repeats || null,
    n_iter: optimization.n_iter ?? null,
    search_space: optimization.search_space ?? null,
    factor: optimization.factor ?? null,
    min_resources: optimization.min_resources ?? null,
    max_resources: optimization.max_resources ?? null,
  } : { enabled: false };
  return stable({
    learning_paradigm: record.learning_paradigm,
    task: config.task || config.task_type || null,
    target: targetDefinition(record),
    evaluation_method: config.evaluation_method || null,
    n_splits: config.n_splits ?? null,
    repeats: config.repeats ?? null,
    training_size: config.training_size ?? null,
    test_size: config.test_size ?? null,
    random_state: config.random_state ?? null,
    group_column: config.group_column ?? null,
    time_column: config.time_column ?? null,
    split_column: config.split_column ?? null,
    p_out: config.p_out ?? null,
    group_p_out: config.group_p_out ?? null,
    time_gap: config.time_gap ?? null,
    time_test_size: config.time_test_size ?? null,
    feature_columns: config.feature_columns ?? null,
    evaluation_target: config.evaluation_target ?? null,
    evaluation_feature_columns: config.evaluation_feature_columns ?? null,
    labeled_ratio: config.labeled_ratio ?? null,
    episodes: config.episodes ?? null,
    evaluation_episodes: config.evaluation_episodes ?? null,
    max_steps_per_episode: config.max_steps_per_episode ?? null,
    environment: config.environment ?? null,
    preprocessing: config.preprocessing ?? null,
    feature_selection: config.feature_selection ?? null,
    sampling: [config.max_rows ?? null, config.custom_max_rows ?? null],
    metric_average: config.metric_average ?? null,
    auc_aggregation: config.auc_aggregation ?? null,
    optimization: optimizationSemantics,
    runtime_versions: record.runtime_versions || {},
  });
}

export function compatibleEvaluationRecords(records) {
  if (!Array.isArray(records) || !records.length) return { compatible: false, differences: ["No experiments selected."], signature: null };
  const incomplete = records.some((record) => {
    const config = record.configuration || {};
    const task = config.task || config.task_type;
    return typeof record.learning_paradigm !== "string" || !record.learning_paradigm ||
      typeof task !== "string" || !task ||
      (record.learning_paradigm === "supervised" && (typeof config.evaluation_method !== "string" || !config.evaluation_method)) ||
      (record.learning_paradigm === "supervised" && !targetDefinition(record));
  });
  const signatures = records.map(evaluationSignature);
  const compatible = !incomplete && signatures.every((signature) => signature === signatures[0]);
  const differences = incomplete
    ? ["one or more records lack a known learning task, evaluation method, or supervised target definition"]
    : compatible ? [] : ["task, target, evaluation split, preprocessing/feature selection, optimization evaluation, metric definition, or runtime versions differ"];
  return { compatible, differences, signature: signatures[0] };
}

export function availableStatisticalMetrics(records) {
  const values = new Set();
  for (const record of records || []) for (const model of record.result?.models || []) {
    if (model.status !== "success") continue;
    for (const [name, value] of Object.entries(model.metrics || {})) if (finite(value) && metricDirection(name)) values.add(name);
  }
  return [...values].sort();
}

export function projectAnalysisRecord(record) {
  const sourceConfig = record.configuration || {};
  const configFields = ["task", "task_type", "target", "target_column", "roles", "evaluation_method", "n_splits", "repeats", "training_size", "test_size", "random_state", "group_column", "time_column", "split_column", "p_out", "group_p_out", "time_gap", "time_test_size", "feature_columns", "evaluation_target", "evaluation_feature_columns", "labeled_ratio", "episodes", "evaluation_episodes", "max_steps_per_episode", "environment", "preprocessing", "feature_selection", "max_rows", "custom_max_rows", "metric_average", "auc_aggregation"];
  const configuration = Object.fromEntries(configFields.filter((key) => sourceConfig[key] !== undefined).map((key) => [key, sourceConfig[key]]));
  if (sourceConfig.optimization) {
    const optimization = sourceConfig.optimization;
    configuration.optimization = Object.fromEntries(["enabled", "method", "strategy", "scoring", "cv", "n_splits", "repeats", "n_iter", "search_space", "factor", "min_resources", "max_resources"].filter((key) => optimization[key] !== undefined).map((key) => [key, optimization[key]]));
  }
  const models = (record.result?.models || []).slice(0, 200).map((model) => {
    const metrics = {};
    for (const [name, value] of Object.entries(model.metrics || {})) if (metricDirection(name) && (finite(value) || value === null)) metrics[name] = value;
    return { algorithm_id: model.configuration_instance_id || model.algorithm_id, registry_algorithm_id: model.algorithm_id, algorithm_name: String(model.configuration_label || model.name || model.algorithm_name || model.algorithm_id || "Unknown algorithm").slice(0, 200), status: String(model.status || "unknown"), metrics };
  });
  return {
    id: record.id,
    name: String(record.name || record.id || "Experiment").slice(0, 200),
    source: record.source || "saved",
    learning_paradigm: record.learning_paradigm || configuration.learning_paradigm,
    dataset: { name: record.dataset?.name || null, fingerprint: record.dataset?.fingerprint || null, rows: record.dataset?.rows ?? null, columns: record.dataset?.columns ?? null },
    configuration,
    runtime_versions: record.runtime_versions || {},
    result: { models },
  };
}

function datasetIdentity(record) {
  const data = record.dataset || {};
  if (typeof data.fingerprint === "string" && data.fingerprint.trim()) return "fingerprint:" + data.fingerprint.trim();
  if (typeof data.name === "string" && data.name.trim()) return "name:" + data.name.trim().toLocaleLowerCase();
  return null;
}

function measurementRows(records, algorithmId, metricName) {
  const rows = [];
  for (const record of records) for (const model of record.result?.models || []) {
    if (model.algorithm_id !== algorithmId) continue;
    const value = model.status === "success" && finite(model.metrics?.[metricName]) ? model.metrics[metricName] : null;
    rows.push({ record, model, value, reason: model.status !== "success" ? "model status: " + model.status : value === null ? "metric missing or undefined" : null });
  }
  return rows;
}

export function buildMeasurementMatrix(records, algorithmIds, metricName) {
  const selectedRecords = (records || []).slice(0, STATISTICAL_LIMITS.maxExperiments);
  const ids = [...new Set((algorithmIds || []).slice(0, STATISTICAL_LIMITS.maxAlgorithms))];
  const compatibility = compatibleEvaluationRecords(selectedRecords);
  const grouped = new Map();
  const unavailableRecords = [];
  for (const record of selectedRecords) {
    const id = datasetIdentity(record);
    if (!id) { unavailableRecords.push({ experiment_id: record.id, label: record.name, reason: "dataset identity missing" }); continue; }
    if (!grouped.has(id)) grouped.set(id, { id, label: record.dataset?.name || record.dataset?.fingerprint || record.name, records: [] });
    grouped.get(id).records.push(record);
  }
  const blocks = [...grouped.values()].slice(0, STATISTICAL_LIMITS.maxDatasetBlocks).map((block) => {
    const values = {}; const cells = {};
    for (const algorithmId of ids) {
      const observations = measurementRows(block.records, algorithmId, metricName);
      if (observations.length === 1 && finite(observations[0].value)) {
        values[algorithmId] = observations[0].value;
        cells[algorithmId] = { value: observations[0].value, status: "ok", experiment_id: observations[0].record.id };
      } else if (observations.length > 1) {
        values[algorithmId] = null;
        cells[algorithmId] = { value: null, status: "ambiguous", reason: String(observations.length) + " records for this algorithm and dataset; select a single run", experiment_ids: observations.map((item) => item.record.id) };
      } else {
        values[algorithmId] = null;
        cells[algorithmId] = { value: null, status: "missing", reason: "algorithm result not present for this dataset" };
      }
    }
    return { id: block.id, label: block.label, values, cells, experiment_ids: block.records.map((record) => record.id) };
  });
  const algorithmNames = Object.fromEntries(ids.map((id) => [id, selectedRecords.flatMap((record) => record.result?.models || []).find((model) => model.algorithm_id === id)?.algorithm_name || id]));
  return { algorithms: ids, algorithm_names: algorithmNames, blocks, compatibility, unavailable_records: unavailableRecords, metric: metricName, direction: metricDirection(metricName), incomplete_block_count: blocks.filter((block) => ids.some((id) => !finite(block.values[id]))).length };
}

export function descriptiveStatistics(matrix) {
  return (matrix?.algorithms || []).map((algorithmId) => {
    const values = (matrix.blocks || []).map((block) => block.values[algorithmId]).filter(finite);
    const sorted = [...values].sort((a, b) => a - b);
    const mean = values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
    const variance = values.length > 1 ? values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (values.length - 1) : null;
    const midpoint = Math.floor(sorted.length / 2);
    const median = sorted.length ? (sorted.length % 2 ? sorted[midpoint] : (sorted[midpoint - 1] + sorted[midpoint]) / 2) : null;
    return { algorithm_id: algorithmId, algorithm_name: matrix.algorithm_names?.[algorithmId] || algorithmId, n: values.length, missing: (matrix.blocks || []).length - values.length, mean, median, standard_deviation: variance === null ? null : Math.sqrt(variance), values };
  });
}

export function statisticalRequestPayload(matrix, settings) {
  return {
    algorithms: matrix.algorithms,
    blocks: matrix.blocks.map((block) => ({ id: block.id, label: block.label, values: block.values })),
    metric: matrix.metric,
    test: settings.test,
    alpha: Number(settings.alpha),
    alternative: settings.alternative,
    correction: settings.correction,
    independence_acknowledged: settings.independenceAcknowledged === true,
    normality_acknowledged: settings.normalityAcknowledged === true,
    exclusions_acknowledged: settings.exclusionsAcknowledged === true,
  };
}
