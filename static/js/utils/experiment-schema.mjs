export const EXPERIMENT_SCHEMA_VERSION = 1;
export const EXPERIMENT_LIMITS = Object.freeze({
  maxRecords: 100,
  maxRecordBytes: 5 * 1024 * 1024,
  maxAggregateBytes: 50 * 1024 * 1024,
  maxComparisons: 10,
  pageSize: 20,
});

const HIGHER_IS_BETTER = /^(accuracy|balanced_accuracy|precision|recall|f1|f1_score|roc_auc|auc|average_precision|mcc|cohen_kappa|jaccard|top_3_accuracy|r2|explained_variance|silhouette|silhouette_score|adjusted_rand|adjusted_rand_index|normalized_mutual_info|homogeneity|completeness|v_measure|fowlkes_mallows|calinski_harabasz|calinski_harabasz_index|success_rate|average_reward|explained_variance_ratio|explained_variance_ratio_sum|mutual_info|mutual_information|adjusted_mutual_info|completeness_score|homogeneity_score|v_measure_score|fowlkes_mallows_score|rand_score|normalized_mutual_info_score|adjusted_rand_score|silhouette_coefficient|mean_reward|episode_reward)$/i;
const LOWER_IS_BETTER = /^(mse|mean_squared_error|rmse|root_mean_squared_error|mae|mean_absolute_error|median_absolute_error|max_error|mape|mean_absolute_percentage_error|mean_squared_log_error|mean_pinball_loss|log_loss|brier_score|brier_score_loss|hamming_loss|davies_bouldin|davies_bouldin_index|training_time|prediction_time)$/i;

export function metricDirection(name) {
  if (typeof name !== "string") return null;
  if (HIGHER_IS_BETTER.test(name)) return "higher";
  if (LOWER_IS_BETTER.test(name)) return "lower";
  return null;
}

const OMIT_KEYS = /^(?:dataset_data|dataset_frame|raw_data|fitted_model|pipeline_object|prediction_values|y_true|y_pred|probabilities|tree_artifact|tree_visualization_html|visualization_data)$/i;
const ID_PATTERN = /^[a-zA-Z0-9_-]{8,100}$/;

export function safeClone(value, depth = 0) {
  if (depth > 20) throw new TypeError("Experiment data is nested too deeply.");
  if (value === null || typeof value === "string" || typeof value === "boolean") return value;
  if (typeof value === "number") return Number.isFinite(value) ? value : null;
  if (Array.isArray(value)) return value.map((item) => safeClone(item, depth + 1));
  if (typeof value !== "object") throw new TypeError("Experiment data contains an unsupported value.");
  const output = {};
  for (const [key, item] of Object.entries(value)) {
    if (key === "__proto__" || key === "constructor" || key === "prototype" || OMIT_KEYS.test(key)) continue;
    output[key] = safeClone(item, depth + 1);
  }
  return output;
}

export function jsonBytes(value) {
  const json = JSON.stringify(value);
  return typeof TextEncoder === "function" ? new TextEncoder().encode(json).byteLength : new Blob([json]).size;
}

function resultMetrics(result) {
  const models = (result?.models || []).slice(0, 200).map((model) => ({
    algorithm_id: model.algorithm_id || model.algorithm || null,
    configuration_instance_id: model.configuration_instance_id || null,
    configuration_label: model.configuration_label || null,
    algorithm_name: model.name || model.algorithm_name || model.algorithm || null,
    status: model.status || "unknown",
    error: typeof model.error === "string" ? model.error.slice(0, 2000) : null,
    metrics: safeClone(model.metrics || {}),
    effective_parameters: safeClone(model.algorithm_configuration?.parameters || model.configuration?.algorithm_params || {}),
    training_time: model.training_time ?? model.execution_time ?? null,
    prediction_time: model.prediction_time ?? null,
    fold_results: (model.fold_results || model.details?.fold_results || []).slice(0, 100).map((fold) => ({
      fold: fold.fold ?? null,
      metrics: safeClone(fold.metrics || {}),
      training_time: fold.training_time ?? null,
      prediction_time: fold.prediction_time ?? null,
      optimization: safeClone(fold.optimization || {}),
    })),
    confusion_matrix: safeClone(model.confusion_matrix || model.metrics?.confusion_matrix || null),
    feature_importance: (model.feature_importance || []).slice(0, 20).map((item) => safeClone(item)),
    visualization_summary: safeClone(model.visualization_summary || null),
  }));
  return { models, summary: safeClone(result?.summary || {}) };
}

function createId() {
  if (globalThis.crypto?.randomUUID) return globalThis.crypto.randomUUID();
  return `exp_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 14)}`;
}

export function createExperimentId() { return createId(); }

export function createExperimentRecord({ config, result, dataset = {}, catalog = [], metadata = {}, id = createId(), now = new Date().toISOString() }) {
  if (!config || typeof config !== "object" || !Array.isArray(config.algorithms || config.selected_algorithms)) {
    throw new TypeError("A valid experiment configuration with selected algorithms is required.");
  }
  const algorithms = config.algorithms || config.selected_algorithms;
  const catalogById = new Map(catalog.map((item) => [item.id, item]));
  const models = resultMetrics(result);
  const configuredParameters = config.algorithm_params || {};
  for (const model of models.models) if (!Object.keys(model.effective_parameters || {}).length && model.algorithm_id) model.effective_parameters = safeClone(configuredParameters[model.algorithm_id] || {});
  const storedConfiguration = safeClone(config);
  delete storedConfiguration.workload_confirmation;
  const record = {
    schema_version: EXPERIMENT_SCHEMA_VERSION,
    id,
    name: String(metadata.name || `${config.learning_paradigm || config.paradigm || "ML"} experiment`).slice(0, 160),
    description: String(metadata.description || "").slice(0, 4000),
    tags: [...new Set((metadata.tags || []).map((tag) => String(tag).trim()).filter(Boolean))].slice(0, 30),
    notes: String(metadata.notes || "").slice(0, 10000),
    favorite: Boolean(metadata.favorite),
    created_at: metadata.created_at || now,
    modified_at: now,
    learning_paradigm: config.learning_paradigm || config.paradigm || "supervised",
    dataset: safeClone({ name: dataset.name || dataset.filename || null, rows: dataset.rows ?? null, columns: dataset.columns ?? null, fingerprint: dataset.fingerprint || null }),
    configuration: storedConfiguration,
    algorithm_provenance: algorithms.map((algorithmId) => {
      const algorithm = catalogById.get(algorithmId);
      return { id: algorithmId, name: algorithm?.name || algorithmId, implementation_metadata: safeClone(algorithm?.implementation_metadata || {}) };
    }),
    runtime_versions: safeClone(result?.runtime_versions || result?.report_metadata?.runtime_versions || {}),
    result: models,
  };
  return validateExperimentRecord(record);
}

export function migrateExperimentRecord(input) {
  const source = safeClone(input);
  const version = Number(source.schema_version || 0);
  if (version > EXPERIMENT_SCHEMA_VERSION) throw new Error(`Experiment schema ${version} is newer than this MLBench version supports.`);
  if (version === 0) {
    source.schema_version = 1;
    source.id ||= createId();
    source.name ||= "Imported legacy experiment";
    source.description ||= "";
    source.tags ||= [];
    source.notes ||= "";
    source.favorite = Boolean(source.favorite);
    source.created_at ||= new Date().toISOString();
    source.modified_at ||= source.created_at;
    source.configuration ||= source.config;
    source.dataset ||= {};
    source.algorithm_provenance ||= [];
    source.runtime_versions ||= {};
    source.learning_paradigm ||= source.configuration?.learning_paradigm || source.configuration?.paradigm || "supervised";
    source.result ||= resultMetrics(source.full_result || source.results || {});
    delete source.full_result;
    delete source.results;
    delete source.config;
  }
  return validateExperimentRecord(source);
}

export function validateExperimentRecord(input) {
  const record = safeClone(input);
  if (record.schema_version !== EXPERIMENT_SCHEMA_VERSION) throw new Error("Unsupported experiment schema version.");
  if (typeof record.id !== "string" || !ID_PATTERN.test(record.id)) throw new Error("Experiment ID is invalid.");
  if (typeof record.name !== "string" || !record.name.trim()) throw new Error("Experiment name is required.");
  if (typeof record.created_at !== "string" || !Number.isFinite(Date.parse(record.created_at)) || typeof record.modified_at !== "string" || !Number.isFinite(Date.parse(record.modified_at))) throw new Error("Experiment timestamps are invalid.");
  if (!record.configuration || typeof record.configuration !== "object" || Array.isArray(record.configuration)) throw new Error("Experiment configuration is missing or invalid.");
  if (!record.result || !Array.isArray(record.result.models)) throw new Error("Experiment result summary is missing or invalid.");
  record.result = safeClone(record.result);
  for (const [index, model] of record.result.models.entries()) {
    if (!model || typeof model !== "object" || typeof model.status !== "string" || typeof model.algorithm_name !== "string") throw new Error(`Experiment model ${index + 1} is missing its identity or status.`);
    if (!model.metrics || typeof model.metrics !== "object" || Array.isArray(model.metrics)) throw new Error(`Experiment model ${model.algorithm_name} has invalid metric data.`);
    if (!Array.isArray(model.fold_results) || !Array.isArray(model.feature_importance)) throw new Error(`Experiment model ${model.algorithm_name} has invalid detail summaries.`);
    for (const [metricName, metricValue] of Object.entries(model.metrics)) {
      if (metricValue !== null && typeof metricValue !== "number" && typeof metricValue !== "string" && typeof metricValue !== "boolean") throw new Error(`Metric ${metricName} on ${model.algorithm_name} has an unsupported value.`);
      if (typeof metricValue === "number" && !Number.isFinite(metricValue)) throw new Error(`Metric ${metricName} on ${model.algorithm_name} is not finite.`);
    }
    for (const field of ["training_time", "prediction_time"]) {
      const value = model[field];
      if (value !== null && value !== undefined && (typeof value !== "number" || !Number.isFinite(value) || value < 0)) throw new Error(`${field} on ${model.algorithm_name} is invalid.`);
    }
  }
  if (jsonBytes(record) > EXPERIMENT_LIMITS.maxRecordBytes) throw new Error("This experiment exceeds the 5 MiB record limit. Save a smaller result summary or export it separately.");
  return record;
}

export function summarizeExperiment(record) {
  return {
    schema_version: record.schema_version,
    id: record.id,
    name: record.name,
    description: record.description,
    tags: record.tags,
    favorite: record.favorite,
    created_at: record.created_at,
    modified_at: record.modified_at,
    learning_paradigm: record.learning_paradigm,
    dataset: record.dataset,
    algorithms: [...new Set([...(record.configuration.algorithms || record.configuration.selected_algorithms || []), ...(record.configuration.algorithm_instances || []).map((item) => item.algorithm_id)])],
    model_count: record.result.models.length,
    statuses: record.result.models.reduce((out, model) => { out[model.status] = (out[model.status] || 0) + 1; return out; }, {}),
    bytes: jsonBytes(record),
    metrics: record.result.models.map((model) => ({
      id: model.configuration_instance_id || model.algorithm_id,
      algorithm_id: model.algorithm_id,
      name: model.configuration_label || model.algorithm_name,
      metrics: Object.fromEntries(Object.entries(model.metrics || {}).filter(([, value]) => value === null || ["number", "string", "boolean"].includes(typeof value))),
    })),
  };
}

export function compareExperiments(records) {
  if (!Array.isArray(records) || records.length < 2 || records.length > EXPERIMENT_LIMITS.maxComparisons) throw new Error(`Choose 2 to ${EXPERIMENT_LIMITS.maxComparisons} experiments to compare.`);
  const first = records[0];
  const configOf = (record) => record.configuration || {};
  const differences = [];
  const compareField = (label, getter) => {
    const values = records.map(getter);
    if (values.some((value) => JSON.stringify(value) !== JSON.stringify(values[0]))) differences.push(label);
  };
  compareField("learning paradigm", (r) => r.learning_paradigm);
  compareField("task", (r) => configOf(r).task || configOf(r).task_type);
  compareField("dataset fingerprint or name", (r) => r.dataset?.fingerprint || r.dataset?.name);
  compareField("target", (r) => configOf(r).target || Object.entries(configOf(r).roles || {}).find(([, role]) => String(role).startsWith("target"))?.[0]);
  compareField("evaluation method", (r) => configOf(r).evaluation_method);
  compareField("evaluation split settings", (r) => [configOf(r).n_splits, configOf(r).repeats, configOf(r).training_size, configOf(r).test_size, configOf(r).random_state]);
  compareField("preprocessing", (r) => configOf(r).preprocessing);
  compareField("feature selection", (r) => configOf(r).feature_selection);
  compareField("sampling settings", (r) => [configOf(r).max_rows, configOf(r).custom_max_rows]);
  compareField("metric averaging", (r) => configOf(r).metric_average);
  compareField("positive class", (r) => configOf(r).positive_class);
  compareField("AUC aggregation", (r) => configOf(r).auc_aggregation);
  compareField("runtime versions", (r) => r.runtime_versions);
  const comparable = differences.length === 0;
  const algorithmRows = records.flatMap((record) => record.result.models.map((model) => {
    const foldStatistics = {};
    for (const metricName of Object.keys(model.metrics || {})) {
      const values = (model.fold_results || []).map((fold) => fold.metrics?.[metricName]).filter((value) => typeof value === "number" && Number.isFinite(value));
      if (!values.length) continue;
      const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
      const standardDeviation = Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length);
      foldStatistics[metricName] = { n: values.length, mean, standard_deviation: standardDeviation };
    }
    return { experiment_id: record.id, experiment_name: record.name, algorithm_id: model.configuration_instance_id || model.algorithm_id, registry_algorithm_id: model.algorithm_id, algorithm_name: model.configuration_label || model.algorithm_name, status: model.status, metrics: model.metrics, training_time: model.training_time, prediction_time: model.prediction_time, fold_results: model.fold_results, fold_statistics: foldStatistics };
  }));
  const candidates = algorithmRows.filter((row) => row.status === "success");
  const metricNames = [...new Set(candidates.flatMap((row) => Object.keys(row.metrics || {}).filter((name) =>
    typeof row.metrics[name] === "number" && Number.isFinite(row.metrics[name]) && metricDirection(name)
  )))];
  const best = comparable ? metricNames.map((name) => {
    const direction = metricDirection(name);
    const ranked = candidates.filter((row) => typeof row.metrics?.[name] === "number" && Number.isFinite(row.metrics[name])).sort((a, b) => direction === "higher" ? b.metrics[name] - a.metrics[name] : a.metrics[name] - b.metrics[name]);
    return ranked.length ? { metric: name, direction: direction === "higher" ? "higher is better" : "lower is better", top: ranked[0], value: ranked[0].metrics[name] } : null;
  }).filter(Boolean) : [];
  const configurationFields = ["algorithm_params", "preprocessing", "feature_selection", "evaluation_method", "n_splits", "repeats", "optimization", "random_state", "metric_average", "positive_class", "auc_aggregation", "max_rows", "custom_max_rows"];
  const configurationDifferences = configurationFields.map((field) => ({ field, values: records.map((record) => ({ experiment_id: record.id, experiment_name: record.name, value: configOf(record)[field] ?? null })) })).filter((item) => item.values.some((entry) => JSON.stringify(entry.value) !== JSON.stringify(item.values[0].value)));
  return { comparable, differences, warning: comparable ? "Comparable on recorded configuration metadata; results are descriptive and do not establish statistical significance." : `Comparisons differ in: ${differences.join(", ")}. Do not rank these experiments as directly comparable.`, configurationDifferences, algorithmRows, best };
}
