import { compareExperiments, metricDirection } from "./experiment-schema.mjs";

export const DASHBOARD_CURRENT_KEY = "mlbench.dashboard.current-results.v1";
export const DASHBOARD_CURRENT_ERROR_KEY = "mlbench.dashboard.current-result-error.v1";
export const DASHBOARD_SELECTED_KEY = "mlbench.dashboard.selected-experiments.v1";
export const DASHBOARD_TRANSFER_PREFIX = "mlbench.dashboard.transfer.v1.";
export const DASHBOARD_LIMITS = Object.freeze({
  maxExperiments: 10,
  maxModels: 200,
  maxLeaderboardRows: 200,
  maxChartPointsPerModel: 300,
  maxFoldRows: 100,
  maxSessionBytes: 4 * 1024 * 1024,
});

export function openDashboardInNewTab({
  windowRef = globalThis.window,
  session = globalThis.sessionStorage,
  local = globalThis.localStorage,
  selectedIds = [],
} = {}) {
  if (!windowRef || !local || !session || typeof windowRef.open !== "function") return false;
  const tokenBytes = new Uint8Array(18);
  globalThis.crypto?.getRandomValues?.(tokenBytes);
  if (!tokenBytes.some((value) => value !== 0)) return false;
  const token = [...tokenBytes].map((value) => value.toString(16).padStart(2, "0")).join("");
  const key = `${DASHBOARD_TRANSFER_PREFIX}${token}`;
  const snapshot = {
    expires_at: Date.now() + 60_000,
    current: session.getItem(DASHBOARD_CURRENT_KEY),
    error: session.getItem(DASHBOARD_CURRENT_ERROR_KEY),
    selected: [...new Set((Array.isArray(selectedIds) ? selectedIds : []).filter((id) => typeof id === "string" && id.length <= 100))].slice(0, DASHBOARD_LIMITS.maxExperiments),
  };
  const serialized = JSON.stringify(snapshot);
  if (new Blob([serialized]).size > DASHBOARD_LIMITS.maxSessionBytes) return false;
  try {
    for (const existingKey of Object.keys(local)) {
      if (!existingKey.startsWith(DASHBOARD_TRANSFER_PREFIX)) continue;
      try {
        const existing = JSON.parse(local.getItem(existingKey) || "null");
        if (!existing || existing.expires_at <= Date.now()) local.removeItem(existingKey);
      } catch { local.removeItem(existingKey); }
    }
    local.setItem(key, serialized);
    // Browsers return null for a successfully opened noopener tab as well as
    // for a blocked popup, so the expiring one-shot token is left to expire.
    windowRef.open(`/dashboard.html?transfer=${token}`, "_blank", "noopener,noreferrer");
    return true;
  } catch {
    try { local.removeItem(key); } catch { /* Best-effort cleanup. */ }
    return false;
  }
}

export function consumeDashboardTransfer(token, { session = globalThis.sessionStorage, local = globalThis.localStorage, now = Date.now() } = {}) {
  if (typeof token !== "string" || !/^[a-f0-9]{36}$/.test(token) || !session || !local) return false;
  const key = `${DASHBOARD_TRANSFER_PREFIX}${token}`;
  try {
    const value = JSON.parse(local.getItem(key) || "null");
    local.removeItem(key);
    if (!value || !Number.isFinite(value.expires_at) || value.expires_at < now || value.expires_at > now + 60_000) return false;
    if (typeof value.current === "string" && new Blob([value.current]).size <= DASHBOARD_LIMITS.maxSessionBytes) {
      session.setItem(DASHBOARD_CURRENT_KEY, value.current);
    }
    if (typeof value.error === "string") session.setItem(DASHBOARD_CURRENT_ERROR_KEY, value.error.slice(0, 500));
    if (Array.isArray(value.selected)) session.setItem(DASHBOARD_SELECTED_KEY, JSON.stringify(value.selected.filter((id) => typeof id === "string" && id.length <= 100).slice(0, DASHBOARD_LIMITS.maxExperiments)));
    return true;
  } catch { return false; }
}

function finite(value) { return typeof value === "number" && Number.isFinite(value); }

function safeValue(value, depth = 0) {
  if (depth > 8) return null;
  if (value === null || typeof value === "string" || typeof value === "boolean") return typeof value === "string" ? value.slice(0, 500) : value;
  if (finite(value)) return value;
  if (typeof value === "number") return null;
  if (Array.isArray(value)) return value.slice(0, 300).map((item) => safeValue(item, depth + 1));
  if (!value || typeof value !== "object") return null;
  const output = {};
  for (const [key, item] of Object.entries(value).slice(0, 100)) {
    if (["__proto__", "constructor", "prototype", "tree_artifact", "tree_visualization_html", "fitted_model", "pipeline_object"].includes(key)) continue;
    output[key] = safeValue(item, depth + 1);
  }
  return output;
}

export function sampleEvenly(values, limit = DASHBOARD_LIMITS.maxChartPointsPerModel) {
  if (!Array.isArray(values)) return { values: [], source_count: 0, sampled: false };
  const sourceCount = values.length;
  if (sourceCount <= limit) return { values: values.map(safeValue), source_count: sourceCount, sampled: false };
  const step = (sourceCount - 1) / (limit - 1);
  const sampled = Array.from({ length: limit }, (_, index) => safeValue(values[Math.round(index * step)]));
  return { values: sampled, source_count: sourceCount, sampled: true };
}

function boundedAlignedRows(actual, predicted, maxPoints, evaluatedSamples) {
  if (!Array.isArray(actual) || !Array.isArray(predicted)) return null;
  const length = Math.min(actual.length, predicted.length);
  if (!length) return null;
  const rows = Array.from({ length }, (_, index) => ({ actual: safeValue(actual[index]), predicted: safeValue(predicted[index]) }));
  const sample = sampleEvenly(rows, maxPoints);
  return { ...sample, sampled: sample.sampled || Number(evaluatedSamples) > length };
}

function foldSummary(folds) {
  if (!Array.isArray(folds)) return [];
  return folds.slice(0, DASHBOARD_LIMITS.maxFoldRows).map((fold, index) => ({
    fold: fold?.fold ?? index + 1,
    repeat: fold?.repeat ?? null,
    metrics: safeValue(fold?.metrics || {}),
    training_time: finite(fold?.training_time) ? fold.training_time : null,
    prediction_time: finite(fold?.prediction_time) ? fold.prediction_time : null,
  }));
}

function importanceSummary(model) {
  const explainability = model?.explainability || model?.details?.explainability || {};
  const native = explainability.native_importance?.features || [];
  const permutation = explainability.permutation_importance?.features || explainability.features || [];
  const coefficients = (explainability.linear_coefficients?.outputs || []).flatMap((output) =>
    (output.features || []).map((item) => ({ ...item, output: output.output, method: "signed linear coefficient" }))
  );
  const legacy = model?.feature_importance || model?.details?.feature_importance || [];
  return [
    ...(Array.isArray(native) ? native.map((item) => ({ ...item, value: item.mean_importance, method: "native feature importance" })) : []),
    ...(Array.isArray(permutation) ? permutation.map((item) => ({ ...item, value: item.mean_importance ?? item.importance, method: "permutation importance" })) : []),
    ...coefficients.map((item) => ({ ...item, value: item.mean_coefficient })),
    ...(Array.isArray(legacy) ? legacy.map((item) => ({ ...item, method: item.method || "reported feature importance" })) : []),
  ].slice(0, 30).map((item) => safeValue(item));
}

export function dashboardModel(model, index = 0) {
  const details = model?.details || {};
  const explainability = model?.explainability || {};
  const metrics = safeValue(model?.metrics || {});
  const evaluatedSamples = metrics.evaluated_samples ?? metrics.evaluation?.episode_count ?? null;
  const diagnostics = boundedAlignedRows(details.actual, details.predicted, DASHBOARD_LIMITS.maxChartPointsPerModel, evaluatedSamples);
  const debugRows = Array.isArray(model?.debug_predictions) ? sampleEvenly(model.debug_predictions, DASHBOARD_LIMITS.maxChartPointsPerModel) : null;
  const predictions = debugRows ? {
    rows: debugRows.values.map((row) => ({
      actual: safeValue(row?.actual), predicted: safeValue(row?.predicted),
      probabilities: safeValue(row?.probabilities || null),
      row_index: Number.isInteger(row?.row_index) ? row.row_index : null,
    })),
    source_count: debugRows.source_count,
    sampled: debugRows.sampled,
  } : (diagnostics ? { rows: diagnostics.values, source_count: diagnostics.source_count, sampled: diagnostics.sampled } : null);
  const visualization = details.visualization_points || details.transformed_values;
  const points = sampleEvenly(visualization, DASHBOARD_LIMITS.maxChartPointsPerModel);
  const labelSample = sampleEvenly(details.labels || model?.labels || metrics.labels || [], DASHBOARD_LIMITS.maxChartPointsPerModel);
  const anomaly = sampleEvenly(details.anomaly_scores, DASHBOARD_LIMITS.maxChartPointsPerModel);
  const episodeRewards = sampleEvenly(details.episode_rewards || details.training?.episode_rewards, DASHBOARD_LIMITS.maxChartPointsPerModel);
  const evaluationRewards = sampleEvenly(details.evaluation?.episode_rewards, DASHBOARD_LIMITS.maxChartPointsPerModel);
  const movingRewards = sampleEvenly(details.moving_average_rewards || details.training?.moving_average_rewards, DASHBOARD_LIMITS.maxChartPointsPerModel);
  const lossHistory = sampleEvenly(details.pretraining?.loss_history || details.loss_history, DASHBOARD_LIMITS.maxChartPointsPerModel);
  const pretrainingEmbeddings = sampleEvenly(details.pretraining?.embeddings, DASHBOARD_LIMITS.maxChartPointsPerModel);
  const transformedValues = sampleEvenly(details.transformed_values, DASHBOARD_LIMITS.maxChartPointsPerModel);
  const boundedDetails = {};
  for (const key of ["components", "explained_variance", "explained_variance_ratio", "singular_values", "cluster_centers", "hierarchy", "anomaly_score_convention", "anomaly_score_threshold", "anomaly_threshold_source"]) {
    if (details[key] !== undefined) boundedDetails[key] = safeValue(details[key]);
  }
  const episodeLengths = sampleEvenly(details.episode_lengths || details.training?.episode_lengths, DASHBOARD_LIMITS.maxChartPointsPerModel);
  const successes = sampleEvenly(details.successes || details.training?.successes, DASHBOARD_LIMITS.maxChartPointsPerModel);
  const evaluationEpisodeRewards = sampleEvenly(details.evaluation?.episode_rewards, DASHBOARD_LIMITS.maxChartPointsPerModel);
  const qTable = safeValue(details.q_table || null);
  return {
    model_id: model?.model_id || null,
    algorithm_id: model?.configuration_instance_id || model?.algorithm_id || model?.algorithm || model?.name || `algorithm_${index + 1}`,
    registry_algorithm_id: model?.algorithm_id || model?.algorithm || null,
    configuration_label: String(model?.configuration_label || "").slice(0, 80),
    algorithm_name: String(model?.configuration_label || model?.name || model?.algorithm_name || model?.algorithm || `Algorithm ${index + 1}`).slice(0, 200),
    status: model?.status || "unknown",
    error: typeof model?.error === "string" ? model.error.slice(0, 1500) : null,
    metrics,
    effective_parameters: safeValue(model?.algorithm_configuration?.parameters || model?.configuration || model?.effective_parameters || {}),
    training_time: finite(model?.training_time) ? model.training_time : finite(model?.execution_time) ? model.execution_time : null,
    prediction_time: finite(model?.prediction_time) ? model.prediction_time : null,
    fold_results: foldSummary(model?.fold_results || details.fold_results),
    confusion_matrix: safeValue(details.confusion_matrix || model?.confusion_matrix || metrics.confusion_matrix || null),
    labels: labelSample.values,
    labels_sampled: labelSample.sampled,
    predictions,
    visualization_points: points.values,
    visualization_sampled: points.sampled || points.source_count > points.values.length,
    visualization_source_count: points.source_count,
    anomaly_scores: anomaly.values,
    anomaly_scores_sampled: anomaly.sampled,
    anomaly_scores_source_count: anomaly.source_count,
    semi_supervised_samples: Array.isArray(details.training_samples) ? safeValue(details.training_samples) : null,
    semi_supervised_samples_sampled: details.training_samples_sampled === true,
    semi_supervised_samples_source_count: finite(details.training_samples_source_count) ? details.training_samples_source_count : null,
    semi_supervised_evaluation_samples: Array.isArray(details.evaluation_samples) ? safeValue(details.evaluation_samples) : null,
    semi_supervised_evaluation_samples_sampled: details.evaluation_samples_sampled === true,
    semi_supervised_evaluation_samples_source_count: finite(details.evaluation_samples_source_count) ? details.evaluation_samples_source_count : null,
    transformed_values: transformedValues.values,
    transformed_values_sampled: transformedValues.sampled,
    transformed_values_source_count: transformedValues.source_count,
    episode_rewards: episodeRewards.values,
    evaluation_rewards: evaluationRewards.values,
    moving_average_rewards: movingRewards.values,
    loss_history: lossHistory.values,
    pretraining_embeddings: pretrainingEmbeddings.values,
    episode_lengths: episodeLengths.values,
    episode_lengths_sampled: episodeLengths.sampled,
    episode_lengths_source_count: episodeLengths.source_count,
    successes: successes.values,
    successes_sampled: successes.sampled,
    successes_source_count: successes.source_count,
    q_table: qTable,
    scientific_details: boundedDetails,
    evaluation_details: safeValue(details.evaluation || null),
    evaluation_episode_rewards: evaluationEpisodeRewards.values,
    evaluation_episode_rewards_sampled: evaluationEpisodeRewards.sampled,
    evaluation_episode_rewards_source_count: evaluationEpisodeRewards.source_count,
    pretraining_embeddings_sampled: pretrainingEmbeddings.sampled,
    pretraining_embeddings_source_count: pretrainingEmbeddings.source_count,
    episode_rewards_sampled: episodeRewards.sampled,
    episode_rewards_source_count: episodeRewards.source_count,
    moving_average_rewards: movingRewards.values,
    moving_average_rewards_sampled: movingRewards.sampled,
    moving_average_rewards_source_count: movingRewards.source_count,
    training_details: safeValue(details.training || null),
    feature_importance: importanceSummary(model),
    explainability_method: explainabilityMethod(model),
    inspection_available: model?.inspection_available === true || model?.inspectionAvailable === true,
    source_details: safeValue(details.visualization_summary || model?.visualization_summary || null),
  };
}

function explainabilityMethod(model) {
  const explainability = model?.explainability || model?.details?.explainability || {};
  const value = explainability.method || explainability.type;
  if (value) return String(value).slice(0, 100);
  if (explainability.permutation_importance) return "permutation importance";
  if (explainability.native_importance?.available) return "native feature importance";
  if (explainability.linear_coefficients?.available) return "linear coefficients";
  if (explainability.native_feature_importance || model?.details?.feature_importance || model?.feature_importance) return "native feature importance";
  return null;
}

export function createDashboardRecord(result, { paradigm = "supervised", config = {}, dataset = {}, id, name } = {}) {
  const models = (Array.isArray(result?.models) ? result.models : []).slice(0, DASHBOARD_LIMITS.maxModels).map(dashboardModel);
  return {
    id: id || `current-${paradigm}`,
    name: String(name || `Current ${String(paradigm).replaceAll("_", " ")} result`).slice(0, 160),
    source: "current",
    learning_paradigm: paradigm,
    run_id: typeof result?.run_id === "string" ? result.run_id.slice(0, 100) : null,
    dataset: safeValue(dataset || {}),
    configuration: safeValue(config || result?.report_metadata?.configuration || result?.configuration || {}),
    runtime_versions: safeValue(result?.runtime_versions || result?.report_metadata?.runtime_versions || {}),
    result: { models, summary: safeValue(result?.summary || {}) },
  };
}

export function storeCurrentDashboardResult(result, metadata, storage = globalThis.sessionStorage) {
  try {
    const record = createDashboardRecord(result, metadata);
    let existing = {};
    try { existing = JSON.parse(storage.getItem(DASHBOARD_CURRENT_KEY) || "{}"); } catch { existing = {}; }
    if (!existing || typeof existing !== "object" || Array.isArray(existing)) existing = {};
    existing[record.learning_paradigm] = record;
    const serialized = JSON.stringify(existing);
    if (new Blob([serialized]).size > DASHBOARD_LIMITS.maxSessionBytes) {
      const reason = "Dashboard snapshot exceeded the 4 MiB session limit.";
      try { storage.setItem(DASHBOARD_CURRENT_ERROR_KEY, reason); } catch { /* Optional dashboard input. */ }
      return { stored: false, reason };
    }
    storage.setItem(DASHBOARD_CURRENT_KEY, serialized);
    try { storage.removeItem(DASHBOARD_CURRENT_ERROR_KEY); } catch { /* Optional status only. */ }
    return { stored: true, bytes: new Blob([serialized]).size };
  } catch (error) {
    try { storage.setItem(DASHBOARD_CURRENT_ERROR_KEY, error?.message || "Browser session storage is unavailable."); } catch { /* Optional status only. */ }
    return { stored: false, reason: error?.message || "Browser session storage is unavailable." };
  }
}

export function removeCurrentDashboardResult(paradigm, storage = globalThis.sessionStorage) {
  try {
    const existing = JSON.parse(storage.getItem(DASHBOARD_CURRENT_KEY) || "{}");
    if (!existing || typeof existing !== "object" || Array.isArray(existing)) return;
    delete existing[paradigm];
    if (Object.keys(existing).length) storage.setItem(DASHBOARD_CURRENT_KEY, JSON.stringify(existing));
    else storage.removeItem(DASHBOARD_CURRENT_KEY);
  } catch { /* Current results are optional dashboard inputs. */ }
}

export function readCurrentDashboardResults(storage = globalThis.sessionStorage) {
  try {
    const parsed = JSON.parse(storage.getItem(DASHBOARD_CURRENT_KEY) || "{}");
    return Object.values(parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : {})
      .filter((item) => item?.source === "current" && Array.isArray(item.result?.models));
  } catch { return []; }
}

export function readCurrentDashboardError(storage = globalThis.sessionStorage) {
  try { return storage.getItem(DASHBOARD_CURRENT_ERROR_KEY) || null; }
  catch { return "Browser session storage is unavailable."; }
}

export function dashboardMetricValue(model, metricName) {
  if (!metricName) return null;
  if (metricName === "training_time" || metricName === "prediction_time") return finite(model[metricName]) ? model[metricName] : null;
  const value = metricName.split(".").reduce((current, key) => current && typeof current === "object" ? current[key] : undefined, model.metrics);
  return finite(value) ? value : null;
}

export function numericMetricNames(records) {
  const names = new Set();
  for (const record of records || []) for (const model of record.result?.models || []) {
    const visit = (value, prefix, depth = 0) => {
      if (depth > 2 || !value || typeof value !== "object") return;
      for (const [key, item] of Object.entries(value)) {
        const name = prefix ? `${prefix}.${key}` : key;
        if (finite(item)) names.add(name);
        else if (item && typeof item === "object" && !Array.isArray(item)) visit(item, name, depth + 1);
      }
    };
    visit(model.metrics, "");
  }
  return [...names].sort();
}

export function dashboardCompatibility(records) {
  if (!Array.isArray(records) || records.length < 2) return { comparable: true, differences: [], warning: "One experiment selected; metric ranks are within this recorded run only." };
  const result = compareExperiments(records);
  return { comparable: result.comparable, differences: result.differences, warning: result.warning };
}

export function dashboardLeaderboard(records, metricName, { comparable = true, search = "", family = "", algorithmIds = null, topN = 0, sortDirection = null, catalog = [] } = {}) {
  const catalogById = new Map(catalog.map((item) => [item.id, item]));
  const items = [];
  for (const record of records || []) for (const model of record.result?.models || []) {
    const metadata = catalogById.get(model.registry_algorithm_id || model.algorithm_id) || {};
    items.push({ ...model, family_name: metadata.family_name || model.family_name || model.algorithm_name,
      experiment_id: record.id, experiment_name: record.name, learning_paradigm: record.learning_paradigm,
      dataset_name: record.dataset?.name || "", configuration: record.configuration || {} });
  }
  const query = search.trim().toLowerCase();
  const selected = new Set(Array.isArray(algorithmIds) ? algorithmIds : []);
  const filtered = items.filter((row) => {
    const algorithm = row.algorithm_id;
    if (selected.size && !selected.has(algorithm)) return false;
    if (family && row.family_name !== family) return false;
    return !query || `${row.algorithm_name} ${algorithm} ${row.experiment_name} ${row.learning_paradigm} ${row.dataset_name}`.toLowerCase().includes(query);
  });
  if (sortDirection === "training_time" || sortDirection === "prediction_time") {
    filtered.sort((a, b) => (a[sortDirection] ?? Number.POSITIVE_INFINITY) - (b[sortDirection] ?? Number.POSITIVE_INFINITY));
  } else if (metricName && metricDirection(metricName)) {
    const direction = sortDirection || metricDirection(metricName);
    filtered.sort((a, b) => {
      const left = dashboardMetricValue(a, metricName); const right = dashboardMetricValue(b, metricName);
      if (left === null) return right === null ? 0 : 1;
      if (right === null) return -1;
      return direction === "higher" ? right - left : left - right;
    });
  }
  const ranked = comparable && metricName && metricDirection(metricName)
    ? filtered.filter((row) => row.status === "success" && dashboardMetricValue(row, metricName) !== null)
    : [];
  const ranks = new Map(ranked.map((row, index) => [row, index + 1]));
  const limited = topN > 0 ? filtered.slice(0, topN) : filtered;
  return limited.map((row) => ({ ...row, metric_value: dashboardMetricValue(row, metricName), rank: ranks.get(row) || null }));
}

export function compatibilityWarnings(records) {
  return dashboardCompatibility(records);
}
