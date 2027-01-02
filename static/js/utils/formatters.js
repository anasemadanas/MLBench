export const escapeHtml = value => String(value ?? "").replace(/[&<>"']/g, char => ({ "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;" }[char]));
export const metric = value => value === null || value === undefined || value === "" ? "—" : (Number.isFinite(Number(value)) ? Number(value).toFixed(4) : "—");

const PERCENT_RATIO_METRICS = new Set([
  "accuracy", "auc", "average_precision", "balanced_accuracy", "completeness", "cumulative_explained_variance",
  "explained_variance_ratio", "explained_variance_ratio_sum", "f1_score", "fowlkes_mallows", "homogeneity", "hamming_loss", "jaccard", "normalized_mutual_info",
  "outlier_fraction", "precision", "predicted_label_coverage", "recall", "roc_auc", "success_rate", "top_3_accuracy",
  "v_measure",
]);

const LABELS = Object.freeze({
  accuracy: "Accuracy",
  adjusted_rand_index: "Adjusted Rand Index",
  auc_valid_folds: "Valid AUC Folds",
  auc_total_folds: "AUC Folds",
  auc_valid_repeats: "Valid AUC Repeats",
  auc_total_repeats: "AUC Repeats",
  average_precision: "Average Precision",
  balanced_accuracy: "Balanced Accuracy",
  brier_score: "Brier Score",
  calinski_harabasz_index: "Calinski–Harabasz Index",
  cohen_kappa: "Cohen’s Kappa",
  davies_bouldin_index: "Davies–Bouldin Index",
  explained_variance: "Explained Variance",
  explained_variance_ratio: "Explained Variance Ratio",
  explained_variance_ratio_sum: "Cumulative Explained Variance",
  cumulative_explained_variance: "Cumulative Explained Variance",
  f1_score: "F1 Score",
  fowlkes_mallows: "Fowlkes–Mallows Score",
  hamming_loss: "Hamming Loss",
  homogeneity: "Homogeneity",
  jaccard: "Jaccard Score",
  log_loss: "Log Loss",
  mae: "MAE",
  mape: "MAPE",
  max_error: "Maximum Error",
  mean_absolute_percentage_error: "Mean Absolute Percentage Error",
  mape_excluded_zero_targets: "Zero Targets Excluded from MAPE",
  mean_pinball_loss: "Mean Pinball Loss",
  mean_squared_log_error: "Mean Squared Log Error",
  median_absolute_error: "Median Absolute Error",
  mcc: "Matthews Correlation Coefficient",
  mse: "MSE",
  normalized_mutual_info: "Normalized Mutual Information",
  outlier_fraction: "Outlier Fraction",
  precision: "Precision",
  predicted_label_coverage: "Predicted Label Coverage",
  r2: "R²",
  recall: "Recall",
  roc_auc: "ROC AUC",
  rmse: "RMSE",
  silhouette_score: "Silhouette Score",
  success_rate: "Success Rate",
  top_3_accuracy: "Top-3 Accuracy",
  v_measure: "V-Measure",
  singular_values: "Singular Values",
});

const TARGET_UNIT_METRICS = new Set(["mae", "max_error", "mean_pinball_loss", "median_absolute_error", "rmse"]);
const COUNT_METRICS = new Set([
  "evaluated_samples", "failed_repeats", "inlier_count", "labeled_sample_count", "merge_count",
  "noise_points", "number_of_clusters", "number_of_input_dimensions", "number_of_output_dimensions",
  "outlier_count", "requested_repeats", "successful_repeats", "unlabeled_sample_count",
]);

export function metricLabel(name, value = undefined) {
  const base = LABELS[name] || String(name ?? "").replaceAll("_", " ");
  if (name === "explained_variance" && Array.isArray(value)) return `${base} (per-component feature variance units)`;
  if (name === "explained_variance" && value === undefined) return `${base} (task-specific)`;
  if (PERCENT_RATIO_METRICS.has(name) || name === "mape") return `${base} (%)`;
  if (name === "mean_absolute_percentage_error") return `${base} (ratio)`;
  if (TARGET_UNIT_METRICS.has(name)) return `${base} (target units)`;
  if (name === "mse") return `${base} (target units²)`;
  if (name === "mean_squared_log_error") return `${base} (log units²)`;
  if (name === "singular_values") return `${base} (feature scale units)`;
  if (name === "log_loss") return `${base} (nats/sample)`;
  if (name === "brier_score") return `${base} (probability error)`;
  if (COUNT_METRICS.has(name) || /^(?:auc_valid|auc_total)_/.test(name)) return `${base} (count)`;
  if (name === "training_time" || name === "prediction_time") return `${base} (s)`;
  return base;
}

export function metricDefinition(name, value = undefined) {
  if (name === "explained_variance" && Array.isArray(value)) {
    return Object.freeze({ name, label: metricLabel(name, value), unit: "per-component feature variance units", display_unit: "raw numeric value", display_multiplier: 1 });
  }
  let unit = "metric-specific; see metric name and result contract";
  let displayUnit = "raw numeric value";
  let multiplier = 1;
  if (PERCENT_RATIO_METRICS.has(name)) {
    unit = "ratio in [0, 1]";
    displayUnit = "percent";
    multiplier = 100;
  } else if (name === "mape") {
    unit = "percentage; zero-valued targets excluded and counted separately";
    displayUnit = "percent";
  } else if (name === "mean_absolute_percentage_error") {
    unit = "ratio; scikit-learn epsilon denominator semantics";
  } else if (TARGET_UNIT_METRICS.has(name)) {
    unit = "target units";
  } else if (name === "mse") {
    unit = "squared target units";
  } else if (name === "mean_squared_log_error") {
    unit = "squared natural-log units";
  } else if (COUNT_METRICS.has(name) || /^(?:auc_valid|auc_total)_/.test(name)) {
    unit = "count";
  } else if (name === "training_time" || name === "prediction_time") {
    unit = "seconds";
  } else if (["r2", "explained_variance", "adjusted_rand_index", "adjusted_mutual_info", "mcc", "cohen_kappa", "silhouette_score", "davies_bouldin_index", "calinski_harabasz_index", "rand_score"].includes(name)) {
    unit = "dimensionless score";
  } else if (name === "singular_values") {
    unit = "feature scale units";
  } else if (name === "mutual_info" || name === "mutual_information") {
    unit = "nats";
  } else if (name === "log_loss") {
    unit = "nats per evaluated sample";
  } else if (name === "brier_score") {
    unit = "mean squared probability error (dimensionless)";
  } else if (["average_reward", "episode_reward", "mean_reward"].includes(name)) {
    unit = "environment reward units";
  }
  return Object.freeze({ name, label: metricLabel(name, value), unit, display_unit: displayUnit, display_multiplier: multiplier });
}

export function metricExportLabel(name, value = undefined) {
  const definition = metricDefinition(name, value);
  const base = LABELS[name] || String(name ?? "").replaceAll("_", " ");
  if (PERCENT_RATIO_METRICS.has(name)) return `${base} [raw ratio 0–1]`;
  if (name === "mape") return `${base} [percentage; zero targets excluded]`;
  if (name === "mean_absolute_percentage_error") return `${base} [raw ratio; sklearn epsilon denominator]`;
  return `${base} [${definition.unit}]`;
}

export function metricDefinitionsForModels(models = []) {
  return models.map((model) => ({
    algorithm_id: model.algorithm_id || model.algorithm || model.id || null,
    configuration_instance_id: model.configuration_instance_id || null,
    metrics: Object.fromEntries(Object.entries(model.metrics || {}).map(([name, value]) => [name, metricDefinition(name, value)])),
  }));
}

export function addMetricDefinitions(payload) {
  if (!payload || !Array.isArray(payload.models)) return payload;
  return { ...payload, metric_definitions_by_model: metricDefinitionsForModels(payload.models) };
}

export const formatMetricValue = (name, value, digits = 5) => {
  if (Array.isArray(value) && ["explained_variance", "explained_variance_ratio"].includes(name)) {
    return `[${value.map((item) => formatMetricValue(name, item, digits)).join(", ")}]`;
  }
  if (value === null || value === undefined || value === "" || !Number.isFinite(Number(value))) return "—";
  const definition = metricDefinition(name, value);
  const number = Number(value) * definition.display_multiplier;
  const formatted = number.toFixed(digits);
  return definition.display_unit === "percent" ? `${formatted}%` : formatted;
};

export function formatMetricMeanStd(name, value, std, digits = 5) {
  const mean = formatMetricValue(name, value, digits);
  if (mean === "—" || std === null || std === undefined || !Number.isFinite(Number(std))) return mean;
  return `${mean} ± ${formatMetricValue(name, std, digits)}`;
}
