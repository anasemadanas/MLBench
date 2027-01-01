const PERCENT_RATIO_METRICS = new Set(["accuracy", "precision", "recall", "f1_score", "auc"]);
const TREE_ALGORITHMS = new Set([
  "decision_tree_clf",
  "decision_tree_id3",
  "decision_tree_reg",
  "random_forest_clf",
  "random_forest_reg",
]);
const LABELS = {
  holdout: "Holdout",
  kfold: "K-Fold",
  stratified_kfold: "Stratified K-Fold",
  repeated_random_split: "Repeated Random Split",
  repeated_kfold: "Repeated K-Fold",
  group_kfold: "Group K-Fold",
  stratified_group_kfold: "Stratified Group K-Fold",
  time_series_split: "Time Series Split",
  leave_one_out: "Leave-One-Out",
  leave_p_out: "Leave-P-Out",
  predefined_split: "Predefined Split",
  external_test: "External Test",
};

export function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function safeId(value, index = 0) {
  const normalized = String(value || `algorithm-${index + 1}`)
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, "-")
    .replace(/^-+|-+$/g, "");
  return normalized || `algorithm-${index + 1}`;
}

function metricLabel(name) {
  const known = {
    accuracy: "Accuracy",
    precision: "Precision",
    recall: "Recall",
    f1_score: "F1-Score",
    auc: "AUC",
  average_precision: "Average Precision",
  balanced_accuracy: "Balanced Accuracy",
  cohen_kappa: "Cohen's Kappa",
  log_loss: "Log Loss",
  median_absolute_error: "Median Absolute Error",
  explained_variance: "Explained Variance",
    mcc: "Matthews Correlation Coefficient",
    r2: "R²",
    mae: "MAE",
    mse: "MSE",
    rmse: "RMSE",
    mape: "MAPE (%)",
    evaluated_samples: "Evaluated Samples",
    successful_repeats: "Successful Repeats",
    failed_repeats: "Failed Repeats",
    requested_repeats: "Requested Repeats",
    auc_valid_folds: "Valid AUC Folds",
    auc_total_folds: "AUC Folds",
    auc_valid_repeats: "Valid AUC Repeats",
    auc_total_repeats: "AUC Repeats",
    mape_excluded_zero_targets: "Zero Targets Excluded from MAPE",
  };
  return known[name] || String(name).replaceAll("_", " ");
}

function numericValue(value) {
  if (value === null || value === undefined || value === "") return null;
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}

function formatMetric(name, value) {
  const number = numericValue(value);
  if (number === null) return "Unavailable";
  if (PERCENT_RATIO_METRICS.has(name)) return `${(number * 100).toFixed(2)}%`;
  if (name === "mape") return `${number.toFixed(2)}%`;
  if (Number.isInteger(number) && /samples|repeats|folds|excluded/i.test(name)) return String(number);
  return number.toFixed(4).replace(/\.?0+$/, "");
}

function metricValue(name, value, deviation) {
  const formatted = formatMetric(name, value);
  return formatted === "Unavailable" || numericValue(deviation) === null
    ? formatted
    : `${formatted} ± ${formatMetric(name, deviation)}`;
}

function getModels(result) {
  const models = Array.isArray(result?.models) ? result.models : result?.results;
  return Array.isArray(models) ? models : [];
}

function getAlgorithm(model, index) {
  return String(model?.algorithm || model?.algorithm_id || model?.id || `algorithm-${index + 1}`);
}

function getArtifactKey(model, index) {
  return String(model?.configuration_instance_id || getAlgorithm(model, index));
}

function getTask(result) {
  return result?.task || result?.task_type || "unknown";
}

function displayDate(value) {
  if (!value) return "Unavailable";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? escapeHtml(value) : escapeHtml(date.toLocaleString());
}

function strategyDescription(result, configuration = {}) {
  const method = result?.evaluation_method || configuration.evaluation_method;
  const label = LABELS[method] || (method ? String(method).replaceAll("_", " ") : "Unavailable");
  if (method === "holdout") {
    const trainRows = result?.train_rows;
    const testRows = result?.test_rows;
    const testSize = numericValue(result?.test_size ?? configuration.test_size);
    const split = trainRows != null && testRows != null
      ? `${trainRows} training / ${testRows} test rows`
      : testSize === null ? "" : `${(testSize * 100).toFixed(0)}% test`;
    return [label, split].filter(Boolean).join(" · ");
  }
  const folds = result?.n_splits ?? configuration.n_splits;
  const repeats = result?.repeats ?? configuration.repeats;
  if (method === "repeated_random_split") {
    const trainingSize = result?.training_size ?? configuration.training_size;
    const trainRows = result?.train_rows;
    const testRows = result?.test_rows;
    const splitDetails = trainRows != null && testRows != null
      ? `${trainRows} training / ${testRows} test rows`
      : "";
    const split = trainingSize == null ? splitDetails : `${trainingSize}% training${splitDetails ? ` (${splitDetails})` : ""}`;
    return [label, repeats == null ? "" : `${repeats} repeats`, split].filter(Boolean).join(" · ");
  }
  if (method === "repeated_kfold") {
    return [label, folds == null ? "" : `${folds} folds`, repeats == null ? "" : `${repeats} repeats`]
      .filter(Boolean).join(" · ");
  }
  return [label, folds == null ? "" : `${folds} folds`].filter(Boolean).join(" · ");
}

function detailValue(value) {
  if (value === null || value === undefined || value === "") return "Unavailable";
  if (typeof value === "number" && Number.isFinite(value)) return String(value);
  return String(value);
}

function renderCover(bundle, result, task) {
  const metadata = bundle.report?.metadata || bundle.metadata || {};
  const configuration = metadata.configuration || {};
  const datasetName = metadata.dataset_name || result.dataset_name || "Unavailable";
  const features = Array.isArray(result.feature_columns) ? result.feature_columns.length : null;
  const seed = result.random_state ?? configuration.random_state;
  const rows = result.rows_used ?? result.evaluated_samples ?? result.original_rows;
  const taskLabel = task === "classification" ? "Classification" : task === "regression" ? "Regression" : "Unavailable";
  return `<section class="cover-page report-page" id="cover">
    <p class="eyebrow">ML Benchmark Studio</p>
    <h1>Benchmark Report</h1>
    <p class="cover-dataset" dir="auto">${escapeHtml(datasetName)}</p>
    <p class="cover-task">${escapeHtml(taskLabel)} model evaluation</p>
    <dl class="cover-facts">
      <div><dt>Instances used</dt><dd>${escapeHtml(detailValue(rows))}</dd></div>
      <div><dt>Features</dt><dd>${features === null ? "Unavailable" : features}</dd></div>
      <div><dt>Target column</dt><dd dir="auto">${escapeHtml(detailValue(result.target))}</dd></div>
      <div><dt>Evaluation</dt><dd>${escapeHtml(strategyDescription(result, configuration))}</dd></div>
      <div><dt>Random seed</dt><dd>${escapeHtml(detailValue(seed))}</dd></div>
      <div><dt>Generated</dt><dd>${displayDate(bundle.report?.generated_at || bundle.generated_at)}</dd></div>
    </dl>
    <p class="cover-brand">Exact results from the selected benchmark run. No models were retrained to generate this report.</p>
  </section>`;
}

function renderContents(models) {
  if (!models.length) return `<section class="report-page" id="contents"><h2>Contents</h2><p>No algorithm results were present in this benchmark.</p></section>`;
  const links = models.map((model, index) => {
    const algorithm = getAlgorithm(model, index);
    const id = safeId(algorithm, index);
    const name = model.name || algorithm;
    return `<li><a href="#algorithm-${id}">${escapeHtml(name)}</a><span>${escapeHtml(model.status || "Unavailable")}</span></li>`;
  }).join("");
  return `<nav class="report-page contents-page" id="contents" aria-label="Table of contents">
    <h2>Contents</h2>
    <ol>${links}</ol>
  </nav>`;
}

function comparisonMetricNames(models) {
  const names = new Set();
  for (const model of models) {
    for (const key of Object.keys(model?.metrics || {})) names.add(key);
  }
  return [...names];
}

function renderComparison(models) {
  if (!models.length) return `<p class="notice">No algorithm results are available for comparison.</p>`;
  const metrics = comparisonMetricNames(models);
  const headers = metrics.map((name) => `<th>${escapeHtml(metricLabel(name))}</th>`).join("");
  const rows = models.map((model, index) => {
    const id = getAlgorithm(model, index);
    const status = model.status || "Unavailable";
    const cells = metrics.map((name) =>
      `<td>${escapeHtml(metricValue(name, model.metrics?.[name], model.metrics_std?.[name]))}</td>`
    ).join("");
    const rank = model.rank == null ? "Not ranked" : `#${model.rank}`;
    const train = model.training_time == null ? "Unavailable" : `${formatMetric("time", model.training_time)} s`;
    const predict = model.prediction_time == null ? "Unavailable" : `${formatMetric("time", model.prediction_time)} s`;
    return `<tr>
      <th scope="row" dir="auto">${escapeHtml(model.name || id)}</th>
      <td>${escapeHtml(rank)}</td><td>${escapeHtml(status)}</td>
      ${cells}<td>${escapeHtml(train)}</td><td>${escapeHtml(predict)}</td>
    </tr>`;
  }).join("");
  return `<div class="table-wrap"><table class="comparison-table">
    <thead><tr><th>Algorithm</th><th>Rank</th><th>Status</th>${headers}<th>Training time</th><th>Prediction time</th></tr></thead>
    <tbody>${rows}</tbody>
  </table></div>`;
}

function renderMetricGrid(metrics = {}, deviations = {}) {
  const entries = Object.entries(metrics);
  if (!entries.length) return `<p class="notice">No evaluation metrics were retained for this algorithm.</p>`;
  return `<dl class="metric-grid">${entries.map(([name, value]) => {
    const rendered = metricValue(name, value, deviations[name]);
    const explanation = value == null ? "Not defined or unavailable in the benchmark result." : "";
    return `<div><dt>${escapeHtml(metricLabel(name))}</dt><dd>${escapeHtml(rendered)}</dd>${explanation ? `<small>${escapeHtml(explanation)}</small>` : ""}</div>`;
  }).join("")}</dl>`;
}

function isConfusionMatrix(matrix, labels) {
  return Array.isArray(matrix) &&
    matrix.length > 0 &&
    matrix.every((row) => Array.isArray(row) && row.length === matrix.length) &&
    (!Array.isArray(labels) || !labels.length || labels.length === matrix.length);
}

function renderConfusionMatrix(details = {}) {
  const matrix = details.confusion_matrix;
  const labels = Array.isArray(details.labels) ? details.labels : [];
  if (!isConfusionMatrix(matrix, labels)) {
    return `<section class="report-block"><h3>Confusion Matrix</h3><p class="notice">Confusion matrix was not retained or is unavailable for this algorithm.</p></section>`;
  }
  const names = labels.length ? labels : matrix.map((_, index) => `Class ${index + 1}`);
  const rows = matrix.map((row, index) =>
    `<tr><th scope="row" dir="auto">${escapeHtml(names[index])}</th>${row.map((value) => `<td>${escapeHtml(value)}</td>`).join("")}</tr>`
  ).join("");
  const note = details.confusion_matrix_type === "hard_prediction_counts_across_repeats"
    ? `<p class="muted">Counts are accumulated across the successful repeats.</p>`
    : "";
  return `<section class="report-block"><h3>Confusion Matrix</h3>${note}
    <div class="table-wrap"><table class="confusion-table">
      <thead><tr><th>Actual \\ Predicted</th>${names.map((name) => `<th dir="auto">${escapeHtml(name)}</th>`).join("")}</tr></thead>
      <tbody>${rows}</tbody>
    </table></div></section>`;
}

function getPredictionSamples(model) {
  const repeatRows = (model.repeat_results || [])
    .filter((repeat) => repeat.status === "success" && Array.isArray(repeat.debug_predictions))
    .flatMap((repeat) => repeat.debug_predictions.map((row) => ({ ...row, repeat: repeat.repeat })));
  if (repeatRows.length) return repeatRows;
  if (Array.isArray(model.debug_predictions) && model.debug_predictions.length) return model.debug_predictions;
  return [];
}

function predictionRecords(model) {
  const samples = getPredictionSamples(model);
  if (samples.length) return samples.map((sample) => ({
    repeat: sample.repeat,
    fold: sample.fold,
    row_index: sample.row_index,
    actual: sample.actual,
    predicted: sample.predicted,
    probabilities: sample.probabilities,
  }));
  const actual = model.details?.actual;
  const predicted = model.details?.predicted;
  if (!Array.isArray(actual) || !Array.isArray(predicted)) return [];
  const length = Math.min(actual.length, predicted.length);
  return Array.from({ length }, (_, index) => ({
    actual: actual[index],
    predicted: predicted[index],
  }));
}

function csvCell(value) {
  const text = value == null ? "" : typeof value === "object" ? JSON.stringify(value) : String(value);
  return `"${text.replaceAll('"', '""')}"`;
}

export function predictionCsv(model) {
  const rows = predictionRecords(model);
  const header = ["repeat", "fold", "row_index", "actual", "predicted", "probabilities"];
  return [
    header.join(","),
    ...rows.map((row) => [
      row.repeat, row.fold, row.row_index, row.actual, row.predicted, row.probabilities,
    ].map(csvCell).join(",")),
  ].join("\r\n");
}

function renderPredictionDetails(model, algorithmId) {
  const rows = predictionRecords(model);
  if (!rows.length) {
    return `<section class="report-block"><h3>Prediction Details</h3><p class="notice">Row-level prediction details were not retained in this result.</p></section>`;
  }
  const shown = rows.slice(0, 200);
  const includeRepeat = rows.some((row) => row.repeat != null);
  const includeFold = rows.some((row) => row.fold != null);
  const includeRow = rows.some((row) => row.row_index != null);
  const columns = [
    ...(includeRepeat ? [["repeat", "Repeat"]] : []),
    ...(includeFold ? [["fold", "Fold"]] : []),
    ...(includeRow ? [["row_index", "Row"]] : []),
    ["actual", "Actual"],
    ["predicted", "Predicted"],
  ];
  const rowsHtml = shown.map((row) =>
    `<tr>${columns.map(([key]) => `<td dir="auto">${escapeHtml(detailValue(row[key]))}</td>`).join("")}</tr>`
  ).join("");
  const probabilities = rows.some((row) => row.probabilities != null);
  return `<section class="report-block prediction-block">
    <h3>Prediction Details</h3>
    <p class="muted">Showing ${shown.length} of ${rows.length} available prediction records${rows.length > shown.length ? "; download the CSV for all retained records." : "."}</p>
    <button class="screen-only secondary-button" type="button" data-prediction-download="${escapeHtml(algorithmId)}">Download prediction CSV</button>
    <div class="table-wrap"><table><thead><tr>${columns.map(([, label]) => `<th>${escapeHtml(label)}</th>`).join("")}</tr></thead><tbody>${rowsHtml}</tbody></table></div>
    ${probabilities ? `<p class="muted">Class scores are available in the downloaded CSV where they were retained.</p>` : ""}
  </section>`;
}

function debugSamplesFor(model, repeat = null) {
  if (repeat) return Array.isArray(repeat.debug_predictions) ? repeat.debug_predictions : [];
  if (Array.isArray(model.debug_predictions)) return model.debug_predictions;
  return [];
}

function exportableChart(markup) {
  if (!markup) return "";
  const styled = markup.replace(/(<svg\b[^>]*>)/, '$1<style>text{fill:#334155;font:11px Arial,sans-serif}.chart-reference{stroke:#94a3b8;stroke-width:1.5;stroke-dasharray:6 5}.chart-grid{stroke:#e2e8f0;stroke-width:1}</style>');
  return `<details class="chart-export"><summary>View chart and export</summary>${styled}<div class="screen-only chart-export-actions"><button type="button" class="secondary-button" data-chart-export="svg">Download SVG</button><button type="button" class="secondary-button" data-chart-export="png">Download PNG</button></div></details>`;
}

function rocCurve(samples, labels, className) {
  const rows = samples.map((sample) => ({
    actual: String(sample.actual),
    score: numericValue(sample.probabilities?.[className]),
  })).filter((sample) => sample.score !== null);
  const positive = rows.filter((row) => row.actual === String(className)).length;
  const negative = rows.length - positive;
  if (!positive || !negative) return null;
  rows.sort((a, b) => b.score - a.score);
  const points = [[0, 0]];
  let truePositive = 0;
  let falsePositive = 0;
  let index = 0;
  while (index < rows.length) {
    const score = rows[index].score;
    while (index < rows.length && rows[index].score === score) {
      if (rows[index].actual === String(className)) truePositive += 1;
      else falsePositive += 1;
      index += 1;
    }
    points.push([falsePositive / negative, truePositive / positive]);
  }
  return points;
}

function renderRocSvg(samples, labels, positiveClass = labels[1]) {
  const width = 560;
  const height = 330;
  const pad = 42;
  const colors = ["#0284c7", "#16a34a", "#9333ea", "#ea580c", "#db2777"];
  const curveLabels = labels.length === 2
    ? [labels.find((label) => String(label) === String(positiveClass))].filter(Boolean)
    : labels;
  const curves = curveLabels.map((label, index) => ({
    label,
    points: rocCurve(samples, labels, label),
    color: colors[index % colors.length],
  })).filter((curve) => curve.points);
  if (!curves.length) return "";
  const x = (value) => pad + value * (width - 2 * pad);
  const y = (value) => height - pad - value * (height - 2 * pad);
  const grid = [0, 0.5, 1].map((value) =>
    `<g><line x1="${x(value)}" y1="${pad}" x2="${x(value)}" y2="${height - pad}" class="chart-grid"/><line x1="${pad}" y1="${y(value)}" x2="${width - pad}" y2="${y(value)}" class="chart-grid"/><text x="${x(value)}" y="${height - 12}" text-anchor="middle">${Math.round(value * 100)}%</text></g>`
  ).join("");
  const lines = curves.map((curve) => {
    const path = curve.points.map(([xValue, yValue], index) =>
      `${index ? "L" : "M"} ${x(xValue)} ${y(yValue)}`
    ).join(" ");
    return `<path d="${path}" fill="none" stroke="${curve.color}" stroke-width="3"/><text x="${width - pad - 5}" y="${pad + 18 * (curves.indexOf(curve) + 1)}" text-anchor="end" fill="${curve.color}">${escapeHtml(curve.label)} vs rest</text>`;
  }).join("");
  return `<svg class="report-chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="ROC curve">
    ${grid}<line x1="${pad}" y1="${height - pad}" x2="${width - pad}" y2="${pad}" class="chart-reference"/>
    ${lines}<text x="${width / 2}" y="${height - 2}" text-anchor="middle">False Positive Rate</text>
    <text x="12" y="${height / 2}" transform="rotate(-90 12 ${height / 2})" text-anchor="middle">True Positive Rate</text>
  </svg>`;
}

function curveSamples(samples, className) {
  const bounded = samples.length > 2000
    ? samples.filter((_, index) => index % Math.ceil(samples.length / 2000) === 0).slice(0, 2000)
    : samples;
  return bounded.map((sample) => ({
    actual: String(sample.actual) === String(className) ? 1 : 0,
    score: numericValue(sample.probabilities?.[className]),
  })).filter((row) => row.score !== null && row.score >= 0 && row.score <= 1);
}

function precisionRecallPoints(rows) {
  const positives = rows.reduce((sum, row) => sum + row.actual, 0);
  if (!positives || positives === rows.length) return null;
  const sorted = [...rows].sort((a, b) => b.score - a.score);
  const points = [[0, 1]];
  let truePositive = 0;
  let predictedPositive = 0;
  for (let index = 0; index < sorted.length;) {
    const threshold = sorted[index].score;
    while (index < sorted.length && sorted[index].score === threshold) {
      truePositive += sorted[index].actual;
      predictedPositive += 1;
      index += 1;
    }
    points.push([truePositive / positives, truePositive / predictedPositive]);
  }
  return points;
}

function calibrationPoints(rows, binCount = 10) {
  if (rows.length < 2 || rows.some((row) => row.actual === 1) === false || rows.every((row) => row.actual === 1)) return null;
  const bins = Array.from({ length: binCount }, () => ({ count: 0, score: 0, positive: 0 }));
  for (const row of rows) {
    const index = Math.min(binCount - 1, Math.floor(row.score * binCount));
    bins[index].count += 1;
    bins[index].score += row.score;
    bins[index].positive += row.actual;
  }
  const points = bins.filter((bin) => bin.count).map((bin) => [bin.score / bin.count, bin.positive / bin.count]);
  return points.length ? points : null;
}

function renderDiagnosticSvg(points, label, xLabel, yLabel, kind) {
  if (!points?.length) return "";
  const width = 560;
  const height = 330;
  const pad = 42;
  const x = (value) => pad + value * (width - 2 * pad);
  const y = (value) => height - pad - value * (height - 2 * pad);
  const path = points.map(([xValue, yValue], index) => `${index ? "L" : "M"} ${x(xValue)} ${y(yValue)}`).join(" ");
  const dots = kind === "calibration"
    ? points.map(([xValue, yValue]) => `<circle cx="${x(xValue)}" cy="${y(yValue)}" r="4" fill="#16a34a"/>`).join("")
    : "";
  return `<svg class="report-chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="${escapeHtml(label)}">
    <line x1="${pad}" y1="${height - pad}" x2="${width - pad}" y2="${pad}" class="chart-reference"/>
    <path d="${path}" fill="none" stroke="#0284c7" stroke-width="3"/>${dots}
    <text x="${width / 2}" y="${height - 2}" text-anchor="middle">${escapeHtml(xLabel)}</text>
    <text x="12" y="${height / 2}" transform="rotate(-90 12 ${height / 2})" text-anchor="middle">${escapeHtml(yLabel)}</text>
  </svg>`;
}

function renderScoreDiagnostics(samples, labels, positiveClass = labels[1]) {
  if (!samples.length || !labels.length) return `<p class="notice">Precision-recall and calibration curves require retained row-level probabilities.</p>`;
  const classes = labels.length === 2
    ? [labels.find((label) => String(label) === String(positiveClass))].filter(Boolean)
    : labels;
  const sections = classes.map((label) => {
    const rows = curveSamples(samples, label);
    const pr = renderDiagnosticSvg(precisionRecallPoints(rows), `Precision-recall curve for ${label}`, "Recall", "Precision", "precision-recall");
    const calibration = renderDiagnosticSvg(calibrationPoints(rows), `Calibration curve for ${label}`, "Mean predicted probability", "Fraction of positives", "calibration");
    return `<div class="roc-repeat"><h4>${escapeHtml(label)}${labels.length > 2 ? " vs rest" : ""}</h4>
      <figure><figcaption>Precision-Recall</figcaption>${pr ? exportableChart(pr) : `<p class="notice">Precision-recall curve unavailable: both positive and negative samples are required.</p>`}</figure>
      <figure><figcaption>Calibration (10 uniform bins)</figcaption>${calibration ? exportableChart(calibration) : `<p class="notice">Calibration curve unavailable: both positive and negative samples are required.</p>`}</figure></div>`;
  }).join("");
  return sections;
}

function renderRocSection(model, task) {
  if (task !== "classification") return "";
  const repeats = Array.isArray(model.repeat_results) ? model.repeat_results : [];
  if (repeats.length) {
    return `<section class="report-block"><h3>ROC Curve</h3>${repeats.map((repeat) => {
      const labels = repeat.details?.labels || model.details?.labels || [];
      const positiveClass = repeat.metrics?.positive_class ?? model.metrics?.positive_class;
      const svg = renderRocSvg(debugSamplesFor(model, repeat), labels, positiveClass);
      const samples = debugSamplesFor(model, repeat);
      return `<div class="roc-repeat"><h4>Repeat ${escapeHtml(repeat.repeat)} · AUC ${escapeHtml(formatMetric("auc", repeat.metrics?.auc))}</h4>
        ${svg ? exportableChart(svg) : `<p class="notice">ROC curve unavailable for this repeat: row-level class scores were not retained.</p>`}
        ${renderScoreDiagnostics(samples, labels, positiveClass)}</div>`;
    }).join("")}</section>`;
  }
  const labels = model.details?.labels || [];
  const chart = renderRocSvg(debugSamplesFor(model), labels, model.metrics?.positive_class);
  return `<section class="report-block"><h3>ROC Curve</h3>
    ${chart ? exportableChart(chart) : `<p class="notice">ROC curve unavailable: row-level class scores were not retained. The benchmark AUC metric above remains the exact reported value when available.</p>`}
    ${renderScoreDiagnostics(debugSamplesFor(model), labels, model.metrics?.positive_class)}
  </section>`;
}

function chartPoint(value, min, max, start, span) {
  if (max === min) return start + span / 2;
  return start + ((value - min) / (max - min)) * span;
}

function regressionChart(values, residual = false) {
  const rows = values.map(([actual, predicted]) => {
    const yValue = residual ? actual - predicted : actual;
    return { x: residual ? predicted : actual, y: yValue };
  }).filter((row) => Number.isFinite(row.x) && Number.isFinite(row.y));
  if (!rows.length) return "";
  const width = 560;
  const height = 330;
  const pad = 44;
  const rawMinX = Math.min(...rows.map((row) => row.x));
  const rawMaxX = Math.max(...rows.map((row) => row.x));
  const rawMinY = Math.min(...rows.map((row) => row.y), residual ? 0 : Infinity);
  const rawMaxY = Math.max(...rows.map((row) => row.y), residual ? 0 : -Infinity);
  const minX = residual ? rawMinX : Math.min(rawMinX, rawMinY);
  const maxX = residual ? rawMaxX : Math.max(rawMaxX, rawMaxY);
  const minY = residual ? rawMinY : minX;
  const maxY = residual ? rawMaxY : maxX;
  const x = (value) => chartPoint(value, minX, maxX, pad, width - 2 * pad);
  const y = (value) => height - pad - chartPoint(value, minY, maxY, 0, height - 2 * pad);
  const dots = rows.map((row) => `<circle cx="${x(row.x)}" cy="${y(row.y)}" r="3" fill="#0284c7" fill-opacity="0.62"/>`).join("");
  const reference = residual
    ? `<line x1="${pad}" y1="${y(0)}" x2="${width - pad}" y2="${y(0)}" class="chart-reference"/>`
    : `<line x1="${x(Math.min(minX, minY))}" y1="${y(Math.min(minX, minY))}" x2="${x(Math.max(maxX, maxY))}" y2="${y(Math.max(maxX, maxY))}" class="chart-reference"/>`;
  const xLabel = residual ? "Predicted" : "Actual";
  const yLabel = residual ? "Residual (actual − predicted)" : "Predicted";
  return `<svg class="report-chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="${residual ? "Residual analysis" : "Actual versus predicted"}">
    ${reference}${dots}<text x="${width / 2}" y="${height - 5}" text-anchor="middle">${xLabel}</text>
    <text x="14" y="${height / 2}" transform="rotate(-90 14 ${height / 2})" text-anchor="middle">${yLabel}</text>
  </svg>`;
}

function renderRegressionCharts(model, task) {
  if (task !== "regression") return "";
  const actual = model.details?.actual;
  const predicted = model.details?.predicted;
  const pairs = Array.isArray(actual) && Array.isArray(predicted)
    ? Array.from({ length: Math.min(actual.length, predicted.length) }, (_, index) => [
      numericValue(actual[index]), numericValue(predicted[index]),
    ]).filter(([a, p]) => a !== null && p !== null)
    : [];
  if (!pairs.length) {
    return `<section class="report-block"><h3>Prediction Analysis</h3><p class="notice">Actual and predicted row-level values were not retained, so charts and residual analysis are unavailable.</p></section>`;
  }
  return `<section class="report-block chart-pair">
    <figure><figcaption>Actual vs Predicted</figcaption>${exportableChart(regressionChart(pairs))}</figure>
    <figure><figcaption>Residual Analysis</figcaption>${exportableChart(regressionChart(pairs, true))}</figure>
  </section>`;
}

function renderPerClass(details = {}) {
  const rows = Array.isArray(details.per_class) ? details.per_class : [];
  if (!rows.length) return "";
  return `<section class="report-block"><h3>Per-Class Metrics</h3><div class="table-wrap"><table>
    <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>Support</th></tr></thead>
    <tbody>${rows.map((row, index) => `<tr><th dir="auto">${escapeHtml(row.label ?? details.labels?.[index] ?? `Class ${index + 1}`)}</th>
      <td>${escapeHtml(formatMetric("precision", row.precision))}</td><td>${escapeHtml(formatMetric("recall", row.recall))}</td>
      <td>${escapeHtml(formatMetric("f1_score", row.f1_score))}</td><td>${escapeHtml(detailValue(row.support))}</td></tr>`).join("")}</tbody>
  </table></div></section>`;
}

function metricKeysFrom(records) {
  const keys = new Set();
  for (const record of records) {
    for (const key of Object.keys(record.metrics || {})) keys.add(key);
  }
  return [...keys];
}

function renderFoldResults(folds, task, holdout = false) {
  if (!Array.isArray(folds) || !folds.length) {
    return `<p class="notice">Fold-level metrics were not retained for this result.</p>`;
  }
  const keys = metricKeysFrom(folds);
  const tableRows = folds.map((fold, index) => `<tr>
    <th>${holdout ? "Holdout test split" : `Fold ${escapeHtml(fold.fold ?? index + 1)}`}</th>
    ${keys.map((key) => `<td>${escapeHtml(formatMetric(key, fold.metrics?.[key]))}</td>`).join("")}
    </tr>`).join("");
  const summary = holdout ? "" : `<tr class="fold-summary"><th>Mean ± SD (valid folds)</th>${keys.map((key) => {
    const values = folds.map((fold) => numericValue(fold.metrics?.[key])).filter((value) => value !== null);
    if (!values.length) return "<td>Unavailable</td>";
    const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
    const deviation = Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length);
    return `<td>${escapeHtml(formatMetric(key, mean))} ± ${escapeHtml(formatMetric(key, deviation))}</td>`;
  }).join("")}</tr>`;
  return `<div class="table-wrap"><table><thead><tr><th>${holdout ? "Evaluation split" : "Fold"}</th>${keys.map((key) => `<th>${escapeHtml(metricLabel(key))}</th>`).join("")}</tr></thead><tbody>${tableRows}${summary}</tbody></table></div>`;
}

function renderFoldScoreDistribution(folds, task) {
  if (!Array.isArray(folds) || folds.length < 2) return "";
  const key = task === "classification" ? "accuracy" : "r2";
  const values = folds.map((fold, index) => ({ fold: fold.fold ?? index + 1, score: numericValue(fold.metrics?.[key]) }))
    .filter((entry) => entry.score !== null);
  if (values.length < 2) return "";
  const min = Math.min(...values.map((entry) => entry.score));
  const max = Math.max(...values.map((entry) => entry.score));
  const width = 560;
  const height = 240;
  const left = 48;
  const right = width - 24;
  const top = 24;
  const bottom = height - 38;
  const x = (index) => values.length === 1 ? (left + right) / 2 : left + index * (right - left) / (values.length - 1);
  const y = (score) => max === min ? (top + bottom) / 2 : bottom - (score - min) * (bottom - top) / (max - min);
  const mean = values.reduce((sum, entry) => sum + entry.score, 0) / values.length;
  const points = values.map((entry, index) => `<circle cx="${x(index)}" cy="${y(entry.score)}" r="5" fill="#0284c7"><title>Fold ${escapeHtml(entry.fold)}: ${escapeHtml(formatMetric(key, entry.score))}</title></circle>`).join("");
  const svg = `<svg class="report-chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="Cross-validation ${escapeHtml(metricLabel(key))} distribution">
    <line x1="${left}" y1="${y(mean)}" x2="${right}" y2="${y(mean)}" class="chart-reference"/><text x="${right}" y="${y(mean) - 5}" text-anchor="end">Mean ${escapeHtml(formatMetric(key, mean))}</text>
    ${points}<text x="${width / 2}" y="${height - 6}" text-anchor="middle">Fold</text><text x="12" y="${height / 2}" transform="rotate(-90 12 ${height / 2})" text-anchor="middle">${escapeHtml(metricLabel(key))}</text>
  </svg>`;
  return `<section class="report-block"><h3>Cross-Validation Score Distribution</h3>${exportableChart(svg)}</section>`;
}

function renderRepeatResults(repeats, task) {
  if (!Array.isArray(repeats) || !repeats.length) return "";
  const keys = metricKeysFrom(repeats);
  const rows = repeats.map((repeat) => `<tr>
    <th>Repeat ${escapeHtml(repeat.repeat)}</th><td>${escapeHtml(repeat.status || "Unavailable")}</td>
    <td>${escapeHtml(detailValue(repeat.random_state))}</td>
    ${keys.map((key) => `<td>${escapeHtml(formatMetric(key, repeat.metrics?.[key]))}</td>`).join("")}
    <td>${escapeHtml(repeat.training_time == null ? "Unavailable" : `${formatMetric("time", repeat.training_time)} s`)}</td>
    <td>${escapeHtml(repeat.prediction_time == null ? "Unavailable" : `${formatMetric("time", repeat.prediction_time)} s`)}</td>
    <td>${escapeHtml(repeat.error || "—")}</td>
  </tr>`).join("");
  const nested = repeats.map((repeat) => `<details class="repeat-detail">
    <summary>Repeat ${escapeHtml(repeat.repeat)} · ${escapeHtml(repeat.status || "Unavailable")}</summary>
    ${task === "classification" ? `${renderConfusionMatrix(repeat.details || {})}${renderPerClass(repeat.details || {})}` : ""}
    <h4>Fold results for repeat ${escapeHtml(repeat.repeat)}</h4>
    ${renderFoldResults(repeat.fold_results || [], task)}
  </details>`).join("");
  return `<section class="report-block"><h3>Individual Repeat Results</h3>
    <div class="table-wrap"><table><thead><tr><th>Repeat</th><th>Status</th><th>Seed</th>
      ${keys.map((key) => `<th>${escapeHtml(metricLabel(key))}</th>`).join("")}
      <th>Training time</th><th>Prediction time</th><th>Error</th></tr></thead><tbody>${rows}</tbody></table></div>
    ${nested}</section>`;
}

function algorithmConfiguration(model, metadata, algorithmId) {
  const fitted = model.algorithm_configuration;
  if (fitted?.available === true) {
    const params = fitted.parameters || {};
    const omitted = Array.isArray(fitted.omitted_parameters) ? fitted.omitted_parameters : [];
    return `<pre class="config-json">${escapeHtml(JSON.stringify(params, null, 2))}</pre>
      ${omitted.length ? `<p class="notice">Non-JSON estimator settings were omitted: ${escapeHtml(omitted.join(", "))}.</p>` : ""}`;
  }
  const configured = metadata.configuration?.algorithm_params?.[algorithmId];
  if (configured && Object.keys(configured).length) {
    return `<p class="muted">Only explicitly configured parameters are available; fitted estimator defaults were not retained.</p>
      <pre class="config-json">${escapeHtml(JSON.stringify(configured, null, 2))}</pre>`;
  }
  return `<p class="notice">Detailed fitted estimator parameters were not retained in this result.</p>`;
}

function treeDepth(tree) {
  if (!Array.isArray(tree?.nodes)) return null;
  const byId = new Map(tree.nodes.map((node) => [Number(node.id), node]));
  const stack = [[Number(tree.root ?? 0), 0]];
  let maximum = 0;
  const seen = new Set();
  while (stack.length) {
    const [id, depth] = stack.pop();
    if (seen.has(id)) continue;
    seen.add(id);
    const node = byId.get(id);
    if (!node) continue;
    maximum = Math.max(maximum, depth);
    if (!node.is_leaf) {
      stack.push([Number(node.left), depth + 1], [Number(node.right), depth + 1]);
    }
  }
  return maximum;
}

function treeInfo(artifact, treeSvgBuilder) {
  const tree = artifact?.tree;
  if (!tree || !Array.isArray(tree.nodes)) {
    return `<p class="notice">The fitted tree artifact is unavailable or has expired for this repeat/fold.</p>`;
  }
  let svg = "";
  try {
    svg = treeSvgBuilder ? treeSvgBuilder(tree, artifact) : "";
  } catch (error) {
    return `<p class="notice">The saved tree could not be rendered: ${escapeHtml(error.message || error)}.</p>`;
  }
  return `<p class="muted">Criterion: ${escapeHtml(detailValue(artifact.criterion))} · Depth: ${escapeHtml(detailValue(treeDepth(tree)))} · Nodes: ${tree.nodes.length}</p>${svg}`;
}

function renderDecisionTrees(algorithmId, visualization, treeSvgBuilder) {
  const artifacts = Array.isArray(visualization?.artifacts) ? visualization.artifacts : [];
  const contexts = Array.isArray(visualization?.contexts) ? visualization.contexts : [];
  if (!contexts.length) return `<section class="report-block tree-block"><h3>Fitted Decision Tree</h3><p class="notice">No fitted tree artifact is available for this run. It may have expired or was not retained.</p></section>`;
  const artifactByContext = new Map(artifacts.map((item) => [
    `${item.context?.repeat ?? 0}:${item.context?.fold}`,
    item,
  ]));
  const current = visualization.current || artifactByContext.get(`${contexts[0].repeat ?? 0}:${contexts[0].fold}`);
  const selected = current?.context || contexts[0];
  const options = contexts.map((context) => {
    const value = `${context.repeat ?? 0}:${context.fold}`;
    const label = `${context.repeat ? `Repeat ${context.repeat} · ` : ""}Fold ${context.fold}`;
    const isSelected = Number(context.repeat ?? 0) === Number(selected.repeat ?? 0) && Number(context.fold) === Number(selected.fold);
    return `<option value="${escapeHtml(value)}"${isSelected ? " selected" : ""}>${escapeHtml(label)}</option>`;
  }).join("");
  if (visualization.printAll && artifacts.length) {
    const allTrees = artifacts.map((item) => {
      const context = item.context || {};
      const label = context.repeat ? `Repeat ${context.repeat} · Fold ${context.fold}` : `Fold ${context.fold}`;
      const content = item.error
        ? `<p class="notice">${escapeHtml(item.error)}</p>`
        : treeInfo(item.artifact, treeSvgBuilder);
      return `<figure class="tree-figure"><figcaption>Fitted tree — ${escapeHtml(label)}</figcaption>${content}</figure>`;
    }).join("");
    return `<section class="report-block tree-block" data-tree-algorithm="${escapeHtml(algorithmId)}"><h3>Fitted Decision Trees</h3>${allTrees}</section>`;
  }
  const treeContent = current?.error
    ? `<p class="notice">${escapeHtml(current.error)}</p>`
    : current?.artifact
      ? `<figure class="tree-figure"><figcaption>Fitted tree — ${escapeHtml(selected.repeat ? `Repeat ${selected.repeat} · Fold ${selected.fold}` : `Fold ${selected.fold}`)}</figcaption>${treeInfo(current.artifact, treeSvgBuilder)}</figure>`
      : `<p class="notice">The fitted tree loads when this section is viewed.</p>`;
  return `<section class="report-block tree-block" data-tree-algorithm="${escapeHtml(algorithmId)}"><h3>Fitted Decision Tree</h3>
    <p class="muted">Each diagram is from the actual fitted estimator for its recorded repeat and fold. No model was retrained.</p>
    <label class="screen-only">Fitted tree context<select data-tree-context="${escapeHtml(algorithmId)}"${contexts.length < 2 ? " disabled" : ""}>${options}</select></label>
    <div data-tree-view="${escapeHtml(algorithmId)}">${treeContent}</div>
  </section>`;
}

function renderImportance(artifact) {
  const items = Array.isArray(artifact?.feature_importances)
    ? [...artifact.feature_importances].sort((a, b) => Number(b.importance || 0) - Number(a.importance || 0))
    : [];
  if (!items.length) return `<p class="notice">Feature importance was not retained for this fitted forest.</p>`;
  const max = Math.max(...items.map((item) => numericValue(item.importance) || 0), 0);
  const width = 560;
  const rowHeight = 32;
  const height = Math.max(50, items.length * rowHeight);
  const bars = items.map((item, index) => {
    const value = numericValue(item.importance) || 0;
    const y = index * rowHeight;
    const barWidth = max > 0 ? Math.max(0, (value / max) * 270) : 0;
    return `<g><text x="0" y="${y + 20}" dir="auto">${escapeHtml(item.feature)}</text>
      <rect x="250" y="${y + 7}" width="270" height="16" fill="#e2e8f0"/>
      <rect x="250" y="${y + 7}" width="${barWidth.toFixed(2)}" height="16" fill="#0284c7"/>
      <text x="${width - 4}" y="${y + 20}" text-anchor="end">${value.toFixed(5)}</text></g>`;
  }).join("");
  const table = items.map((item, index) => `<tr><td>${index + 1}</td><th dir="auto">${escapeHtml(item.feature)}</th><td>${escapeHtml(formatMetric("importance", item.importance))}</td></tr>`).join("");
  return `<h4>Feature Importance</h4>
    <figure class="importance-chart"><figcaption>Importance from the selected fitted forest</figcaption>
      <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Feature importance, sorted from highest to lowest">${bars}</svg>
    </figure>
    ${artifact.feature_importances_truncated ? `<p class="muted">Showing the top ${items.length} of ${escapeHtml(artifact.feature_importances_total)} transformed features.</p>` : ""}
    <div class="table-wrap"><table><thead><tr><th>Rank</th><th>Feature</th><th>Importance</th></tr></thead><tbody>${table}</tbody></table></div>`;
}

function renderExplanationList(title, explanation, valueLabel, formatter) {
  if (!explanation) return "";
  if (explanation.available === false) {
    return `<section><h4>${escapeHtml(title)}</h4><p class="muted">${escapeHtml(explanation.reason || "Unavailable for this fitted estimator.")}</p></section>`;
  }
  const items = explanation.features || [];
  if (!items.length) return "";
  return `<section><h4>${escapeHtml(title)}</h4><p class="muted">${escapeHtml(explanation.interpretation || "")}</p>
    <ol>${items.map((item) => `<li><span dir="auto">${escapeHtml(item.feature)}</span>: ${escapeHtml(formatter(item))} ${escapeHtml(valueLabel)}${item.folds_used ? ` · ${escapeHtml(item.folds_used)} fold(s)` : ""}</li>`).join("")}</ol></section>`;
}

function renderModelExplanations(explainability) {
  if (!explainability) return "";
  const native = renderExplanationList(
    "Native estimator feature importance", explainability.native_importance,
    "mean estimator importance", (item) => Number(item.mean_importance).toPrecision(4),
  );
  const coefficientDetails = explainability.linear_coefficients;
  const coefficients = (coefficientDetails?.outputs || []).map((output) =>
    renderExplanationList(
      `Linear coefficients · ${output.output}`, { ...coefficientDetails, features: output.features },
      "signed coefficient; mean absolute magnitude", (item) => `${Number(item.mean_coefficient).toPrecision(4)}; ${Number(item.mean_absolute_coefficient).toPrecision(4)}`,
    )
  ).join("");
  const coefficientUnavailable = coefficientDetails?.available === false
    ? `<section><h4>Linear coefficients</h4><p class="muted">${escapeHtml(coefficientDetails.reason || "Unavailable for this fitted estimator.")}</p></section>` : "";
  const permutation = explainability.permutation_importance
    || (explainability.method === "permutation_importance" ? explainability : null);
  const permutationBlock = permutation
    ? `${renderExplanationList("Held-out permutation importance", permutation, "mean score decrease",
      (item) => Number(item.mean_importance).toPrecision(4))}${permutation.available === false ? "" : `<p class="muted">Scoring: ${escapeHtml(explainability.scoring || "estimator score")} · aggregated over ${escapeHtml(detailValue(explainability.folds_used))} held-out fold(s).</p>`}`
      || (permutation.available === false ? `<section><h4>Held-out permutation importance</h4><p class="muted">${escapeHtml(permutation.reason || explainability.reason || "Unavailable")}</p></section>` : "")
    : "";
  return native || coefficients || coefficientUnavailable || permutationBlock
    ? `<section class="report-block"><h3>Model Explanations</h3>${native}${coefficients}${coefficientUnavailable}${permutationBlock}</section>`
    : "";
}

function renderSelectedFeatureMapping(model) {
  const folds = (model.fold_results || []).filter((fold) => fold.feature_selection);
  if (!folds.length) return "";
  const visible = folds.slice(0, 12).map((fold) => {
    const selection = fold.feature_selection;
    const names = (selection.selected_features || []).map((name) => `<li dir="auto">${escapeHtml(name)}</li>`).join("");
    return `<details><summary>Fold ${escapeHtml(fold.fold)} · ${escapeHtml(selection.method)} · ${escapeHtml(selection.selected_features_total ?? selection.selected_features?.length ?? 0)} selected${selection.selected_features_truncated ? " · first 100 shown" : ""}</summary><ol>${names || "<li>No feature names retained.</li>"}</ol></details>`;
  }).join("");
  return `<section class="report-block"><h3>Selected Feature Mapping</h3><p class="muted">Names are from that fold's fitted transformations and selector. The list is bounded to the first 100 names per fold.</p>${visible}${folds.length > visible.length ? `<p class="muted">Showing 12 of ${folds.length} folds.</p>` : ""}</section>`;
}

export function renderForestVisualization(artifact, context, algorithmId, treeSvgBuilder) {
  if (!artifact) return `<p class="notice">The selected fitted forest tree is unavailable or has expired.</p>`;
  const selectedIndex = artifact.selected_tree_index ?? 0;
  return `<p class="muted">${escapeHtml(artifact.tree_count ?? "Unavailable")} estimators in this fitted forest · Selected context: ${escapeHtml(context?.repeat ? `Repeat ${context.repeat} · Fold ${context.fold}` : `Fold ${detailValue(context?.fold)}`)}.</p>
    <p class="notice">The visualization below is one individual tree, not the complete forest.</p>
    ${renderImportance(artifact)}
    <figure class="tree-figure"><figcaption>Selected forest member — Tree ${escapeHtml(selectedIndex)}</figcaption>
      ${treeInfo(artifact, treeSvgBuilder)}
    </figure>`;
}

function renderForestSection(algorithmId, visualization, treeSvgBuilder) {
  const contexts = Array.isArray(visualization?.contexts) ? visualization.contexts : [];
  const current = visualization?.current || null;
  if (!contexts.length) return `<section class="report-block tree-block"><h3>Random Forest Explorer</h3><p class="notice">No fitted forest visualization is available for this run. The report does not refit models.</p></section>`;
  const selectedContext = current?.context || contexts[0];
  const options = contexts.map((context) => {
    const value = `${context.repeat ?? 0}:${context.fold}`;
    const label = `${context.repeat ? `Repeat ${context.repeat} · ` : ""}Fold ${context.fold}`;
    const selected = Number(context.repeat ?? 0) === Number(selectedContext.repeat ?? 0) && Number(context.fold) === Number(selectedContext.fold);
    return `<option value="${escapeHtml(value)}"${selected ? " selected" : ""}>${escapeHtml(label)}</option>`;
  }).join("");
  const artifact = current?.artifact || null;
  const treeCount = Number(artifact?.tree_count || 0);
  const selectedIndex = Number(artifact?.selected_tree_index || 0);
  const treeOptions = Array.from({ length: treeCount }, (_, index) =>
    `<option value="${index}"${index === selectedIndex ? " selected" : ""}>Tree ${index}</option>`
  ).join("");
  const content = current?.error
    ? `<p class="notice">${escapeHtml(current.error)}</p>`
    : renderForestVisualization(artifact, selectedContext, algorithmId, treeSvgBuilder);
  return `<section class="report-block tree-block forest-report" data-forest-section="${escapeHtml(algorithmId)}" data-tree-algorithm="${escapeHtml(algorithmId)}">
    <h3>Random Forest Explorer</h3>
    <div class="forest-selectors screen-only">
      <label>Fitted forest context<select data-forest-context="${escapeHtml(algorithmId)}"${contexts.length < 2 ? " disabled" : ""}>${options}</select></label>
      <label>Individual tree<select data-forest-index="${escapeHtml(algorithmId)}"${treeCount < 2 ? " disabled" : ""}>${treeOptions || `<option value="0">Tree index unavailable</option>`}</select></label>
    </div>
    <div data-forest-view="${escapeHtml(algorithmId)}">${content}</div>
  </section>`;
}

function renderAlgorithm(model, index, task, metadata, visualizations, treeSvgBuilder) {
  const algorithmId = getAlgorithm(model, index);
  const artifactKey = getArtifactKey(model, index);
  const id = safeId(artifactKey, index);
  const status = model.status || "Unavailable";
  const details = model.details || {};
  const metrics = model.metrics || {};
  const isTree = TREE_ALGORITHMS.has(algorithmId);
  const isForest = algorithmId.startsWith("random_forest_");
  const visualization = visualizations[artifactKey] || {};
  const evaluationMethod = metadata.result?.evaluation_method || metadata.configuration?.evaluation_method;
  const foldBlock = model.repeat_results?.length
    ? renderRepeatResults(model.repeat_results, task)
    : `<section class="report-block"><h3>${evaluationMethod === "holdout" ? "Holdout Results" : "Individual Fold Results"}</h3>
      ${renderFoldResults(model.fold_results, task, evaluationMethod === "holdout")}</section>`;
  const foldDistributionBlock = evaluationMethod === "holdout" || model.repeat_results?.length
    ? ""
    : renderFoldScoreDistribution(model.fold_results, task);
  const treeBlock = !isTree ? "" : isForest
    ? renderForestSection(artifactKey, visualization, treeSvgBuilder)
    : renderDecisionTrees(artifactKey, visualization, treeSvgBuilder);
  const explainabilityBlock = renderModelExplanations(model.explainability);
  const selectedFeatureBlock = renderSelectedFeatureMapping(model);
  const classificationBlock = task === "classification"
    ? `${renderConfusionMatrix(details)}${model.repeat_results?.length ? "" : renderPerClass(details)}${renderRocSection(model, task)}${renderPredictionDetails(model, algorithmId)}`
    : renderRegressionCharts(model, task);
  const timeBlock = `<p class="timing-line"><strong>Training:</strong> ${escapeHtml(model.training_time == null ? "Unavailable" : `${formatMetric("time", model.training_time)} s`)}
    <span aria-hidden="true"> · </span><strong>Prediction:</strong> ${escapeHtml(model.prediction_time == null ? "Unavailable" : `${formatMetric("time", model.prediction_time)} s`)}</p>`;
  return `<section class="algorithm-section report-page" id="algorithm-${id}">
    <p class="eyebrow">Algorithm ${index + 1} of ${getModels({ models: metadata.models }).length || index + 1}</p>
    <h2 dir="auto">${escapeHtml(model.name || algorithmId)}</h2>
    <p class="algorithm-status ${status === "success" ? "status-success" : "status-error"}">Status: ${escapeHtml(status)}</p>
    ${model.error ? `<p class="error-note">${escapeHtml(model.error)}</p>` : ""}
    <section class="report-block"><h3>Algorithm Configuration</h3>
      <p class="muted">Identifier: <code>${escapeHtml(algorithmId)}</code></p>
      ${algorithmConfiguration(model, metadata, algorithmId)}
    </section>
    <section class="report-block"><h3>Evaluation Settings</h3>
      <p>${escapeHtml(strategyDescription(metadata.result || {}, metadata.configuration || {}))}</p>
      <p class="muted">Target: <span dir="auto">${escapeHtml(detailValue((metadata.result || {}).target))}</span> · Seed: ${escapeHtml(detailValue((metadata.result || {}).random_state ?? metadata.configuration?.random_state))}</p>
    </section>
    <section class="report-block"><h3>Evaluation Metrics</h3>${renderMetricGrid(metrics, model.metrics_std || {})}</section>
    ${timeBlock}
    ${classificationBlock}
    ${foldBlock}
    ${foldDistributionBlock}
    ${treeBlock}
    ${explainabilityBlock}
    ${selectedFeatureBlock}
  </section>`;
}

export function renderBenchmarkReport(bundle, visualizations = {}, treeSvgBuilder) {
  const report = bundle.report || bundle;
  const result = report.result || {};
  const metadata = {
    ...(report.metadata || bundle.metadata || {}),
    result,
    models: getModels(result),
  };
  const models = metadata.models;
  const task = getTask(result);
  const configuration = metadata.configuration || {};
  const comparison = renderComparison(models);
  const sections = models.map((model, index) =>
    renderAlgorithm(model, index, task, metadata, visualizations, treeSvgBuilder)
  ).join("");
  return `${renderCover(bundle, result, task)}
    ${renderContents(models)}
    <section class="report-page comparison-page" id="comparison">
      <p class="eyebrow">Run ${escapeHtml(result.run_id || "identifier unavailable")}</p>
      <h2>Overall Comparison</h2>
      <p>${escapeHtml(strategyDescription(result, configuration))}. Results below are taken directly from this benchmark run.</p>
      ${result.ranking_metric ? `<p class="muted">Benchmark ranking metric: ${escapeHtml(result.ranking_metric)}.</p>` : ""}
      ${comparison}
      ${Array.isArray(result.warnings) && result.warnings.length ? `<ul class="warning-list">${result.warnings.map((warning) => `<li>${escapeHtml(warning)}</li>`).join("")}</ul>` : ""}
    </section>
    ${sections || `<section class="report-page"><h2>Algorithm Details</h2><p>No algorithm reports are available.</p></section>`}`;
}

export function printReport(environment = globalThis) {
  if (typeof environment.print !== "function") {
    throw new Error("Printing is unavailable in this browser.");
  }
  environment.print();
}

