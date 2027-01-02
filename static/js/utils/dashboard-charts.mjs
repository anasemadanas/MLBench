import { dashboardLeaderboard } from "./dashboard-data.mjs";
import { metricDirection } from "./experiment-schema.mjs";
import { formatMetricValue, metricLabel } from "./formatters.js";
import { themeAwareChartConfig, themeAwareSvg } from "./theme-chart-config.mjs";

const finite = (value) => typeof value === "number" && Number.isFinite(value);
const esc = (value) => String(value ?? "").replace(/[&<>\"']/g, (character) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" })[character]);

function palette(index) { return ["#38bdf8", "#a78bfa", "#34d399", "#fbbf24", "#fb7185", "#22d3ee", "#c084fc", "#a3e635"][index % 8]; }

function histogram(values, binCount = 10) {
  const finiteValues = values.filter(finite);
  if (!finiteValues.length) return { labels: [], values: [] };
  const min = Math.min(...finiteValues); const max = Math.max(...finiteValues); const width = (max - min) / binCount || 1;
  const counts = Array.from({ length: binCount }, () => 0);
  finiteValues.forEach((value) => counts[Math.min(binCount - 1, Math.floor((value - min) / width))]++);
  return { labels: counts.map((_, index) => `${(min + index * width).toPrecision(3)}–${(min + (index + 1) * width).toPrecision(3)}`), values: counts };
}

export function normalizeEmbeddingAxes(dimensionCount, requested = {}) {
  const count = Math.max(0, Math.floor(Number(dimensionCount) || 0));
  if (count < 2) return null;
  const axes = [];
  for (const [key, fallback] of [["xAxis", 0], ["yAxis", 1], ["zAxis", 2]]) {
    if (key === "zAxis" && count < 3) break;
    const wanted = Number(requested[key]);
    const preferred = Number.isInteger(wanted) && wanted >= 0 && wanted < count ? wanted : fallback;
    const value = [preferred, ...Array.from({ length: count }, (_, index) => index)].find((index) => !axes.includes(index));
    axes.push(value);
  }
  return { xAxis: axes[0], yAxis: axes[1], ...(axes.length > 2 ? { zAxis: axes[2] } : {}) };
}

export function dashboardChartDefinitions(records, metric, { comparable = true, topN = 20 } = {}) {
  const models = (records || []).flatMap((record) => (record.result?.models || []).map((model) => ({ record, model })));
  const definitions = [];
  const metrics = dashboardLeaderboard(records, metric, { comparable, topN, catalog: [] }).filter((row) => row.status === "success" && finite(row.metric_value));
  if (metric && metrics.length) definitions.push({ id: "metric-comparison", title: `${metricLabel(metric, metrics[0].metric_value)} comparison`, kind: "bar", wide: true, note: comparable ? "Recorded values; only available finite values are plotted." : "Experiments are configuration-incompatible; values are shown without a cross-experiment rank.", labels: metrics.map((row) => `${row.algorithm_name} · ${row.experiment_name}`), values: metrics.map((row) => row.metric_value) });

  const paradigmSet = new Set((records || []).map((record) => record.learning_paradigm));
  if (comparable && paradigmSet.size <= 1 && models.length >= 2) {
    const names = [...new Set(models.flatMap(({ model }) => Object.keys(model.metrics || {}).filter((name) => metricDirection(name) && finite(model.metrics[name]))))].filter((name) => models.filter(({ model }) => finite(model.metrics?.[name])).length >= 2).slice(0, 8);
    if (names.length >= 2) {
      const rows = models.filter(({ model }) => model.status === "success").slice(0, 30);
      const headers = names.map((name) => `<th>${esc(metricLabel(name, rows.find(({ model }) => finite(model.metrics?.[name]))?.model.metrics[name]))}</th>`).join("");
      const values = rows.map(({ record, model }) => `<tr><th>${esc(model.algorithm_name)} · ${esc(record.name)}</th>${names.map((name) => {
        const candidateValues = rows.map(({ model: candidate }) => candidate.metrics?.[name]).filter(finite);
        const value = model.metrics?.[name];
        if (!finite(value)) return "<td>—</td>";
        const min = Math.min(...candidateValues); const max = Math.max(...candidateValues); const normalized = max === min ? 0.5 : (metricDirection(name) === "higher" ? value - min : max - value) / (max - min);
        const alpha = (0.12 + normalized * 0.65).toFixed(2);
        return `<td class="heat-cell" style="background-color:rgba(56,189,248,${alpha})" title="Relative min-max normalization; raw value ${value}">${value.toPrecision(4)}</td>`;
      }).join("")}</tr>`).join("");
      definitions.push({ id: "metric-heatmap", title: "Relative metric heatmap", kind: "table", note: "Cell shading is separately min-max normalized for each metric over the displayed results (lower or higher direction respected). Raw values are shown; this is not an overall score.", html: `<table class="chart-table-data"><thead><tr><th>Algorithm · experiment</th>${headers}</tr></thead><tbody>${values}</tbody></table>` });
    }
    const radarRows = models.filter(({ model }) => model.status === "success").slice(0, 6);
    const radarMetrics = [...new Set(radarRows.flatMap(({ model }) => Object.keys(model.metrics || {}).filter((name) => metricDirection(name) && finite(model.metrics[name]))))].filter((name) => radarRows.filter(({ model }) => finite(model.metrics?.[name])).length === radarRows.length).slice(0, 8);
    if (radarRows.length >= 2 && radarMetrics.length >= 3) {
      const datasets = radarRows.map(({ record, model }, modelIndex) => ({ label: `${model.algorithm_name} · ${record.name}`, color: palette(modelIndex), values: radarMetrics.map((name) => {
        const all = radarRows.map(({ model: candidate }) => candidate.metrics[name]); const min = Math.min(...all); const max = Math.max(...all); const value = model.metrics[name];
        return max === min ? 0.5 : (metricDirection(name) === "higher" ? value - min : max - value) / (max - min);
      }) }));
      definitions.push({ id: "metric-radar", title: "Relative metric profile", kind: "radar", note: "Each metric is min-max normalized across these results with its documented direction. Axes are not directly comparable; no combined score or significance is implied.", labels: radarMetrics.map((name) => metricLabel(name, radarRows[0].model.metrics[name])), datasets: datasets.map((dataset) => ({ ...dataset, values: dataset.values })) });
    }
  }

  const training = models.filter(({ model }) => model.status === "success" && finite(model.training_time));
  if (training.length) definitions.push({ id: "training-time", title: "Recorded training time", kind: "bar", note: "Per-model training time only; excludes other benchmark and browser work.", labels: training.slice(0, 100).map(({ record, model }) => `${model.algorithm_name} · ${record.name}`), values: training.slice(0, 100).map(({ model }) => model.training_time) });
  const prediction = models.filter(({ model }) => model.status === "success" && finite(model.prediction_time));
  if (prediction.length) definitions.push({ id: "prediction-time", title: "Recorded prediction time", kind: "bar", note: "Per-model prediction time as reported by the existing result.", labels: prediction.slice(0, 100).map(({ record, model }) => `${model.algorithm_name} · ${record.name}`), values: prediction.slice(0, 100).map(({ model }) => model.prediction_time) });
  const cost = models.filter(({ model }) => model.status === "success" && finite(model.training_time) && finite(model.metrics?.[metric]));
  if (metric && cost.length) definitions.push({ id: "cost-performance", title: `${metricLabel(metric, cost[0].model.metrics[metric])} versus training time`, kind: "scatter", note: "Each point is a recorded model result; different experiments may not be directly comparable.", points: cost.slice(0, 200).map(({ model }) => ({ x: model.training_time, y: model.metrics[metric] })) });

  const foldRows = [];
  for (const { record, model } of models) {
    for (const fold of model.fold_results || []) {
      if (finite(fold.metrics?.[metric])) foldRows.push({ label: `${model.algorithm_name} · ${record.name} · F${fold.fold}`, value: fold.metrics[metric] });
      if (foldRows.length >= 100) break;
    }
    if (foldRows.length >= 100) break;
  }
  if (foldRows.length) definitions.push({ id: "fold-distribution", title: `Fold-level ${metric}`, kind: "bar", note: `First ${foldRows.length} available recorded fold values; no additional fitting was performed.`, labels: foldRows.map((item) => item.label), values: foldRows.map((item) => item.value) });

  const diagnostic = models.find(({ model }) => model.status === "success" && model.predictions?.rows?.some((row) => finite(row.actual) && finite(row.predicted)));
  if (diagnostic) {
    const rows = diagnostic.model.predictions.rows.filter((row) => finite(row.actual) && finite(row.predicted)).slice(0, 300);
    const retainedNote = `${rows.length} retained prediction rows${diagnostic.model.predictions.sampled ? ` sampled from ${diagnostic.model.predictions.source_count} evaluated rows` : ""}; residual = actual − predicted.`;
    const actual = rows.map((row) => row.actual); const predicted = rows.map((row) => row.predicted);
    const identityMin = Math.min(...actual, ...predicted); const identityMax = Math.max(...actual, ...predicted);
    definitions.push({ id: "actual-predicted", title: `Actual vs predicted · ${diagnostic.model.algorithm_name}`, kind: "scatter", x_axis_label: "Actual (target units)", y_axis_label: "Predicted (target units)", reference_line: [{ x: identityMin, y: identityMin }, { x: identityMax, y: identityMax }], note: `${retainedNote} Dashed line is the identity reference, not a fitted trend.`, points: rows.map((row) => ({ x: row.actual, y: row.predicted })) });
    const residualPoints = rows.flatMap((row) => { const residual = row.actual - row.predicted; return finite(residual) ? [{ residual, actual: row.actual, predicted: row.predicted }] : []; });
    definitions.push({ id: "residuals", title: `Residuals vs predicted · ${diagnostic.model.algorithm_name}`, kind: "scatter", x_axis_label: "Predicted (target units)", y_axis_label: "Residual: actual − predicted (target units)", note: retainedNote, points: residualPoints.map((row) => ({ x: row.predicted, y: row.residual })) });
    definitions.push({ id: "residuals-vs-actual", title: `Residuals vs actual · ${diagnostic.model.algorithm_name}`, kind: "scatter", x_axis_label: "Actual (target units)", y_axis_label: "Residual: actual − predicted (target units)", note: retainedNote, points: residualPoints.map((row) => ({ x: row.actual, y: row.residual })) });
    const residuals = residualPoints.map((row) => row.residual); const absoluteErrors = residuals.map(Math.abs);
    if (residuals.length) {
      const residualNote = `${retainedNote} ${residuals.length} finite residuals; ten bins are descriptive, not an assumption test.`;
      definitions.push({ id: "residual-distribution", title: `Residual distribution · ${diagnostic.model.algorithm_name}`, kind: "bar", note: residualNote, ...histogram(residuals, 10) });
      definitions.push({ id: "absolute-error-distribution", title: `Absolute error distribution · ${diagnostic.model.algorithm_name}`, kind: "bar", note: `${residualNote} Not a refit or a full-population metric estimate.`, ...histogram(absoluteErrors, 10) });
      const orderedErrors = [...absoluteErrors].sort((a, b) => a - b);
      const quantiles = [["50th", 0.5], ["90th", 0.9], ["95th", 0.95], ["99th", 0.99]].map(([label, probability]) => `<tr><th>${label}</th><td>${orderedErrors[Math.max(0, Math.ceil(probability * orderedErrors.length) - 1)].toPrecision(6)}</td></tr>`).join("");
      definitions.push({ id: "error-quantiles", title: `Absolute error quantiles · ${diagnostic.model.algorithm_name}`, kind: "table", note: `${residualNote} Nearest-rank quantiles; values are in target units.`, html: `<table class="chart-table-data"><thead><tr><th>Quantile</th><th>Absolute error</th></tr></thead><tbody>${quantiles}</tbody></table>` });
    }
  }

  const confusionModels = models.filter(({ model }) => Array.isArray(model.confusion_matrix) && model.confusion_matrix.length).slice(0, 8);
  if (confusionModels.length) {
    const html = confusionModels.map(({ record, model }) => {
      const matrix = model.confusion_matrix; const labels = model.labels || [];
      const header = `<thead><tr><th>Actual ↓ / Predicted →</th>${(matrix[0] || []).map((_, index) => `<th>${esc(labels[index] ?? index)}</th>`).join("")}</tr></thead>`;
      const body = `<tbody>${matrix.map((row, rowIndex) => `<tr><th>${esc(labels[rowIndex] ?? rowIndex)}</th>${row.map((value) => `<td>${finite(value) ? value : "—"}</td>`).join("")}</tr>`).join("")}</tbody>`;
      const normalizedBody = `<tbody>${matrix.map((row, rowIndex) => { const total = row.reduce((sum, value) => sum + (finite(value) ? value : 0), 0); return `<tr><th>${esc(labels[rowIndex] ?? rowIndex)}</th>${row.map((value) => `<td>${total && finite(value) ? (value / total * 100).toFixed(1) + "%" : "—"}</td>`).join("")}</tr>`; }).join("")}</tbody>`;
      const columnTotals = (matrix[0] || []).map((_, columnIndex) => matrix.reduce((sum, row) => sum + (finite(row[columnIndex]) ? row[columnIndex] : 0), 0));
      const columnNormalizedBody = `<tbody>${matrix.map((row, rowIndex) => `<tr><th>${esc(labels[rowIndex] ?? rowIndex)}</th>${row.map((value, columnIndex) => `<td>${columnTotals[columnIndex] && finite(value) ? (value / columnTotals[columnIndex] * 100).toFixed(1) + "%" : "—"}</td>`).join("")}</tr>`).join("")}</tbody>`;
      const perClass = matrix.map((row, index) => { const tp = finite(row[index]) ? row[index] : 0; const support = row.reduce((sum, value) => sum + (finite(value) ? value : 0), 0); const predicted = matrix.reduce((sum, candidate) => sum + (finite(candidate[index]) ? candidate[index] : 0), 0); const precision = predicted ? tp / predicted : null; const recall = support ? tp / support : null; const f1 = precision !== null && recall !== null && precision + recall ? 2 * precision * recall / (precision + recall) : null; return `<tr><th>${esc(labels[index] ?? index)}</th><td>${precision === null ? "—" : (precision * 100).toFixed(2) + "%"}</td><td>${recall === null ? "—" : (recall * 100).toFixed(2) + "%"}</td><td>${f1 === null ? "—" : (f1 * 100).toFixed(2) + "%"}</td><td>${support}</td></tr>`; }).join("");
      return `<h4>${esc(model.algorithm_name)} · ${esc(record.name)}</h4><h5>Raw counts</h5><table class="chart-table-data">${header}${body}</table><h5>Row-normalized by actual class (%)</h5><table class="chart-table-data">${header}${normalizedBody}</table><h5>Column-normalized by predicted class (%)</h5><table class="chart-table-data">${header}${columnNormalizedBody}</table><h5>Per-class scores derived from the retained confusion matrix</h5><table class="chart-table-data"><thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead><tbody>${perClass}</tbody></table>`;
    }).join("");
    definitions.push({ id: "confusion-matrix", title: "Confusion matrix comparisons", kind: "table", note: "Each matrix retains its own stored class order. Counts are not normalized or pooled.", html });
  }

  const probabilities = models.find(({ model }) => model.status === "success" && model.predictions?.rows?.some((row) => row.probabilities && row.actual !== null && row.actual !== undefined));
  if (probabilities) {
    const rows = probabilities.model.predictions.rows;
    const positive = probabilities.model.metrics?.positive_class ?? rows.find((row) => row.probabilities && Object.keys(row.probabilities).length)?.actual;
    const scored = rows.filter((row) => row.actual !== null && row.actual !== undefined).map((row) => ({ actual: row.actual === positive ? 1 : 0, score: Number(row.probabilities?.[positive]) })).filter((row) => finite(row.score) && row.score >= 0 && row.score <= 1);
    if (scored.some((row) => row.actual === 1) && scored.some((row) => row.actual === 0)) {
      const sorted = [...scored].sort((a, b) => b.score - a.score);
      let tp = 0; let fp = 0; const positives = scored.filter((row) => row.actual).length; const negatives = scored.length - positives;
      const roc = [{ x: 0, y: 0 }]; const pr = [{ x: 0, y: 1 }]; const cumulativeGain = [{ x: 0, y: 0 }]; const lift = [];
      for (let index = 0; index < sorted.length;) {
        const score = sorted[index].score; let groupPositive = 0; let groupNegative = 0;
        while (index < sorted.length && sorted[index].score === score) { if (sorted[index].actual) groupPositive++; else groupNegative++; index++; }
        tp += groupPositive; fp += groupNegative;
        const recall = tp / positives; const populationFraction = (tp + fp) / scored.length;
        roc.push({ x: fp / negatives, y: recall }); pr.push({ x: recall, y: tp / (tp + fp) });
        cumulativeGain.push({ x: populationFraction, y: recall });
        if (populationFraction > 0) lift.push({ x: populationFraction, y: recall / populationFraction });
      }
      definitions.push({ id: "roc-curve", title: `Retained binary ROC · ${probabilities.model.algorithm_name}`, kind: "scatter", note: `Positive class: ${String(positive)}. Derived from ${scored.length} retained probability rows${probabilities.model.predictions.sampled ? " (sampled)" : ""}; this may differ from pooled/fold AUC aggregation.`, points: roc });
      definitions.push({ id: "precision-recall", title: `Retained precision-recall · ${probabilities.model.algorithm_name}`, kind: "scatter", note: `Positive class: ${String(positive)}. Derived only from retained probability rows.`, points: pr });
      const sampleNote = `${scored.length} retained probability rows${probabilities.model.predictions.sampled ? " (sampled from the evaluated population)" : ""}; tied scores advance together at each threshold.`;
      definitions.push({ id: "cumulative-gain", title: `Retained cumulative gain · ${probabilities.model.algorithm_name}`, kind: "scatter", x_axis_label: "Fraction of retained population inspected", y_axis_label: "Fraction of positive class captured", note: `Positive class: ${String(positive)}. ${sampleNote}`, points: cumulativeGain });
      definitions.push({ id: "lift-curve", title: `Retained lift · ${probabilities.model.algorithm_name}`, kind: "scatter", x_axis_label: "Fraction of retained population inspected", y_axis_label: "Cumulative lift over retained prevalence", note: `Positive class: ${String(positive)}. ${sampleNote} Lift is cumulative gain divided by inspected population fraction.`, points: lift });
      const bins = Array.from({ length: 10 }, () => ({ count: 0, score: 0, correct: 0 }));
      for (const row of scored) { const index = Math.min(9, Math.floor(row.score * 10)); bins[index].count++; bins[index].score += row.score; bins[index].correct += row.actual; }
      const calibration = bins.filter((bin) => bin.count).map((bin) => ({ x: bin.score / bin.count, y: bin.correct / bin.count }));
      if (calibration.length >= 2) definitions.push({ id: "calibration", title: `Retained calibration bins · ${probabilities.model.algorithm_name}`, kind: "scatter", note: `Ten-bin reliability summary from ${scored.length} retained rows${probabilities.model.predictions.sampled ? " (sampled)" : ""}. No calibrator was fitted.`, points: calibration });
    }
  }

  const embedding = models.find(({ model }) => Array.isArray(model.visualization_points) && model.visualization_points.some((point) => Array.isArray(point) && finite(point[0]) && finite(point[1])));
  if (embedding) {
    const points = embedding.model.visualization_points.filter((point) => Array.isArray(point) && finite(point[0]) && finite(point[1])).slice(0, 300);
    const groups = embedding.model.labels.length === embedding.model.visualization_points.length ? embedding.model.labels : [];
    const sourceName = embedding.model.metrics?.outlier_count !== undefined ? "Anomaly input" : embedding.model.metrics?.number_of_clusters !== undefined ? "Clustering input" : "Retained coordinates";
    definitions.push({ id: "embedding", title: `${sourceName} · ${embedding.model.algorithm_name}`, kind: "scatter", note: `${points.length} stored coordinate rows${embedding.model.visualization_sampled ? ` sampled from ${embedding.model.visualization_source_count}` : ""}; the dashboard does not project or recompute points.`, points: points.map((point, index) => ({ x: point[0], y: point[1], ...(groups.length ? { group: groups[index] } : {}) })) });
  }

  const dimensionality = models.filter(({ model }) => model.registry_algorithm_id && Array.isArray(model.transformed_values));
  for (const { record, model } of dimensionality.slice(0, 8)) {
    const detail = model.scientific_details;
    const rows = model.transformed_values.filter((row) => Array.isArray(row) && row.length >= 2 && row.every((value) => value === null || finite(value))).slice(0, 300);
    const dimensionCount = rows.reduce((count, row) => Math.min(count, row.length), Number.POSITIVE_INFINITY);
    if (rows.length && dimensionCount >= 2) definitions.push({ id: `reduction-embedding-${model.algorithm_id}`, title: `Retained dimensionality-reduction embedding · ${model.algorithm_name}`, kind: "scatter", note: `${rows.length}${model.transformed_values_sampled ? ` sampled from ${model.transformed_values_source_count}` : ""} fitted rows from ${record.name}; coordinates are actual stored estimator output.`, dimensions: rows, dimension_count: dimensionCount, points: rows.map((row) => ({ x: row[0], y: row[1] })) });
    for (const key of ["explained_variance", "explained_variance_ratio", "singular_values"]) {
      const values = detail[key];
      if (Array.isArray(values) && values.some(finite)) definitions.push({ id: `reduction-${key}-${model.algorithm_id}`, title: `${key.replaceAll("_", " ")} · ${model.algorithm_name}`, kind: "bar", labels: values.map((_, index) => `Component ${index + 1}`), values: values.map((value) => finite(value) ? value : null).filter((value) => value !== null), note: "Values are copied from the fitted estimator artifact; unavailable entries are omitted." });
    }
    if (Array.isArray(detail.explained_variance_ratio) && detail.explained_variance_ratio.some(finite)) {
      let total = 0;
      const values = detail.explained_variance_ratio.map((value) => { if (finite(value)) total += value; return finite(value) ? total : null; }).filter((value) => value !== null);
      definitions.push({ id: `reduction-cumulative-explained-variance-${model.algorithm_id}`, title: `Cumulative explained variance ratio · ${model.algorithm_name}`, kind: "line", labels: values.map((_, index) => `Component ${index + 1}`), values, note: "Cumulative sum of the fitted estimator's retained explained-variance ratios; omitted when the estimator does not define variance." });
    }
    if (Array.isArray(detail.components) && detail.components.length) {
      const components = detail.components.slice(0, 20); const columns = Math.min(30, ...components.map((row) => Array.isArray(row) ? row.length : 0));
      const html = `<table class="chart-table-data"><thead><tr><th>Component</th>${Array.from({ length: columns }, (_, index) => `<th>Feature ${index + 1}</th>`).join("")}</tr></thead><tbody>${components.map((row, index) => `<tr><th>${index + 1}</th>${row.slice(0, columns).map((value) => `<td>${finite(value) ? value.toPrecision(4) : "—"}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
      definitions.push({ id: `reduction-components-${model.algorithm_id}`, title: `Fitted component loadings · ${model.algorithm_name}`, kind: "table", html, note: "Signed fitted component coefficients. Feature names are unavailable in the retained estimator artifact." });
    }
  }

  const clusterModels = models.filter(({ model }) => model.registry_algorithm_id && Array.isArray(model.labels) && model.metrics?.number_of_clusters !== undefined).slice(0, 8);
  if (clusterModels.length) {
    const rows = clusterModels.flatMap(({ record, model }) => {
      const counts = new Map(); for (const label of model.labels) counts.set(String(label), (counts.get(String(label)) || 0) + 1);
      return [...counts].slice(0, 40).map(([label, count]) => ({ label: `${model.algorithm_name} · ${record.name} · ${label === "-1" ? "noise" : `cluster ${label}`}`, value: count }));
    }).slice(0, 200);
    definitions.push({ id: "cluster-sizes", title: "Recorded cluster and noise sizes", kind: "bar", labels: rows.map((row) => row.label), values: rows.map((row) => row.value), note: "Counts come from retained assigned labels. Noise label −1 is shown separately." });
    const metrics = ["number_of_clusters", "noise_points", "silhouette_score", "davies_bouldin_index", "calinski_harabasz_index"];
    const body = clusterModels.map(({ record, model }) => `<tr><th>${esc(model.algorithm_name)} · ${esc(record.name)}</th>${metrics.map((name) => `<td>${formatMetricValue(name, model.metrics?.[name])}</td>`).join("")}</tr>`).join("");
    definitions.push({ id: "clustering-quality", title: "Clustering quality and coverage", kind: "table", note: "Internal metrics are shown only when the backend computed them. No automatic embedding or projection is fitted.", html: `<table class="chart-table-data"><thead><tr><th>Model · experiment</th>${metrics.map((name) => `<th>${esc(metricLabel(name, clusterModels.find(({ model }) => model.metrics?.[name] !== undefined)?.model.metrics[name]))}</th>`).join("")}</tr></thead><tbody>${body}</tbody></table>` });
    const centerRows = clusterModels.flatMap(({ record, model }) => (model.scientific_details?.cluster_centers || []).slice(0, 100).map((center, index) => ({ name: `${model.algorithm_name} · ${record.name} · cluster ${index}`, center })));
    if (centerRows.length) {
      const columns = Math.min(30, ...centerRows.map(({ center }) => Array.isArray(center) ? center.length : 0));
      if (columns > 0) definitions.push({ id: "cluster-centers", title: "Fitted cluster centers", kind: "table", note: "Centers are emitted only by estimators exposing fitted cluster_centers_. Feature names are unavailable in this retained artifact.", html: `<table class="chart-table-data"><thead><tr><th>Model · cluster</th>${Array.from({ length: columns }, (_, index) => `<th>Feature ${index + 1}</th>`).join("")}</tr></thead><tbody>${centerRows.map(({ name, center }) => `<tr><th>${esc(name)}</th>${center.slice(0, columns).map((value) => `<td>${finite(value) ? value.toPrecision(4) : "—"}</td>`).join("")}</tr>`).join("")}</tbody></table>` });
    }
  }

  const reinforcement = models.filter(({ model }) => model.registry_algorithm_id && (model.episode_rewards.length || model.evaluation_episode_rewards.length));
  for (const { model } of reinforcement.slice(0, 8)) {
    for (const [key, title, values, sampled, sourceCount] of [
      ["episode_rewards", "Training episode rewards", model.episode_rewards, model.episode_rewards_sampled, model.episode_rewards_source_count],
      ["evaluation_episode_rewards", "Evaluation episode rewards", model.evaluation_episode_rewards, model.evaluation_episode_rewards_sampled, model.evaluation_episode_rewards_source_count],
      ["moving-average-rewards", "Recorded moving average rewards", model.moving_average_rewards, model.moving_average_rewards_sampled, model.moving_average_rewards_source_count],
    ]) {
      if (Array.isArray(values) && values.some(finite)) definitions.push({ id: `rl-${key}-${model.algorithm_id}`, title: `${title} · ${model.algorithm_name}`, kind: "line", labels: values.map((_, index) => `Episode ${index + 1}`), values: values.filter(finite), note: `Recorded completed episodes only${sampled ? `; ${values.length} sampled from ${sourceCount}` : ""}. Rendering does not run additional episodes.` });
      if (key === "episode_rewards" && !sampled && Array.isArray(values) && values.some(finite)) {
        let cumulative = 0;
        const totals = values.filter(finite).map((value) => (cumulative += value));
        definitions.push({ id: `rl-cumulative-rewards-${model.algorithm_id}`, title: `Cumulative training reward · ${model.algorithm_name}`, kind: "line", labels: totals.map((_, index) => `Episode ${index + 1}`), values: totals, note: "Running sum of all retained training episode rewards. No episodes are run by the dashboard." });
      }
    }
    if (model.episode_lengths.some(finite)) definitions.push({ id: `rl-lengths-${model.algorithm_id}`, title: `Training episode lengths · ${model.algorithm_name}`, kind: "line", labels: model.episode_lengths.map((_, index) => `Episode ${index + 1}`), values: model.episode_lengths.filter(finite), note: `Recorded environment steps${model.episode_lengths_sampled ? `; ${model.episode_lengths.length} sampled from ${model.episode_lengths_source_count}` : ""}.` });
    if (model.successes.some(finite)) definitions.push({ id: `rl-successes-${model.algorithm_id}`, title: `Training episode termination success · ${model.algorithm_name}`, kind: "line", labels: model.successes.map((_, index) => `Episode ${index + 1}`), values: model.successes.filter(finite), note: `Recorded terminal-success indicators${model.successes_sampled ? `; ${model.successes.length} sampled from ${model.successes_source_count}` : ""}. This is not a new evaluation run.` });
    if (Array.isArray(model.q_table) && model.q_table.length) {
      const rows = model.q_table.slice(0, 100); const columns = Math.min(30, ...rows.map((row) => Array.isArray(row) ? row.length : 0));
      if (columns > 0) definitions.push({ id: `rl-q-table-${model.algorithm_id}`, title: `Retained Q-table · ${model.algorithm_name}`, kind: "table", note: "Recorded state-action values from the fitted agent; no policy updates or episodes are run by the dashboard.", html: `<table class="chart-table-data"><thead><tr><th>State</th>${Array.from({ length: columns }, (_, index) => `<th>Action ${index}</th>`).join("")}</tr></thead><tbody>${rows.map((row, index) => `<tr><th>${index}</th>${row.slice(0, columns).map((value) => `<td>${finite(value) ? value.toPrecision(4) : "—"}</td>`).join("")}</tr>`).join("")}</tbody></table>` });
    }
  }

  const semi = models.filter(({ record, model }) => record.learning_paradigm === "semi_supervised" && model.status === "success");
  if (semi.length) {
    const body = semi.map(({ record, model }) => `<tr><th>${esc(model.algorithm_name)} · ${esc(record.name)}</th><td>${formatMetricValue("labeled_sample_count", model.metrics?.labeled_sample_count)}</td><td>${formatMetricValue("unlabeled_sample_count", model.metrics?.unlabeled_sample_count)}</td><td>${formatMetricValue("evaluated_samples", model.metrics?.evaluated_samples)}</td><td>${formatMetricValue("predicted_label_coverage", model.metrics?.predicted_label_coverage)}</td></tr>`).join("");
    definitions.push({ id: "semi-supervised-coverage", title: "Semi-supervised label and evaluation coverage", kind: "table", note: "Training labeled/unlabeled counts and evaluation coverage are distinct. Classification metrics use covered held-out labeled rows only.", html: `<table class="chart-table-data"><thead><tr><th>Model · experiment</th><th>Training labeled</th><th>Training unlabeled</th><th>Evaluated</th><th>Prediction coverage</th></tr></thead><tbody>${body}</tbody></table>` });
    const sampleRows = semi.flatMap(({ record, model }) => (model.semi_supervised_samples || []).map((sample) => ({ record, model, sample })));
    const evaluationRows = semi.flatMap(({ record, model }) => (model.semi_supervised_evaluation_samples || []).map((sample) => ({ record, model, sample })));
    if (sampleRows.length || evaluationRows.length) {
      const trainingBody = sampleRows.slice(0, 300).map(({ record, model, sample }) => `<tr><td>${esc(model.algorithm_name)} · ${esc(record.name)}</td><td>${esc(sample.row_index)}</td><td>${sample.input_labeled ? "Labeled in input" : "Unlabeled in input"}${sample.label_withheld ? " · withheld for training" : ""}</td><td>${sample.original_label == null ? "—" : esc(sample.original_label)}</td><td>${sample.inferred_label == null ? "—" : esc(sample.inferred_label)}</td></tr>`).join("");
      const evaluationBody = evaluationRows.slice(0, 300).map(({ record, model, sample }) => `<tr><td>${esc(model.algorithm_name)} · ${esc(record.name)}</td><td>${esc(sample.row_index)}</td><td>${sample.evaluation_label == null ? "—" : esc(sample.evaluation_label)}</td><td>${sample.inferred_label == null ? "—" : esc(sample.inferred_label)}</td><td>${sample.prediction_covered ? "Covered" : "Unassigned"}</td></tr>`).join("");
      definitions.push({ id: "semi-supervised-samples", title: "Aligned semi-supervised sample labels", kind: "table", note: "Original labels are shown only where they were used for training; withheld values remain hidden. Inferred labels, held-out evaluation labels, and coverage are separate. Historical results without aligned artifacts show no sample table.", html: `${trainingBody ? `<h4>Training input</h4><table class="chart-table-data"><thead><tr><th>Model · experiment</th><th>Input row</th><th>Original input state</th><th>Original label used</th><th>Inferred training label</th></tr></thead><tbody>${trainingBody}</tbody></table>` : ""}${evaluationBody ? `<h4>Held-out evaluation</h4><table class="chart-table-data"><thead><tr><th>Model · experiment</th><th>Input row</th><th>Evaluation label</th><th>Inferred label</th><th>Coverage</th></tr></thead><tbody>${evaluationBody}</tbody></table>` : ""}` });
    }
  }

  const selfSupervised = models.filter(({ record, model }) => record.learning_paradigm === "self_supervised" && model.pretraining_embeddings.length);
  for (const { model } of selfSupervised.slice(0, 8)) {
    const rows = model.pretraining_embeddings.filter((row) => Array.isArray(row) && finite(row[0]) && finite(row[1])).slice(0, 300);
    const dimensionCount = rows.reduce((count, row) => Math.min(count, row.length), Number.POSITIVE_INFINITY);
    if (rows.length) definitions.push({ id: `self-supervised-embedding-${model.algorithm_id}`, title: `Retained learned representation · ${model.algorithm_name}`, kind: "scatter", note: `${rows.length}${model.pretraining_embeddings_sampled ? ` sampled from ${model.pretraining_embeddings_source_count}` : ""} retained learned embeddings. Coordinates are actual stored representation values; no projection was fitted.`, dimensions: rows, dimension_count: dimensionCount, points: rows.map((row) => ({ x: row[0], y: row[1] })) });
  }

  for (const { model } of models.filter(({ model }) => model.scientific_details?.hierarchy).slice(0, 8)) {
    const hierarchy = model.scientific_details.hierarchy;
    if (Array.isArray(hierarchy.children) && hierarchy.children.length && hierarchy.children.length <= 300) {
      definitions.push({ id: `hierarchy-${model.algorithm_id}`, title: `Fitted hierarchy · ${model.algorithm_name}`, kind: "hierarchy", hierarchy, note: Array.isArray(hierarchy.distances) ? "Vertical position uses the estimator's actual merge distances." : "Merge structure is actual; vertical position indicates merge order only, not distance." });
    } else {
      definitions.push({ id: `hierarchy-${model.algorithm_id}`, title: `Fitted hierarchy summary · ${model.algorithm_name}`, kind: "table", note: "The retained merge list exceeds the dashboard artifact cap; only the fitted merge count is available.", html: `<table class="chart-table-data"><thead><tr><th>Leaf count</th><th>Merge count</th></tr></thead><tbody><tr><td>${formatMetricValue("leaf_count", hierarchy.leaf_count)}</td><td>${formatMetricValue("merge_count", hierarchy.merge_count)}</td></tr></tbody></table>` });
    }
  }

  const anomalyModels = models.filter(({ model }) => model.anomaly_scores?.some(finite)).slice(0, 8);
  anomalyModels.forEach((anomaly, anomalyIndex) => {
    const scores = anomaly.model.anomaly_scores.filter(finite); const min = Math.min(...scores); const max = Math.max(...scores); const width = (max - min) / 10 || 1;
    const counts = Array.from({ length: 10 }, () => 0); scores.forEach((score) => counts[Math.min(9, Math.floor((score - min) / width))]++);
    const threshold = anomaly.model.scientific_details?.anomaly_score_threshold;
    const thresholdIsValid = finite(threshold) && anomaly.model.scientific_details?.anomaly_score_convention === "higher_is_more_anomalous";
    const points = counts.map((count, index) => ({ x: min + (index + 0.5) * width, y: count }));
    const sourceSuffix = anomaly.model.anomaly_scores_sampled ? ` sampled from ${anomaly.model.anomaly_scores_source_count} rows` : "";
    definitions.push({ id: anomalyIndex ? `anomaly-scores-${anomaly.model.algorithm_id}` : "anomaly-scores", title: `Anomaly score distribution · ${anomaly.model.algorithm_name}`, kind: "scatter", note: `Ten-bin score summary from ${scores.length} retained${sourceSuffix}. Higher scores indicate greater anomaly under the stored convention. ${thresholdIsValid ? `Fitted threshold ${Number(threshold).toPrecision(5)} (${esc(anomaly.model.scientific_details.anomaly_threshold_source)}).` : "No fitted score threshold is available."}`, points, ...(thresholdIsValid ? { threshold_value: threshold } : {}) });
  });

  const rewards = models.find(({ model }) => model.episode_rewards?.some(finite));
  if (rewards) definitions.push({ id: "rl-rewards", title: `Episode rewards · ${rewards.model.algorithm_name}`, kind: "line", note: "Recorded training rewards. Viewing this chart does not resume training.", labels: rewards.model.episode_rewards.map((_, index) => String(index + 1)), values: rewards.model.episode_rewards.filter(finite) });
  const losses = models.find(({ model }) => model.loss_history?.some(finite));
  if (losses) definitions.push({ id: "pretraining-loss", title: `Pretraining loss · ${losses.model.algorithm_name}`, kind: "line", note: "Recorded loss history from the completed pretraining run.", labels: losses.model.loss_history.map((_, index) => String(index + 1)), values: losses.model.loss_history.filter(finite) });

  const importanceModels = models.filter(({ model }) => model.feature_importance?.length).slice(0, 8);
  if (importanceModels.length) {
    const body = importanceModels.flatMap(({ record, model }) => model.feature_importance.slice(0, 30).map((item) => ({ model, record, item }))).map(({ model, record, item }) => `<tr><td>${esc(model.algorithm_name)} · ${esc(record.name)}</td><td>${esc(item.feature ?? item.name ?? item.label ?? "Feature")}</td><td>${finite(item.importance) ? item.importance.toPrecision(5) : finite(item.value) ? item.value.toPrecision(5) : esc(item.importance ?? item.value ?? "—")}</td><td>${esc(item.method || model.explainability_method || "reported feature importance")}</td></tr>`).join("");
    definitions.push({ id: "feature-importance", title: "Feature explanation comparison", kind: "table", note: "Methods are labeled per model and may not be numerically comparable. Feature importance and coefficients are not causal effects.", html: `<table class="chart-table-data"><thead><tr><th>Model · experiment</th><th>Feature</th><th>Value</th><th>Method</th></tr></thead><tbody>${body}</tbody></table>` });
  }
  return definitions;
}

export function renderChartCard(definition, index = 0) {
  const axes = normalizeEmbeddingAxes(definition.dimension_count);
  const axisControl = axes ? `<fieldset class="embedding-controls"><legend>Embedding axes</legend><label>X axis<select data-embedding-axis="xAxis">${Array.from({ length: definition.dimension_count }, (_, axis) => `<option value="${axis}" ${axis === axes.xAxis ? "selected" : ""}>Component ${axis + 1}</option>`).join("")}</select></label><label>Y axis<select data-embedding-axis="yAxis">${Array.from({ length: definition.dimension_count }, (_, axis) => `<option value="${axis}" ${axis === axes.yAxis ? "selected" : ""}>Component ${axis + 1}</option>`).join("")}</select></label>${definition.dimension_count >= 3 ? `<label>Z axis<select data-embedding-axis="zAxis">${Array.from({ length: definition.dimension_count }, (_, axis) => `<option value="${axis}" ${axis === axes.zAxis ? "selected" : ""}>Component ${axis + 1}</option>`).join("")}</select></label><label class="embedding-3d-toggle"><input type="checkbox" data-embedding-3d> 3D view</label>` : ""}</fieldset>` : "";
  const content = definition.kind === "table" ? `<div class="chart-table">${definition.html}</div>` : `<div class="chart-wrap" data-chart-visual>${definition.kind === "hierarchy" ? "" : `<canvas aria-label="${esc(definition.title)}" role="img"></canvas>`}</div>`;
  return `<article class="chart-card${definition.wide ? " wide" : ""}" data-chart-id="${esc(definition.id)}" data-chart-index="${index}" data-rendered="false"><div class="chart-head"><h3>${esc(definition.title)}</h3><div class="chart-actions"><button type="button" data-chart-render>Render</button><button type="button" data-chart-fullscreen>Fullscreen</button><button type="button" data-chart-png>PNG</button><button type="button" data-chart-svg>SVG</button></div></div>${axisControl}${content}<p class="chart-note">${esc(definition.note || "")}</p></article>`;
}

function chartConfigBase(definition, chartType = null, requestedAxes = {}) {
  if (definition.kind === "radar") return { type: "radar", data: { labels: definition.labels, datasets: definition.datasets.map((dataset) => ({ label: dataset.label, data: dataset.values, borderColor: dataset.color, backgroundColor: `${dataset.color}33`, pointBackgroundColor: dataset.color })) }, options: { responsive: true, maintainAspectRatio: false, animation: false, scales: { r: { min: 0, max: 1, ticks: { color: "#94a3b8", backdropColor: "transparent" }, grid: { color: "#334155" }, angleLines: { color: "#334155" }, pointLabels: { color: "#cbd5e1" } } }, plugins: { legend: { labels: { color: "#cbd5e1" } } } } };
  if (definition.kind === "scatter") {
    const axes = normalizeEmbeddingAxes(definition.dimension_count, requestedAxes);
    const dataPoints = axes && Array.isArray(definition.dimensions)
      ? definition.dimensions.flatMap((row) => finite(row?.[axes.xAxis]) && finite(row?.[axes.yAxis]) ? [{ x: row[axes.xAxis], y: row[axes.yAxis] }] : [])
      : definition.points;
    let datasets;
    if (definition.threshold_value !== undefined && finite(definition.threshold_value)) {
      const scores = dataPoints.map((point) => point.x).filter(finite);
      const counts = dataPoints.map((point) => point.y).filter(finite);
      datasets = [
        { label: "Retained score-bin counts", data: dataPoints, backgroundColor: palette(0), borderColor: palette(0), showLine: false },
        { label: `Fitted threshold ${Number(definition.threshold_value).toPrecision(5)}`, data: [{ x: definition.threshold_value, y: 0 }, { x: definition.threshold_value, y: Math.max(1, ...counts) }], backgroundColor: "#fb923c", borderColor: "#fb923c", pointRadius: 0, borderDash: [6, 4], showLine: true },
      ];
    } else if (!axes && definition.points?.some((point) => point.group !== undefined)) {
      const groups = [...new Set(definition.points.map((point) => String(point.group)))].slice(0, 8);
      datasets = groups.map((group, index) => ({ label: group, data: definition.points.filter((point) => String(point.group) === group), backgroundColor: palette(index), borderColor: palette(index) }));
      if (new Set(definition.points.map((point) => String(point.group))).size > 8) datasets.push({ label: "Other groups", data: definition.points.filter((point) => !groups.includes(String(point.group))), backgroundColor: "#64748b", borderColor: "#64748b" });
    } else {
      datasets = [{ label: definition.title, data: dataPoints, backgroundColor: palette(0), borderColor: palette(0), showLine: ["roc-curve", "precision-recall", "calibration", "cumulative-gain", "lift-curve"].includes(definition.id) }];
      if (Array.isArray(definition.reference_line)) datasets.push({ label: "Identity reference", data: definition.reference_line, backgroundColor: "#94a3b8", borderColor: "#94a3b8", pointRadius: 0, borderDash: [6, 4], showLine: true });
    }
    const boundedCurve = ["roc-curve", "precision-recall", "calibration", "cumulative-gain"].includes(definition.id);
    const xText = axes ? `Component ${axes.xAxis + 1}` : definition.x_axis_label || (definition.threshold_value !== undefined ? "Anomaly score (higher = more anomalous)" : definition.id === "roc-curve" ? "False positive rate" : definition.id === "precision-recall" ? "Recall" : definition.id === "calibration" ? "Mean predicted probability" : "X value");
    const yText = axes ? `Component ${axes.yAxis + 1}` : definition.y_axis_label || (definition.threshold_value !== undefined ? "Retained sample count" : definition.id === "roc-curve" ? "True positive rate" : definition.id === "precision-recall" ? "Precision" : definition.id === "calibration" ? "Observed positive fraction" : "Y value");
    return { type: "scatter", data: { datasets }, options: { responsive: true, maintainAspectRatio: false, animation: false, parsing: false, scales: { x: { title: { display: true, text: xText }, min: boundedCurve || definition.id === "lift-curve" ? 0 : undefined, max: boundedCurve || definition.id === "lift-curve" ? 1 : undefined, ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } }, y: { title: { display: true, text: yText }, min: boundedCurve ? 0 : undefined, max: boundedCurve ? 1 : undefined, ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } } }, plugins: { legend: { display: datasets.length > 1 || definition.points?.some((point) => point.group !== undefined), labels: { color: "#cbd5e1" } } } } };
  }
  const type = chartType && ["bar", "line"].includes(chartType) && ["bar", "line"].includes(definition.kind) ? chartType : definition.kind;
  return { type, data: { labels: definition.labels, datasets: [{ label: definition.title, data: definition.values, backgroundColor: type === "bar" ? definition.labels.map((_, index) => palette(index)) : palette(0), borderColor: palette(0), pointRadius: definition.values.length > 100 ? 0 : 2, tension: 0.15 }] }, options: { responsive: true, maintainAspectRatio: false, animation: false, plugins: { legend: { display: false } }, scales: { x: { ticks: { color: "#94a3b8", maxRotation: 55, autoSkip: true }, grid: { color: "#1e293b" } }, y: { ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } } } } };
}

export function chartConfig(definition, chartType = null, requestedAxes = {}) {
  return themeAwareChartConfig(chartConfigBase(definition, chartType, requestedAxes));
}

function scatter3dSvg(definition, requestedAxes = {}) {
  const axes = normalizeEmbeddingAxes(definition.dimension_count, requestedAxes);
  if (!axes?.zAxis || !Array.isArray(definition.dimensions)) return "";
  const rows = definition.dimensions.filter((row) => [axes.xAxis, axes.yAxis, axes.zAxis].every((index) => finite(row?.[index]))).slice(0, 300);
  if (!rows.length) return "";
  const limits = [axes.xAxis, axes.yAxis, axes.zAxis].map((index) => ({ min: Math.min(...rows.map((row) => row[index])), max: Math.max(...rows.map((row) => row[index])) }));
  const normalize = (row, rowIndex) => {
    const range = limits[rowIndex].max - limits[rowIndex].min || 1;
    return (row[rowIndex] - limits[rowIndex].min) / range - 0.5;
  };
  const points = rows.map((row) => { const x = normalize(row, axes.xAxis); const y = normalize(row, axes.yAxis); const z = normalize(row, axes.zAxis); return { x: 450 + x * 310 + z * 150, y: 190 - y * 180 + z * 95, xValue: row[axes.xAxis], yValue: row[axes.yAxis], zValue: row[axes.zAxis], z }; });
  const marks = points.map((point, index) => { const hue = 190 + Math.round((point.z + 0.5) * 85); return `<circle cx="${point.x.toFixed(2)}" cy="${point.y.toFixed(2)}" r="4" fill="hsl(${hue} 82% 60%)"><title>Point ${index + 1}: Component ${axes.xAxis + 1}=${point.xValue}, Component ${axes.yAxis + 1}=${point.yValue}, Component ${axes.zAxis + 1}=${point.zValue}</title></circle>`; }).join("");
  return `<svg xmlns="http://www.w3.org/2000/svg" width="900" height="380" viewBox="0 0 900 380" role="img" aria-label="Three-axis embedding scatter"><rect width="100%" height="100%" fill="#0f172a"/><text x="20" y="24" fill="#e2e8f0" font-family="sans-serif" font-size="14">${esc(definition.title)} · 3D orthographic view</text><path d="M140 305L760 305M140 305L440 115M140 305L290 210" fill="none" stroke="#64748b"/><text x="765" y="310" fill="#cbd5e1" font-size="12">Component ${axes.xAxis + 1}</text><text x="442" y="110" fill="#cbd5e1" font-size="12">Component ${axes.yAxis + 1}</text><text x="245" y="205" fill="#cbd5e1" font-size="12">Component ${axes.zAxis + 1} · depth color</text>${marks}<text x="20" y="365" fill="#94a3b8" font-size="11">${rows.length} retained points; all coordinates are actual stored embedding values. No projection or fit was performed.</text></svg>`;
}

function hierarchySvg(definition) {
  const hierarchy = definition.hierarchy || {};
  const children = hierarchy.children;
  const leaves = Number(hierarchy.leaf_count);
  if (!Array.isArray(children) || children.length > 300 || !Number.isInteger(leaves) || leaves < 2 || children.length !== leaves - 1) return "";
  if (!children.every((pair, index) => Array.isArray(pair) && pair.length === 2 && pair.every((child) => Number.isInteger(child) && child >= 0 && child < leaves + index))) return "";
  const distances = hierarchy.distances;
  const hasDistances = Array.isArray(distances) && distances.length === children.length && distances.every(finite);
  const width = 1000; const height = 440; const left = 45; const right = 30; const top = 48; const base = 365;
  const nodes = Array.from({ length: leaves }, (_, leaf) => ({ x: left + (leaf + 0.5) * (width - left - right) / leaves, y: base }));
  const maximum = hasDistances ? Math.max(...distances, 1e-12) : Math.max(children.length - 1, 1);
  const lines = [];
  children.forEach(([leftChild, rightChild], index) => {
    const leftNode = nodes[leftChild]; const rightNode = nodes[rightChild];
    const value = hasDistances ? distances[index] : index;
    const y = base - (value / maximum) * (base - top);
    lines.push(`<path d="M${leftNode.x.toFixed(2)} ${leftNode.y.toFixed(2)}V${y.toFixed(2)}M${rightNode.x.toFixed(2)} ${rightNode.y.toFixed(2)}V${y.toFixed(2)}M${leftNode.x.toFixed(2)} ${y.toFixed(2)}H${rightNode.x.toFixed(2)}" fill="none" stroke="#38bdf8" stroke-width="1.35"><title>Merge ${index + 1}: ${hasDistances ? `distance ${value}` : `merge order ${index + 1}`}; leaves ${hierarchy.merge_counts?.[index] ?? "unavailable"}</title></path>`);
    nodes.push({ x: (leftNode.x + rightNode.x) / 2, y });
  });
  const axisLabel = hasDistances ? "Actual estimator merge distance" : "Merge order (not a distance)";
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-label="Fitted hierarchical merge tree"><rect width="100%" height="100%" fill="#0f172a"/><text x="20" y="25" fill="#e2e8f0" font-family="sans-serif" font-size="14">${esc(definition.title)}</text><text x="20" y="42" fill="#fbbf24" font-family="sans-serif" font-size="11">${axisLabel}</text>${lines.join("")}<path d="M${left} ${top}V${base}H${width - right}" fill="none" stroke="#64748b"/><text x="${width / 2}" y="${height - 12}" text-anchor="middle" fill="#94a3b8" font-size="11">Fitted leaves: ${leaves} · merges: ${children.length}</text></svg>`;
}

function svgForChartBase(definition, requestedAxes = {}) {
  const width = 900; const height = 360; const pad = 38;
  if (definition.kind === "hierarchy") return hierarchySvg(definition);
  if (definition.kind === "scatter3d") return scatter3dSvg(definition, requestedAxes);
  if (definition.kind === "scatter" && Array.isArray(definition.dimensions)) {
    const axes = normalizeEmbeddingAxes(definition.dimension_count, requestedAxes);
    if (axes) definition = { ...definition, points: definition.dimensions.flatMap((row) => finite(row?.[axes.xAxis]) && finite(row?.[axes.yAxis]) ? [{ x: row[axes.xAxis], y: row[axes.yAxis] }] : []), x_axis_label: `Component ${axes.xAxis + 1}`, y_axis_label: `Component ${axes.yAxis + 1}` };
  }
  if (definition.kind === "radar" && definition.datasets?.length) {
    const center = { x: width / 2, y: height / 2 }; const radius = 125; const count = definition.labels.length;
    const axes = definition.labels.map((label, index) => { const angle = -Math.PI / 2 + index * 2 * Math.PI / count; const x = center.x + radius * Math.cos(angle); const y = center.y + radius * Math.sin(angle); return `<line x1="${center.x}" y1="${center.y}" x2="${x}" y2="${y}" stroke="#64748b"/><text x="${center.x + (radius + 18) * Math.cos(angle)}" y="${center.y + (radius + 18) * Math.sin(angle)}" fill="#e2e8f0" font-family="sans-serif" font-size="12" text-anchor="middle">${esc(label)}</text>`; }).join("");
    const series = definition.datasets.slice(0, 6).map((dataset) => { const points = dataset.values.map((value, index) => { const angle = -Math.PI / 2 + index * 2 * Math.PI / count; const amount = Math.max(0, Math.min(1, Number(value) || 0)); return `${center.x + radius * amount * Math.cos(angle)},${center.y + radius * amount * Math.sin(angle)}`; }).join(" "); return `<polygon points="${points}" fill="${dataset.color}33" stroke="${dataset.color}" stroke-width="2"/>`; }).join("");
    return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}"><rect width="100%" height="100%" fill="#0f172a"/><text x="20" y="22" fill="#e2e8f0" font-family="sans-serif" font-size="14">${esc(definition.title)}</text>${axes}${series}</svg>`;
  }
  let values = definition.kind === "scatter" ? definition.points.flatMap((point) => [point.x, point.y]) : (definition.values || []);
  values = values.filter(finite);
  if (!values.length) return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}"><text x="20" y="40">No finite chart values</text></svg>`;
  const min = Math.min(...values); const max = Math.max(...values); const range = max - min || 1;
  let marks = "";
  if (definition.kind === "scatter") {
    const xs = definition.points.map((point) => point.x).filter(finite); const ys = definition.points.map((point) => point.y).filter(finite);
    const xMin = Math.min(...xs, ...(finite(definition.threshold_value) ? [definition.threshold_value] : [])); const xRange = Math.max(...xs, ...(finite(definition.threshold_value) ? [definition.threshold_value] : [])) - xMin || 1; const yMin = Math.min(...ys); const yRange = Math.max(...ys) - yMin || 1;
    const groups = [...new Set(definition.points.map((point) => point.group).filter((value) => value != null))].slice(0, 8);
    marks = definition.points.slice(0, 300).filter((point) => finite(point.x) && finite(point.y)).map((point) => `<circle cx="${pad + (point.x - xMin) / xRange * (width - 2 * pad)}" cy="${height - pad - (point.y - yMin) / yRange * (height - 2 * pad)}" r="3" fill="${groups.length ? groups.indexOf(point.group) < 0 ? "#64748b" : palette(groups.indexOf(point.group)) : "#38bdf8"}"><title>${esc(point.group ?? "Row")}: (${point.x}, ${point.y})</title></circle>`).join("");
    if (Array.isArray(definition.reference_line) && definition.reference_line.length > 1) {
      const line = definition.reference_line.filter((point) => finite(point.x) && finite(point.y));
      if (line.length > 1) marks += `<polyline fill="none" stroke="#94a3b8" stroke-width="2" stroke-dasharray="6 4" points="${line.map((point) => `${pad + (point.x - xMin) / xRange * (width - 2 * pad)},${height - pad - (point.y - yMin) / yRange * (height - 2 * pad)}`).join(" ")}"/>`;
    }
    if (["roc-curve", "precision-recall", "calibration", "cumulative-gain", "lift-curve"].includes(definition.id)) {
      const line = definition.points.filter((point) => finite(point.x) && finite(point.y));
      marks += `<polyline fill="none" stroke="#38bdf8" stroke-width="2" points="${line.map((point) => `${pad + (point.x - xMin) / xRange * (width - 2 * pad)},${height - pad - (point.y - yMin) / yRange * (height - 2 * pad)}`).join(" ")}"/>`;
    }
    if (finite(definition.threshold_value)) {
      const x = pad + (definition.threshold_value - xMin) / xRange * (width - 2 * pad);
      marks += `<line x1="${x}" x2="${x}" y1="${pad}" y2="${height - pad}" stroke="#fb923c" stroke-width="2" stroke-dasharray="6 4"><title>Fitted anomaly threshold: ${definition.threshold_value}</title></line>`;
    }
    if (groups.length) marks += groups.map((group, index) => `<text x="${pad + index * 100}" y="${height - 8}" fill="${palette(index)}" font-size="10">${esc(String(group).slice(0, 13))}</text>`).join("");
    if (new Set(definition.points.map((point) => point.group).filter((value) => value != null)).size > 8) marks += `<text x="${width - 98}" y="${height - 8}" fill="#94a3b8" font-size="10">Other groups</text>`;
  } else if (definition.kind === "bar") {
    const count = Math.min(definition.values.length, 100), displayed = definition.values.slice(0, count);
    const slot = (width - 2 * pad) / Math.max(count, 1), low = Math.min(0, ...displayed), high = Math.max(0, ...displayed), span = high - low || 1;
    const zero = height - pad - (0 - low) / span * (height - 2 * pad);
    marks = `<line x1="${pad}" y1="${zero}" x2="${width - pad}" y2="${zero}" stroke="#94a3b8"/>` + displayed.map((value, index) => { const y = height - pad - (value - low) / span * (height - 2 * pad); return `<rect x="${pad + index * slot + 2}" y="${Math.min(y, zero)}" width="${Math.max(1, slot - 4)}" height="${Math.max(1, Math.abs(zero - y))}" fill="${palette(index)}"><title>${esc(definition.labels?.[index] ?? index)}: ${value}</title></rect>`; }).join("");
  } else {
    const points = definition.values.slice(0, 300).map((value, index, all) => `${pad + index / Math.max(1, all.length - 1) * (width - 2 * pad)},${height - pad - (value - min) / range * (height - 2 * pad)}`).join(" ");
    marks = `<polyline fill="none" stroke="#38bdf8" stroke-width="2" points="${points}"/>`;
  }
  const axisText = definition.x_axis_label ? `<text x="${width / 2}" y="${height - 7}" text-anchor="middle" fill="#cbd5e1" font-size="11">${esc(definition.x_axis_label)}</text><text transform="translate(13 ${height / 2}) rotate(-90)" text-anchor="middle" fill="#cbd5e1" font-size="11">${esc(definition.y_axis_label)}</text>` : "";
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}"><rect width="100%" height="100%" fill="#0f172a"/><path d="M${pad} ${pad}V${height - pad}H${width - pad}" fill="none" stroke="#64748b"/>${marks}${axisText}<text x="${pad}" y="20" fill="#e2e8f0" font-family="sans-serif" font-size="14">${esc(definition.title)}</text></svg>`;
}

export function svgForChart(definition, requestedAxes = {}) {
  return themeAwareSvg(svgForChartBase(definition, requestedAxes));
}
