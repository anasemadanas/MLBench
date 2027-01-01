import { mountDataTable } from "./data-table.mjs";

export function formatPercentPointsMeanStd(value, std, digits = 2) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "—";
  const format = (number) => `${Number(number).toFixed(digits)}%`;
  if (std === null || std === undefined || !Number.isFinite(Number(std))) return format(value);
  return `${format(value)} ± ${format(std)}`;
}

export function evaluationAggregationLabel(result = {}) {
  const method = result.evaluation_method || "holdout";
  if (["repeated_kfold", "repeated_random_split"].includes(method)) {
    return "Top-level metrics are arithmetic means across successful repeats. Fold summaries show the arithmetic mean and population standard deviation of available fold metrics within each repeat.";
  }
  if (["kfold", "stratified_kfold", "group_kfold", "stratified_group_kfold", "leave_one_out", "leave_p_out", "leave_one_group_out", "leave_p_groups_out"].includes(method)) {
    return "Top-level metrics are calculated from pooled out-of-fold predictions. Fold mean and population standard deviation are separate summaries of available per-fold metric values.";
  }
  if (method === "holdout" || method === "external_test") {
    return "Top-level metrics are calculated from held-out evaluation predictions; they are not pooled out-of-fold scores.";
  }
  const labels = { time_series_split: "time-series test windows", predefined_split: "predefined test rows", shuffle_split: "shuffle-split test rows", stratified_shuffle_split: "stratified shuffle-split test rows", group_shuffle_split: "group-shuffle test rows" };
  return `Top-level metrics use predictions from the selected ${labels[method] || "evaluation method"}; fold summaries are separate arithmetic summaries of available fold scores.`;
}

export function renderAlgorithmErrorDetails(models, escapeHtml) {
  const failed = models.filter((model) => model.status === "error");
  if (!failed.length) return "";
  return `
    <section class="space-y-3 rounded-xl border border-rose-500/30 bg-rose-500/5 p-4" aria-labelledby="algorithm-errors-title">
      <h3 id="algorithm-errors-title" class="text-sm font-bold text-rose-200">Algorithm errors</h3>
      ${failed.map((model) => `
        <article class="rounded-lg border border-rose-500/20 bg-slate-950/70 p-3">
          <h4 class="text-sm font-semibold text-white">${escapeHtml(model.name)}</h4>
          <p class="mt-2 whitespace-pre-wrap break-words text-sm text-rose-200">${escapeHtml(model.error || "The algorithm failed without an exception message.")}</p>
        </article>
      `).join("")}
    </section>
  `;
}

const inspectionLabels = {
  naive_bayes: "View Probabilities", multinomial_nb: "View Probabilities",
  bernoulli_nb: "View Probabilities", complement_nb: "View Probabilities",
  categorical_nb: "View Probabilities", categorical_naive_bayes: "View Probabilities",
  logistic_regression: "View Coefficients", linear_regression: "View Equation",
  ridge_regression: "View Coefficients", lasso: "View Coefficients", elastic_net: "View Coefficients",
  bayesian_ridge: "View Coefficients", linear_svc: "View Coefficients", linear_svr: "View Coefficients",
  sgd_clf: "View Coefficients", sgd_reg: "View Coefficients", mlp_clf: "View Neural Network",
  mlp_reg: "View Neural Network", kmeans: "View Centroids", minibatch_kmeans: "View Centroids",
  agglomerative: "View Dendrogram", pca: "View Components", q_learning: "View Q-Table", sarsa: "View Q-Table",
};

export function inspectionActionFor(model, runId) {
  const id = model?.registryAlgorithmId || model?.algorithm || model?.algorithm_id || model?.algorithmId || "";
  if (!runId || model?.status !== "success") return null;
  let label = inspectionLabels[id] || "View Fitted Model";
  if (["decision_tree_clf", "decision_tree_id3", "decision_tree_reg", "categorical_id3"].includes(id)) label = "View Tree";
  else if (["random_forest_clf", "random_forest_reg", "extra_trees_clf", "extra_trees_reg"].includes(id)) label = "View Forest";
  else if (["bagging_clf", "bagging_reg", "adaboost_clf", "adaboost_reg", "gradient_boosting_clf", "gradient_boosting_reg"].includes(id)) label = "View Ensemble Trees";
  else if (["svm", "nu_svc", "svr", "nu_svr", "one_class_svm"].includes(id)) label = "View Support Vectors";
  else if (["agglomerative", "hdbscan"].includes(id)) label = "View Dendrogram";
  else if (["pca", "kernel_pca", "fast_ica", "truncated_svd", "nmf"].includes(id)) label = "View Components";
  const available = model.inspectionAvailable === true;
  return {
    id,
    label,
    available,
    reason: available ? "" : "Fitted artifact was not retained or has expired. Run this benchmark again to create a new inspection artifact.",
  };
}

export function matchPredictionRecords(models) {
  const candidates = models.filter((model) => model.status === "success" && Array.isArray(model.debug_predictions) && model.debug_predictions.length);
  const indexModel = (model) => {
    const byKey = new Map();
    let duplicate = false;
    for (const record of model.debug_predictions) {
      const key = `${record.fold}:${record.row_index}`;
      if (byKey.has(key)) duplicate = true;
      byKey.set(key, record);
    }
    return { model, byKey, duplicate };
  };
  let base = null;
  for (const model of candidates) {
    const indexed = indexModel(model);
    if (!indexed.duplicate) { base = indexed; break; }
  }
  const compatible = base ? [{ model: base.model, records: base.model.debug_predictions, byKey: base.byKey }] : [];
  if (base) for (const model of candidates) {
    if (model === base.model) continue;
    const indexed = indexModel(model);
    if (!indexed.duplicate && indexed.byKey.size === base.byKey.size && [...base.byKey].every(([key, record]) => indexed.byKey.has(key) && Object.is(indexed.byKey.get(key).actual, record.actual))) {
      compatible.push({ model, records: model.debug_predictions });
    }
  }
  return { base, compatible, excludedCount: candidates.length - compatible.length };
}

export function createSupervisedResultsRenderer(dependencies) {
  const {
    state, $, escapeHtml, metric, isValidConfusionMatrix, confusionMatrixFor,
    algorithmIdentifier, findModelByAlgorithmId, algorithmName, formatTime,
    detailMetric, formatMeanStd, showMessage, Chart,
  } = dependencies;
  let metricsChartInstance = null;
  let detailChartInstance = null;
  let residualChartInstance = null;
  let predictionComparisonModels = [];

  function normalizeModels(data) {
    const taskType = data.task || data.task_type || "classification";
    const raw = data.results || data.models || [];
    const models = raw.map((item, idx) => {
      const registryAlgorithmId = algorithmIdentifier(item, idx);
      const algorithmId = item.configuration_instance_id || registryAlgorithmId;
      const catalogName = algorithmName(registryAlgorithmId);
      const algoName = item.name && item.name !== registryAlgorithmId
        ? item.name
        : catalogName || item.name || `Model ${idx + 1}`;
      const status = item.status || "success";
      const metrics = item.metrics || {};
      const details = item.details && typeof item.details === "object" ? item.details : {};
      const cm = confusionMatrixFor(item);
      const labels = Array.isArray(item.details?.labels) ? item.details.labels : (Array.isArray(data.class_names) ? data.class_names : []);
      let actual = [];
      let predicted = [];
      if (Array.isArray(details.actual_vs_predicted)) {
        actual = details.actual_vs_predicted.map((p) => Number(p?.actual));
        predicted = details.actual_vs_predicted.map((p) => Number(p?.predicted));
      } else if (Array.isArray(details.actual) && Array.isArray(details.predicted)) {
        actual = details.actual.map(Number);
        predicted = details.predicted.map(Number);
      } else if (item.sample_predictions) {
        actual = item.sample_predictions.actual || [];
        predicted = item.sample_predictions.predicted || [];
      }
      return {
        rank: item.rank || idx + 1,
        algorithmId,
        registryAlgorithmId,
        configurationLabel: item.configuration_label || "",
        name: algoName,
        status,
        error: item.error || "",
        type: item.type || taskType,
        metrics,
        metrics_std: item.metrics_std && typeof item.metrics_std === "object" ? item.metrics_std : {},
        repeat_results: Array.isArray(item.repeat_results) ? item.repeat_results : [],
        successful_repeats: item.successful_repeats,
        failed_repeats: item.failed_repeats,
        requested_repeats: item.requested_repeats,
        confusion_matrix: cm,
        labels,
        per_class: Array.isArray(details.per_class) ? details.per_class : [],
        auc_unavailable_reason: details.auc_unavailable_reason || "",
        fold_results: Array.isArray(item.fold_results) ? item.fold_results : [],
        debug_predictions: Array.isArray(item.debug_predictions) ? item.debug_predictions : [],
        debug_folds: Array.isArray(data.fold_distribution) ? data.fold_distribution : [],
        inspectionAvailable: item.inspection_available === true,
        inspectionContexts: Array.isArray(item.inspection_contexts) ? item.inspection_contexts : [],
        training_time: item.training_time,
        prediction_time: item.prediction_time,
        actual: actual.slice(0, Math.min(actual.length, predicted.length)),
        predicted: predicted.slice(0, Math.min(actual.length, predicted.length))
      };
    });
    return { taskType, models };
  }

  function renderResults(data) {
    state.result = data;
    const { taskType, models } = normalizeModels(data);
    const isClf = taskType === "classification";
    const successful = models.filter((m) => m.status === "success");
    const evaluationLabels = { holdout: "Holdout", kfold: "K-Fold", stratified_kfold: "Stratified K-Fold", repeated_random_split: "Repeated Random Split", repeated_kfold: "Repeated K-Fold", group_kfold: "Group K-Fold", stratified_group_kfold: "Stratified Group K-Fold", time_series_split: "Time Series Split", leave_one_out: "Leave-One-Out", leave_p_out: "Leave-P-Out", predefined_split: "Predefined Split", external_test: "External Test" };
    const aucLabels = { pooled_oof: "Pooled OOF AUC (Orange Test & Score)", mean_valid_folds: "Mean valid fold AUC" };

    $("modeBadge").textContent = `Mode: ${isClf ? "Classification" : "Regression"}`;
    $("exportResults").disabled = successful.length === 0;
    $("generateReport").disabled = models.length === 0;

    if (successful.length) {
      const top = successful.find((model) => model.rank !== undefined);
      if (top) {
        const scoreTxt = isClf
          ? `${(Number(top.metrics.f1_score) * 100).toFixed(2)}% F1`
          : `R² ${detailMetric(top.metrics.r2)}`;
        $("winnerBadge").textContent = `Best Model: ${top.name} (${scoreTxt})`;
      } else {
        $("winnerBadge").textContent = "Best Model: R² unavailable for this split";
      }
    } else {
      $("winnerBadge").textContent = "Best Model: -";
    }

    const summary = $("resultsSummary");
    if (data.rows_used !== undefined && data.rows_used !== null) {
      const sampledDistribution = data.sampling?.strategy === "stratified"
        ? (data.sampling.class_distribution_after?.classes || []).map(({ label, count }) => `${label}: ${count}`).join(" · ")
        : "";
      summary.classList.remove("hidden");
      summary.innerHTML = `
        <span class="px-3 py-1 rounded-full text-xs font-semibold bg-sky-500/15 text-sky-300 border border-sky-500/30">${escapeHtml(taskType)} | Target: ${escapeHtml(data.target || "-")}</span>
        <span class="px-3 py-1 rounded-full text-xs font-semibold bg-slate-800 text-slate-200 border border-slate-700">${data.rows_used} rows used${data.original_rows !== undefined ? ` of ${data.original_rows}` : ""}</span>
        ${sampledDistribution ? `<span class="basis-full text-xs text-slate-400">Stratified sample class counts: ${escapeHtml(sampledDistribution)}${data.sampling.class_distribution_after?.truncated ? " · first 50 shown" : ""}</span>` : ""}
        <span class="px-3 py-1 rounded-full text-xs font-semibold bg-slate-800 text-slate-200 border border-slate-700">${evaluationLabels[data.evaluation_method] || "Holdout"}${data.n_splits ? ` · ${data.n_splits} folds` : ""}${data.repeats ? ` · ${data.repeats} repeats` : ""}${data.training_size ? ` · ${data.training_size}% train` : ""} · seed ${data.random_state} · ${data.evaluated_samples ?? data.test_rows} evaluated</span>
        ${isClf ? `<span class="px-3 py-1 rounded-full text-xs font-semibold bg-slate-800 text-slate-200 border border-slate-700">AUC: ${escapeHtml(aucLabels[data.auc_aggregation] || aucLabels.pooled_oof)}</span>` : ""}
        <span class="px-3 py-1 rounded-full text-xs font-semibold bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">Ranked by ${escapeHtml(data.ranking_metric || (isClf ? "F1-Score" : "R²"))}</span>
      `;
    } else {
      summary.classList.add("hidden");
    }

    renderComparisonTable(isClf, models);
    renderPredictionComparison(models, isClf);
    const errors = $("algorithmErrors");
    if (errors) {
      errors.innerHTML = renderAlgorithmErrorDetails(models, escapeHtml);
      errors.classList.toggle("hidden", !models.some((model) => model.status === "error"));
    }
    renderMetricsBarChart(isClf, successful);
    populateDetailSelect(models);
    renderAlgorithmDetail();
    if (Array.isArray(data.warnings) && data.warnings.length) showMessage(data.warnings.join(" "), "warn");
  }

  function renderPredictionComparison(models, isClassification) {
    const candidates = models.filter((model) => model.status === "success" && model.debug_predictions.length);
    let section = $("predictionComparisonArea");
    if (candidates.length < 2) {
      section?.classList.add("hidden");
      return;
    }
    const comparisonArea = $("comparisonArea");
    if (!section) {
      section = document.createElement("section");
      section.id = "predictionComparisonArea";
      section.className = "mt-5 rounded-xl border border-slate-800 bg-slate-950/30 p-4";
      comparisonArea.insertAdjacentElement("afterend", section);
    }
    section.replaceChildren();
    const matched = matchPredictionRecords(candidates.map(({ algorithmId, name, status, debug_predictions }) => ({ algorithmId, name, status, debug_predictions })));
    const { base, compatible } = matched;
    if (!base) {
      section.classList.remove("hidden");
      section.textContent = "Prediction comparison is unavailable: retained predictions contain duplicate fold and row identities.";
      return;
    }
    if (compatible.length < 2) {
      section.classList.remove("hidden");
      section.textContent = `Prediction comparison unavailable: fewer than two algorithms share the same evaluation rows and actual targets. ${matched.excludedCount} algorithm(s) excluded for incompatible or incomplete row identities.`;
      return;
    }
    section.classList.remove("hidden");
    const title = document.createElement("h3"); title.className = "text-sm font-bold text-white"; title.textContent = "Matched row prediction comparison";
    const note = document.createElement("p"); note.className = "mt-1 text-xs text-slate-400";
    note.textContent = `${compatible.length} algorithms share ${base.byKey.size.toLocaleString()} identical fold/row/actual records. ${matched.excludedCount} incompatible algorithm(s) excluded. Choose up to 8 models; all interactions and exports are local. These are retained benchmark predictions, not new inference.`;
    const controls = document.createElement("div"); controls.className = "my-3 flex flex-wrap gap-2 text-xs";
    const host = document.createElement("div");
    section.append(title, note, controls, host);
    const defaultModels = compatible.slice(0, Math.min(4, compatible.length));
    predictionComparisonModels = new Set(defaultModels.map((item) => item.model.algorithmId));
    const renderTable = () => {
      const selected = compatible.filter((item) => predictionComparisonModels.has(item.model.algorithmId)).slice(0, 8);
      const firstRecord = base.byKey.values().next().value;
      const labelType = typeof firstRecord.actual === "number" ? "numeric" : "categorical";
      const recordsByAlgorithm = new Map(selected.map((item) => [item.model.algorithmId, new Map(item.records.map((record) => [`${record.fold}:${record.row_index}`, record]))]));
      const probabilityKeys = [...new Set(selected.flatMap((item) => Object.keys(recordsByAlgorithm.get(item.model.algorithmId)?.values().next().value?.probabilities || {})))];
      const showProbabilities = isClassification && probabilityKeys.length <= 10;
      const columns = [
        { key: "row", label: "Source row", type: "numeric", role: "meta" },
        { key: "fold", label: "Fold", type: "numeric", role: "meta" },
        { key: "actual", label: "Actual", type: labelType, role: "target" },
      ];
      const valueSources = new Map();
      for (const item of selected) {
        const id = item.model.algorithmId;
        const predictionKey = `prediction:${selected.indexOf(item)}`;
        columns.push({ key: predictionKey, label: `${item.model.name} · Prediction`, type: labelType, role: "predicted" });
        valueSources.set(predictionKey, { item, kind: "prediction" });
        const modelProbabilityKeys = Object.keys(recordsByAlgorithm.get(item.model.algorithmId)?.values().next().value?.probabilities || {});
        if (showProbabilities) for (const label of modelProbabilityKeys) {
          const probabilityKey = `probability:${selected.indexOf(item)}:${modelProbabilityKeys.indexOf(label)}`;
          columns.push({ key: probabilityKey, label: `${item.model.name} · P(${label})`, type: "probability", role: "probability" });
          valueSources.set(probabilityKey, { item, kind: "probability", label });
        }
        if (!isClassification) {
          const residualKey = `residual:${selected.indexOf(item)}`;
          columns.push({ key: residualKey, label: `${item.model.name} · Residual`, type: "numeric", role: "derived" });
          valueSources.set(residualKey, { item, kind: "residual" });
        }
      }
      columns.push({ key: "agreement", label: "Models agree", type: "boolean", role: "derived" });
      const rows = [...base.byKey.keys()];
      const getValue = (key, column) => {
        const [fold, rowIndex] = key.split(":");
        const record = base.byKey.get(key);
        if (column.key === "row") return Number(rowIndex);
        if (column.key === "fold") return Number(fold);
        if (column.key === "actual") return record.actual;
        if (column.key === "agreement") return selected.length > 1 && selected.every((item) => Object.is(recordsByAlgorithm.get(item.model.algorithmId)?.get(key)?.predicted, recordsByAlgorithm.get(selected[0].model.algorithmId)?.get(key)?.predicted));
        const source = valueSources.get(column.key);
        const prediction = source ? recordsByAlgorithm.get(source.item.model.algorithmId)?.get(key) : null;
        if (!prediction) return null;
        if (source.kind === "prediction") return prediction.predicted;
        if (source.kind === "probability") return prediction.probabilities?.[source.label] ?? null;
        if (source.kind === "residual") return typeof prediction.actual === "number" && typeof prediction.predicted === "number" ? prediction.actual - prediction.predicted : null;
        return null;
      };
      mountDataTable(host, {
        columns, rows, visualize: true, caption: showProbabilities ? "Probability values retain the estimator class labels from each original model result." : isClassification ? "Class probability columns are omitted because the retained class count exceeds the bounded display limit of 10." : "Regression residual = actual − predicted.",
        getValue, getRowId: (key) => key, getRowLabel: (key) => key.split(":").reverse().join(" / "),
      });
    };
    for (const item of compatible) {
      const label = document.createElement("label"); label.className = "inline-flex items-center gap-1 rounded border border-slate-700 px-2 py-1";
      const checkbox = document.createElement("input"); checkbox.type = "checkbox"; checkbox.checked = predictionComparisonModels.has(item.model.algorithmId); checkbox.setAttribute("aria-label", `Compare ${item.model.name}`);
      checkbox.addEventListener("change", () => {
        if (checkbox.checked && predictionComparisonModels.size >= 8) { checkbox.checked = false; return; }
        if (!checkbox.checked && predictionComparisonModels.size <= 2) { checkbox.checked = true; return; }
        if (checkbox.checked) predictionComparisonModels.add(item.model.algorithmId); else predictionComparisonModels.delete(item.model.algorithmId);
        renderTable();
      });
      label.append(checkbox, document.createTextNode(item.model.name)); controls.append(label);
    }
    renderTable();
  }

  function treeVisualizationAction(model) {
    const action = inspectionActionFor(model, state.result?.run_id);
    if (!action) return "—";
    if (!action.available) {
      return `<span class="inline-flex flex-col gap-1"><button type="button" disabled aria-describedby="inspection-unavailable-${escapeHtml(action.id)}" title="${escapeHtml(action.reason)}" class="cursor-not-allowed rounded-lg border border-slate-700 px-2.5 py-1.5 text-xs font-semibold text-slate-500">${action.label}</button><span id="inspection-unavailable-${escapeHtml(action.id)}" class="max-w-48 text-[10px] text-slate-500">Artifact unavailable or expired</span></span>`;
    }
    return `<button type="button" data-tree-visualization="${escapeHtml(action.id)}" data-configuration-instance-id="${escapeHtml(model.algorithmId)}" class="rounded-lg border border-sky-500/30 bg-sky-500/10 px-2.5 py-1.5 text-xs font-semibold text-sky-300 hover:bg-sky-500/20">${action.label}</button>`;
  }

  function renderComparisonTable(isClf, models) {
    const container = $("comparisonArea");
    if (!models.length) {
      container.innerHTML = `<div class="p-6 text-center text-sm text-slate-400">No models to display.</div>`;
      return;
    }

    if (isClf) {
      const repeated = models.some((model) => model.repeat_results.length > 0);
      $("rankingNote").textContent = `${repeated ? "Ranked by mean F1-Score across successful repeats (tie-breaker: mean Accuracy)." : "Ranked by F1-Score (tie-breaker: Accuracy)."} ${evaluationAggregationLabel(state.result)}`;
      container.innerHTML = `
        <table class="w-full min-w-[900px] text-left border-collapse text-sm">
          <thead class="bg-slate-950/80 text-slate-300 text-xs uppercase tracking-wider border-b border-slate-800">
            <tr>
              <th class="py-3 px-4">Rank</th>
              <th class="py-3 px-4">Algorithm</th>
              <th class="py-3 px-4 text-right tabular-nums">Accuracy${repeated ? " (mean ± SD)" : ""}</th>
              <th class="py-3 px-4 text-right tabular-nums">Precision${repeated ? " (mean ± SD)" : ""}</th>
              <th class="py-3 px-4 text-right tabular-nums">Recall${repeated ? " (mean ± SD)" : ""}</th>
              <th class="py-3 px-4 text-right tabular-nums">F1-Score${repeated ? " (mean ± SD)" : ""}</th>
              <th class="py-3 px-4 text-right tabular-nums">AUC${repeated ? " (mean ± SD)" : ""}</th>
              <th class="py-3 px-4 text-right tabular-nums">MCC${repeated ? " (mean ± SD)" : ""}</th>
              <th class="py-3 px-4 text-right tabular-nums whitespace-nowrap">Train</th><th class="py-3 px-4 text-right tabular-nums whitespace-nowrap">Predict</th>
              <th class="py-3 px-4">Status</th>
              <th class="py-3 px-4">Visualization</th>
            </tr>
          </thead>
          <tbody class="divide-y divide-slate-800/80">
            ${models.map((m, idx) => m.status === "success" ? `
              <tr class="${m.rank === 1 ? "bg-emerald-500/10" : "hover:bg-slate-800/40"} transition">
                <td class="py-3 px-4 font-mono text-xs text-slate-400">${m.rank == null ? "—" : `#${m.rank}`}</td>
                <td class="py-3 px-4 max-w-64 whitespace-normal break-words font-semibold text-white">${escapeHtml(m.name)} ${m.rank === 1 ? '<span class="ml-1.5 px-1.5 py-0.5 rounded text-[10px] font-bold bg-amber-500/20 text-amber-300">TOP</span>' : ""}</td>
                <td class="py-3 px-4 text-right tabular-nums font-mono text-sky-300">${m.metrics.accuracy == null ? "N/A" : formatMeanStd(m.metrics.accuracy, m.metrics_std.accuracy, true, 2)}</td>
                <td class="py-3 px-4 text-right tabular-nums font-mono text-slate-200">${m.metrics.precision == null ? "N/A" : formatMeanStd(m.metrics.precision, m.metrics_std.precision, true, 2)}</td>
                <td class="py-3 px-4 text-right tabular-nums font-mono text-slate-200">${m.metrics.recall == null ? "N/A" : formatMeanStd(m.metrics.recall, m.metrics_std.recall, true, 2)}</td>
                <td class="py-3 px-4 text-right tabular-nums font-mono font-bold text-emerald-300">${m.metrics.f1_score == null ? "N/A" : formatMeanStd(m.metrics.f1_score, m.metrics_std.f1_score, true, 2)}</td>
                <td class="py-3 px-4 text-right tabular-nums font-mono text-slate-200">${m.metrics.auc == null ? "N/A" : formatMeanStd(m.metrics.auc, m.metrics_std.auc, true, 2)}</td>
                <td class="py-3 px-4 text-right tabular-nums font-mono text-slate-200">${m.metrics.mcc == null ? "N/A" : formatMeanStd(m.metrics.mcc, m.metrics_std.mcc, false, 3)}</td>
                <td class="py-3 px-4 text-right tabular-nums font-mono text-xs whitespace-nowrap">${formatTime(m.training_time)}</td><td class="py-3 px-4 text-right tabular-nums font-mono text-xs whitespace-nowrap">${formatTime(m.prediction_time)}</td>
                <td class="py-3 px-4 text-xs font-semibold ${m.failed_repeats ? "text-amber-300" : "text-emerald-300"}">${m.repeat_results.length ? `${m.successful_repeats}/${m.requested_repeats} repeats succeeded${m.failed_repeats ? ` · ${m.failed_repeats} failed` : ""}` : "Complete"}</td>
                <td class="py-3 px-4">${treeVisualizationAction(m)}</td>
              </tr>
            ` : `
              <tr class="hover:bg-slate-800/40 transition">
                <td class="py-3 px-4 font-mono text-xs text-slate-500">-</td>
                <td class="py-3 px-4 font-semibold text-white">${escapeHtml(m.name)}</td>
                <td colspan="6" class="py-3 px-4 text-xs text-slate-500">—</td>
                <td class="py-3 px-4 text-xs text-rose-300">${escapeHtml(m.error)}</td>
                <td class="py-3 px-4">—</td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      `;
    } else {
      const repeated = models.some((model) => model.repeat_results.length > 0);
      $("rankingNote").textContent = `${repeated ? "Ranked by mean R² across successful repeats (tie-breaker: lower mean RMSE)." : "Ranked by R² Score (higher is better; tie-breaker: lower RMSE)."} ${evaluationAggregationLabel(state.result)}`;
      container.innerHTML = `
        <table class="w-full min-w-[900px] text-left border-collapse text-sm">
          <thead class="bg-slate-950/80 text-slate-300 text-xs uppercase tracking-wider border-b border-slate-800">
            <tr>
              <th class="py-3 px-4">Rank</th>
              <th class="py-3 px-4">Algorithm</th>
              <th class="py-3 px-4 text-right tabular-nums">R² Score${repeated ? " (mean ± SD)" : ""}</th>
              <th class="py-3 px-4 text-right tabular-nums">RMSE${repeated ? " (mean ± SD)" : ""}</th>
              <th class="py-3 px-4 text-right tabular-nums">MAE${repeated ? " (mean ± SD)" : ""}</th>
              <th class="py-3 px-4 text-right tabular-nums">MSE${repeated ? " (mean ± SD)" : ""}</th>
              <th class="py-3 px-4 text-right tabular-nums">MAPE (%)${repeated ? " (mean ± SD)" : ""}</th>
              <th class="py-3 px-4 text-right tabular-nums whitespace-nowrap">Train</th><th class="py-3 px-4 text-right tabular-nums whitespace-nowrap">Predict</th>
              <th class="py-3 px-4">Status</th>
              <th class="py-3 px-4">Visualization</th>
            </tr>
          </thead>
          <tbody class="divide-y divide-slate-800/80">
            ${models.map((m, idx) => m.status === "success" ? `
              <tr class="${m.rank === 1 ? "bg-emerald-500/10" : "hover:bg-slate-800/40"} transition">
                <td class="py-3 px-4 font-mono text-xs text-slate-400">${m.rank == null ? "—" : `#${m.rank}`}</td>
                <td class="py-3 px-4 max-w-64 whitespace-normal break-words font-semibold text-white">${escapeHtml(m.name)} ${m.rank === 1 ? '<span class="ml-1.5 px-1.5 py-0.5 rounded text-[10px] font-bold bg-amber-500/20 text-amber-300">TOP</span>' : ""}</td>
                <td class="py-3 px-4 text-right tabular-nums font-mono font-bold text-purple-300">${m.metrics.r2 == null ? "N/A" : formatMeanStd(m.metrics.r2, m.metrics_std.r2, false, 3)}</td>
                <td class="py-3 px-4 text-right tabular-nums font-mono text-slate-200">${m.metrics.rmse == null ? "N/A" : formatMeanStd(m.metrics.rmse, m.metrics_std.rmse, false, 3)}</td>
                <td class="py-3 px-4 text-right tabular-nums font-mono text-slate-200">${m.metrics.mae == null ? "N/A" : formatMeanStd(m.metrics.mae, m.metrics_std.mae, false, 3)}</td>
                <td class="py-3 px-4 text-right tabular-nums font-mono text-slate-300">${m.metrics.mse == null ? "N/A" : formatMeanStd(m.metrics.mse, m.metrics_std.mse, false, 3)}</td>
                <td class="py-3 px-4 text-right tabular-nums font-mono text-slate-300">${m.metrics.mape == null ? "N/A" : formatPercentPointsMeanStd(m.metrics.mape, m.metrics_std.mape)}</td>
                <td class="py-3 px-4 text-right tabular-nums font-mono text-xs whitespace-nowrap">${formatTime(m.training_time)}</td><td class="py-3 px-4 text-right tabular-nums font-mono text-xs whitespace-nowrap">${formatTime(m.prediction_time)}</td>
                <td class="py-3 px-4 text-xs font-semibold ${m.failed_repeats ? "text-amber-300" : "text-emerald-300"}">${m.repeat_results.length ? `${m.successful_repeats}/${m.requested_repeats} repeats succeeded${m.failed_repeats ? ` · ${m.failed_repeats} failed` : ""}` : "Complete"}</td>
                <td class="py-3 px-4">${treeVisualizationAction(m)}</td>
              </tr>
            ` : `
              <tr class="hover:bg-slate-800/40 transition">
                <td class="py-3 px-4 font-mono text-xs text-slate-500">-</td>
                <td class="py-3 px-4 font-semibold text-white">${escapeHtml(m.name)}</td>
                <td colspan="5" class="py-3 px-4 text-xs text-slate-500">—</td>
                <td class="py-3 px-4 text-xs text-rose-300">${escapeHtml(m.error)}</td>
                <td class="py-3 px-4">—</td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      `;
    }
  }

  function renderMetricsBarChart(isClf, models) {
    const ctx = $("metricsBarChart").getContext("2d");
    if (metricsChartInstance) {
      metricsChartInstance.destroy();
      metricsChartInstance = null;
    }
    if (!models.length) return;

    const labels = models.map((m) => m.name);

    if (isClf) {
      $("barChartTitle").textContent = "Accuracy & F1-Score Comparison";
      $("barChartSubtitle").textContent = "Percentage comparison across all executed classification models.";
      metricsChartInstance = new Chart(ctx, {
        type: "bar",
        data: {
          labels,
          datasets: [
            {
              label: "Accuracy (%)",
              data: models.map((m) => Number((Number(m.metrics.accuracy) * 100).toFixed(2))),
              backgroundColor: "rgba(56, 189, 248, 0.82)",
              borderRadius: 6
            },
            {
              label: "F1-Score (%)",
              data: models.map((m) => Number((Number(m.metrics.f1_score) * 100).toFixed(2))),
              backgroundColor: "rgba(52, 211, 153, 0.82)",
              borderRadius: 6
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { labels: { color: "#cbd5e1" } } },
          scales: {
            x: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(51,65,85,0.4)" } },
            y: { min: 0, max: 100, ticks: { color: "#94a3b8" }, grid: { color: "rgba(51,65,85,0.4)" } }
          }
        }
      });
    } else {
      $("barChartTitle").textContent = "R² Score Comparison";
      $("barChartSubtitle").textContent = "Coefficient of determination (R²) across regression models.";
      metricsChartInstance = new Chart(ctx, {
        type: "bar",
        data: {
          labels,
          datasets: [
            {
              label: "R² Score",
              data: models.map((m) => m.metrics.r2 != null && Number.isFinite(Number(m.metrics.r2)) ? Number(Number(m.metrics.r2).toFixed(4)) : null),
              backgroundColor: "rgba(192, 132, 252, 0.85)",
              borderRadius: 6
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { labels: { color: "#cbd5e1" } } },
          scales: {
            x: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(51,65,85,0.4)" } },
            y: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(51,65,85,0.4)" } }
          }
        }
      });
    }
  }

  let cachedModels = [];

  function renderPerClassMetrics(rows, labels = []) {
    if (!Array.isArray(rows) || !rows.length) return "";
    return `<div class="overflow-x-auto mt-4"><table class="w-full text-left border-collapse text-sm"><thead class="bg-slate-950/80 text-slate-300 text-xs uppercase tracking-wider border-b border-slate-800"><tr><th class="py-3 px-4">Class</th><th class="py-3 px-4">Precision</th><th class="py-3 px-4">Recall</th><th class="py-3 px-4">F1</th><th class="py-3 px-4">Support</th></tr></thead><tbody class="divide-y divide-slate-800/80">${rows.map((row, i) => { const label = labels[i] ?? `Class ${i}`; const support = row?.support === null || row?.support === undefined || row?.support === "" || !Number.isFinite(Number(row.support)) ? "—" : Number(row.support).toLocaleString(); return `<tr><td class="py-3 px-4 max-w-40 truncate" title="${escapeHtml(label)}">${escapeHtml(label)}</td><td class="py-3 px-4">${detailMetric(row?.precision)}</td><td class="py-3 px-4">${detailMetric(row?.recall)}</td><td class="py-3 px-4">${detailMetric(row?.f1_score)}</td><td class="py-3 px-4">${support}</td></tr>`; }).join("")}</tbody></table></div>`;
  }

  function populateDetailSelect(models) {
    cachedModels = models;
    const sel = $("detailAlgoSelect");
    sel.innerHTML = "";
    if (!models.length) {
      sel.innerHTML = `<option value="">No models</option>`;
      return;
    }
    models.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.algorithmId;
      opt.textContent = `${m.name} · ${m.registryAlgorithmId}`;
      sel.appendChild(opt);
    });
    const firstModel = models.find((model) => model.status === "error") || models[0];
    sel.value = firstModel.algorithmId;
  }

  function renderAlgorithmDetail() {
    const body = $("detailPanelBody");
    if (detailChartInstance) {
      detailChartInstance.destroy();
      detailChartInstance = null;
    }
    if (residualChartInstance) {
      residualChartInstance.destroy();
      residualChartInstance = null;
    }

    const model = findModelByAlgorithmId(cachedModels, $("detailAlgoSelect").value);
    if (!model) {
      $("detailTitle").textContent = "Algorithm Detail Inspector";
      $("detailSubtitle").textContent = "Select a model to inspect its status and details.";
      body.innerHTML = `<div class="text-center text-sm text-slate-400">No model selected.</div>`;
      return;
    }

    const metrics = model.metrics && typeof model.metrics === "object" ? model.metrics : {};
    const metricEntries = model.type === "classification"
      ? [["Accuracy", metrics.accuracy], ["Precision", metrics.precision], ["Recall", metrics.recall], ["F1", metrics.f1_score], ["AUC", metrics.auc], ["MCC", metrics.mcc]]
      : [["R²", metrics.r2], ["RMSE", metrics.rmse], ["MAE", metrics.mae], ["MSE", metrics.mse], ["MAPE (%)", metrics.mape]];
    const aucFoldHtml = model.type === "classification" && metrics.auc_valid_folds !== undefined
      ? `<span class="px-2.5 py-1 rounded-full text-xs bg-slate-800 text-slate-200 border border-slate-700">AUC valid folds: ${escapeHtml(metrics.auc_valid_folds)} / ${escapeHtml(metrics.auc_total_folds ?? "—")}</span>`
      : model.type === "classification" && metrics.auc_valid_repeats !== undefined
        ? `<span class="px-2.5 py-1 rounded-full text-xs bg-slate-800 text-slate-200 border border-slate-700">AUC valid repeats: ${escapeHtml(metrics.auc_valid_repeats)} / ${escapeHtml(metrics.auc_total_repeats ?? "—")}</span>`
        : "";
    const summaryHtml = `<div class="mb-4 flex flex-wrap items-center gap-2"><span class="px-2.5 py-1 rounded-full text-xs font-semibold ${model.status === "error" ? "bg-rose-500/15 text-rose-300 border border-rose-500/30" : "bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"}">Status: ${escapeHtml(model.status)}</span>${model.repeat_results.length ? `<span class="px-2.5 py-1 rounded-full text-xs bg-slate-800 text-slate-200 border border-slate-700">Repeats: ${escapeHtml(model.successful_repeats ?? 0)} succeeded · ${escapeHtml(model.failed_repeats ?? 0)} failed</span>` : ""}${metricEntries.map(([label, value]) => { const key = {"Accuracy":"accuracy","Precision":"precision","Recall":"recall","F1":"f1_score","AUC":"auc","MCC":"mcc","R²":"r2","RMSE":"rmse","MAE":"mae","MSE":"mse","MAPE (%)":"mape"}[label]; const formatted = label === "MAPE (%)" ? value == null ? "N/A" : formatPercentPointsMeanStd(value, model.repeat_results.length ? model.metrics_std?.[key] : null) : model.repeat_results.length ? value == null ? "N/A" : formatMeanStd(value, model.metrics_std?.[key], ["Accuracy", "Precision", "Recall", "F1", "AUC"].includes(label), label === "MCC" ? 3 : 2) : value == null ? (label === "AUC" && model.auc_unavailable_reason ? (/undefined/i.test(model.auc_unavailable_reason) ? "Undefined" : "N/A") : "N/A") : detailMetric(value); return `<span class="px-2.5 py-1 rounded-full text-xs bg-slate-800 text-slate-200 border border-slate-700">${escapeHtml(label)}: ${formatted}</span>`; }).join("")}${aucFoldHtml}</div><p class="mb-3 text-xs text-slate-400">${escapeHtml(evaluationAggregationLabel(state.result))}</p>`;
    const errorHtml = model.status === "error" ? `${summaryHtml}<div class="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-200">${escapeHtml(model.error || "This model failed and did not produce prediction details.")}</div>${renderRepeatResults(model.repeat_results, model.type === "classification")}` : null;

    if (model.type === "classification") {
      const cm = Array.isArray(model.confusion_matrix) ? model.confusion_matrix : [];
      const perClass = Array.isArray(model.per_class) ? model.per_class : [];
      $("detailTitle").textContent = `Confusion Matrix — ${model.name}`;
      $("detailSubtitle").textContent = model.status === "error" ? "This classification model did not complete." : model.repeat_results.length ? "Mean ± standard deviation is shown above. This matrix sums hard prediction counts across successful repeats; inspect Individual Repeat Results for each split." : "Hard prediction counts: rows = actual classes, columns = predicted classes. Probabilities are used for AUC only.";
      if (errorHtml) { body.innerHTML = errorHtml; return; }
      if (!isValidConfusionMatrix(cm)) {
        const perClassHtml = renderPerClassMetrics(perClass, model.labels);
        body.innerHTML = `${summaryHtml}<div class="text-center text-sm text-slate-400">Confusion matrix data is unavailable or invalid for this model.</div>${perClassHtml}`;
        return;
      }
      const size = cm.length;
      const labels = Array.from({ length: size }, (_, i) => model.labels[i] === null || model.labels[i] === undefined || model.labels[i] === "" ? `Class ${i}` : String(model.labels[i]));

      const matrixRows = cm.map((row, r) => `<tr><th scope="row" class="py-3 px-4 text-left font-semibold text-white bg-slate-950/80">${escapeHtml(labels[r])}</th>${row.map((value, c) => `<td class="py-3 px-4 text-center font-mono text-lg font-bold ${r === c ? "bg-emerald-500/15 text-emerald-300" : "text-slate-200"}">${String(value)}</td>`).join("")}</tr>`).join("");
      body.innerHTML = `${summaryHtml}${metrics.auc == null && model.auc_unavailable_reason ? `<p class="text-xs text-amber-300 mb-3">AUC unavailable: ${escapeHtml(model.auc_unavailable_reason)}</p>` : ""}
        <div class="overflow-x-auto rounded-xl border border-slate-800"><table class="min-w-max w-full border-collapse text-sm"><thead class="bg-slate-950/80 text-slate-300 text-xs uppercase tracking-wider"><tr><th class="py-3 px-4 text-left">Actual ↓ / Predicted →</th>${labels.map((label) => `<th class="py-3 px-4 text-center">${escapeHtml(label)}</th>`).join("")}</tr></thead><tbody class="divide-y divide-slate-800/80">${matrixRows}</tbody></table></div>
        ${renderPerClassMetrics(perClass, labels)}
        ${renderFoldResults(model.fold_results, true)}
        ${renderRepeatResults(model.repeat_results, true)}
        ${renderDebugDetails(model)}
      `;
      mountDebugPredictionTable(body, model);
    } else {
      $("detailTitle").textContent = `Actual vs Predicted — ${model.name}`;
      $("detailSubtitle").textContent = model.repeat_results.length ? "Sample predictions across successful repeats; repeated random split may evaluate a row more than once." : "Sample test predictions compared against ground truth.";
      if (errorHtml) { body.innerHTML = errorHtml; return; }
      if (!model.actual.length || !model.predicted.length) {
        body.innerHTML = `${summaryHtml}<div class="text-center text-sm text-slate-400">Prediction details are unavailable for this model.</div>`;
        return;
      }
      const actual = model.actual.slice(0, 15);
      const predicted = model.predicted.slice(0, 15);
      body.innerHTML = `${summaryHtml}<div class="overflow-x-auto"><table class="w-full text-left border-collapse text-sm"><thead class="bg-slate-950/80 text-slate-300 text-xs uppercase tracking-wider border-b border-slate-800"><tr><th class="py-3 px-4">Sample</th><th class="py-3 px-4">Actual</th><th class="py-3 px-4">Predicted</th><th class="py-3 px-4">Error (A − P)</th></tr></thead><tbody class="divide-y divide-slate-800/80">${actual.map((value, i) => `<tr><td class="py-3 px-4 font-mono">${i + 1}</td><td class="py-3 px-4">${metric(value)}</td><td class="py-3 px-4">${metric(predicted[i])}</td><td class="py-3 px-4">${metric(value - predicted[i])}</td></tr>`).join("")}</tbody></table></div><div class="grid gap-4 lg:grid-cols-2 mt-4"><div class="relative h-[270px] w-full"><h3 class="text-sm font-semibold text-white">Actual vs Predicted</h3><canvas id="actualPredCanvas"></canvas></div><div class="relative h-[270px] w-full"><h3 class="text-sm font-semibold text-white">Residuals vs Predicted</h3><canvas id="residualCanvas"></canvas></div></div>${renderDebugDetails(model)}`;
      mountDebugPredictionTable(body, model);
      body.insertAdjacentHTML("beforeend", renderFoldResults(model.fold_results, false));
      body.insertAdjacentHTML("beforeend", renderRepeatResults(model.repeat_results, false));
      const chartPoints = model.actual.slice(0, 500).map((value, index) => ({ x: value, y: model.predicted[index] }));
      const residualPoints = model.actual.slice(0, 500).map((value, index) => ({ x: model.predicted[index], y: value - model.predicted[index] }));
      const comparisonValues = chartPoints.flatMap((point) => [point.x, point.y]);
      const comparisonMin = Math.min(...comparisonValues);
      const comparisonMax = Math.max(...comparisonValues);
      const predictedValues = residualPoints.map((point) => point.x);
      const predictedMin = Math.min(...predictedValues);
      const predictedMax = Math.max(...predictedValues);
      detailChartInstance = new Chart($("actualPredCanvas").getContext("2d"), {
        type: "scatter",
        data: {
          datasets: [
            { label: "Prediction", data: chartPoints, backgroundColor: "rgba(56, 189, 248, 0.75)" },
            { label: "Perfect prediction", data: [{ x: comparisonMin, y: comparisonMin }, { x: comparisonMax, y: comparisonMax }], showLine: true, pointRadius: 0, borderColor: "#94a3b8", borderDash: [5, 5] }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { labels: { color: "#cbd5e1" } } },
          scales: {
            x: { type: "linear", title: { display: true, text: "Actual", color: "#cbd5e1" }, ticks: { color: "#94a3b8" }, grid: { color: "rgba(51,65,85,0.4)" } },
            y: { type: "linear", title: { display: true, text: "Predicted", color: "#cbd5e1" }, ticks: { color: "#94a3b8" }, grid: { color: "rgba(51,65,85,0.4)" } }
          }
        }
      });
      residualChartInstance = new Chart($("residualCanvas").getContext("2d"), {
        type: "scatter",
        data: { datasets: [
          { label: "Residual", data: residualPoints, backgroundColor: "rgba(251, 146, 60, 0.75)" },
          { label: "Zero residual", data: [{ x: predictedMin, y: 0 }, { x: predictedMax, y: 0 }], showLine: true, pointRadius: 0, borderColor: "#94a3b8", borderDash: [5, 5] }
        ] },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { labels: { color: "#cbd5e1" } } },
          scales: {
            x: { type: "linear", title: { display: true, text: "Predicted", color: "#cbd5e1" }, ticks: { color: "#94a3b8" }, grid: { color: "rgba(51,65,85,0.4)" } },
            y: { type: "linear", title: { display: true, text: "Residual (actual − predicted)", color: "#cbd5e1" }, ticks: { color: "#94a3b8" }, grid: { color: "rgba(51,65,85,0.4)" } }
          }
        }
      });
    }
  }


  function renderFoldResults(folds, isClassification) {
    if (!Array.isArray(folds) || folds.length < 2) return "";
    const headers = isClassification
      ? ["Accuracy", "Precision", "Recall", "F1", "AUC", "MCC"]
      : ["R²", "MAE", "MSE", "RMSE", "MAPE (%)"];
    const keys = isClassification
      ? ["accuracy", "precision", "recall", "f1_score", "auc", "mcc"]
      : ["r2", "mae", "mse", "rmse", "mape"];
    const summaries = keys.map((key) => {
      const values = folds.map((fold) => fold.metrics?.[key])
        .filter((value) => value !== null && value !== undefined && Number.isFinite(Number(value)))
        .map(Number);
      if (!values.length) return { mean: null, deviation: null };
      const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
      const deviation = Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length);
      return { mean, deviation };
    });
    const formatted = (key, value, unavailableReason = "") => {
      if (value == null) return key === "auc" && /undefined/i.test(unavailableReason) ? "Undefined" : "N/A";
      const percent = isClassification && key !== "mcc";
      const percentPoints = !isClassification && key === "mape";
      const digits = percent ? 2 : percentPoints ? 2 : 3;
      return `${(Number(value) * (percent ? 100 : 1)).toFixed(digits)}${percent || percentPoints ? "%" : ""}`;
    };
    const meanCells = keys.map((key, index) => {
      const reason = folds.some((fold) => /undefined/i.test(fold.metrics?.auc_unavailable_reason || "")) ? "undefined" : "";
      return `<td class="py-2 px-3 text-right tabular-nums font-mono">${formatted(key, summaries[index].mean, reason)}</td>`;
    }).join("");
    const deviationCells = keys.map((key, index) => `<td class="py-2 px-3 text-right tabular-nums font-mono">${formatted(key, summaries[index].deviation)}</td>`).join("");
    const foldRows = folds.map((fold) => `<tr><th scope="row" class="sticky left-0 z-10 whitespace-nowrap bg-slate-950 px-3 py-2 text-left tabular-nums">Fold ${escapeHtml(fold.fold)}</th><td class="whitespace-nowrap px-3 py-2 text-right tabular-nums">${fold.metrics?.evaluated_samples ?? "—"}</td>${keys.map((key) => `<td class="px-3 py-2 text-right tabular-nums font-mono">${formatted(key, fold.metrics?.[key], fold.metrics?.auc_unavailable_reason)}</td>`).join("")}</tr>`).join("");
    return `<section class="mt-5"><h3 class="mb-2 text-sm font-bold text-white">Individual Fold Results</h3><p class="mb-2 text-xs text-slate-400">Fold rows show each fold metric. Mean and population standard deviation below are computed separately across finite fold values; undefined or unavailable folds are omitted for that metric.</p><div class="max-w-full overflow-x-auto rounded-xl border border-slate-800"><table class="w-full min-w-[760px] border-collapse text-xs"><thead class="sticky top-0 z-20 bg-slate-950/95 text-slate-300"><tr><th scope="col" class="sticky left-0 z-30 whitespace-nowrap bg-slate-950 px-3 py-2 text-left">Fold</th><th scope="col" class="whitespace-nowrap px-3 py-2 text-right">Evaluated rows</th>${headers.map((header) => `<th scope="col" class="whitespace-nowrap px-3 py-2 text-right">${header}</th>`).join("")}</tr></thead><tbody class="divide-y divide-slate-800/80">${foldRows}<tr class="border-t border-slate-700 bg-slate-900 font-semibold"><th scope="row" class="sticky left-0 z-10 whitespace-nowrap bg-slate-900 px-3 py-2 text-left">Mean</th><td class="px-3 py-2 text-right">—</td>${meanCells}</tr><tr class="bg-slate-900/70 font-medium text-slate-300"><th scope="row" class="sticky left-0 z-10 whitespace-nowrap bg-slate-900 px-3 py-2 text-left">Population SD</th><td class="px-3 py-2 text-right">—</td>${deviationCells}</tr></tbody></table></div></section>`;
  }

  function renderRepeatResults(repeats, isClassification) {
    if (!Array.isArray(repeats) || repeats.length === 0) return "";
    const keys = isClassification
      ? [["Accuracy", "accuracy"], ["Precision", "precision"], ["Recall", "recall"], ["F1", "f1_score"], ["AUC", "auc"], ["MCC", "mcc"]]
      : [["R²", "r2"], ["RMSE", "rmse"], ["MAE", "mae"], ["MSE", "mse"], ["MAPE (%)", "mape"]];
    const rows = repeats.map((repeat) => {
      const metrics = repeat.metrics || {};
      const values = keys.map(([, key]) => metrics[key] == null
        ? "N/A"
        : (isClassification && key !== "mcc" ? `${(Number(metrics[key]) * 100).toFixed(2)}%` : !isClassification && key === "mape" ? `${Number(metrics[key]).toFixed(2)}%` : Number(metrics[key]).toFixed(3)));
      return `<tr><td class="py-2 px-3">${escapeHtml(repeat.repeat)}</td><td class="py-2 px-3 ${repeat.status === "success" ? "text-emerald-300" : "text-rose-300"}">${escapeHtml(repeat.status)}</td>${values.map((value) => `<td class="py-2 px-3 font-mono">${value}</td>`).join("")}<td class="py-2 px-3 text-rose-300">${repeat.error ? escapeHtml(repeat.error) : "—"}</td></tr>`;
    }).join("");
    const headers = keys.map(([label]) => `<th class="py-2 px-3">${label}</th>`).join("");
    const inspected = repeats.map((repeat) => {
      if (repeat.status !== "success") return "";
      const cm = repeat.details?.confusion_matrix;
      const labels = repeat.details?.labels || [];
      const matrix = isClassification && isValidConfusionMatrix(cm)
        ? `<div class="overflow-x-auto mt-2"><table class="border-collapse text-xs"><thead><tr><th class="py-1 px-2">Repeat ${escapeHtml(repeat.repeat)} · actual/predicted</th>${labels.map((label) => `<th class="py-1 px-2">${escapeHtml(label)}</th>`).join("")}</tr></thead><tbody>${cm.map((row, index) => `<tr><th class="py-1 px-2">${escapeHtml(labels[index] ?? `Class ${index}`)}</th>${row.map((value) => `<td class="py-1 px-2 text-center">${escapeHtml(value)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`
        : "";
      return `<details class="mt-2 rounded-lg border border-slate-800 p-3"><summary class="cursor-pointer text-xs font-semibold">Repeat ${escapeHtml(repeat.repeat)} · ${escapeHtml(repeat.status)} · seed ${escapeHtml(repeat.random_state)}</summary>${matrix}${renderFoldResults(repeat.fold_results, isClassification)}</details>`;
    }).join("");
    return `<section class="mt-5"><h3 class="text-sm font-bold text-white mb-2">Individual Repeat Results</h3><p class="text-xs text-slate-400 mb-2">Rows show metrics for each repeat. The summary above reports the mean ± population standard deviation across successful repeats. Fold results are nested under each repeat when applicable.</p><div class="overflow-x-auto rounded-xl border border-slate-800"><table class="w-full min-w-[900px] text-left border-collapse text-xs"><thead class="bg-slate-950/80 text-slate-300 uppercase tracking-wider"><tr><th class="py-2 px-3">Repeat</th><th class="py-2 px-3">Status</th>${headers}<th class="py-2 px-3">Error</th></tr></thead><tbody class="divide-y divide-slate-800/80">${rows}</tbody></table></div>${inspected}</section>`;
  }

  function renderDebugDetails(model) {
    if (!Array.isArray(model.debug_predictions) || model.debug_predictions.length === 0) return "";
    const foldRows = model.debug_folds.map((fold) => `<tr><td class="py-2 px-3">${escapeHtml(fold.fold)}</td><td class="py-2 px-3">${escapeHtml((fold.train_row_indices || []).join(", "))}</td><td class="py-2 px-3">${escapeHtml((fold.test_row_indices || []).join(", "))}</td></tr>`).join("");
    return `<details class="mt-5 rounded-xl border border-slate-800 bg-slate-950/40 p-3"><summary class="cursor-pointer text-sm font-bold text-white">Debug Details · ${escapeHtml(model.name || model.algorithmId)}</summary><div class="mt-3 overflow-x-auto"><table class="w-full min-w-[600px] text-left border-collapse text-xs"><thead class="bg-slate-950/80 text-slate-300 uppercase tracking-wider"><tr><th class="py-2 px-3">Fold</th><th class="py-2 px-3">Training row indices</th><th class="py-2 px-3">Test row indices</th></tr></thead><tbody class="divide-y divide-slate-800/80">${foldRows}</tbody></table></div><div class="mt-3" data-debug-predictions></div></details>`;
  }

  function mountDebugPredictionTable(body, model) {
    if (!Array.isArray(model.debug_predictions) || model.debug_predictions.length === 0) return;
    const host = body.querySelector("[data-debug-predictions]");
    if (!host) return;
    const columns = [
      { key: "algorithm_id", label: "Algorithm ID", type: "categorical", role: "meta" },
      { key: "fold", label: "Fold", type: "numeric", role: "meta" },
      { key: "row_index", label: "Source row", type: "numeric", role: "meta" },
      { key: "actual", label: "Actual", type: typeof model.debug_predictions[0]?.actual === "number" ? "numeric" : "categorical", role: "target" },
      { key: "predicted", label: "Predicted", type: typeof model.debug_predictions[0]?.predicted === "number" ? "numeric" : "categorical", role: "predicted" },
    ];
    mountDataTable(host, {
      columns,
      rows: model.debug_predictions,
      visualize: true,
      caption: "Retained held-out predictions. Source row and fold values identify the existing evaluation records; this table does not train models.",
      getValue: (row, column) => row[column.key],
      getRowId: (row) => `${row.fold}:${row.row_index}`,
      getRowLabel: (row) => `${row.fold}:${row.row_index}`,
    });
  }


  function reset() {
    renderMetricsBarChart(state.task === "classification", []);
    populateDetailSelect([]);
    const errors = $("algorithmErrors");
    if (errors) {
      errors.innerHTML = "";
      errors.classList.add("hidden");
    }
    renderAlgorithmDetail();
  }

  return { renderResults, renderAlgorithmDetail, reset };
}
