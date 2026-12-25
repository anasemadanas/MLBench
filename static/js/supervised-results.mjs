export function renderAlgorithmErrorDetails(models, escapeHtml) {
  const failed = models.filter((model) => model.status === "error");
  if (!failed.length) return "";
  return `
    <section class="space-y-3 rounded-xl border border-rose-500/30 bg-rose-500/5 p-4" aria-labelledby="algorithm-errors-title">
      <h3 id="algorithm-errors-title" class="text-sm font-bold text-rose-200">Algorithm errors</h3>
      ${failed.map((model) => `
        <article class="rounded-lg border border-rose-500/20 bg-slate-950/70 p-3">
          <h4 class="text-sm font-semibold text-white">${escapeHtml(model.name)} <span class="ml-1 font-mono text-xs text-slate-400">${escapeHtml(model.algorithmId)}</span></h4>
          <p class="mt-2 whitespace-pre-wrap break-words text-sm text-rose-200">${escapeHtml(model.error || "The algorithm failed without an exception message.")}</p>
          ${model.traceback ? `<details class="mt-2"><summary class="cursor-pointer text-xs font-semibold text-slate-300">Traceback details</summary><pre class="mt-2 max-h-80 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-black/30 p-3 text-xs text-slate-300">${escapeHtml(model.traceback)}</pre></details>` : ""}
        </article>
      `).join("")}
    </section>
  `;
}

export function createSupervisedResultsRenderer(dependencies) {
  const {
    state, $, escapeHtml, metric, isValidConfusionMatrix, confusionMatrixFor,
    algorithmIdentifier, findModelByAlgorithmId, algorithmName, formatTime,
    detailMetric, formatMeanStd, showMessage, Chart,
  } = dependencies;
  let metricsChartInstance = null;
  let detailChartInstance = null;

  function normalizeModels(data) {
    const taskType = data.task || data.task_type || "classification";
    const raw = data.results || data.models || [];
    const models = raw.map((item, idx) => {
      const algorithmId = algorithmIdentifier(item, idx);
      const catalogName = algorithmName(algorithmId);
      const algoName = item.name && item.name !== algorithmId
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
        name: algoName,
        status,
        error: item.error || "",
        traceback: item.traceback || item.traceback_details || "",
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
        training_time: item.training_time,
        prediction_time: item.prediction_time,
        actual: actual.slice(0, Math.min(actual.length, predicted.length)),
        predicted: predicted.slice(0, Math.min(actual.length, predicted.length))
      };
    });
    return { taskType, models };
  }

  function renderResults(data) {
    const { taskType, models } = normalizeModels(data);
    const isClf = taskType === "classification";
    const successful = models.filter((m) => m.status === "success");
    const evaluationLabels = { holdout: "Holdout", kfold: "K-Fold", stratified_kfold: "Stratified K-Fold", repeated_random_split: "Repeated Random Split", repeated_kfold: "Repeated K-Fold" };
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
      summary.classList.remove("hidden");
      summary.innerHTML = `
        <span class="px-3 py-1 rounded-full text-xs font-semibold bg-sky-500/15 text-sky-300 border border-sky-500/30">${escapeHtml(taskType)} | Target: ${escapeHtml(data.target || "-")}</span>
        <span class="px-3 py-1 rounded-full text-xs font-semibold bg-slate-800 text-slate-200 border border-slate-700">${data.rows_used} rows used${data.original_rows !== undefined ? ` of ${data.original_rows}` : ""}</span>
        <span class="px-3 py-1 rounded-full text-xs font-semibold bg-slate-800 text-slate-200 border border-slate-700">${evaluationLabels[data.evaluation_method] || "Holdout"}${data.n_splits ? ` · ${data.n_splits} folds` : ""}${data.repeats ? ` · ${data.repeats} repeats` : ""}${data.training_size ? ` · ${data.training_size}% train` : ""} · seed ${data.random_state} · ${data.evaluated_samples ?? data.test_rows} evaluated</span>
        ${isClf ? `<span class="px-3 py-1 rounded-full text-xs font-semibold bg-slate-800 text-slate-200 border border-slate-700">AUC: ${escapeHtml(aucLabels[data.auc_aggregation] || aucLabels.pooled_oof)}</span>` : ""}
        <span class="px-3 py-1 rounded-full text-xs font-semibold bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">Ranked by ${escapeHtml(data.ranking_metric || (isClf ? "F1-Score" : "R²"))}</span>
      `;
    } else {
      summary.classList.add("hidden");
    }

    renderComparisonTable(isClf, models);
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

  function treeVisualizationAction(model) {
    const available = ["decision_tree_clf", "decision_tree_id3", "decision_tree_reg", "random_forest_clf", "random_forest_reg"];
    if (model.status !== "success" || !available.includes(model.algorithmId) || !state.result?.run_id) return "—";
    const label = model.algorithmId.startsWith("random_forest_") ? "View Forest" : "View Tree";
    return `<button type="button" data-tree-visualization="${escapeHtml(model.algorithmId)}" class="rounded-lg border border-sky-500/30 bg-sky-500/10 px-2.5 py-1.5 text-xs font-semibold text-sky-300 hover:bg-sky-500/20">${label}</button>`;
  }

  function renderComparisonTable(isClf, models) {
    const container = $("comparisonArea");
    if (!models.length) {
      container.innerHTML = `<div class="p-6 text-center text-sm text-slate-400">No models to display.</div>`;
      return;
    }

    if (isClf) {
      const repeated = models.some((model) => model.repeat_results.length > 0);
      $("rankingNote").textContent = repeated ? "Ranked by mean F1-Score across successful repeats (tie-breaker: mean Accuracy)." : "Ranked by F1-Score (tie-breaker: Accuracy).";
      container.innerHTML = `
        <table class="w-full min-w-[900px] text-left border-collapse text-sm">
          <thead class="bg-slate-950/80 text-slate-300 text-xs uppercase tracking-wider border-b border-slate-800">
            <tr>
              <th class="py-3 px-4">Rank</th>
              <th class="py-3 px-4">Algorithm</th>
              <th class="py-3 px-4">Accuracy${repeated ? " (mean ± SD)" : ""}</th>
              <th class="py-3 px-4">Precision${repeated ? " (mean ± SD)" : ""}</th>
              <th class="py-3 px-4">Recall${repeated ? " (mean ± SD)" : ""}</th>
              <th class="py-3 px-4">F1-Score${repeated ? " (mean ± SD)" : ""}</th>
              <th class="py-3 px-4">AUC${repeated ? " (mean ± SD)" : ""}</th>
              <th class="py-3 px-4">MCC${repeated ? " (mean ± SD)" : ""}</th>
              <th class="py-3 px-4">Train</th><th class="py-3 px-4">Predict</th>
              <th class="py-3 px-4">Status</th>
              <th class="py-3 px-4">Visualization</th>
            </tr>
          </thead>
          <tbody class="divide-y divide-slate-800/80">
            ${models.map((m, idx) => m.status === "success" ? `
              <tr class="${m.rank === 1 ? "bg-emerald-500/10" : "hover:bg-slate-800/40"} transition">
                <td class="py-3 px-4 font-mono text-xs text-slate-400">${m.rank == null ? "—" : `#${m.rank}`}</td>
                <td class="py-3 px-4 font-semibold text-white">${escapeHtml(m.name)} ${m.rank === 1 ? '<span class="ml-1.5 px-1.5 py-0.5 rounded text-[10px] font-bold bg-amber-500/20 text-amber-300">TOP</span>' : ""}</td>
                <td class="py-3 px-4 font-mono text-sky-300">${formatMeanStd(m.metrics.accuracy, m.metrics_std.accuracy, true)}</td>
                <td class="py-3 px-4 font-mono text-slate-200">${formatMeanStd(m.metrics.precision, m.metrics_std.precision, true)}</td>
                <td class="py-3 px-4 font-mono text-slate-200">${formatMeanStd(m.metrics.recall, m.metrics_std.recall, true)}</td>
                <td class="py-3 px-4 font-mono font-bold text-emerald-300">${formatMeanStd(m.metrics.f1_score, m.metrics_std.f1_score, true)}</td>
                <td class="py-3 px-4 font-mono text-slate-200">${formatMeanStd(m.metrics.auc, m.metrics_std.auc, true)}</td>
                <td class="py-3 px-4 font-mono text-slate-200">${formatMeanStd(m.metrics.mcc, m.metrics_std.mcc, false, 3)}</td>
                <td class="py-3 px-4 font-mono text-xs">${formatTime(m.training_time)}</td><td class="py-3 px-4 font-mono text-xs">${formatTime(m.prediction_time)}</td>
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
      $("rankingNote").textContent = repeated ? "Ranked by mean R² across successful repeats (tie-breaker: lower mean RMSE)." : "Ranked by R² Score (higher is better; tie-breaker: lower RMSE).";
      container.innerHTML = `
        <table class="w-full min-w-[900px] text-left border-collapse text-sm">
          <thead class="bg-slate-950/80 text-slate-300 text-xs uppercase tracking-wider border-b border-slate-800">
            <tr>
              <th class="py-3 px-4">Rank</th>
              <th class="py-3 px-4">Algorithm</th>
              <th class="py-3 px-4">R² Score${repeated ? " (mean ± SD)" : ""}</th>
              <th class="py-3 px-4">RMSE${repeated ? " (mean ± SD)" : ""}</th>
              <th class="py-3 px-4">MAE${repeated ? " (mean ± SD)" : ""}</th>
              <th class="py-3 px-4">MSE${repeated ? " (mean ± SD)" : ""}</th>
              <th class="py-3 px-4">MAPE (%)${repeated ? " (mean ± SD)" : ""}</th>
              <th class="py-3 px-4">Train</th><th class="py-3 px-4">Predict</th>
              <th class="py-3 px-4">Status</th>
              <th class="py-3 px-4">Visualization</th>
            </tr>
          </thead>
          <tbody class="divide-y divide-slate-800/80">
            ${models.map((m, idx) => m.status === "success" ? `
              <tr class="${m.rank === 1 ? "bg-emerald-500/10" : "hover:bg-slate-800/40"} transition">
                <td class="py-3 px-4 font-mono text-xs text-slate-400">${m.rank == null ? "—" : `#${m.rank}`}</td>
                <td class="py-3 px-4 font-semibold text-white">${escapeHtml(m.name)} ${m.rank === 1 ? '<span class="ml-1.5 px-1.5 py-0.5 rounded text-[10px] font-bold bg-amber-500/20 text-amber-300">TOP</span>' : ""}</td>
                <td class="py-3 px-4 font-mono font-bold text-purple-300">${formatMeanStd(m.metrics.r2, m.metrics_std.r2, false)}</td>
                <td class="py-3 px-4 font-mono text-slate-200">${formatMeanStd(m.metrics.rmse, m.metrics_std.rmse, false)}</td>
                <td class="py-3 px-4 font-mono text-slate-200">${formatMeanStd(m.metrics.mae, m.metrics_std.mae, false)}</td>
                <td class="py-3 px-4 font-mono text-slate-300">${formatMeanStd(m.metrics.mse, m.metrics_std.mse, false)}</td>
                <td class="py-3 px-4 font-mono text-slate-300">${formatMeanStd(m.metrics.mape, m.metrics_std.mape, true)}</td>
                <td class="py-3 px-4 font-mono text-xs">${formatTime(m.training_time)}</td><td class="py-3 px-4 font-mono text-xs">${formatTime(m.prediction_time)}</td>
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
      opt.textContent = `${m.name} · ${m.algorithmId}`;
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
    const summaryHtml = `<div class="mb-4 flex flex-wrap items-center gap-2"><span class="px-2.5 py-1 rounded-full text-xs font-semibold ${model.status === "error" ? "bg-rose-500/15 text-rose-300 border border-rose-500/30" : "bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"}">Status: ${escapeHtml(model.status)}</span>${model.repeat_results.length ? `<span class="px-2.5 py-1 rounded-full text-xs bg-slate-800 text-slate-200 border border-slate-700">Repeats: ${escapeHtml(model.successful_repeats ?? 0)} succeeded · ${escapeHtml(model.failed_repeats ?? 0)} failed</span>` : ""}${metricEntries.map(([label, value]) => `<span class="px-2.5 py-1 rounded-full text-xs bg-slate-800 text-slate-200 border border-slate-700">${escapeHtml(label)}: ${model.repeat_results.length ? formatMeanStd(value, model.metrics_std?.[{"Accuracy":"accuracy","Precision":"precision","Recall":"recall","F1":"f1_score","AUC":"auc","MCC":"mcc","R²":"r2","RMSE":"rmse","MAE":"mae","MSE":"mse","MAPE (%)":"mape"}[label]], ["Accuracy", "Precision", "Recall", "F1", "AUC", "MAPE (%)"].includes(label)) : value == null && ["AUC", "MAPE (%)"].includes(label) ? "N/A" : detailMetric(value)}</span>`).join("")}${aucFoldHtml}</div>`;
    const tracebackHtml = model.traceback
      ? `<details class="mt-2"><summary class="cursor-pointer text-xs font-semibold text-slate-300">Traceback details</summary><pre class="mt-2 max-h-80 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-black/30 p-3 text-xs text-slate-300">${escapeHtml(model.traceback)}</pre></details>`
      : "";
    const errorHtml = model.status === "error" ? `${summaryHtml}<div class="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-200">${escapeHtml(model.error || "This model failed and did not produce prediction details.")}${tracebackHtml}</div>${renderRepeatResults(model.repeat_results, model.type === "classification")}` : null;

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
        body.innerHTML = `${summaryHtml}<div class="overflow-x-auto"><table class="w-full text-left border-collapse text-sm"><thead class="bg-slate-950/80 text-slate-300 text-xs uppercase tracking-wider border-b border-slate-800"><tr><th class="py-3 px-4">Sample</th><th class="py-3 px-4">Actual</th><th class="py-3 px-4">Predicted</th><th class="py-3 px-4">Error (A − P)</th></tr></thead><tbody class="divide-y divide-slate-800/80">${actual.map((value, i) => `<tr><td class="py-3 px-4 font-mono">${i + 1}</td><td class="py-3 px-4">${metric(value)}</td><td class="py-3 px-4">${metric(predicted[i])}</td><td class="py-3 px-4">${metric(value - predicted[i])}</td></tr>`).join("")}</tbody></table></div><div class="relative h-[270px] w-full mt-4"><canvas id="actualPredCanvas"></canvas></div>${renderDebugDetails(model)}`;
      body.insertAdjacentHTML("beforeend", renderFoldResults(model.fold_results, false));
      body.insertAdjacentHTML("beforeend", renderRepeatResults(model.repeat_results, false));
      const ctx = $("actualPredCanvas").getContext("2d");

      detailChartInstance = new Chart(ctx, {
        type: "line",
        data: {
          labels: actual.map((_, i) => `#${i + 1}`),
          datasets: [
            {
              label: "Actual",
              data: actual,
              borderColor: "#38bdf8",
              backgroundColor: "rgba(56, 189, 248, 0.15)",
              tension: 0.25,
              fill: false
            },
            {
              label: "Predicted",
              data: predicted,
              borderColor: "#fb923c",
              backgroundColor: "rgba(251, 146, 60, 0.15)",
              tension: 0.25,
              fill: false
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


  function renderFoldResults(folds, isClassification) {
    if (!Array.isArray(folds) || folds.length < 2) return "";
    const headers = isClassification
      ? ["Accuracy", "Precision", "Recall", "F1", "AUC", "MCC"]
      : ["R²", "MAE", "MSE", "RMSE", "MAPE (%)"];
    const keys = isClassification
      ? ["accuracy", "precision", "recall", "f1_score", "auc", "mcc"]
      : ["r2", "mae", "mse", "rmse", "mape"];
    return `<section class="mt-5"><h3 class="text-sm font-bold text-white mb-2">Individual Fold Results</h3><p class="text-xs text-slate-400 mb-2">Each row is one fold. Overall metrics above use combined out-of-fold predictions.</p><div class="overflow-x-auto rounded-xl border border-slate-800"><table class="w-full min-w-[760px] text-left border-collapse text-xs"><thead class="bg-slate-950/80 text-slate-300 uppercase tracking-wider"><tr><th class="py-2 px-3">Fold</th><th class="py-2 px-3">Samples</th>${headers.map((header) => `<th class="py-2 px-3">${header}</th>`).join("")}</tr></thead><tbody class="divide-y divide-slate-800/80">${folds.map((fold) => `<tr><td class="py-2 px-3">${fold.fold}</td><td class="py-2 px-3">${fold.metrics?.evaluated_samples ?? "—"}</td>${keys.map((key) => `<td class="py-2 px-3 font-mono">${fold.metrics?.[key] == null ? "N/A" : (isClassification && key !== "mcc" ? `${(Number(fold.metrics[key]) * 100).toFixed(1)}%` : Number(fold.metrics[key]).toFixed(3))}</td>`).join("")}</tr>`).join("")}</tbody></table></div></section>`;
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
        : (isClassification && key !== "mcc" ? `${(Number(metrics[key]) * 100).toFixed(2)}%` : Number(metrics[key]).toFixed(3)));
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
    const predictionRows = model.debug_predictions.map((sample) => `<tr><td class="py-2 px-3 font-mono">${escapeHtml(sample.algorithm_id)}</td><td class="py-2 px-3">${escapeHtml(sample.fold)}</td><td class="py-2 px-3">${escapeHtml(sample.row_index)}</td><td class="py-2 px-3">${escapeHtml(sample.actual)}</td><td class="py-2 px-3">${escapeHtml(sample.predicted)}</td></tr>`).join("");
    return `<details class="mt-5 rounded-xl border border-slate-800 bg-slate-950/40 p-3"><summary class="cursor-pointer text-sm font-bold text-white">Debug Details · ${escapeHtml(model.algorithmId)}</summary><div class="mt-3 overflow-x-auto"><table class="w-full min-w-[600px] text-left border-collapse text-xs"><thead class="bg-slate-950/80 text-slate-300 uppercase tracking-wider"><tr><th class="py-2 px-3">Fold</th><th class="py-2 px-3">Training row indices</th><th class="py-2 px-3">Test row indices</th></tr></thead><tbody class="divide-y divide-slate-800/80">${foldRows}</tbody></table></div><div class="mt-3 overflow-x-auto"><table class="w-full min-w-[600px] text-left border-collapse text-xs"><thead class="bg-slate-950/80 text-slate-300 uppercase tracking-wider"><tr><th class="py-2 px-3">Algorithm ID</th><th class="py-2 px-3">Fold</th><th class="py-2 px-3">Row</th><th class="py-2 px-3">Actual</th><th class="py-2 px-3">Predicted</th></tr></thead><tbody class="divide-y divide-slate-800/80">${predictionRows}</tbody></table></div></details>`;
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
