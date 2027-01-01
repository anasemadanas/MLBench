import { buildEnsembleSvg } from "../ensemble-inspection-renderer.mjs";

const esc = (value) => String(value ?? "—").replace(/[&<>"']/g, (character) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[character]);
const textValue = (value) => value === null || value === undefined ? "Unavailable" : typeof value === "object" ? JSON.stringify(value) : String(value);
const finite = (value) => typeof value === "number" && Number.isFinite(value);

function heatmap(title, values, rowLabels, columnLabels) {
  if (!Array.isArray(values) || !values.length || !Array.isArray(values[0])) return "";
  const rows = values.slice(0, 50).filter(Array.isArray);
  const columns = Math.min(200, ...rows.map((row) => row.length));
  if (!columns) return "";
  const data = rows.flatMap((row) => row.slice(0, columns)).filter(finite);
  if (!data.length) return "";
  const min = Math.min(...data), max = Math.max(...data), range = max - min || 1;
  const cellW = 92, cellH = 38, left = 170, top = 88;
  const width = left + columns * cellW + 24, height = top + rows.length * cellH + 68;
  const columnText = Array.from({ length: columns }, (_, col) => `<text x="${left + col * cellW + cellW / 2}" y="${top - 12}" text-anchor="middle" fill="#cbd5e1" font-size="11">${esc(columnLabels[col] ?? `Feature ${col + 1}`)}</text>`).join("");
  const cells = rows.flatMap((row, r) => row.slice(0, columns).map((value, c) => {
    const number = finite(value) ? value : null;
    const t = number === null ? 0 : (number - min) / range;
    const red = Math.round(21 + 34 * t), green = Math.round(45 + 137 * t), blue = Math.round(78 + 148 * t);
    const label = `${rowLabels[r] ?? `Class ${r + 1}`} · ${columnLabels[c] ?? `Feature ${c + 1}`} · ${number === null ? "Unavailable" : number.toPrecision(5)}`;
    return `<g><title>${esc(label)}</title><rect x="${left + c * cellW}" y="${top + r * cellH}" width="${cellW - 3}" height="${cellH - 3}" rx="4" fill="rgb(${red},${green},${blue})"/><text x="${left + c * cellW + (cellW - 3) / 2}" y="${top + r * cellH + 23}" text-anchor="middle" fill="#fff" font-size="11">${number === null ? "N/A" : esc(number.toPrecision(4))}</text></g>`;
  })).join("");
  const labels = rows.map((_row, index) => `<text x="${left - 10}" y="${top + index * cellH + 23}" text-anchor="end" fill="#e2e8f0" font-size="12">${esc(rowLabels[index] ?? `Class ${index + 1}`)}</text>`).join("");
  return `<figure class="fitted-heatmap"><figcaption>${esc(title)}</figcaption><div class="overflow-auto"><svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(title)} heatmap by class and feature"><defs><linearGradient id="heat-gradient"><stop offset="0%" stop-color="#152d4e"/><stop offset="100%" stop-color="#37b6e8"/></linearGradient></defs>${columnText}${labels}${cells}<rect x="${left}" y="${height - 36}" width="150" height="10" fill="url(#heat-gradient)"/><text x="${left}" y="${height - 14}" fill="#cbd5e1" font-size="11">${esc(min.toPrecision(4))}</text><text x="${left + 150}" y="${height - 14}" text-anchor="end" fill="#cbd5e1" font-size="11">${esc(max.toPrecision(4))}</text></svg></div></figure>`;
}

function kernelChart(gp) {
  const rows = [];
  for (const model of gp.fitted_kernels || []) {
    const params = model.optimized_kernel?.hyperparameters || {};
    for (const [name, value] of Object.entries(params)) {
      if (name.endsWith("_bounds")) continue;
      const scalars = Array.isArray(value) ? value.filter(finite) : finite(value) ? [value] : [];
      scalars.forEach((number, index) => rows.push({ label: `${model.model_index + 1} · ${name}${scalars.length > 1 ? `[${index}]` : ""}`, number, kernel: model.optimized_kernel.structure, classes: model.class_labels }));
    }
  }
  if (!rows.length) return `<p class="muted">Fitted kernel hyperparameters are available as text; there are no numeric optimized kernel parameters to plot.</p>`;
  const width = 680, rowH = 30, height = 70 + rows.length * rowH;
  const values = rows.map((row) => Math.log10(Math.max(Math.abs(row.number), 1e-12)));
  const min = Math.min(...values), max = Math.max(...values), range = max - min || 1;
  const bars = rows.map((row, index) => {
    const x = 210, y = 44 + index * rowH, w = Math.max(3, 420 * (values[index] - min) / range);
    return `<g><title>${esc(`${row.label}: ${row.number}; ${row.kernel}${row.classes ? `; classes ${row.classes.join(" vs ")}` : ""}`)}</title><text x="200" y="${y + 16}" text-anchor="end" fill="#e2e8f0" font-size="11">${esc(row.label)}</text><rect x="${x}" y="${y}" width="${w}" height="20" rx="4" fill="#38bdf8"/><text x="${Math.min(width - 8, x + w + 8)}" y="${y + 15}" fill="#cbd5e1" font-size="11">${esc(Number(row.number.toPrecision(5)))}</text></g>`;
  }).join("");
  return `<figure class="fitted-kernel-chart"><figcaption>Fitted kernel hyperparameters (bar scale is log₁₀ of absolute value; tooltip shows the exact value and kernel)</figcaption><div class="overflow-auto"><svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Optimized Gaussian process kernel hyperparameters">${bars}</svg></div></figure>`;
}

function gaussianProcess(gp) {
  const fitted = gp.fitted_kernels || [];
  const initial = gp.configured_kernel?.structure || "Not exposed by estimator";
  return `<section class="fitted-inspection-section"><h3>Gaussian process · fitted summary</h3><dl class="fitted-summary-grid"><dt>Task</dt><dd>${esc(gp.kind)}</dd><dt>Training rows</dt><dd>${esc(gp.n_training_rows)}</dd><dt>Features</dt><dd>${esc(gp.n_features)}</dd><dt>Targets</dt><dd>${esc(gp.n_targets ?? "Not applicable")}</dd><dt>Classes</dt><dd>${esc((gp.class_labels || []).join(", ") || "Not exposed")}</dd><dt>Class counts</dt><dd>${esc(textValue(gp.class_count))}</dd><dt>Strategy</dt><dd>${esc(gp.multi_class_strategy ?? "Not applicable")}</dd><dt>Log marginal likelihood</dt><dd>${esc(gp.log_marginal_likelihood ?? "Unavailable")}</dd></dl><h4>Initial kernel</h4><p><code>${esc(initial)}</code></p>${fitted.map((model) => `<details class="fitted-kernel-detail"><summary>Optimized kernel model ${model.model_index + 1}${model.class_labels ? ` · ${esc(model.class_labels.join(" vs "))}` : ""}</summary><p><code>${esc(model.optimized_kernel.structure)}</code></p><p>Log marginal likelihood: ${esc(model.log_marginal_likelihood)} · training rows: ${esc(model.n_training_rows)}</p><p>Initial hyperparameters: ${esc(textValue(gp.configured_kernel.hyperparameters))}</p><p>Fitted hyperparameters: ${esc(textValue(model.optimized_kernel.hyperparameters))}</p><p>Log-space theta: ${esc(textValue(model.optimized_kernel.theta))}</p></details>`).join("")}${kernelChart(gp)}<p class="muted">${esc(gp.uncertainty_visualization)} ${esc(gp.kernel_matrix_visualization)}</p></section>`;
}

export function renderFittedInspectionHtml(payload) {
  const inspection = payload?.inspection || {};
  const details = inspection.inspection || {};
  const parts = [`<header class="fitted-inspection-heading"><h2>${esc(inspection.algorithm_name || inspection.algorithm_id || "Fitted estimator")}</h2><p>${esc(inspection.estimator_class || "")}</p><p>${esc(inspection.total_features ?? "?")} features${inspection.truncated ? " · summary bounded" : ""}</p></header>`];
  if (details.gaussian_process) parts.push(gaussianProcess(details.gaussian_process));
  const labels = inspection.class_order || [];
  const features = inspection.feature_names || [];
  if (details.theta) parts.push(heatmap("Gaussian Naive Bayes fitted means by class and feature", details.theta, labels, features));
  if (details.var) parts.push(heatmap("Gaussian Naive Bayes fitted variances by class and feature", details.var, labels, features));
  if (details.centroids) parts.push(heatmap("Nearest Centroid fitted class centroids", details.centroids, labels, features));
  if (details.means) parts.push(heatmap("Fitted class means", details.means, labels, features));
  const covarianceValues = details.covariances || details.covariance;
  if (covarianceValues) {
    const matrices = Array.isArray(covarianceValues[0]?.[0]) ? covarianceValues : [covarianceValues];
    matrices.forEach((matrix, index) => parts.push(heatmap(`Fitted covariance matrix${labels[index] ? ` · ${labels[index]}` : ` · ${index + 1}`}`, matrix, features, features)));
  }
  const priors = details.class_prior || details.priors;
  if (Array.isArray(priors)) parts.push(`<section class="fitted-inspection-section"><h3>Fitted class priors</h3><table><thead><tr><th>Class</th><th>Prior</th></tr></thead><tbody>${priors.map((value, index) => `<tr><th>${esc(labels[index] ?? `Class ${index + 1}`)}</th><td>${esc(textValue(value))}</td></tr>`).join("")}</tbody></table></section>`);
  if (details.coef) parts.push(heatmap("Fitted linear coefficients by class and feature", Array.isArray(details.coef[0]) ? details.coef : [details.coef], labels.length ? labels.slice(0, details.coef.length) : ["Coefficient"], features));
  for (const conditional of details.categorical_conditionals || []) parts.push(heatmap(`Custom categorical Naive Bayes · P(category | class) · ${conditional.feature}`, conditional.probabilities, conditional.class_order, conditional.categories));
  if (details.ensemble_architecture) parts.push(`<section class="fitted-inspection-section"><h3>Fitted ensemble architecture</h3>${buildEnsembleSvg(details.ensemble_architecture, { maxNodes: 20 })}</section>`);
  if (details.boosting_summary) parts.push(`<section class="fitted-inspection-section"><h3>Fitted boosting stages</h3><dl class="fitted-summary-grid"><dt>Stages</dt><dd>${esc(details.boosting_summary.stage_count)}</dd><dt>Trees per stage</dt><dd>${esc(details.boosting_summary.trees_per_stage)}</dd><dt>Train score history</dt><dd>${esc(textValue(details.boosting_summary.train_score))}</dd><dt>Validation score history</dt><dd>${esc(textValue(details.boosting_summary.validation_score))}</dd></dl><p class="muted">Individual predictor internals are shown only when exposed through a supported public fitted interface.</p></section>`);
  if (details.gaussian_process || details.theta || details.var || details.centroids || covarianceValues || priors || details.coef) {
    parts.push(`<details class="fitted-technical"><summary>Technical fitted attributes</summary><pre>${esc(JSON.stringify(details, null, 2))}</pre></details>`);
  }
  if (details.neighbor_index) parts.push(`<section class="fitted-inspection-section"><h3>Fitted neighbor index</h3><dl class="fitted-summary-grid">${Object.entries(details.neighbor_index).map(([key, value]) => `<dt>${esc(key.replaceAll("_", " "))}</dt><dd>${esc(textValue(value))}</dd>`).join("")}</dl></section>`);
  const visible = new Set(["gaussian_process", "theta", "var", "centroids", "means", "covariances", "covariance", "neighbor_index", "coef", "class_prior", "priors", "categorical_conditionals", "ensemble_architecture", "boosting_summary"]);
  const remaining = Object.fromEntries(Object.entries(details).filter(([key]) => !visible.has(key)));
  if (Object.keys(remaining).length) parts.push(`<details class="fitted-technical"><summary>Other structured fitted attributes</summary><pre>${esc(JSON.stringify(remaining, null, 2))}</pre></details>`);
  if (!Object.keys(details).length) parts.push(`<p class="fitted-empty">${esc(inspection.unavailable_reason || "No meaningful fitted visualization is available for this estimator.")}</p>`);
  return parts.join("");
}
