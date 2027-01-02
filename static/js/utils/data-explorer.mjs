const MAX_DISPLAY_COLUMNS = 100;
const MAX_CORRELATION_FEATURES = 20;
const MAX_SCATTER_POINTS = 300;
const MAX_KENDALL_ROWS = 100;

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;").replaceAll("'", "&#39;");
}

function number(value, digits = 4) {
  if (value == null || value === "") return "—";
  return Number.isFinite(Number(value)) ? Number(value).toPrecision(digits) : "—";
}

function numericColumns(preview) {
  return (preview?.columns || []).filter((column) => column.detected_type === "Numeric").map((column) => column.name);
}

export function renderPreviewHistogram(statistics = {}) {
  const firstHistogram = Object.entries(statistics || {}).find(([, item]) =>
    item?.kind === "numeric" && Array.isArray(item.histogram) && item.histogram.length
  );
  if (!firstHistogram) return "";
  const [name, item] = firstHistogram;
  const counts = item.histogram;
  const maximum = Math.max(1, ...counts);
  return `<span class="basis-full flex items-center gap-1 text-[10px] text-slate-500" aria-label="Histogram for ${escapeHtml(name)}"><span>${escapeHtml(name)} distribution</span>${counts.map((count) => `<span class="inline-block h-2 rounded bg-sky-400/70" style="width:${Math.max(2, Math.round(42 * count / maximum))}px" title="${count} rows"></span>`).join("")}</span>`;
}

function correlation(values, first, second) {
  const pairs = values.map((row) => [Number(row[first]), Number(row[second])])
    .filter(([x, y]) => Number.isFinite(x) && Number.isFinite(y));
  if (pairs.length < 2) return null;
  const meanX = pairs.reduce((sum, pair) => sum + pair[0], 0) / pairs.length;
  const meanY = pairs.reduce((sum, pair) => sum + pair[1], 0) / pairs.length;
  let numerator = 0;
  let varianceX = 0;
  let varianceY = 0;
  for (const [x, y] of pairs) {
    const dx = x - meanX;
    const dy = y - meanY;
    numerator += dx * dy;
    varianceX += dx * dx;
    varianceY += dy * dy;
  }
  const denominator = Math.sqrt(varianceX * varianceY);
  return denominator > 0 ? numerator / denominator : null;
}

function renderHistogram(statistics) {
  const bins = statistics.histogram_bins || [];
  if (!bins.length) return '<p class="notice">No finite numeric values are available.</p>';
  const maxCount = Math.max(1, ...bins.map((bin) => bin.count));
  const bars = bins.map((bin, index) => {
    const x = 42 + index * 48;
    const height = Math.max(1, (bin.count / maxCount) * 130);
    return `<g><rect x="${x}" y="${160 - height}" width="38" height="${height}" fill="#38bdf8"/><text x="${x + 19}" y="178" text-anchor="middle" font-size="9">${escapeHtml(bin.count)}</text></g>`;
  }).join("");
  return `<p class="muted">Dataset statistics; histogram uses all finite values.</p>
    <svg viewBox="0 0 470 195" role="img" aria-label="Numeric histogram">${bars}<path d="M34 160H446" stroke="#64748b"/>` +
    bins.map((bin, index) => `<text x="${61 + index * 48}" y="191" text-anchor="middle" font-size="8">${escapeHtml(number(bin.start, 3))}</text>`).join("") + `</svg>`;
}

function renderBoxPlot(statistics) {
  if (statistics.min == null || statistics.q25 == null || statistics.q75 == null || statistics.max == null) {
    return '<p class="notice">No finite numeric values are available.</p>';
  }
  const min = Number(statistics.lower_whisker ?? statistics.min);
  const max = Number(statistics.upper_whisker ?? statistics.max);
  const range = max - min || 1;
  const x = (value) => 40 + ((Number(value) - min) / range) * 400;
  return `<svg viewBox="0 0 480 100" role="img" aria-label="Box plot using quartiles and full value range">
    <path d="M${x(min)} 50H${x(max)} M${x(min)} 37V63 M${x(max)} 37V63" stroke="#94a3b8" stroke-width="2"/>
    <rect x="${x(statistics.q25)}" y="30" width="${Math.max(1, x(statistics.q75) - x(statistics.q25))}" height="40" fill="#0ea5e9" fill-opacity=".35" stroke="#38bdf8"/>
    <path d="M${x(statistics.median)} 30V70" stroke="#f8fafc" stroke-width="3"/>
    <text x="40" y="91" font-size="10">Whisker ${escapeHtml(number(min))}</text><text x="440" y="91" text-anchor="end" font-size="10">Whisker ${escapeHtml(number(max))}</text>
    </svg><p class="muted">Q1 ${escapeHtml(number(statistics.q25))} · Median ${escapeHtml(number(statistics.median))} · Q3 ${escapeHtml(number(statistics.q75))} · ${escapeHtml(statistics.outlier_count_iqr_1_5 || 0)} values outside 1.5 × IQR fences. Whiskers end at the most extreme in-range observations; full range is ${escapeHtml(number(statistics.min))} to ${escapeHtml(number(statistics.max))}.</p>`;
}

function renderCategories(statistics) {
  const entries = (statistics.top_values || []).slice(0, 20);
  if (!entries.length) return '<p class="notice">No non-missing category values are available.</p>';
  const maxCount = Math.max(1, ...entries.map((entry) => entry.count));
  const rows = entries.map((entry) => `<tr><th dir="auto">${escapeHtml(entry.value)}</th><td>${entry.count}</td><td>${statistics.count ? `${(entry.count / statistics.count * 100).toFixed(1)}%` : "—"}</td><td><span style="display:block;width:${Math.round(entry.count / maxCount * 100)}%;height:8px;background:#38bdf8"></span></td></tr>`).join("");
  return `<div class="table-wrap"><table><thead><tr><th>Value</th><th>Count</th><th>Share</th><th>Distribution</th></tr></thead><tbody>${rows}</tbody></table></div>
    <p class="muted">${statistics.other_count || 0} rows are outside the displayed top categories.</p>`;
}

function renderClassDistribution(column) {
  const distribution = column?.class_distribution;
  if (distribution?.available === false) return '<p class="notice">Class counts are unavailable because this column has more than 10,000 distinct values.</p>';
  if (!distribution?.top_values?.length) return '<p class="notice">No class counts are available for this column.</p>';
  const maxCount = Math.max(1, ...distribution.top_values.map((entry) => entry.count));
  const entries = distribution.top_values.map((entry) => `<tr><th dir="auto">${escapeHtml(entry.value)}</th><td>${entry.count}</td><td><span style="display:block;width:${Math.round(entry.count / maxCount * 100)}%;height:8px;background:#a78bfa"></span></td></tr>`).join("");
  return `<div class="table-wrap"><table><thead><tr><th>Class</th><th>Count</th><th>Distribution</th></tr></thead><tbody>${entries}</tbody></table></div>
    <p class="muted">Minimum class count ${distribution.minimum_class_count}; maximum ${distribution.maximum_class_count}; imbalance ratio ${escapeHtml(number(distribution.imbalance_ratio, 3))}.${distribution.truncated ? " Top 20 classes shown; remaining classes are summarized." : ""}</p>`;
}

function renderFeatureByClass(preview, featureName, targetName, task) {
  if (task !== "classification") return '<p class="notice">Class-conditioned feature comparison is available for a classification target.</p>';
  const sample = preview?.ranking_sample || {};
  const featureIndex = sample.columns?.indexOf(featureName) ?? -1;
  const targetIndex = sample.columns?.indexOf(targetName) ?? -1;
  const typeByName = new Map((preview.columns || []).map((column) => [column.name, column.detected_type]));
  if (typeByName.get(featureName) !== "Numeric" || featureIndex < 0 || targetIndex < 0) return '<p class="notice">Choose a numeric feature and a target present in the bounded mixed-type sample.</p>';
  const groups = new Map();
  for (const row of sample.values || []) {
    const target = row[targetIndex], value = row[featureIndex];
    if (target == null || target === "" || !Number.isFinite(Number(value))) continue;
    const key = String(target);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(Number(value));
  }
  const selected = [...groups.entries()].sort((a, b) => b[1].length - a[1].length || a[0].localeCompare(b[0])).slice(0, 10);
  if (!selected.length) return '<p class="notice">No finite feature/target pairs are available in the bounded sample.</p>';
  const rows = selected.map(([name, values]) => {
    const sorted = [...values].sort((a, b) => a - b);
    const quantile = (fraction) => {
      const position = (sorted.length - 1) * fraction, low = Math.floor(position), high = Math.ceil(position);
      return sorted[low] + (sorted[high] - sorted[low]) * (position - low);
    };
    const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
    return `<tr><th dir="auto">${escapeHtml(name)}</th><td>${values.length}</td><td>${escapeHtml(number(mean))}</td><td>${escapeHtml(number(quantile(0.25)))}</td><td>${escapeHtml(number(quantile(0.5)))}</td><td>${escapeHtml(number(quantile(0.75)))}</td></tr>`;
  }).join("");
  return `<div class="table-wrap"><table><thead><tr><th>Class</th><th>n</th><th>Mean</th><th>Q1</th><th>Median</th><th>Q3</th></tr></thead><tbody>${rows}</tbody></table></div><p class="muted">Sampled class-conditioned summaries for ${escapeHtml(featureName)} by ${escapeHtml(targetName)}; at most 300 random rows, top 10 classes. Missing/non-finite pairs are excluded. These summaries do not test significance or establish causation.</p>`;
}

function renderScatter(preview, xName, yName) {
  const sample = preview?.exploration_sample || {};
  const xIndex = sample.columns?.indexOf(xName) ?? -1;
  const yIndex = sample.columns?.indexOf(yName) ?? -1;
  if (xIndex < 0 || yIndex < 0) return '<p class="notice">Select two numeric columns to view a scatter plot.</p>';
  const points = (sample.values || []).slice(0, MAX_SCATTER_POINTS)
    .map((row) => [Number(row[xIndex]), Number(row[yIndex])])
    .filter(([x, y]) => Number.isFinite(x) && Number.isFinite(y));
  if (!points.length) return '<p class="notice">The bounded numeric sample has no finite point pairs.</p>';
  const xs = points.map(([x]) => x);
  const ys = points.map(([, y]) => y);
  const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
  const px = (v) => 36 + (maxX === minX ? 0.5 : (v - minX) / (maxX - minX)) * 400;
  const py = (v) => 166 - (maxY === minY ? 0.5 : (v - minY) / (maxY - minY)) * 130;
  const marks = points.map(([x, y]) => `<circle cx="${px(x).toFixed(1)}" cy="${py(y).toFixed(1)}" r="2.5" fill="#38bdf8" fill-opacity=".68"/>`).join("");
  return `<svg viewBox="0 0 480 195" role="img" aria-label="Scatter plot of ${escapeHtml(xName)} and ${escapeHtml(yName)}"><path d="M34 25V168H446" fill="none" stroke="#64748b"/>${marks}</svg>
    <p class="muted">${points.length} ${sample.sampled ? "sampled" : "preview"} row pairs from a numeric preview capped at 300 rows and 20 columns · X: ${escapeHtml(xName)} · Y: ${escapeHtml(yName)}. Association does not imply causation.</p>`;
}

function completeNumericPairs(values, first, second) {
  return values.map((row) => [Number(row[first]), Number(row[second])])
    .filter(([x, y]) => Number.isFinite(x) && Number.isFinite(y));
}

function midranks(values) {
  const sorted = values.map((value, index) => ({ value, index })).sort((a, b) => a.value - b.value || a.index - b.index);
  const ranks = Array(values.length);
  for (let start = 0; start < sorted.length;) {
    let end = start + 1;
    while (end < sorted.length && sorted[end].value === sorted[start].value) end += 1;
    for (let index = start; index < end; index += 1) ranks[sorted[index].index] = (start + 1 + end) / 2;
    start = end;
  }
  return ranks;
}

function kendallTauB(xs, ys) {
  let concordant = 0, discordant = 0, tiesX = 0, tiesY = 0;
  for (let first = 0; first < xs.length; first += 1) for (let second = first + 1; second < xs.length; second += 1) {
    const dx = Math.sign(xs[first] - xs[second]), dy = Math.sign(ys[first] - ys[second]);
    if (!dx && !dy) continue;
    if (!dx) tiesX += 1;
    else if (!dy) tiesY += 1;
    else if (dx === dy) concordant += 1;
    else discordant += 1;
  }
  const denominator = Math.sqrt((concordant + discordant + tiesX) * (concordant + discordant + tiesY));
  return denominator ? (concordant - discordant) / denominator : null;
}

function categoricalAssociation(values, first, second) {
  const pairs = values.map((row) => [row[first], row[second]]).filter(([x, y]) => x != null && y != null && x !== "" && y !== "");
  if (pairs.length < 2) return { value: null, n: pairs.length, status: "Insufficient complete pairs" };
  const rows = new Map(), columns = new Map(), cells = new Map();
  for (const [x, y] of pairs) {
    const row = String(x), column = String(y), key = JSON.stringify([row, column]);
    rows.set(row, (rows.get(row) || 0) + 1); columns.set(column, (columns.get(column) || 0) + 1); cells.set(key, (cells.get(key) || 0) + 1);
  }
  if (rows.size > 20 || columns.size > 20) return { value: null, n: pairs.length, status: "Not applicable above 20 sampled categories per feature" };
  if (rows.size < 2 || columns.size < 2) return { value: null, n: pairs.length, status: "Undefined for a constant feature" };
  let chiSquare = 0;
  for (const [row, rowCount] of rows) for (const [column, columnCount] of columns) {
    const expected = rowCount * columnCount / pairs.length;
    const observed = cells.get(JSON.stringify([row, column])) || 0;
    chiSquare += (observed - expected) ** 2 / expected;
  }
  return { value: Math.sqrt(chiSquare / (pairs.length * Math.min(rows.size - 1, columns.size - 1))), n: pairs.length, status: "Available" };
}

function renderCorrelation(preview, method = "pearson") {
  const categorical = method === "association";
  const source = categorical ? preview?.ranking_sample : preview?.exploration_sample;
  const typeByName = new Map((preview?.columns || []).map((column) => [column.name, column.detected_type]));
  const names = (source?.columns || []).filter((name) => categorical ? typeByName.get(name) === "Categorical" : typeByName.get(name) === "Numeric").slice(0, MAX_CORRELATION_FEATURES);
  if (names.length < 2) return `<p class="notice">At least two ${categorical ? "categorical" : "numeric"} columns are needed for this matrix.</p>`;
  const values = (source.values || []).slice(0, method === "kendall" ? MAX_KENDALL_ROWS : MAX_SCATTER_POINTS);
  const header = names.map((name) => `<th title="${escapeHtml(name)}">${escapeHtml(name)}</th>`).join("");
  const rows = names.map((rowName) => `<tr><th>${escapeHtml(rowName)}</th>${names.map((columnName) => {
    let value, pairCount, status = "Available";
    if (categorical) ({ value, n: pairCount, status } = categoricalAssociation(values, names.indexOf(rowName), names.indexOf(columnName)));
    else {
      const pairs = completeNumericPairs(values, names.indexOf(rowName), names.indexOf(columnName));
      pairCount = pairs.length;
      const xs = pairs.map(([x]) => x), ys = pairs.map(([, y]) => y);
      if (method === "kendall") value = kendallTauB(xs, ys);
      else if (method === "spearman") {
        const xRanks = midranks(xs), yRanks = midranks(ys);
        value = correlation(xRanks.map((x, index) => [x, yRanks[index]]), 0, 1);
      }
      else value = correlation(pairs, 0, 1);
      if (value == null) status = "Undefined for insufficient observations or a constant feature";
    }
    const intensity = value == null ? 0 : Math.round(Math.abs(value) * 55);
    return `<td title="${escapeHtml(status)} · n=${pairCount}${value == null ? "" : ` · score=${number(value)}`}" style="background:rgba(${value != null && value < 0 ? "244,63,94" : "14,165,233"},${intensity / 100})">${escapeHtml(number(value, 3))}</td>`;
  }).join("")}</tr>`).join("");
  const label = categorical ? "Cramér's V" : method === "kendall" ? "Kendall tau-b" : method === "spearman" ? "Spearman rank correlation" : "Pearson correlation";
  return `<div class="table-wrap"><table><thead><tr><th></th>${header}</tr></thead><tbody>${rows}</tbody></table></div>
    <p class="muted">${label} uses at most ${values.length} ${source.sampled ? "sampled" : "preview"} rows and ${names.length} features. Each cell title reports effective complete-pair n and undefined status. ${categorical ? "Cramér's V is a categorical association measure; association does not imply causation." : "Correlation does not imply causation."}${method === "kendall" ? ` Kendall tau-b is capped at ${MAX_KENDALL_ROWS} rows because computation is quadratic.` : ""}</p>`;
}

export function renderDataExplorer(preview, options = {}) {
  if (!preview?.columns?.length) return '<p class="notice">Load a dataset preview to explore columns.</p>';
  const filter = String(options.filter || "").trim().toLocaleLowerCase();
  const matched = preview.columns.filter((column) => !filter || column.name.toLocaleLowerCase().includes(filter));
  const sortBy = options.sortBy || "name";
  const direction = options.sortDescending ? -1 : 1;
  matched.sort((left, right) => {
    const leftValue = sortBy === "missing" ? left.missing_values : sortBy === "unique" ? left.non_missing_unique_count : left.name;
    const rightValue = sortBy === "missing" ? right.missing_values : sortBy === "unique" ? right.non_missing_unique_count : right.name;
    return (typeof leftValue === "number" ? leftValue - rightValue : String(leftValue).localeCompare(String(rightValue))) * direction;
  });
  const visible = matched.slice(0, MAX_DISPLAY_COLUMNS);
  const selectedName = options.column || visible[0]?.name;
  const column = preview.columns.find((item) => item.name === selectedName) || visible[0];
  const statistics = preview.statistics?.[column?.name] || {};
  const isSupervisedTarget = column?.name === options.targetColumn;
  const task = options.task || "classification";
  const columnRows = visible.map((item) => `<tr><th dir="auto">${escapeHtml(item.name)}</th><td>${escapeHtml(item.dtype)}</td><td>${escapeHtml(item.detected_type)}</td><td>${item.missing_values} (${(Number(item.missing_ratio || 0) * 100).toFixed(1)}%)</td><td>${item.non_missing_unique_count}</td></tr>`).join("");
  const mode = options.mode || "distribution";
  const chart = mode === "box" ? renderBoxPlot(statistics)
    : mode === "scatter" ? renderScatter(preview, options.xColumn, options.yColumn)
      : ["correlation", "spearman", "kendall", "association"].includes(mode) ? renderCorrelation(preview, mode === "correlation" ? "pearson" : mode)
      : mode === "classes" ? task === "classification" && isSupervisedTarget ? renderClassDistribution(column)
          : '<p class="notice">Class counts are shown only for the selected classification target.</p>'
        : mode === "class_conditioned" ? renderFeatureByClass(preview, column?.name, options.classTarget, task)
        : statistics.kind === "numeric" ? renderHistogram(statistics)
          : renderCategories(statistics);
  const imbalance = task === "classification" && isSupervisedTarget ? column?.class_distribution : null;
  const imbalanceText = imbalance?.available === false
    ? "Class counts unavailable above 10,000 unique values."
    : imbalance?.minimum_class_count
    ? `Class counts: min ${imbalance.minimum_class_count}, max ${imbalance.maximum_class_count}, ratio ${number(imbalance.imbalance_ratio, 3)}${imbalance.truncated ? `; top 20 of ${column.non_missing_unique_count} classes shown` : ""}.`
    : "No non-missing class values.";
  const descriptive = column?.detected_type === "Numeric"
    ? `<p class="muted">Numeric full-dataset summary · valid finite ${statistics.count ?? "—"} · missing ${statistics.missing_count ?? column.missing_values} (${((statistics.missing_ratio ?? column.missing_ratio ?? 0) * 100).toFixed(1)}%) · invalid non-finite ${statistics.invalid_numeric_count ?? "—"} · zeros ${statistics.zero_count ?? "—"} · distinct ${statistics.distinct ?? column.non_missing_unique_count} · constant ${statistics.constant == null ? "undefined" : statistics.constant ? "yes" : "no"} · mean ${escapeHtml(number(statistics.mean))} · median ${escapeHtml(number(statistics.median))} · sample variance ${escapeHtml(number(statistics.variance))} · sample SD ${escapeHtml(number(statistics.std))} · population variance ${escapeHtml(number(statistics.population_variance))} · population SD ${escapeHtml(number(statistics.population_std))} · min ${escapeHtml(number(statistics.min))} · Q1 ${escapeHtml(number(statistics.q25))} · Q3 ${escapeHtml(number(statistics.q75))} · max ${escapeHtml(number(statistics.max))} · skew ${escapeHtml(number(statistics.skewness))} · excess kurtosis ${escapeHtml(number(statistics.kurtosis_excess))} · IQR outliers ${escapeHtml(statistics.outlier_count_iqr_1_5 ?? "—")}.</p>`
    : `<p class="muted">Categorical full-dataset summary · non-missing ${statistics.count ?? column.non_missing_unique_count} · missing ${statistics.missing_count ?? column.missing_values} (${((statistics.missing_ratio ?? column.missing_ratio ?? 0) * 100).toFixed(1)}%) · cardinality ${statistics.distinct ?? column.non_missing_unique_count} · constant ${statistics.constant == null ? "undefined" : statistics.constant ? "yes" : "no"} · entropy ${escapeHtml(number(statistics.entropy_bits))} bits · most frequent ${escapeHtml(statistics.most_frequent ?? "—")} · rare categories ${escapeHtml(statistics.rare_category_count ?? "—")} (count &lt; ${escapeHtml(statistics.rare_category_cutoff ?? "—")}) · ${statistics.other_count || 0} rows outside displayed top values.</p>`;
  return `<section class="space-y-3">
    <div class="grid grid-cols-2 md:grid-cols-5 gap-2 text-xs">
      <span>Rows: ${preview.total_rows}</span><span>Columns: ${preview.total_columns}</span>
      <span>Selected: ${escapeHtml(column?.name || "—")}</span><span>Missing: ${column?.missing_values ?? 0}</span>
      <span>${escapeHtml(imbalanceText)}</span>
    </div>
    ${descriptive}
    <div class="table-wrap"><table><thead><tr><th>Column</th><th>Source type</th><th>Detected</th><th>Missing</th><th>Unique</th></tr></thead><tbody>${columnRows}</tbody></table></div>
    ${matched.length > MAX_DISPLAY_COLUMNS ? `<p class="muted">Showing ${MAX_DISPLAY_COLUMNS} of ${matched.length} matching columns.</p>` : ""}
    <div class="text-xs text-slate-300">${chart}</div></section>`;
}

export function exportDataExplorerJson(preview) {
  return JSON.stringify({
    filename: preview.filename, rows: preview.total_rows, columns: preview.columns,
    statistics: preview.statistics, exploration_sample: preview.exploration_sample,
    ranking_sample: preview.ranking_sample ? { ...preview.ranking_sample, values: undefined } : undefined,
  }, null, 2);
}

export function exportDataExplorerCsv(preview) {
  const fields = ["name", "dtype", "detected_type", "missing_values", "missing_ratio", "non_missing_unique_count", "numeric_value_count", "invalid_numeric_count", "zero_count", "constant", "mean", "median", "variance", "population_variance", "std", "population_std", "skewness", "kurtosis_excess", "min", "q25", "q75", "max", "outlier_count_iqr_1_5", "imbalance_ratio", "entropy_bits", "rare_category_count", "top_values"];
  const quote = (value) => {
    let text = value == null ? "" : String(value);
    if (typeof value === "string" && /^[\s\u0000-\u001f]*[=+@-]/.test(text)) text = "'" + text;
    return `"${text.replaceAll('"', '""')}"`;
  };
  const lines = [fields.map(quote).join(",")];
  for (const column of preview.columns || []) {
    const stats = preview.statistics?.[column.name] || {};
    const values = [column.name, column.dtype, column.detected_type, column.missing_values,
      column.missing_ratio, column.non_missing_unique_count, column.numeric_value_count, stats.invalid_numeric_count,
      stats.zero_count, stats.constant, stats.mean, stats.median, stats.variance, stats.population_variance, stats.std,
      stats.population_std, stats.skewness, stats.kurtosis_excess, stats.min, stats.q25, stats.q75, stats.max, stats.outlier_count_iqr_1_5,
      column.class_distribution?.imbalance_ratio,
      stats.entropy_bits, stats.rare_category_count,
      (stats.top_values || column.class_distribution?.top_values || []).map((item) => `${item.value}:${item.count}`).join(" | ")];
    lines.push(values.map(quote).join(","));
  }
  return lines.join("\r\n");
}
