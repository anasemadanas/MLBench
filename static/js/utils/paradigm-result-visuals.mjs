const finite = (value) => typeof value === "number" && Number.isFinite(value);
const esc = (value) => String(value ?? "").replace(/[&<>\"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" })[c]);
const numeric = (values) => Array.isArray(values) ? values.filter((value) => typeof value === "number" && Number.isFinite(value)) : [];
const svg = (label, body, height = 190) => `<svg viewBox="0 0 640 ${height}" role="img" aria-label="${esc(label)}" class="w-full rounded-lg bg-slate-950 p-2"><text x="12" y="18" fill="#e2e8f0" font-size="13">${esc(label)}</text>${body}</svg>`;

function lineChart(title, values, color = "#38bdf8", height = 250) {
  const data = numeric(values).slice(0, 500); if (data.length < 2) return "";
  const lo = Math.min(...data), hi = Math.max(...data), span = hi - lo || 1;
  const baseline = height - 48;
  const points = data.map((v, i) => `${40 + i * 572 / (data.length - 1)},${baseline - (v - lo) * (baseline - 38) / span}`).join(" ");
  return svg(title, `<line x1="40" y1="${baseline}" x2="612" y2="${baseline}" stroke="#475569"/><polyline points="${points}" fill="none" stroke="${color}" stroke-width="2.5"/><text x="40" y="${height - 22}" fill="#94a3b8" font-size="11">${data.length} retained values · min ${lo.toPrecision(4)} · max ${hi.toPrecision(4)}</text>`, height);
}

function scatter(title, values, labels = []) {
  if (!Array.isArray(values) || values.length < 2) return "";
  const rows = values.slice(0, 400).filter((row) => Array.isArray(row) && finite(Number(row[0])) && finite(Number(row[1])));
  if (!rows.length) return "";
  const xs = rows.map((r) => Number(r[0])), ys = rows.map((r) => Number(r[1]));
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const body = rows.map((r, i) => {
    const x = 32 + (Number(r[0]) - x0) * 576 / (x1 - x0 || 1), y = 158 - (Number(r[1]) - y0) * 120 / (y1 - y0 || 1);
    const hue = labels[i] === -1 ? "#fb923c" : `hsl(${(Number(labels[i] ?? i % 8) * 67 + 195) % 360} 78% 60%)`;
    return `<circle cx="${x.toFixed(2)}" cy="${y.toFixed(2)}" r="3" fill="${hue}"><title>Retained point ${i + 1}; label ${esc(labels[i] ?? "unavailable")}</title></circle>`;
  }).join("");
  return svg(title, `${body}<text x="30" y="178" fill="#94a3b8" font-size="10">First two retained dimensions · ${rows.length}${values.length > rows.length ? " of " + values.length + " points" : " points"}</text>`);
}

function heatmap(title, matrix) {
  if (!Array.isArray(matrix) || !matrix.length || !Array.isArray(matrix[0])) return "";
  const rows = matrix.slice(0, 20), cols = Math.min(24, ...rows.map((r) => Array.isArray(r) ? r.length : 0));
  if (!cols) return "";
  const values = rows.flatMap((r) => numeric(r.slice(0, cols))), max = Math.max(1e-12, ...values.map(Math.abs));
  const cw = Math.min(28, 544 / cols), ch = 26, height = 84 + rows.length * ch;
  const marks = rows.flatMap((row, ri) => row.slice(0, cols).map((value, ci) => {
    if (!finite(Number(value))) return "";
    const v = Number(value), intensity = Math.round(Math.abs(v) / max * 150);
    const fill = v < 0 ? `rgb(${130 + intensity},${75 + Math.floor(intensity / 2)},45)` : `rgb(35,${85 + Math.floor(intensity / 2)},${120 + intensity}`;
    return `<rect x="${72 + ci * cw}" y="${34 + ri * ch}" width="${cw - 1}" height="${ch - 1}" fill="${fill}"><title>state ${ri}, action ${ci}: ${v.toPrecision(4)}</title></rect>`;
  })).join("");
  const states = rows.map((_, i) => `<text x="4" y="${51 + i * ch}" fill="#cbd5e1" font-size="11">State ${i}</text>`).join("");
  const actions = Array.from({ length: cols }, (_, i) => `<text x="${72 + i * cw + cw / 2}" y="${30 + rows.length * ch + 18}" text-anchor="middle" fill="#cbd5e1" font-size="9">${i}</text>`).join("");
  return svg(title, `${states}${marks}${actions}<text x="72" y="${height - 12}" fill="#94a3b8" font-size="11">Action indices · positive blue · negative orange · ${rows.length} of ${matrix.length} states</text>`, height);
}

function histogram(title, values) {
  const data = numeric(values).slice(0, 10000); if (data.length < 2) return "";
  const lo = Math.min(...data), hi = Math.max(...data), bins = Array(20).fill(0);
  data.forEach((v) => bins[Math.min(19, Math.floor((v - lo) / (hi - lo || 1) * 20))]++);
  const peak = Math.max(...bins, 1), bw = 570 / bins.length;
  return svg(title, `${bins.map((n, i) => `<rect x="${34 + i * bw}" y="${158 - n / peak * 125}" width="${bw - 2}" height="${n / peak * 125}" fill="#38bdf8"><title>${n} values</title></rect>`).join("")}<text x="34" y="178" fill="#94a3b8" font-size="10">${data.length} retained scores · range ${lo.toPrecision(4)} to ${hi.toPrecision(4)}</text>`);
}

export function paradigmVisuals(model) {
  if (!model || model.status !== "success") return [];
  const d = model.details || {}, m = model.metrics || {}, charts = [];
  const points = d.visualization_points;
  const labels = d.labels;
  if (Array.isArray(points)) charts.push(scatter(d.anomaly_scores ? "Anomaly points (orange labels are noise/outliers)" : "Retained data in two dimensions", points, labels));
  if (Array.isArray(d.anomaly_scores)) charts.push(histogram("Anomaly score distribution", d.anomaly_scores));
  if (Array.isArray(d.transformed_values)) charts.push(scatter("Dimensionality reduction embedding", d.transformed_values));
  if (Array.isArray(d.pretraining?.embeddings)) charts.push(scatter("Self-supervised learned representation", d.pretraining.embeddings));
  const losses = d.pretraining?.loss_history;
  if (Array.isArray(losses)) charts.push(lineChart("Self-supervised training loss", losses));
  const rewards = d.moving_average_rewards || d.episode_rewards;
  if (Array.isArray(rewards)) charts.push(lineChart("Reinforcement reward progression", rewards, "#34d399", 320));
  if (Array.isArray(d.q_table)) charts.push(heatmap("Retained Q-table", d.q_table));
  if (Array.isArray(d.confusion_matrix)) {
    const matrix = d.confusion_matrix.slice(0, 12).map((row) => Array.isArray(row) ? row.slice(0, 12) : []);
    const size = Math.min(12, ...matrix.map((row) => row.length));
    if (size > 0) {
      const peak = Math.max(1, ...matrix.flat().filter((v) => typeof v === "number" && Number.isFinite(v)));
      const cell = Math.min(28, 520 / size);
      const body = matrix.slice(0, size).flatMap((row, ri) => row.slice(0, size).map((value, ci) => {
        if (!finite(value)) return "";
        const intensity = Math.round(170 * value / peak);
        return `<rect x="${90 + ci * cell}" y="${32 + ri * cell}" width="${cell - 1}" height="${cell - 1}" fill="rgb(25,${75 + Math.floor(intensity / 2)},${110 + intensity})"><title>actual ${esc(d.labels?.[ri] ?? ri)}, predicted ${esc(d.labels?.[ci] ?? ci)}: ${value}</title></rect><text x="${90 + ci * cell + cell / 2}" y="${48 + ri * cell}" text-anchor="middle" fill="#fff" font-size="9">${value}</text>`;
      })).join("");
      charts.push(svg("Retained confusion matrix", `${body}<text x="12" y="178" fill="#94a3b8" font-size="10">Rows: actual · columns: predicted</text>`));
    }
  }
  if (Array.isArray(d.predictions) && Array.isArray(d.actual)) {
    const rows = d.predictions.slice(0, 400).flatMap((value, index) => typeof value === "number" && Number.isFinite(value) && typeof d.actual[index] === "number" && Number.isFinite(d.actual[index]) ? [[d.actual[index], value]] : []);
    charts.push(scatter("Actual versus predicted (retained evaluation rows)", rows));
  }
  if (Array.isArray(d.downstream_evaluation?.details?.predictions) && Array.isArray(d.downstream_evaluation.details.actual)) {
    const detail = d.downstream_evaluation.details;
    const rows = detail.predictions.slice(0, 400).flatMap((value, index) => typeof value === "number" && Number.isFinite(value) && typeof detail.actual[index] === "number" && Number.isFinite(detail.actual[index]) ? [[detail.actual[index], value]] : []);
    charts.push(scatter("Downstream actual versus predicted", rows));
  }
  const explained = m.explained_variance_ratio;
  if (Array.isArray(explained)) charts.push(lineChart("PCA explained variance ratio", explained, "#a78bfa"));
  const counts = new Map();
  if (Array.isArray(labels)) labels.forEach((label) => counts.set(String(label), (counts.get(String(label)) || 0) + 1));
  if (counts.size) {
    const entries = [...counts], max = Math.max(...entries.map(([, n]) => n));
    charts.push(svg("Cluster / predicted-label sizes", `${entries.slice(0, 20).map(([label, n], i) => `<text x="12" y="${40 + i * 24}" fill="#cbd5e1" font-size="11">${esc(label)}</text><rect x="120" y="${26 + i * 24}" width="${Math.max(2, 470 * n / max)}" height="16" fill="${label === "-1" ? "#fb923c" : "#38bdf8"}"><title>${n} rows</title></rect><text x="598" y="${39 + i * 24}" fill="#e2e8f0" font-size="10">${n}</text>`).join("")}`, Math.max(100, 54 + Math.min(20, entries.length) * 24)));
  }
  return charts.filter(Boolean);
}
