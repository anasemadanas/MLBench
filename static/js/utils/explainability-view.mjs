const finite = (value) => Number.isFinite(Number(value)) ? Number(value) : null;

export function explanationChartSpecs(result) {
  const samples = Array.isArray(result?.samples) ? result.samples : [];
  const global = Array.isArray(result?.global_importance) ? result.global_importance : [];
  const summary = Array.isArray(result?.summary) ? result.summary : [];
  const specs = [];
  if (global.length) specs.push({ kind: "bar", title: "Global importance · mean absolute SHAP", points: global.map((item) => ({ label: String(item.name), value: finite(item.mean_abs_contribution) })).filter((item) => item.value !== null) });
  const sample = samples[0];
  if (sample?.features?.length) {
    const points = sample.features.map((item) => ({ label: String(item.name ?? item.condition), value: finite(item.contribution), featureValue: item.value })).filter((item) => item.value !== null);
    specs.push({ kind: result.method === "lime" ? "bar" : "signed", title: result.method === "lime" ? "LIME local contributions" : "SHAP local signed contributions", points });
    if (result.method === "shap") specs.push({ kind: "waterfall", title: "SHAP waterfall · baseline plus ordered contributions", points, baseline: finite(sample.baseline) ?? 0, output: finite(sample.output_value) });
  }
  if (summary.length && samples.length) {
    const points = summary.flatMap((feature) => (feature.values || []).map((value, index) => ({ label: String(feature.name), value: finite(value), featureValue: feature.feature_values?.[index] }))).filter((item) => item.value !== null);
    specs.push({ kind: "beeswarm", title: "SHAP beeswarm · contribution by feature", points });
    specs.push({ kind: "heatmap", title: "SHAP contribution heatmap · features × explained rows", features: summary });
    for (const feature of summary.slice(0, 6)) {
      const paired = (feature.values || []).map((value, index) => ({ label: String(feature.name), value: finite(value), featureValue: feature.feature_values?.[index] })).filter((item) => item.value !== null && finite(item.featureValue) !== null);
      if (paired.length >= 2) specs.push({ kind: "scatter", title: `SHAP dependence · ${String(feature.name)}`, points: paired });
    }
  }
  return specs;
}

export function explanationCsv(result) {
  const quote = (value) => `"${String(value ?? "").replaceAll('"', '""')}"`;
  const rows = [["method", "sample_index", "feature", "feature_value", "contribution", "prediction", "output_space"]];
  for (const sample of result?.samples || []) for (const feature of sample.features || []) rows.push([result.method, sample.sample_index, feature.name ?? feature.condition, feature.value, feature.contribution, sample.prediction, result.output_space]);
  return rows.map((row) => row.map(quote).join(",")).join("\r\n") + "\r\n";
}

function svgNode(name, attrs = {}, text = null) {
  const item = document.createElementNS("http://www.w3.org/2000/svg", name);
  if (name === "text" && attrs.fill === undefined) item.setAttribute("fill", "#cbd5e1");
  if (name === "line" && attrs.stroke === undefined) item.setAttribute("stroke", "#64748b");
  for (const [key, value] of Object.entries(attrs)) item.setAttribute(key, String(value));
  if (text !== null) item.textContent = String(text);
  return item;
}

function chartSvg(spec) {
  const width = 760;
  const points = spec.points || [];
  const beeswarmRows = [...new Set(points.map((point) => point.label))].length;
  const height = Math.max(190, 66 + (spec.kind === "heatmap" ? spec.features.length * 23 : spec.kind === "beeswarm" ? beeswarmRows * 30 : points.length * 25));
  const svg = svgNode("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": spec.title, class: "explanation-chart" });
  svg.append(svgNode("title", {}, spec.title));
  svg.append(svgNode("text", { x: 12, y: 22, class: "chart-title" }, spec.title));
  const left = 190, right = 725, top = 45, rowHeight = Math.max(16, Math.min(26, (height - 60) / Math.max(1, points.length)));
  const values = points.map((point) => point.value);
  const extent = Math.max(...values.map(Math.abs), 1e-12);
  const zero = spec.kind === "signed" || spec.kind === "summary" ? (left + right) / 2 : left;
  if (spec.kind === "heatmap") {
    const columns = Math.max(1, ...spec.features.map((feature) => (feature.values || []).length));
    const cellWidth = Math.min(48, (right - left) / columns);
    spec.features.forEach((feature, row) => {
      const y = top + row * 23;
      svg.append(svgNode("text", { x: 10, y: y + 13, class: "chart-label", fill: "#cbd5e1" }, String(feature.name)));
      (feature.values || []).forEach((raw, column) => {
        const value = finite(raw) ?? 0;
        const intensity = Math.round(50 + 180 * Math.abs(value) / Math.max(...spec.features.flatMap((item) => item.values || []).map(Math.abs), 1e-12));
        const color = value >= 0 ? `rgb(8,${Math.max(50, intensity)},${Math.min(255, intensity + 20)})` : `rgb(${Math.min(255, intensity + 45)},${Math.max(40, Math.round(intensity * .45))},70)`;
        svg.append(svgNode("rect", { x: left + column * cellWidth, y, width: Math.max(2, cellWidth - 2), height: 19, fill: color, rx: 2 }));
        svg.append(svgNode("title", {}, `${feature.name}, explained sample ${column + 1}: ${value}`));
      });
    });
    svg.append(svgNode("text", { x: left, y: height - 4, class: "chart-note", fill: "#cbd5e1" }, "Blue = positive contribution · orange = negative · cell value is shown on hover"));
    return svg;
  }
  if (spec.kind === "waterfall") {
    let running = spec.baseline;
    const intermediate = points.map((point) => { running += point.value; return running; });
    const allValues = [spec.baseline, ...intermediate, spec.output ?? spec.baseline];
    const min = Math.min(...allValues), max = Math.max(...allValues), span = Math.max(max - min, 1e-12);
    const scale = (value) => left + (value - min) / span * (right - left);
    let cumulative = spec.baseline;
    svg.append(svgNode("text", { x: 10, y: top + 12, class: "chart-label", fill: "#cbd5e1" }, "Baseline"));
    svg.append(svgNode("rect", { x: left, y: top, width: Math.max(2, scale(cumulative) - left), height: 17, fill: "#64748b" }));
    for (const [index, point] of points.entries()) {
      const next = cumulative + point.value; const x0 = scale(Math.min(cumulative, next)); const x1 = scale(Math.max(cumulative, next)); const y = top + (index + 1) * rowHeight;
      svg.append(svgNode("text", { x: 10, y: y + 12, class: "chart-label", fill: "#cbd5e1" }, point.label));
      svg.append(svgNode("rect", { x: x0, y, width: Math.max(2, x1 - x0), height: Math.max(4, rowHeight - 5), fill: point.value >= 0 ? "#22d3ee" : "#fb923c" })); cumulative = next;
    }
    svg.append(svgNode("text", { x: left, y: height - 4, class: "chart-note", fill: "#cbd5e1" }, `Baseline ${Number(spec.baseline).toPrecision(4)} → contribution sum ${cumulative.toPrecision(4)} → output ${spec.output == null ? "unavailable" : Number(spec.output).toPrecision(4)}`));
    return svg;
  }
  svg.append(svgNode("line", { x1: zero, x2: zero, y1: top - 8, y2: height - 10, class: "chart-axis" }));
  points.forEach((point, index) => {
    const y = top + index * rowHeight;
    svg.append(svgNode("text", { x: 10, y: y + 12, class: "chart-label" }, point.label.length > 26 ? `${point.label.slice(0, 24)}…` : point.label));
    const magnitude = Math.abs(point.value) / extent * ((right - left) / (spec.kind === "signed" || spec.kind === "summary" ? 2 : 1));
    let x = left, barWidth = magnitude;
    if (spec.kind === "signed" || spec.kind === "summary") x = point.value < 0 ? zero - magnitude : zero;
    if (spec.kind === "scatter" || spec.kind === "beeswarm") {
      const xValue = finite(point.featureValue);
      const xMin = Math.min(...spec.points.map((p) => finite(spec.kind === "scatter" ? p.featureValue : p.value) ?? 0));
      const xMax = Math.max(...spec.points.map((p) => finite(spec.kind === "scatter" ? p.featureValue : p.value) ?? 0));
      const plottedX = spec.kind === "scatter" ? xValue : point.value;
      const xPosition = left + ((plottedX ?? 0) - xMin) / Math.max(1e-12, xMax - xMin) * (right - left);
      const featureIndex = spec.kind === "beeswarm" ? [...new Set(points.map((item) => item.label))].indexOf(point.label) : 0;
      const yPosition = spec.kind === "scatter" ? top + height / 2 - point.value / extent * (height / 2 - 35) : top + featureIndex * 30 + (index % 5) * 3;
      if (spec.kind === "beeswarm" && index === points.findIndex((item) => item.label === point.label)) svg.append(svgNode("text", { x: 10, y: yPosition + 10, class: "chart-label" }, point.label));
      svg.append(svgNode("circle", { cx: xPosition, cy: yPosition + (spec.kind === "beeswarm" ? 5 : 6), r: 4, fill: point.value >= 0 ? "#22d3ee" : "#fb923c" }));
      return;
    }
    svg.append(svgNode("rect", { x, y, width: Math.max(1, barWidth), height: Math.max(4, rowHeight - 5), rx: 2, fill: point.value >= 0 ? "#22d3ee" : "#fb923c" }));
    svg.append(svgNode("text", { x: Math.min(right, Math.max(left, x + barWidth + 5)), y: y + 12, class: "chart-value" }, point.value.toPrecision(3)));
  });
  if (spec.kind === "scatter") {
    svg.append(svgNode("text", { x: left, y: height - 4, class: "chart-note" }, "Original feature value → · SHAP contribution ↑/↓ (points are explained rows)"));
  }
  return svg;
}

export function renderExplanation(host, result, onDownload) {
  host.replaceChildren();
  const heading = document.createElement("h3");
  heading.textContent = `${result.method.toUpperCase()} · ${result.explainer} · ${result.output_space}`;
  host.append(heading);
  const notes = document.createElement("p");
  notes.className = "muted";
  notes.textContent = `${result.interpretation} ${result.cached ? "Reused a cached explanation." : `Computed with ${result.prediction_rows} model-prediction rows.`}`;
  host.append(notes);
  const summary = document.createElement("div");
  summary.className = "explanation-summary";
  for (const [label, value] of [["Selected class", result.selected_class ?? "Not applicable"], ["Background rows", result.background_rows], ["Explained rows", result.explained_rows]]) {
    const card = document.createElement("div"); card.className = "explanation-stat";
    const key = document.createElement("span"); key.textContent = label;
    const val = document.createElement("strong"); val.textContent = String(value);
    card.append(key, val); summary.append(card);
  }
  host.append(summary);
  for (const sample of result.samples || []) {
    const card = document.createElement("article"); card.className = "explanation-sample";
    const title = document.createElement("h4"); title.textContent = `Source row ${sample.sample_index} · prediction ${sample.prediction} · explained output ${Number(sample.output_value).toPrecision(5)}`; card.append(title);
    if (sample.baseline !== undefined) { const baseline = document.createElement("p"); baseline.textContent = `Baseline ${Number(sample.baseline).toPrecision(5)}; signed contributions sum to the explained output within the explainer's numerical tolerance.`; card.append(baseline); }
    if (sample.local_surrogate_prediction !== undefined) { const fidelity = document.createElement("p"); fidelity.textContent = `LIME local surrogate ${Number(sample.local_surrogate_prediction).toPrecision(5)} · local R² ${sample.fidelity_r2 == null ? "unavailable" : Number(sample.fidelity_r2).toPrecision(4)}`; card.append(fidelity); }
    host.append(card);
    const table = document.createElement("table");
    const head = document.createElement("thead"); const header = document.createElement("tr");
    for (const label of ["Feature / condition", "Observed value", "Contribution"]) { const cell = document.createElement("th"); cell.textContent = label; header.append(cell); }
    head.append(header); table.append(head);
    const body = document.createElement("tbody");
    for (const feature of sample.features || []) {
      const row = document.createElement("tr");
      for (const value of [feature.name ?? feature.condition, feature.value ?? "Unavailable", Number(feature.contribution).toPrecision(5)]) { const cell = document.createElement("td"); cell.textContent = String(value); row.append(cell); }
      body.append(row);
    }
    table.append(body); host.append(table);
  }
  for (const spec of explanationChartSpecs(result)) {
    const figure = document.createElement("figure"); figure.className = "explanation-figure"; figure.append(chartSvg(spec)); host.append(figure);
  }
  const actions = document.createElement("div"); actions.className = "actions";
  for (const [label, extension, type, content] of [
    ["Export explanation JSON", "json", "application/json", JSON.stringify(result, null, 2)],
    ["Export contributions CSV", "csv", "text/csv;charset=utf-8", explanationCsv(result)],
  ]) { const button = document.createElement("button"); button.type = "button"; button.className = "button"; button.textContent = label; button.addEventListener("click", () => onDownload(`mlbench_explanation.${extension}`, content, type)); actions.append(button); }
  for (const format of ["svg", "png"]) { const button = document.createElement("button"); button.type = "button"; button.className = "button"; button.textContent = `Export charts ${format.toUpperCase()}`; button.addEventListener("click", async () => {
    const svgs = [...host.querySelectorAll("svg.explanation-chart")];
    if (format === "svg") {
      let y = 0;
      const groups = svgs.map((svg) => {
        const height = Math.ceil(svg.viewBox.baseVal.height);
        const content = new XMLSerializer().serializeToString(svg).replace(/^<svg[^>]*>|<\/svg>$/g, "");
        const group = `<g transform="translate(0 ${y})">${content}</g>`;
        y += height + 12; return group;
      });
      const totalHeight = Math.max(100, y - 12);
      onDownload("mlbench_explanation_charts.svg", `<svg xmlns="http://www.w3.org/2000/svg" width="780" height="${totalHeight}" viewBox="0 0 780 ${totalHeight}">${groups.join("")}</svg>`, "image/svg+xml;charset=utf-8");
    }
    else {
      const heights = svgs.map((svg) => Math.ceil(svg.viewBox.baseVal.height));
      const canvas = document.createElement("canvas"); canvas.width = 900; canvas.height = Math.max(250, Math.ceil(heights.reduce((sum, value) => sum + value * 900 / 760 + 12, -12)));
      const context = canvas.getContext("2d");
      if (!context) return;
      context.fillStyle = "#08111f"; context.fillRect(0, 0, canvas.width, canvas.height);
      let y = 0;
      for (let index = 0; index < svgs.length; index += 1) {
        const image = new Image(); const serialized = new XMLSerializer().serializeToString(svgs[index]).replace("<svg ", `<svg width="760" height="${heights[index]}" `);
        image.src = URL.createObjectURL(new Blob([serialized], { type: "image/svg+xml" }));
        await new Promise((resolve) => { image.onload = resolve; image.onerror = resolve; });
        if (image.naturalWidth) context.drawImage(image, 0, y, 900, heights[index] * 900 / 760);
        URL.revokeObjectURL(image.src); y += heights[index] * 900 / 760 + 12;
      }
      canvas.toBlob((blob) => blob && onDownload("mlbench_explanation_charts.png", blob, "image/png"));
    }
  }); actions.append(button); }
  host.append(actions);
  const raw = document.createElement("details"); const rawTitle = document.createElement("summary"); rawTitle.textContent = "Technical JSON"; const pre = document.createElement("pre"); pre.className = "metadata"; pre.textContent = JSON.stringify(result, null, 2); raw.append(rawTitle, pre); host.append(raw);
}
