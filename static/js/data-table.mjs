import { svgForChart } from "./utils/dashboard-charts.mjs";
import { downloadPng, downloadSvg } from "./tree-visualization-renderer.js";

const PAGE_SIZE = 100;
const MAX_INDICATOR_SCAN = 20_000;

export function escapeTableHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (character) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[character]);
}

export function safeCsvCell(value) {
  let text = value == null ? "" : String(value);
  if (typeof value === "string" && /^[\s\u0000-\u001f]*[=+@-]/.test(text)) text = `'${text}`;
  return `"${text.replaceAll('"', '""')}"`;
}

export function derivePredictionRows(rows) {
  return (rows || []).map((row) => {
    const result = { row: row.row };
    for (const [name, value] of Object.entries(row.features || {})) result[`feature:${name}`] = value;
    if (Object.hasOwn(row, "actual")) result.actual = row.actual;
    result.predicted = row.prediction;
    if (Object.hasOwn(row, "actual")) result.correct = row.actual === row.prediction;
    if (Object.hasOwn(row, "residual") && row.residual != null) result.residual = row.residual;
    if (Object.hasOwn(row, "actual") && typeof row.actual === "number" && typeof row.prediction === "number") {
      result.residual = row.actual - row.prediction;
      result.absolute_error = Math.abs(result.residual);
      result.squared_error = result.residual ** 2;
    }
    for (const [label, probability] of Object.entries(row.class_probabilities || {})) result[`P(${label})`] = probability;
    for (const [name, score] of Object.entries(row.decision_scores || {})) result[`Score(${name})`] = score;
    return result;
  });
}

function keyFor(value) { return `${typeof value}:${String(value)}`; }
function finiteNumber(value) { return value !== null && value !== undefined && value !== "" && Number.isFinite(Number(value)); }

export function tableVisualization(rows, columns, kind, xKey, yKey, groupKey = "") {
  const x = columns.find((column) => column.key === xKey), y = columns.find((column) => column.key === yKey);
  if (!x || !rows.length) return null;
  if (kind === "scatter") {
    if (!y || ![x, y].every((column) => ["numeric", "probability"].includes(column.type))) return null;
    const points = rows.slice(0, 300).filter((row) => finiteNumber(row[xKey]) && finiteNumber(row[yKey])).map((row) => ({ x: Number(row[xKey]), y: Number(row[yKey]), ...(groupKey ? { group: String(row[groupKey] ?? "Missing") } : {}) }));
    return points.length ? { kind: "scatter", id: "table-scatter", title: `${y.label} by ${x.label}`, points, count: points.length, sampled: rows.length > 300 } : null;
  }
  if (kind === "histogram") {
    if (!["numeric", "probability"].includes(x.type)) return null;
    const values = rows.map((row) => row[xKey]).filter(finiteNumber).map(Number);
    if (!values.length) return null;
    const low = Math.min(...values), high = Math.max(...values), bins = Array(20).fill(0);
    for (const value of values) bins[Math.min(19, Math.floor((value - low) / (high - low || 1) * 20))] += 1;
    return { kind: "bar", title: `${x.label} distribution (${low.toPrecision(4)} to ${high.toPrecision(4)})`, labels: bins.map((_, i) => `${(low + i * (high - low) / 20).toPrecision(4)}–${(low + (i + 1) * (high - low) / 20).toPrecision(4)}`), values: bins, count: values.length, sampled: false };
  }
  if (kind === "frequency") {
    const counts = new Map();
    for (const row of rows) { const label = row[xKey] == null || row[xKey] === "" ? "Missing" : String(row[xKey]); counts.set(label, (counts.get(label) || 0) + 1); }
    const top = [...counts].sort((a, b) => b[1] - a[1]).slice(0, 30);
    return { kind: "bar", title: `${x.label} frequencies`, labels: top.map(([label]) => label), values: top.map(([, count]) => count), count: rows.length, sampled: counts.size > top.length };
  }
  return null;
}

export function mountDataTable(host, initialOptions) {
  if (host.__mlbenchDataTable) {
    host.__mlbenchDataTable.update(initialOptions);
    return host.__mlbenchDataTable;
  }
  const state = {
    options: initialOptions, query: "", filters: new Map(), sort: null, descending: false,
    page: 0, visible: new Set(initialOptions.columns.map((column) => column.key)), ranges: new Map(),
    widths: new Map(), mode: "compact", indicators: true, selection: new Set(initialOptions.selectedIds || []), selectedCells: new Set(),
    indices: [], columnOrder: initialOptions.columns.map((column) => column.key), dragKey: null,
    visual: { open: false, kind: "frequency", x: initialOptions.columns[0]?.key, y: "", group: "", selectedOnly: false, expanded: false },
  };
  const valueFor = (row, column, index) => state.options.getValue
    ? state.options.getValue(row, column, index)
    : row?.[column.key];
  const getId = (row, index) => state.options.getRowId ? state.options.getRowId(row, index) : index;
  const getLabel = (row, index) => state.options.getRowLabel ? state.options.getRowLabel(row, index) : String(Number(index) + 1);
  const computeRanges = () => {
    state.ranges = new Map();
    const options = state.options;
    if (!state.indicators || options.rows.length > MAX_INDICATOR_SCAN) return;
    for (const column of options.columns) {
      if (column.type !== "numeric" && column.type !== "probability") continue;
      let min = Infinity, max = -Infinity;
      for (let index = 0; index < options.rows.length; index += 1) {
        const value = valueFor(options.rows[index], column, index);
        if (!finiteNumber(value)) continue;
        const number = Number(value); min = Math.min(min, number); max = Math.max(max, number);
      }
      if (min !== Infinity) state.ranges.set(column.key, [min, max]);
    }
  };
  const render = () => {
    const options = state.options;
    const columnsByKey = new Map(options.columns.map((column) => [column.key, column]));
    state.columnOrder = state.columnOrder.filter((key) => columnsByKey.has(key));
    for (const column of options.columns) if (!state.columnOrder.includes(column.key)) state.columnOrder.push(column.key);
    const columns = state.columnOrder.filter((key) => state.visible.has(key)).map((key) => columnsByKey.get(key));
    let indices = [];
    const searchable = state.query.trim().toLocaleLowerCase();
    for (let index = 0; index < options.rows.length; index += 1) {
      const row = options.rows[index];
      let keep = true;
      if (searchable) keep = options.columns.some((column) => String(valueFor(row, column, index) ?? "").toLocaleLowerCase().includes(searchable));
      if (keep) for (const [key, filter] of state.filters) {
        if (!filter) continue;
        const column = columnsByKey.get(key);
        if (column && !String(valueFor(row, column, index) ?? "").toLocaleLowerCase().includes(filter)) { keep = false; break; }
      }
      if (keep) indices.push(index);
    }
    if (state.sort && columnsByKey.has(state.sort)) {
      const column = columnsByKey.get(state.sort), direction = state.descending ? -1 : 1;
      indices.sort((left, right) => {
        const a = valueFor(options.rows[left], column, left), b = valueFor(options.rows[right], column, right);
        if (a == null && b == null) return left - right;
        if (a == null) return 1;
        if (b == null) return -1;
        const result = column.type === "numeric" || column.type === "probability"
          ? Number(a) - Number(b)
          : String(a).localeCompare(String(b), undefined, { numeric: true, sensitivity: "base" });
        return (Number.isNaN(result) ? 0 : result * direction) || left - right;
      });
    }
    state.indices = indices;
    const pageCount = Math.max(1, Math.ceil(indices.length / PAGE_SIZE));
    state.page = Math.max(0, Math.min(state.page, pageCount - 1));
    const shown = indices.slice(state.page * PAGE_SIZE, (state.page + 1) * PAGE_SIZE);
    const cell = (row, rowIndex, column) => {
      const value = valueFor(row, column, rowIndex);
      if (options.renderCell) return options.renderCell({ row, rowIndex, rowId: getId(row, rowIndex), column, value });
      if (value === null || value === undefined || value === "") return `<span class="rounded bg-amber-500/10 px-1.5 py-0.5 text-amber-300" title="Missing value">Missing</span>`;
      if (typeof value === "boolean" || column.type === "boolean") return `<span class="rounded-full px-2 py-0.5 ${value ? "bg-emerald-500/15 text-emerald-300" : "bg-slate-700 text-slate-300"}">${value ? "✓ True" : "○ False"}</span>`;
      if ((column.type === "numeric" || column.type === "probability") && finiteNumber(value)) {
        const number = Number(value), range = state.ranges.get(column.key);
        const diverging = Boolean(range && range[0] < 0 && range[1] > 0);
        const scale = diverging ? Math.max(Math.abs(range[0]), Math.abs(range[1])) : Math.max(Math.abs(range?.[0] ?? 0), Math.abs(range?.[1] ?? 0), Number.EPSILON);
        const bar = state.indicators && range && range[0] !== range[1]
          ? `<span class="relative ml-2 inline-block h-1.5 w-20 overflow-hidden rounded bg-slate-700 align-middle">${diverging ? '<span class="absolute left-1/2 top-0 h-full w-px bg-slate-300"></span>' : ""}<span class="absolute top-0 block h-full ${number < 0 ? "bg-orange-400" : column.type === "probability" ? "bg-emerald-400" : "bg-sky-400"}" style="${diverging ? `left:${number < 0 ? 50 - Math.min(50, Math.abs(number) / scale * 50) : 50}%;width:${Math.min(50, Math.abs(number) / scale * 50)}%` : `left:0;width:${Math.min(100, Math.abs(number) / scale * 100)}%`}"></span></span>` : "";
        return `<span class="font-mono" title="${escapeTableHtml(String(value))}">${escapeTableHtml(String(value))}</span>${bar}`;
      }
      const text = String(value);
      let marker = "";
      if (state.indicators && column.type === "categorical") {
        let hash = 0; for (const character of text) hash = (hash * 31 + character.charCodeAt(0)) | 0;
        marker = `<span class="mr-1.5 inline-block h-2 w-2 rounded-full" style="background:hsl(${Math.abs(hash) % 360} 65% 55%)"></span>`;
      }
      return `${marker}${escapeTableHtml(text)}`;
    };
    const visibleOptions = options.columns.map((column) => `<label class="inline-flex items-center gap-1 px-1.5 py-1 text-xs"><input type="checkbox" data-table-column="${escapeTableHtml(column.key)}" ${state.visible.has(column.key) ? "checked" : ""}>${escapeTableHtml(column.label)}</label>`).join("");
    const roleClass = (role) => ({ feature: "border-l-2 border-sky-500/50", target: "border-l-2 border-amber-400", meta: "border-l-2 border-slate-500", predicted: "border-l-2 border-violet-400", probability: "border-l-2 border-emerald-400", derived: "border-l-2 border-orange-400" })[role] || "";
    const head = columns.map((column) => {
      const width = state.widths.get(column.key) || column.width || 160;
      const sortMark = state.sort === column.key ? state.descending ? " ↓" : " ↑" : "";
      return `<th draggable="true" data-table-header="${escapeTableHtml(column.key)}" class="sticky top-0 z-20 border-b border-slate-700 bg-slate-900 px-2 py-1.5 text-left ${roleClass(column.role)}" style="width:${width}px;min-width:${width}px"><button type="button" data-table-sort="${escapeTableHtml(column.key)}" class="font-semibold">${escapeTableHtml(column.label)}${sortMark}</button><span class="ml-1 text-[10px] text-slate-500">${escapeTableHtml(column.type || "meta")}${column.role ? ` · ${escapeTableHtml(column.role)}` : ""}</span><span role="separator" aria-label="Resize ${escapeTableHtml(column.label)}" data-table-resize="${escapeTableHtml(column.key)}" class="ml-1 inline-block h-5 w-1 cursor-col-resize bg-slate-600 align-middle"></span></th>`;
    }).join("");
    const filterRow = columns.map((column) => `<th class="sticky top-9 z-10 bg-slate-900 p-1"><input data-table-filter="${escapeTableHtml(column.key)}" value="${escapeTableHtml(state.filters.get(column.key) || "")}" aria-label="Filter ${escapeTableHtml(column.label)}" class="w-full rounded border border-slate-700 bg-slate-950 px-1 py-0.5 text-[10px]"></th>`).join("");
    const idByKey = new Map();
    const body = shown.map((rowIndex, position) => {
      const row = options.rows[rowIndex], id = getId(row, rowIndex), idKey = keyFor(id), selected = state.selection.has(id) || state.selection.has(idKey);
      idByKey.set(idKey, id);
      const identity = escapeTableHtml(getLabel(row, rowIndex));
      const selectedValue = selected ? " checked" : "";
      const values = columns.map((column) => `<td data-table-cell="${idKey}" data-table-cell-column="${escapeTableHtml(column.key)}" class="border-t border-slate-800 px-2 py-1 ${roleClass(column.role)} ${state.selectedCells.has(`${idKey}|${column.key}`) ? "outline outline-1 outline-sky-400" : ""} ${state.mode === "comfortable" ? "h-10" : "h-7"}">${cell(row, rowIndex, column)}</td>`).join("");
      return `<tr class="${position % 2 ? "bg-slate-900/40" : "bg-slate-950/40"}"><td class="sticky left-0 z-10 border-t border-slate-800 bg-slate-950 px-2 py-1"><input type="checkbox" data-table-select="${escapeTableHtml(idKey)}" aria-label="Select row ${identity}"${selectedValue}></td><th class="sticky left-8 z-10 border-t border-slate-800 bg-slate-950 px-2 py-1 text-right text-slate-500">${identity}</th>${values}</tr>`;
    }).join("");
    const selectedCount = indices.reduce((count, index) => count + (state.selection.has(getId(options.rows[index], index)) || state.selection.has(keyFor(getId(options.rows[index], index))) ? 1 : 0), 0);
    const modeClass = state.mode === "comfortable" ? "h-10" : "h-7";
    host.innerHTML = `<div class="space-y-2 text-slate-200" data-table-root>${options.caption ? `<p class="text-xs text-slate-400">${escapeTableHtml(options.caption)}</p>` : ""}<div class="flex flex-wrap items-center gap-2 text-xs"><input data-table-search type="search" aria-label="Search all columns" placeholder="Search all columns" value="${escapeTableHtml(state.query)}" class="rounded border border-slate-700 bg-slate-950 px-2 py-1"><button type="button" data-table-action="select-filtered" class="rounded border border-slate-700 px-2 py-1">Select all filtered</button><button type="button" data-table-action="copy" class="rounded border border-slate-700 px-2 py-1">Copy selected rows</button><button type="button" data-table-action="copy-cells" class="rounded border border-slate-700 px-2 py-1">Copy selected cells</button><button type="button" data-table-action="export-all-csv" class="rounded border border-slate-700 px-2 py-1">All rows CSV</button><button type="button" data-table-action="export-filtered-csv" class="rounded border border-slate-700 px-2 py-1">Filtered CSV</button><button type="button" data-table-action="export-selected-csv" class="rounded border border-slate-700 px-2 py-1">Selected CSV</button><button type="button" data-table-action="export-filtered-json" class="rounded border border-slate-700 px-2 py-1">Filtered JSON</button><button type="button" data-table-action="export-selected-json" class="rounded border border-slate-700 px-2 py-1">Selected JSON</button><button type="button" data-table-action="export-all-json" class="rounded border border-slate-700 px-2 py-1">All rows JSON</button><select data-table-mode aria-label="Table density" class="rounded border border-slate-700 bg-slate-950 px-2 py-1"><option value="compact" ${state.mode === "compact" ? "selected" : ""}>Compact</option><option value="comfortable" ${state.mode === "comfortable" ? "selected" : ""}>Comfortable</option></select><label class="inline-flex items-center gap-1"><input data-table-indicators type="checkbox" ${state.indicators ? "checked" : ""}>Indicators</label><button type="button" data-table-action="reset" class="rounded border border-slate-700 px-2 py-1">Reset table</button><span>${indices.length.toLocaleString()} rows · ${selectedCount} selected</span></div>${options.rows.length > MAX_INDICATOR_SCAN ? `<p class="text-[10px] text-amber-300">Indicators are disabled for columns with more than ${MAX_INDICATOR_SCAN.toLocaleString()} rows to bound browser work.</p>` : ""}<details class="text-xs"><summary class="cursor-pointer text-slate-400">Visible columns</summary><div class="flex flex-wrap">${visibleOptions}</div></details><div class="max-h-[34rem] overflow-auto rounded border border-slate-800"><table class="w-max min-w-full border-collapse ${modeClass}"><thead><tr><th class="sticky left-0 top-0 z-30 bg-slate-900 p-1"></th><th class="sticky left-8 top-0 z-30 bg-slate-900 p-1">Row</th>${head}</tr><tr><th class="sticky left-0 top-9 z-30 bg-slate-900"></th><th class="sticky left-8 top-9 z-30 bg-slate-900"></th>${filterRow}</tr></thead><tbody>${body || `<tr><td colspan="${columns.length + 2}" class="p-4 text-center text-slate-400">No rows match the current filters.</td></tr>`}</tbody></table></div><div class="flex items-center gap-3 text-xs"><button type="button" data-table-action="previous" class="rounded border border-slate-700 px-2 py-1" ${state.page <= 0 ? "disabled" : ""}>Previous</button><span>Page ${state.page + 1} / ${pageCount} · showing ${shown.length} · row rendering capped at ${PAGE_SIZE}</span><button type="button" data-table-action="next" class="rounded border border-slate-700 px-2 py-1" ${state.page >= pageCount - 1 ? "disabled" : ""}>Next</button></div></div>`;
    if (options.visualize && columns.length && options.rows.length) {
      const visual = state.visual, root = host.querySelector("[data-table-root]");
      const switcher = document.createElement("div"); switcher.className = "flex gap-2 text-xs";
      switcher.innerHTML = `<button type="button" data-visual-mode="table" aria-pressed="${!visual.open}">Table</button><button type="button" data-visual-mode="chart" aria-pressed="${visual.open}">Visualize</button>`;
      root.prepend(switcher);
      host.querySelector("table").parentElement.classList.toggle("hidden", visual.open);
      for (const button of switcher.querySelectorAll("button")) button.addEventListener("click", () => { visual.open = button.dataset.visualMode === "chart"; render(); });
      if (visual.open) {
        const panel = document.createElement("section"); panel.className = `min-w-0 rounded border border-slate-700 p-3 ${visual.expanded ? "fixed inset-4 z-50 overflow-auto bg-slate-950 shadow-2xl" : ""}`;
        const numeric = columns.filter((column) => ["numeric", "probability"].includes(column.type));
        if (!columns.some((column) => column.key === visual.x)) visual.x = columns[0].key;
        if (!numeric.some((column) => column.key === visual.y)) visual.y = numeric.find((column) => column.key !== visual.x)?.key || numeric[0]?.key || "";
        const choices = (items, chosen) => items.map((column) => `<option value="${escapeTableHtml(column.key)}" ${column.key === chosen ? "selected" : ""}>${escapeTableHtml(column.label)}</option>`).join("");
        panel.innerHTML = `<div class="flex flex-wrap items-center gap-2 text-xs"><label>Chart <select data-visual-kind><option value="frequency" ${visual.kind === "frequency" ? "selected" : ""}>Frequencies</option><option value="histogram" ${visual.kind === "histogram" ? "selected" : ""} ${numeric.length ? "" : "disabled"}>Histogram</option><option value="scatter" ${visual.kind === "scatter" ? "selected" : ""} ${numeric.length >= 2 ? "" : "disabled"}>Scatter</option></select></label><label>X / column <select data-visual-x>${choices(visual.kind === "frequency" ? columns : numeric, visual.x)}</select></label>${visual.kind === "scatter" ? `<label>Y <select data-visual-y>${choices(numeric, visual.y)}</select></label><label>Color <select data-visual-group><option value="">None</option>${choices(columns.filter((column) => ["categorical", "boolean"].includes(column.type)), visual.group)}</select></label>` : ""}<label><input type="checkbox" data-visual-selected ${visual.selectedOnly ? "checked" : ""}>Selected rows only</label><button type="button" data-visual-expand>${visual.expanded ? "Close expanded view" : "Expand"}</button><button type="button" data-visual-reset>Reset</button></div><div data-visual-output class="mt-3 min-w-0 overflow-auto"></div>`;
        root.append(panel);
        const chosenIndices = visual.selectedOnly ? indices.filter((index) => state.selection.has(getId(options.rows[index], index)) || state.selection.has(keyFor(getId(options.rows[index], index)))) : indices;
        const limited = chosenIndices.slice(0, 20_000);
        const chartKeys = visual.kind === "scatter" ? [visual.x, visual.y, ...(visual.group ? [visual.group] : [])] : [visual.x];
        const projected = limited.map((index) => Object.fromEntries(chartKeys.map((key) => [key, valueFor(options.rows[index], columnsByKey.get(key), index)])));
        const definition = tableVisualization(projected, columns, visual.kind, visual.x, visual.y, visual.group);
        const output = panel.querySelector("[data-visual-output]");
        if (definition) {
          const chart = document.createElement("div"); chart.innerHTML = svgForChart(definition);
          chart.querySelector("svg").classList.add("block", "w-full", "h-auto", "min-w-[520px]"); output.append(chart);
          const note = document.createElement("p"); note.className = "text-xs text-slate-400";
          note.textContent = `${visual.selectedOnly ? "Selected" : "Filtered"} rows: ${chosenIndices.length}; plotted: ${definition.count}${chosenIndices.length > limited.length || definition.sampled ? " (bounded sample / top categories)" : ""}. Row values and exports retain original precision.`; output.append(note);
          if (definition.kind === "bar") { const labels = document.createElement("p"); labels.className = "max-h-24 overflow-auto text-xs text-slate-300"; labels.textContent = definition.labels.map((label, i) => `${label}: ${definition.values[i]}`).join(" · "); output.append(labels); }
          for (const [label, run] of [["SVG", () => downloadSvg(chart.querySelector("svg"), "table-chart.svg")], ["PNG", () => downloadPng(chart.querySelector("svg"), "table-chart.png")]]) {
            const button = document.createElement("button"); button.type = "button"; button.textContent = `Export ${label}`;
            button.addEventListener("click", async () => { try { await run(); } catch (error) { options.onStatus?.(error.message); } }); output.append(button);
          }
        } else output.textContent = "No finite values are available for this chart and row selection.";
        for (const [selector, apply] of [["[data-visual-kind]", (value) => { visual.kind = value; visual.x = visual.kind === "frequency" ? columns[0].key : numeric[0]?.key; }], ["[data-visual-x]", (value) => { visual.x = value; }], ["[data-visual-y]", (value) => { visual.y = value; }], ["[data-visual-group]", (value) => { visual.group = value; }]]) panel.querySelector(selector)?.addEventListener("change", (event) => { apply(event.target.value); render(); });
        panel.querySelector("[data-visual-selected]").addEventListener("change", (event) => { visual.selectedOnly = event.target.checked; render(); });
        panel.querySelector("[data-visual-expand]").addEventListener("click", () => { visual.expanded = !visual.expanded; render(); });
        panel.querySelector("[data-visual-reset]").addEventListener("click", () => { state.visual = { open: false, kind: "frequency", x: columns[0].key, y: "", group: "", selectedOnly: false, expanded: false }; render(); });
      }
    }
    host.querySelector("[data-table-search]").addEventListener("input", (event) => { state.query = event.target.value; state.page = 0; clearTimeout(state.timer); state.timer = setTimeout(render, 120); });
    host.querySelectorAll("[data-table-filter]").forEach((input) => input.addEventListener("input", () => { state.filters.set(input.dataset.tableFilter, input.value.toLocaleLowerCase()); state.page = 0; clearTimeout(state.timer); state.timer = setTimeout(render, 120); }));
    host.querySelectorAll("[data-table-sort]").forEach((button) => button.addEventListener("click", () => { if (state.sort === button.dataset.tableSort) state.descending = !state.descending; else { state.sort = button.dataset.tableSort; state.descending = false; } state.page = 0; render(); }));
    host.querySelectorAll("[data-table-column]").forEach((checkbox) => checkbox.addEventListener("change", () => { checkbox.checked ? state.visible.add(checkbox.dataset.tableColumn) : state.visible.delete(checkbox.dataset.tableColumn); render(); }));
    host.querySelector("[data-table-mode]").addEventListener("change", (event) => { state.mode = event.target.value; render(); });
    host.querySelector("[data-table-indicators]").addEventListener("change", (event) => { state.indicators = event.target.checked; computeRanges(); render(); });
    host.querySelectorAll("[data-table-resize]").forEach((handle) => handle.addEventListener("pointerdown", (event) => {
      event.preventDefault(); const key = handle.dataset.tableResize, startX = event.clientX, startWidth = state.widths.get(key) || columnsByKey.get(key)?.width || 160;
      const move = (next) => { state.widths.set(key, Math.max(80, Math.min(480, startWidth + next.clientX - startX))); };
      const up = () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); render(); };
      window.addEventListener("pointermove", move); window.addEventListener("pointerup", up, { once: true });
    }));
    host.querySelectorAll("[data-table-header]").forEach((header) => {
      header.addEventListener("dragstart", () => { state.dragKey = header.dataset.tableHeader; });
      header.addEventListener("dragover", (event) => event.preventDefault());
      header.addEventListener("drop", (event) => { event.preventDefault(); const target = header.dataset.tableHeader; if (!state.dragKey || state.dragKey === target) return; const from = state.columnOrder.indexOf(state.dragKey), to = state.columnOrder.indexOf(target); state.columnOrder.splice(from, 1); state.columnOrder.splice(to, 0, state.dragKey); state.dragKey = null; render(); });
    });
    host.querySelectorAll("[data-table-select]").forEach((input) => input.addEventListener("change", () => {
      const id = idByKey.get(input.dataset.tableSelect) ?? input.dataset.tableSelect;
      if (input.checked) state.selection.add(id); else { state.selection.delete(id); state.selection.delete(input.dataset.tableSelect); }
      options.onSelectionChange?.(new Set(state.selection));
      render();
    }));
    host.querySelector('[data-table-action="previous"]').addEventListener("click", () => { state.page = Math.max(0, state.page - 1); render(); });
    host.querySelector('[data-table-action="next"]').addEventListener("click", () => { state.page += 1; render(); });
    host.querySelector('[data-table-action="select-filtered"]').addEventListener("click", () => { for (const index of indices) state.selection.add(getId(options.rows[index], index)); options.onSelectionChange?.(new Set(state.selection)); render(); });
    host.querySelector('[data-table-action="copy"]').addEventListener("click", async () => {
      const selected = indices.filter((index) => state.selection.has(getId(options.rows[index], index)) || state.selection.has(keyFor(getId(options.rows[index], index))));
      const text = [columns.map((column) => column.label), ...selected.map((index) => columns.map((column) => valueFor(options.rows[index], column, index) ?? ""))].map((row) => row.join("\t")).join("\r\n");
      try { await navigator.clipboard.writeText(text); options.onStatus?.("Copied selected rows locally."); } catch { options.onStatus?.("Clipboard access is unavailable. Select the table text and copy it manually."); }
    });
    host.querySelectorAll("[data-table-cell]").forEach((cellElement) => cellElement.addEventListener("click", (event) => {
      if (event.target.closest("input, select, button, textarea")) return;
      const id = cellElement.dataset.tableCell, key = cellElement.dataset.tableCellColumn, cellKey = `${id}|${key}`;
      if (!event.ctrlKey && !event.metaKey) state.selectedCells.clear();
      if (state.selectedCells.has(cellKey)) state.selectedCells.delete(cellKey); else state.selectedCells.add(cellKey);
      render();
    }));
    host.querySelector('[data-table-action="copy-cells"]').addEventListener("click", async () => {
      const selected = [];
      for (const id of state.indices) {
        const row = options.rows[id], rowKey = keyFor(getId(row, id));
        for (const column of columns) if (state.selectedCells.has(`${rowKey}|${column.key}`)) selected.push(valueFor(row, column, id) ?? "");
      }
      try { await navigator.clipboard.writeText(selected.join("\t")); options.onStatus?.("Copied selected cells locally."); } catch { options.onStatus?.("Clipboard access is unavailable. Select the highlighted cells and copy them manually."); }
    });
    for (const [action, mode] of [["export-all-csv", "all-csv"], ["export-filtered-csv", "filtered-csv"], ["export-selected-csv", "selected-csv"], ["export-filtered-json", "filtered-json"], ["export-selected-json", "selected-json"], ["export-all-json", "all-json"]]) {
      host.querySelector(`[data-table-action="${action}"]`).addEventListener("click", () => {
      const chosen = mode.startsWith("all-") ? options.rows.map((_, index) => index) : mode.startsWith("selected") ? options.rows.map((_, index) => index).filter((index) => state.selection.has(getId(options.rows[index], index)) || state.selection.has(keyFor(getId(options.rows[index], index)))) : indices;
        const records = chosen.map((index) => Object.fromEntries(columns.map((column) => [column.key, valueFor(options.rows[index], column, index)])));
        const content = mode.endsWith("json") ? JSON.stringify(records, null, 2) : [columns.map((column) => safeCsvCell(column.label)).join(","), ...records.map((record) => columns.map((column) => safeCsvCell(record[column.key])).join(","))].join("\r\n");
        const link = document.createElement("a"), url = URL.createObjectURL(new Blob([content], { type: mode.endsWith("json") ? "application/json;charset=utf-8" : "text/csv;charset=utf-8" }));
        link.href = url; link.download = mode.endsWith("json") ? "table_rows.json" : "table_rows.csv"; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
      });
    }
    host.querySelector('[data-table-action="reset"]').addEventListener("click", () => {
      state.query = ""; state.filters.clear(); state.sort = null; state.descending = false; state.page = 0;
      state.visible = new Set(options.columns.map((column) => column.key)); state.columnOrder = options.columns.map((column) => column.key); state.widths.clear(); state.mode = "compact"; state.indicators = true; computeRanges(); render();
    });
  };
  const controller = {
    update(options) {
      state.options = options;
      computeRanges();
      state.selection = new Set(options.selectedIds || state.selection);
      const nextKeys = new Set(options.columns.map((column) => column.key));
      state.visible = new Set([...state.visible].filter((key) => nextKeys.has(key)));
      for (const key of nextKeys) if (!state.columnOrder.includes(key)) { state.columnOrder.push(key); state.visible.add(key); }
      render();
    },
    getSelection() { return new Set(state.selection); },
    render,
  };
  host.__mlbenchDataTable = controller;
  computeRanges();
  render();
  return controller;
}
