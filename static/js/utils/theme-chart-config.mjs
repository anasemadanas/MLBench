const LIGHT_CHART_COLORS = new Map([
  ["#94a3b8", "#475569"], ["#cbd5e1", "#334155"], ["#e2e8f0", "#0f172a"],
  ["#1e293b", "#cbd5e1"], ["#334155", "#cbd5e1"],
]);
export function updateRenderedChartTheme(chart, theme = globalThis.document?.documentElement?.dataset.theme) {
  if (!chart?.options) return;
  const foreground = theme === "light" ? "#475569" : "#cbd5e1";
  const grid = theme === "light" ? "#cbd5e1" : "#334155";
  for (const scale of Object.values(chart.options.scales || {})) {
    if (scale.ticks) scale.ticks.color = foreground;
    if (scale.grid) scale.grid.color = grid;
    if (scale.border) scale.border.color = grid;
  }
  if (chart.options.plugins?.legend?.labels) chart.options.plugins.legend.labels.color = foreground;
  if (chart.options.plugins?.title) chart.options.plugins.title.color = foreground;
  chart.update?.("none");
}

export function themeAwareChartConfig(config, theme = globalThis.document?.documentElement?.dataset.theme) {
  if (theme !== "light") return config;
  const visit = (value) => {
    if (typeof value === "string") return LIGHT_CHART_COLORS.get(value.toLowerCase()) || value;
    if (Array.isArray(value)) return value.map(visit);
    if (value && typeof value === "object") return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, visit(item)]));
    return value;
  };
  return visit(config);
}

export function themeAwareSvg(svg, theme = globalThis.document?.documentElement?.dataset.theme) {
  if (theme !== "light" || typeof svg !== "string") return svg;
  return svg.replaceAll('fill="#0f172a"', 'fill="#ffffff"')
    .replaceAll('fill="#e2e8f0"', 'fill="#0f172a"')
    .replaceAll('fill="#cbd5e1"', 'fill="#334155"')
    .replaceAll('fill="#94a3b8"', 'fill="#475569"')
    .replaceAll('stroke="#64748b"', 'stroke="#94a3b8"');
}
