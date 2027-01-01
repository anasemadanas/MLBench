import assert from "node:assert/strict";
import test from "node:test";
import { readFile, readdir } from "node:fs/promises";
import { createThemeState, resolveThemePreference } from "../static/js/theme.mjs";
import { themeAwareChartConfig, themeAwareSvg, updateRenderedChartTheme } from "../static/js/utils/theme-chart-config.mjs";

const root = () => ({ dataset: {} });

test("dark remains the default and light/dark/system resolve correctly", () => {
  assert.equal(resolveThemePreference(undefined, false), "dark");
  assert.equal(resolveThemePreference("light", true), "light");
  assert.equal(resolveThemePreference("dark", false), "dark");
  assert.equal(resolveThemePreference("system", true), "dark");
  assert.equal(resolveThemePreference("system", false), "light");
});

test("theme choice persists locally and System responds to OS changes", () => {
  const saved = new Map([["mlbench.theme.preference.v1", "light"]]);
  const storage = { getItem: (key) => saved.get(key), setItem: (key, value) => saved.set(key, value) };
  const html = root();
  const state = createThemeState({ root: html, storage });
  assert.equal(state.apply(), "light");
  assert.equal(html.dataset.themePreference, "light");
  assert.equal(state.choose("system"), "dark");
  assert.equal(saved.get("mlbench.theme.preference.v1"), "system");
  assert.equal(state.systemChanged(false), "light");
  assert.equal(html.dataset.themePreference, "system");
  assert.equal(state.choose("dark"), "dark");
  assert.equal(state.systemChanged(false), "dark");
});

test("stored theme refresh keeps effective theme and selectors synchronized", () => {
  const saved = new Map([["mlbench.theme.preference.v1", "dark"]]);
  const storage = { getItem: (key) => saved.get(key), setItem: (key, value) => saved.set(key, value) };
  const html = root();
  const selector = { value: "dark" };
  const document = { documentElement: html, querySelectorAll: () => [selector] };
  const state = createThemeState({ root: html, storage, document, target: null });
  state.apply();
  saved.set("mlbench.theme.preference.v1", "light");
  assert.equal(state.refresh(), "light");
  assert.equal(html.dataset.theme, "light");
  assert.equal(html.dataset.themePreference, "light");
  assert.equal(selector.value, "light");
  saved.set("mlbench.theme.preference.v1", "system");
  assert.equal(state.refresh(), resolveThemePreference("system", globalThis.matchMedia?.("(prefers-color-scheme: dark)")?.matches ?? true));
  assert.equal(html.dataset.themePreference, "system");
  assert.equal(selector.value, "system");
});

test("chart theme updates keep the data palette and improve axis contrast", () => {
  const source = { options: { scales: { x: { ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } } } }, data: { datasets: [{ backgroundColor: "#38bdf8" }] } };
  const light = themeAwareChartConfig(source, "light");
  assert.equal(light.options.scales.x.ticks.color, "#475569");
  assert.equal(light.options.scales.x.grid.color, "#cbd5e1");
  assert.equal(light.data.datasets[0].backgroundColor, "#38bdf8");
  assert.equal(source.options.scales.x.ticks.color, "#94a3b8");
  const svg = themeAwareSvg('<svg><rect fill="#0f172a"/><text fill="#e2e8f0">Metric</text></svg>', "light");
  assert.match(svg, /fill="#ffffff"/);
  assert.match(svg, /fill="#0f172a">Metric/);
});

test("dashboard theme updates rendered chart styles without replacing chart data", () => {
  const data = { datasets: [{ data: [3, 7] }] };
  const chart = { data, options: { scales: { x: { ticks: {}, grid: {}, border: {} } }, plugins: { legend: { labels: {} } } }, updates: [], update(mode) { this.updates.push(mode); } };
  updateRenderedChartTheme(chart, "light");
  assert.equal(chart.data, data);
  assert.deepEqual(chart.data.datasets[0].data, [3, 7]);
  assert.equal(chart.options.scales.x.ticks.color, "#475569");
  assert.equal(chart.options.scales.x.grid.color, "#cbd5e1");
  assert.equal(chart.options.plugins.legend.labels.color, "#475569");
  assert.deepEqual(chart.updates, ["none"]);
});

test("theme control has no API dependency and every page loads prepaint state plus shared tokens", async () => {
  const files = (await readdir(new URL("../static/", import.meta.url))).filter((name) => name.endsWith(".html"));
  for (const name of files) {
    const html = await readFile(new URL(`../static/${name}`, import.meta.url), "utf8");
    assert.match(html, /mlbench\.theme\.preference\.v1/, `${name} must set theme before paint`);
    assert.match(html, /\/css\/theme\.css/, `${name} must load shared theme tokens`);
    assert.equal(html.match(/mlbench\.theme\.preference\.v1/g)?.length, 1, `${name} must not reset theme during body parsing`);
    assert.match(html, /\/js\/top-navigation\.mjs/, `${name} must use the shared selector and theme controller`);
  }
  const navigation = await readFile(new URL("../static/js/top-navigation.mjs", import.meta.url), "utf8");
  const theme = await readFile(new URL("../static/js/theme.mjs", import.meta.url), "utf8");
  const styles = await readFile(new URL("../static/css/theme.css", import.meta.url), "utf8");
  const components = await readFile(new URL("../static/css/components.css", import.meta.url), "utf8");
  assert.match(navigation, /initializeThemeControl/);
  assert.match(theme, /mlbench\.theme\.preference\.v1/);
  assert.match(theme, /data-theme-choice/);
  assert.doesNotMatch(theme, /fetch\s*\(|XMLHttpRequest/);
  assert.match(styles, /prefers-reduced-motion/);
  assert.match(styles, /data-theme="light"/);
  assert.match(components, /cost-option--elevated[^}]*var\(--warning-color\)/);
  assert.match(components, /cost-option--high[^}]*var\(--danger-color\)/);
  assert.match(components, /\.cost-option\{[^}]*border:1px solid var\(--border-color\)/);
  assert.match(styles, /max-width: 760px/);
  assert.match(styles, /max-width: 420px/);
  assert.match(theme, /addEventListener\?\.\("storage"/);
  assert.match(theme, /addEventListener\?\.\("pageshow"/);
});
