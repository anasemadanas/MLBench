const THEME_KEY = "mlbench.theme.preference.v1";
const values = new Set(["dark", "light", "system"]);

export function resolveThemePreference(preference, systemIsDark = true) {
  const selected = values.has(preference) ? preference : "dark";
  return selected === "system" ? (systemIsDark ? "dark" : "light") : selected;
}

export function createThemeState({ root = globalThis.document?.documentElement, storage } = {}) {
  if (storage === undefined && globalThis.document) { try { storage = globalThis.localStorage; } catch { storage = null; } }
  let preference = "dark";
  try { const saved = storage?.getItem(THEME_KEY); if (values.has(saved)) preference = saved; }
  catch { /* Theme works without browser storage. */ }
  let systemIsDark = globalThis.matchMedia?.("(prefers-color-scheme: dark)")?.matches ?? true;
  function apply() {
    const resolved = resolveThemePreference(preference, systemIsDark);
    if (root) { root.dataset.theme = resolved; root.dataset.themePreference = preference; }
    globalThis.document?.querySelectorAll?.("[data-theme-choice]").forEach((control) => { control.value = preference; });
    globalThis.window?.dispatchEvent?.(new CustomEvent("mlbench-theme-change", { detail: { theme: resolved, preference } }));
    return resolved;
  }
  return Object.freeze({
    current: () => preference,
    apply,
    choose(value) {
      preference = values.has(value) ? value : "dark";
      try { storage?.setItem(THEME_KEY, preference); } catch { /* In-memory preference still applies. */ }
      return apply();
    },
    systemChanged(isDark) { systemIsDark = Boolean(isDark); return preference === "system" ? apply() : root?.dataset.theme; },
  });
}

const themeState = createThemeState();
export function initializeThemeControl(host) {
  if (host && !host.querySelector("[data-theme-choice]")) {
    const label = document.createElement("label");
    label.className = "mlbench-theme-control";
    label.innerHTML = '<span>Theme</span><select data-theme-choice aria-label="Color theme"><option value="dark">Dark</option><option value="light">Light</option><option value="system">System</option></select>';
    host.append(label);
    label.querySelector("select").addEventListener("change", (event) => themeState.choose(event.target.value));
  }
  themeState.apply();
}
const systemMedia = globalThis.matchMedia?.("(prefers-color-scheme: dark)");
if (systemMedia?.addEventListener) systemMedia.addEventListener("change", (event) => themeState.systemChanged(event.matches));
else systemMedia?.addListener?.((event) => themeState.systemChanged(event.matches));
