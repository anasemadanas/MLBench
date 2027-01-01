let accountPromise;
export function clearAccountSessionState() {
  try {
    if (typeof sessionStorage !== "undefined") for (const key of ["mlbench.dashboard.current-results.v1", "mlbench.dashboard.current-result-error.v1",
      "mlbench.dashboard.selected-experiments.v1", "mlbench.statistical.selected-experiments.v1",
      "mlbench.model-manager.draft.v1", "mlbench.advisor.previous-supervised.v1",
      "mlbench.knowledge.algorithm-catalog.v1", "mlbench.knowledge.registry-count.v1", "mlbench.knowledge.algorithm-catalog-updated-at.v1"]) sessionStorage.removeItem(key);
    if (typeof sessionStorage !== "undefined") for (const key of Object.keys(sessionStorage)) {
      if (key.startsWith("mlbench.advisor.previous.")) sessionStorage.removeItem(key);
    }
    if (typeof localStorage !== "undefined") for (const key of Object.keys(localStorage)) {
      if (key.startsWith("mlBenchmark")) localStorage.removeItem(key);
    }
  } catch { /* Storage can be disabled; server ownership remains authoritative. */ }
}
if (typeof window !== "undefined") window.addEventListener("storage", (event) => {
  if (event.key === "mlbench.auth.changed") { clearAccountSessionState(); location.reload(); }
});

export function accountInfo() {
  if (!accountPromise) accountPromise = fetch("/api/auth/me", { credentials: "same-origin" })
    .then(async (response) => {
      if (!response.ok) throw new Error("Account session is unavailable. Refresh this page.");
      const info = await response.json();
      if (typeof sessionStorage !== "undefined") {
        const previous = sessionStorage.getItem("mlbench.auth.scope");
        if (previous && previous !== info.storage_namespace) clearAccountSessionState();
        sessionStorage.setItem("mlbench.auth.scope", info.storage_namespace);
      }
      return info;
    }).catch((error) => { accountPromise = null; throw error; });
  return accountPromise;
}

export function csrfToken() {
  const value = typeof document === "undefined" ? "" : document.cookie.split("; ")
    .find((part) => part.startsWith("mlbench_csrf="));
  return value ? decodeURIComponent(value.slice("mlbench_csrf=".length)) : "";
}

export async function csrfFetch(url, options = {}) {
  const method = String(options.method || "GET").toUpperCase();
  const headers = new Headers(options.headers || {});
  if (!["GET", "HEAD", "OPTIONS"].includes(method)) {
    if (!csrfToken()) await accountInfo();
    headers.set("X-CSRF-Token", csrfToken());
  }
  return fetch(url, { ...options, headers, credentials: "same-origin" });
}
