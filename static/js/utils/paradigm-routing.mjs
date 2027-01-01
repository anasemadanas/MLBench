const PAGE_NAMES = new Set([
  "supervised",
  "unsupervised",
  "semi_supervised",
  "self_supervised",
  "reinforcement",
]);

export function resolveParadigmRoute(search) {
  const query = new URLSearchParams(search);
  const requestedParadigm = query.get("paradigm");
  return {
    page: PAGE_NAMES.has(requestedParadigm)
      ? requestedParadigm
      : requestedParadigm === "experiment-history" ? "experiment-history" : "supervised",
    taskType: query.get("task_type"),
    jobId: query.get("job_id"),
  };
}

export function setParadigmPageVisibility(page, { supervisedPanel, panelsContainer, paradigmPanels }) {
  supervisedPanel.classList.toggle("hidden", page !== "supervised");
  for (const panel of paradigmPanels) {
    panel.classList.toggle("hidden", panel.dataset.paradigmPanel !== page);
  }
  panelsContainer.classList.toggle("hidden", page === "supervised");
}

