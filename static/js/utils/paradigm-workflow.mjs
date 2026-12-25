export const LEARNING_PARADIGMS = Object.freeze([
  "supervised",
  "unsupervised",
  "semi_supervised",
  "self_supervised",
  "reinforcement",
]);

export function algorithmsForParadigm(algorithms, paradigm, task) {
  return algorithms.filter((algorithm) =>
    (algorithm.paradigm || "supervised") === paradigm &&
    (!task || algorithm.task === task)
  );
}

export function createParadigmState(initial = {}) {
  return Object.fromEntries(LEARNING_PARADIGMS.map((paradigm) => [
    paradigm, {
      ...structuredClone(initial[paradigm] || {}),
      running: false,
    },
  ]));
}

export async function runWithLock(state, button, runningLabel, idleLabel, operation) {
  if (state.running) return false;
  state.running = true;
  button.disabled = true;
  button.textContent = runningLabel;
  try {
    await operation();
    return true;
  } finally {
    state.running = false;
    button.disabled = false;
    button.textContent = idleLabel;
  }
}

export function paradigmFilename(paradigm, kind) {
  if (!LEARNING_PARADIGMS.includes(paradigm)) throw new Error("Unknown learning paradigm.");
  if (kind !== "config" && kind !== "results") throw new Error("File kind must be config or results.");
  return `${paradigm}_${kind}.json`;
}

export function commitParadigmImport(state, paradigm, kind, payload, validation) {
  if (!LEARNING_PARADIGMS.includes(paradigm) ||
      !["config", "results"].includes(kind) ||
      validation?.valid !== true ||
      validation.learning_paradigm !== paradigm) {
    throw new Error("Import validation failed for the active learning paradigm.");
  }
  const field = kind === "config" ? "config" : "result";
  state[paradigm][field] = structuredClone(payload);
  return state[paradigm][field];
}
