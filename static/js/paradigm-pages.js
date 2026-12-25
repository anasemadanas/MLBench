import { algorithms as fetchAlgorithms, exportParadigmFile, importReinforcementEnvironment, postJson, preview as previewDataset, validateParadigmImport } from "./api/benchmark-api.js";
import { commitParadigmImport, createParadigmState, paradigmFilename, runWithLock } from "./utils/paradigm-workflow.mjs";
import { algorithmsForParadigm, readAlgorithmParameters, renderAlgorithmFamilies, selectedAlgorithmIds } from "./utils/algorithm-selection.mjs";
import { escapeHtml } from "./utils/formatters.js";
import { downloadResponse } from "./utils/downloads.js";

const supervised = document.getElementById("supervisedPage");
const panels = document.createElement("main");
panels.className = "max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6 space-y-6";
panels.innerHTML = `
  <section data-paradigm-panel="unsupervised" class="hidden space-y-5">
    <div class="bg-slate-900 border border-slate-800 rounded-2xl p-5 space-y-4">
      <div><h2 class="text-xl font-bold">Unsupervised Learning</h2><p class="text-sm text-slate-400 mt-1">Cluster or reduce dimensions without requiring a target column.</p></div>
      <div class="flex flex-wrap gap-2">
        <label class="cursor-pointer rounded-xl bg-sky-500 px-4 py-2 text-sm font-semibold text-slate-950">Upload dataset<input id="uDatasetFile" type="file" accept=".csv,.json,.txt,.xlsx" class="hidden"></label>
        <button id="uImportConfig" type="button" class="rounded-xl border border-slate-700 px-4 py-2 text-sm">Import config</button><input id="uConfigFile" type="file" accept=".json" class="hidden">
        <button id="uImportResults" type="button" class="rounded-xl border border-slate-700 px-4 py-2 text-sm">Import results</button><input id="uResultsFile" type="file" accept=".json" class="hidden">
        <button id="uExportConfig" type="button" class="rounded-xl border border-slate-700 px-4 py-2 text-sm">Export config</button>
        <button id="uExportResults" type="button" class="rounded-xl border border-slate-700 px-4 py-2 text-sm">Export results</button>
      </div>
      <p id="uDatasetName" class="text-xs text-slate-400">No unsupervised dataset selected.</p>
      <div class="grid md:grid-cols-3 gap-3">
        <label class="text-sm text-slate-300">Task<select id="unsupervisedTask" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"><option value="clustering">Clustering</option><option value="dimensionality_reduction">Dimensionality Reduction</option></select></label>
        <div class="md:col-span-3"><h3 class="text-sm text-slate-300">Algorithms</h3><div id="unsupervisedAlgorithm" class="mt-1 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3"></div></div>
        <label class="text-sm text-slate-300">Random seed<input id="unsupervisedSeed" type="number" value="42" min="0" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></label>
      </div>
      <button id="runUnsupervised" type="button" class="rounded-xl bg-sky-500 px-4 py-2 font-semibold text-slate-950">Run Selected Algorithms</button>
      <p id="uStatus" class="text-sm text-slate-300" role="status"></p>
    </div>
    <div id="unsupervisedResult" class="bg-slate-900 border border-slate-800 rounded-2xl p-5 text-sm text-slate-300">No run yet.</div>
  </section>

  <section data-paradigm-panel="semi-supervised" class="hidden space-y-5">
    <div class="bg-slate-900 border border-slate-800 rounded-2xl p-5 space-y-4">
      <div><h2 class="text-xl font-bold">Semi-Supervised Learning</h2><p class="text-sm text-slate-400 mt-1">Choose the known-label column and a reproducible labeled fraction. Test labels stay outside training.</p></div>
      <div class="flex flex-wrap gap-2">
        <label class="cursor-pointer rounded-xl bg-sky-500 px-4 py-2 text-sm font-semibold text-slate-950">Upload dataset<input id="semiDatasetFile" type="file" accept=".csv,.json,.txt,.xlsx" class="hidden"></label>
        <button id="semiImportConfig" type="button" class="rounded-xl border border-slate-700 px-4 py-2 text-sm">Import config</button><input id="semiConfigFile" type="file" accept=".json" class="hidden">
        <button id="semiImportResults" type="button" class="rounded-xl border border-slate-700 px-4 py-2 text-sm">Import results</button><input id="semiResultsFile" type="file" accept=".json" class="hidden">
        <button id="semiExportConfig" type="button" class="rounded-xl border border-slate-700 px-4 py-2 text-sm">Export config</button>
        <button id="semiExportResults" type="button" class="rounded-xl border border-slate-700 px-4 py-2 text-sm">Export results</button>
      </div>
      <p id="semiDatasetName" class="text-xs text-slate-400">No semi-supervised dataset selected.</p>
      <div class="grid md:grid-cols-4 gap-3">
        <label class="text-sm text-slate-300">Target label<select id="semiTarget" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></select></label>
        <div class="md:col-span-4"><h3 class="text-sm text-slate-300">Algorithms</h3><div id="semiAlgorithm" class="mt-1 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3"></div></div>
        <label class="text-sm text-slate-300">Labeled ratio (%)<input id="labeledRatio" type="number" value="30" min="5" max="95" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></label>
        <label class="text-sm text-slate-300">Random seed<input id="semiSeed" type="number" value="42" min="0" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></label>
      </div>
      <button id="runSemi" type="button" class="rounded-xl bg-sky-500 px-4 py-2 font-semibold text-slate-950">Run Selected Algorithms</button>
      <p id="semiStatus" class="text-sm text-slate-300" role="status"></p>
    </div>
    <div id="semiResult" class="bg-slate-900 border border-slate-800 rounded-2xl p-5 text-sm text-slate-300">No run yet.</div>
  </section>

  <section data-paradigm-panel="self-supervised" class="hidden space-y-5">
    <div class="bg-slate-900 border border-slate-800 rounded-2xl p-5 space-y-4">
      <div><h2 class="text-xl font-bold">Self-Supervised Learning</h2><p class="text-sm text-slate-400 mt-1">Pretrain representations using input-only reconstruction or contrastive objectives. Optional downstream evaluation uses a separate labeled dataset after pretraining.</p></div>
      <div class="flex flex-wrap gap-2">
        <label class="cursor-pointer rounded-xl bg-sky-500 px-4 py-2 text-sm font-semibold text-slate-950">Upload pretraining data<input id="sslDatasetFile" type="file" accept=".csv,.json,.txt,.xlsx" class="hidden"></label>
        <label class="cursor-pointer rounded-xl border border-slate-700 px-4 py-2 text-sm">Upload downstream evaluation data<input id="sslEvalDatasetFile" type="file" accept=".csv,.json,.txt,.xlsx" class="hidden"></label>
        <button id="sslImportConfig" type="button" class="rounded-xl border border-slate-700 px-4 py-2 text-sm">Import config</button><input id="sslConfigFile" type="file" accept=".json" class="hidden">
        <button id="sslImportResults" type="button" class="rounded-xl border border-slate-700 px-4 py-2 text-sm">Import results</button><input id="sslResultsFile" type="file" accept=".json" class="hidden">
        <button id="sslExportConfig" type="button" class="rounded-xl border border-slate-700 px-4 py-2 text-sm">Export config</button>
        <button id="sslExportResults" type="button" class="rounded-xl border border-slate-700 px-4 py-2 text-sm">Export results</button>
      </div>
      <p id="sslDatasetName" class="text-xs text-slate-400">No self-supervised pretraining dataset selected.</p>
      <p id="sslEvalDatasetName" class="text-xs text-slate-400">No downstream evaluation dataset selected (optional).</p>
      <div class="grid md:grid-cols-4 gap-3">
        <div class="md:col-span-4"><h3 class="text-sm text-slate-300">Algorithms</h3><div id="sslAlgorithm" class="mt-1 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3"></div></div>
        <label class="text-sm text-slate-300">Random seed<input id="sslSeed" type="number" value="42" min="0" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></label>
        <label class="text-sm text-slate-300">Downstream target (optional)<select id="sslEvalTarget" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></select></label>
        <label class="text-sm text-slate-300">Feature columns (multi-select)<select id="sslFeatures" multiple size="4" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></select></label>
      </div>
      <button id="runSSL" type="button" class="rounded-xl bg-sky-500 px-4 py-2 font-semibold text-slate-950">Run Selected Algorithms</button>
      <p id="sslStatus" class="text-sm text-slate-300" role="status"></p>
    </div>
    <div id="sslResult" class="bg-slate-900 border border-slate-800 rounded-2xl p-5 text-sm text-slate-300">No run yet.</div>
  </section>

  <section data-paradigm-panel="reinforcement" class="hidden space-y-5">
    <div class="bg-slate-900 border border-slate-800 rounded-2xl p-5 space-y-4">
      <div><h2 class="text-xl font-bold">Reinforcement Learning</h2><p class="text-sm text-slate-400 mt-1">Train agents in a supported environment. Environment definitions are JSON, not datasets or executable Python files.</p></div>
      <div class="flex flex-wrap gap-2">
        <button id="rlImportConfig" type="button" class="rounded-xl border border-slate-700 px-4 py-2 text-sm">Import config</button><input id="rlConfigFile" type="file" accept=".json" class="hidden">
        <button id="rlImportResults" type="button" class="rounded-xl border border-slate-700 px-4 py-2 text-sm">Import results</button><input id="rlResultsFile" type="file" accept=".json" class="hidden">
        <label class="cursor-pointer rounded-xl border border-slate-700 px-4 py-2 text-sm">Import environment JSON<input id="rlEnvironmentFile" type="file" accept=".json,application/json" class="hidden"></label>
        <button id="rlExportConfig" type="button" class="rounded-xl border border-slate-700 px-4 py-2 text-sm">Export config</button>
        <button id="rlExportResults" type="button" class="rounded-xl border border-slate-700 px-4 py-2 text-sm">Export results</button>
      </div>
      <p id="rlEnvironmentName" class="text-xs text-slate-400">Environment: GridWorld (4 × 4).</p>
      <div class="grid md:grid-cols-3 gap-3">
        <div class="md:col-span-3"><h3 class="text-sm text-slate-300">Agents</h3><div id="rlAlgorithm" class="mt-1 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3"></div></div>
        <label class="text-sm text-slate-300">Training episodes<input id="rlEpisodes" type="number" value="500" min="1" max="100000" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></label>
        <label class="text-sm text-slate-300">Evaluation episodes<input id="rlEvaluationEpisodes" type="number" value="100" min="1" max="100000" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></label>
        <label class="text-sm text-slate-300">Max steps per episode<input id="rlMaxSteps" type="number" value="100" min="1" max="10000" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></label>
        <label class="text-sm text-slate-300">Learning rate<input id="rlLearningRate" type="number" value="0.1" min="0.001" max="1" step="0.01" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></label>
        <label class="text-sm text-slate-300">Discount factor<input id="rlDiscount" type="number" value="0.95" min="0" max="1" step="0.01" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></label>
        <label class="text-sm text-slate-300">Epsilon<input id="rlEpsilon" type="number" value="0.1" min="0" max="1" step="0.01" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></label>
        <label class="text-sm text-slate-300">Grid rows<input id="rlRows" type="number" value="4" min="2" max="20" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></label>
        <label class="text-sm text-slate-300">Grid columns<input id="rlColumns" type="number" value="4" min="2" max="20" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></label>
        <label class="text-sm text-slate-300">Random seed<input id="rlSeed" type="number" value="42" min="0" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></label>
      </div>
      <button id="runRL" type="button" class="rounded-xl bg-sky-500 px-4 py-2 font-semibold text-slate-950">Run Selected Algorithms</button>
      <p id="rlStatus" class="text-sm text-slate-300" role="status"></p>
    </div>
    <div id="rlResult" class="bg-slate-900 border border-slate-800 rounded-2xl p-5 text-sm text-slate-300">No run yet.</div>
  </section>
`;
document.body.appendChild(panels);

const pageState = createParadigmState({
  unsupervised: { datasetId: null, fileName: null, config: null, result: null },
  semi_supervised: { datasetId: null, fileName: null, columns: [], config: null, result: null },
  self_supervised: { datasetId: null, fileName: null, columns: [], evaluationDatasetId: null, evaluationFileName: null, evaluationColumns: [], config: null, result: null },
  reinforcement: { environment: { type: "GridWorld", rows: 4, columns: 4 }, config: null, result: null },
});

function showJson(target, value) {
  target.innerHTML = `<pre class="mt-3 max-h-[32rem] overflow-auto rounded-xl bg-slate-950 p-4 text-xs text-slate-200">${escapeHtml(JSON.stringify(value, null, 2))}</pre>`;
}

function runSummary(label, result) {
  const models = result.models || [];
  const succeeded = models.filter((model) => model.status === "success").length;
  return `${label} complete: ${succeeded} succeeded, ${models.length - succeeded} failed.`;
}

function showSelfSupervisedResult(target, result) {
  const cards = (result.models || []).map((model) => {
    const training = model.metrics?.pretraining || {};
    const downstream = model.metrics?.downstream;
    const losses = model.details?.pretraining?.loss_history || [];
    const finiteLosses = losses.filter((loss) => Number.isFinite(Number(loss))).map(Number);
    let chart = `<p class="text-xs text-slate-500">No training-loss history was returned.</p>`;
    if (finiteLosses.length > 1) {
      const min = Math.min(...finiteLosses);
      const max = Math.max(...finiteLosses);
      const span = max - min || 1;
      const points = finiteLosses.map((loss, index) => {
        const x = 8 + (index / (finiteLosses.length - 1)) * 624;
        const y = 112 - ((loss - min) / span) * 96;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      }).join(" ");
      chart = `<svg viewBox="0 0 640 128" role="img" aria-label="Self-supervised pretraining loss by epoch" class="mt-3 w-full rounded-lg bg-slate-950 p-2"><polyline points="${points}" fill="none" stroke="#38bdf8" stroke-width="2.5"/><text x="8" y="126" fill="#94a3b8" font-size="10">Epoch 1</text><text x="580" y="126" fill="#94a3b8" font-size="10">Epoch ${finiteLosses.length}</text></svg>`;
    }
    return `<article class="rounded-xl border border-slate-800 bg-slate-950/50 p-4">
      <div class="flex flex-wrap justify-between gap-2"><h3 class="font-bold text-white">${escapeHtml(model.algorithm_name || model.name || model.algorithm_id)}</h3><span class="${model.status === "success" ? "text-emerald-300" : "text-rose-300"}">${escapeHtml(model.status)}</span></div>
      <p class="mt-2 text-xs text-slate-400">Pretraining · ${training.embedding_dimensions ?? "—"} embedding dimensions · ${training.pretraining_samples ?? "—"} samples · final loss ${training.final_training_loss ?? training.reconstruction_loss ?? training.contrastive_loss ?? "—"} · ${Number(model.execution_time || 0).toFixed(3)} s</p>
      ${chart}
      <div class="mt-3 rounded-lg border border-slate-800 p-3 text-xs"><strong class="text-white">Downstream evaluation</strong>${downstream ? `<p class="mt-1 text-slate-300">Accuracy: ${downstream.accuracy ?? "—"} · evaluation samples: ${downstream.evaluation_samples ?? "—"}</p>` : `<p class="mt-1 text-slate-500">Not run; no separate labeled evaluation dataset was supplied.</p>`}</div>
      ${model.error ? `<p class="mt-2 text-sm text-rose-300">${escapeHtml(model.error)}</p>` : ""}
    </article>`;
  }).join("");
  target.innerHTML = `<div class="space-y-3"><h2 class="font-bold text-white">Self-Supervised Results</h2>${cards || `<p>No self-supervised results are present.</p>`}</div>`;
}

function showReinforcementResult(target, result) {
  const cards = (result.models || []).map((model) => {
    const training = model.metrics?.training;
    const evaluation = model.metrics?.evaluation;
    const metrics = (label, values) => values
      ? `<div class="rounded-lg border border-slate-800 p-3"><strong class="text-white">${label}</strong>
          <p class="mt-1 text-slate-300">Average reward: ${values.average_reward ?? "—"} · Success rate: ${values.success_rate ?? "—"} · Average steps: ${values.average_episode_length ?? "—"} · Episodes: ${values.episode_count ?? "—"}</p>
        </div>`
      : "";
    return `<article class="space-y-2 rounded-xl border border-slate-800 bg-slate-950/50 p-4">
      <div class="flex flex-wrap justify-between gap-2"><h3 class="font-bold text-white">${escapeHtml(model.algorithm_name || model.name || model.algorithm_id)}</h3><span class="${model.status === "success" ? "text-emerald-300" : "text-rose-300"}">${escapeHtml(model.status)}</span></div>
      ${metrics("Training metrics", training)}
      ${metrics("Evaluation metrics (policy frozen; no learning updates)", evaluation)}
      <p class="text-xs text-slate-500">Evaluation policy: ${escapeHtml(model.metrics?.evaluation_policy || "—")} · Evaluation episodes use separate seeds in the same environment.</p>
      ${model.error ? `<p class="text-sm text-rose-300">${escapeHtml(model.error)}</p>` : ""}
    </article>`;
  }).join("");
  target.innerHTML = `<div class="space-y-3"><h2 class="font-bold text-white">Reinforcement Results</h2><p class="text-xs text-slate-400">Evaluation episodes are separate from training and do not update the learned policy; they use the same environment distribution, not a held-out environment.</p>${cards || `<p>No reinforcement results are present.</p>`}</div>`;
}

function setPage(page) {
  supervised.classList.toggle("hidden", page !== "supervised");
  document.querySelectorAll("[data-paradigm-panel]").forEach((panel) => {
    panel.classList.toggle("hidden", panel.dataset.paradigmPanel !== page);
  });
  panels.classList.toggle("hidden", page === "supervised");
  document.querySelectorAll("[data-paradigm-page]").forEach((button) => {
    const active = button.dataset.paradigmPage === page;
    button.className = `paradigm-nav px-4 py-2 rounded-xl text-sm font-semibold ${active ? "bg-sky-500 text-slate-950" : "bg-slate-900 text-slate-300 border border-slate-700"}`;
  });
}

document.querySelectorAll("[data-paradigm-page]").forEach((button) => {
  button.addEventListener("click", () => setPage(button.dataset.paradigmPage));
});

function fileWorkflow({ paradigm, inputId, stateKey, labelId, statusId }) {
  const input = document.getElementById(inputId);
  const status = document.getElementById(statusId);
  input.addEventListener("change", async () => {
    const file = input.files?.[0];
    if (!file) return;
    status.textContent = `Uploading ${file.name} for ${paradigm.replaceAll("_", " ")}…`;
    try {
      const preview = await previewDataset(file, paradigm);
      const state = pageState[paradigm];
      state[stateKey] = preview.dataset_id;
      state.fileName = file.name;
      state.columns = preview.columns || [];
      localStorage.setItem(`mlBenchmark:${paradigm}:dataset`, JSON.stringify({
        dataset_id: state[stateKey], filename: state.fileName, columns: state.columns,
      }));
      document.getElementById(labelId).textContent =
        `${file.name} · ${preview.rows} rows · ${preview.total_columns} columns`;
      if (paradigm === "semi_supervised") fillSemiTarget(state.columns);
      if (paradigm === "self_supervised") populateSslColumns();
      status.textContent = "Upload complete. This dataset is isolated to this learning page.";
    } catch (error) {
      status.textContent = error.message;
    } finally {
      input.value = "";
    }
  });
}

function fillSemiTarget(columns) {
  const select = document.getElementById("semiTarget");
  const savedTarget = Object.entries(pageState.semi_supervised.config?.roles || {})
    .find(([, role]) => ["target", "target_clf"].includes(role))?.[0];
  const current = savedTarget || select.value;
  select.innerHTML = columns.map((column) =>
    `<option value="${escapeHtml(column.name)}">${escapeHtml(column.name)}</option>`
  ).join("");
  if (columns.some((column) => column.name === current)) select.value = current;
  else if (columns.length) select.value = columns[columns.length - 1].name;
}

function populateSslColumns() {
  const state = pageState.self_supervised;
  const featureSelect = document.getElementById("sslFeatures");
  const configured = pageState.self_supervised.config?.feature_columns;
  const selected = new Set(configured || Array.from(featureSelect.selectedOptions, (option) => option.value));
  featureSelect.innerHTML = state.columns
    .filter((column) => column.detected_type === "Numeric")
    .map((column) => `<option value="${escapeHtml(column.name)}">${escapeHtml(column.name)}</option>`)
    .join("");
  Array.from(featureSelect.options).forEach((option) => {
    option.selected = selected.size ? selected.has(option.value) : true;
  });
  const targetSelect = document.getElementById("sslEvalTarget");
  const previous = targetSelect.value;
  targetSelect.innerHTML = `<option value="">No downstream target</option>${state.evaluationColumns.map((column) =>
    `<option value="${escapeHtml(column.name)}">${escapeHtml(column.name)}</option>`
  ).join("")}`;
  if (state.evaluationColumns.some((column) => column.name === previous)) targetSelect.value = previous;
}

fileWorkflow({ paradigm: "unsupervised", inputId: "uDatasetFile", stateKey: "datasetId", labelId: "uDatasetName", statusId: "uStatus" });
fileWorkflow({ paradigm: "semi_supervised", inputId: "semiDatasetFile", stateKey: "datasetId", labelId: "semiDatasetName", statusId: "semiStatus" });
fileWorkflow({ paradigm: "self_supervised", inputId: "sslDatasetFile", stateKey: "datasetId", labelId: "sslDatasetName", statusId: "sslStatus" });

document.getElementById("sslEvalDatasetFile").addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  if (!file) return;
  const status = document.getElementById("sslStatus");
  status.textContent = `Uploading downstream evaluation data ${file.name}…`;
  try {
    const preview = await previewDataset(file, "self_supervised");
    const state = pageState.self_supervised;
    state.evaluationDatasetId = preview.dataset_id;
    state.evaluationFileName = file.name;
    state.evaluationColumns = preview.columns || [];
    localStorage.setItem("mlBenchmark:self_supervised:evaluationDataset", JSON.stringify({
      dataset_id: state.evaluationDatasetId, filename: file.name, columns: state.evaluationColumns,
    }));
    document.getElementById("sslEvalDatasetName").textContent =
      `${file.name} · ${preview.rows} rows · separate downstream evaluation only`;
    populateSslColumns();
    status.textContent = "Downstream dataset uploaded separately. Its labels are excluded from pretraining.";
  } catch (error) {
    status.textContent = error.message;
  } finally {
    event.target.value = "";
  }
});

let algorithmCatalog = [];
const algorithmSelections = {
  unsupervised: { selected: [], parameters: {} },
  semi_supervised: { selected: [], parameters: {} },
  self_supervised: { selected: [], parameters: {} },
  reinforcement: { selected: [], parameters: {} },
};

const algorithmSelectors = {
  unsupervised: { elementId: "unsupervisedAlgorithm", category: null },
  semi_supervised: { elementId: "semiAlgorithm", category: "classification" },
  self_supervised: { elementId: "sslAlgorithm", category: null },
  reinforcement: { elementId: "rlAlgorithm", category: "value_based", showParameters: false },
};

function renderSelector(paradigm, category, chooseFirst = false) {
  const selector = algorithmSelectors[paradigm];
  const element = document.getElementById(selector.elementId);
  const selection = algorithmSelections[paradigm];
  const compatible = algorithmsForParadigm(algorithmCatalog, paradigm, category);
  const availableIds = new Set(compatible
    .filter((algorithm) => algorithm.availability !== "unavailable")
    .map((algorithm) => algorithm.id));
  selection.selected = selection.selected.filter((id) => availableIds.has(id));
  if (chooseFirst && !selection.selected.length) {
    const first = compatible.find((algorithm) => algorithm.availability !== "unavailable");
    if (first) selection.selected = [first.id];
  }
  renderAlgorithmFamilies(element, algorithmCatalog, {
    paradigm,
    category,
    selected: selection.selected,
    parameterValues: selection.parameters,
    showParameters: selector.showParameters !== false,
  });
  element.onchange = () => {
    selection.selected = selectedAlgorithmIds(element);
  };
  element.oninput = () => {
    selection.parameters = readAlgorithmParameters(element, compatible.map((algorithm) => algorithm.id));
  };
}

async function loadAlgorithms() {
  const data = await fetchAlgorithms();
  algorithmCatalog = data.algorithms || [];
  for (const [paradigm, selector] of Object.entries(algorithmSelectors)) {
    renderSelector(paradigm, selector.category, true);
  }
  return data;
}

function refreshUnsupervisedChoices(task) {
  renderSelector("unsupervised", task, true);
}

document.getElementById("unsupervisedTask").addEventListener("change", () =>
  refreshUnsupervisedChoices(document.getElementById("unsupervisedTask").value));

function configFor(paradigm) {
  const algorithmsFor = (id) => {
    return selectedAlgorithmIds(document.getElementById(id));
  };
  const parametersFor = (paradigm) => readAlgorithmParameters(
    document.getElementById(algorithmSelectors[paradigm].elementId),
    algorithmSelections[paradigm].selected
  );
  const preserve = (key, values) => {
    const previous = pageState[key].config || {};
    const previousParameters = previous.algorithm_params || {};
    const newParameters = values.algorithm_params || {};
    const algorithmParams = { ...previousParameters };
    for (const [algorithm, parameters] of Object.entries(newParameters)) {
      algorithmParams[algorithm] = { ...(previousParameters[algorithm] || {}), ...parameters };
    }
    return { ...previous, ...values, algorithm_params: algorithmParams };
  };
  if (paradigm === "unsupervised") {
    return preserve(paradigm, {
      schema_version: "1.0", learning_paradigm: paradigm,
      task_type: document.getElementById("unsupervisedTask").value,
      algorithms: algorithmsFor("unsupervisedAlgorithm"),
      algorithm_params: parametersFor(paradigm),
      random_state: Number(document.getElementById("unsupervisedSeed").value),
    });
  }
  if (paradigm === "semi_supervised") {
    const target = document.getElementById("semiTarget").value;
    const columns = pageState.semi_supervised.columns.map((column) => column.name);
    return preserve(paradigm, {
      schema_version: "1.0", learning_paradigm: paradigm,
      task_type: "classification",
      algorithms: algorithmsFor("semiAlgorithm"),
      algorithm_params: parametersFor(paradigm),
      labeled_ratio: Number(document.getElementById("labeledRatio").value) / 100,
      random_state: Number(document.getElementById("semiSeed").value),
      roles: Object.fromEntries(columns.map((name) => [
        name,
        name === target ? "target_clf" :
          (pageState.semi_supervised.columns.find((column) => column.name === name)?.detected_type === "Numeric" ? "num" : "cat"),
      ])),
    });
  }
  if (paradigm === "self_supervised") {
    const evaluationTarget = document.getElementById("sslEvalTarget").value;
    const algorithms = algorithmsFor("sslAlgorithm");
    const featureColumns = Array.from(document.getElementById("sslFeatures").selectedOptions, (option) => option.value);
    const algorithmParams = parametersFor(paradigm);
    const maxEmbeddingDim = featureColumns.length || 1;
    for (const parameters of Object.values(algorithmParams)) {
      if (Number.isFinite(parameters.embedding_dim)) {
        parameters.embedding_dim = Math.max(1, Math.min(parameters.embedding_dim, maxEmbeddingDim));
      }
    }
    return preserve(paradigm, {
      schema_version: "1.0", learning_paradigm: paradigm,
      task_type: "representation_learning",
      algorithms,
      feature_columns: featureColumns,
      algorithm_params: algorithmParams,
      evaluation_target: evaluationTarget || null,
      evaluation_feature_columns: featureColumns,
      random_state: Number(document.getElementById("sslSeed").value),
    });
  }
  return preserve(paradigm, {
    schema_version: "1.0", learning_paradigm: paradigm,
    task_type: "value_based",
    algorithms: algorithmsFor("rlAlgorithm"),
    episodes: Number(document.getElementById("rlEpisodes").value),
    evaluation_episodes: Number(document.getElementById("rlEvaluationEpisodes").value),
    max_steps_per_episode: Number(document.getElementById("rlMaxSteps").value),
    learning_rate: Number(document.getElementById("rlLearningRate").value),
    discount_factor: Number(document.getElementById("rlDiscount").value),
    epsilon: Number(document.getElementById("rlEpsilon").value),
    random_state: Number(document.getElementById("rlSeed").value),
    environment: pageState.reinforcement.environment,
  });
}

async function applyConfig(paradigm, config) {
  if (paradigm === "unsupervised") {
    document.getElementById("unsupervisedTask").value = config.task_type;
    algorithmSelections.unsupervised.selected = config.algorithms || [];
    algorithmSelections.unsupervised.parameters = config.algorithm_params || {};
    renderSelector("unsupervised", config.task_type);
    document.getElementById("unsupervisedSeed").value = config.random_state ?? 42;
  } else if (paradigm === "semi_supervised") {
    algorithmSelections.semi_supervised.selected = config.algorithms || [];
    algorithmSelections.semi_supervised.parameters = config.algorithm_params || {};
    renderSelector("semi_supervised", "classification");
    document.getElementById("labeledRatio").value = Number(config.labeled_ratio ?? 0.3) * 100;
    document.getElementById("semiSeed").value = config.random_state ?? 42;
    const target = Object.entries(config.roles || {}).find(([, role]) => ["target", "target_clf"].includes(role))?.[0];
    if (target) document.getElementById("semiTarget").value = target;
  } else if (paradigm === "self_supervised") {
    algorithmSelections.self_supervised.selected = config.algorithms || [];
    algorithmSelections.self_supervised.parameters = config.algorithm_params || {};
    renderSelector("self_supervised", null);
    document.getElementById("sslSeed").value = config.random_state ?? 42;
    document.getElementById("sslEvalTarget").value = config.evaluation_target ?? "";
    const featureSet = new Set(config.feature_columns || []);
    Array.from(document.getElementById("sslFeatures").options).forEach((option) => {
      option.selected = featureSet.has(option.value);
    });
  } else {
    algorithmSelections.reinforcement.selected = config.algorithms || [];
    renderSelector("reinforcement", "value_based");
    document.getElementById("rlEpisodes").value = config.episodes ?? 500;
    document.getElementById("rlEvaluationEpisodes").value = config.evaluation_episodes ?? 100;
    document.getElementById("rlMaxSteps").value = config.max_steps_per_episode ?? 100;
    document.getElementById("rlLearningRate").value = config.learning_rate ?? 0.1;
    document.getElementById("rlDiscount").value = config.discount_factor ?? 0.95;
    document.getElementById("rlEpsilon").value = config.epsilon ?? 0.1;
    document.getElementById("rlSeed").value = config.random_state ?? 42;
    const environment = config.environment || { type: "GridWorld", rows: 4, columns: 4 };
    pageState.reinforcement.environment = environment;
    document.getElementById("rlRows").value = environment.rows ?? 4;
    document.getElementById("rlColumns").value = environment.columns ?? 4;
    document.getElementById("rlEnvironmentName").textContent = `Environment: GridWorld (${environment.rows ?? 4} × ${environment.columns ?? 4}).`;
  }
}

async function exportFile(paradigm, kind, statusId) {
  const status = document.getElementById(statusId);
  try {
    const payload = kind === "config" ? configFor(paradigm) : pageState[paradigm].result;
    if (!payload) throw new Error("There are no results to export for this learning page.");
    if (kind === "config") {
      pageState[paradigm].config = payload;
      localStorage.setItem(`mlBenchmark:${paradigm}:config`, JSON.stringify(payload));
    }
    const response = await exportParadigmFile(paradigm, kind, payload);
    const filename = paradigmFilename(paradigm, kind);
    await downloadResponse(response, filename);
    status.textContent = `Exported ${filename}.`;
  } catch (error) {
    status.textContent = error.message;
  }
}

async function importFile(paradigm, kind, inputId, statusId, resultId) {
  const input = document.getElementById(inputId);
  const status = document.getElementById(statusId);
  const file = input.files?.[0];
  if (!file) return;
  try {
    const parsed = JSON.parse(await file.text());
    const validation = await validateParadigmImport(paradigm, kind, parsed);
    if (!validation.valid || validation.learning_paradigm !== paradigm) {
      throw new Error(`This file is not valid for ${paradigm.replaceAll("_", " ")}.`);
    }
    if (kind === "config") {
      await applyConfig(paradigm, validation.payload);
      commitParadigmImport(pageState, paradigm, "config", validation.payload, validation);
      localStorage.setItem(`mlBenchmark:${paradigm}:config`, JSON.stringify(validation.payload));
    } else {
      commitParadigmImport(pageState, paradigm, "results", validation.payload, validation);
      if (paradigm === "self_supervised") showSelfSupervisedResult(document.getElementById(resultId), validation.payload);
      else if (paradigm === "reinforcement") showReinforcementResult(document.getElementById(resultId), validation.payload);
      else showJson(document.getElementById(resultId), validation.payload);
    }
    status.textContent = `${kind === "config" ? "Configuration" : "Results"} imported for ${paradigm.replaceAll("_", " ")}.`;
  } catch (error) {
    status.textContent = error.message || `Could not import ${kind}.`;
  } finally {
    input.value = "";
  }
}

function connectImportExport({ paradigm, prefix, resultId, statusId }) {
  document.getElementById(`${prefix}ImportConfig`).addEventListener("click", () => document.getElementById(`${prefix}ConfigFile`).click());
  document.getElementById(`${prefix}ImportResults`).addEventListener("click", () => document.getElementById(`${prefix}ResultsFile`).click());
  document.getElementById(`${prefix}ConfigFile`).addEventListener("change", () => importFile(paradigm, "config", `${prefix}ConfigFile`, statusId, resultId));
  document.getElementById(`${prefix}ResultsFile`).addEventListener("change", () => importFile(paradigm, "results", `${prefix}ResultsFile`, statusId, resultId));
  document.getElementById(`${prefix}ExportConfig`).addEventListener("click", () => exportFile(paradigm, "config", statusId));
  document.getElementById(`${prefix}ExportResults`).addEventListener("click", () => exportFile(paradigm, "results", statusId));
}

connectImportExport({ paradigm: "unsupervised", prefix: "u", resultId: "unsupervisedResult", statusId: "uStatus" });
connectImportExport({ paradigm: "semi_supervised", prefix: "semi", resultId: "semiResult", statusId: "semiStatus" });
connectImportExport({ paradigm: "self_supervised", prefix: "ssl", resultId: "sslResult", statusId: "sslStatus" });
connectImportExport({ paradigm: "reinforcement", prefix: "rl", resultId: "rlResult", statusId: "rlStatus" });

document.getElementById("rlEnvironmentFile").addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  if (!file) return;
  const status = document.getElementById("rlStatus");
  try {
    const validated = await importReinforcementEnvironment(file);
    const config = { ...(pageState.reinforcement.config || configFor("reinforcement")), environment: validated.environment };
    await applyConfig("reinforcement", config);
    pageState.reinforcement.environment = validated.environment;
    pageState.reinforcement.config = config;
    localStorage.setItem("mlBenchmark:reinforcement:config", JSON.stringify(config));
    status.textContent = "Supported GridWorld environment imported.";
  } catch (error) {
    status.textContent = error.message;
  } finally {
    event.target.value = "";
  }
});

document.getElementById("runUnsupervised").addEventListener("click", async () => {
  const state = pageState.unsupervised;
  const status = document.getElementById("uStatus");
  status.textContent = "Running unsupervised algorithms…";
  await runWithLock(state, document.getElementById("runUnsupervised"), "Running algorithms…",
    "Run Selected Algorithms", async () => {
      try {
        if (!state.datasetId) throw new Error("Upload a dataset on the Unsupervised page first.");
        const config = configFor("unsupervised");
        const result = await postJson("/api/unsupervised", { dataset_id: state.datasetId, config });
        state.config = config;
        state.result = result;
        showJson(document.getElementById("unsupervisedResult"), result);
        localStorage.setItem("mlBenchmark:unsupervised:config", JSON.stringify(config));
        status.textContent = runSummary("Unsupervised run", result);
      } catch (error) { status.textContent = error.message; }
    });
});

document.getElementById("runSemi").addEventListener("click", async () => {
  const state = pageState.semi_supervised;
  const status = document.getElementById("semiStatus");
  status.textContent = "Running semi-supervised algorithms…";
  await runWithLock(state, document.getElementById("runSemi"), "Running algorithms…",
    "Run Selected Algorithms", async () => {
      try {
        if (!state.datasetId) throw new Error("Upload a dataset on the Semi-Supervised page first.");
        const config = configFor("semi_supervised");
        const result = await postJson("/api/semi-supervised", { dataset_id: state.datasetId, config });
        state.config = config;
        state.result = result;
        showJson(document.getElementById("semiResult"), result);
        localStorage.setItem("mlBenchmark:semi_supervised:config", JSON.stringify(config));
        status.textContent = runSummary("Semi-supervised run", result);
      } catch (error) { status.textContent = error.message; }
    });
});

document.getElementById("runSSL").addEventListener("click", async () => {
  const state = pageState.self_supervised;
  const status = document.getElementById("sslStatus");
  status.textContent = "Pretraining without labels…";
  await runWithLock(state, document.getElementById("runSSL"), "Running algorithms…",
    "Run Selected Algorithms", async () => {
      try {
        if (!state.datasetId) throw new Error("Upload pretraining data on the Self-Supervised page first.");
        const config = configFor("self_supervised");
        if (!config.feature_columns.length) throw new Error("Select at least one numeric feature column.");
        const result = await postJson("/api/self-supervised", {
          pretraining_dataset_id: state.datasetId,
          evaluation_dataset_id: state.evaluationDatasetId,
          config,
        });
        state.config = config;
        state.result = result;
        showSelfSupervisedResult(document.getElementById("sslResult"), result);
        localStorage.setItem("mlBenchmark:self_supervised:config", JSON.stringify(config));
        status.textContent = runSummary("Self-supervised pretraining", result);
      } catch (error) { status.textContent = error.message; }
    });
});

document.getElementById("runRL").addEventListener("click", async () => {
  const status = document.getElementById("rlStatus");
  const state = pageState.reinforcement;
  status.textContent = "Training agents, then evaluating without learning updates…";
  await runWithLock(state, document.getElementById("runRL"), "Running algorithms…",
    "Run Selected Algorithms", async () => {
      try {
        const config = configFor("reinforcement");
        const result = await postJson("/api/reinforcement", { config });
        state.config = config;
        state.result = result;
        showReinforcementResult(document.getElementById("rlResult"), result);
        localStorage.setItem("mlBenchmark:reinforcement:config", JSON.stringify(config));
        status.textContent = runSummary("Reinforcement run", result);
      } catch (error) { status.textContent = error.message; }
    });
});

function restorePageDatasets() {
  for (const [paradigm, page] of Object.entries(pageState)) {
    if (paradigm === "reinforcement") continue;
    try {
      const saved = JSON.parse(localStorage.getItem(`mlBenchmark:${paradigm}:dataset`) || "null");
      if (saved && typeof saved.dataset_id === "string") {
        page.datasetId = saved.dataset_id;
        page.fileName = saved.filename || null;
        page.columns = saved.columns || [];
        const labelId = paradigm === "unsupervised" ? "uDatasetName" : paradigm === "semi_supervised" ? "semiDatasetName" : "sslDatasetName";
        document.getElementById(labelId).textContent = `${page.fileName || "Saved dataset"} · restored for ${paradigm.replaceAll("_", " ")}`;
      }
      if (paradigm === "self_supervised") {
        const evaluation = JSON.parse(localStorage.getItem("mlBenchmark:self_supervised:evaluationDataset") || "null");
        if (evaluation && typeof evaluation.dataset_id === "string") {
          page.evaluationDatasetId = evaluation.dataset_id;
          page.evaluationFileName = evaluation.filename || null;
          page.evaluationColumns = evaluation.columns || [];
          document.getElementById("sslEvalDatasetName").textContent = `${page.evaluationFileName || "Saved dataset"} · separate downstream evaluation`;
        }
      }
    } catch { /* Corrupt browser state is ignored without changing another page. */ }
  }
  fillSemiTarget(pageState.semi_supervised.columns);
  populateSslColumns();
}

document.getElementById("sslEvalTarget").addEventListener("change", populateSslColumns);
restorePageDatasets();
setPage("supervised");
loadAlgorithms().then(async () => {
  for (const paradigm of Object.keys(pageState)) {
    try {
      const savedConfig = JSON.parse(localStorage.getItem(`mlBenchmark:${paradigm}:config`) || "null");
      if (savedConfig) {
        await applyConfig(paradigm, savedConfig);
        pageState[paradigm].config = savedConfig;
      }
    } catch { /* Invalid persisted config is not applied. */ }
  }
}).catch((error) => {
  document.getElementById("uStatus").textContent = error.message;
  document.getElementById("semiStatus").textContent = error.message;
  document.getElementById("sslStatus").textContent = error.message;
  document.getElementById("rlStatus").textContent = error.message;
});
