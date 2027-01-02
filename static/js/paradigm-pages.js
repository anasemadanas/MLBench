import { algorithms as fetchAlgorithms, exportParadigmFile, getBackgroundJob, importReinforcementEnvironment, postJson, submitBackgroundJob, preview as previewDataset, validateParadigmImport } from "./api/benchmark-api.js";
import { commitParadigmImport, createParadigmState, paradigmFilename, runWithLock } from "./utils/paradigm-workflow.mjs";
import { algorithmsForParadigm, createAlgorithmVariantInstance, readAlgorithmParameters, readParameterOwner, removeAlgorithmVariantInstance, renderAlgorithmFamilies, selectedAlgorithmIds } from "./utils/algorithm-selection.mjs";
import { escapeHtml } from "./utils/formatters.js";
import { mountDataTable } from "./data-table.mjs";
import { downloadResponse } from "./utils/downloads.js";
import { mountDatasetWorkspace } from "./dataset-workspace.js";
import { paradigmVisuals } from "./utils/paradigm-result-visuals.mjs";
import { mountPythonCodeGenerator, registerPythonCodeGeneratorContext } from "./python-code-generator.js";
import { mountExperimentHistory, registerExperimentContext } from "./experiment-history.js";
import { removeCurrentDashboardResult, storeCurrentDashboardResult } from "./utils/dashboard-data.mjs";
import { waitForBackgroundResult } from "./utils/background-job.mjs";
import { PARADIGM_DEFAULTS, resetConfigurationControls } from "./utils/configuration-defaults.mjs";
import { configurationCopyLabel } from "./utils/configuration-instances.mjs";
import { validateDatasetConfiguration } from "./utils/dataset-configuration-validation.mjs";
import { resolveParadigmRoute, setParadigmPageVisibility } from "./utils/paradigm-routing.mjs";
import { estimateNonSupervisedWorkload } from "./utils/workload-estimate.mjs";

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
        <button type="button" data-generate-python="unsupervised" data-code-source="config" data-filename="mlbench_unsupervised" class="rounded-xl border border-violet-500/30 px-4 py-2 text-sm text-violet-300">Generate Python Code</button>
        <button type="button" data-generate-python="unsupervised" data-code-source="result" data-filename="mlbench_unsupervised_results" class="rounded-xl border border-violet-500/30 px-4 py-2 text-sm text-violet-300">Generate from Results</button>
      </div>
      <p id="uDatasetName" class="text-xs text-slate-400">No unsupervised dataset selected.</p>
      <div id="uDatasetWorkspace"></div>
      <div class="grid md:grid-cols-3 gap-3">
        <label class="text-sm text-slate-300">Task<select id="unsupervisedTask" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"><option value="clustering">Clustering</option><option value="dimensionality_reduction">Dimensionality Reduction</option><option value="anomaly_detection">Anomaly Detection</option></select></label>
        <label class="text-sm text-slate-300">Reference label column (optional)<input id="unsupervisedReference" type="text" placeholder="Compare clusters with known labels" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></label>
        <label class="text-sm text-slate-300">Numeric imputation<select id="unsupImputation" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"><option value="median">Median</option><option value="mean">Mean</option><option value="most_frequent">Most frequent</option><option value="constant">Constant value</option></select></label>
        <label class="text-sm text-slate-300">Numeric fill value<input id="unsupNumericFillValue" type="number" value="0" step="any" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></label>
        <label class="text-sm text-slate-300">Categorical imputation<select id="unsupCategoricalImputation" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"><option value="most_frequent">Most frequent</option><option value="constant">Constant value</option></select></label>
        <label class="text-sm text-slate-300">Categorical fill value<input id="unsupCategoricalFillValue" type="text" value="missing" maxlength="128" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></label>
        <label class="text-sm text-slate-300">Scaling<select id="unsupScaling" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"><option value="standard">Standard</option><option value="none">None</option><option value="minmax">Min-max</option><option value="robust">Robust</option><option value="maxabs">Max-abs</option></select></label>
        <label class="text-sm text-slate-300">Numeric transform<select id="unsupNumericTransform" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"><option value="none">None</option><option value="log1p">Log1p</option><option value="signed_log1p">Signed log1p</option><option value="power">Power</option><option value="quantile">Quantile</option></select></label>
        <label class="text-sm text-slate-300">Row normalization<select id="unsupRowNormalization" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"><option value="none">None</option><option value="l1">L1</option><option value="l2">L2</option><option value="max">Max</option></select></label>
        <label class="text-sm text-slate-300">Power method<select id="unsupPowerMethod" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"><option value="yeo-johnson">Yeo-Johnson</option><option value="box-cox">Box-Cox</option></select></label>
        <label class="text-sm text-slate-300">Quantile output<select id="unsupQuantileOutput" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"><option value="uniform">Uniform</option><option value="normal">Normal</option></select></label>
        <label class="text-sm text-slate-300">Quantile count<input id="unsupQuantileCount" type="number" value="100" min="10" max="1000" step="1" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></label>
        <label class="text-sm text-slate-300">Categorical encoding<select id="unsupEncoding" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"><option value="onehot">One-hot</option><option value="ordinal">Ordinal</option><option value="frequency">Frequency</option><option value="count">Count</option><option value="hashing">Hash buckets</option></select></label>
        <label class="text-sm text-slate-300">Hash buckets<input id="unsupHashingFeatures" type="number" value="256" min="8" max="20000" step="1" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></label>
        <label class="text-sm text-slate-300">Feature extraction<select id="unsupFeatureExtraction" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"><option value="none">None</option><option value="polynomial">Polynomial</option><option value="pca">PCA</option><option value="truncated_svd">Truncated SVD</option></select></label>
        <label class="text-sm text-slate-300">Polynomial degree<input id="unsupPolynomialDegree" type="number" value="2" min="2" max="3" step="1" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></label>
        <label class="text-sm text-slate-300">Components<input id="unsupFeatureComponents" type="number" value="2" min="1" max="500" step="1" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></label>
        <label class="flex items-center gap-2 text-sm text-slate-300"><input id="unsupPolynomialInteractionOnly" type="checkbox" class="rounded border-slate-600 bg-slate-950"> Polynomial interactions only</label>
        <label class="flex items-center gap-2 text-sm text-slate-300"><input id="unsupMissingIndicators" type="checkbox" class="rounded border-slate-600 bg-slate-950"> Add missing-value indicators</label>
        <div class="md:col-span-3"><h3 class="text-sm text-slate-300">Algorithms</h3><div id="unsupervisedAlgorithm" class="mt-1 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3"></div></div>
        <p id="unsupervisedWorkload" class="md:col-span-3 text-xs text-amber-200/80" role="status"></p>
        <label class="text-sm text-slate-300">Random seed<input id="unsupervisedSeed" type="number" value="42" min="0" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></label>
      </div>
      <div class="flex flex-wrap gap-2"><button id="runUnsupervised" type="button" class="rounded-xl bg-sky-500 px-4 py-2 font-semibold text-slate-950">Run Selected Algorithms</button><button type="button" data-reset-paradigm="unsupervised" class="rounded-xl border border-slate-700 px-3 py-2 text-xs">Reset configuration defaults</button><button type="button" data-save-experiment="unsupervised" class="rounded-xl border border-emerald-500/30 px-4 py-2 text-sm text-emerald-300">Save Experiment</button><a href="/dashboard.html" class="rounded-xl border border-sky-500/30 px-4 py-2 text-sm text-sky-300">Open Dashboard</a></div>
      <p id="uStatus" class="text-sm text-slate-300" role="status"></p>
    </div>
    <div id="unsupervisedResult" class="bg-slate-900 border border-slate-800 rounded-2xl p-5 text-sm text-slate-300">No run yet.</div>
  </section>

  <section data-paradigm-panel="semi_supervised" class="hidden space-y-5">
    <div class="bg-slate-900 border border-slate-800 rounded-2xl p-5 space-y-4">
      <div><h2 class="text-xl font-bold">Semi-Supervised Learning</h2><p class="text-sm text-slate-400 mt-1">Choose the known-label column and a reproducible labeled fraction. Test labels stay outside training.</p></div>
      <div class="flex flex-wrap gap-2">
        <label class="cursor-pointer rounded-xl bg-sky-500 px-4 py-2 text-sm font-semibold text-slate-950">Upload dataset<input id="semiDatasetFile" type="file" accept=".csv,.json,.txt,.xlsx" class="hidden"></label>
        <button id="semiImportConfig" type="button" class="rounded-xl border border-slate-700 px-4 py-2 text-sm">Import config</button><input id="semiConfigFile" type="file" accept=".json" class="hidden">
        <button id="semiImportResults" type="button" class="rounded-xl border border-slate-700 px-4 py-2 text-sm">Import results</button><input id="semiResultsFile" type="file" accept=".json" class="hidden">
        <button id="semiExportConfig" type="button" class="rounded-xl border border-slate-700 px-4 py-2 text-sm">Export config</button>
        <button id="semiExportResults" type="button" class="rounded-xl border border-slate-700 px-4 py-2 text-sm">Export results</button>
        <button type="button" data-generate-python="semi_supervised" data-code-source="config" data-filename="mlbench_semi_supervised" class="rounded-xl border border-violet-500/30 px-4 py-2 text-sm text-violet-300">Generate Python Code</button>
        <button type="button" data-generate-python="semi_supervised" data-code-source="result" data-filename="mlbench_semi_supervised_results" class="rounded-xl border border-violet-500/30 px-4 py-2 text-sm text-violet-300">Generate from Results</button>
      </div>
      <p id="semiDatasetName" class="text-xs text-slate-400">No semi-supervised dataset selected.</p>
      <div id="semiDatasetWorkspace"></div>
      <div class="grid md:grid-cols-4 gap-3">
        <label class="text-sm text-slate-300">Target label<select id="semiTarget" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></select></label>
        <div class="md:col-span-4"><h3 class="text-sm text-slate-300">Algorithms</h3><div id="semiAlgorithm" class="mt-1 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3"></div></div>
        <label class="text-sm text-slate-300">Labeled ratio (%)<input id="labeledRatio" type="number" value="30" min="5" max="95" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></label>
        <label class="text-sm text-slate-300">Random seed<input id="semiSeed" type="number" value="42" min="0" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></label>
        <p id="semiWorkload" class="md:col-span-4 text-xs text-amber-200/80" role="status"></p>
      </div>
      <div class="flex flex-wrap gap-2"><button id="runSemi" type="button" class="rounded-xl bg-sky-500 px-4 py-2 font-semibold text-slate-950">Run Selected Algorithms</button><button type="button" data-reset-paradigm="semi_supervised" class="rounded-xl border border-slate-700 px-3 py-2 text-xs">Reset configuration defaults</button><button type="button" data-save-experiment="semi_supervised" class="rounded-xl border border-emerald-500/30 px-4 py-2 text-sm text-emerald-300">Save Experiment</button><a href="/dashboard.html" class="rounded-xl border border-sky-500/30 px-4 py-2 text-sm text-sky-300">Open Dashboard</a></div>
      <p id="semiStatus" class="text-sm text-slate-300" role="status"></p>
    </div>
    <div id="semiResult" class="bg-slate-900 border border-slate-800 rounded-2xl p-5 text-sm text-slate-300">No run yet.</div>
  </section>

  <section data-paradigm-panel="self_supervised" class="hidden space-y-5">
    <div class="bg-slate-900 border border-slate-800 rounded-2xl p-5 space-y-4">
      <div><h2 class="text-xl font-bold">Self-Supervised Learning</h2><p class="text-sm text-slate-400 mt-1">Pretrain representations using input-only reconstruction or contrastive objectives. Optional downstream evaluation uses a separate labeled dataset after pretraining.</p></div>
      <div class="flex flex-wrap gap-2">
        <label class="cursor-pointer rounded-xl bg-sky-500 px-4 py-2 text-sm font-semibold text-slate-950">Upload pretraining data<input id="sslDatasetFile" type="file" accept=".csv,.json,.txt,.xlsx" class="hidden"></label>
        <label class="cursor-pointer rounded-xl border border-slate-700 px-4 py-2 text-sm">Upload downstream evaluation data<input id="sslEvalDatasetFile" type="file" accept=".csv,.json,.txt,.xlsx" class="hidden"></label>
        <button id="sslImportConfig" type="button" class="rounded-xl border border-slate-700 px-4 py-2 text-sm">Import config</button><input id="sslConfigFile" type="file" accept=".json" class="hidden">
        <button id="sslImportResults" type="button" class="rounded-xl border border-slate-700 px-4 py-2 text-sm">Import results</button><input id="sslResultsFile" type="file" accept=".json" class="hidden">
        <button id="sslExportConfig" type="button" class="rounded-xl border border-slate-700 px-4 py-2 text-sm">Export config</button>
        <button id="sslExportResults" type="button" class="rounded-xl border border-slate-700 px-4 py-2 text-sm">Export results</button>
        <button type="button" data-generate-python="self_supervised" data-code-source="config" data-filename="mlbench_self_supervised" class="rounded-xl border border-violet-500/30 px-4 py-2 text-sm text-violet-300">Generate Python Code</button>
        <button type="button" data-generate-python="self_supervised" data-code-source="result" data-filename="mlbench_self_supervised_results" class="rounded-xl border border-violet-500/30 px-4 py-2 text-sm text-violet-300">Generate from Results</button>
      </div>
      <p id="sslDatasetName" class="text-xs text-slate-400">No self-supervised pretraining dataset selected.</p>
      <div id="sslDatasetWorkspace"></div>
      <p id="sslEvalDatasetName" class="text-xs text-slate-400">No downstream evaluation dataset selected (optional).</p>
      <div id="sslEvalDatasetWorkspace"></div>
      <div class="grid md:grid-cols-4 gap-3">
        <div class="md:col-span-4"><h3 class="text-sm text-slate-300">Algorithms</h3><div id="sslAlgorithm" class="mt-1 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3"></div></div>
        <label class="text-sm text-slate-300">Random seed<input id="sslSeed" type="number" value="42" min="0" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></label>
        <label class="text-sm text-slate-300">Downstream target (optional)<select id="sslEvalTarget" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></select></label>
        <label class="text-sm text-slate-300">Feature columns (multi-select)<select id="sslFeatures" multiple size="4" class="mt-1 w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2"></select></label>
        <p id="sslWorkload" class="md:col-span-4 text-xs text-amber-200/80" role="status"></p>
      </div>
      <div class="flex flex-wrap gap-2"><button id="runSSL" type="button" class="rounded-xl bg-sky-500 px-4 py-2 font-semibold text-slate-950">Run Selected Algorithms</button><button type="button" data-reset-paradigm="self_supervised" class="rounded-xl border border-slate-700 px-3 py-2 text-xs">Reset configuration defaults</button><button type="button" data-save-experiment="self_supervised" class="rounded-xl border border-emerald-500/30 px-4 py-2 text-sm text-emerald-300">Save Experiment</button><a href="/dashboard.html" class="rounded-xl border border-sky-500/30 px-4 py-2 text-sm text-sky-300">Open Dashboard</a></div>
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
        <button type="button" data-generate-python="reinforcement" data-code-source="config" data-filename="mlbench_reinforcement" class="rounded-xl border border-violet-500/30 px-4 py-2 text-sm text-violet-300">Generate Python Code</button>
        <button type="button" data-generate-python="reinforcement" data-code-source="result" data-filename="mlbench_reinforcement_results" class="rounded-xl border border-violet-500/30 px-4 py-2 text-sm text-violet-300">Generate from Results</button>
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
        <p id="rlWorkload" class="md:col-span-3 text-xs text-amber-200/80" role="status"></p>
      </div>
      <div class="flex flex-wrap gap-2"><button id="runRL" type="button" class="rounded-xl bg-sky-500 px-4 py-2 font-semibold text-slate-950">Run Selected Algorithms</button><button type="button" data-reset-paradigm="reinforcement" class="rounded-xl border border-slate-700 px-3 py-2 text-xs">Reset configuration defaults</button><button type="button" data-save-experiment="reinforcement" class="rounded-xl border border-emerald-500/30 px-4 py-2 text-sm text-emerald-300">Save Experiment</button><a href="/dashboard.html" class="rounded-xl border border-sky-500/30 px-4 py-2 text-sm text-sky-300">Open Dashboard</a></div>
      <p id="rlStatus" class="text-sm text-slate-300" role="status"></p>
    </div>
    <div id="rlResult" class="bg-slate-900 border border-slate-800 rounded-2xl p-5 text-sm text-slate-300">No run yet.</div>
  </section>
`;
document.body.appendChild(panels);

const pageState = createParadigmState({
  unsupervised: { datasetId: null, fileName: null, columns: [], datasetMetadata: null, config: null, result: null },
  semi_supervised: { datasetId: null, fileName: null, columns: [], datasetMetadata: null, config: null, result: null },
  self_supervised: { datasetId: null, fileName: null, columns: [], datasetMetadata: null, evaluationDatasetId: null, evaluationFileName: null, evaluationColumns: [], evaluationMetadata: null, config: null, result: null },
  reinforcement: { environment: { type: "GridWorld", rows: 4, columns: 4 }, config: null, result: null },
});

function showJson(target, value) {
  target.replaceChildren();
  const models = Array.isArray(value?.models) ? value.models : [];
  for (const model of models) {
    const card = document.createElement("article");
    card.className = "mt-3 rounded-xl border border-slate-800 bg-slate-950/50 p-4";
    const heading = document.createElement("h3"); heading.className = "font-semibold text-white";
    heading.textContent = model.algorithm_name || model.algorithm_id || "Algorithm result";
    const status = document.createElement("p"); status.className = model.status === "success" ? "text-xs text-emerald-300" : "text-xs text-rose-300";
    status.textContent = model.status === "success" ? `Completed · ${Number.isFinite(Number(model.execution_time)) ? Number(model.execution_time).toFixed(3) + " s" : "runtime unavailable"}` : `Failed · ${model.error || "No error detail returned."}`;
    card.append(heading, status);
    const metricEntries = Object.entries(model.metrics || {}).flatMap(([group, values]) => values && typeof values === "object" && !Array.isArray(values) ? Object.entries(values).map(([key, item]) => [`${group} · ${key}`, item]) : [[group, values]]);
    if (metricEntries.length) {
      const metrics = document.createElement("div"); metrics.className = "mt-3 grid gap-2 sm:grid-cols-2 lg:grid-cols-4";
      for (const [label, item] of metricEntries.slice(0, 32)) {
        if (item == null || typeof item === "object") continue;
        const tile = document.createElement("div"); tile.className = "rounded-lg border border-slate-800 px-3 py-2";
        const name = document.createElement("div"); name.className = "text-[10px] uppercase text-slate-500"; name.textContent = label;
        const number = document.createElement("div"); number.className = "font-mono text-sm text-slate-100"; number.textContent = typeof item === "number" && Number.isFinite(item) ? Number(item.toPrecision(5)).toString() : String(item);
        tile.append(name, number); metrics.append(tile);
      }
      card.append(metrics);
    }
    const charts = paradigmVisuals(model);
    if (charts.length) {
      const visualHost = document.createElement("div"); visualHost.className = "mt-3 grid gap-3 lg:grid-cols-2";
      for (const markup of charts.slice(0, 6)) { const chart = document.createElement("div"); chart.innerHTML = markup; visualHost.append(chart); }
      card.append(visualHost);
    } else if (model.status === "success") {
      const unavailable = document.createElement("p"); unavailable.className = "mt-3 text-xs text-slate-500";
      unavailable.textContent = "No compatible retained values were returned for a chart."; card.append(unavailable);
    }
    target.append(card);
    if (!model.details) continue;
    const section = document.createElement("details");
    section.className = "mt-3 rounded-xl border border-slate-800 p-3";
    const summary = document.createElement("summary");
    summary.className = "cursor-pointer text-sky-300";
    summary.textContent = "Technical data · retained fitted/result JSON";
    const pre = document.createElement("pre");
    pre.className = "mt-3 max-h-[32rem] overflow-auto rounded-xl bg-slate-950 p-4 text-xs text-slate-200";
    pre.textContent = JSON.stringify(model.details, null, 2);
    section.append(summary, pre);
    const tableDefinition = retainedResultTable(model);
    if (tableDefinition) {
      const tableHost = document.createElement("div"); tableHost.className = "mt-3"; section.append(tableHost);
      mountDataTable(tableHost, tableDefinition);
    }
    card.append(section);
    if (value.run_id && model.status === "success") {
      const link = document.createElement("a");
      link.className = "inline-block mt-2 rounded-lg border border-sky-500/30 px-3 py-1 text-xs text-sky-300";
      link.textContent = fittedInspectionLabel(model.algorithm_id);
      link.href = `/tree-visualization.html?run_id=${encodeURIComponent(value.run_id)}&algorithm_id=${encodeURIComponent(model.algorithm_id)}`;
      link.target = "_blank"; link.rel = "noopener noreferrer"; card.append(link);
    }
  }
  const full = document.createElement("details");
  full.className = "mt-3 rounded-xl border border-slate-800 p-3";
  const summary = document.createElement("summary"); summary.className = "cursor-pointer text-slate-300"; summary.textContent = "Full serialized JSON · technical view";
  const pre = document.createElement("pre"); pre.className = "mt-3 max-h-[32rem] overflow-auto rounded-xl bg-slate-950 p-4 text-xs text-slate-200"; pre.textContent = JSON.stringify(value, null, 2);
  full.append(summary, pre); target.append(full);
}

function retainedResultTable(model) {
  const details = model.details || model.detailed_results || {};
  const labels = Array.isArray(details.labels) ? details.labels : null;
  const anomalies = Array.isArray(details.anomaly_scores) ? details.anomaly_scores : null;
  const transformed = Array.isArray(details.transformed_values) ? details.transformed_values : null;
  const predictions = Array.isArray(details.predictions) ? details.predictions : null;
  const actual = Array.isArray(details.actual) ? details.actual : null;
  const embeddings = Array.isArray(details.pretraining?.embeddings) ? details.pretraining.embeddings : null;
  const qTable = Array.isArray(details.q_table) ? details.q_table : null;
  const matrix = transformed || embeddings;
  let columns = [];
  let length = 0;
  let source = "";
  if (labels || anomalies) {
    length = Math.max(labels?.length || 0, anomalies?.length || 0); source = anomalies ? "Anomaly scores and labels in input order" : "Cluster assignments in input order";
    columns = [{ key: "row", label: "Input row", type: "numeric", role: "meta" }];
    if (labels) columns.push({ key: "label", label: anomalies ? "Outlier label" : "Cluster", type: "categorical", role: "predicted" });
    if (anomalies) columns.push({ key: "score", label: "Anomaly score", type: "numeric", role: "derived" });
  } else if (matrix?.length && Array.isArray(matrix[0])) {
    length = matrix.length; source = transformed ? "Retained embedding coordinates in input order" : "Retained self-supervised embeddings in pretraining input order";
    columns = [{ key: "row", label: "Input row", type: "numeric", role: "meta" }, ...matrix[0].map((_, index) => ({ key: `component_${index + 1}`, label: `Component ${index + 1}`, type: "numeric", role: "derived" }))];
  } else if (predictions) {
    length = predictions.length; source = "Retained semi-supervised evaluation rows in returned order; original dataset row IDs were not retained.";
    columns = [{ key: "row", label: "Evaluation row", type: "numeric", role: "meta" }];
    if (actual) columns.push({ key: "actual", label: "Actual target", type: "categorical", role: "target" });
    columns.push({ key: "prediction", label: "Inferred label", type: "categorical", role: "predicted" });
  } else if (qTable?.length && Array.isArray(qTable[0])) {
    length = qTable.length; source = "Retained state-action values; no episodes were rerun for this table.";
    columns = [{ key: "row", label: "State", type: "numeric", role: "meta" }, ...qTable[0].map((_, index) => ({ key: `action_${index + 1}`, label: `Action ${index + 1}`, type: "numeric", role: "probability" }))];
  }
  if (!length) return null;
  const rows = Array.from({ length }, (_, index) => index);
  return {
    columns,
    rows,
    caption: source,
    getRowId: (index) => index,
    getRowLabel: (index) => String(index + 1),
    getValue: (index, column) => {
      if (column.key === "row") return index + 1;
      if (column.key === "label") return labels?.[index] ?? null;
      if (column.key === "score") return anomalies?.[index] ?? null;
      if (column.key === "actual") return actual?.[index] ?? null;
      if (column.key === "prediction") return predictions?.[index] ?? null;
      if (column.key.startsWith("component_")) return matrix?.[index]?.[Number(column.key.slice(10)) - 1] ?? null;
      if (column.key.startsWith("action_")) return qTable?.[index]?.[Number(column.key.slice(7)) - 1] ?? null;
      return null;
    },
    onStatus: () => {},
  };
}

function runSummary(label, result) {
  const models = result.models || [];
  const succeeded = models.filter((model) => model.status === "success").length;
  return `${label} complete: ${succeeded} succeeded, ${models.length - succeeded} failed.`;
}

function fittedInspectionLabel(algorithmId) {
  if (["q_learning", "sarsa", "expected_sarsa", "double_q_learning", "monte_carlo_control", "n_step_sarsa", "dyna_q"].includes(algorithmId)) return "View Q-Table";
  if (["kmeans", "minibatch_kmeans"].includes(algorithmId)) return "View Centroids";
  if (["agglomerative", "hdbscan"].includes(algorithmId)) return "View Dendrogram";
  if (["pca", "kernel_pca", "fast_ica", "truncated_svd", "nmf"].includes(algorithmId)) return "View Components";
  if (["isolation_forest", "local_outlier_factor", "one_class_svm"].includes(algorithmId)) return "View Anomaly Details";
  return "View Fitted Model";
}

function addRetainedInspection(target, models, runId) {
  target.querySelectorAll("article").forEach((card, index) => {
    const model = models[index];
    if (!model?.details) return;
    const details = document.createElement("details");
    details.className = "mt-3 rounded-lg border border-slate-800 p-3";
    const summary = document.createElement("summary"); summary.className = "cursor-pointer text-sky-300";
    summary.textContent = "View retained representation / policy data";
    const pre = document.createElement("pre"); pre.className = "mt-2 max-h-96 overflow-auto rounded bg-slate-950 p-3 text-xs text-slate-200";
    details.addEventListener("toggle", () => {
      if (!details.open || details.dataset.loaded) return;
      const shown = structuredClone(model.details);
      if (shown.pretraining?.embeddings?.length > 500) {
        shown.pretraining.embeddings = shown.pretraining.embeddings.slice(0, 500);
        shown.pretraining.embeddings_sampled = true;
      }
      if (shown.pretraining?.loss_history?.length > 500) {
        shown.pretraining.loss_history = shown.pretraining.loss_history.slice(0, 500);
        shown.pretraining.loss_history_sampled = true;
      }
      pre.textContent = `${JSON.stringify(shown, null, 2)}\n\nSource: existing benchmark result; no estimator was refitted.`;
      details.dataset.loaded = "true";
    });
    details.append(summary, pre); card.append(details);
    if (runId && model.status === "success") {
      const link = document.createElement("a");
      link.className = "mt-2 inline-block rounded-lg border border-sky-500/30 px-3 py-1 text-xs text-sky-300";
      link.textContent = fittedInspectionLabel(model.algorithm_id);
      link.href = `/tree-visualization.html?run_id=${encodeURIComponent(runId)}&algorithm_id=${encodeURIComponent(model.algorithm_id)}`;
      link.target = "_blank"; link.rel = "noopener noreferrer"; card.append(link);
    }
  });
}

function showSelfSupervisedResult(target, result) {
  const cards = (result.models || []).map((model) => {
    const training = model.metrics?.pretraining || {};
    const downstream = model.metrics?.downstream;
    const charts = paradigmVisuals(model);
    return `<article class="rounded-xl border border-slate-800 bg-slate-950/50 p-4">
      <div class="flex flex-wrap justify-between gap-2"><h3 class="font-bold text-white">${escapeHtml(model.algorithm_name || model.name || model.algorithm_id)}</h3><span class="${model.status === "success" ? "text-emerald-300" : "text-rose-300"}">${escapeHtml(model.status)}</span></div>
      <p class="mt-2 text-xs text-slate-400">Pretraining · ${training.embedding_dimensions ?? "—"} embedding dimensions · ${training.pretraining_samples ?? "—"} samples · final loss ${training.final_training_loss ?? training.reconstruction_loss ?? training.contrastive_loss ?? "—"} · ${Number(model.execution_time || 0).toFixed(3)} s</p>
      <div class="mt-3 grid gap-3 lg:grid-cols-2">${charts.join("") || `<p class="text-xs text-slate-500">No retained embedding or loss values are available for a chart.</p>`}</div>
      <div class="mt-3 rounded-lg border border-slate-800 p-3 text-xs"><strong class="text-white">Downstream evaluation</strong>${downstream ? `<p class="mt-1 text-slate-300">Accuracy: ${downstream.accuracy ?? "—"} · evaluation samples: ${downstream.evaluation_samples ?? "—"}</p>` : `<p class="mt-1 text-slate-500">Not run; no separate labeled evaluation dataset was supplied.</p>`}</div>
      ${model.error ? `<p class="mt-2 text-sm text-rose-300">${escapeHtml(model.error)}</p>` : ""}
    </article>`;
  }).join("");
  target.innerHTML = `<div class="space-y-3"><h2 class="font-bold text-white">Self-Supervised Results</h2>${cards || `<p>No self-supervised results are present.</p>`}</div>`;
  addRetainedInspection(target, result.models || [], result.run_id);
}

function showReinforcementResult(target, result) {
  const cards = (result.models || []).map((model) => {
    const training = model.metrics?.training;
    const evaluation = model.metrics?.evaluation;
    const metrics = (label, values) => values
      ? `<div class="rounded-lg border border-slate-800 p-3"><strong class="text-white">${label}</strong>
          <p class="mt-1 text-slate-300">Average reward: ${values.average_reward ?? "—"} · Discounted return: ${values.average_discounted_return ?? "—"} · Success rate: ${values.success_rate ?? "—"} · Average steps: ${values.average_episode_length ?? "—"} · Episodes: ${values.episode_count ?? "—"}</p>
          <p class="mt-1 text-xs text-slate-400">Terminated: ${values.terminated_episodes ?? "—"} · Truncated: ${values.truncated_episodes ?? "—"} · Environment steps: ${values.total_environment_steps ?? "—"}</p>
        </div>`
      : "";
    return `<article class="space-y-2 rounded-xl border border-slate-800 bg-slate-950/50 p-4">
      <div class="flex flex-wrap justify-between gap-2"><h3 class="font-bold text-white">${escapeHtml(model.algorithm_name || model.name || model.algorithm_id)}</h3><span class="${model.status === "success" ? "text-emerald-300" : "text-rose-300"}">${escapeHtml(model.status)}</span></div>
      ${metrics("Training metrics", training)}
      ${metrics("Evaluation metrics (policy frozen; no learning updates)", evaluation)}
      <div class="grid min-w-0 gap-3">${paradigmVisuals(model).join("") || `<p class="text-xs text-slate-500">No retained reward or policy values are available for a chart.</p>`}</div>
      <p class="text-xs text-slate-500">Evaluation policy: ${escapeHtml(model.metrics?.evaluation_policy || "—")} · Evaluation episodes use separate seeds in the same environment.</p>
      ${model.error ? `<p class="text-sm text-rose-300">${escapeHtml(model.error)}</p>` : ""}
    </article>`;
  }).join("");
  target.innerHTML = `<div class="space-y-3"><h2 class="font-bold text-white">Reinforcement Results</h2><p class="text-xs text-slate-400">Evaluation episodes are separate from training and do not update the learned policy; they use the same environment distribution, not a held-out environment. Truncation is the configured per-episode time limit and remains eligible for value bootstrapping.</p>${cards || `<p>No reinforcement results are present.</p>`}</div>`;
  addRetainedInspection(target, result.models || [], result.run_id);
}

async function finishParadigmJob(paradigm, jobId, status, resultId) {
  const job = await waitForBackgroundResult(jobId, getBackgroundJob, {
    onStatus: (current) => { status.textContent = `${current.status}: ${current.stage || "waiting for worker"}. You can manage the job from Job Manager.`; },
  });
  if (job.operation !== paradigm) throw new Error(`This job contains ${job.operation} results, not ${paradigm.replaceAll("_", " ")} results.`);
  const result = job.result;
  const state = pageState[paradigm];
  state.result = result;
  storeCurrentDashboardResult(result, {
    paradigm,
    config: result.configuration || state.config || {},
    dataset: {
      name: state.fileName || state.evaluationFileName || state.environment?.type || null,
      rows: state.datasetMetadata?.total_rows ?? null,
      columns: state.datasetMetadata?.columns?.length ?? null,
    },
  });
  const target = document.getElementById(resultId);
  if (paradigm === "self_supervised") showSelfSupervisedResult(target, result);
  else if (paradigm === "reinforcement") showReinforcementResult(target, result);
  else showJson(target, result);
  status.textContent = runSummary(paradigm.replaceAll("_", " "), result);
}

function setPage(page) {
  setParadigmPageVisibility(page, {
    supervisedPanel: supervised,
    panelsContainer: panels,
    paradigmPanels: document.querySelectorAll("[data-paradigm-panel]"),
  });
  document.querySelectorAll("[data-paradigm-page]").forEach((button) => {
    const active = button.dataset.paradigmPage === page;
    button.className = `paradigm-nav px-4 py-2 rounded-xl text-sm font-semibold ${active ? "bg-sky-500 text-slate-950" : "bg-slate-900 text-slate-300 border border-slate-700"}`;
  });
}

async function applyAdvisorPlan(plan) {
  const paradigm = plan?.paradigm;
  if (!Object.hasOwn(pageState, paradigm) || paradigm === "supervised") throw new Error("Advisor plan does not target a supported learning page.");
  if (plan.slot === "evaluation" || plan.dataset_id !== pageState[paradigm].datasetId) throw new Error("Advisor plan dataset does not match the active page dataset. Select the same saved dataset and re-analyze.");
  const previous = configFor(paradigm);
  try { sessionStorage.setItem(`mlbench.advisor.previous.${paradigm}.v1`, JSON.stringify(previous)); } catch { /* Optional restore snapshot. */ }
  const merged = { ...previous, ...plan.config, learning_paradigm: paradigm };
  if (paradigm === "unsupervised") merged.task_type = plan.task;
  if (paradigm === "semi_supervised" && plan.config.roles) merged.roles = { ...previous.roles, ...plan.config.roles };
  if (plan.config.preprocessing) merged.preprocessing = { ...previous.preprocessing, ...plan.config.preprocessing };
  await applyConfig(paradigm, merged);
  pageState[paradigm].config = merged;
  localStorage.setItem(`mlBenchmark:${paradigm}:config`, JSON.stringify(merged));
  let restore = document.getElementById("advisorRestoreParadigm");
  if (!restore) {
    restore = document.createElement("button"); restore.id = "advisorRestoreParadigm"; restore.type = "button";
    restore.className = "fixed bottom-4 right-4 z-50 rounded-lg border border-violet-500/50 bg-slate-900 px-3 py-2 text-xs text-violet-200";
    restore.textContent = "Restore previous configuration";
    restore.addEventListener("click", async () => {
      const snapshot = JSON.parse(sessionStorage.getItem(`mlbench.advisor.previous.${paradigm}.v1`) || "null");
      if (!snapshot) return;
      await applyConfig(paradigm, snapshot); pageState[paradigm].config = snapshot;
      localStorage.setItem(`mlBenchmark:${paradigm}:config`, JSON.stringify(snapshot)); restore.remove();
      sessionStorage.removeItem(`mlbench.advisor.previous.${paradigm}.v1`);
    });
    document.body.append(restore);
  }
  return merged;
}
window.mlbenchApplyAdvisorPlan = applyAdvisorPlan;

document.querySelectorAll("[data-paradigm-page]").forEach((button) => {
  button.addEventListener("click", () => setPage(button.dataset.paradigmPage));
});

function fileWorkflow({ paradigm, inputId, statusId }) {
  const input = document.getElementById(inputId);
  const status = document.getElementById(statusId);
  input.addEventListener("change", async () => {
    const file = input.files?.[0];
    if (!file) return;
    if (datasetWorkspaces[paradigm]?.hasUnsavedChanges() && !window.confirm("The dataset editor has unapplied changes. Uploading another dataset will discard those browser-only changes. Continue?")) {
      input.value = "";
      return;
    }
    status.textContent = `Uploading ${file.name} for ${paradigm.replaceAll("_", " ")}…`;
    try {
      const preview = await previewDataset(file, paradigm);
      onTabularDatasetApplied(paradigm, "primary", { preview, datasetId: preview.dataset_id, file, original: false });
      datasetWorkspaces[paradigm]?.refreshDatasetState();
      status.textContent = "Upload complete. This dataset is isolated to this learning page.";
    } catch (error) {
      status.textContent = error.message;
    } finally {
      input.value = "";
    }
  });
}

function fillSemiTarget(columns, chooseDefault = true) {
  const select = document.getElementById("semiTarget");
  const savedTarget = Object.entries(pageState.semi_supervised.config?.roles || {})
    .find(([, role]) => ["target", "target_clf"].includes(role))?.[0];
  const current = savedTarget || select.value;
  select.innerHTML = `<option value="">Select target label</option>${columns.map((column) =>
    `<option value="${escapeHtml(column.name)}">${escapeHtml(column.name)}</option>`
  ).join("")}`;
  if (columns.some((column) => column.name === current)) select.value = current;
  else if (chooseDefault && columns.length) select.value = columns[columns.length - 1].name;
  else select.value = "";
}

function populateSslColumns() {
  const state = pageState.self_supervised;
  const featureSelect = document.getElementById("sslFeatures");
  const configured = pageState.self_supervised.config?.feature_columns;
  const hasConfiguredFeatures = Array.isArray(configured);
  const selected = new Set(configured ?? Array.from(featureSelect.selectedOptions, (option) => option.value));
  featureSelect.innerHTML = state.columns
    .filter((column) => column.detected_type === "Numeric")
    .map((column) => `<option value="${escapeHtml(column.name)}">${escapeHtml(column.name)}</option>`)
    .join("");
  Array.from(featureSelect.options).forEach((option) => {
    option.selected = hasConfiguredFeatures ? selected.has(option.value) : selected.size ? selected.has(option.value) : true;
  });
  const targetSelect = document.getElementById("sslEvalTarget");
  const previous = targetSelect.value;
  targetSelect.innerHTML = `<option value="">No downstream target</option>${state.evaluationColumns.map((column) =>
    `<option value="${escapeHtml(column.name)}">${escapeHtml(column.name)}</option>`
  ).join("")}`;
  if (state.evaluationColumns.some((column) => column.name === previous)) targetSelect.value = previous;
}

function onTabularDatasetApplied(paradigm, slot, result) {
  const state = pageState[paradigm];
  const { preview, datasetId, file, original, edited } = result;
  state.result = null;
  removeCurrentDashboardResult(paradigm);
  const resultId = paradigm === "unsupervised" ? "unsupervisedResult" : paradigm === "semi_supervised" ? "semiResult" : "sslResult";
  document.getElementById(resultId).textContent = "Dataset changed. Run the selected algorithms again to produce new results.";
  let removedConfiguration = false;
  if (slot === "evaluation") {
    state.evaluationDatasetId = datasetId;
    state.evaluationFileName = preview.filename;
    state.evaluationColumns = preview.columns || [];
    if (state.config && !state.evaluationColumns.some((column) => column.name === state.config.evaluation_target)) {
      removedConfiguration = Boolean(state.config.evaluation_target);
      state.config = { ...state.config, evaluation_target: null };
    }
    document.getElementById("sslEvalDatasetName").textContent = `${preview.filename} · ${preview.rows} rows · downstream evaluation only`;
    state.evaluationMetadata = { total_rows: preview.total_rows ?? preview.rows, columns: state.evaluationColumns };
    localStorage.setItem("mlBenchmark:self_supervised:evaluationDataset", JSON.stringify({ dataset_id: datasetId, filename: preview.filename, total_rows: preview.total_rows ?? preview.rows, columns: state.evaluationColumns }));
  } else {
    state.datasetId = datasetId;
    state.fileName = preview.filename;
    state.columns = preview.columns || [];
    state.datasetMetadata = { total_rows: preview.total_rows ?? preview.rows, columns: state.columns };
    if (state.config && paradigm === "unsupervised") {
      const reference = state.config.reference_column;
      if (reference && !state.columns.some((column) => column.name === reference)) {
        removedConfiguration = true;
        state.config = { ...state.config, reference_column: null };
        document.getElementById("unsupervisedReference").value = "";
      }
    } else if (state.config && paradigm === "semi_supervised") {
      const allowed = new Set(state.columns.map((column) => column.name));
      const roles = Object.entries(state.config.roles || {}).filter(([column]) => allowed.has(column));
      removedConfiguration = roles.length !== Object.keys(state.config.roles || {}).length;
      state.config = { ...state.config, roles: Object.fromEntries(roles) };
    } else if (state.config && paradigm === "self_supervised") {
      const numeric = new Set(state.columns.filter((column) => column.detected_type === "Numeric").map((column) => column.name));
      const features = (state.config.feature_columns || []).filter((column) => numeric.has(column));
      removedConfiguration = features.length !== (state.config.feature_columns || []).length;
      state.config = { ...state.config, feature_columns: features, evaluation_feature_columns: features };
    }
    const labelId = paradigm === "unsupervised" ? "uDatasetName" : paradigm === "semi_supervised" ? "semiDatasetName" : "sslDatasetName";
    document.getElementById(labelId).textContent = `${preview.filename} · ${preview.rows} rows · ${preview.total_columns} columns${original ? " · original restored" : ""}`;
    localStorage.setItem(`mlBenchmark:${paradigm}:dataset`, JSON.stringify({ dataset_id: datasetId, filename: preview.filename, total_rows: preview.total_rows ?? preview.rows, columns: state.columns }));
    if (paradigm === "semi_supervised") fillSemiTarget(state.columns, !edited && !original);
    if (paradigm === "self_supervised") populateSslColumns();
    if (state.config) localStorage.setItem(`mlBenchmark:${paradigm}:config`, JSON.stringify(state.config));
  }
  if (slot === "evaluation") populateSslColumns();
  const statusId = paradigm === "unsupervised" ? "uStatus" : paradigm === "semi_supervised" ? "semiStatus" : "sslStatus";
  document.getElementById(statusId).textContent = `Dataset updated. Review ${slot === "evaluation" ? "downstream target" : "target and feature"} selections before running.${removedConfiguration ? " Settings for removed or incompatible columns were cleared." : ""}`;
}

const datasetWorkspaces = {
  unsupervised: mountDatasetWorkspace(document.getElementById("uDatasetWorkspace"), {
    paradigm: "unsupervised", getDatasetId: () => pageState.unsupervised.datasetId,
    getFilename: () => pageState.unsupervised.fileName,
    getTargetColumn: () => document.getElementById("unsupervisedReference").value.trim() || null,
    onApplied: (result) => onTabularDatasetApplied("unsupervised", "primary", result),
    onDeleted: (id) => clearDeletedDataset("unsupervised", "datasetId", id),
  }),
  semi_supervised: mountDatasetWorkspace(document.getElementById("semiDatasetWorkspace"), {
    paradigm: "semi_supervised", getDatasetId: () => pageState.semi_supervised.datasetId,
    getFilename: () => pageState.semi_supervised.fileName,
    getTargetColumn: () => document.getElementById("semiTarget").value || null,
    onApplied: (result) => onTabularDatasetApplied("semi_supervised", "primary", result),
    onDeleted: (id) => clearDeletedDataset("semi_supervised", "datasetId", id),
  }),
  self_supervised: mountDatasetWorkspace(document.getElementById("sslDatasetWorkspace"), {
    paradigm: "self_supervised", getDatasetId: () => pageState.self_supervised.datasetId,
    getFilename: () => pageState.self_supervised.fileName,
    onApplied: (result) => onTabularDatasetApplied("self_supervised", "primary", result),
    onDeleted: (id) => clearDeletedDataset("self_supervised", "datasetId", id),
  }),
  self_supervised_evaluation: mountDatasetWorkspace(document.getElementById("sslEvalDatasetWorkspace"), {
    paradigm: "self_supervised", slot: "evaluation", getDatasetId: () => pageState.self_supervised.evaluationDatasetId,
    getFilename: () => pageState.self_supervised.evaluationFileName,
    getTargetColumn: () => document.getElementById("sslEvalTarget").value || null,
    onApplied: (result) => onTabularDatasetApplied("self_supervised", "evaluation", result),
    onDeleted: (id) => clearDeletedDataset("self_supervised", "evaluationDatasetId", id),
  }),
};

function clearDeletedDataset(paradigm, field, datasetId) {
  const state = pageState[paradigm];
  if (state?.[field] !== datasetId) return;
  state[field] = null;
  const workspaceKey = paradigm === "self_supervised" && field === "evaluationDatasetId" ? "self_supervised_evaluation" : paradigm;
  const workspace = datasetWorkspaces[workspaceKey];
  workspace?.refreshDatasetState();
  if (field === "datasetId") {
    state.fileName = null;
    state.columns = [];
    state.datasetMetadata = null;
    try { localStorage.removeItem(`mlBenchmark:${paradigm}:dataset`); } catch { /* Browser storage is optional. */ }
  } else {
    state.evaluationFileName = null;
    state.evaluationColumns = [];
    state.evaluationMetadata = null;
    try { localStorage.removeItem("mlBenchmark:self_supervised:evaluationDataset"); } catch { /* Browser storage is optional. */ }
  }
}

fileWorkflow({ paradigm: "unsupervised", inputId: "uDatasetFile", statusId: "uStatus" });
fileWorkflow({ paradigm: "semi_supervised", inputId: "semiDatasetFile", statusId: "semiStatus" });
fileWorkflow({ paradigm: "self_supervised", inputId: "sslDatasetFile", statusId: "sslStatus" });

document.getElementById("sslEvalDatasetFile").addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  if (!file) return;
  if (datasetWorkspaces.self_supervised_evaluation.hasUnsavedChanges() && !window.confirm("The evaluation dataset editor has unapplied changes. Uploading another dataset will discard those browser-only changes. Continue?")) {
    event.target.value = "";
    return;
  }
  const status = document.getElementById("sslStatus");
  status.textContent = `Uploading downstream evaluation data ${file.name}…`;
  try {
    const preview = await previewDataset(file, "self_supervised");
    onTabularDatasetApplied("self_supervised", "evaluation", { preview, datasetId: preview.dataset_id, file, original: false });
    datasetWorkspaces.self_supervised_evaluation.refreshDatasetState();
    status.textContent = "Downstream dataset uploaded separately. Its labels are excluded from pretraining.";
  } catch (error) {
    status.textContent = error.message;
  } finally {
    event.target.value = "";
  }
});

let algorithmCatalog = [];
const algorithmSelections = {
  unsupervised: { selected: [], parameters: {}, instances: [] },
  semi_supervised: { selected: [], parameters: {}, instances: [] },
  self_supervised: { selected: [], parameters: {}, instances: [] },
  reinforcement: { selected: [], parameters: {}, instances: [] },
};

const algorithmSelectors = {
  unsupervised: { elementId: "unsupervisedAlgorithm", category: null },
  semi_supervised: { elementId: "semiAlgorithm", category: "classification" },
  self_supervised: { elementId: "sslAlgorithm", category: null },
  reinforcement: { elementId: "rlAlgorithm", category: "value_based", showParameters: true },
};

function updateParadigmCostEstimate(paradigm) {
  const outputId = {
    unsupervised: "unsupervisedWorkload", semi_supervised: "semiWorkload",
    self_supervised: "sslWorkload", reinforcement: "rlWorkload",
  }[paradigm];
  const output = document.getElementById(outputId);
  if (!output || !algorithmCatalog.length) return;
  const selection = algorithmSelections[paradigm];
  const config = configFor(paradigm);
  if (paradigm === "reinforcement") {
    const episodes = Number(config.episodes || 0);
    const evaluationEpisodes = Number(config.evaluation_episodes || 0);
    const maxSteps = Number(config.max_steps_per_episode || 0);
    const primary = selection.selected.map((id) => ({ id, parameters: config.algorithm_params?.[id] || {} }));
    const instances = selection.instances.map((instance) => ({ id: instance.algorithm_id, parameters: instance.parameters || {} }));
    const configurations = [...primary, ...instances];
    const environmentSteps = configurations.length * (episodes + evaluationEpisodes) * maxSteps;
    const planningUpdates = configurations.reduce((sum, item) => item.id === "dyna_q"
      ? sum + episodes * maxSteps * Number(item.parameters.planning_steps ?? algorithmCatalog.find((entry) => entry.id === item.id)?.default_parameters?.planning_steps ?? 5)
      : sum, 0);
    const workUnits = environmentSteps + planningUpdates;
    output.textContent = `Estimated environment steps: ${environmentSteps.toLocaleString()} · Dyna-Q planning updates: ${planningUpdates.toLocaleString()} · total work units: ${workUnits.toLocaleString()} (estimate, not elapsed time or memory); server hard limit: 5,000,000.${workUnits > 5_000_000 ? " This workload will be rejected." : ""}`;
    return;
  }
  const rows = Number(pageState[paradigm].datasetMetadata?.total_rows || 0);
  if (!rows) {
    output.textContent = "Local resource estimate appears after a dataset is selected; server-side limits remain authoritative.";
    return;
  }
  const features = paradigm === "self_supervised"
    ? config.feature_columns.length
    : Object.values(config.roles || {}).filter((role) => ["num", "cat", "feature"].includes(role)).length;
  const roleValues = Object.values(config.roles || {});
  const estimate = estimateNonSupervisedWorkload({
    algorithms: algorithmCatalog, selected: selection.selected, algorithmInstances: selection.instances,
    algorithmParams: config.algorithm_params || {}, rows, features,
    preprocessing: paradigm === "unsupervised" ? config.preprocessing : {},
    numericFeatures: paradigm === "unsupervised" ? roleValues.filter((role) => role === "num").length : features,
    categoricalFeatures: paradigm === "unsupervised" ? roleValues.filter((role) => role === "cat").length : 0,
    taskType: config.task_type,
  });
  if (!estimate) {
    output.textContent = "Select an algorithm to estimate its resource workload locally.";
    return;
  }
  const memory = estimate.pairwiseBytes
    ? `; estimated temporary working memory ${estimate.pairwiseBytes.toLocaleString()} bytes of the existing ${estimate.pairwiseBytesLimit.toLocaleString()}-byte limit` : "";
  output.textContent = `Estimated workload: ${estimate.operations.toLocaleString()} operation-proxy units (not fit-call count, elapsed time, or RSS)${memory}. ${estimate.exceedsLimit ? "The estimate exceeds an existing server hard limit; reduce rows or settings." : "Server-side hard limits are enforced before expensive fitting."}`;
}

function configurationOwner(element, instance) {
  const owners = Array.from(element.querySelectorAll("[data-variant-owner-key], [data-instance-owner-key]"));
  return owners.find((owner) => instance.selection_variant_key
    ? owner.dataset.variantOwnerKey === instance.selection_variant_key
    : owner.dataset.instanceOwnerKey === instance.instance_id);
}

function newParadigmConfigurationInstanceId() {
  const random = globalThis.crypto?.randomUUID?.().replaceAll("-", "") ||
    `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 12)}`;
  return `cfg_${random}`;
}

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
    instances: selection.instances,
    allowDuplication: true,
    showParameters: selector.showParameters !== false,
  });
  if (!element.dataset.configurationDuplicationListener) {
    element.addEventListener("click", (clickEvent) => {
      const rename = clickEvent.target.closest?.("[data-rename-configuration]");
      const remove = clickEvent.target.closest?.("[data-delete-configuration]");
      const current = algorithmSelections[paradigm];
      if (rename) {
        const instance = current.instances.find((item) => item.instance_id === rename.dataset.renameConfiguration);
        if (!instance) return;
        const value = globalThis.prompt?.("Configuration name", instance.label || instance.algorithm_id);
        if (value == null) return;
        const label = value.trim();
        if (!label || label.length > 120) return window.alert("Configuration name must contain 1 to 120 characters.");
        instance.label = label;
        renderSelector(paradigm, algorithmSelectors[paradigm].category);
        return;
      }
      if (remove) {
        const instanceId = remove.dataset.deleteConfiguration;
        const instance = current.instances.find((item) => item.instance_id === instanceId);
        if (!instance || !globalThis.confirm?.(`Delete configuration '${instance.label || instance.algorithm_id}'?`)) return;
        current.instances = current.instances.filter((item) => item.instance_id !== instanceId);
        current.selected = selectedAlgorithmIds(element);
        renderSelector(paradigm, algorithmSelectors[paradigm].category);
        updateParadigmCostEstimate(paradigm);
        return;
      }
      const button = clickEvent.target.closest?.("[data-duplicate-configuration]");
      if (!button) return;
      let source = current.instances.find((item) => item.instance_id === button.dataset.duplicateInstance ||
        item.selection_variant_key === button.dataset.duplicateVariant);
      if (!source && button.dataset.duplicateVariant) {
        const checkbox = element.querySelector(`[data-variant-key="${button.dataset.duplicateVariant}"]`);
        const algorithm = algorithmCatalog.find((item) => item.id === checkbox?.dataset.variantAlgorithm);
        if (algorithm) source = createAlgorithmVariantInstance(algorithm, checkbox.dataset.variantParameter,
          JSON.parse(checkbox.dataset.variantValue), newParadigmConfigurationInstanceId);
      }
      if (!source && button.dataset.duplicateAlgorithm) {
        const algorithm = algorithmCatalog.find((item) => item.id === button.dataset.duplicateAlgorithm);
        if (algorithm) source = { algorithm_id: algorithm.id, label: algorithm.name, parameters: structuredClone(algorithm.parameters || {}) };
      }
      if (!source) return;
      const owner = button.parentElement.querySelector("[data-parameter-owner], [data-variant-parameter-owner]");
      const parameters = owner ? readParameterOwner(owner) : structuredClone(source.parameters || {});
      const duplicate = { instance_id: newParadigmConfigurationInstanceId(), algorithm_id: source.algorithm_id,
        label: configurationCopyLabel(source.label || source.algorithm_id, current.instances, source.algorithm_id), parameters };
      const identical = current.instances.some((item) => item.algorithm_id === duplicate.algorithm_id &&
        JSON.stringify(item.parameters || {}) === JSON.stringify(parameters));
      if (identical && globalThis.confirm && !globalThis.confirm("This configuration has identical effective parameters to an active configuration. Create another independent fit anyway?")) return;
      current.instances.push(duplicate);
      renderSelector(paradigm, algorithmSelectors[paradigm].category);
      updateParadigmCostEstimate(paradigm);
    });
    element.dataset.configurationDuplicationListener = "true";
  }
  element.onchange = (event) => {
    const target = event.target;
    if (target?.matches?.("[data-selection-variant]")) {
      const existing = selection.instances.find((item) => item.selection_variant_key === target.dataset.variantKey);
      if (target.dataset.nativeDefault === "true") {
        const parent = element.querySelector(`[data-algorithm-selection][value="${target.dataset.variantAlgorithm}"]`);
        if (parent) parent.checked = target.checked;
      } else if (target.checked && !existing) {
        const algorithm = algorithmCatalog.find((item) => item.id === target.dataset.variantAlgorithm);
        const instance = createAlgorithmVariantInstance(algorithm, target.dataset.variantParameter,
          JSON.parse(target.dataset.variantValue), newParadigmConfigurationInstanceId);
        const owner = target.closest("[data-variant-option]")?.querySelector("[data-variant-parameter-owner]");
        if (owner) instance.parameters = readParameterOwner(owner);
        selection.instances.push(instance);
      } else if (!target.checked && existing) {
        selection.instances = removeAlgorithmVariantInstance(selection.instances, target.dataset.variantKey);
      }
    } else if (target?.matches?.("[data-saved-instance-selection]") && !target.checked) {
      selection.instances = selection.instances.filter((item) => item.instance_id !== target.dataset.instanceId);
    }
    selection.selected = selectedAlgorithmIds(element);
    selection.instances = selection.instances.map((instance) => {
      const owner = configurationOwner(element, instance);
      return owner ? { ...instance, parameters: readParameterOwner(owner) } : instance;
    });
    updateParadigmCostEstimate(paradigm);
  };
  element.oninput = () => {
    selection.parameters = readAlgorithmParameters(element, compatible.map((algorithm) => algorithm.id));
    selection.instances = selection.instances.map((instance) => {
      const owner = configurationOwner(element, instance);
      return owner ? { ...instance, parameters: readParameterOwner(owner) } : instance;
    });
    updateParadigmCostEstimate(paradigm);
  };
  updateParadigmCostEstimate(paradigm);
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
    const selected = values.algorithms || [];
    const instances = algorithmSelections[key].instances || [];
    return { ...previous, ...values,
      algorithms: Array.from(new Set([...selected, ...instances.map((item) => item.algorithm_id)])),
      primary_algorithms: selected,
      algorithm_instances: structuredClone(instances),
      algorithm_params: algorithmParams };
  };
  if (paradigm === "unsupervised") {
    return preserve(paradigm, {
      schema_version: "1.0", learning_paradigm: paradigm,
      task_type: document.getElementById("unsupervisedTask").value,
      reference_column: document.getElementById("unsupervisedReference").value.trim() || null,
      preprocessing: {
        numeric_imputation: document.getElementById("unsupImputation").value,
        categorical_imputation: document.getElementById("unsupCategoricalImputation").value,
        numeric_fill_value: Number(document.getElementById("unsupNumericFillValue").value),
        categorical_fill_value: document.getElementById("unsupCategoricalFillValue").value,
        scaling: document.getElementById("unsupScaling").value,
        encoding: document.getElementById("unsupEncoding").value,
        hashing_features: Number(document.getElementById("unsupHashingFeatures").value),
        numeric_transform: document.getElementById("unsupNumericTransform").value,
        power_method: document.getElementById("unsupPowerMethod").value,
        quantile_output: document.getElementById("unsupQuantileOutput").value,
        quantile_n_quantiles: Number(document.getElementById("unsupQuantileCount").value),
        row_normalization: document.getElementById("unsupRowNormalization").value,
        feature_extraction: document.getElementById("unsupFeatureExtraction").value,
        polynomial_degree: Number(document.getElementById("unsupPolynomialDegree").value),
        feature_components: Number(document.getElementById("unsupFeatureComponents").value),
        polynomial_interaction_only: document.getElementById("unsupPolynomialInteractionOnly").checked,
        missing_indicators: document.getElementById("unsupMissingIndicators").checked,
      },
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

function validateBeforeRun(paradigm, config) {
  const state = pageState[paradigm];
  const metadata = {
    ...(state.datasetMetadata || {}),
    evaluation_columns: paradigm === "self_supervised" ? state.evaluationMetadata?.columns || [] : [],
  };
  const validation = validateDatasetConfiguration(config, metadata, algorithmCatalog, paradigm);
  if (validation.errors.length) throw new Error(validation.errors.join("\n"));
  const notices = [...validation.warnings, ...validation.recommendations];
  if (notices.length && !window.confirm(`Review dataset and configuration before running:\n\n${notices.join("\n\n")}\n\nContinue without changing any settings?`)) {
    throw new Error("Run cancelled. Your configuration was not changed.");
  }
}

for (const button of panels.querySelectorAll("[data-reset-paradigm]")) {
  button.addEventListener("click", () => {
    const paradigm = button.dataset.resetParadigm;
    resetConfigurationControls((id) => document.getElementById(id), PARADIGM_DEFAULTS[paradigm] || {});
    algorithmSelections[paradigm].parameters = {};
    renderSelector(paradigm, algorithmSelectors[paradigm].category);
    pageState[paradigm].config = null;
    localStorage.removeItem(`mlBenchmark:${paradigm}:config`);
    if (paradigm === "reinforcement") pageState.reinforcement.environment = { type: "GridWorld", rows: 4, columns: 4 };
    document.getElementById(paradigm === "unsupervised" ? "uStatus" : paradigm === "semi_supervised" ? "semiStatus" : paradigm === "self_supervised" ? "sslStatus" : "rlStatus").textContent = "Application defaults restored. Dataset, feature selections, and selected algorithms were preserved.";
  });
}

for (const paradigm of ["unsupervised", "semi_supervised", "self_supervised", "reinforcement"]) {
  registerPythonCodeGeneratorContext(paradigm, (source) => {
    if (source === "result" && !pageState[paradigm].result) throw new Error("Run an experiment or import results before generating from results.");
    return {
      config: configFor(paradigm),
      result: source === "result" ? pageState[paradigm].result : null,
      catalog: algorithmCatalog,
      context: {
        datasetFilename: pageState[paradigm].fileName || "dataset.csv",
        evaluationDatasetFilename: paradigm === "self_supervised" ? pageState.self_supervised.evaluationFileName : null,
      },
    };
  });
}
mountPythonCodeGenerator(document.getElementById("pythonCodeDialog"), document);

function validateParadigmRestore(paradigm, config) {
  const values = paradigm === "unsupervised" ? [
    ["unsupervisedTask", config.task_type], ["unsupImputation", config.preprocessing?.numeric_imputation],
    ["unsupScaling", config.preprocessing?.scaling], ["unsupEncoding", config.preprocessing?.encoding],
    ["unsupNumericTransform", config.preprocessing?.numeric_transform], ["unsupRowNormalization", config.preprocessing?.row_normalization],
    ["unsupFeatureExtraction", config.preprocessing?.feature_extraction], ["unsupCategoricalImputation", config.preprocessing?.categorical_imputation],
    ["unsupPowerMethod", config.preprocessing?.power_method], ["unsupQuantileOutput", config.preprocessing?.quantile_output],
  ] : [];
  const issues = [];
  for (const [id, value] of values) {
    if (value === undefined || value === null) continue;
    const control = document.getElementById(id);
    if (!Array.from(control.options).some((option) => option.value === String(value))) issues.push(`${id}=${value}`);
  }
  const numeric = paradigm === "unsupervised" ? [["unsupNumericFillValue", config.preprocessing?.numeric_fill_value], ["unsupHashingFeatures", config.preprocessing?.hashing_features], ["unsupQuantileCount", config.preprocessing?.quantile_n_quantiles], ["unsupPolynomialDegree", config.preprocessing?.polynomial_degree], ["unsupFeatureComponents", config.preprocessing?.feature_components]]
    : paradigm === "semi_supervised" ? [["labeledRatio", Number(config.labeled_ratio ?? 0.3) * 100]]
    : paradigm === "reinforcement" ? [["rlEpisodes", config.episodes], ["rlEvaluationEpisodes", config.evaluation_episodes], ["rlMaxSteps", config.max_steps_per_episode], ["rlLearningRate", config.learning_rate], ["rlDiscount", config.discount_factor], ["rlEpsilon", config.epsilon]] : [];
  for (const [id, value] of numeric) {
    if (value === undefined || value === null) continue;
    const control = document.getElementById(id);
    if (!Number.isFinite(Number(value)) || Number(value) < Number(control.min) || Number(value) > Number(control.max)) issues.push(`${id}=${value}`);
  }
  if (paradigm === "reinforcement") {
    const environment = config.environment;
    if (environment && (environment.type !== "GridWorld" || !Number.isInteger(Number(environment.rows)) || !Number.isInteger(Number(environment.columns)) || Number(environment.rows) < 2 || Number(environment.rows) > 20 || Number(environment.columns) < 2 || Number(environment.columns) > 20)) issues.push("environment dimensions/type");
  }
  return issues;
}

for (const paradigm of Object.keys(pageState)) {
  registerExperimentContext(paradigm, () => ({
    config: pageState[paradigm].result ? (pageState[paradigm].result.report_metadata?.configuration || pageState[paradigm].result.configuration || pageState[paradigm].config || null) : (pageState[paradigm].config || configFor(paradigm)),
    result: pageState[paradigm].result,
    catalog: algorithmCatalog,
    isAlgorithmCompatible: (id, config) => {
      const category = paradigm === "unsupervised" ? config.task_type : paradigm === "semi_supervised" ? "classification" : paradigm === "reinforcement" ? "value_based" : null;
      return algorithmsForParadigm(algorithmCatalog, paradigm, category).some((algorithm) => algorithm.id === id);
    },
    validateConfig: (config) => validateParadigmRestore(paradigm, config),
    dataset: {
      name: pageState[paradigm].fileName,
      rows: pageState[paradigm].columns.length ? undefined : null,
      columns: pageState[paradigm].columns.length || null,
    },
    features: pageState[paradigm].columns.map((column) => column.name),
    restore: async (config) => { await applyConfig(paradigm, config); pageState[paradigm].config = config; },
  }));
}
mountExperimentHistory(panels, () => algorithmCatalog);

async function applyConfig(paradigm, config) {
  if (paradigm === "unsupervised") {
    document.getElementById("unsupervisedTask").value = config.task_type;
    document.getElementById("unsupervisedReference").value = config.reference_column || "";
    document.getElementById("unsupImputation").value = config.preprocessing?.numeric_imputation || "median";
    document.getElementById("unsupScaling").value = config.preprocessing?.scaling || "standard";
    document.getElementById("unsupEncoding").value = config.preprocessing?.encoding || "onehot";
    document.getElementById("unsupHashingFeatures").value = config.preprocessing?.hashing_features ?? 256;
    document.getElementById("unsupCategoricalImputation").value = config.preprocessing?.categorical_imputation || "most_frequent";
    document.getElementById("unsupNumericFillValue").value = config.preprocessing?.numeric_fill_value ?? 0;
    document.getElementById("unsupCategoricalFillValue").value = config.preprocessing?.categorical_fill_value ?? "missing";
    document.getElementById("unsupNumericTransform").value = config.preprocessing?.numeric_transform || "none";
    document.getElementById("unsupPowerMethod").value = config.preprocessing?.power_method || "yeo-johnson";
    document.getElementById("unsupQuantileOutput").value = config.preprocessing?.quantile_output || "uniform";
    document.getElementById("unsupQuantileCount").value = config.preprocessing?.quantile_n_quantiles ?? 100;
    document.getElementById("unsupRowNormalization").value = config.preprocessing?.row_normalization || "none";
    document.getElementById("unsupFeatureExtraction").value = config.preprocessing?.feature_extraction || "none";
    document.getElementById("unsupPolynomialDegree").value = config.preprocessing?.polynomial_degree ?? 2;
    document.getElementById("unsupFeatureComponents").value = config.preprocessing?.feature_components ?? 2;
    document.getElementById("unsupPolynomialInteractionOnly").checked = config.preprocessing?.polynomial_interaction_only === true;
    document.getElementById("unsupMissingIndicators").checked = config.preprocessing?.missing_indicators === true;
    algorithmSelections.unsupervised.selected = config.primary_algorithms || config.algorithms || [];
    algorithmSelections.unsupervised.parameters = config.algorithm_params || {};
    algorithmSelections.unsupervised.instances = structuredClone(config.algorithm_instances || []);
    renderSelector("unsupervised", config.task_type);
    document.getElementById("unsupervisedSeed").value = config.random_state ?? 42;
  } else if (paradigm === "semi_supervised") {
    algorithmSelections.semi_supervised.selected = config.primary_algorithms || config.algorithms || [];
    algorithmSelections.semi_supervised.parameters = config.algorithm_params || {};
    algorithmSelections.semi_supervised.instances = structuredClone(config.algorithm_instances || []);
    renderSelector("semi_supervised", "classification");
    document.getElementById("labeledRatio").value = Number(config.labeled_ratio ?? 0.3) * 100;
    document.getElementById("semiSeed").value = config.random_state ?? 42;
    const target = Object.entries(config.roles || {}).find(([, role]) => ["target", "target_clf"].includes(role))?.[0];
    if (target) document.getElementById("semiTarget").value = target;
  } else if (paradigm === "self_supervised") {
    algorithmSelections.self_supervised.selected = config.primary_algorithms || config.algorithms || [];
    algorithmSelections.self_supervised.parameters = config.algorithm_params || {};
    algorithmSelections.self_supervised.instances = structuredClone(config.algorithm_instances || []);
    renderSelector("self_supervised", null);
    document.getElementById("sslSeed").value = config.random_state ?? 42;
    document.getElementById("sslEvalTarget").value = config.evaluation_target ?? "";
    const featureSet = new Set(config.feature_columns || []);
    Array.from(document.getElementById("sslFeatures").options).forEach((option) => {
      option.selected = featureSet.has(option.value);
    });
  } else {
    algorithmSelections.reinforcement.selected = config.primary_algorithms || config.algorithms || [];
    algorithmSelections.reinforcement.instances = structuredClone(config.algorithm_instances || []);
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
      pageState[paradigm].config = validation.payload.report_metadata?.configuration || validation.payload.configuration || null;
      storeCurrentDashboardResult(validation.payload, {
        paradigm,
        config: pageState[paradigm].config || {},
        dataset: {
          name: pageState[paradigm].fileName || pageState[paradigm].environment?.type || null,
          columns: pageState[paradigm].columns?.length || null,
        },
      });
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
  if (datasetWorkspaces.unsupervised.hasUnsavedChanges()) { status.textContent = "Apply or discard dataset editor changes before running."; return; }
  status.textContent = "Running unsupervised algorithms…";
  await runWithLock(state, document.getElementById("runUnsupervised"), "Running algorithms…",
    "Run Selected Algorithms", async () => {
      try {
        if (!state.datasetId) throw new Error("Upload a dataset on the Unsupervised page first.");
        const config = configFor("unsupervised");
        validateBeforeRun("unsupervised", config);
        state.config = config;
        localStorage.setItem("mlBenchmark:unsupervised:config", JSON.stringify(config));
        const submitted = await submitBackgroundJob("unsupervised", { dataset_id: state.datasetId, config });
        await finishParadigmJob("unsupervised", submitted.job.job_id, status, "unsupervisedResult");
      } catch (error) { status.textContent = error.message; }
    });
});

document.getElementById("runSemi").addEventListener("click", async () => {
  const state = pageState.semi_supervised;
  const status = document.getElementById("semiStatus");
  if (datasetWorkspaces.semi_supervised.hasUnsavedChanges()) { status.textContent = "Apply or discard dataset editor changes before running."; return; }
  status.textContent = "Running semi-supervised algorithms…";
  await runWithLock(state, document.getElementById("runSemi"), "Running algorithms…",
    "Run Selected Algorithms", async () => {
      try {
        if (!state.datasetId) throw new Error("Upload a dataset on the Semi-Supervised page first.");
        const config = configFor("semi_supervised");
        validateBeforeRun("semi_supervised", config);
        state.config = config;
        localStorage.setItem("mlBenchmark:semi_supervised:config", JSON.stringify(config));
        const submitted = await submitBackgroundJob("semi_supervised", { dataset_id: state.datasetId, config });
        await finishParadigmJob("semi_supervised", submitted.job.job_id, status, "semiResult");
        return;
      } catch (error) { status.textContent = error.message; }
    });
});

document.getElementById("runSSL").addEventListener("click", async () => {
  const state = pageState.self_supervised;
  const status = document.getElementById("sslStatus");
  if (datasetWorkspaces.self_supervised.hasUnsavedChanges() || datasetWorkspaces.self_supervised_evaluation.hasUnsavedChanges()) { status.textContent = "Apply or discard dataset editor changes before running."; return; }
  status.textContent = "Pretraining without labels…";
  await runWithLock(state, document.getElementById("runSSL"), "Running algorithms…",
    "Run Selected Algorithms", async () => {
      try {
        if (!state.datasetId) throw new Error("Upload pretraining data on the Self-Supervised page first.");
        const config = configFor("self_supervised");
        if (!config.feature_columns.length) throw new Error("Select at least one numeric feature column.");
        validateBeforeRun("self_supervised", config);
        state.config = config;
        localStorage.setItem("mlBenchmark:self_supervised:config", JSON.stringify(config));
        const submitted = await submitBackgroundJob("self_supervised", {
          pretraining_dataset_id: state.datasetId,
          evaluation_dataset_id: state.evaluationDatasetId,
          config,
        });
        await finishParadigmJob("self_supervised", submitted.job.job_id, status, "sslResult");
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
        validateBeforeRun("reinforcement", config);
        state.config = config;
        localStorage.setItem("mlBenchmark:reinforcement:config", JSON.stringify(config));
        const submitted = await submitBackgroundJob("reinforcement", { config });
        await finishParadigmJob("reinforcement", submitted.job.job_id, status, "rlResult");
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
        page.datasetMetadata = { total_rows: saved.total_rows ?? null, columns: page.columns };
        const labelId = paradigm === "unsupervised" ? "uDatasetName" : paradigm === "semi_supervised" ? "semiDatasetName" : "sslDatasetName";
        document.getElementById(labelId).textContent = `${page.fileName || "Saved dataset"} · restored for ${paradigm.replaceAll("_", " ")}`;
      }
      if (paradigm === "self_supervised") {
        const evaluation = JSON.parse(localStorage.getItem("mlBenchmark:self_supervised:evaluationDataset") || "null");
        if (evaluation && typeof evaluation.dataset_id === "string") {
          page.evaluationDatasetId = evaluation.dataset_id;
          page.evaluationFileName = evaluation.filename || null;
          page.evaluationColumns = evaluation.columns || [];
          page.evaluationMetadata = { total_rows: evaluation.total_rows ?? null, columns: page.evaluationColumns };
          document.getElementById("sslEvalDatasetName").textContent = `${page.evaluationFileName || "Saved dataset"} · separate downstream evaluation`;
        }
      }
    } catch { /* Corrupt browser state is ignored without changing another page. */ }
  }
  fillSemiTarget(pageState.semi_supervised.columns);
  populateSslColumns();
}

document.getElementById("sslEvalTarget").addEventListener("change", populateSslColumns);
document.getElementById("unsupervisedReference").addEventListener("input", () => datasetWorkspaces.unsupervised.refreshQuality());
document.getElementById("semiTarget").addEventListener("change", () => datasetWorkspaces.semi_supervised.refreshQuality());
document.getElementById("sslEvalTarget").addEventListener("change", () => datasetWorkspaces.self_supervised_evaluation.refreshQuality());
for (const id of ["unsupervisedTask", "unsupervisedReference", "unsupImputation", "unsupNumericFillValue", "unsupCategoricalImputation", "unsupCategoricalFillValue", "unsupScaling", "unsupEncoding", "unsupHashingFeatures", "unsupNumericTransform", "unsupPowerMethod", "unsupQuantileOutput", "unsupQuantileCount", "unsupRowNormalization", "unsupFeatureExtraction", "unsupPolynomialDegree", "unsupFeatureComponents", "unsupPolynomialInteractionOnly", "unsupMissingIndicators"]) {
  document.getElementById(id)?.addEventListener("change", () => updateParadigmCostEstimate("unsupervised"));
}
for (const id of ["semiTarget", "labeledRatio"]) {
  document.getElementById(id)?.addEventListener("input", () => updateParadigmCostEstimate("semi_supervised"));
  document.getElementById(id)?.addEventListener("change", () => updateParadigmCostEstimate("semi_supervised"));
}
for (const id of ["sslEvalTarget", "sslFeatures"]) {
  document.getElementById(id)?.addEventListener("change", () => updateParadigmCostEstimate("self_supervised"));
}
for (const id of ["rlEpisodes", "rlEvaluationEpisodes", "rlMaxSteps", "rlRows", "rlColumns"]) {
  document.getElementById(id)?.addEventListener("input", () => updateParadigmCostEstimate("reinforcement"));
  document.getElementById(id)?.addEventListener("change", () => updateParadigmCostEstimate("reinforcement"));
}
restorePageDatasets();
const route = resolveParadigmRoute(location.search);
if (route.page === "unsupervised" && ["clustering", "dimensionality_reduction", "anomaly_detection"].includes(route.taskType)) {
  document.getElementById("unsupervisedTask").value = route.taskType;
}
setPage(route.page);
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
  try {
    const plan = JSON.parse(localStorage.getItem("mlBenchmark:advisor:pending") || "null");
    if (plan && plan.paradigm !== "supervised") { await applyAdvisorPlan(plan); localStorage.removeItem("mlBenchmark:advisor:pending"); }
  } catch (error) { document.getElementById("uStatus").textContent = `Advisor plan could not be applied: ${error.message}`; }
  if (route.jobId && Object.hasOwn(pageState, route.page)) {
    const statusId = route.page === "unsupervised" ? "uStatus" : route.page === "semi_supervised" ? "semiStatus" : route.page === "self_supervised" ? "sslStatus" : "rlStatus";
    const resultId = route.page === "unsupervised" ? "unsupervisedResult" : route.page === "semi_supervised" ? "semiResult" : route.page === "self_supervised" ? "sslResult" : "rlResult";
    try { await finishParadigmJob(route.page, route.jobId, document.getElementById(statusId), resultId); }
    catch (error) { document.getElementById(statusId).textContent = `Could not open detailed job results: ${error.message}`; }
  }
}).catch((error) => {
  document.getElementById("uStatus").textContent = error.message;
  document.getElementById("semiStatus").textContent = error.message;
  document.getElementById("sslStatus").textContent = error.message;
  document.getElementById("rlStatus").textContent = error.message;
});
