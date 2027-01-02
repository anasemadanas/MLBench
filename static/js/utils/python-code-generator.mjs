export const MAX_GENERATED_ARTIFACT_BYTES = 250_000;

const FLOAT_MARKER = "__mlbench_python_float__";
const TUPLE_MARKER = "__mlbench_python_tuple__";
const NUMERIC_MODE_MARKER = "__mlbench_numeric_mode__";

export function pythonFloat(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) throw new TypeError("Python float must be finite.");
  return { [FLOAT_MARKER]: value };
}

export function pythonTuple(values) {
  if (!Array.isArray(values)) throw new TypeError("Python tuple values must be an array.");
  return { [TUPLE_MARKER]: values };
}

export function pythonLiteral(value) {
  if (value && typeof value === "object" && !Array.isArray(value)) {
    if (Object.hasOwn(value, FLOAT_MARKER)) {
      const numeric = value[FLOAT_MARKER];
      if (!Number.isFinite(numeric)) throw new TypeError("Python float must be finite.");
      const rendered = String(numeric);
      return /[.eE]/.test(rendered) ? rendered : `${rendered}.0`;
    }
    if (Object.hasOwn(value, TUPLE_MARKER)) {
      const rendered = value[TUPLE_MARKER].map(pythonLiteral).join(", ");
      return value[TUPLE_MARKER].length === 1 ? `(${rendered},)` : `(${rendered})`;
    }
  }
  if (value === null) return "None";
  if (value === true) return "True";
  if (value === false) return "False";
  if (typeof value === "string") return JSON.stringify(value);
  if (typeof value === "number") {
    if (!Number.isFinite(value)) throw new TypeError("Generated Python cannot contain NaN or Infinity.");
    return Object.is(value, -0) ? "-0.0" : String(value);
  }
  if (Array.isArray(value)) return `[${value.map(pythonLiteral).join(", ")}]`;
  if (value && typeof value === "object") {
    const entries = Object.entries(value).map(([key, item]) => `${pythonLiteral(key)}: ${pythonLiteral(item)}`);
    return `{${entries.join(", ")}}`;
  }
  throw new TypeError(`Unsupported Python literal type: ${typeof value}`);
}

function deepCopy(value) {
  const serialized = JSON.stringify(value, (_key, item) => {
    if (typeof item === "number" && !Number.isFinite(item)) {
      throw new TypeError("Generated configuration cannot contain NaN or Infinity.");
    }
    return item;
  });
  return JSON.parse(serialized);
}

function withEstimatorTypes(config, selected) {
  const decode = (value) => {
    if (Array.isArray(value)) return value.map(decode);
    if (value && typeof value === "object") {
      if (Object.hasOwn(value, NUMERIC_MODE_MARKER)) {
        if (value[NUMERIC_MODE_MARKER] === "fraction") return pythonFloat(Number(value.value));
        if (["count", "native", "none"].includes(value[NUMERIC_MODE_MARKER])) return decode(value.value);
        throw new TypeError("Unsupported count/fraction parameter mode.");
      }
      return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, decode(item)]));
    }
    return value;
  };
  const result = decode(deepCopy(config));
  for (const id of selected) {
    if (!id.startsWith("hist_gradient_boosting_")) continue;
    const parameters = result.algorithm_params?.[id];
    if (parameters && typeof parameters.max_features === "number") {
      parameters.max_features = pythonFloat(parameters.max_features);
    }
    const search = result.optimization?.parameter_spaces?.[id];
    if (Array.isArray(search?.max_features)) search.max_features = search.max_features.map((value) =>
      typeof value === "number" ? pythonFloat(value) : value
    );
  }
  for (const instance of result.algorithm_instances || []) {
    if (!String(instance.algorithm_id || "").startsWith("hist_gradient_boosting_")) continue;
    if (typeof instance.parameters?.max_features === "number") instance.parameters.max_features = pythonFloat(instance.parameters.max_features);
    const candidates = result.optimization?.parameter_spaces?.[instance.instance_id]?.max_features;
    if (Array.isArray(candidates)) result.optimization.parameter_spaces[instance.instance_id].max_features = candidates.map((value) => typeof value === "number" ? pythonFloat(value) : value);
  }
  return result;
}

function resultEffectiveParameters(result, selected) {
  const output = {};
  for (const model of result?.models || []) {
    const registryId = model.algorithm_id || model.algorithm;
    const id = model.configuration_instance_id || registryId;
    if (!selected.includes(registryId)) continue;
    const folds = model.fold_results || model.details?.fold_results || [];
    const optimized = folds.flatMap((fold) => fold.optimization?.best_parameters ? [{
      fold: fold.fold,
      parameters: fold.optimization.best_parameters,
      score: fold.optimization.best_score,
      method: fold.optimization.method,
    }] : []);
    const configured = model.algorithm_configuration?.parameters || model.configuration?.algorithm_params;
    if (optimized.length || configured) output[id] = { configured, optimized };
  }
  return output;
}

function sourceForParadigm(paradigm) {
  const runners = {
    supervised: "from benchmark import run_benchmark",
    unsupervised: "from core.unsupervised import run_unsupervised",
    semi_supervised: "from core.semi_supervised import run_semi_supervised",
    self_supervised: "from core.self_supervised import run_self_supervised",
    reinforcement: "from core.reinforcement import run_reinforcement",
  };
  if (!runners[paradigm]) throw new Error(`Unsupported learning paradigm: ${paradigm}`);
  return runners[paradigm];
}

function pythonSource({ config, selected, algorithms, context, includeComments, includeVisualizations, effective }) {
  const lines = [
    "from __future__ import annotations",
    "",
    "import json",
    "from pathlib import Path",
    "",
    "import pandas as pd",
    sourceForParadigm(config.learning_paradigm || config.paradigm || "supervised"),
    "from data_loader import load_dataset",
    "",
    "# Requires the MLBench source checkout on PYTHONPATH. The original MLBench runner and",
    "# dynamic algorithm registry are used to preserve exact factories, preprocessing and evaluation.",
    "# Classification rates and normalized indices are stored as raw ratios in [0, 1]; display pages may render them as percentages.",
    "# MAE/RMSE and related absolute errors use target units; MSE uses squared target units.",
    "# Returned regression metric 'mape' is a percentage (zero targets excluded); sklearn's",
    "# 'mean_absolute_percentage_error' is a separate ratio metric with zero targets included.",
    "# No dataset contents are embedded in this file.",
    "",
    `DATASET_PATH = Path("dataset") / ${pythonLiteral(context.datasetFilename || "dataset.csv")}`,
  ];
  const paradigm = config.learning_paradigm || config.paradigm || "supervised";
  if (paradigm === "supervised" && config.evaluation_method === "external_test") {
    lines.push(`EXTERNAL_TEST_PATH = Path("dataset") / ${pythonLiteral(context.externalTestFilename || "external_test.csv")}`);
  }
  if (paradigm === "self_supervised" && context.evaluationDatasetFilename) {
    lines.push(`EVALUATION_DATASET_PATH = Path("dataset") / ${pythonLiteral(context.evaluationDatasetFilename)}`);
  }
  lines.push("", `CONFIG = ${pythonLiteral(config)}`, "");
  if (includeComments) {
    lines.push("# Dynamic registry metadata for the selected stable algorithm IDs:");
    for (const algorithm of algorithms) {
      lines.push(`# ${algorithm.id}: ${algorithm.implementation_metadata?.class || "class unavailable"} ` +
        `from ${algorithm.implementation_metadata?.module || "module unavailable"} ` +
        `(${algorithm.implementation_metadata?.implementation || "implementation type unavailable"}).`);
    }
    if (Object.keys(effective).length) {
      lines.push("# Configured search parameters are preserved in CONFIG. Recorded best parameters below are fitted-result evidence, not a guarantee that a rerun will select the same fold-wise values.");
      lines.push(`# Recorded configured/effective parameter summary: ${JSON.stringify(effective)}`);
    }
    lines.push("");
  }
  const precomputedKernel = paradigm === "supervised" && (
    Object.values(config.algorithm_params || {}).some((parameters) => parameters?.kernel === "precomputed") ||
    (config.algorithm_instances || []).some((instance) => instance.parameters?.kernel === "precomputed") ||
    Object.values(config.optimization?.parameter_spaces || {}).some((space) => Array.isArray(space?.kernel) && space.kernel.includes("precomputed"))
  );
  if (precomputedKernel) {
    lines.push(
      "# Precomputed SVM input contract: one kernel_id column and finite numeric columns named kernel::<sample-id>.",
      "# Training data must be square, symmetric, and identity-aligned; prediction input columns must match the stored training references.",
      "# MLBench does not apply ordinary preprocessing or perform an unbounded positive-semidefinite check.",
      "",
    );
  }
  if (context.runtimeVersions && Object.keys(context.runtimeVersions).length) {
    if (includeComments) lines.push("# Versions observed in the completed MLBench run; reruns use the installed local versions.");
    lines.push(`RECORDED_RUNTIME_VERSIONS = ${pythonLiteral(context.runtimeVersions)}`, "");
  }
  lines.push(
    "def load_frame(path: Path) -> pd.DataFrame:",
    "    if not path.is_file():",
    "        raise FileNotFoundError(f\"Place the dataset at {path.resolve()} before running this script.\")",
    "    with path.open(\"rb\") as dataset_file:",
    "        return load_dataset(dataset_file, path.name)",
    "",
    "def run_experiment() -> dict:",
  );
  if (paradigm === "supervised") {
    lines.push("    frame = load_frame(DATASET_PATH)");
    lines.push(config.evaluation_method === "external_test"
      ? "    return run_benchmark(frame, CONFIG, external_test_frame=load_frame(EXTERNAL_TEST_PATH))"
      : "    return run_benchmark(frame, CONFIG)");
  } else if (paradigm === "unsupervised") {
    lines.push("    return run_unsupervised(load_frame(DATASET_PATH), CONFIG)");
  } else if (paradigm === "semi_supervised") {
    lines.push("    return run_semi_supervised(load_frame(DATASET_PATH), CONFIG)");
  } else if (paradigm === "self_supervised") {
    lines.push("    frame = load_frame(DATASET_PATH)");
    lines.push(context.evaluationDatasetFilename
      ? "    return run_self_supervised(frame, CONFIG, evaluation_frame=load_frame(EVALUATION_DATASET_PATH))"
      : "    return run_self_supervised(frame, CONFIG)");
  } else {
    lines.push("    return run_reinforcement(CONFIG)");
  }
  lines.push(
    "",
    "if __name__ == \"__main__\":",
    "    result = run_experiment()",
    "    output_path = Path(\"experiment_results.json\")",
    "    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding=\"utf-8\")",
    "    print(f\"Saved results to {output_path.resolve()}\")",
  );
  if (includeVisualizations) {
    lines.push(
      "    # Optional model-comparison plot from returned metrics; this does not fit or predict again.",
      "    successful = [model for model in result.get(\"models\", []) if model.get(\"status\") == \"success\"]",
      "    metric_name = next((name for model in successful for name, value in model.get(\"metrics\", {}).items()",
      "                        if isinstance(value, (int, float)) and not isinstance(value, bool)), None)",
      "    if metric_name:",
      "        import matplotlib.pyplot as plt",
      "        plotted = [(model.get(\"algorithm_name\", model.get(\"algorithm_id\", model.get(\"algorithm\"))),",
      "                    model.get(\"metrics\", {}).get(metric_name)) for model in successful]",
      "        plotted = [(name, value) for name, value in plotted if isinstance(value, (int, float))]",
      "        if plotted:",
      "            figure, axis = plt.subplots(figsize=(max(6, len(plotted) * 0.6), 4))",
      "            axis.bar([name for name, _ in plotted], [value for _, value in plotted])",
      "            axis.set(title=f\"Model comparison: {metric_name}\", ylabel=metric_name)",
      "            axis.tick_params(axis=\"x\", labelrotation=45)",
      "            figure.tight_layout()",
      "            figure.savefig(\"experiment_metric_comparison.png\", dpi=120)",
      "            plt.close(figure)",
      "",
    );
  }
  return `${lines.join("\n")}\n`;
}

function notebookCell(type, source) {
  return type === "markdown"
    ? { cell_type: "markdown", metadata: {}, source: source.split("\n") }
    : { cell_type: "code", execution_count: null, metadata: {}, outputs: [], source: source.split("\n") };
}

function notebookFor(code, config, includeVisualizations, runtimeVersions = {}) {
  const setupEnd = code.indexOf("\nCONFIG = ");
  const datasetStart = code.indexOf("def load_frame(");
  const runnerStart = code.indexOf("def run_experiment()");
  const mainStart = code.indexOf("if __name__ == \"__main__\":");
  const setup = setupEnd >= 0 ? code.slice(0, setupEnd + 1) : code;
  const configuration = setupEnd >= 0 && datasetStart >= 0 ? code.slice(setupEnd + 1, datasetStart) : "";
  const datasetLoading = datasetStart >= 0 && runnerStart >= 0 ? code.slice(datasetStart, runnerStart) : "";
  const evaluation = runnerStart >= 0 && mainStart >= 0 ? `${code.slice(runnerStart, mainStart)}result = run_experiment()\n` : "";
  const reporting = mainStart >= 0
    ? code.slice(mainStart).replace(/^if __name__ == "__main__":\n/, "").split("\n").map((line) => line.startsWith("    ") ? line.slice(4) : line).join("\n")
    : "";
  const visualizationStart = reporting.indexOf("# Optional model-comparison plot");
  const resultReporting = (visualizationStart >= 0 ? reporting.slice(0, visualizationStart) : reporting)
    .replace(/^result = run_experiment\(\)\n/, "").trimEnd();
  const visualization = visualizationStart >= 0 ? reporting.slice(visualizationStart).trim() : "";
  const cells = [
    notebookCell("markdown", `# MLBench experiment\n\nParadigm: **${config.learning_paradigm || config.paradigm || "supervised"}**. This notebook uses MLBench's source checkout and registry to preserve the configured evaluation pipeline. Dataset contents are not embedded. No output cells are fabricated.`),
    notebookCell("markdown", "## Dependencies\n\nUse the generated requirements file from the MLBench project environment. The MLBench source checkout must be importable."),
    notebookCell("code", `${setup}${datasetLoading}`),
    notebookCell("markdown", "## Preprocessing\n\nThe existing MLBench runner applies configured imputation, encoding, scaling, discretization and feature selection inside the correct training folds. Transductive, group, chronological and nested-search behavior is preserved by the same runner."),
    notebookCell("markdown", "## Model configuration\n\nThe following configuration includes the selected IDs, parameters, preprocessing, splitting, optimization and random seed."),
    notebookCell("code", configuration),
    notebookCell("markdown", "## Evaluation\n\nMLBench performs fitting, prediction, split handling and metric calculation from the configuration above."),
    notebookCell("code", evaluation),
    notebookCell("markdown", "## Results\n\nRun the following cell to execute the configured experiment and write its result JSON."),
    notebookCell("code", `${resultReporting}\nprint(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))`),
  ];
  if (includeVisualizations && visualization) {
    cells.push(notebookCell("markdown", "## Optional visualization\n\nThe next cell saves a model-comparison PNG from returned metrics without additional model fitting."));
    cells.push(notebookCell("code", visualization));
  }
  return {
    cells,
    metadata: {
      kernelspec: { display_name: "Python 3", language: "python", name: "python3" },
      language_info: { name: "python", ...(runtimeVersions.python ? { version: runtimeVersions.python } : {}) },
    },
    nbformat: 4,
    nbformat_minor: 5,
  };
}

function requirementsFor(result, includeVisualizations, paradigm, algorithms, context) {
  const versions = result?.runtime_versions || {};
  const required = new Set(["numpy", "pandas", "scikit-learn"]);
  if (paradigm !== "reinforcement") required.add("scipy");
  for (const algorithm of algorithms) {
    for (const dependency of algorithm.dependencies || []) {
      const normalized = ({ "NumPy": "numpy", numpy: "numpy", pandas: "pandas", "scikit-learn": "scikit-learn", sklearn: "scikit-learn", SciPy: "scipy", scipy: "scipy" })[dependency];
      if (normalized) required.add(normalized);
    }
    for (const dependency of algorithm.optional_dependencies || []) {
      required.add(dependency);
      if (dependency === "PaCMAP") required.add("faiss-cpu");
    }
  }
  const filenames = [context.datasetFilename, context.externalTestFilename, context.evaluationDatasetFilename].filter(Boolean);
  if (filenames.some((filename) => String(filename).toLowerCase().endsWith(".xlsx"))) required.add("openpyxl");
  if (includeVisualizations) required.add("matplotlib");
  const versionByPackage = {
    numpy: versions.numpy,
    pandas: versions.pandas,
    "scikit-learn": versions.scikit_learn || versions.sklearn,
    scipy: versions.scipy,
    openpyxl: versions.openpyxl,
    matplotlib: versions.matplotlib,
    xgboost: versions.xgboost || algorithms.find((item) => item.optional_dependencies?.includes("xgboost"))?.implementation_metadata?.installed_versions?.XGBoost,
    lightgbm: versions.lightgbm || algorithms.find((item) => item.optional_dependencies?.includes("lightgbm"))?.implementation_metadata?.installed_versions?.LightGBM,
    catboost: versions.catboost || algorithms.find((item) => item.optional_dependencies?.includes("catboost"))?.implementation_metadata?.installed_versions?.CatBoost,
    "interpret-core": versions.interpret_core || algorithms.find((item) => item.optional_dependencies?.includes("interpret-core"))?.implementation_metadata?.installed_versions?.InterpretML,
    pyod: versions.pyod || algorithms.find((item) => item.optional_dependencies?.includes("pyod"))?.implementation_metadata?.installed_versions?.PyOD,
    "umap-learn": versions.umap_learn || algorithms.find((item) => item.optional_dependencies?.includes("umap-learn"))?.implementation_metadata?.installed_versions?.["UMAP-learn"],
    openTSNE: versions.opentsne || algorithms.find((item) => item.optional_dependencies?.includes("openTSNE"))?.implementation_metadata?.installed_versions?.openTSNE,
    PaCMAP: versions.pacmap || algorithms.find((item) => item.optional_dependencies?.includes("PaCMAP"))?.implementation_metadata?.installed_versions?.PaCMAP,
    "faiss-cpu": versions.faiss_cpu || algorithms.find((item) => item.optional_dependencies?.includes("PaCMAP"))?.implementation_metadata?.installed_versions?.FAISS,
  };
  const lines = [...required].map((name) => versionByPackage[name] ? `${name}==${versionByPackage[name]}` : name);
  return `${[...new Set(lines)].join("\n")}\n`;
}

export function createPythonArtifacts({ config, catalog, result = null, context = {}, includeComments = true, includeVisualizations = false, algorithmId = null }) {
  if (!config || typeof config !== "object" || Array.isArray(config)) throw new TypeError("Experiment configuration is required.");
  if (!Array.isArray(catalog)) throw new TypeError("The discovered algorithm catalog is required.");
  const sourceConfig = result?.configuration && typeof result.configuration === "object"
    ? result.configuration
    : result?.report_metadata?.configuration || config;
  const selected = algorithmId ? [algorithmId] : (sourceConfig.algorithms || sourceConfig.selected_algorithms || []);
  if (!selected.length) throw new Error("Select at least one algorithm before generating code.");
  const byId = new Map(catalog.map((algorithm) => [algorithm.id, algorithm]));
  const algorithms = selected.map((id) => {
    const algorithm = byId.get(id);
    if (!algorithm || algorithm.availability === "unavailable" || algorithm.implementation_status === "unavailable") {
      throw new Error(`Algorithm '${id}' is not currently available in MLBench discovery.`);
    }
    return algorithm;
  });
  const filteredConfig = deepCopy(sourceConfig);
  filteredConfig.algorithms = selected;
  if (Array.isArray(filteredConfig.primary_algorithms)) {
    filteredConfig.primary_algorithms = filteredConfig.primary_algorithms.filter((id) => selected.includes(id));
  }
  if (filteredConfig.selected_algorithms) filteredConfig.selected_algorithms = selected;
  if (Array.isArray(filteredConfig.algorithm_instances)) {
    filteredConfig.algorithm_instances = filteredConfig.algorithm_instances.filter((instance) => selected.includes(instance.algorithm_id));
  }
  if (filteredConfig.algorithm_params) {
    filteredConfig.algorithm_params = Object.fromEntries(Object.entries(filteredConfig.algorithm_params).filter(([id]) => selected.includes(id)));
  }
  if (filteredConfig.optimization?.parameter_spaces) {
    const instanceIds = new Set((filteredConfig.algorithm_instances || []).map((instance) => instance.instance_id));
    filteredConfig.optimization.parameter_spaces = Object.fromEntries(Object.entries(filteredConfig.optimization.parameter_spaces).filter(([id]) => selected.includes(id) || instanceIds.has(id)));
  }
  const typedConfig = withEstimatorTypes(filteredConfig, selected);
  const effective = resultEffectiveParameters(result, selected);
  const runtimeVersions = result?.runtime_versions || {};
  const code = pythonSource({ config: typedConfig, selected, algorithms, context: { ...context, runtimeVersions }, includeComments, includeVisualizations, effective });
  const notebook = notebookFor(code, typedConfig, includeVisualizations, runtimeVersions);
  const requirements = requirementsFor(result, includeVisualizations, typedConfig.learning_paradigm || typedConfig.paradigm || "supervised", algorithms, context);
  const serializedNotebook = `${JSON.stringify(notebook, null, 2)}\n`;
  const totalBytes = new TextEncoder().encode(code).length + new TextEncoder().encode(serializedNotebook).length + new TextEncoder().encode(requirements).length;
  if (totalBytes > MAX_GENERATED_ARTIFACT_BYTES) {
    throw new Error(`Generated exports exceed the ${MAX_GENERATED_ARTIFACT_BYTES.toLocaleString()} byte safety limit. Reduce selected algorithms or parameter detail.`);
  }
  const custom = algorithms.filter((algorithm) => algorithm.implementation_metadata?.implementation === "custom");
  const warnings = ["Execution requires the MLBench source checkout and its declared dependencies; exports intentionally do not embed or download dataset contents."];
  if (custom.length) warnings.push(`Custom implementations use their exact MLBench modules: ${custom.map((algorithm) => `${algorithm.id} → ${algorithm.implementation_metadata?.module || "module unavailable"}`).join("; ")}.`);
  if (typedConfig.optimization) warnings.push("The configured search is rerun. Stochastic search and fold-wise fitted parameters can differ; recorded effective parameters, when available, are comments only.");
  if (Object.values(typedConfig.algorithm_params || {}).some((parameters) => parameters?.kernel === "precomputed") ||
      (typedConfig.algorithm_instances || []).some((instance) => instance.parameters?.kernel === "precomputed") ||
      Object.values(typedConfig.optimization?.parameter_spaces || {}).some((space) => Array.isArray(space?.kernel) && space.kernel.includes("precomputed"))) {
    warnings.push("Precomputed kernels require explicit kernel_id and kernel roles, kernel::<sample-id> columns, a finite symmetric training matrix, and configuration-bound workload confirmation.");
  }
  return { code, notebook, requirements, warnings, algorithms, totalBytes, isStandalone: false };
}
