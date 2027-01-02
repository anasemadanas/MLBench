import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { cp, mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";
import {
  createPythonArtifacts, pythonFloat, pythonLiteral, pythonTuple,
} from "../static/js/utils/python-code-generator.mjs";

const root = fileURLToPath(new URL("../", import.meta.url));
const python = join(root, ".venv", "Scripts", "python.exe");

function runPython(args, input = "") {
  const result = spawnSync(python, args, { cwd: root, encoding: "utf8", input, maxBuffer: 1024 * 1024 });
  assert.equal(result.error, undefined, result.error?.message);
  assert.equal(result.status, 0, result.stderr || result.stdout);
  return result.stdout;
}

function algorithmConfig(algorithm) {
  const paradigm = algorithm.learning_paradigm;
  const config = { learning_paradigm: paradigm, algorithms: [algorithm.id], algorithm_params: {} };
  if (paradigm === "supervised") {
    config.task = algorithm.task_type;
    config.roles = { feature: "num", target: algorithm.task_type === "classification" ? "target_clf" : "target_reg" };
    config.evaluation_method = "stratified_kfold";
    config.n_splits = 5;
    config.random_state = 42;
  } else if (paradigm === "unsupervised") {
    config.task_type = algorithm.task_type;
    config.preprocessing = { numeric_imputation: "median", scaling: "standard" };
    config.random_state = 42;
  } else if (paradigm === "semi_supervised") {
    config.roles = { feature: "num", target: "target_clf" };
    config.labeled_ratio = 0.3;
    config.random_state = 42;
  } else if (paradigm === "self_supervised") {
    config.feature_columns = ["feature"];
    config.evaluation_feature_columns = ["feature"];
    config.random_state = 42;
  } else {
    config.episodes = 2;
    config.evaluation_episodes = 1;
    config.max_steps_per_episode = 2;
    config.environment = { type: "GridWorld", rows: 3, columns: 3 };
    config.random_state = 42;
  }
  return config;
}

const discovered = JSON.parse(runPython(["-c", "import json; from core.discovery import discover; print(json.dumps(discover()['algorithms']))"]));
const catalog = discovered.filter((item) => item.availability !== "unavailable" && item.implementation_status !== "unavailable");

test("Python literals preserve JSON values, nested types, floats, and safely quote user text", () => {
  const value = { text: "quote ' slash \\\n", enabled: true, none: null, values: [1, 2.5] };
  const parsed = JSON.parse(runPython(["-c", "import ast,json,sys; print(json.dumps(ast.literal_eval(sys.stdin.read())))"], pythonLiteral(value)));
  assert.deepEqual(parsed, value);
  assert.equal(pythonLiteral(pythonFloat(1)), "1.0");
  assert.equal(pythonLiteral(pythonFloat(0.25)), "0.25");
  assert.equal(pythonLiteral(pythonTuple(["a", 2])), '("a", 2)');
  assert.equal(pythonLiteral(pythonTuple(["only"])), '("only",)');
  assert.throws(() => pythonLiteral(Number.NaN), /NaN or Infinity/);
  assert.throws(() => pythonLiteral(undefined), /Unsupported Python literal type/);
});

test("generated code restores explicit count and fraction estimator types", () => {
  const config = {
    learning_paradigm: "supervised", task: "regression", algorithms: ["random_forest_reg"],
    roles: { feature: "num", target: "target_reg" }, evaluation_method: "holdout",
    algorithm_params: { random_forest_reg: {
      max_samples: { __mlbench_numeric_mode__: "count", value: 1 },
      max_features: { __mlbench_numeric_mode__: "fraction", value: 1 },
    } },
    optimization: { method: "grid_search", parameter_spaces: { random_forest_reg: {
      max_samples: [{ __mlbench_numeric_mode__: "count", value: 1 }, { __mlbench_numeric_mode__: "fraction", value: 1 }],
    } } },
  };
  const artifacts = createPythonArtifacts({ config, catalog, context: { datasetFilename: "unused.csv" } });
  assert.match(artifacts.code, /"max_samples": 1/);
  assert.match(artifacts.code, /"max_features": 1\.0/);
  assert.match(artifacts.code, /"max_samples": \[1, 1\.0\]/);
  assert.doesNotMatch(artifacts.code, /__mlbench_numeric_mode__/);
});

test("generated Python preserves fixed FeatureHasher bucket settings", () => {
  const config = {
    learning_paradigm: "supervised", task: "classification", algorithms: ["logistic_regression"],
    roles: { signal: "num", category: "cat", target: "target_clf" },
    evaluation_method: "holdout", preprocessing: { encoding: "hashing", hashing_features: 64 },
    algorithm_params: { logistic_regression: {} },
  };
  const artifacts = createPythonArtifacts({ config, catalog, context: { datasetFilename: "hashing.csv" } });
  assert.match(artifacts.code, /"encoding": "hashing"/);
  assert.match(artifacts.code, /"hashing_features": 64/);
  runPython(["-c", "import ast,sys; ast.parse(sys.stdin.read())"], artifacts.code);
});

test("generated Python and notebook preserve explicit precomputed kernel input roles", () => {
  const config = {
    learning_paradigm: "supervised", task: "classification", algorithms: ["svm"],
    roles: { sample: "kernel_id", target: "target_clf", "kernel::s1": "kernel", "kernel::s2": "kernel" },
    evaluation_method: "stratified_kfold", n_splits: 2,
    algorithm_params: { svm: { kernel: "precomputed" } },
  };
  const artifacts = createPythonArtifacts({ config, catalog, context: { datasetFilename: "kernel.csv" } });
  assert.match(artifacts.code, /kernel::<sample-id>/);
  assert.match(artifacts.code, /"kernel::s1": "kernel"/);
  assert.match(artifacts.code, /"kernel": "precomputed"/);
  assert.ok(artifacts.warnings.some((warning) => warning.includes("kernel_id and kernel roles")));
  assert.ok(artifacts.notebook.cells.some((cell) => cell.cell_type === "code" && cell.source.join("").includes("kernel::<sample-id>")));
});

test("generated Python documents the backend MAPE percentage contract without rescaling values", () => {
  const config = {
    learning_paradigm: "supervised", task: "regression", algorithms: ["gamma_reg"],
    roles: { feature: "num", target: "target_reg" }, evaluation_method: "kfold", n_splits: 5,
  };
  const artifacts = createPythonArtifacts({ config, catalog, context: { datasetFilename: "unused.csv" } });
  assert.match(artifacts.code, /Returned regression metric 'mape' is a percentage/);
  assert.match(artifacts.code, /'mean_absolute_percentage_error' is a separate ratio metric/);
  assert.match(artifacts.code, /result = run_experiment\(\)/);
});

test("RANSAC generated code compiles, preserves finite values, and rejects infinite JSON sentinels", () => {
  const config = {
    learning_paradigm: "supervised", task: "regression", algorithms: ["ransac_reg"],
    roles: { feature: "num", target: "target_reg" }, evaluation_method: "holdout",
    algorithm_params: { ransac_reg: {
      max_trials: 37,
      min_samples: { __mlbench_numeric_mode__: "fraction", value: 0.5 },
      residual_threshold: 2.25,
    } },
  };
  const artifacts = createPythonArtifacts({ config, catalog, context: { datasetFilename: "unused.csv" } });
  const notebookSource = artifacts.notebook.cells.flatMap((cell) => cell.source).join("");
  assert.match(notebookSource, /"max_trials": 37/);
  assert.match(notebookSource, /"residual_threshold": 2\.25/);
  assert.doesNotMatch(notebookSource, /(?:^|[=:,\s])(?:Infinity|NaN)(?:$|[,\s])/);
  const reconstructed = runPython(["-c", [
    "import ast, json, math, sys",
    "source = sys.stdin.read()",
    "tree = ast.parse(source)",
    "assignment = next(node for node in tree.body if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'CONFIG' for target in node.targets))",
    "config = ast.literal_eval(assignment.value)",
    "from core.discovery import discover",
    "from core.execution.supervised_factory import create_builtin_model",
    "from core.parameter_validation import validate_algorithm_parameters",
    "metadata = next(item for item in discover()['algorithms'] if item['id'] == 'ransac_reg')",
    "parameters = validate_algorithm_parameters(metadata, config['algorithm_params']['ransac_reg'], {'training_samples': 20})",
    "estimator, _ = create_builtin_model('ransac_reg', 'regression', parameters)",
    "assert estimator.max_trials == 37 and estimator.min_samples == 0.5 and estimator.residual_threshold == 2.25",
    "assert math.isinf(estimator.max_skips) and math.isinf(estimator.stop_n_inliers) and math.isinf(estimator.stop_score)",
    "print(json.dumps({'finite': [estimator.max_trials, estimator.min_samples, estimator.residual_threshold], 'native_infinite': True}, allow_nan=False))",
  ].join("; ")], artifacts.code);
  assert.deepEqual(JSON.parse(reconstructed), { finite: [37, 0.5, 2.25], native_infinite: true });
  assert.doesNotMatch(artifacts.code, /(?:^|[=:,\s])(?:Infinity|NaN)(?:$|[,\s])/);
  assert.throws(() => createPythonArtifacts({
    config: { ...config, algorithm_params: { ransac_reg: { max_trials: Number.POSITIVE_INFINITY } } },
    catalog, context: { datasetFilename: "unused.csv" },
  }), /NaN or Infinity/);
});

test("generated code preserves safe ensemble component and meta-estimator search choices", () => {
  const config = {
    learning_paradigm: "supervised", task: "classification", algorithms: ["stacking_clf"],
    roles: { feature: "num", target: "target_clf" }, evaluation_method: "stratified_kfold",
    algorithm_params: { stacking_clf: {
      base_estimators: ["logistic_regression", "naive_bayes"],
      final_estimator: "decision_tree_clf", cv: 2,
    } },
    optimization: { method: "grid_search", cv: 2, n_iter: 2, parameter_spaces: {
      stacking_clf: { base_estimators: [["logistic_regression", "naive_bayes"], ["decision_tree_clf", "naive_bayes"]] },
    } },
  };
  const artifacts = createPythonArtifacts({ config, catalog, context: { datasetFilename: "unused.csv" } });
  assert.match(artifacts.code, /"base_estimators": \["logistic_regression", "naive_bayes"\]/);
  assert.match(artifacts.code, /"final_estimator": "decision_tree_clf"/);
  assert.match(artifacts.code, /\[\["logistic_regression", "naive_bayes"\], \["decision_tree_clf", "naive_bayes"\]\]/);
});

test("supervised solver and nested metric settings remain intact in generated configs", () => {
  const config = {
    learning_paradigm: "supervised", task: "classification", algorithms: ["knn", "mlp_clf"],
    roles: { feature: "num", target: "target_clf" }, evaluation_method: "stratified_kfold", n_splits: 3,
    algorithm_params: {
      knn: { metric: "mahalanobis", metric_params: { VI: [[1, 0], [0, 1]] }, algorithm: "brute" },
      mlp_clf: { solver: "sgd", activation: "tanh", learning_rate: "adaptive", batch_size: 8, momentum: 0.8 },
    },
    optimization: { method: "grid_search", cv: 2, parameter_spaces: { mlp_clf: {
      solver: ["sgd"], learning_rate: ["constant", "adaptive"],
    } } },
  };
  const artifacts = createPythonArtifacts({ config, catalog, context: { datasetFilename: "unused.csv" } });
  assert.match(artifacts.code, /"metric_params": \{"VI": \[\[1, 0\], \[0, 1\]\]\}/);
  assert.match(artifacts.code, /"learning_rate": "adaptive"/);
  assert.match(artifacts.code, /"batch_size": 8/);
  assert.match(artifacts.code, /"learning_rate": \["constant", "adaptive"\]/);
});

test("dynamic discovery IDs from all learning paradigms generate and compile", () => {
  assert.ok(catalog.length > 50, `Expected broad discovery coverage, received ${catalog.length} algorithms.`);
  const seen = new Set();
  const representatives = new Map();
  for (const algorithm of catalog) {
    assert.ok(algorithm.implementation_metadata, `${algorithm.id} has no provenance metadata.`);
    const config = algorithmConfig(algorithm);
    const artifacts = createPythonArtifacts({
      config,
      catalog,
      context: { datasetFilename: "feature's set.csv" },
    });
    assert.match(artifacts.code, new RegExp(algorithm.id));
    assert.match(artifacts.code, new RegExp(algorithm.implementation_metadata.module.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")));
    seen.add(algorithm.id);
    representatives.set(algorithm.learning_paradigm, artifacts.code);
  }
  assert.equal(seen.size, catalog.length);
  assert.deepEqual([...representatives.keys()].sort(), ["reinforcement", "self_supervised", "semi_supervised", "supervised", "unsupervised"]);
  for (const [paradigm, code] of representatives) {
    const validation = spawnSync(python, ["-c", "import ast,sys; ast.parse(sys.stdin.read())"], { cwd: root, encoding: "utf8", input: code });
    assert.equal(validation.status, 0, `${paradigm}: ${validation.stderr}`);
  }
});

test("HGB parameter types, optimization spaces, fold-local runtime, and result provenance are retained", () => {
  const algorithm = catalog.find((item) => item.id === "hist_gradient_boosting_clf");
  assert.ok(algorithm);
  const config = algorithmConfig(algorithm);
  config.algorithm_params = { [algorithm.id]: { max_features: 1, max_iter: 8 } };
  config.optimization = { method: "grid_search", cv: 3, parameter_spaces: { [algorithm.id]: { max_features: [0.5, 1] } } };
  const result = {
    report_metadata: { configuration: config },
    models: [{ algorithm: algorithm.id, fold_results: [{ fold: 1, optimization: { method: "grid_search", best_parameters: { max_features: 1 }, best_score: 0.8 } }] }],
    runtime_versions: { numpy: "1.2.3", pandas: "2.3.4", scikit_learn: "1.8.0" },
  };
  const artifacts = createPythonArtifacts({ config, catalog, result, context: { datasetFilename: "edited.csv" } });
  assert.match(artifacts.code, /"max_features": 1\.0/);
  assert.match(artifacts.code, /\[0\.5, 1\.0\]/);
  assert.match(artifacts.code, /Configured search parameters are preserved/);
  assert.match(artifacts.code, /RECORDED_RUNTIME_VERSIONS = \{"numpy": "1\.2\.3"/);
  assert.match(artifacts.code, /from benchmark import run_benchmark/);
  assert.match(artifacts.requirements, /numpy==1\.2\.3/);
  assert.match(artifacts.requirements, /pandas==2\.3\.4/);
  assert.match(artifacts.requirements, /scikit-learn==1\.8\.0/);
  assert.match(artifacts.requirements, /^scipy$/m);
  assert.doesNotMatch(artifacts.code, /1\.0e-6/);
});

test("group, chronological, predefined, external-test and nested optimization settings remain in the generated config", () => {
  const algorithm = catalog.find((item) => item.id === "logistic_regression");
  const cases = [
    { evaluation_method: "group_kfold", roles: { group_id: "group", time: "time", label: "target_clf", x: "num" }, n_splits: 3 },
    { evaluation_method: "time_series_split", roles: { event_time: "time", label: "target_clf", x: "num" }, n_splits: 3, time_gap: 2, time_test_size: 5 },
    { evaluation_method: "predefined_split", roles: { fold: "split", label: "target_clf", x: "num" }, n_splits: 3 },
    { evaluation_method: "external_test", roles: { label: "target_clf", x: "num" }, test_size: 0.2 },
  ];
  for (const settings of cases) {
    const config = {
      learning_paradigm: "supervised", task: "classification", algorithms: [algorithm.id], random_state: 21,
      ...settings,
      optimization: { method: "grid_search", cv: 3, n_iter: 7, scoring: "f1_weighted", parameter_spaces: { logistic_regression: { C: [0.2, 1] } } },
    };
    const artifacts = createPythonArtifacts({ config, catalog, context: { datasetFilename: "ordered.csv", externalTestFilename: "heldout.csv" } });
    assert.match(artifacts.code, new RegExp(`\\"evaluation_method\\": \\"${settings.evaluation_method}\\"`));
    assert.match(artifacts.code, /"method": "grid_search"/);
    assert.match(artifacts.code, /"cv": 3/);
    assert.match(artifacts.code, /"random_state": 21/);
    if (settings.evaluation_method === "external_test") assert.match(artifacts.code, /EXTERNAL_TEST_PATH/);
  }
});

test("notebook has valid v4 structure, no fabricated outputs, and local chart code", () => {
  const algorithm = catalog.find((item) => item.id === "kmeans");
  const artifacts = createPythonArtifacts({
    config: algorithmConfig(algorithm), catalog, includeVisualizations: true,
    context: { datasetFilename: "groups.csv" },
  });
  const notebook = JSON.parse(JSON.stringify(artifacts.notebook));
  assert.equal(notebook.nbformat, 4);
  assert.ok(notebook.cells.length >= 9);
  assert.ok(notebook.cells.every((cell) => cell.cell_type === "markdown" || cell.cell_type === "code"));
  assert.ok(notebook.cells.filter((cell) => cell.cell_type === "code").every((cell) => cell.outputs.length === 0 && cell.execution_count === null));
  const allCode = notebook.cells.filter((cell) => cell.cell_type === "code").map((cell) => cell.source.join("\n")).join("\n\n");
  const validation = spawnSync(python, ["-c", "import ast,sys; ast.parse(sys.stdin.read())"], { cwd: root, encoding: "utf8", input: allCode });
  assert.equal(validation.status, 0, validation.stderr);
  assert.match(allCode, /run_unsupervised/);
  assert.match(allCode, /savefig/);
  assert.match(artifacts.requirements, /^matplotlib$/m);
});

test("custom IDs retain their exact module and exports require no HTTP or execution", async () => {
  const algorithm = catalog.find((item) => item.implementation_metadata?.implementation === "custom");
  assert.ok(algorithm);
  const artifacts = createPythonArtifacts({ config: algorithmConfig(algorithm), catalog });
  assert.equal(artifacts.isStandalone, false);
  assert.ok(artifacts.warnings.some((warning) => warning.includes(algorithm.implementation_metadata.module)));
  const ui = await readFile(new URL("../static/js/python-code-generator.js", import.meta.url), "utf8");
  const source = await readFile(new URL("../static/js/utils/python-code-generator.mjs", import.meta.url), "utf8");
  assert.doesNotMatch(ui + source, /\bfetch\s*\(|XMLHttpRequest/);
  assert.match(ui, /navigator\.clipboard\.writeText/);
  assert.match(ui, /download-notebook/);
  assert.match(source, /MAX_GENERATED_ARTIFACT_BYTES/);
});

test("generated requirements include selected optional backends and installed provenance versions", () => {
  const algorithm = {
    id: "xgboost_clf", name: "XGBoost Classifier", learning_paradigm: "supervised", category: "classification",
    implementation_metadata: { implementation: "adapter", library: "XGBoost", module: "xgboost.sklearn", class: "XGBClassifier", installed_versions: { XGBoost: "3.5.0" } },
    optional_dependencies: ["xgboost"], default_parameters: {}, parameters: {}, parameter_schema: {},
  };
  const artifacts = createPythonArtifacts({ config: algorithmConfig(algorithm), catalog: [algorithm] });
  assert.match(artifacts.requirements, /^xgboost==3\.5\.0$/m);
  const pyod = {
    id: "pyod_ecod", name: "ECOD (PyOD)", learning_paradigm: "unsupervised", category: "anomaly_detection",
    implementation_metadata: { implementation: "adapter", library: "PyOD", module: "pyod.models.ecod", class: "ECOD", installed_versions: { PyOD: "3.6.11" } },
    optional_dependencies: ["pyod"], default_parameters: {}, parameters: {}, parameter_schema: {},
  };
  const pyodArtifacts = createPythonArtifacts({ config: algorithmConfig(pyod), catalog: [pyod] });
  assert.match(pyodArtifacts.requirements, /^pyod==3\.6\.11$/m);
  for (const [id, library, module, dependency, version] of [
    ["umap", "umap-learn", "umap.umap_", "umap-learn", "0.6.1"],
    ["opentsne", "openTSNE", "openTSNE", "openTSNE", "1.0.4"],
    ["pacmap", "PaCMAP", "pacmap", "PaCMAP", "0.9.1"],
  ]) {
    const external = {
      id, name: id, learning_paradigm: "unsupervised", category: "dimensionality_reduction",
      implementation_metadata: { implementation: "adapter", library: id === "pacmap" ? "PaCMAP, FAISS" : library, module, class: id,
        installed_versions: id === "umap" ? { "UMAP-learn": version } : id === "pacmap" ? { PaCMAP: version, FAISS: "1.16.1" } : { [library]: version } },
      optional_dependencies: [dependency], default_parameters: {}, parameters: {}, parameter_schema: {},
    };
    const generated = createPythonArtifacts({ config: algorithmConfig(external), catalog: [external] });
    assert.match(generated.requirements, new RegExp(`^${dependency}==${version.replaceAll(".", "\\.")}$`, "m"));
    if (id === "pacmap") assert.match(generated.requirements, /^faiss-cpu==1\.16\.1$/m);
  }
});

test("Python generation retains multiple configurations of one registry algorithm", async () => {
  const catalog = JSON.parse(runPython(["-c", "from core.discovery import discover; import json; print(json.dumps(discover()['algorithms']))"]));
  const algorithm = catalog.find((item) => item.id === "logistic_regression");
  const config = algorithmConfig(algorithm);
  assert.equal(new Set(catalog.map((item) => item.id)).size, 139);
  assert.equal(catalog.filter((item) => !item.compatibility_alias_of && item.availability === "available").length, 114);
  config.primary_algorithms = [];
  config.algorithm_instances = [{ instance_id: "cfg_python1314", algorithm_id: algorithm.id, label: "SAGA", parameters: { solver: "saga" } }];
  const artifacts = createPythonArtifacts({ config, catalog });
  assert.match(artifacts.code, /cfg_python1314/);
  assert.match(artifacts.code, /"algorithm_instances"/);
  assert.match(artifacts.code, /"primary_algorithms": \[\]/);
  assert.match(artifacts.code, /"solver": "saga"/);
});

test("generated scripts execute representative configurations and match direct MLBench runners", { timeout: 120_000 }, async () => {
  const cases = [
    {
      paradigm: "supervised", id: "logistic_regression", file: "classification_binary.csv", target: "approval_status", task: "classification",
      config: { evaluation_method: "stratified_kfold", n_splits: 3, max_rows: "All rows", test_size: 0.2, random_state: 42,
        roles: Object.fromEntries([...Array(6)].map((_, index) => [`feature_0${index + 1}`, "num"]).concat([["approval_status", "target_clf"]])),
        preprocessing: { numeric_imputation: "median", categorical_imputation: "most_frequent", scaling: "standard", encoding: "onehot" } },
    },
    {
      paradigm: "supervised", id: "linear_regression", file: "regression.csv", target: "energy_demand", task: "regression",
      config: { task: "regression", evaluation_method: "kfold", n_splits: 3, max_rows: "All rows", random_state: 42,
        roles: Object.fromEntries([...Array(6)].map((_, index) => [`feature_0${index + 1}`, "num"]).concat([["energy_demand", "target_reg"]])),
        preprocessing: { numeric_imputation: "median", categorical_imputation: "most_frequent", scaling: "standard", encoding: "onehot" } },
    },
    {
      paradigm: "unsupervised", id: "kmeans", file: "clustering.csv", config: { task_type: "clustering", random_state: 42,
        roles: Object.fromEntries([...Array(6)].map((_, index) => [`feature_0${index + 1}`, "num"])),
        preprocessing: { numeric_imputation: "median", scaling: "standard", encoding: "onehot" }, algorithm_params: { kmeans: { n_clusters: 4, n_init: 2 } } },
    },
    {
      paradigm: "semi_supervised", id: "label_propagation", file: "semi_supervised.csv", target: "class_label", config: {
        roles: Object.fromEntries([...Array(6)].map((_, index) => [`feature_0${index + 1}`, "num"]).concat([["class_label", "target_clf"]])),
        labeled_ratio: 0.3, random_state: 42, evaluation_test_size: 0.2,
        algorithm_params: { label_propagation: { kernel: "rbf", gamma: 20, max_iter: 100 } } },
    },
    {
      paradigm: "self_supervised", id: "linear_autoencoder", file: "self_supervised.csv", config: {
        feature_columns: [...Array(6)].map((_, index) => `feature_0${index + 1}`), random_state: 42,
        algorithm_params: { linear_autoencoder: { embedding_dim: 3, epochs: 2, learning_rate: 0.01, mask_rate: 0.15 } } },
    },
    {
      paradigm: "reinforcement", id: "q_learning", file: null, config: { task_type: "value_based", random_state: 42,
        episodes: 2, evaluation_episodes: 1, max_steps_per_episode: 2, environment: { type: "GridWorld", rows: 3, columns: 3 },
        learning_rate: 0.1, discount_factor: 0.95, epsilon: 0.1, algorithm_params: { q_learning: { learning_rate: 0.1, discount_factor: 0.95, epsilon: 0.1 } } },
    },
    {
      paradigm: "reinforcement", id: "dyna_q", file: null, config: { task_type: "value_based", random_state: 42,
        episodes: 2, evaluation_episodes: 1, max_steps_per_episode: 2, environment: { type: "GridWorld", rows: 3, columns: 3 },
        learning_rate: 0.1, discount_factor: 0.95, epsilon: 0.1,
        algorithm_params: { dyna_q: { learning_rate: 0.1, discount_factor: 0.95, epsilon: 0.1, planning_steps: 1 } } },
    },
  ];
  const temporary = await mkdtemp(join(tmpdir(), "mlbench-generated-code-"));
  try {
    for (const item of cases) {
      const algorithm = catalog.find((candidate) => candidate.id === item.id);
      const config = { ...item.config, learning_paradigm: item.paradigm, algorithms: [item.id] };
      const artifacts = createPythonArtifacts({ config, catalog, context: { datasetFilename: item.file || "unused.csv" } });
      if (item.paradigm === "reinforcement") {
        const notebookText = JSON.stringify(artifacts.notebook);
        assert.match(notebookText, new RegExp(item.id));
        if (item.id === "dyna_q") assert.match(notebookText, /planning_steps/);
      }
      const scriptPath = join(temporary, `${item.id}.py`);
      const outputDirectory = join(temporary, item.id);
      const dataDirectory = join(outputDirectory, "dataset");
      await mkdir(dataDirectory, { recursive: true });
      if (item.file) await cp(join(root, "dataset", item.file), join(dataDirectory, item.file));
      await writeFile(scriptPath, artifacts.code, "utf8");
      const env = { ...process.env, PYTHONPATH: `${root}${process.env.PYTHONPATH ? `${process.platform === "win32" ? ";" : ":"}${process.env.PYTHONPATH}` : ""}` };
      const generated = spawnSync(python, [scriptPath], { cwd: outputDirectory, env, encoding: "utf8", timeout: 30_000, maxBuffer: 1024 * 1024 });
      assert.equal(generated.status, 0, `${item.id}: ${generated.stderr || generated.stdout}`);
      const actual = JSON.parse(await readFile(join(outputDirectory, "experiment_results.json"), "utf8"));
      const directCode = `import json,sys\nfrom pathlib import Path\nfrom data_loader import load_dataset\nCONFIG=json.loads(sys.argv[1])\n${item.paradigm === "supervised" ? "from benchmark import run_benchmark\n" : `from core.${item.paradigm === "semi_supervised" ? "semi_supervised" : item.paradigm === "self_supervised" ? "self_supervised" : item.paradigm === "unsupervised" ? "unsupervised" : "reinforcement"} import run_${item.paradigm}\n`}\n${item.file ? `with (Path('dataset') / ${JSON.stringify(item.file)}).open('rb') as stream:\n    frame=load_dataset(stream, ${JSON.stringify(item.file)})\n` : ""}result=${item.paradigm === "supervised" ? "run_benchmark(frame, CONFIG)" : item.paradigm === "reinforcement" ? "run_reinforcement(CONFIG)" : `run_${item.paradigm}(frame, CONFIG)`}\nprint(json.dumps({'models':[{'algorithm':m.get('algorithm_id',m.get('algorithm')),'status':m.get('status'),'metrics':m.get('metrics',{})} for m in result.get('models',[])]},allow_nan=False))`;
      const direct = JSON.parse(execFileSync(python, ["-c", directCode, JSON.stringify(config)], { cwd: outputDirectory, env, encoding: "utf8", timeout: 30_000, maxBuffer: 1024 * 1024 }));
      const actualSummary = { models: actual.models.map((model) => ({ algorithm: model.algorithm_id || model.algorithm, status: model.status, metrics: model.metrics || {} })) };
      assert.deepEqual(actualSummary, direct, `${item.id} generated execution differs from the direct MLBench runner.`);
      assert.equal(actual.models[0]?.status, "success", `${item.id} was selected but did not execute successfully.`);
      assert.ok(algorithm, `Missing discovered metadata for ${item.id}.`);
    }
  } finally {
    await rm(temporary, { recursive: true, force: true });
  }
});
