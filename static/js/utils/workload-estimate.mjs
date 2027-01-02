const TREE_ENSEMBLES = new Set([
  "bagging_clf", "bagging_reg", "random_forest_clf", "random_forest_reg",
  "extra_trees_clf", "extra_trees_reg", "adaboost_clf", "adaboost_reg",
  "gradient_boosting_clf", "gradient_boosting_reg", "xgboost_clf", "xgboost_reg",
  "lightgbm_clf", "lightgbm_reg", "isolation_forest",
]);

function maximumSetting(parameters, space, name) {
  const values = space?.[name];
  const numericValues = Array.isArray(values) ? values.filter(Number.isFinite) : [];
  return numericValues.length
    ? Math.max(...numericValues)
    : Number(parameters[name] ?? 1);
}

function selectorFitUnits(selection = {}, featureCount = 1) {
  if (selection.method === "select_from_model") return 32;
  if (selection.method === "rfe") {
    const count = Math.max(1, Math.floor(Number(featureCount) || 1));
    const selected = Math.min(count, Math.max(1, Math.floor(Number(selection.max_features) || 10)));
    const step = Math.max(1, Math.floor(Number(selection.step || 0.2) * count));
    return Math.max(1, Math.ceil((count - selected) / step) + 1);
  }
  return 0;
}

function estimatorFitUnits(algorithm, overrides = {}, space = {}, featureSelection = {}, classCount = 1, featureCount = 1, selectorFeatureCount = featureCount) {
  const parameters = { ...(algorithm.default_parameters || {}), ...(algorithm.parameters || {}), ...overrides };
  const id = algorithm.id;
  const treeCount = Math.max(1, maximumSetting(parameters, space, "n_estimators"));
  const defaultBases = id.includes("clf")
    ? ["logistic_regression", "extra_trees_clf", "naive_bayes"]
    : ["ridge_regression", "extra_trees_reg", "knn_reg"];
  const selections = Array.isArray(space.base_estimators)
    ? space.base_estimators.filter(Array.isArray)
    : [parameters.base_estimators || defaultBases];
  const componentCost = (items) => items.reduce((sum, component) =>
    sum + (["random_forest_clf", "extra_trees_clf", "random_forest_reg", "extra_trees_reg"].includes(component) ? treeCount : 1), 0);
  const selectedComponentCost = Math.max(1, ...selections.map(componentCost));
  const covarianceOptions = Array.isArray(space.covariance_estimator)
    ? space.covariance_estimator : [parameters.covariance_estimator || "none"];
  const covarianceCost = covarianceOptions.some((value) => value && value !== "none")
    ? (id === "qda" ? Math.max(1, Number(classCount) || 1) : 1) : 0;
  let units;
  if (id === "stacking_clf" || id === "stacking_reg") {
    const cv = maximumSetting(parameters, space, "cv");
    units = (cv + 1) * (selectedComponentCost + covarianceCost) + 1;
  } else if (id === "voting_clf" || id === "voting_reg") units = selectedComponentCost;
  else if (id === "lda" || id === "qda") units = covarianceCost || 1;
  else if (id === "catboost_clf" || id === "catboost_reg") units = maximumSetting(parameters, space, "iterations");
  else if (id === "ebm_clf" || id === "ebm_reg") units = maximumSetting(parameters, space, "outer_bags");
  else if (TREE_ENSEMBLES.has(id)) units = maximumSetting(parameters, space, "n_estimators");
  else if (id === "hist_gradient_boosting_clf" || id === "hist_gradient_boosting_reg") units = maximumSetting(parameters, space, "max_iter");
  else units = 1;
  return units + selectorFitUnits(featureSelection, selectorFeatureCount);
}

function preprocessingWorkPerFit(options = {}, rows = 0, numericFeatures = 1, categoricalFeatures = 0,
                                 categoricalFeatureStats = []) {
  let units = 0;
  const numericCount = Math.max(1, numericFeatures);
  if (options.numeric_imputation === "knn") {
    const work = rows ** 2 * numericCount;
    if (rows > 2500 || work > 100_000_000) return null;
    units += work / 1_000_000;
  } else if (options.numeric_imputation === "iterative") {
    const work = rows * numericCount ** 3 * Number(options.imputation_max_iter || 5);
    if (work > 200_000_000) return null;
    units += work / 1_000_000;
  }
  if (options.encoding === "target") units += rows * categoricalFeatures * Number(options.target_encoder_cv || 5) / 1_000_000;
  if (options.encoding === "hashing") units += rows * Number(options.hashing_features || 256) / 1_000_000;
  if (options.discretization === "kmeans") units += rows * numericCount * Number(options.discretization_bins || 5) * 5 / 1_000_000;
  if (options.numeric_transform === "quantile") {
    units += rows * numericCount * Math.max(1, Math.ceil(Math.log2(Math.max(2, Math.min(rows, 100_000))))) / 1_000_000;
  } else if (options.numeric_transform === "power") {
    units += rows * numericCount * 20 / 1_000_000;
  }
  if (Number(options.clip_quantile || 0) > 0 || (options.row_normalization || "none") !== "none") {
    units += rows * numericCount / 1_000_000;
  }
  if (options.missing_indicators === true) units += rows * (numericCount + categoricalFeatures) / 1_000_000;
  const encoding = options.encoding || "onehot";
  const categoryCap = Math.min(1000, Math.max(2, Number(options.max_categories || 1000)));
  const categoryWidth = encoding === "onehot"
    ? categoricalFeatureStats.length
      ? categoricalFeatureStats.reduce((sum, item) =>
        sum + Math.min(categoryCap, Math.max(1, Number(item.unique || 0) + (options.categorical_imputation === "constant" && item.missing ? 1 : 0))), 0)
      : categoricalFeatures * categoryCap
    : encoding === "hashing" ? (categoricalFeatures ? Number(options.hashing_features || 256) : 0)
    : categoricalFeatures;
  const inputWidth = numericFeatures + categoryWidth + (options.missing_indicators === true ? numericFeatures + categoricalFeatures : 0);
  const extraction = options.feature_extraction || "none";
  if (extraction === "polynomial") {
    const degree = Number(options.polynomial_degree || 2);
    const choose = (n, k) => {
      if (k > n) return 0;
      let value = 1;
      for (let index = 1; index <= k; index += 1) {
        value = value * (n - k + index) / index;
        if (value > 20_000) return 20_002;
      }
      return Math.round(value);
    };
    const outputWidth = options.polynomial_interaction_only === true
      ? Array.from({ length: Math.min(degree, inputWidth) }, (_, index) => choose(inputWidth, index + 1)).reduce((sum, value) => Math.min(20_001, sum + value), 0)
      : choose(inputWidth + degree, degree) - 1;
    if (outputWidth > 20_000 || rows * outputWidth * 8 > 512 * 1024 * 1024) return null;
    units += rows * outputWidth / 1_000_000;
  } else if (["pca", "truncated_svd"].includes(extraction)) {
    const components = Number(options.feature_components || 2);
    if (components > inputWidth || (extraction === "pca" && components > rows)) return null;
    if (rows * components * 8 + (extraction === "pca" ? rows * inputWidth * 8 : 0) > 512 * 1024 * 1024) return null;
    units += rows * inputWidth * components / 1_000_000;
  }
  return units;
}

function halvingCandidateEvaluations(candidates) {
  const iterations = 1 + Math.floor(Math.log(candidates) / Math.log(3));
  let current = candidates;
  let total = 0;
  for (let index = 0; index < iterations; index += 1) {
    total += current;
    current = Math.ceil(current / 3);
  }
  return total;
}

function candidateCount(method, space, nIter) {
  const combinations = Object.values(space).reduce((count, values) => count * values.length, 1);
  return method === "random_search" || method === "successive_halving_random"
    ? Math.min(combinations, nIter)
    : combinations;
}

function polynomialFeatureCount(inputFeatures, degree, includeBias, interactionOnly) {
  const choose = (n, k) => {
    if (k < 0 || k > n) return 0n;
    let value = 1n;
    for (let index = 1; index <= Math.min(k, n - k); index += 1) {
      value = value * BigInt(n - index + 1) / BigInt(index);
    }
    return value;
  };
  const width = Math.max(1, Math.floor(Number(inputFeatures) || 1));
  const power = Math.max(1, Math.floor(Number(degree) || 2));
  let count;
  if (interactionOnly) {
    count = 0n;
    for (let order = 1; order <= Math.min(width, power); order += 1) count += choose(width, order);
    if (includeBias) count += 1n;
  } else {
    count = choose(width + power, power) - (includeBias ? 0n : 1n);
  }
  return count > BigInt(Number.MAX_SAFE_INTEGER) ? Number.MAX_SAFE_INTEGER : Number(count);
}

function combinations(n, p) {
  if (!Number.isInteger(p) || p < 1 || p > n) return 0;
  let value = 1;
  for (let index = 1; index <= Math.min(p, n - p); index += 1) {
    value = value * (n - index + 1) / index;
    // Leave-P-Out and Leave-P-Groups-Out are server-capped at 200 splits.
    // Saturate just above that cap so the local estimate never implies a large
    // combinatorial run is feasible and never materializes the split list.
    if (value > 200) return 201;
  }
  return Math.round(value);
}

function outerSplitCount(method, folds, repeats, rows, pOut) {
  if (["holdout", "external_test"].includes(method)) return 1;
  if (["repeated_kfold"].includes(method)) return folds * repeats;
  if (["repeated_random_split", "shuffle_split", "stratified_shuffle_split", "group_shuffle_split"].includes(method)) return repeats;
  if (["leave_one_out", "leave_one_group_out", "predefined_split"].includes(method)) return rows;
  if (["leave_p_out", "leave_p_groups_out"].includes(method)) return combinations(rows, pOut);
  return folds;
}

export function estimateBenchmarkWorkload({
  algorithms = [], selected = [], algorithmParams = {}, evaluationMethod = "holdout",
  folds = 5, repeats = 2, rows = 0, pOut = 1, optimization = null,
  featureSelection = {}, preprocessing = {}, numericFeatures = 1, categoricalFeatures = 0,
  precomputedKernel = false,
  categoricalFeatureStats = [], explainability = false, testSize = 0.2, trainingSize = 70,
  targetClassCount = 1,
  algorithmInstances = [],
  softFitLimit = 5000, hardFitLimit = 15000, includeDetails = false,
  gaussianProcessWorkLimit = 2_000_000_000,
  gaussianProcessKernelBytesLimit = 256 * 1024 * 1024,
  highCostWarningFitUnits = 500,
}) {
  if ((!selected.length && !algorithmInstances.length) || rows < 1) return null;
  if (optimization && (!Number.isFinite(optimization.cv) || optimization.cv < 2 ||
      !Number.isFinite(optimization.n_iter) || optimization.n_iter < 1 ||
      !optimization.parameter_spaces || typeof optimization.parameter_spaces !== "object")) return null;
  const outerSplits = outerSplitCount(evaluationMethod, folds, repeats, rows, pOut);
  if (!Number.isFinite(outerSplits) || outerSplits < 1) return null;
  const exceedsCombinatorialSplitLimit = ["leave_p_out", "leave_p_groups_out"].includes(evaluationMethod) && outerSplits > 200;
  const preprocessingPerFit = precomputedKernel ? 0 : preprocessingWorkPerFit(preprocessing, rows, numericFeatures, categoricalFeatures, categoricalFeatureStats);
  if (preprocessingPerFit === null) return { fitUnits: 0, outerSplits, preprocessingWorkUnits: null, exceedsLimit: true };
  let transformedFeatures = numericFeatures;
  if (preprocessing.encoding === "onehot" || !preprocessing.encoding) {
    const cap = Number(preprocessing.max_categories || 1000);
    transformedFeatures += categoricalFeatureStats.length
      ? categoricalFeatureStats.reduce((sum, item) =>
        sum + Math.min(cap, Number(item.unique || 0) + (preprocessing.categorical_imputation === "constant" && item.missing ? 1 : 0)), 0)
      : categoricalFeatures * cap;
  } else if (preprocessing.encoding === "hashing") transformedFeatures += categoricalFeatures ? Number(preprocessing.hashing_features || 256) : 0;
  else transformedFeatures += categoricalFeatures;
  if (preprocessing.missing_indicators === true) transformedFeatures += numericFeatures + categoricalFeatures;
  if (preprocessing.feature_extraction === "polynomial") {
    const degree = Number(preprocessing.polynomial_degree || 2);
    const choose = (n, k) => {
      if (k > n) return 0;
      let value = 1;
      for (let index = 1; index <= k; index += 1) value = value * (n - k + index) / index;
      return Math.round(value);
    };
    transformedFeatures = preprocessing.polynomial_interaction_only === true
      ? Array.from({ length: Math.min(degree, transformedFeatures) }, (_, index) => choose(transformedFeatures, index + 1)).reduce((sum, value) => sum + value, 0)
      : choose(transformedFeatures + degree, degree) - 1;
  } else if (["pca", "truncated_svd"].includes(preprocessing.feature_extraction)) {
    transformedFeatures = Number(preprocessing.feature_components || 2);
  }
  const selectorInputFeatures = transformedFeatures;
  if (featureSelection.method === "k_best") transformedFeatures = Math.min(transformedFeatures, Number(featureSelection.k || transformedFeatures));
  else if (featureSelection.method === "percentile") transformedFeatures = Math.min(transformedFeatures, Math.ceil(transformedFeatures * Number(featureSelection.percentile || 20) / 100));
  else if (["select_from_model", "rfe"].includes(featureSelection.method)) transformedFeatures = Math.min(transformedFeatures, Number(featureSelection.max_features || 10));
  const testRowsPerSplit = evaluationMethod === "holdout"
    ? Math.ceil(rows * testSize)
    : evaluationMethod === "repeated_random_split"
      ? Math.ceil(rows * (1 - trainingSize / 100))
      : ["leave_one_out", "leave_one_group_out"].includes(evaluationMethod) ? 1
        : ["leave_p_out", "leave_p_groups_out"].includes(evaluationMethod) ? pOut
          : Math.ceil(rows / Math.max(1, folds));
  let total = 0;
  let totalPreprocessing = 0;
  let explanationPredictionEvaluations = 0;
  let searchCandidateCount = 0;
  let gaussianProcessWork = 0;
  let gaussianProcessKernelBytes = 0;
  let polynomialExpansionWork = 0;
  let polynomialExpandedFeatures = 0;
  let polynomialExpansionBytes = 0;
  const precomputedKernelBytes = precomputedKernel ? rows ** 2 * 8 * 3 : 0;
  const contributors = [];
  const configurations = [
    ...selected.map((id) => ({ id, algorithmId: id, parameters: algorithmParams[id], searchKey: id })),
    ...algorithmInstances.map((instance) => ({
      id: instance.instance_id, algorithmId: instance.algorithm_id,
      parameters: instance.parameters || {}, searchKey: instance.instance_id,
    })),
  ];
  for (const configuration of configurations) {
    const { id, algorithmId, parameters, searchKey } = configuration;
    const algorithm = algorithms.find((entry) => entry.id === algorithmId);
    if (!algorithm) continue;
    const space = optimization?.parameter_spaces?.[searchKey] || optimization?.parameter_spaces?.[algorithmId] || {};
    const cost = estimatorFitUnits(algorithm, parameters, space, featureSelection, targetClassCount, transformedFeatures, selectorInputFeatures);
    const values = Object.values(space);
    let algorithmTotal = 0;
    if (optimization && values.length && values.every((items) => Array.isArray(items) && items.length)) {
      const candidates = candidateCount(optimization.method, space, optimization.n_iter);
      const candidateEvaluations = optimization.method.startsWith("successive_halving")
        ? halvingCandidateEvaluations(candidates) : candidates;
      algorithmTotal = outerSplits * cost * (optimization.cv * candidateEvaluations + 1);
      searchCandidateCount += candidates;
      total += algorithmTotal;
      totalPreprocessing += outerSplits * preprocessingPerFit * (optimization.cv * candidateEvaluations + 1);
      if (explainability && transformedFeatures <= 200) explanationPredictionEvaluations += 0;
    } else {
      algorithmTotal = outerSplits * cost;
      total += algorithmTotal;
      totalPreprocessing += outerSplits * preprocessingPerFit;
      if (explainability && transformedFeatures <= 200) {
        explanationPredictionEvaluations += outerSplits * Math.min(300, testRowsPerSplit) * (1 + 3 * Math.max(1, transformedFeatures));
      }
    }
    if (algorithmId === "polynomial_reg") {
      const valueOptions = (name, fallback) => Array.isArray(space[name]) && space[name].length
        ? space[name] : [parameters?.[name] ?? algorithm.default_parameters?.[name] ?? fallback];
      let expandedFeatures = 0;
      for (const degree of valueOptions("degree", 2)) {
        for (const includeBias of valueOptions("include_bias", false)) {
          for (const interactionOnly of valueOptions("interaction_only", false)) {
            expandedFeatures = Math.max(expandedFeatures,
              polynomialFeatureCount(transformedFeatures, degree, includeBias, interactionOnly));
          }
        }
      }
      const candidateEvaluations = optimization && values.length
        ? (optimization.method.startsWith("successive_halving")
          ? halvingCandidateEvaluations(candidateCount(optimization.method, space, optimization.n_iter))
          : candidateCount(optimization.method, space, optimization.n_iter))
        : 1;
      const plannedFits = outerSplits * (optimization && values.length
        ? optimization.cv * candidateEvaluations + 1 : 1);
      polynomialExpandedFeatures = Math.max(polynomialExpandedFeatures, expandedFeatures);
      polynomialExpansionBytes = Math.max(polynomialExpansionBytes, rows * expandedFeatures * 8 * 2);
      polynomialExpansionWork += rows * expandedFeatures * Math.max(1, transformedFeatures) * plannedFits;
    }
    contributors.push({ id, fitUnits: Math.ceil(algorithmTotal), perOuterSplit: cost });
    if (["gaussian_process_clf", "gaussian_process_reg"].includes(algorithmId)) {
      const allParameters = { ...(algorithm.default_parameters || {}), ...(algorithm.parameters || {}), ...(parameters || {}) };
      const maxValues = (name, fallback) => Array.isArray(space[name]) && space[name].length ? space[name] : [allParameters[name] ?? fallback];
      let worstPerFit = 0;
      for (const multiClass of maxValues("multi_class", "one_vs_rest")) {
        for (const optimizer of maxValues("optimizer", "fmin_l_bfgs_b")) {
          for (const restarts of maxValues("n_restarts_optimizer", 0)) {
            const models = algorithmId === "gaussian_process_clf"
              ? (multiClass === "one_vs_one" ? Math.max(1, targetClassCount * (targetClassCount - 1) / 2) : Math.max(1, targetClassCount))
              : 1;
            const evaluations = optimizer === "none" ? 1 : 1 + 8 * (Number(restarts) + 1);
            worstPerFit = Math.max(worstPerFit, models * (rows ** 3 + rows ** 2 * transformedFeatures) * evaluations);
          }
        }
      }
      const plannedFits = outerSplits * (optimization && values.length
        ? (optimization.cv * (optimization.method.startsWith("successive_halving")
          ? halvingCandidateEvaluations(candidateCount(optimization.method, space, optimization.n_iter))
          : candidateCount(optimization.method, space, optimization.n_iter)) + 1)
        : 1);
      gaussianProcessWork += worstPerFit * plannedFits;
      gaussianProcessKernelBytes = Math.max(gaussianProcessKernelBytes, rows ** 2 * 8 * 3);
    }
  }
  contributors.sort((left, right) => right.fitUnits - left.fitUnits);
  const memoryEstimateBytes = rows * Math.max(1, transformedFeatures) * 8;
  const warnings = [];
  if (exceedsCombinatorialSplitLimit) warnings.push("Leave-P evaluation exceeds the server limit of 200 materialized splits and will be rejected before split creation.");
  if (configurations.some(({ algorithmId, parameters: overrides }) => {
    const algorithm = algorithms.find((item) => item.id === algorithmId);
    const parameters = { ...(algorithm?.default_parameters || {}), ...(algorithm?.parameters || {}), ...(overrides || {}) };
    return TREE_ENSEMBLES.has(algorithmId) && maximumSetting(parameters, {}, "n_estimators") >= 100;
  })) warnings.push("Large ensembles increase CPU time and retained tree memory.");
  if (featureSelection.method === "rfe") warnings.push("RFE repeatedly fits its estimator and is a major CPU contributor.");
  if (preprocessing.numeric_imputation === "knn") warnings.push("KNN imputation can use quadratic time and memory in row count.");
  if (preprocessing.numeric_imputation === "iterative") warnings.push("Iterative imputation repeats model fits for numeric columns.");
  if (memoryEstimateBytes > 512 * 1024 * 1024) warnings.push("The estimated dense feature matrix exceeds 512 MiB; actual preprocessing memory can be higher.");
  if (searchCandidateCount) warnings.push("Hyperparameter search repeats preprocessing and estimator fitting inside every outer training fold.");
  if (contributors.some((item) => item.fitUnits >= highCostWarningFitUnits &&
      algorithms.find((algorithm) => algorithm.id === configurations.find((entry) => entry.id === item.id)?.algorithmId)
        ?.cost_metadata?.level === "configuration_dependent")) {
    warnings.push("A configuration dependent estimator reaches the high cost warning threshold for repeated fit work.");
  }
  if (gaussianProcessWork) warnings.push("Gaussian processes use dense kernel storage and cubic training work; the server requires an explicit workload confirmation.");
  if (polynomialExpandedFeatures) warnings.push(`Polynomial Regression expands to as many as ${polynomialExpandedFeatures.toLocaleString()} features; expanded-matrix memory and repeated-fit work are estimated separately from fit-call units.`);
  if (precomputedKernel) warnings.push("Precomputed SVM input uses a dense sample-by-sample kernel matrix and bounded temporary copies; explicit configuration confirmation and the shared dense-kernel limit apply.");
  if (explainability && explanationPredictionEvaluations) warnings.push("Permutation importance adds held-out prediction calls after training.");
  const overHardLimit = total > hardFitLimit;
  const exceedsLimit = exceedsCombinatorialSplitLimit || overHardLimit || totalPreprocessing > 5000 || explanationPredictionEvaluations > 50_000_000 ||
    gaussianProcessWork > gaussianProcessWorkLimit || gaussianProcessKernelBytes > gaussianProcessKernelBytesLimit ||
    precomputedKernelBytes > gaussianProcessKernelBytesLimit ||
    polynomialExpansionBytes > gaussianProcessKernelBytesLimit || polynomialExpansionWork > gaussianProcessWorkLimit;
  const result = {
    fitUnits: Math.ceil(total), outerSplits,
    preprocessingWorkUnits: Math.round(totalPreprocessing * 100) / 100,
    explanationPredictionEvaluations,
    exceedsLimit,
  };
  if (precomputedKernel) Object.assign(result, { precomputedKernelBytes });
  if (gaussianProcessWork) Object.assign(result, {
    gaussianProcessWork: Math.ceil(gaussianProcessWork), gaussianProcessKernelBytes,
  });
  if (includeDetails) Object.assign(result, {
    searchCandidateCount,
    contributors,
    polynomialExpandedFeatures,
    polynomialExpansionBytes,
    polynomialExpansionWork,
    memoryEstimateBytes,
    warnings,
    overSoftLimit: total > softFitLimit,
    overHardLimit,
  });
  return result;
}

const PAIRWISE_PARADIGM_ALGORITHMS = new Set([
  "agglomerative", "dbscan", "spectral_clustering", "mean_shift", "optics",
  "hdbscan", "hdbscan_external", "pyclustering_cure", "pyclustering_rock",
  "kernel_pca", "one_class_svm", "local_outlier_factor",
  "label_propagation", "label_spreading",
]);

export function estimateNonSupervisedWorkload({
  algorithms = [], selected = [], algorithmParams = {}, rows = 0, features = 1,
  algorithmInstances = [], taskType = null, preprocessing = {}, numericFeatures = features,
  categoricalFeatures = 0, categoricalFeatureStats = [],
  operationLimit = 2_000_000_000, pairwiseBytesLimit = 256 * 1024 * 1024,
} = {}) {
  if ((!selected.length && !algorithmInstances.length) || rows < 1) return null;
  const safeRows = Math.max(1, Number(rows) || 1);
  const numericCount = Math.max(0, Number(numericFeatures) || 0);
  const categoricalCount = Math.max(0, Number(categoricalFeatures) || 0);
  const safeFeatures = Math.max(1, numericCount + categoricalCount || Number(features) || 1);
  const categoryCap = Math.min(1000, Math.max(2, Number(preprocessing.max_categories || 1000)));
  const categoryWidth = (preprocessing.encoding || "onehot") === "onehot"
    ? categoricalFeatureStats.length
      ? categoricalFeatureStats.reduce((sum, item) => sum + Math.min(categoryCap, Math.max(1, Number(item.unique || 0))), 0)
      : categoricalCount * categoryCap
    : preprocessing.encoding === "hashing" ? (categoricalCount ? Number(preprocessing.hashing_features || 256) : 0)
    : categoricalCount;
  let preprocessingUnits = preprocessingWorkPerFit(preprocessing, safeRows, numericCount, categoricalCount, categoricalFeatureStats);
  if (preprocessingUnits === null) return {
    operations: 0, pairwiseBytes: 0, exceedsLimit: true, operationLimit, pairwiseBytesLimit,
    contributors: [], preprocessingRejected: true,
  };
  if (categoricalCount) {
    // Category conversion and bounded one-hot materialization both scale with rows × encoded width.
    const encodingUnits = preprocessing.encoding === "hashing" ? 0 : safeRows * categoryWidth / 1_000_000;
    if (!Number.isFinite(encodingUnits)) return {
      operations: 0, pairwiseBytes: 0, exceedsLimit: true, operationLimit, pairwiseBytesLimit,
      contributors: [], preprocessingRejected: true,
    };
    preprocessingUnits += encodingUnits;
  }
  let transformedFeatures = Math.max(1, numericCount + categoryWidth + (preprocessing.missing_indicators === true ? numericCount + categoricalCount : 0));
  if (preprocessing.feature_extraction === "polynomial") {
    transformedFeatures = polynomialFeatureCount(transformedFeatures, Number(preprocessing.polynomial_degree || 2), false, preprocessing.polynomial_interaction_only === true);
  } else if (["pca", "truncated_svd"].includes(preprocessing.feature_extraction)) {
    transformedFeatures = Math.max(1, Number(preprocessing.feature_components || 2));
  }
  const integer = (value, fallback, minimum = 1) => {
    const result = Number(value ?? fallback);
    return Number.isFinite(result) ? Math.max(minimum, Math.floor(result)) : minimum;
  };
  let operations = 0;
  let pairwiseBytes = 0;
  const contributors = [];
  const configurations = [
    ...selected.map((id) => ({ id, algorithmId: id, parameters: algorithmParams[id] || {} })),
    ...algorithmInstances.map((item) => ({ id: item.instance_id, algorithmId: item.algorithm_id, parameters: item.parameters || {} })),
  ];
  for (const configuration of configurations) {
    const { id, algorithmId } = configuration;
    const algorithm = algorithms.find((item) => item.id === algorithmId);
    if (!algorithm) continue;
    const parameters = { ...(algorithm.default_parameters || {}), ...(algorithm.parameters || {}), ...configuration.parameters };
    let work = 0;
    if (PAIRWISE_PARADIGM_ALGORITHMS.has(algorithmId)) {
      work = safeRows * safeRows * transformedFeatures;
      if (["spectral_clustering", "kernel_pca"].includes(algorithmId)) work = safeRows ** 3;
      if (["label_propagation", "label_spreading"].includes(algorithmId)) {
        work *= integer(parameters.max_iter, algorithmId === "label_propagation" ? 1000 : 30);
      }
      if (algorithmId === "pyclustering_cure") work *= integer(parameters.number_represent_points, 5);
      pairwiseBytes = Math.max(pairwiseBytes, safeRows ** 2 * 8 * 3);
    } else if (algorithmId === "fuzzy_cmeans") {
      const clusters = integer(parameters.n_clusters, 3);
      work = safeRows * transformedFeatures * clusters * integer(parameters.max_iter, 150);
      pairwiseBytes = Math.max(pairwiseBytes, safeRows * clusters * 8 * 4);
    } else if (algorithmId === "pyclustering_bang") {
      work = safeRows * transformedFeatures * (2 ** Math.min(20, integer(parameters.levels, 3)));
    } else if (algorithmId === "tsne") {
      const iterations = integer(parameters.max_iter, 1000);
      if (parameters.method === "exact") {
        work = safeRows ** 2 * transformedFeatures * iterations;
        pairwiseBytes = Math.max(pairwiseBytes, safeRows ** 2 * 8 * 3);
      } else {
        work = safeRows * transformedFeatures * Math.max(1, Math.ceil(Math.log2(Math.max(2, safeRows)))) * iterations * 10;
        pairwiseBytes = Math.max(pairwiseBytes, safeRows ** 2 * 8);
      }
    } else if (["gaussian_mixture", "bayesian_gaussian_mixture"].includes(algorithmId)) {
      work = safeRows * transformedFeatures ** 2 * integer(parameters.n_components, 1) * integer(parameters.max_iter, 100);
    } else if (["kmeans", "minibatch_kmeans"].includes(algorithmId)) {
      const nInit = parameters.n_init === "auto" ? (parameters.init === "random" ? 10 : 1) : integer(parameters.n_init, 1);
      work = safeRows * transformedFeatures * integer(parameters.n_clusters, 8) * integer(parameters.max_iter, 300) * nInit;
    } else if (algorithmId === "nmf") {
      work = safeRows * transformedFeatures * integer(parameters.n_components, 2) * integer(parameters.max_iter, 200);
    } else if (algorithmId === "pca") {
      const components = Math.min(safeRows, transformedFeatures, integer(parameters.n_components, Math.min(safeRows, transformedFeatures)));
      const solver = parameters.svd_solver || "auto";
      if (solver === "covariance_eigh" || (solver === "auto" && transformedFeatures <= 1000 && safeRows >= 10 * transformedFeatures)) {
        work = safeRows * transformedFeatures ** 2 + transformedFeatures ** 3;
        pairwiseBytes = Math.max(pairwiseBytes, transformedFeatures ** 2 * 8 * 3);
      } else if (solver === "randomized") {
        const width = Math.min(transformedFeatures, components + integer(parameters.n_oversamples, 10));
        work = safeRows * transformedFeatures * width * integer(parameters.iterated_power, 7);
        pairwiseBytes = Math.max(pairwiseBytes, (safeRows * width + transformedFeatures * width) * 8 * 2);
      } else {
        work = safeRows * transformedFeatures * Math.min(safeRows, transformedFeatures);
        pairwiseBytes = Math.max(pairwiseBytes, safeRows * transformedFeatures * 8 * 2);
      }
    } else if (algorithmId === "fast_ica") {
      const components = Math.min(transformedFeatures, integer(parameters.n_components, transformedFeatures));
      work = safeRows * transformedFeatures * Math.min(safeRows, transformedFeatures) + safeRows * transformedFeatures * components * integer(parameters.max_iter, 200);
      pairwiseBytes = Math.max(pairwiseBytes, (safeRows * transformedFeatures + transformedFeatures ** 2) * 8 * 2);
    } else if (algorithmId === "truncated_svd") {
      const components = Math.min(transformedFeatures, integer(parameters.n_components, 2));
      const width = components + (parameters.algorithm === "arpack" ? 1 : integer(parameters.n_oversamples, 10));
      const boundedWidth = Math.min(transformedFeatures, width);
      work = safeRows * transformedFeatures * boundedWidth * integer(parameters.n_iter, 5);
      pairwiseBytes = Math.max(pairwiseBytes, (safeRows * boundedWidth + transformedFeatures * boundedWidth) * 8 * 2);
    } else if (algorithmId === "incremental_pca") {
      const components = Math.min(safeRows, transformedFeatures, integer(parameters.n_components, Math.min(safeRows, transformedFeatures)));
      const batchSize = parameters.batch_size == null
        ? Math.min(safeRows, 5 * transformedFeatures)
        : Math.min(safeRows, Math.max(components, integer(parameters.batch_size, 5 * transformedFeatures)));
      const remainder = safeRows % batchSize;
      const effectiveBatch = remainder && remainder < components && batchSize < safeRows
        ? Math.min(safeRows, batchSize + remainder) : batchSize;
      work = safeRows * transformedFeatures * Math.min(effectiveBatch, transformedFeatures) + safeRows * transformedFeatures * components;
      pairwiseBytes = Math.max(pairwiseBytes, effectiveBatch * transformedFeatures * 8 * 2 + safeRows * components * 8);
    } else if (algorithmId === "bisecting_kmeans") {
      work = safeRows * transformedFeatures * Math.max(1, integer(parameters.n_clusters, 8) - 1) * integer(parameters.max_iter, 300) * integer(parameters.n_init, 1);
      pairwiseBytes = Math.max(pairwiseBytes, safeRows * transformedFeatures * 8 * 2);
    } else if (algorithmId === "self_training") {
      work = safeRows * transformedFeatures * (integer(parameters.max_iter, 10) + 1);
    } else if (["linear_autoencoder", "linear_contrastive"].includes(algorithmId)) {
      work = safeRows * transformedFeatures * integer(parameters.embedding_dim, Math.min(8, transformedFeatures)) * integer(parameters.epochs, 100);
    } else if (algorithmId === "isolation_forest") {
      const samples = Math.min(safeRows, integer(parameters.max_samples, 256));
      work = integer(parameters.n_estimators, 100) * samples * transformedFeatures * Math.max(1, Math.ceil(Math.log2(Math.max(2, samples))));
    }
    if (taskType === "clustering") {
      work += safeRows ** 2 * transformedFeatures;
      pairwiseBytes = Math.max(pairwiseBytes, safeRows ** 2 * 8);
    }
    work += preprocessingUnits;
    operations += work;
    contributors.push({ id, algorithm_id: algorithmId, operations: Math.ceil(work) });
  }
  return {
    operations: Math.ceil(operations),
    pairwiseBytes: Math.ceil(pairwiseBytes),
    exceedsLimit: operations > operationLimit || pairwiseBytes > pairwiseBytesLimit,
    operationLimit,
    pairwiseBytesLimit,
    contributors,
  };
}
