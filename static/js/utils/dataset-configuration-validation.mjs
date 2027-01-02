const stratifiedMethods = new Set(["stratified_kfold", "repeated_kfold", "stratified_group_kfold", "stratified_shuffle_split"]);
const foldMethods = new Set(["kfold", "stratified_kfold", "repeated_kfold", "group_kfold", "stratified_group_kfold", "time_series_split"]);
const groupedMethods = new Set(["group_kfold", "stratified_group_kfold", "group_shuffle_split", "leave_one_group_out", "leave_p_groups_out"]);

function message(kind, algorithm, parameter, reason, suggestion) {
  const owner = algorithm ? `${algorithm} · ` : "";
  const setting = parameter ? `${parameter}: ` : "";
  return `${kind} · ${owner}${setting}${reason} ${suggestion ? `Suggested correction: ${suggestion}` : ""}`.trim();
}

function finiteCount(value) {
  if (value === null || value === undefined || value === "") return null;
  return Number.isSafeInteger(Number(value)) && Number(value) >= 0 ? Number(value) : null;
}

function effectiveRows(config, dataset) {
  const total = finiteCount(dataset?.total_rows ?? dataset?.rows);
  if (total === null) return null;
  const task = config.task || config.task_type;
  const targetName = task === "classification" || task === "regression"
    ? Object.entries(config.roles || {}).find(([, role]) => ["target", "target_clf", "target_reg"].includes(role))?.[0]
    : null;
  const target = targetName ? (dataset.columns || []).find((column) => column.name === targetName) : null;
  const missingRows = target ? finiteCount(target.missing_values) : null;
  const nonMissingRows = target && missingRows !== null ? Math.max(0, total - missingRows) : total;
  const numericTargetRows = task === "regression" && target ? finiteCount(target.numeric_value_count) : null;
  const usableRows = numericTargetRows !== null ? Math.min(total, numericTargetRows) : nonMissingRows;
  const rawLimit = config.max_rows ?? config.row_limit ?? "All rows";
  const requested = rawLimit === "Custom" ? finiteCount(config.custom_max_rows)
    : rawLimit === "All rows" || rawLimit === "all" ? usableRows : finiteCount(rawLimit);
  return requested === null ? usableRows : Math.min(usableRows, requested);
}

function minimumTrainingRows(config, rows) {
  if (!rows) return null;
  const method = config.evaluation_method || "holdout";
  if (foldMethods.has(method)) {
    const folds = Math.max(2, Number(config.n_splits) || 5);
    if (method === "time_series_split") return Math.floor(rows / (folds + 1));
    return Math.floor(rows * (folds - 1) / folds);
  }
  if (method === "repeated_random_split") return Math.floor(rows * (Number(config.training_size) || 70) / 100);
  if (["shuffle_split", "stratified_shuffle_split", "group_shuffle_split"].includes(method)) {
    return Math.floor(rows * (1 - (Number(config.test_size) || 0.2)));
  }
  return method === "holdout" ? Math.floor(rows * (1 - (Number(config.test_size) || 0.2))) : rows;
}

function featureCount(config, dataset, paradigm) {
  const columns = Array.isArray(dataset?.columns) ? dataset.columns : [];
  let selected;
  if (paradigm === "self_supervised") {
    const names = new Set(config.feature_columns || []);
    selected = columns.filter((column) => names.has(column.name));
  } else if (config.roles && typeof config.roles === "object") {
    selected = columns.filter((column) => ["num", "cat"].includes(config.roles[column.name]));
  } else {
    selected = columns.filter((column) => column.name !== config.reference_column);
  }
  const numeric = selected.filter((column) => column.detected_type === "Numeric" || config.roles?.[column.name] === "num");
  const categorical = selected.filter((column) => !numeric.includes(column));
  const preprocessing = config.preprocessing || {};
  const encoding = preprocessing.encoding || "onehot";
  let transformed = numeric.length + categorical.length;
  if (encoding === "onehot") {
    const cap = Math.max(2, Number(preprocessing.max_categories) || 1000);
    transformed = numeric.length + categorical.reduce((sum, column) => {
      const count = finiteCount(column.non_missing_unique_count);
      return sum + Math.max(1, Math.min(count ?? 1, cap));
    }, 0);
  }
  if (preprocessing.missing_indicators === true) transformed += selected.length;
  if (preprocessing.feature_extraction === "polynomial") {
    const degree = Math.max(2, Math.min(3, Number(preprocessing.polynomial_degree) || 2));
    const choose = (n, k) => {
      if (k > n) return 0;
      let value = 1;
      for (let index = 1; index <= k; index += 1) value = value * (n - k + index) / index;
      return Math.round(value);
    };
    transformed = preprocessing.polynomial_interaction_only === true
      ? Array.from({ length: Math.min(degree, transformed) }, (_, index) => choose(transformed, index + 1)).reduce((sum, value) => sum + value, 0)
      : choose(transformed + degree, degree) - 1;
  } else if (["pca", "truncated_svd"].includes(preprocessing.feature_extraction)) {
    transformed = Number(preprocessing.feature_components) || 2;
  }
  const selection = config.feature_selection || {};
  if (selection.method === "k_best" && Number.isFinite(Number(selection.k))) transformed = Math.min(transformed, Number(selection.k));
  if (selection.method === "percentile" && Number.isFinite(Number(selection.percentile))) transformed = Math.max(1, Math.ceil(transformed * Number(selection.percentile) / 100));
  if (["select_from_model", "rfe"].includes(selection.method) && Number.isFinite(Number(selection.max_features))) transformed = Math.min(transformed, Number(selection.max_features));
  return { raw: selected.length, numeric: numeric.length, categorical: categorical.length, transformed };
}

function checkParameter(value, schema, context = {}) {
  if (schema.type === "choice_list") {
    const minimum = Number.isInteger(schema.minimum_items) ? schema.minimum_items : 1;
    const maximum = Number.isInteger(schema.maximum_items) ? schema.maximum_items : (schema.options || []).length;
    if (!Array.isArray(value)) return "must be a list of supported choices";
    if (value.length < minimum || value.length > maximum) return `must contain ${minimum}–${maximum} choices`;
    if (value.some((item) => typeof item !== "string" || !schema.options?.includes(item))) {
      return `must contain only supported choices (${(schema.options || []).join(", ")})`;
    }
    if (new Set(value).size !== value.length) return "must not contain duplicate choices";
    return null;
  }
  if (schema.type === "count_fraction") {
    const marker = "__mlbench_numeric_mode__";
    const tagged = value && typeof value === "object" && value[marker];
    const mode = tagged || (value === null ? "none" : typeof value === "string" ? "native" : Number.isInteger(value) ? "count" : "fraction");
    const number = tagged ? value.value : value;
    if (mode === "none") return schema.nullable ? null : "does not allow None";
    if (mode === "native") return schema.native_options?.includes(number) ? null : `must use a supported native option (${(schema.native_options || []).join(", ")})`;
    if (mode === "count") {
      if (!Number.isSafeInteger(number)) return "Count mode requires a whole number";
      if (number < (schema.minimum ?? 1)) return `count must be at least ${schema.minimum ?? 1}`;
      const max = schema.maximum === "training_samples" ? context.trainingSamples : schema.maximum === "features" ? context.featureCount : schema.maximum;
      if (Number.isFinite(max) && number > max) return `count cannot exceed ${max}`;
      return null;
    }
    const fractionMinimum = schema.fraction_minimum ?? 0;
    const minimumInvalid = schema.fraction_exclusive_minimum === false ? number < fractionMinimum : number <= fractionMinimum;
    if (mode === "fraction" && typeof number === "number" && Number.isFinite(number) && !minimumInvalid && number <= (schema.fraction_maximum ?? 1)) return null;
    return `Fraction mode must be greater than 0 and at most ${schema.fraction_maximum ?? 1}`;
  }
  if (value === null && schema.nullable) return null;
  const type = schema.type;
  if (type === "integer" && (!Number.isInteger(value) || typeof value !== "number")) return "must be a whole number";
  if (type === "number" && (typeof value !== "number" || !Number.isFinite(value))) return "must be a finite number";
  if (type === "checkbox" && typeof value !== "boolean") return "must be true or false";
  if (type === "string" && typeof value !== "string") return "must be text";
  if (Array.isArray(schema.options) && !schema.options.includes(value)) return `must be one of ${schema.options.join(", ")}`;
  if (Number.isFinite(schema.minimum) && (schema.exclusive_minimum ? value <= schema.minimum : value < schema.minimum)) return `must be ${schema.exclusive_minimum ? "greater than" : "at least"} ${schema.minimum}`;
  if (Number.isFinite(schema.maximum) && (schema.exclusive_maximum ? value >= schema.maximum : value > schema.maximum)) return `must be ${schema.exclusive_maximum ? "less than" : "at most"} ${schema.maximum}`;
  return null;
}

function matchesParameterDefault(value, schema, defaultValue) {
  if (schema?.type !== "count_fraction") return Object.is(value, defaultValue);
  const marker = "__mlbench_numeric_mode__";
  const tagged = value && typeof value === "object" && value[marker];
  const mode = tagged || (value === null ? "none" : typeof value === "string" ? "native" : Number.isInteger(value) ? "count" : "fraction");
  const expectedMode = schema.default_mode || (defaultValue === null ? "none" : typeof defaultValue === "string" ? "native" : Number.isInteger(defaultValue) ? "count" : "fraction");
  const actualValue = tagged ? value.value : value;
  return mode === expectedMode && Object.is(actualValue, defaultValue);
}

export function validateDatasetConfiguration(config, dataset, algorithms, paradigm = config.learning_paradigm || "supervised", { skipClassDistribution = false } = {}) {
  const result = { errors: [], warnings: [], recommendations: [] };
  const rawRowLimit = config.max_rows ?? config.row_limit;
  if (rawRowLimit === "Custom" && finiteCount(config.custom_max_rows) === null) {
    result.errors.push(message("Error", null, "row limit", "The custom row limit is missing or invalid.", "Enter a positive whole number or select All Rows."));
  } else if (rawRowLimit !== undefined && rawRowLimit !== null && !["All rows", "all"].includes(rawRowLimit) && finiteCount(rawRowLimit) === 0) {
    result.errors.push(message("Error", null, "row limit", "A row limit must be greater than zero.", "Select All Rows or enter a positive whole number."));
  }
  const ids = config.algorithms || [];
  const byId = new Map((algorithms || []).map((item) => [item.id, item]));
  const rows = effectiveRows(config, dataset);
  const trainRows = minimumTrainingRows(config, rows);
  const features = featureCount(config, dataset, paradigm);
  const columns = new Map((dataset?.columns || []).map((column) => [column.name, column]));

  if (!ids.length && paradigm !== "reinforcement") result.errors.push(message("Error", null, "algorithms", "No algorithm is selected.", "Select at least one compatible algorithm."));
  if (rows !== null && rows < 2 && paradigm !== "reinforcement") result.errors.push(message("Error", null, "dataset rows", `Only ${rows} effective row is available.`, "Use at least two rows or select All Rows."));
  if (paradigm === "supervised" && rows !== null && rows < 4) result.errors.push(message("Error", null, "target rows", `Only ${rows} usable target rows are indicated by the available dataset preview; supervised execution needs at least four.`, "Verify the selected dataset and target column, then correct missing or invalid target values if needed."));
  if (paradigm === "semi_supervised" && config.roles) {
    const targets = Object.values(config.roles).filter((role) => ["target", "target_clf"].includes(role)).length;
    if (targets !== 1) result.errors.push(message("Error", null, "target", `semi-supervised classification requires exactly one classification target; ${targets} are selected.`, "Choose one target column."));
    if (!features.raw) result.errors.push(message("Error", null, "features", "semi-supervised learning needs at least one feature besides its target.", "Assign one or more columns as numeric or categorical features."));
  } else if (paradigm !== "reinforcement" && features.raw < 1) result.errors.push(message("Error", null, "features", "No usable feature columns are selected.", "Select at least one numeric or categorical feature."));
  if (features.raw > 0) {
    const activeColumns = (dataset?.columns || []).filter((column) =>
      config.roles && typeof config.roles === "object"
        ? ["num", "cat"].includes(config.roles[column.name])
        : column.name !== config.reference_column,
    );
    const totalRows = finiteCount(dataset?.total_rows ?? dataset?.rows);
    const emptyFeatures = activeColumns.filter((column) => rows !== null && totalRows !== null && Number(column.missing_values) >= totalRows &&
      (column.detected_type === "Numeric" ? config.preprocessing?.numeric_imputation !== "constant" : config.preprocessing?.categorical_imputation !== "constant"));
    if (emptyFeatures.length) {
      result.warnings.push(message("Warning", null, "missing feature values", `${emptyFeatures.map((column) => column.name).join(", ")} contain no observed values in preview metadata.`, "Use constant imputation or remove those feature columns; the backend validates transformed fold data."));
    }
  }

  const method = config.evaluation_method;
  if (groupedMethods.has(method) && config.roles && !Object.values(config.roles).includes("group")) {
    result.errors.push(message("Error", null, "group column", `${method} requires a group column.`, "Assign exactly one column the Group role."));
  }
  if (method === "time_series_split" && config.roles && !Object.values(config.roles).includes("time")) {
    result.errors.push(message("Error", null, "time column", "Time Series Split requires a chronological time column.", "Assign a valid time column and preserve All Rows."));
  }
  if (method === "predefined_split" && config.roles && !Object.values(config.roles).includes("split")) {
    result.errors.push(message("Error", null, "split column", "Predefined Split requires a split-membership column.", "Assign the predefined train/test split role."));
  }
  if (groupedMethods.has(method) || method === "time_series_split" || method === "predefined_split") {
    const requestedRows = config.max_rows ?? config.row_limit ?? "All rows";
    if (requestedRows !== "All rows" && requestedRows !== "all") {
      result.errors.push(message("Error", null, "row limit", `${method} must use the full ordered/grouped dataset.`, "Select All Rows."));
    }
  }

  if (paradigm === "self_supervised" && config.evaluation_target) {
    const target = (dataset.evaluation_columns || []).find((column) => column.name === config.evaluation_target);
    if (!target) result.errors.push(message("Error", null, "evaluation target", "The downstream target is missing from the evaluation dataset.", "Choose a target from the uploaded downstream evaluation dataset."));
  }

  for (const id of ids) {
    const algorithm = byId.get(id);
    if (!algorithm) {
      result.errors.push(message("Error", id, null, "The selected algorithm is absent from discovery metadata.", "Refresh the algorithm list and reselect it."));
      continue;
    }
    const name = algorithm.name || id;
    const task = config.task || config.task_type;
    if (task && algorithm.supported_task_types?.length && !algorithm.supported_task_types.includes(task)) {
      result.errors.push(message("Error", name, "task", `does not support ${task}.`, "Choose a compatible algorithm or task."));
    }
    const parameters = { ...(algorithm.default_parameters || {}), ...(algorithm.parameters || {}), ...(config.algorithm_params?.[id] || {}) };
    for (const [parameter, schema] of Object.entries(algorithm.parameter_schema || {})) {
      if (!Object.prototype.hasOwnProperty.call(parameters, parameter) && Object.prototype.hasOwnProperty.call(schema, "default")) {
        parameters[parameter] = schema.default;
      }
    }
    const schemas = algorithm.parameter_schema || {};
    const preprocessing = config.preprocessing || {};
    if (algorithm.preprocessing_mode === "nonnegative" && preprocessing.encoding === "target" && features.categorical > 0) {
      result.errors.push(message("Error", name, "preprocessing.encoding", "target encoding can produce negative values, but this estimator requires nonnegative features.", "Choose one-hot, frequency, count, or nonnegative hash buckets; the estimator's nonnegative scaling remains active."));
    }
    if (algorithm.preprocessing_mode === "nonnegative" && preprocessing.encoding === "ordinal" && features.categorical > 0) {
      result.errors.push(message("Error", name, "preprocessing.encoding", "ordinal encoding maps unseen categories to -1, but this estimator requires nonnegative features.", "Choose one-hot, frequency, count, or nonnegative hash buckets."));
    }
    if (algorithm.preprocessing_mode === "nonnegative" && ![undefined, "auto", "minmax"].includes(preprocessing.scaling)) {
      result.errors.push(message("Error", name, "preprocessing.scaling", `is incompatible with the estimator's nonnegative input requirement (${preprocessing.scaling}).`, "Choose Per estimator or Min-max scaling."));
    }
    for (const [parameter, value] of Object.entries(parameters)) {
      const schema = schemas[parameter];
      if (!schema) continue;
      const invalid = checkParameter(value, schema, { trainingSamples: minimumTrainingRows(config, rows), featureCount: features.transformed });
      if (invalid) result.errors.push(message("Error", name, parameter, invalid, `Use the displayed valid range/default for ${parameter}.`));
      if (schema.type === "count_fraction" && ["max_samples", "min_samples_split", "min_samples_leaf"].includes(parameter)) {
        const marker = "__mlbench_numeric_mode__";
        const tagged = value && typeof value === "object" && value[marker];
        const mode = tagged || (Number.isInteger(value) ? "count" : "fraction");
        const amount = tagged ? value.value : value;
        const trainingRows = minimumTrainingRows(config, rows);
        const effectiveSampleCount = mode === "count" ? amount : mode === "fraction" && Number.isFinite(trainingRows) ? Math.max(1, Math.floor(trainingRows * amount)) : trainingRows;
        const split = parameters.min_samples_split && typeof parameters.min_samples_split === "object" ? parameters.min_samples_split.value : parameters.min_samples_split;
        const leaf = parameters.min_samples_leaf && typeof parameters.min_samples_leaf === "object" ? parameters.min_samples_leaf.value : parameters.min_samples_leaf;
        if (parameter === "max_samples" && mode === "count" && amount === 1) {
          result.warnings.push(message("Warning", name, parameter, "one sampled row per estimator is likely to create single-node trees and zero feature importance.", "Use a larger Count or choose Fraction/None; the intentional stump setting remains valid."));
        } else if (parameter === "max_samples" && Number.isFinite(effectiveSampleCount) && Number.isFinite(split) && effectiveSampleCount < split) {
          result.warnings.push(message("Warning", name, parameter, `about ${effectiveSampleCount} training rows per estimator is below min_samples_split=${split}; trees may not split.`, "Increase sampled rows or lower min_samples_split if this configuration is intentional."));
        } else if (parameter === "min_samples_split" && Number.isFinite(trainingRows) && amount > trainingRows) {
          result.warnings.push(message("Warning", name, parameter, `exceeds the effective training fold size (${trainingRows}) and prevents splitting.`, "Reduce the count or use a smaller fraction."));
        } else if (parameter === "min_samples_leaf" && Number.isFinite(trainingRows) && typeof amount === "number" && mode === "count" && amount * 2 > trainingRows) {
          result.warnings.push(message("Warning", name, parameter, `two leaves would require ${amount * 2} rows, exceeding the effective training fold size (${trainingRows}).`, "Reduce the count or use a smaller fraction."));
        }
      }
      for (const [controller, allowed] of Object.entries(schema.requires || {})) {
        if (!matchesParameterDefault(value, schema, (algorithm.parameters || {})[parameter]) && !allowed.includes(parameters[controller])) {
          result.errors.push(message("Error", name, parameter, `requires ${controller} to be ${allowed.join(" or ")}.`, `Change ${controller} or restore ${parameter}'s default.`));
        }
      }
    }

    const search = config.optimization?.parameter_spaces?.[id] || {};
    for (const [parameter, candidates] of Object.entries(search)) {
      const schema = schemas[parameter];
      if (!schema) {
        result.errors.push(message("Error", name, parameter, "is not an exposed parameter and cannot be searched.", "Remove it from the search space or choose a supported parameter."));
        continue;
      }
      if (!Array.isArray(candidates) || !candidates.length) {
        result.errors.push(message("Error", name, parameter, "has no search candidates.", "Provide one or more valid candidate values."));
        continue;
      }
      for (const candidate of candidates) {
        const invalid = checkParameter(candidate, schema);
        if (invalid) result.errors.push(message("Error", name, parameter, `search candidate ${JSON.stringify(candidate)} ${invalid}.`, "Correct or remove that candidate."));
      }
    }

    if (trainRows !== null) {
      const neighbors = Number(parameters.n_neighbors);
      if (Number.isFinite(neighbors) && neighbors > trainRows) {
        result.errors.push(message("Error", name, "n_neighbors", `requests ${neighbors} neighbors, but the smallest estimated training partition has ${trainRows} rows.`, "Lower n_neighbors or use a larger training partition."));
      }
      const candidates = search.n_neighbors;
      if (Array.isArray(candidates) && Math.max(...candidates.map(Number)) > trainRows) {
        result.errors.push(message("Error", name, "n_neighbors search", `includes a value above the estimated training partition size (${trainRows}).`, "Remove candidates larger than the smallest training partition."));
      }
    }

    const componentParameter = ["dimensionality_reduction", "self_supervised"].includes(algorithm.task_type) || paradigm === "self_supervised" ? "n_components" : null;
    const components = Number(parameters.n_components ?? parameters.n_clusters);
    if (Number.isFinite(components) && rows !== null && components > rows) {
      result.errors.push(message("Error", name, componentParameter || "n_clusters", `requests ${components} components/clusters for ${rows} effective rows.`, "Reduce the component count or use more rows."));
    }
    if (componentParameter && Number.isFinite(components) && features.transformed > 0 && components > features.transformed) {
      result.errors.push(message("Error", name, componentParameter, `requests ${components} dimensions, but the effective preprocessing configuration estimates ${features.transformed} features.`, "Reduce the component count or select more usable features."));
    }
    for (const parameter of ["n_components", "n_clusters"]) {
      const candidates = search[parameter];
      const numericCandidates = Array.isArray(candidates) ? candidates.map(Number).filter(Number.isFinite) : [];
      if (numericCandidates.length && rows !== null && Math.max(...numericCandidates) > rows) {
        result.errors.push(message("Error", name, `${parameter} search`, `contains a candidate larger than the ${rows} effective rows.`, "Reduce the candidate or use more rows."));
      }
    }

    if (parameters.k != null && features.transformed > 0 && Number(parameters.k) > features.transformed) {
      result.errors.push(message("Error", name, "k", `requests ${parameters.k} selected features, while preprocessing estimates ${features.transformed}.`, "Reduce k or select more features."));
    }
  }

  const targetRole = Object.entries(config.roles || {}).find(([, role]) => ["target", "target_clf", "target_reg"].includes(role));
  const target = targetRole ? columns.get(targetRole[0]) : null;
  if (paradigm === "supervised" && target && Number(target.missing_values) > 0) {
    result.warnings.push(message("Warning", target.name, "missing target values", `${target.missing_values} rows have no target and are excluded by supervised evaluation.`, "Review the target's missing rows; dataset metadata and actual fold checks remain authoritative."));
  }
  if (!skipClassDistribution && target?.class_distribution?.available && !target.class_distribution.truncated && stratifiedMethods.has(method)) {
    const folds = Number(config.n_splits) || 5;
    const counts = target.class_distribution.top_values.map((item) => Number(item.count));
    const smallest = Math.min(...counts);
    if (smallest < folds) result.errors.push(message("Error", null, "n_splits", `Stratified evaluation requests ${folds} folds, but the smallest known class has ${smallest} rows.`, `Use at most ${smallest} folds if every class has at least two rows, otherwise add examples or choose another valid evaluation method.`));
  } else if (!skipClassDistribution && target && stratifiedMethods.has(method)) {
    result.warnings.push(message("Warning", null, "class distribution", "Class counts are incomplete in preview metadata, so the fold check cannot be proven locally.", "The server will validate every actual split before training."));
  }

  if (rows !== null && trainRows !== null && trainRows < 5 && paradigm !== "reinforcement") {
    result.warnings.push(message("Warning", null, "training rows", `the smallest estimated training partition has only ${trainRows} rows.`, "Use more rows or fewer evaluation folds if the task permits."));
  }
  if (features.categorical && config.preprocessing?.encoding === "onehot") {
    const highCardinality = (dataset.columns || []).filter((column) =>
      (column.detected_type !== "Numeric" || config.roles?.[column.name] === "cat") &&
      Number(column.non_missing_unique_count) > Number(config.preprocessing?.max_categories || 1000));
    if (highCardinality.length) result.warnings.push(message("Warning", null, "one-hot encoding", `${highCardinality.length} categorical feature(s) exceed the configured category cap.`, "Review the category cap or use frequency/count encoding or fixed hash buckets; the server applies bounded encoding."));
  }

  if (paradigm === "supervised" && config.metric_average === "binary" && target?.class_distribution?.available && !target.class_distribution.truncated && target.class_distribution.top_values.length !== 2) {
    result.errors.push(message("Error", null, "metric averaging", "binary averaging requires exactly two target classes.", "Use macro, micro, or weighted averaging for multiclass targets."));
  }
  if (config.preprocessing?.encoding === "target" && Number(config.preprocessing.target_encoder_cv) > (trainRows ?? Infinity)) {
    result.errors.push(message("Error", null, "target encoder CV", `requests ${config.preprocessing.target_encoder_cv} folds for an estimated ${trainRows} training rows.`, "Lower target encoder CV or use a larger training partition."));
  }
  if (config.preprocessing?.encoding === "target" && ["group_kfold", "stratified_group_kfold", "group_shuffle_split", "leave_one_group_out", "leave_p_groups_out", "time_series_split"].includes(method)) {
    result.errors.push(message("Error", null, "preprocessing.encoding", "target encoding's internal cross-fitting is incompatible with group-isolated or chronological evaluation.", "Choose one-hot, ordinal, frequency, count, or hash encoding, or choose a compatible evaluation method."));
  }

  if (config.optimization && trainRows !== null && Number(config.optimization.cv) > trainRows) {
    result.errors.push(message("Error", null, "optimization.cv", `requests ${config.optimization.cv} inner folds for an estimated ${trainRows} training rows.`, "Lower search CV to fit inside the smallest training partition."));
  }

  if (config.preprocessing?.numeric_imputation === "knn" && Number(config.preprocessing.imputation_neighbors) > (trainRows ?? Infinity)) {
    result.errors.push(message("Error", null, "imputation_neighbors", `exceeds the estimated training rows (${trainRows}).`, "Lower KNN imputation neighbors."));
  }
  const ratio = target?.class_distribution?.imbalance_ratio;
  if (paradigm === "supervised" && Number(ratio) >= 10) {
    result.warnings.push(message("Warning", target.name, "class distribution", `the preview reports an imbalance ratio of ${Number(ratio).toFixed(1)}.`, "Review per-class metrics and consider a supported class-weight setting; no balancing is applied automatically."));
    result.recommendations.push(message("Recommendation", target.name, "evaluation", "class imbalance may make accuracy alone misleading.", "Review macro/weighted metrics and class-specific results."));
  }
  return result;
}
