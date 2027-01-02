const ID_HINT = /(^|[_\s-])(id|uuid|key|index|record|customer|account)([_\s-]|$)/i;
const LEAKAGE_HINT = /(target|label|outcome|result|future|post[_\s-]?event|diagnos|class)/i;
const GROUP_HINT = /(group|subject|patient|customer|user|site|batch|family)/i;
const TIME_HINT = /(date|time|timestamp|year|month|sequence|period)/i;

const CANDIDATES = {
  classification: ["dummy_clf", "logistic_regression", "sgd_clf", "random_forest_clf", "hist_gradient_boosting_clf"],
  regression: ["dummy_reg", "ridge_regression", "sgd_reg", "random_forest_reg", "hist_gradient_boosting_reg"],
  clustering: ["kmeans", "agglomerative", "minibatch_kmeans", "dbscan", "gaussian_mixture"],
  dimensionality_reduction: ["pca", "truncated_svd", "fast_ica"],
  anomaly_detection: ["isolation_forest", "local_outlier_factor", "one_class_svm"],
  semi_supervised: ["label_spreading", "label_propagation", "self_training"],
  self_supervised: ["linear_autoencoder", "linear_contrastive"],
};

function idOf(item) { return String(item?.id || item?.algorithm_id || ""); }
function catalogMap(catalog) { return new Map((Array.isArray(catalog) ? catalog : catalog?.algorithms || []).map((item) => [idOf(item), item])); }

export function analyzeDataset(preview, catalog, { objective = "", targetColumn = "", priority = "balanced" } = {}) {
  if (!preview || !Array.isArray(preview.columns) || !Number.isFinite(Number(preview.total_rows ?? preview.rows)) || Number(preview.total_rows ?? preview.rows) < 1) throw new Error("A valid dataset preview with a positive row count is required.");
  const rows = Number(preview.total_rows ?? preview.rows);
  const columns = preview.columns;
  const available = catalogMap(catalog);
  const numeric = columns.filter((column) => column.detected_type === "Numeric" || /^(int|float)/i.test(column.dtype || ""));
  const categorical = columns.filter((column) => !numeric.includes(column));
  const missingColumns = columns.filter((column) => Number(column.missing_values) > 0);
  const constants = columns.filter((column) => Number(column.non_missing_unique_count) <= 1 && Number(column.missing_values) < rows);
  const identifiers = columns.filter((column) => (Number(column.non_missing_unique_count) >= rows * 0.9 && Number(column.missing_values) === 0) || ID_HINT.test(column.name));
  const leakageCandidates = columns.filter((column) => LEAKAGE_HINT.test(column.name) && column.name !== targetColumn);
  const groupCandidates = columns.filter((column) => GROUP_HINT.test(column.name) && column.name !== targetColumn);
  const timeCandidates = columns.filter((column) => TIME_HINT.test(column.name) && column.name !== targetColumn);
  const highCardinality = categorical.filter((column) => Number(column.non_missing_unique_count) > 100);
  const numericStats = preview.statistics || {};
  const negativeColumns = numeric.filter((column) => Number.isFinite(Number(numericStats[column.name]?.min)) && Number(numericStats[column.name].min) < 0).map((column) => column.name);
  const outlierColumns = numeric.filter((column) => Number(numericStats[column.name]?.outlier_count_iqr_1_5) > 0).map((column) => column.name);
  const nonFiniteCandidates = numeric.filter((column) => Number(column.numeric_value_count) > Number(numericStats[column.name]?.count ?? column.numeric_value_count)).map((column) => column.name);
  const ranges = numeric.map((column) => Number(numericStats[column.name]?.max) - Number(numericStats[column.name]?.min)).filter((range) => Number.isFinite(range) && range > 0);
  const scaleRatio = ranges.length > 1 ? Math.max(...ranges) / Math.min(...ranges) : 1;
  const transformedEstimate = numeric.length + categorical.reduce((sum, column) => sum + Math.min(1000, Number(column.non_missing_unique_count) || 1), 0);
  const target = columns.find((column) => column.name === targetColumn) || null;
  const minClass = Number(target?.class_distribution?.minimum_class_count ?? target?.minimum_class_count ?? 0);
  const uniqueTarget = Number(target?.non_missing_unique_count || 0);
  const targetNumeric = Boolean(target && (target.detected_type === "Numeric" || /^(int|float)/i.test(target.dtype || "")));
  const likelyContinuous = targetNumeric && uniqueTarget > Math.min(20, Math.max(10, rows * 0.1));
  const ambiguousTarget = Boolean(target && targetNumeric && !likelyContinuous);
  let task = objective;
  const needsChoice = !task && Boolean(target && (likelyContinuous || ambiguousTarget));
  if (!task && target && !targetNumeric) task = "classification";
  const taskName = { classification: "Classification", regression: "Regression", clustering: "Clustering", dimensionality_reduction: "Dimensionality reduction", anomaly_detection: "Anomaly detection", semi_supervised: "Semi-supervised learning", self_supervised: "Self-supervised learning" }[task] || "Choose an objective";
  const recommendations = [];
  const add = (kind, title, evidence, action, reason, limitation = "") => recommendations.push({ id: `${kind}-${recommendations.length}`, kind, title, evidence, action, reason, limitation });

  if (missingColumns.length) add("cleaning", "Review missing values", `${missingColumns.map((column) => `${column.name}: ${column.missing_values}`).join(", ")}.`, "Use fold-local numeric/categorical imputation for model evaluation, or review values in Data Cleaning.", "Imputation can retain rows while avoiding validation-fold information leakage.", "Permanent editor changes alter a derived dataset; the uploaded original is retained.");
  if (constants.length) add("cleaning", "Review constant columns", constants.map((column) => column.name).join(", "), "Consider excluding these columns in the feature roles or variance selection.", "A constant feature carries no split information in this dataset.", "The preview summary is exact for each stored column.");
  if (identifiers.length) add("cleaning", "Review identifier-like columns", identifiers.map((column) => column.name).join(", "), "Confirm whether these columns should be excluded as features.", "Unique values or identifier-like names may let a model memorize row identity.", "This is a heuristic and may flag legitimate high-cardinality measurements.");
  if (leakageCandidates.length) add("warning", "Investigate possible target leakage", leakageCandidates.map((column) => column.name).join(", "), "Check how these columns were collected and exclude any post-outcome information.", "Names resemble labels or post-outcome fields.", "Names alone cannot establish leakage.");
  if (highCardinality.length) add("warning", "Check categorical expansion", highCardinality.map((column) => `${column.name} (${column.non_missing_unique_count} distinct)`).join(", "), "Use the category cap or rare grouping, or consider frequency/count encoding or fixed hash buckets.", `Estimated transformed width is approximately ${transformedEstimate.toLocaleString()} before selection.`, "This estimate is based on cardinality and may differ after fold-local encoding.");
  if (negativeColumns.length) add("preprocessing", "Check algorithms that require nonnegative features", `Negative values occur in: ${negativeColumns.join(", ")}.`, "If selecting MultinomialNB or ComplementNB in the existing classifier, choose a nonnegative feature transformation such as fold-local MinMax scaling; do not shift data globally.", "Negative input is incompatible with these count-based estimators; other candidates may allow it.");
  if (nonFiniteCandidates.length) add("cleaning", "Review invalid numeric values", `Non-finite or unparsable numeric values may occur in: ${nonFiniteCandidates.join(", ")}.`, "Inspect the source and use supported fold-local imputation only if these values represent missingness.", "The bounded preview cannot distinguish every source-format issue.");
  if (outlierColumns.length) add("cleaning", "Investigate possible outliers", `IQR summaries identify values in: ${outlierColumns.join(", ")}.`, "Review domain validity and compare robust estimators/scaling where appropriate; do not remove points automatically.", "The 1.5×IQR rule is a screening heuristic, not proof of error.");
  if (scaleRatio > 1000) add("preprocessing", "Review feature scale differences", `Largest to smallest nonconstant numeric range ratio is about ${scaleRatio.toExponential(1)}.`, "Consider fold-local scaling for distance- or gradient-sensitive candidates; tree models usually do not need it.", "Range ratios do not account for units or distribution shape.");
  if (groupCandidates.length || timeCandidates.length) add("evaluation", "Confirm group or time structure", [...groupCandidates.map((column) => `possible group: ${column.name}`), ...timeCandidates.map((column) => `possible time: ${column.name}`)].join("; "), "If these columns define dependence or ordering, assign the role explicitly and choose Group or Time Series evaluation.", "Related rows must not cross training and evaluation partitions.", "Column names are only hints; no dependency is inferred.");
  if (columns.length > 20_000 || transformedEstimate > 20_000) add("warning", "Transformed feature limit may be exceeded", `${transformedEstimate.toLocaleString()} estimated features; application cap is 20,000.`, "Reduce category expansion or select a compatible encoding before execution.", "The transformed-width bound protects memory.");
  if (preview.exploration_sample?.sampled) add("info", "Some exploration views are sampled", `Numeric exploration sample: ${preview.exploration_sample.rows ?? preview.exploration_sample.data?.length ?? "bounded"} rows.`, "Treat sample-based charts as descriptive; use full summary fields for aggregate counts.", "No performance claim is inferred from sampled chart points.");

  let folds = Math.min(5, Math.max(2, Math.floor(rows / 2)));
  if (task === "classification" && target) {
    if (minClass >= 2) folds = Math.min(folds, minClass);
    else folds = 0;
    if (minClass > 0 && minClass < 5) add("evaluation", "Use feasible stratified folds", `Smallest known class has ${minClass} row(s).`, minClass >= 2 ? `Use at most ${minClass} stratified folds, or a holdout with enough examples in each partition.` : "Use a larger dataset or review the target; stratified cross-validation needs at least two examples per class.", "Fold count cannot exceed the smallest class count.");
    if (target?.class_distribution?.imbalance_ratio > 10) add("metric", "Prefer imbalance-aware metrics", `Class ratio is approximately ${Number(target.class_distribution.imbalance_ratio).toFixed(1)}:1.`, "Review balanced accuracy, macro/weighted F1, and per-class recall; use class weighting only when supported.", "A high overall accuracy can hide poor minority-class recall.");
  }
  if (target && (uniqueTarget > 100 || uniqueTarget >= rows * 0.5) && !targetNumeric) add("target", "Review high-cardinality target", `${target.name} has ${uniqueTarget} distinct observed values across ${rows} rows.`, "Confirm this is a classification label rather than an identifier or record key; Regression may fit only if it is a measured numeric quantity.", "High-cardinality labels can indicate an inappropriate target selection.");
  if (task === "semi_supervised" && target && Number(target.missing_values) > 0) add("target", "Partially labeled target detected", `${target.missing_values} missing labels in ${target.name}.`, "Choose a supported semi-supervised method and confirm that missing target values mean unlabeled examples.", "Missingness may instead indicate data-quality problems; the advisor does not relabel samples.");
  if (target && (likelyContinuous || ambiguousTarget)) add("target", likelyContinuous ? "Confirm continuous target interpretation" : "Numeric target is ambiguous", `Target ${target.name} has ${uniqueTarget} distinct observed values.`, likelyContinuous ? "Regression may fit if this column is a measured quantity; confirm the intended objective." : "Choose Classification for numeric category codes or Regression for a measured continuous value.", "Numeric storage does not determine the scientific task.");
  if (!target && !["clustering", "dimensionality_reduction", "anomaly_detection", "self_supervised"].includes(task)) add("target", "Select a target explicitly", "No target column was selected for this analysis.", "Choose the target in the existing task page before applying a supervised configuration.", "The advisor never assigns a target automatically.");

  const candidateIds = CANDIDATES[task] || [];
  const candidateAlgorithms = candidateIds.map((id) => available.get(id)).filter((item) => item && item.availability !== "unavailable" && item.status !== "invalid");
  const descriptions = {
    dummy_clf: ["A simple baseline for classifier comparisons.", "Does not learn feature relationships."], dummy_reg: ["A simple reference for continuous targets.", "Does not model feature relationships."],
    logistic_regression: ["A linear classifier whose coefficients can aid interpretation.", "Scaling and class structure affect fit; nonlinear boundaries may be missed."], ridge_regression: ["A regularized linear candidate for correlated features.", "Nonlinear relationships need transformations or a different family."],
    sgd_clf: ["An efficient linear classifier for larger feature spaces.", "Scaling and convergence should be reviewed."], sgd_reg: ["An efficient linear regressor for larger feature spaces.", "Scaling and convergence should be reviewed."],
    random_forest_clf: ["A nonlinear tree ensemble that can model interactions.", "Larger forests use more CPU and retained memory; scaling is generally unnecessary."], random_forest_reg: ["A nonlinear tree ensemble for feature interactions.", "Larger forests use more CPU and retained memory; extrapolation is limited."],
    hist_gradient_boosting_clf: ["A boosted tree candidate for structured numeric features.", "Can be more computationally intensive and needs fold-valid sample counts."], hist_gradient_boosting_reg: ["A boosted tree candidate for structured numeric features.", "Can be more computationally intensive and needs fold-valid sample counts."],
    kmeans: ["A centroid-based clustering baseline.", "Requires a cluster count and is sensitive to scale and outliers."], minibatch_kmeans: ["A lower-cost centroid method for larger datasets.", "Requires a cluster count and may vary with initialization."], agglomerative: ["A hierarchical clustering option.", "Pairwise distance work and memory grow with row count."], dbscan: ["A density-based candidate that can identify noise points.", "Sensitive to scale and neighborhood parameters."], gaussian_mixture: ["A probabilistic clustering candidate with soft assignments.", "Assumes mixture structure and needs a component count."],
    pca: ["A linear projection that can summarize numeric-feature variance.", "Scale affects components; this is not a prediction score."], truncated_svd: ["A dimensionality reduction option that can retain sparse structure.", "Component count must fit transformed feature dimensions."], fast_ica: ["A component method for approximately independent latent signals.", "Its independence assumptions may not match the data."],
    isolation_forest: ["A tree-based anomaly detector.", "Review anomaly-score thresholds and contamination settings."], local_outlier_factor: ["A local-density anomaly detector.", "Neighborhood size and feature scaling affect scores."], one_class_svm: ["A boundary-based anomaly detector.", "Scaling matters and fitting can be costly on larger samples."],
    label_spreading: ["Uses a graph to spread known class labels.", "Graph settings and labeled fraction affect results."], label_propagation: ["Propagates known labels through feature-space similarity.", "Requires genuine labels and an appropriate graph."], self_training: ["Can iteratively use confident pseudo-labels.", "Pseudo-label errors may reinforce themselves."],
    linear_autoencoder: ["Learns a compact nonlinear numeric representation without target labels.", "Its retained reconstruction error is training-set error; use a separate downstream evaluation to assess transfer."], linear_contrastive: ["Learns a representation with Gaussian positive views and a squared-hinge negative-pair margin.", "The legacy temperature parameter is a margin, and the loss is not downstream quality."],
  };
  const selectedCandidates = candidateAlgorithms.slice(0, priority === "speed" ? 3 : 5).map((item, index) => ({
    id: idOf(item), name: item.name || item.display_name || idOf(item),
    category: ["Simple baseline", "Interpretable candidate", "Efficient candidate", "Nonlinear candidate", "Advanced candidate"][index] || "Compatible candidate",
    explanation: descriptions[idOf(item)]?.[0] || "Provides a different model family for comparison.",
    limitation: `${descriptions[idOf(item)]?.[1] || "Review estimator-specific constraints."} Compatibility does not predict measured performance.`,
    compatibility: "Registered for this task; dataset constraints remain subject to validation.",
    cost: /forest|hist_gradient|agglomerative|one_class_svm/i.test(idOf(item)) ? "Potentially more expensive" : "Cost depends on selected evaluation and parameters",
  }));
  const preprocessing = {};
  if (missingColumns.some((column) => numeric.includes(column))) preprocessing.numeric_imputation = "median";
  if (missingColumns.some((column) => categorical.includes(column))) preprocessing.categorical_imputation = "most_frequent";
  if (categorical.length && !highCardinality.length && ["classification", "regression"].includes(task)) preprocessing.encoding = "onehot";
  if (task === "classification" && target?.class_distribution?.imbalance_ratio > 10) preprocessing.metric_note = "Consider macro or balanced metrics; class_weight is estimator-specific.";
  if (task === "classification" && ambiguousTarget) preprocessing.objective_note = "Confirm if numeric target codes represent classes.";
  if (["classification", "regression"].includes(task) && numeric.length && candidateAlgorithms.some((item) => /knn|svm|linear|logistic/i.test(idOf(item)))) preprocessing.scaling_note = "Consider a compatible scaler for distance- or scale-sensitive candidates; keep it inside the existing training-fold pipeline.";

  return {
    summary: { rows, columns: columns.length, numericFeatures: numeric.length, categoricalFeatures: categorical.length, missingValues: Number(preview.missing_values || 0), transformedFeatureEstimate: transformedEstimate, target: target?.name || null, targetType: target?.detected_type || null, targetUniqueValues: uniqueTarget || null, classDistribution: target?.class_distribution?.top_values || [], classDistributionTruncated: Boolean(target?.class_distribution?.truncated), task, taskName, needsChoice, likelyContinuous, ambiguousTarget, minimumClassCount: minClass || null, maximumStratifiedFolds: task === "classification" && target ? (minClass >= 2 ? minClass : 1) : null, sampledNumericExploration: Boolean(preview.exploration_sample?.sampled), duplicateRows: "Not available in the bounded preview; use Data Cleaning to calculate." },
    recommendations,
    candidateAlgorithms: selectedCandidates,
    evaluation: { method: task === "classification" && folds >= 2 ? "stratified_kfold" : task === "regression" ? "kfold" : "holdout", folds: folds >= 2 ? folds : null, metric: task === "classification" ? "accuracy, balanced accuracy, macro/weighted F1 as appropriate" : task === "regression" ? "MAE, RMSE, R²; inspect MAPE when targets include zero" : task === "clustering" ? "silhouette only when at least two valid clusters are present" : "Use task-specific retained evaluation outputs; cluster IDs are not class labels." },
    preprocessing,
    hints: { identifiers: identifiers.map((column) => column.name), possibleLeakage: leakageCandidates.map((column) => column.name), possibleGroups: groupCandidates.map((column) => column.name), possibleTimes: timeCandidates.map((column) => column.name), negativeValues: negativeColumns.length > 0, negativeColumns, outlierColumns, nonFiniteCandidates, scaleRatio },
  };
}
