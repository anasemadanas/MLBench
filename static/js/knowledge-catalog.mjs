const algorithmKinds = new Set(["algorithm", "algorithm implementation", "algorithm variant", "statistical estimator", "regression model"]);
const slug = (value) => String(value || "entry").toLowerCase().normalize("NFKD").replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
const sectionAliases = Object.freeze({ dimensionality_reduction: "representation", anomaly_detection: "anomaly", semi_supervised: "semi", self_supervised: "self", contrastive_learning: "self" });
const sectionIdFor = (value) => sectionAliases[value] || value;
const nativeParameterNotes = Object.freeze({
  estimator: ["Supplies the component learner used by the meta-estimator or robust consensus fit.", "Each component adds its own fit and prediction cost; accepted estimator types are constrained by the owning API."],
  init: ["Supplies an initial predictor or estimator before additive boosting stages.", "The initializer must match the response/task contract; fitting it adds a base-model cost."],
  n_jobs: ["Sets available worker parallelism for independent searches, fits, or predictions.", "It can reduce wall time while increasing CPU and memory pressure; nested parallelism can oversubscribe workers."],
  verbose: ["Controls progress and diagnostic output from the estimator.", "It changes logging volume, not the scientific objective; detailed output can slow interactive runs."],
  warm_start: ["Reuses an existing fitted state when extending the estimator across fit calls.", "Results depend on prior fitted state and compatible data/configuration; a fresh estimator avoids state carry-over."],
  copy_X: ["Controls whether the estimator may copy or overwrite the supplied design matrix.", "Copying costs memory; disabling copies can expose mutation and is unsafe when callers need the original array."],
  copy_X_train: ["Controls whether Gaussian Process Regression retains a copy of training inputs for prediction.", "A copy costs O(n·d) memory; without retained inputs, later prediction cannot use the training set."],
  categorical_features: ["Identifies categorical columns handled by the histogram tree's categorical split logic.", "Indices or masks must match the training feature layout; categorical handling is estimator and version specific."],
  monotonic_cst: ["Constrains selected feature effects to increase, decrease, or remain unconstrained.", "Constraint length/order must match features; class probability semantics and unsupported output modes remain estimator-specific."],
  interaction_cst: ["Restricts which feature groups may interact within histogram tree splits.", "Feature indices must be valid and compatible with monotonic constraints; tighter groups can reduce model expressiveness."],
  priors: ["Supplies class prior probabilities used by the estimator's classification rule.", "The vector must align with classes and satisfy the estimator's probability constraints."],
  l1_ratio: ["Sets the L1 versus L2 mixture for an Elastic-Net penalty.", "It is meaningful only with the compatible penalty and usually lies in [0,1]."],
  fit_intercept: ["Controls fitting a constant offset in the linear predictor.", "Centering assumptions and explicit constant columns can make this redundant or alter interpretation."],
  shuffle: ["Randomizes the order in which samples are visited during iterative fitting.", "Its effect depends on the estimator's update algorithm; a fixed random_state is needed for repeatable order."],
  random_state: ["Seeds randomized initialization, sampling, or search steps when the estimator uses randomness.", "It affects reproducibility, not model quality guarantees; supported seed forms are defined by the installed validator."],
  n_iter_no_change: ["Sets the consecutive no-improvement window used by early-stopping logic.", "It is active only with the corresponding stopping mode; a validation subset must remain representative."],
  class_weight: ["Rescales class-specific loss contributions during fitting.", "Weights must match observed classes; weighting changes the optimization target and may affect probability calibration."],
  metric: ["Defines the distance or dissimilarity used to compare observations.", "Available metrics depend on the search backend; tree indexes support a smaller subset than brute force."],
  metric_params: ["Passes metric-specific arguments such as a covariance or variance matrix.", "The object must satisfy the selected metric's shape and positive-definiteness requirements."],
  flatten_transform: ["Controls whether a voting classifier's transformed probability output is flattened.", "This changes output shape only and is relevant to transform, not the hard/soft prediction rule."],
  max_skips: ["Caps invalid or rejected RANSAC sampling attempts.", "A restrictive cap can stop consensus search before the configured trial budget is reached."],
  is_data_valid: ["Provides a callback that rejects sampled RANSAC subsets before model fitting.", "Callable interface is native-only; callback cost repeats per candidate sample."],
  is_model_valid: ["Provides a callback that rejects fitted RANSAC candidate models.", "Callable interface is native-only and adds per-candidate evaluation work."],
  stop_n_inliers: ["Stops RANSAC once a candidate reaches the requested inlier count.", "The threshold must be feasible for the training partition and is evaluated with the residual threshold."],
  stop_score: ["Stops RANSAC when a candidate reaches the requested estimator score.", "Score meaning and feasible range follow the wrapped estimator's scoring contract."],
  solver_options: ["Passes solver-specific controls to the quantile regression numerical optimizer.", "Accepted keys and effects depend on the selected solver; unsupported keys are rejected by the native API."],
  n_targets: ["Declares the number of regression targets for a Gaussian Process estimator before fitting.", "It must agree with the response shape and affects output/covariance storage dimensions."],
});

const schemaOptionCategory = (name) => ({
  solver: "Solvers", optimizer: "Optimizers", kernel: "Kernels", criterion: "Split Criteria", splitter: "Split Search",
  loss: "Loss and Objective", link: "Link Function", power: "Response Distribution", metric: "Distance Metric", weights: "Weighting",
  penalty: "Regularization", alpha: "Regularization / Smoothing", C: "Regularization Strength", l1_ratio: "Regularization Mix",
  n_components: "Component Count", quantile: "Quantile", strategy: "Strategy", cv: "Cross-Validation",
  estimator: "Base Estimator", init: "Initialization", categorical_features: "Categorical Feature Handling", monotonic_cst: "Monotonic Constraints",
  interaction_cst: "Interaction Constraints", priors: "Probability Priors", metric_params: "Distance Metric Configuration",
  n_jobs: "Parallelism", verbose: "Verbosity", random_state: "Randomness and Reproducibility", warm_start: "Warm Start",
  copy_X: "Input Memory Handling", copy_X_train: "Training Data Retention", flatten_transform: "Output Shape", class_weight: "Class Weighting",
  fit_intercept: "Intercept Configuration", shuffle: "Data Order", n_iter_no_change: "Convergence and Stopping", max_skips: "Consensus Search Limit",
  is_data_valid: "Input Validation Callback", is_model_valid: "Model Validation Callback", stop_n_inliers: "Consensus Stopping",
  stop_score: "Score-Based Stopping", solver_options: "Solver Configuration", n_targets: "Target Shape",
}[name] || (/^(max_iter|n_iter|tol|early_stopping|validation_fraction)$/.test(name) ? "Convergence and Stopping" : "Configuration Option"));

function parameterConstraint(schema) {
  return [schema.type && `type ${schema.type}`, schema.minimum !== undefined && `minimum ${schema.minimum}${schema.exclusive_minimum ? " (exclusive)" : ""}`,
    schema.maximum !== undefined && `maximum ${schema.maximum}${schema.exclusive_maximum ? " (exclusive)" : ""}`, schema.nullable && "None allowed",
    schema.requires && `requires ${JSON.stringify(schema.requires)}`, schema.requires_any && `requires any of ${JSON.stringify(schema.requires_any)}`,
    schema.restriction_reason, schema.help, schema.description].filter(Boolean).join("; ");
}

function nativeReference(record) {
  const metadata = record.registry?.implementation_metadata || {};
  const sklearnVersion = metadata.installed_versions?.["scikit-learn"];
  const nativeClass = String(metadata.class || "").split(" (")[0].split(":")[0];
  if (metadata.library === "scikit-learn" && sklearnVersion && metadata.module && nativeClass) {
    const [major, minor] = sklearnVersion.split(".");
    return `https://scikit-learn.org/${major}.${minor}/modules/generated/${metadata.module}.${nativeClass}.html`;
  }
  return [...(record.articleContent?.references || []), ...(record.article?.references || [])].find((url) => /^https:\/\/(scikit-learn\.org|scikit-learn\.org\/)/.test(url)) ||
    [...(record.articleContent?.references || []), ...(record.article?.references || [])].find((url) => /^https:\/\//.test(url)) || "";
}

function registryOptionGroup(record, parameter, schema, nativeOnly = false) {
  const metadata = record.registry.implementation_metadata || {};
  const nativeParameter = parameter;
  const defaults = metadata.native_constructor_defaults || {};
  const nativeConstraints = metadata.native_parameter_constraints?.[nativeParameter] || [];
  const nativeNote = nativeParameterNotes[nativeParameter];
  const effective = record.registry.parameters?.[parameter] ?? record.registry.default_parameters?.[parameter];
  const schemaValues = [...(schema?.options || []), ...(schema?.restricted_options || []), ...(schema?.unsupported_options || []), ...(schema?.deprecated_options || [])];
  const values = schemaValues.length ? schemaValues : nativeOnly && nativeConstraints.length ? nativeConstraints : [schema ? `${schema.type || "value"}${schema.minimum !== undefined || schema.maximum !== undefined ? ` in [${schema.minimum ?? "−∞"}, ${schema.maximum ?? "∞"}]` : " accepted by the parameter schema"}` : "No installed validator domain was exposed; consult the linked version-specific API reference"];
  return Object.freeze({ id: `registry-option:${record.runtimeId}:${parameter}`, category: schemaOptionCategory(parameter), parameter, nativeParameter,
    principle: schema?.help || schema?.description || nativeNote?.[0] || `${parameter} configures ${schemaOptionCategory(parameter).toLowerCase()} for this estimator; its exact role follows the linked implementation API.`,
    compatibility: nativeOnly ? `${nativeConstraints.length ? `Installed scikit-learn validator accepts: ${nativeConstraints.join("; ")}. ` : "Installed validator constraints are unavailable. "}This native constructor parameter is not exposed by MLBench and cannot be configured here; estimator-level conditional restrictions remain those of the linked API.` : parameterConstraint(schema) || "The active discovery schema defines the accepted type and constraints.",
    library: metadata.library || "MLBench implementation", version: Object.values(metadata.installed_versions || {}).filter(Boolean).join(", ") || "Installed version not reported",
    nativeDefault: Object.hasOwn(defaults, nativeParameter) ? defaults[nativeParameter] : "Constructor default not present in discovery metadata",
    effectiveDefault: effective, schema: schema || null, nativeConstraints: Object.freeze(nativeConstraints),
    nativeConstraintStatus: metadata.native_constraints_status || "not reported", supportStatus: nativeOnly ? "unsupported" : "supported", nativeOnly,
    values: Object.freeze(values.map((value) => {
      const key = String(value);
      const unsupported = (schema?.unsupported_options || []).some((option) => String(option) === key);
      const deprecated = (schema?.deprecated_options || []).some((option) => String(option) === key);
      const restricted = (schema?.restricted_options || []).some((option) => String(option) === key);
      return Object.freeze({ value, supportStatus: nativeOnly || unsupported ? "unsupported" : deprecated ? "deprecated" : restricted ? "supported with restrictions" : "supported" });
    })), reference: nativeReference(record), references: [nativeReference(record)].filter(Boolean),
    cost: nativeOnly && nativeNote?.[1] || record.registry.cost_metadata?.explanation || record.registry.cost_metadata?.level || "Data- and configuration-dependent; see the linked estimator reference." });
}

/** Normalize runtime identities and educational article identities without name-based joins. */
export function buildKnowledgeCatalog(registry = [], sections = [], educationalEntries = [], runtimeArticles = {}, unimplementedReferences = [], optionGroups = [], optionMappings = {}) {
  const runtime = new Map();
  const sectionById = new Map(sections.map((section) => [section.id, section]));
  for (const item of registry) {
    if (!item?.id || item.compatibility_alias_of || item.status === "invalid" || item.implementation_status === "unimplemented") continue;
    const availability = item.availability || "unknown";
    runtime.set(item.id, {
      identity: `runtime:${item.id}`, kind: "runtime", runtimeId: item.id, name: item.variant_name || item.name || item.id,
      paradigm: item.paradigm || item.learning_paradigm || "other", task: item.category || item.task_type || "other",
      family: item.family_name || item.name || item.id, support: item.status === "deprecated" ? "deprecated" : ["restricted", "confirmation_required"].includes(availability) ? "restricted" : "supported",
      availability, availabilityReason: item.availability_reason || item.resource_warning || null,
      registry: item, article: null, variants: [], options: [], implementations: [item.implementation_metadata].filter(Boolean),
      sectionId: sectionIdFor(item.category || item.task_type || "other"), sectionTitle: sectionById.get(sectionIdFor(item.category || item.task_type))?.title || item.category || item.task_type || "Other",
      sectionLetter: sectionById.get(sectionIdFor(item.category || item.task_type))?.letter || "", familyContext: null,
      articleContent: runtimeArticles[item.id] || null,
    });
  }
  const educational = new Map();
  for (const section of sections) for (const family of section.groups || []) for (const entry of family.entries || []) {
    if (!algorithmKinds.has(entry.kind)) {
      const articleId = entry.article?.id || null;
      const stableId = articleId || `topic:${section.id}:${slug(family.name)}:${slug(entry.name)}`;
      if (!educational.has(stableId)) educational.set(stableId, {
        identity: articleId ? `education:${stableId}` : stableId, kind: articleId ? "educational" : "topic", educationalId: stableId, runtimeId: null, name: entry.name,
        paradigm: ["classification", "regression"].includes(section.id) ? "supervised" : section.id,
        task: section.id, family: family.name, scientificFamily: family.name,
        support: entry.support_status || "not_applicable", article: entry, sourceEntry: entry, sourceSection: section,
        variants: [], options: [], implementations: [entry.implementation].filter(Boolean),
        sourceEntry: entry, sourceSection: section,
        sectionId: section.id, sectionTitle: section.title, sectionLetter: section.letter, familyContext: family,
      });
      continue;
    }
    const ids = [...new Set([...(entry.runtime_id ? [entry.runtime_id] : []), ...(entry.runtime_ids || [])])];
    for (const runtimeId of ids) {
      const record = runtime.get(runtimeId);
      if (record) {
        record.article = entry;
        record.sourceEntry = entry;
        record.sourceSection = section;
        record.family = family.name;
        record.scientificFamily = family.name;
        record.sectionId = section.id;
        record.sectionTitle = section.title;
        record.sectionLetter = section.letter;
        record.familyContext = family;
        record.variants = [entry.variants].filter(Boolean);
        record.implementations = [entry.implementation, ...record.implementations].filter(Boolean);
      }
    }
    if (!ids.length) {
      const stableId = entry.article?.id || `${section.id}:${slug(family.name)}:${slug(entry.name)}`;
      if (!educational.has(stableId)) educational.set(stableId, {
        identity: `education:${stableId}`, kind: "educational", educationalId: stableId, runtimeId: null,
        name: entry.name, paradigm: ["classification", "regression"].includes(section.id) ? "supervised" : section.id,
        task: section.id, family: family.name, scientificFamily: family.name,
        support: entry.support_status || "unsupported", article: entry, variants: [entry.variants].filter(Boolean),
        options: entry.article?.options || [], implementations: [entry.implementation].filter(Boolean),
        sourceEntry: entry, sourceSection: section,
        sectionId: section.id, sectionTitle: section.title, sectionLetter: section.letter, familyContext: family,
      });
    }
  }
  for (const entry of educationalEntries) {
    const paradigmTask = { semi_supervised: "semi", self_supervised: "self", reinforcement: "reinforcement" }[entry.category];
    if (paradigmTask) {
      const exactIdentity = [...educational.values()].filter((record) => record.task === paradigmTask && record.name === entry.name);
      if (exactIdentity.length === 1) {
        exactIdentity[0].crossReferences = [...(exactIdentity[0].crossReferences || []), entry];
        continue;
      }
    }
    if (entry.canonical_article_id) {
      const canonical = [...educational.values()].find((record) => record.educationalId === entry.canonical_article_id);
      if (canonical) {
        canonical.crossReferences = [...(canonical.crossReferences || []), entry];
        continue;
      }
    }
    if (entry.registry_id && runtime.has(entry.registry_id)) {
      const record = runtime.get(entry.registry_id);
      record.crossReferences = [...(record.crossReferences || []), entry];
      continue;
    }
    const section = sectionById.get(sectionIdFor(entry.category));
    const family = section?.groups.find((item) => item.name === entry.family_name) || {
      name: entry.family_name, purpose: entry.explanation, math: "See the educational article.", process: "See the educational article.",
      assumptions: "See the educational article.", complexity: "See the educational article.", strengths: entry.explanation,
      limits: entry.reason, inputs: "See the educational article.", example: "See the educational article.", related: "", references: entry.references || [], entries: [],
    };
    const stableId = `knowledge:${entry.category}:${slug(entry.family_name)}:${slug(entry.name)}`;
    if (!educational.has(stableId)) educational.set(stableId, {
      identity: stableId, kind: entry.kind === "option" ? "option" : "educational", educationalId: stableId,
      runtimeId: null, name: entry.name, paradigm: entry.paradigm, task: entry.category, family: entry.family_name,
      scientificFamily: entry.family_name, support: entry.support_status, article: entry, sourceEntry: entry,
      variants: [], options: [], implementations: [entry.implementation].filter(Boolean),
      sectionId: section?.id || entry.category, sectionTitle: section?.title || entry.category,
      sectionLetter: section?.letter || "", familyContext: family, sourceSection: section,
    });
  }
  for (const item of unimplementedReferences) {
    const stableId = `legacy-reference:${slug(item.area)}:${slug(item.title)}`;
    if (educational.has(stableId)) continue;
    const sectionId = /reinforcement|ppo|sac|dqn/i.test(`${item.area} ${item.title}`) ? "reinforcement"
      : /deep neural/i.test(item.area) ? "deep" : /boosted|sklearn/i.test(`${item.area} ${item.title}`) ? "specialized" : "specialized";
    const section = sectionById.get(sectionId);
    const family = { name: item.area, purpose: item.status, math: "See linked implementations.", process: item.status,
      assumptions: item.status, complexity: "Implementation-specific.", strengths: item.status, limits: item.status,
      inputs: "Implementation-specific.", example: item.title, related: "", references: item.links, entries: [] };
    const sourceEntry = { name: item.title, kind: "method", description: item.status, aliases: [], runtime_id: null,
      runtime_ids: [], implementation: item.area, library_availability: "Educational reference only.", variants: "See references.",
      objective: "Not an executable MLBench algorithm.", cost: "Implementation-specific.", support_status: "unsupported", references: item.links };
    educational.set(stableId, { identity: stableId, kind: "topic", educationalId: stableId, runtimeId: null,
      name: item.title, paradigm: "other", task: sectionId, family: item.area, scientificFamily: item.area,
      support: "unsupported", article: sourceEntry, sourceEntry, sourceSection: section, variants: [], options: [],
      implementations: [item.area], sectionId, sectionTitle: section?.title || "Advanced Methods", sectionLetter: section?.letter || "",
      familyContext: family });
  }
  for (const record of runtime.values()) {
    if (record.familyContext) continue;
    const section = sectionById.get(record.sectionId);
    if (!section) continue;
    const family = section.groups.find((item) => item.name === record.family) || {
      name: record.family, purpose: "Scientific family context is derived from the authoritative registry family metadata.",
      math: "See the independent algorithm article.", process: "See the algorithm-specific article.", assumptions: "See the algorithm-specific article.",
      complexity: "See the algorithm-specific article.", strengths: "See the algorithm-specific article.", limits: "See the algorithm-specific article.",
      inputs: "See the live estimator contract.", example: "See the algorithm-specific article.", related: "", references: [], entries: [],
    };
    record.familyContext = family;
  }
  const optionGroupsById = new Map(optionGroups.map((group) => [group.id, group]));
  for (const record of runtime.values()) {
    const defaults = record.registry.implementation_metadata?.native_constructor_defaults || {};
    const explicit = (optionMappings[record.runtimeId] || []).map((groupId) => {
      const group = optionGroupsById.get(groupId);
      if (!group) return null;
      const schema = record.registry.parameter_schema?.[group.parameter] || null;
      const effective = record.registry.parameters?.[group.parameter] ?? record.registry.default_parameters?.[group.parameter];
      const nativeParameter = group.nativeParameter || group.parameter;
      const supportedValues = schema ? (schema.options || []).map(String) : [];
      return Object.freeze({ ...group, schema, nativeDefault: Object.hasOwn(defaults, nativeParameter) ? defaults[nativeParameter] : group.nativeDefault,
        effectiveDefault: effective, supportStatus: schema ? "supported" : "unsupported",
        values: Object.freeze(group.values.map((value) => Object.freeze({ value,
          supportStatus: schema && (!supportedValues.length || supportedValues.includes(String(value))) ? "supported" : "unsupported" }))) });
    }).filter(Boolean);
    const explicitParameters = new Set(explicit.flatMap((group) => [group.parameter, group.nativeParameter || group.parameter]));
    const schemaGroups = Object.entries(record.registry.parameter_schema || {}).filter(([parameter]) => !explicitParameters.has(parameter))
      .map(([parameter, schema]) => registryOptionGroup(record, parameter, schema));
    const nativeOnlyGroups = Object.keys(defaults).filter((parameter) => !explicitParameters.has(parameter) && !Object.hasOwn(record.registry.parameter_schema || {}, parameter))
      .map((parameter) => registryOptionGroup(record, parameter, null, true));
    record.optionGroups = Object.freeze([...explicit, ...schemaGroups, ...nativeOnlyGroups]);
  }
  return Object.freeze([...runtime.values(), ...educational.values()].map((record) => Object.freeze(record)));
}

export function knowledgeCatalogCounts(catalog, registeredCount) {
  const runtime = catalog.filter((item) => item.kind === "runtime");
  const educational = catalog.filter((item) => item.kind === "educational");
  return Object.freeze({ registered: registeredCount, selectable: runtime.filter((item) => item.availability !== "unavailable").length,
    registeredRuntime: runtime.length, scientificIdentities: catalog.length,
    educationalOnly: educational.length, independentArticles: new Set([...runtime, ...educational].map((item) => item.identity)).size });
}

const taxonomySectionPlacement = Object.freeze({
  classification: ["Machine Learning", "Supervised Learning", "Classification"],
  regression: ["Machine Learning", "Supervised Learning", "Regression"],
  clustering: ["Machine Learning", "Unsupervised Learning", "Clustering"],
  representation: ["Machine Learning", "Unsupervised Learning", "Dimensionality Reduction and Representation Learning"],
  anomaly: ["Machine Learning", "Unsupervised Learning", "Unsupervised Anomaly Detection"],
  semi: ["Machine Learning", "Semi-Supervised Learning", "Semi-Supervised Learning"],
  self: ["Machine Learning", "Self-Supervised Learning", "Self-Supervised Learning"],
  reinforcement: ["Machine Learning", "Reinforcement Learning", "Reinforcement Learning"],
  deep: ["Deep Learning and Neural Networks", "", "Neural Networks"],
  generative: ["Generative AI", "", "Generative Models"],
  "time-series": ["Specialized Applications", "", "Time Series and Forecasting"],
  paradigms: ["Machine Learning", "", "Additional Learning Paradigms"],
  specialized: ["Specialized Applications", "", "Application Methods"],
  foundations: ["Mathematical and Statistical Foundations", "", "Foundations"],
  "data-prep": ["ML Engineering and Methodology", "", "Data Preparation and Feature Engineering"],
  evaluation: ["ML Engineering and Methodology", "", "Evaluation and Experimental Methodology"],
  optimization: ["ML Engineering and Methodology", "", "Optimization and AutoML"],
  responsible: ["ML Engineering and Methodology", "", "Explainability and Responsible AI"],
  "ml-systems": ["ML Engineering and Methodology", "", "MLOps and ML Systems"],
});

const taxonomyChildOrder = Object.freeze({
  "Machine Learning Knowledge Center": ["Machine Learning", "Deep Learning and Neural Networks", "Generative AI", "Classical AI and Search",
    "Mathematical and Statistical Foundations", "Learning Strategies", "Specialized Applications", "ML Engineering and Methodology"],
  "Machine Learning": ["Supervised Learning", "Unsupervised Learning", "Semi-Supervised Learning", "Self-Supervised Learning", "Reinforcement Learning", "Additional Learning Paradigms"],
  "Supervised Learning": ["Classification", "Regression"],
  "Unsupervised Learning": ["Clustering", "Dimensionality Reduction and Representation Learning", "Unsupervised Anomaly Detection", "Association Rule Learning"],
  "Deep Learning and Neural Networks": ["Neural Networks", "Deep Generative Models", "Neural Time-Series Forecasting"],
});

export function compareKnowledgeTaxonomyChildren(parentName, leftName, rightName) {
  const order = taxonomyChildOrder[parentName];
  if (order) {
    const leftIndex = order.indexOf(leftName), rightIndex = order.indexOf(rightName);
    if (leftIndex !== -1 || rightIndex !== -1) return (leftIndex === -1 ? order.length : leftIndex) - (rightIndex === -1 ? order.length : rightIndex) || leftName.localeCompare(rightName);
  }
  return leftName.localeCompare(rightName);
}

const taxonomySlug = (value) => slug(value);
const associationRuleMethodNames = new Set(["Association rule mining", "Apriori", "FP-Growth", "Eclat"]);

function primaryTaxonomyPlacement(record) {
  const isContrastiveRepresentation = record.registry?.category === "contrastive_learning" || record.sectionId === "self" && /contrastive/i.test(record.family || record.name);
  const isLearningStrategy = record.sourceEntry?.kind === "strategy" || record.article?.kind === "strategy";
  const placement = isContrastiveRepresentation
    ? ["Machine Learning", "Self-Supervised Learning", "Contrastive Representation Learning"]
    : isLearningStrategy ? ["Learning Strategies", "", "Learning Strategies"]
    : associationRuleMethodNames.has(record.name)
    ? ["Machine Learning", "Unsupervised Learning", "Association Rule Learning"]
    : record.sectionId === "foundations" && record.family === "Classical AI Search and Problem Solving"
    ? ["Classical AI and Search", "", "Classical AI Search and Problem Solving"]
      : taxonomySectionPlacement[record.sectionId] || ["Machine Learning", "", record.sectionTitle || record.task || "Other Methods"];
  const [domain, paradigm, defaultTask] = placement;
  const task = isContrastiveRepresentation ? "Contrastive Representation Learning"
    : isLearningStrategy ? "Learning Strategies"
    : associationRuleMethodNames.has(record.name) ? "Association Rule Learning"
    : ["classification", "regression"].includes(record.sectionId) ? defaultTask
    : ["clustering", "representation", "anomaly"].includes(record.sectionId) ? defaultTask
      : ["semi", "self", "reinforcement"].includes(record.sectionId) ? defaultTask
        : record.sectionId === "foundations" && record.family === "Classical AI Search and Problem Solving" ? "Classical AI Search and Problem Solving"
          : record.sectionId === "specialized" ? record.family : defaultTask;
  return { domain, paradigm, task, family: associationRuleMethodNames.has(record.name) ? "Association Rule Learning" : record.family };
}

/** Canonical DAG for the tree and graph views; articles stay stored once by record identity. */
export function buildKnowledgeTaxonomy(catalog, libraryEntries = []) {
  const nodes = new Map();
  const edges = new Map();
  const ensureNode = (id, name, type, details = {}) => {
    if (!nodes.has(id)) nodes.set(id, { id, name, type, recordIdentity: null, support: "not_applicable", ...details, parentIds: [], childIds: [] });
    return nodes.get(id);
  };
  const addEdge = (parentId, childId, relation = "contains") => {
    if (!parentId || !childId || parentId === childId) return;
    const key = `${parentId}\u0000${childId}\u0000${relation}`;
    if (edges.has(key)) return;
    const parent = nodes.get(parentId), child = nodes.get(childId);
    if (!parent || !child) return;
    // A leaf cannot already reach its proposed parent, so the common case is O(1).
    if (child.childIds.length) {
      const pending = [childId], visited = new Set();
      while (pending.length) {
        const current = pending.pop();
        if (current === parentId) return;
        if (visited.has(current)) continue;
        visited.add(current);
        pending.push(...(nodes.get(current)?.childIds || []));
      }
    }
    edges.set(key, { id: `edge:${taxonomySlug(parentId)}:${taxonomySlug(childId)}:${relation}`, source: parentId, target: childId, relation });
    if (!parent.childIds.includes(childId)) parent.childIds.push(childId);
    if (!child.parentIds.includes(parentId)) child.parentIds.push(parentId);
  };
  const rootId = "domain:machine-learning-knowledge-center";
  ensureNode(rootId, "Machine Learning Knowledge Center", "root");
  for (const record of catalog) {
    const path = primaryTaxonomyPlacement(record);
    const domainId = `domain:${taxonomySlug(path.domain)}`;
    const domain = ensureNode(domainId, path.domain, "domain");
    addEdge(rootId, domainId);
    let parentId = domainId;
    if (path.paradigm) {
      const paradigmId = `paradigm:${taxonomySlug(path.domain)}:${taxonomySlug(path.paradigm)}`;
      ensureNode(paradigmId, path.paradigm, "paradigm");
      addEdge(parentId, paradigmId);
      parentId = paradigmId;
    }
    const taskId = `task:${taxonomySlug(path.domain)}:${taxonomySlug(path.paradigm || "")}:${taxonomySlug(path.task)}`;
    ensureNode(taskId, path.task, "task");
    addEdge(parentId, taskId);
    const familyId = `family:${taxonomySlug(path.domain)}:${taxonomySlug(path.paradigm || "")}:${taxonomySlug(path.task)}:${taxonomySlug(path.family)}`;
    ensureNode(familyId, path.family, "family", { sectionId: record.sectionId, paradigm: path.paradigm, task: path.task });
    addEdge(taskId, familyId);
    const sourceArticle = record.sourceEntry?.article || record.article?.article || record.article;
    const recordId = `record:${record.identity}`;
    const sourceKind = record.sourceEntry?.kind || sourceArticle?.kind || "educational";
    ensureNode(recordId, record.name, record.kind === "runtime" ? "algorithm" : sourceKind === "family" ? "educational" : sourceKind, {
      recordIdentity: record.identity, support: record.support, availability: record.availability || "unknown",
      availabilityReason: record.availabilityReason || null, sectionId: record.sectionId, family: record.family, primaryParentId: familyId,
    });
    addEdge(familyId, recordId);
    const implementationMetadata = record.registry?.implementation_metadata || {};
    const implementationNames = new Set(implementationMetadata.library
      ? [`${implementationMetadata.library}${implementationMetadata.class ? ` · ${implementationMetadata.class}` : ""}`]
      : []);
    for (const implementationName of implementationNames) {
      const implementationId = `implementation:${recordId}:${taxonomySlug(implementationName)}`;
      ensureNode(implementationId, implementationName, "library-implementation", { recordIdentity: record.identity,
        library: implementationMetadata.library || null, version: Object.values(implementationMetadata.installed_versions || {}).filter(Boolean).join(", ") });
      addEdge(recordId, implementationId, "implemented-by");
    }
    const variantDefinitions = [...(Array.isArray(record.variantDefinitions) ? record.variantDefinitions : []),
      ...(Array.isArray(sourceArticle?.variants) ? sourceArticle.variants : [])]
      .filter((variant) => variant && typeof variant === "object" && (variant.id || variant.name));
    const variantIds = new Map();
    for (const variant of variantDefinitions) {
      const variantId = `variant:${recordId}:${taxonomySlug(variant.id || variant.name)}`;
      ensureNode(variantId, variant.name || variant.id, "algorithm-variant", { recordIdentity: record.identity,
        support: variant.supportStatus || variant.support_status || record.support });
      addEdge(recordId, variantId, "has-variant");
      variantIds.set(String(variant.id || variant.name), variantId);
      variantIds.set(String(variant.name || variant.id), variantId);
    }
    const crossClassifications = [...(record.secondaryClassifications || sourceArticle?.secondaryClassifications || [])];
    if (record.registry?.category === "contrastive_learning" || record.runtimeId === "linear_contrastive") {
      crossClassifications.push({ domain: "Machine Learning", paradigm: "Unsupervised Learning",
        task: "Dimensionality Reduction and Representation Learning", family: "Contrastive Representation Learning" });
    }
    for (const secondary of crossClassifications) {
      const secondaryDomainId = `domain:${taxonomySlug(secondary.domain)}`;
      ensureNode(secondaryDomainId, secondary.domain, "domain"); addEdge(rootId, secondaryDomainId);
      let secondaryParentId = secondaryDomainId;
      if (secondary.paradigm) {
        const secondaryParadigmId = `paradigm:${taxonomySlug(secondary.domain)}:${taxonomySlug(secondary.paradigm)}`;
        ensureNode(secondaryParadigmId, secondary.paradigm, "paradigm"); addEdge(secondaryParentId, secondaryParadigmId);
        secondaryParentId = secondaryParadigmId;
      }
      const secondaryTask = secondary.task || "Related scientific classification";
      const secondaryTaskId = `task:${taxonomySlug(secondary.domain)}:${taxonomySlug(secondary.paradigm || "")}:${taxonomySlug(secondaryTask)}`;
      ensureNode(secondaryTaskId, secondaryTask, "task"); addEdge(secondaryParentId, secondaryTaskId);
      const secondaryFamily = secondary.family || record.family;
      const secondaryFamilyId = `family:${taxonomySlug(secondary.domain)}:${taxonomySlug(secondary.paradigm || "")}:${taxonomySlug(secondaryTask)}:${taxonomySlug(secondaryFamily)}`;
      ensureNode(secondaryFamilyId, secondaryFamily, "family"); addEdge(secondaryTaskId, secondaryFamilyId);
      addEdge(secondaryFamilyId, recordId, "cross-classifies");
    }
    const articleOptions = record.sourceEntry?.article?.options || record.article?.article?.options || record.article?.options || [];
    const optionDefinitions = [...(record.options || []), ...articleOptions, ...(record.optionGroups || [])];
    for (const option of optionDefinitions) {
      const categoryName = option.category || option.name || "Scientific options";
      const isVariant = /variant/i.test(categoryName);
      const categoryId = `option-category:${recordId}:${taxonomySlug(categoryName)}`;
      ensureNode(categoryId, categoryName, isVariant ? "variant-category" : "option-category", { recordIdentity: record.identity, support: option.supportStatus || "not_applicable" });
      const variantParentId = variantIds.get(String(option.variantId || option.variant || "")) || recordId;
      addEdge(variantParentId, categoryId);
      const valueId = option.id ? `option:${option.id}` : `option:${record.identity}:${taxonomySlug(option.name || option.parameter)}`;
      ensureNode(valueId, option.name || option.parameter || option.nativeParameter || "Option", isVariant ? "algorithm-variant" : option.values ? "option" : "scientific-option", {
        recordIdentity: record.identity, support: option.supportStatus || option.support_status || "not_applicable",
      });
      addEdge(categoryId, valueId, isVariant ? "has-variant" : "offers");
      for (const value of option.values || []) {
        const configurationId = `configuration:${valueId}:${taxonomySlug(value.value ?? value)}`;
        ensureNode(configurationId, String(value.value ?? value), "configuration-value", { recordIdentity: record.identity, support: value.supportStatus || "not_applicable" });
        addEdge(valueId, configurationId, "accepts");
      }
    }
  }
  const libraryById = new Map(libraryEntries.map((library) => [library.id, library]));
  const relatedLibraryEntries = libraryEntries.filter((library) => library.parent_library_id || library.components?.length);
  if (relatedLibraryEntries.length) {
    const ecosystemId = "library-ecosystems";
    ensureNode(ecosystemId, "Library ecosystems", "library-ecosystem");
    addEdge(rootId, ecosystemId);
    const parentIds = new Set(relatedLibraryEntries.map((library) => library.parent_library_id).filter(Boolean));
    for (const parentId of parentIds) {
      const parent = libraryById.get(parentId);
      if (!parent) continue;
      const parentNodeId = `library-entry:${parent.id}`;
      ensureNode(parentNodeId, parent.name, "library-project", { libraryId:parent.id, identityType:parent.identity_type });
      addEdge(ecosystemId, parentNodeId, "contains-project");
      for (const child of relatedLibraryEntries.filter((entry) => entry.parent_library_id === parentId)) {
        const childNodeId = `library-entry:${child.id}`;
        ensureNode(childNodeId, child.name, "library-component", { libraryId:child.id, parentLibraryId:parentId, identityType:child.identity_type });
        addEdge(parentNodeId, childNodeId, "contains-component");
      }
    }
    for (const parent of libraryEntries.filter((library) => library.components?.some((component) => component.id))) {
      const parentNodeId = `library-entry:${parent.id}`;
      ensureNode(parentNodeId, parent.name, "library-project", { libraryId:parent.id, identityType:parent.identity_type });
      addEdge(ecosystemId, parentNodeId, "contains-project");
      for (const component of parent.components.filter((item) => item.id && !libraryById.has(item.id))) {
        const componentId = `library-entry:${component.id}`;
        ensureNode(componentId, component.name, "library-component", { libraryId:component.id, parentLibraryId:parent.id, identityType:"component" });
        addEdge(parentNodeId, componentId, "contains-component");
      }
    }
  }
  const recordByAlgorithmId = new Map(catalog.flatMap((record) => [record.runtimeId, record.educationalId, record.identity].filter(Boolean).map((key) => [key, record])));
  for (const library of libraryEntries) for (const implementation of library.implementation_mappings || []) {
    const record = recordByAlgorithmId.get(implementation.algorithmId) || catalog.find((candidate) => candidate.identity === implementation.canonicalIdentity);
    if (!record) continue;
    const recordId = `record:${record.identity}`;
    const implementationName = `${library.name} · ${implementation.className}`;
    const implementationId = `library-implementation:${library.id}:${taxonomySlug(implementation.className)}:${record.identity}`;
    ensureNode(implementationId, implementationName, "library-implementation", {
      recordIdentity: record.identity, library: library.name, libraryId: library.id,
      importPath: implementation.importPath || null, apiReference: implementation.api || null,
      equivalence: implementation.equivalence || null,
      support: implementation.executable ? "supported" : "educational_only",
      version: library.version || "Not verified in the current runtime.",
    });
    addEdge(recordId, implementationId, "implemented-by");
  }
  const edgeList = [...edges.values()].sort((a, b) => a.source.localeCompare(b.source) || a.target.localeCompare(b.target));
  for (const node of nodes.values()) {
    node.parentIds.sort(); node.childIds.sort((a, b) => compareKnowledgeTaxonomyChildren(node.name, nodes.get(a).name, nodes.get(b).name) || a.localeCompare(b));
    Object.freeze(node.parentIds); Object.freeze(node.childIds); Object.freeze(node);
  }
  return Object.freeze({ rootId, nodes: Object.freeze([...nodes.values()]), edges: Object.freeze(edgeList),
    recordCount: catalog.length, uniqueIdentities: new Set(catalog.map((item) => item.identity)).size,
    crossClassificationCount: edgeList.filter((edge) => edge.relation === "cross-classifies").length });
}

/** Return a bounded graph projection without mutating the canonical taxonomy. */
export function projectKnowledgeTaxonomy(taxonomy, { matchingIdentities = [], matchedNodeIds = [], expandedNodeIds = [], matchLimit = 40, childLimits = {}, hasSearch = false, maxVisibleNodes = 160, maxVisibleEdges = 480 } = {}) {
  const byId = new Map(taxonomy.nodes.map((node) => [node.id, node]));
  const visible = new Set([taxonomy.rootId]);
  const nodeLimit = Math.max(1, Math.min(160, Math.floor(Number(maxVisibleNodes) || 160)));
  const edgeLimit = Math.max(0, Math.min(480, Math.floor(Number(maxVisibleEdges) || 480)));
  const matches = [...new Set(matchingIdentities)].filter((identity) => byId.has(`record:${identity}`));
  const matchedLibraryNodes = [...new Set(matchedNodeIds)].filter((id) => ["library-project", "library-component"].includes(byId.get(id)?.type));
  const shown = hasSearch ? matches.slice(0, Math.max(0, matchLimit)) : [];
  const omitted = [];
  const includePath = (start) => {
    const pending = [start], visited = new Set(), path = [];
    while (pending.length) {
      const node = byId.get(pending.pop());
      if (!node || visited.has(node.id)) continue;
      visited.add(node.id); path.push(node.id);
      pending.push(...node.parentIds);
    }
    const newNodes = path.filter((id) => !visible.has(id));
    if (visible.size + newNodes.length > nodeLimit) { omitted.push(Object.freeze({ nodeId: start, count: 1 })); return; }
    for (const id of newNodes) visible.add(id);
  };
  if (hasSearch) {
    for (const identity of shown) includePath(`record:${identity}`);
    for (const nodeId of matchedNodeIds) includePath(nodeId);
  }
  const expand = (nodeId, recursive) => {
    const node = byId.get(nodeId);
    if (!node) return;
    const limit = Math.max(0, Number(childLimits[nodeId]) || 40);
    let omittedCount = Math.max(0, node.childIds.length - limit);
    for (let index = 0; index < Math.min(node.childIds.length, limit); index += 1) {
      const childId = node.childIds[index];
      if (!visible.has(childId) && visible.size >= nodeLimit) { omittedCount += Math.min(node.childIds.length, limit) - index; break; }
      visible.add(childId);
      if (recursive && expandedNodeIds.includes(childId)) expand(childId, true);
    }
    if (omittedCount) omitted.push(Object.freeze({ nodeId, count: omittedCount }));
  };
  if (hasSearch) {
    for (const nodeId of expandedNodeIds) if (visible.has(nodeId)) expand(nodeId, false);
  } else {
    const walk = (nodeId) => { if (!expandedNodeIds.includes(nodeId)) return; expand(nodeId, true); };
    walk(taxonomy.rootId);
  }
  const nodes = taxonomy.nodes.filter((node) => visible.has(node.id));
  const connectedEdges = taxonomy.edges.filter((edge) => visible.has(edge.source) && visible.has(edge.target));
  const edges = connectedEdges.slice(0, edgeLimit);
  const omittedEdgeCount = Math.max(0, connectedEdges.length - edges.length);
  const shownMatchCount = hasSearch
    ? matches.slice(0, Math.max(0, matchLimit)).filter((identity) => visible.has(`record:${identity}`)).length + matchedLibraryNodes.filter((id) => visible.has(id)).length
    : 0;
  return Object.freeze({ nodes: Object.freeze(nodes), edges: Object.freeze(edges), visibleIds: Object.freeze([...visible]),
    matchedLibraryNodes: Object.freeze(matchedLibraryNodes), matchCount: matches.length + matchedLibraryNodes.length,
    shownMatchCount, omitted: Object.freeze(omitted), omittedEdgeCount,
    capped: visible.size >= nodeLimit && omitted.length > 0 || omittedEdgeCount > 0 });
}

/** Deterministic layered SVG layout for the currently visible graph projection. */
export function layoutKnowledgeTaxonomyGraph(projection, rootId, { layerWidth = 245, rowHeight = 82 } = {}) {
  const byId = new Map(projection.nodes.map((node) => [node.id, node]));
  const outgoing = new Map();
  for (const edge of projection.edges) {
    if (!outgoing.has(edge.source)) outgoing.set(edge.source, []);
    outgoing.get(edge.source).push(edge.target);
  }
  const depth = new Map([[rootId, 0]]), pending = [rootId];
  for (let index = 0; index < pending.length; index += 1) {
    const id = pending[index], node = byId.get(id), level = depth.get(id);
    if (!node) continue;
    for (const childId of outgoing.get(id) || []) if (!depth.has(childId)) { depth.set(childId, level + 1); pending.push(childId); }
  }
  const layers = new Map();
  for (const node of projection.nodes) {
    const level = depth.get(node.id) ?? 0;
    if (!layers.has(level)) layers.set(level, []);
    layers.get(level).push(node);
  }
  const positions = [];
  for (const [level, layer] of layers) layer.sort((a, b) => {
    const parentA = byId.get(a.primaryParentId || a.parentIds?.[0])?.name || "";
    const parentB = byId.get(b.primaryParentId || b.parentIds?.[0])?.name || "";
    return parentA.localeCompare(parentB) || compareKnowledgeTaxonomyChildren(parentA, a.name, b.name) || a.id.localeCompare(b.id);
  })
    .forEach((node, index) => positions.push(Object.freeze({ id: node.id, x: 110 + level * layerWidth, y: 75 + index * rowHeight })));
  return Object.freeze({ positions: Object.freeze(positions), width: Math.max(400, ...positions.map((point) => point.x + 180)), height: Math.max(300, ...positions.map((point) => point.y + 50)) });
}

const greekSearchNames = Object.freeze({ "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "θ": "theta", "λ": "lambda", "μ": "mu", "ν": "nu", "π": "pi", "ρ": "rho", "σ": "sigma", "τ": "tau", "φ": "phi", "χ": "chi", "ω": "omega" });

function normalizedSearchText(value) {
  return String(value ?? "").normalize("NFKD").toLowerCase().replace(/ida\s*\*/g, "idastar").replace(/d\s*\*/g, "dstar").replace(/a\s*\*/g, "astar")
    .replace(/l[\s-]*bfgs/g, "lbfgs").replace(/c4\.5/g, "c45")
    .replace(/[αβγδεθλμνπρστφχω]/g, (symbol) => greekSearchNames[symbol] || " ").replace(/[\u0300-\u036f]/g, " ").replace(/[^a-z0-9]+/g, " ").trim().replace(/\s+/g, " ");
}

function searchTokens(value) {
  return new Set(normalizedSearchText(value).split(" ").filter(Boolean));
}

function addPostings(postings, identity, tokens) {
  for (const token of tokens) {
    if (!postings.has(token)) postings.set(token, new Set());
    postings.get(token).add(identity);
  }
}

function quickSearchParts(record) {
  const source = record.sourceEntry || record.article || {};
  const registry = record.registry || {};
  const metadata = registry.implementation_metadata || {};
  const variants = [record.variantDefinitions, record.variants, source.variants, source.article?.variants].flat(3).filter(Boolean)
    .flatMap((variant) => typeof variant === "object" ? [variant.id, variant.name, variant.aliases] : [variant]);
  const schemas = Object.entries(registry.parameter_schema || {}).flatMap(([name, schema]) => [name, schema.options, schema.restricted_options, schema.unsupported_options, schema.deprecated_options, schema.minimum, schema.maximum]);
  const options = (record.optionGroups || []).flatMap((group) => [group.name, group.category, group.parameter, group.nativeParameter, group.values?.map((item) => item.value)]);
  return {
    name: [record.name, registry.name, registry.variant_name].filter(Boolean).join(" "),
    aliases: [registry.aliases, source.aliases, source.legacyArticleNames, source.legacyArticleIds, record.crossReferences?.map((item) => item.name)].flat(2).filter(Boolean).join(" "),
    options: [variants, Array.isArray(record.options) ? record.options.map((item) => item.name) : [], Array.isArray(source.options) ? source.options.map((item) => item.name) : [], Array.isArray(source.article?.options) ? source.article.options.map((item) => item.name) : [], options, schemas].flat(5).filter(Boolean).join(" "),
    general: [record.runtimeId, record.support, record.availability, record.availabilityReason,
      registry.implementation_status, registry.optional_dependencies, record.sectionTitle, record.sectionLetter,
      record.implementations, source.kind, source.runtime_id, source.runtime_ids, source.implementation, source.library_availability,
      registry.id, registry.category, registry.task_type, registry.supported_tasks, registry.parameters, registry.default_parameters,
      metadata.library, metadata.module, metadata.class, metadata.installed_versions].flat(5).filter(Boolean).join(" "),
  };
}

function collectArticleSections(record) {
  const sections = [];
  const visited = new Set();
  const add = (label, value) => {
    if (value == null || typeof value === "boolean" || typeof value === "number") return;
    if (typeof value === "string") { if (value.trim()) sections.push({ label, text: value }); return; }
    if (Array.isArray(value)) { for (const item of value) add(label, item); return; }
    if (typeof value !== "object" || visited.has(value)) return;
    visited.add(value);
    for (const [key, item] of Object.entries(value)) {
      const section = key.replace(/([a-z])([A-Z])/g, "$1 $2").replaceAll("_", " ").replace(/^./, (letter) => letter.toUpperCase());
      add(section || label, item);
    }
  };
  add("Article", record.sourceEntry || record.article);
  if (record.article && record.article !== record.sourceEntry) add("Article", record.article);
  add("Scientific article", record.articleContent);
  if (record.registry?.parameter_schema) add("Configuration options", record.registry.parameter_schema);
  if (record.registry) add("Configuration defaults", { parameters: record.registry.parameters, defaultParameters: record.registry.default_parameters });
  add("Related methods", record.crossReferences);
  for (const group of record.optionGroups || []) add(group.category || "Scientific options", {
    principle: group.principle, compatibility: group.compatibility, values: group.values, reference: group.reference,
  });
  return sections;
}

function matchingPostings(postings, terms, additionalPostings = null) {
  let matches = null;
  for (const term of terms) {
    const termMatches = new Set();
    for (const source of [postings, additionalPostings]) for (const [token, identities] of source || []) if (token.startsWith(term)) for (const identity of identities) termMatches.add(identity);
    if (!termMatches.size) return new Set();
    matches = matches === null ? termMatches : new Set([...matches].filter((identity) => termMatches.has(identity)));
    if (!matches.size) return matches;
  }
  return matches || new Set();
}

const fullTextIndexCache = new WeakMap();
const catalogLibraryRecords = new WeakMap();

/** Build a full-text index on demand; concurrent callers share one build per immutable catalog. */
export function buildKnowledgeFullTextIndex(catalog, { onProgress = null, chunkSize = 32, yieldTask = () => new Promise((resolve) => setTimeout(resolve, 0)) } = {}) {
  const cached = fullTextIndexCache.get(catalog);
  if (cached) return cached;
  chunkSize = Math.max(1, Math.floor(Number(chunkSize) || 32));
  const pending = (async () => {
    const postings = new Map();
    const documents = new Map();
    const libraryData = catalogLibraryRecords.get(catalog) || { byIdentity: new Map(), entries: [] };
    const linkedLibraries = libraryData.byIdentity;
    const libraryPostings = new Map();
    const libraryDocuments = new Map();
    for (const library of libraryData.entries) {
      const identity = `library:${library.id}`;
      const text = [library.name, ...(library.aliases || []), library.parent_library_name, library.purpose, library.domains, library.category,
        library.distribution, library.import_namespace, library.representative, library.license, library.version,
        library.maintenance, library.requirements, library.documentation, library.api_reference, library.source,
        ...(library.components || []).flatMap((component) => Object.values(component))].filter(Boolean).join(" ");
      addPostings(libraryPostings, identity, searchTokens(text));
      libraryDocuments.set(identity, text);
    }
    for (let start = 0; start < catalog.length; start += chunkSize) {
      for (const record of catalog.slice(start, start + chunkSize)) {
        const sections = collectArticleSections(record);
        for (const library of linkedLibraries.get(record.identity) || []) sections.push({
          label: `Library ${library.name}`,
          text: [library.name, ...(library.aliases || []), library.parent_library_name, library.purpose, library.domains, library.representative,
            library.distribution, library.import_namespace, library.license, library.version, library.maintenance,
            library.documentation, library.api_reference, library.source,
            ...(library.components || []).flatMap((component) => Object.values(component))].filter(Boolean).join(" "),
        });
        const text = sections.map((section) => `${section.label}: ${section.text}`).join("\n");
        documents.set(record.identity, Object.freeze({ sections: Object.freeze(sections), text }));
        addPostings(postings, record.identity, searchTokens(text));
      }
      onProgress?.(Math.min(start + chunkSize, catalog.length), catalog.length);
      if (start + chunkSize < catalog.length) await yieldTask();
    }
    return Object.freeze({ postings, documents, libraryPostings, libraryDocuments, catalog });
  })();
  fullTextIndexCache.set(catalog, pending);
  return pending;
}

export function knowledgeSearchExcerpt(fullTextIndex, identity, query, maxLength = 220) {
  const document = fullTextIndex?.documents.get(identity);
  if (!document) return null;
  const terms = normalizedSearchText(query).split(" ").filter(Boolean);
  const sectionTokens = (section) => normalizedSearchText(section.text).split(" ");
  const found = document.sections.find((section) => terms.every((term) => sectionTokens(section).some((token) => token.startsWith(term)))) ||
    document.sections.find((section) => terms.some((term) => sectionTokens(section).some((token) => token.startsWith(term))));
  if (!found) return null;
  const normalized = found.text;
  const lower = normalized.toLowerCase();
  let position = -1;
  for (const term of terms) { const candidate = lower.indexOf(term); if (candidate >= 0 && (position < 0 || candidate < position)) position = candidate; }
  const start = Math.max(0, (position < 0 ? 0 : position) - Math.floor(maxLength / 3));
  const end = Math.min(normalized.length, start + maxLength);
  return Object.freeze({ section: found.label, text: `${start > 0 ? "…" : ""}${normalized.slice(start, end)}${end < normalized.length ? "…" : ""}` });
}

/** Build one local, immutable-per-catalog search index for both Knowledge Center views. */
export function buildKnowledgeSearchIndex(catalog, libraryEntries = []) {
  const index = new Map();
  const postings = new Map();
  const families = new Map();
  const domains = new Map();
  const metadata = new Map();
  const libraryPostings = new Map();
  const libraryTextByIdentity = new Map();
  const librariesByIdentity = new Map();
  const recordByAlgorithmId = new Map(catalog.flatMap((record) => [record.runtimeId, record.educationalId, record.identity].filter(Boolean).map((key) => [key, record])));
  for (const library of libraryEntries) for (const implementation of library.implementation_mappings || []) {
    const record = recordByAlgorithmId.get(implementation.algorithmId) || catalog.find((candidate) => candidate.identity === implementation.canonicalIdentity);
    if (!record) continue;
    const values = libraryTextByIdentity.get(record.identity) || [];
    values.push(library.name, ...(library.aliases || []), library.parent_library_name, library.identity_type, library.distribution, library.import_namespace,
      library.category, library.domains, library.purpose, library.representative, implementation.className,
      implementation.importPath, implementation.equivalence,
      ...(library.components || []).flatMap((component) => Object.values(component)));
    libraryTextByIdentity.set(record.identity, values);
    const linked = librariesByIdentity.get(record.identity) || [];
    if (!linked.includes(library)) linked.push(library);
    librariesByIdentity.set(record.identity, linked);
  }
  for (const library of libraryEntries) {
    const identity = `library:${library.id}`;
    const text = [library.name, ...(library.aliases || []), library.parent_library_name, library.identity_type, library.category, library.scientific_domains,
      library.distribution, library.import_namespace, library.representative,
      ...(library.components || []).flatMap((component) => Object.values(component))].filter(Boolean).flat(4).join(" ");
    addPostings(libraryPostings, identity, searchTokens(text));
  }
  for (const record of catalog) {
    const parts = quickSearchParts(record);
    const text = [...Object.values(parts), ...(libraryTextByIdentity.get(record.identity) || [])].join(" ");
    const tokens = searchTokens(text);
    index.set(record.identity, Object.freeze({ tokens }));
    addPostings(postings, record.identity, tokens);
    metadata.set(record.identity, Object.freeze({ name: normalizedSearchText(parts.name), aliases: normalizedSearchText(parts.aliases), options: normalizedSearchText(parts.options) }));
    const familyKey = `${record.sectionId || record.task}:${record.family}`;
    if (record.family && !families.has(familyKey)) families.set(familyKey, Object.freeze({
      name: normalizedSearchText(record.family), displayName: record.family, sectionId: record.sectionId,
      paradigm: record.paradigm, task: record.task,
    }));
    const domainKey = record.sectionId || `${record.paradigm}:${record.task}`;
    if (domainKey && !domains.has(domainKey)) domains.set(domainKey, Object.freeze({
      id: domainKey, title: normalizedSearchText([record.sectionTitle, record.sectionLetter,
        record.paradigm, record.task].filter(Boolean).join(" ")),
      sectionId: record.sectionId, paradigm: record.paradigm, task: record.task,
    }));
  }
  index.postings = postings;
  index.families = families;
  index.domains = domains;
  index.metadata = metadata;
  index.catalog = catalog;
  index.libraryTextByIdentity = libraryTextByIdentity;
  index.libraryPostings = libraryPostings;
  catalogLibraryRecords.set(catalog, { byIdentity: librariesByIdentity, entries: libraryEntries });
  return index;
}

/** Match phrases, partial names, and multiword queries against canonical identities. */
export function searchKnowledgeCatalog(index, query, fullTextIndex = null) {
  const phrase = normalizedSearchText(query);
  if (!phrase) return null;
  const terms = phrase.split(" ").filter(Boolean);
  const quickMatches = matchingPostings(index.postings, terms);
  const matches = fullTextIndex ? matchingPostings(index.postings, terms, fullTextIndex.postings) : quickMatches;
  const contentMatches = fullTextIndex ? matchingPostings(fullTextIndex.postings, terms) : new Set();
  const phraseNormalized = normalizedSearchText(query);
  const rank = new Map();
  for (const identity of matches) {
    const details = index.metadata?.get(identity) || {};
    const name = details.name || "";
    const aliases = details.aliases || "";
    const options = details.options || "";
    const score = name === phraseNormalized ? 0 : ` ${aliases} `.includes(` ${phraseNormalized} `) ? 1
      : name.startsWith(phraseNormalized) ? 2 : terms.some((term) => options.split(" ").some((token) => token.startsWith(term))) ? 3 : quickMatches.has(identity) ? 3 : 4;
    rank.set(identity, score);
  }
  const ordered = [...matches].sort((left, right) => rank.get(left) - rank.get(right) || left.localeCompare(right));
  const result = new Set(ordered);
  result.rank = rank;
  result.excerpts = new Map();
  const libraryMatches = matchingPostings(index.libraryPostings, terms, fullTextIndex?.libraryPostings || null);
  result.libraryMatches = new Set([...libraryMatches].map((identity) => identity.replace(/^library:/, "")));
  if (fullTextIndex) for (const identity of contentMatches) {
    const excerpt = knowledgeSearchExcerpt(fullTextIndex, identity, query);
    if (excerpt) result.excerpts.set(identity, excerpt);
  }
  const familyMatches = new Map();
  for (const [identity, family] of index.families || []) {
    const familyTerms = family.name.split(" ");
    if (terms.every((term) => familyTerms.some((token) => token.startsWith(term)))) familyMatches.set(identity, family);
  }
  result.familyMatches = familyMatches;
  const domainMatches = new Map();
  for (const [identity, domain] of index.domains || []) {
    const domainTerms = domain.title.split(" ");
    if (terms.every((term) => domainTerms.some((token) => token.startsWith(term)))) domainMatches.set(identity, domain);
  }
  result.domainMatches = domainMatches;
  return result;
}

/** Shared input binding; the page owns rendering and reapplies filters in its callback. */
export function bindKnowledgeSearch(input, render, debounceMs = 0) {
  let timer = null;
  const onInput = () => {
    if (timer !== null) clearTimeout(timer);
    if (debounceMs > 0) timer = setTimeout(() => { timer = null; render(input.value); }, debounceMs);
    else render(input.value);
  };
  input.addEventListener("input", onInput);
  const unbind = () => { if (timer !== null) clearTimeout(timer); timer = null; input.removeEventListener("input", onInput); };
  unbind.cancelPending = () => { if (timer !== null) clearTimeout(timer); timer = null; };
  return unbind;
}

export function bindKnowledgeViewTabs(tabs, panels, render) {
  const cleanups = [];
  for (const tab of tabs) {
    const onClick = () => {
      const selected = tab.dataset.knowledgeView;
      for (const candidate of tabs) candidate.setAttribute("aria-selected", String(candidate === tab));
      for (const [name, panel] of Object.entries(panels)) for (const element of Array.isArray(panel) ? panel : [panel]) element.hidden = name !== selected;
      render({ view: selected });
    };
    tab.addEventListener("click", onClick);
    cleanups.push(() => tab.removeEventListener("click", onClick));
  }
  return () => cleanups.forEach((cleanup) => cleanup());
}

/** Records that belong in the compact taxonomy alongside executable algorithms. */
export function catalogTaxonomyEntries(catalog) {
  const taxonomyKinds = /algorithm|family|method|variant|solver|optimizer|estimator|regression model|factorization/i;
  return catalog.filter((record) => record.kind === "educational" || record.kind === "option" ||
    (record.kind === "topic" && taxonomyKinds.test(record.sourceEntry?.kind || "")));
}

/** A–S view structure is derived only from canonical records, not source arrays. */
export function catalogEncyclopediaSections(catalog) {
  const sections = new Map();
  for (const record of catalog) {
    if (!record.sectionId || !record.familyContext) continue;
    if (!sections.has(record.sectionId)) sections.set(record.sectionId, {
      id: record.sectionId, title: record.sectionTitle, letter: record.sectionLetter,
      summary: record.sourceSection?.summary || "", groups: new Map(),
    });
    const section = sections.get(record.sectionId);
    if (!section.groups.has(record.family)) section.groups.set(record.family, { ...record.familyContext, entries: [] });
    const source = record.sourceEntry || record.article || {};
    const entry = record.kind === "runtime" ? {
      ...source,
      name: source.name || record.name,
      kind: "algorithm",
      runtime_id: record.runtimeId,
      support_status: record.support,
      availability_status: record.availability,
      availability_reason: record.availabilityReason,
      implementation: [record.registry?.implementation_metadata?.library, record.registry?.implementation_metadata?.class].filter(Boolean).join(" · ") || source.implementation || "Registry implementation",
      library_availability: record.availability === "available" ? "Available in the current runtime." : record.availability === "unavailable" ? `Implemented in MLBench; optional backend unavailable in the current runtime.${record.availabilityReason ? ` ${record.availabilityReason}` : ""}` : `Registry availability: ${record.availability}.`,
      native_parameters: record.registry?.parameter_schema || {},
      native_defaults: record.registry?.default_parameters || {},
      restrictions: record.registry?.restrictions || record.registry?.resource_limits || {},
    } : source;
    section.groups.get(record.family).entries.push(entry);
  }
  return [...sections.values()].map((section) => ({ ...section, groups: [...section.groups.values()] }));
}
