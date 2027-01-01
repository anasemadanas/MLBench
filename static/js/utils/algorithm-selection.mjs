function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (character) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  })[character]);
}

export function algorithmsForParadigm(algorithms, paradigm, category = null) {
  return algorithms.filter((algorithm) =>
    !algorithm.compatibility_alias_of &&
    (algorithm.paradigm || algorithm.learning_paradigm || "supervised") === paradigm &&
    (!category || (algorithm.category || algorithm.task || algorithm.task_type) === category)
  );
}

export function groupAlgorithmFamilies(algorithms, paradigm, category = null) {
  const families = new Map();
  for (const algorithm of algorithmsForParadigm(algorithms, paradigm, category)) {
    const familyId = algorithm.family_id || algorithm.id;
    const key = `${algorithm.paradigm || algorithm.learning_paradigm || "supervised"}:${algorithm.category || algorithm.task || algorithm.task_type}:${familyId}`;
    if (!families.has(key)) {
      families.set(key, {
        familyId,
        familyName: algorithm.family_name || algorithm.name,
        paradigm: algorithm.paradigm || algorithm.learning_paradigm || "supervised",
        category: algorithm.category || algorithm.task || algorithm.task_type,
        variants: [],
        variantIds: new Set(),
      });
    }
    const family = families.get(key);
    const variantId = algorithm.variant_id || algorithm.id;
    if (family.variantIds.has(variantId)) {
      throw new Error(`Duplicate variant '${variantId}' in family '${familyId}'.`);
    }
    family.variantIds.add(variantId);
    family.variants.push(algorithm);
  }
  return Array.from(families.values(), ({ variantIds, ...family }) => family);
}

function isSelectable(algorithm) {
  return algorithm.implementation_status !== "unimplemented" &&
    algorithm.availability !== "unavailable" &&
    algorithm.status !== "invalid";
}

const DIRECT_VARIANT_PARAMETERS = new Set([
  "solver", "kernel", "criterion", "splitter", "loss", "algorithm",
  "selection", "learning_rate", "activation", "optimizer", "voting", "strategy",
  "multi_class", "link", "covariance_estimator", "metric",
]);
const NON_SUPERVISED_VARIANT_PARAMETERS = new Set([
  ...DIRECT_VARIANT_PARAMETERS,
  "init", "linkage", "metric", "affinity", "assign_labels", "eigen_solver",
  "init_params", "weight_concentration_prior_type", "covariance_type", "cluster_selection_method", "method", "svd_solver", "beta_loss",
  "whiten", "fun", "whiten_solver", "cluster_method",
  "bisecting_strategy",
]);

const VARIANT_LABELS = {
  lbfgs: "LBFGS", sag: "SAG", saga: "SAGA", sgd: "SGD", rbf: "RBF",
  svd: "SVD", lsqr: "LSQR", poly: "Polynomial", brute: "Brute Force",
  "newton-cg": "Newton-CG", "newton-cd": "Newton-CD", "newton-cd-gram": "Newton-CD-Gram",
};

const CATEGORICAL_INPUT_WARNINGS = new Map([
  ["categorical_id3", "Categorical ID3 treats each distinct feature value as a category. Continuous or high-cardinality columns can create very wide trees and weak generalization. If appropriate, choose explicit fold-local discretization in preprocessing; MLBench will not change it automatically."],
  ["categorical_naive_bayes", "Custom Categorical Naive Bayes treats feature values as categories. Continuous or high-cardinality columns can create sparse category counts. If appropriate, choose explicit fold-local discretization in preprocessing; MLBench will not change it automatically."],
]);

function optionCostMetadata(algorithm, parameter, value) {
  return (algorithm.cost_metadata?.variant_options || []).find((item) =>
    item.parameter === parameter && JSON.stringify(item.value) === JSON.stringify(value)) || algorithm.cost_metadata || {};
}

function costIndicator(cost) {
  const level = cost.level === "intrinsic" ? "high" : cost.level === "configuration_dependent" ? "elevated" : "ordinary";
  const text = level === "high" ? "High cost" : "Cost varies";
  const title = cost.explanation || (level === "high" ? "High computational cost; workload confirmation and hard limits apply." : "Workload depends on estimator settings and data size.");
  return `<span class="cost-indicator ${level === "ordinary" ? "hidden" : ""}" data-cost-indicator="${level}" aria-label="${level === "high" ? "High" : "Elevated, configuration-dependent"} computational cost" title="${escapeHtml(title)}">${text}</span>`;
}

export function applyVariantWorkloadCosts(container, estimate, { warningFitUnits = 500, softFitLimit = 5000 } = {}) {
  const contributors = new Map((estimate?.contributors || []).map((item) => [String(item.id), Number(item.fitUnits)]));
  container?.querySelectorAll?.("[data-cost-item]").forEach((item) => {
    const base = item.dataset.baseCostLevel || "ordinary";
    const configurationId = item.dataset.costConfigurationId;
    const algorithmId = item.dataset.costAlgorithm;
    const units = (configurationId && contributors.has(configurationId) ? contributors.get(configurationId) : contributors.get(algorithmId));
    const level = base === "intrinsic" ? "high"
      : Number.isFinite(units) && units >= softFitLimit ? "high"
        : base === "configuration_dependent" || (Number.isFinite(units) && units >= warningFitUnits) ? "elevated"
          : "ordinary";
    item.classList?.toggle("cost-option--high", level === "high");
    item.classList?.toggle("cost-option--elevated", level === "elevated");
    item.dataset.costLevel = level;
    const indicator = item.querySelector?.("[data-cost-indicator]");
    if (indicator) {
      indicator.dataset.costIndicator = level;
      indicator.textContent = level === "high" ? "High cost" : "Cost varies";
      indicator.setAttribute?.("aria-label", `${level === "high" ? "High" : level === "elevated" ? "Elevated, configuration-dependent" : "Normal"} computational cost`);
      indicator.classList?.toggle("hidden", level === "ordinary");
      indicator.title = level === "high" ? "High estimated workload; explicit confirmation or server limits may apply."
        : level === "elevated" ? "Estimated workload depends on selected data and configuration."
          : "";
    }
  });
}

export function selectableParameterVariants(algorithm) {
  const parameters = { ...(algorithm?.default_parameters || {}), ...(algorithm?.parameters || {}) };
  const schemas = algorithm?.parameter_schema || {};
  const paradigm = algorithm?.paradigm || algorithm?.learning_paradigm || "supervised";
  const directParameters = paradigm === "supervised" ? DIRECT_VARIANT_PARAMETERS : NON_SUPERVISED_VARIANT_PARAMETERS;
  const axes = [...directParameters].filter((name) => schemas[name]?.options?.length > 1);
  return axes.flatMap((parameter, index) => {
    const schema = schemas[parameter];
    return schema.options
      .filter((value) => index === 0 || value !== parameters[parameter])
      .filter((value) => !(algorithm.id === "ridge_regression" && value === "lbfgs" && !parameters.positive))
      .map((value) => ({
        parameter,
        value,
        group: schema.label || parameter.replaceAll("_", " "),
        label: schema.option_labels?.[value] || VARIANT_LABELS[value] || String(value).replaceAll("_", " ").replace(/^./, (char) => char.toUpperCase()),
        nativeDefault: parameters[parameter],
      }));
  });
}

export function algorithmVariantKey(algorithmId, parameter, value) {
  return `${algorithmId}:${parameter}:${JSON.stringify(value)}`;
}

function sameParameterValues(left, right) {
  const normalize = (value) => {
    if (Array.isArray(value)) return value.map(normalize);
    if (value && typeof value === "object") return Object.fromEntries(
      Object.keys(value).sort().map((key) => [key, normalize(value[key])]),
    );
    return value;
  };
  return JSON.stringify(normalize(left)) === JSON.stringify(normalize(right));
}

export function removeCanonicalNativeDefaultInstances(selectedIds, instances, algorithms) {
  const selected = new Set(selectedIds || []);
  const byId = new Map((algorithms || []).map((algorithm) => [algorithm.id, algorithm]));
  return (instances || []).filter((instance) => {
    if (!instance.selection_variant_key || !selected.has(instance.algorithm_id)) return true;
    const algorithm = byId.get(instance.algorithm_id);
    if (!algorithm) return true;
    const defaults = { ...(algorithm.default_parameters || {}), ...(algorithm.parameters || {}) };
    const nativeDefaultVariant = selectableParameterVariants(algorithm).find((variant) =>
      variant.value === defaults[variant.parameter] &&
      algorithmVariantKey(algorithm.id, variant.parameter, variant.value) === instance.selection_variant_key);
    if (!nativeDefaultVariant) return true;
    const effectiveParameters = { ...defaults, ...(instance.parameters || {}) };
    return !sameParameterValues(effectiveParameters, defaults);
  });
}

export function createAlgorithmVariantInstance(algorithm, parameter, value, createId) {
  const variant = selectableParameterVariants(algorithm).find((item) => item.parameter === parameter && item.value === value);
  if (!variant) throw new Error(`Unsupported selectable variant '${parameter}'.`);
  const parameters = structuredClone({ ...(algorithm.default_parameters || {}), ...(algorithm.parameters || {}) });
  for (const [controller, allowed] of Object.entries(algorithm.parameter_schema?.[parameter]?.requires || {})) {
    if (!allowed.includes(parameters[controller])) parameters[controller] = allowed[0];
  }
  parameters[parameter] = value;
  return {
    instance_id: createId(), algorithm_id: algorithm.id,
    label: `${algorithm.name} — ${variant.label}`,
    parameters,
    selection_variant_key: algorithmVariantKey(algorithm.id, parameter, value),
  };
}

export function removeAlgorithmVariantInstance(instances, variantKey) {
  return (instances || []).filter((instance) => instance.selection_variant_key !== variantKey);
}

function parameterControls(algorithm, values, disabled) {
  const parameters = { ...(algorithm.default_parameters || {}), ...(algorithm.parameters || {}) };
  const schemas = algorithm.parameter_schema || {};
  const names = new Set([...Object.keys(parameters), ...Object.keys(schemas)]);
  const parameterRows = Array.from(names, (name) => {
    const defaultValue = Object.prototype.hasOwnProperty.call(parameters, name)
      ? parameters[name]
      : (Object.prototype.hasOwnProperty.call(schemas[name] || {}, "default") ? schemas[name].default : "");
    const hasSavedValue = values && Object.prototype.hasOwnProperty.call(values, name);
    const value = hasSavedValue
      ? values[name]
      : defaultValue;
    const schema = algorithm.parameter_schema?.[name] || {};
    const type = schema.type || (typeof defaultValue === "number" ? "number" :
      typeof defaultValue === "boolean" ? "checkbox" : "text");
    const inputType = type === "integer" || type === "number" ? "number"
      : type === "json" || type === "integer_or_auto" ? "text" : type;
    const label = schema.label || name.replaceAll("_", " ");
    const disabledAttribute = disabled ? "disabled" : "";
    const minimum = Number.isFinite(schema.minimum) ? `min="${schema.minimum}"` : "";
    const maximum = Number.isFinite(schema.maximum) ? `max="${schema.maximum}"` : "";
    const step = schema.type === "integer" ? 'step="1"' : 'step="any"';
    const numericAttributes = [minimum, maximum, step].filter(Boolean).join(" ");
    const contextHelp = schema.maximum === "training_samples"
      ? "Maximum is the training row count."
      : schema.maximum === "samples"
        ? "Maximum is the available row count."
        : schema.maximum === "features"
          ? "Maximum is the available feature count."
          : "";
    const helpText = [schema.help, contextHelp].filter(Boolean).join(" ");
    const help = helpText ? `<span class="text-[10px] text-slate-500">${escapeHtml(helpText)}</span>` : "";
    const requirements = {
      ...(schema.requires ? { all: schema.requires } : {}),
      ...(schema.requires_any ? { any: schema.requires_any } : {}),
    };
    const requires = Object.keys(requirements).length
      ? `data-requires="${escapeHtml(JSON.stringify(requirements))}"` : "";
    const defaultInputValue = type === "json"
      ? (defaultValue == null ? "" : JSON.stringify(defaultValue))
      : String(defaultValue ?? "");
    const currentInputValue = type === "json"
      ? (value == null ? "" : JSON.stringify(value))
      : String(value ?? "");
    const defaultAttribute = `data-default="${escapeHtml(defaultInputValue)}"`;
    if (type === "count_fraction") {
      const tagged = value && typeof value === "object" && value.__mlbench_numeric_mode__;
      const mode = tagged || (!hasSavedValue ? schema.default_mode :
        value === null ? "none" : typeof value === "string" ? "native" :
          Number.isInteger(value) ? "count" : "fraction") || "count";
      const numericValue = tagged ? value.value : value ?? "";
      const modes = ["count", "fraction", ...(schema.nullable ? ["none"] : []), ...(schema.native_options?.length ? ["native"] : [])];
      const nativeValue = mode === "native" ? (tagged ? value.value : value) : (schema.native_options?.[0] ?? "");
      const nativeOptions = (schema.native_options || []).map((option) =>
        `<option value="${escapeHtml(option)}" ${String(nativeValue) === String(option) ? "selected" : ""}>${escapeHtml(option)}</option>`
      ).join("");
      const numberInput = `<input type="number" data-parameter="${escapeHtml(name)}" data-parameter-type="count_fraction" ${defaultAttribute} data-default-mode="${escapeHtml(schema.default_mode || "count")}" value="${escapeHtml(numericValue)}" min="0" max="${escapeHtml(schema.fraction_maximum ?? 1)}" step="any" ${disabledAttribute} class="w-20 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-white">`;
      return { section: schema.section || "Advanced", markup: `<label data-parameter-control ${requires} class="inline-flex items-center gap-2 text-xs text-slate-400">${escapeHtml(label)}<select data-parameter-mode data-default-mode="${escapeHtml(schema.default_mode || "count")}" ${disabledAttribute} class="max-w-20 rounded-lg border border-slate-700 bg-slate-950 px-1 py-1 text-xs text-white">${modes.map((item) => `<option value="${item}" ${mode === item ? "selected" : ""}>${item === "none" ? "Default / None" : item[0].toUpperCase() + item.slice(1)}</option>`).join("")}</select>${numberInput}${schema.native_options?.length ? `<select data-parameter-native data-default-native="${escapeHtml(schema.default_mode === "native" ? (tagged ? value.value : defaultValue) : "")}" ${disabledAttribute} class="max-w-20 rounded-lg border border-slate-700 bg-slate-950 px-1 py-1 text-xs text-white">${nativeOptions}</select>` : ""}${help}</label>` };
    }
    const control = type === "choice_list"
      ? `<select multiple data-parameter="${escapeHtml(name)}" data-parameter-type="choice_list" data-default="${escapeHtml(JSON.stringify(defaultValue))}" ${disabledAttribute} class="min-w-28 max-w-40 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-white">${schema.options.map((option) =>
        `<option value="${escapeHtml(option)}" ${Array.isArray(value) && value.includes(option) ? "selected" : ""}>${escapeHtml(schema.option_labels?.[option] || option)}</option>`
      ).join("")}</select>`
      : Array.isArray(schema.options)
      ? `<select data-parameter="${escapeHtml(name)}" ${defaultAttribute} ${disabledAttribute} class="max-w-32 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-white">${schema.options.map((option) =>
        `<option value="${escapeHtml(option)}" ${String(value) === String(option) ? "selected" : ""}>${escapeHtml(option)}</option>`
      ).join("")}</select>`
      : type === "checkbox"
      ? `<input type="checkbox" data-parameter="${escapeHtml(name)}" ${defaultAttribute} ${value ? "checked" : ""} ${disabledAttribute} class="accent-sky-500">`
      : `<input type="${inputType}" data-parameter="${escapeHtml(name)}" data-parameter-type="${escapeHtml(type)}" ${defaultAttribute} value="${escapeHtml(currentInputValue)}" ${type === "json" ? 'placeholder="JSON array, object, scalar, or null"' : type === "integer_or_auto" ? 'placeholder="auto or positive integer" inputmode="numeric"' : ""} ${disabledAttribute} ${type === "number" || type === "integer" ? numericAttributes : ""} class="w-24 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-white">`;
    return { section: schema.section || "Advanced", markup: `<label data-parameter-control ${requires} class="inline-flex items-center gap-2 text-xs text-slate-400">${escapeHtml(label)}${control}${help}</label>` };
  });
  const grouped = new Map([["Basic", []], ["Advanced", []], ["Solver-specific", []]]);
  for (const item of parameterRows) grouped.get(grouped.has(item.section) ? item.section : "Advanced").push(item.markup);
  return Array.from(grouped, ([section, controls]) => {
    if (!controls.length) return "";
    const body = `<div class="flex flex-wrap items-center gap-x-3 gap-y-2">${controls.join("")}</div>`;
    return section === "Basic"
      ? `<section data-parameter-section="Basic"><h4 class="mb-1 text-[10px] font-semibold uppercase tracking-wide text-slate-500">Basic</h4>${body}</section>`
      : `<details data-parameter-section="${escapeHtml(section)}" class="mt-2"><summary class="cursor-pointer text-[10px] font-semibold uppercase tracking-wide text-slate-500">${escapeHtml(section)}</summary>${body}</details>`;
  }).join("");
}

export function parseParameterRequirements(serialized) {
  let parsed;
  try { parsed = JSON.parse(serialized || "{}"); }
  catch (error) { throw new TypeError(`Invalid parameter requirement JSON: ${error.message}`); }
  const isRecord = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
  if (!isRecord(parsed)) throw new TypeError("Parameter requirements must be an object.");

  const grouped = Object.hasOwn(parsed, "all") || Object.hasOwn(parsed, "any");
  const all = grouped ? (Object.hasOwn(parsed, "all") ? parsed.all : {}) : parsed;
  const any = grouped && Object.hasOwn(parsed, "any") ? parsed.any : {};
  for (const [name, conditions] of [["all", all], ["any", any]]) {
    if (!isRecord(conditions)) throw new TypeError(`Parameter requirement '${name}' must be an object when present.`);
    for (const [controller, allowed] of Object.entries(conditions)) {
      if (!controller.trim() || !Array.isArray(allowed) || !allowed.length) {
        throw new TypeError(`Parameter requirement '${name}.${controller}' must contain a non-empty list of allowed values.`);
      }
    }
  }
  return { all, any };
}

function implementationDetails(algorithm) {
  const details = algorithm.implementation_metadata;
  if (!details) return "";
  const kind = details.implementation === "custom" ? "Custom implementation" : "Native implementation";
  return `<p data-implementation-details class="mt-2 break-all border-t border-slate-800 pt-2 text-[10px] leading-relaxed text-slate-500">${escapeHtml(kind)} · ${escapeHtml(details.library)} · ${escapeHtml(details.module)}.${escapeHtml(details.class)}</p>`;
}

function parameterEditor(algorithm, values, selectable) {
  const controls = parameterControls(algorithm, values, !selectable);
  const details = implementationDetails(algorithm);
  if (!controls && !details) return "";
  return `
    <button type="button" data-config-toggle aria-expanded="false" aria-label="Configure ${escapeHtml(algorithm.name || algorithm.variant_name)}"
      class="shrink-0 rounded-lg border border-slate-700 px-2 py-1 text-xs text-slate-400 hover:border-sky-500/50 hover:text-sky-300">Configure</button>
    <div data-config-panel class="absolute right-0 top-full z-40 hidden w-64 max-w-[80vw] rounded-lg border border-slate-800 bg-slate-950 p-2 shadow-xl">
      ${controls ? `<div class="space-y-2">${controls}</div>` : ""}
      ${details}
      <a data-knowledge-link href="/knowledge-center.html#algorithm/${encodeURIComponent(algorithm.id)}" class="mt-2 inline-block text-[10px] text-sky-400 hover:underline">Learn more</a>
      ${controls ? `<button type="button" data-parameter-reset class="mt-2 rounded border border-slate-700 px-2 py-1 text-[10px] text-slate-400">Reset defaults</button>` : ""}
    </div>
  `;
}

function variantEditorAlgorithm(algorithm, option) {
  const parameters = { ...algorithm.parameters };
  for (const [controller, allowed] of Object.entries(algorithm.parameter_schema?.[option.parameter]?.requires || {})) {
    if (!allowed.includes(parameters[controller])) parameters[controller] = allowed[0];
  }
  parameters[option.parameter] = option.value;
  return {
    ...algorithm,
    name: `${algorithm.name} — ${option.label}`,
    parameters,
    parameter_schema: {
      ...algorithm.parameter_schema,
      [option.parameter]: { ...algorithm.parameter_schema[option.parameter], options: [option.value] },
    },
  };
}

function variantCompatibilityNotice(algorithm, option) {
  const requirements = algorithm.parameter_schema?.[option.parameter]?.requires || {};
  const defaults = { ...(algorithm.default_parameters || {}), ...(algorithm.parameters || {}) };
  const adjustments = Object.entries(requirements).flatMap(([parameter, allowed]) => {
    if (allowed.includes(defaults[parameter])) return [];
    const schema = algorithm.parameter_schema?.[parameter] || {};
    const value = allowed[0];
    const label = schema.option_labels?.[value] || VARIANT_LABELS[value] || String(value).replaceAll("_", " ");
    return [`${schema.label || parameter.replaceAll("_", " ")} = ${label}`];
  });
  return adjustments.length ? `Compatibility setting applied automatically: ${adjustments.join(", ")}.` : "";
}

const duplicateButton = (attributes) => `<button type="button" data-duplicate-configuration ${attributes}
  class="rounded border border-slate-700 px-2 py-1 text-xs text-slate-300">Duplicate</button>`;
const configurationAction = (name, instanceId) => {
  const label = name === "rename" ? "Rename configuration" : "Delete configuration";
  return `<button type="button" data-${name}-configuration="${escapeHtml(instanceId)}" class="rounded border border-slate-700 px-2 py-1 text-[10px] text-slate-300" aria-label="${label}" title="${label}">${name === "rename" ? "Rename" : "Delete"}</button>`;
};

const familyDropdownStates = new WeakMap();
const familyDropdownListeners = new WeakSet();

export function createFamilyDropdownState() {
  let activeFamilyId = null;
  return Object.freeze({
    current: () => activeFamilyId,
    toggle: (familyId) => {
      activeFamilyId = activeFamilyId === familyId ? null : familyId;
      return activeFamilyId;
    },
    close: () => { activeFamilyId = null; },
    retain: (familyIds) => {
      if (!familyIds.includes(activeFamilyId)) activeFamilyId = null;
      return activeFamilyId;
    },
  });
}

function familyDropdownState(container) {
  if (!familyDropdownStates.has(container)) familyDropdownStates.set(container, createFamilyDropdownState());
  const state = familyDropdownStates.get(container);
  const documentRef = container.ownerDocument || globalThis.document;
  if (documentRef?.addEventListener && !familyDropdownListeners.has(container)) {
    documentRef.addEventListener("click", (event) => {
      if (container.contains?.(event.target)) return;
      closeFamilyDropdown(container, state);
    });
    documentRef.addEventListener("keydown", (event) => {
      if (event.key !== "Escape" || !state.current()) return;
      const active = state.current();
      closeFamilyDropdown(container, state);
      Array.from(container.querySelectorAll?.("[data-family-card]") || [])
        .find((card) => card.dataset.familyCard === active)?.querySelector("[data-variant-toggle]")?.focus();
      event.preventDefault();
    });
    familyDropdownListeners.add(container);
  }
  return state;
}

function closeFamilyDropdown(container, state) {
  state.close();
  container.querySelectorAll?.("[data-variant-menu]").forEach((menu) => menu.classList.add("hidden"));
  container.querySelectorAll?.("[data-variant-toggle]").forEach((toggle) => toggle.setAttribute("aria-expanded", "false"));
}

export function toggleFamilyDropdown(container, state, familyId) {
  const openingFamilyId = state.toggle(familyId);
  container.querySelectorAll?.("[data-variant-menu]").forEach((menu) => menu.classList.add("hidden"));
  container.querySelectorAll?.("[data-variant-toggle]").forEach((button) => button.setAttribute("aria-expanded", "false"));
  if (openingFamilyId) {
    const selectedCard = Array.from(container.querySelectorAll?.("[data-family-card]") || [])
      .find((item) => item.dataset.familyCard === openingFamilyId);
    selectedCard?.querySelector("[data-variant-menu]")?.classList.remove("hidden");
    selectedCard?.querySelector("[data-variant-toggle]")?.setAttribute("aria-expanded", "true");
  }
  return openingFamilyId;
}

export function renderAlgorithmFamilies(container, algorithms, {
  paradigm,
  category = null,
  selected = [],
  parameterValues = {},
  instances = [],
  allowDuplication = false,
  showParameters = true,
} = {}) {
  const dropdownState = familyDropdownState(container);
  const activeElement = container.ownerDocument?.activeElement;
  const focus = activeElement && container.contains?.(activeElement) ? {
    family: activeElement.closest?.("[data-family-card]")?.dataset.familyCard,
    attribute: ["data-algorithm-selection", "data-selection-variant", "data-variant-toggle", "data-config-toggle", "data-duplicate-configuration", "data-rename-configuration", "data-delete-configuration"].find((name) => activeElement.hasAttribute?.(name)),
    value: activeElement.value || activeElement.dataset.variantKey || activeElement.dataset.duplicateConfiguration || activeElement.dataset.renameConfiguration || activeElement.dataset.deleteConfiguration || "",
  } : null;
  const modesFor = (algorithm) => selectableParameterVariants(algorithm);
  const families = groupAlgorithmFamilies(algorithms, paradigm, category)
    .map((family) => ({ ...family, available: family.variants.filter(isSelectable) }))
    .filter((family) => family.available.length);
  container.innerHTML = families.map((family) => {
    const multipleVariants = family.available.length > 1;
    const hasSelectableModes = family.available.some((algorithm) => modesFor(algorithm).length);
    if (!multipleVariants && !hasSelectableModes && !instances.some((item) => item.algorithm_id === family.available[0].id)) {
      const algorithm = family.available[0];
      const selectable = isSelectable(algorithm);
      const isHighCost = algorithm.cost_metadata?.level === "intrinsic";
      const isConfigurationCost = algorithm.cost_metadata?.level === "configuration_dependent";
      const borderClass = isHighCost ? "cost-option--high" : isConfigurationCost ? "cost-option--elevated" : "border-slate-800";
      const hoverBorderClass = isHighCost || isConfigurationCost ? "" : "hover:border-slate-700";
      return `
        <div data-algorithm-card data-cost-item data-base-cost-level="${escapeHtml(algorithm.cost_metadata?.level || "ordinary")}" data-cost-algorithm="${escapeHtml(algorithm.id)}" class="cost-option ${borderClass} flex min-w-0 flex-col gap-2 rounded-xl border bg-slate-950/60 p-3 ${hoverBorderClass}">
          <div class="flex min-w-0 items-start gap-2.5">
            <input id="${escapeHtml(algorithm.id)}-selection" type="checkbox" data-algorithm-selection value="${escapeHtml(algorithm.id)}"
              ${selected.includes(algorithm.id) && selectable ? "checked" : ""}
              ${selectable ? "" : "disabled"} class="shrink-0 accent-sky-500">
            <label for="${escapeHtml(algorithm.id)}-selection" title="${escapeHtml(algorithm.description || "")}"
              class="min-w-0 flex-1 cursor-pointer text-xs font-bold leading-snug text-white">${escapeHtml(algorithm.name || family.familyName)}</label>
            <span data-family-selection-count class="shrink-0 text-[10px] text-slate-500">${selected.includes(algorithm.id) ? "1" : "0"}/1 selected</span>
            ${isHighCost ? costIndicator(algorithm.cost_metadata) : isConfigurationCost ? costIndicator(algorithm.cost_metadata) : ""}
            ${showParameters ? `<div data-parameter-owner class="relative ml-auto shrink-0">${parameterEditor(algorithm, parameterValues[algorithm.id], selectable)}</div>` : ""}
            ${allowDuplication ? duplicateButton(`data-duplicate-algorithm="${escapeHtml(algorithm.id)}"`) : ""}
          </div>
          ${isHighCost ? `<p class="pl-6 text-[11px] leading-snug text-slate-400">High computational cost. ${escapeHtml(algorithm.cost_metadata.explanation || "Workload confirmation and hard limits apply.")}</p>` : ""}
          ${CATEGORICAL_INPUT_WARNINGS.has(algorithm.id) ? `<p data-compatibility-warning role="note" class="pl-6 text-[10px] leading-snug text-amber-200">${escapeHtml(CATEGORICAL_INPUT_WARNINGS.get(algorithm.id))}</p>` : ""}
          ${algorithm.cost_metadata?.level === "configuration_dependent" ? `<p data-cost-warning class="pl-6 text-[10px] leading-snug text-amber-200/80" title="${escapeHtml(algorithm.cost_metadata.explanation || "")}">Configuration-dependent cost. ${escapeHtml(algorithm.cost_metadata.explanation || "Workload varies with data and settings; server limits apply.")}</p>` : ""}
        </div>
      `;
    }

    const selectedVariants = family.available.filter((algorithm) => selected.includes(algorithm.id));
    const selectedModeInstances = instances.filter((instance) => family.available.some((algorithm) => algorithm.id === instance.algorithm_id));
    const totalSelected = selectedVariants.length + selectedModeInstances.length;
    const heading = family.familyName;
    const buttonLabel = totalSelected
        ? `${totalSelected} selected`
        : "Select variant";
    return `
      <div data-family-card="${escapeHtml(family.familyId)}" class="relative flex min-w-0 flex-col gap-2 rounded-xl border border-slate-800 bg-slate-950/60 p-3 hover:border-slate-700">
        <div class="flex min-w-0 flex-wrap items-start gap-2">
          <span class="min-w-0 flex-1 text-xs font-bold leading-snug text-white">${escapeHtml(heading)}</span>
        <span data-family-selection-count class="shrink-0 text-[10px] text-slate-400">${selectedVariants.length + selectedModeInstances.length} selected</span>
          <button type="button" data-variant-toggle aria-expanded="false" aria-controls="${escapeHtml(`${paradigm}-${category || "all"}-${family.familyId}-menu`)}"
            class="min-w-0 max-w-full shrink rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-left text-xs font-semibold text-sky-300 hover:border-sky-500/50">
          <span data-variant-label>${escapeHtml(buttonLabel)}</span> <span aria-hidden="true">▾</span>
          </button>
        </div>
        <div id="${escapeHtml(`${paradigm}-${category || "all"}-${family.familyId}-menu`)}" data-variant-menu class="absolute left-0 right-0 top-full z-30 mt-1 hidden rounded-xl border border-slate-700 bg-slate-900 p-2 shadow-xl" role="group" aria-label="${escapeHtml(family.familyName)} algorithms">
          <div class="max-h-80 space-y-2 overflow-y-auto">
            ${family.available.map((algorithm) => `
              <div data-algorithm-option data-cost-item data-base-cost-level="${escapeHtml(algorithm.cost_metadata?.level || "ordinary")}" data-cost-algorithm="${escapeHtml(algorithm.id)}" class="cost-option ${algorithm.cost_metadata?.level === "intrinsic" ? "cost-option--high" : algorithm.cost_metadata?.level === "configuration_dependent" ? "cost-option--elevated" : ""} flex flex-wrap items-center gap-2 rounded-lg border-b border-slate-800 px-2 py-2 last:border-b-0 hover:bg-slate-800/50">
                <input id="${escapeHtml(algorithm.id)}-selection" type="checkbox" data-algorithm-selection value="${escapeHtml(algorithm.id)}"
                  ${selected.includes(algorithm.id) ? "checked" : ""} class="shrink-0 accent-sky-500">
                <label for="${escapeHtml(algorithm.id)}-selection" title="${escapeHtml(algorithm.description || "")}"
                  class="min-w-0 flex-1 cursor-pointer text-xs font-semibold text-slate-100">${escapeHtml(algorithm.name || algorithm.variant_name)}</label>
                ${costIndicator(algorithm.cost_metadata || {})}
                ${showParameters ? `<div data-parameter-owner class="relative ml-auto">${parameterEditor(algorithm, parameterValues[algorithm.id], true)}</div>` : ""}
                ${allowDuplication ? duplicateButton(`data-duplicate-algorithm="${escapeHtml(algorithm.id)}"`) : ""}
                ${algorithm.description ? `<p class="basis-full pl-6 text-[10px] leading-snug text-slate-500">${escapeHtml(algorithm.description || "")}</p>` : ""}
                ${algorithm.cost_metadata?.level === "intrinsic" ? `<p class="basis-full pl-6 text-[10px] leading-snug text-slate-400">High computational cost. ${escapeHtml(algorithm.cost_metadata.explanation || "Workload confirmation and hard limits apply.")}</p>` : ""}
                ${modesFor(algorithm).length ? `<div class="basis-full ml-6 border-l border-slate-700 pl-2">
                  <p class="mb-1 text-[10px] font-semibold uppercase tracking-wide text-slate-500">Selectable modes · native default: ${escapeHtml(Object.entries(algorithm.parameter_schema || {}).filter(([name]) => DIRECT_VARIANT_PARAMETERS.has(name)).map(([name, schema]) => `${schema.label || name}: ${String((algorithm.parameters || algorithm.default_parameters || {})[name])}`).join(" · "))}</p>
                  ${Array.from(modesFor(algorithm).reduce((groups, option) => { if (!groups.has(option.group)) groups.set(option.group, []); groups.get(option.group).push(option); return groups; }, new Map()), ([group, options]) => `<section class="mb-1 border-b border-slate-800 py-1"><h4 class="text-[10px] font-medium text-slate-400">${escapeHtml(group)} variants</h4><div class="mt-1 space-y-1">${options.map((option) => {
                    const key = algorithmVariantKey(algorithm.id, option.parameter, option.value);
                    const instance = instances.find((item) => item.selection_variant_key === key);
                    const modeId = `${escapeHtml(algorithm.id)}-${escapeHtml(option.parameter)}-${encodeURIComponent(String(option.value))}`;
                    const precomputedKernel = option.parameter === "kernel" && option.value === "precomputed";
                    const compatibilityNotice = variantCompatibilityNotice(algorithm, option);
                    const cost = optionCostMetadata(algorithm, option.parameter, option.value);
                    const costClass = cost.level === "intrinsic" ? "cost-option--high" : cost.level === "configuration_dependent" ? "cost-option--elevated" : "";
                    return `<div data-variant-option data-cost-item data-base-cost-level="${escapeHtml(cost.level || "ordinary")}" data-cost-algorithm="${escapeHtml(algorithm.id)}" data-cost-configuration-id="${escapeHtml(instance?.instance_id || "")}" title="${escapeHtml(cost.explanation || "")}" class="cost-option ${costClass} flex flex-wrap items-center gap-2 rounded px-1 py-1 ${precomputedKernel ? "border border-violet-500/70 bg-violet-950/20" : ""}">
                      <input id="${modeId}" type="checkbox" data-selection-variant data-native-default="${option.value === option.nativeDefault}" data-variant-key="${escapeHtml(key)}" data-variant-algorithm="${escapeHtml(algorithm.id)}" data-variant-parameter="${escapeHtml(option.parameter)}" data-variant-value="${escapeHtml(JSON.stringify(option.value))}" ${instance || (option.value === option.nativeDefault && selected.includes(algorithm.id)) ? "checked" : ""} class="accent-sky-500">
                      <label for="${modeId}" class="min-w-0 flex-1 cursor-pointer text-[11px] ${precomputedKernel ? "font-semibold text-violet-200" : "text-slate-200"}">${escapeHtml(option.label)}${option.value === option.nativeDefault ? " · Native default" : precomputedKernel ? " · Advanced input · explicit confirmation" : ""}</label>
                      ${costIndicator(cost)}
                      ${showParameters ? `<div data-variant-parameter-owner data-variant-owner-key="${escapeHtml(key)}" data-variant-definition-param="${escapeHtml(option.parameter)}" data-variant-definition-value="${escapeHtml(JSON.stringify(option.value))}" class="relative ml-auto">${parameterEditor(variantEditorAlgorithm(algorithm, option), { ...(option.value === option.nativeDefault ? parameterValues[algorithm.id] : instance?.parameters), [option.parameter]: option.value }, true)}</div>` : ""}
                      ${instance ? configurationAction("rename", instance.instance_id) + configurationAction("delete", instance.instance_id) : ""}
                      ${allowDuplication ? duplicateButton(`data-duplicate-variant="${escapeHtml(key)}"`) : ""}
                      ${compatibilityNotice ? `<p data-variant-adjustment class="basis-full pl-5 text-[10px] leading-snug text-sky-200/80">${escapeHtml(compatibilityNotice)}</p>` : ""}

                      ${precomputedKernel ? '<p class="basis-full pl-5 text-[10px] leading-snug text-violet-200/90">Advanced input requirement: use an explicitly assigned square, symmetric kernel matrix with kernel::&lt;sample-id&gt; columns. Workload confirmation and the separate dense-kernel hard limit apply.</p>' : ""}
                    </div>`;
                  }).join("")}</div></section>`).join("")}
                </div>` : ""}
                ${instances.filter((item) => item.algorithm_id === algorithm.id && !item.selection_variant_key).length ? `<div class="basis-full ml-6 border-l border-slate-700 pl-2">
                  <p class="mb-1 text-[10px] font-semibold uppercase tracking-wide text-slate-500">Saved custom configurations</p>
                  ${instances.filter((item) => item.algorithm_id === algorithm.id && !item.selection_variant_key).map((item) => `<div data-custom-configuration class="flex flex-wrap items-center gap-2 rounded px-1 py-1">
                    <input id="saved-${escapeHtml(item.instance_id)}" type="checkbox" data-saved-instance-selection data-instance-id="${escapeHtml(item.instance_id)}" checked class="accent-sky-500">
                    <label for="saved-${escapeHtml(item.instance_id)}" class="min-w-0 flex-1 text-[11px] text-slate-200">${escapeHtml(item.label || `${algorithm.name} — Saved configuration`)}</label>
                    <div data-parameter-owner data-instance-owner-key="${escapeHtml(item.instance_id)}" class="relative ml-auto">${parameterEditor(algorithm, item.parameters || {}, true)}</div>
                    ${configurationAction("rename", item.instance_id)}
                    ${configurationAction("delete", item.instance_id)}
                    ${allowDuplication ? duplicateButton(`data-duplicate-instance="${escapeHtml(item.instance_id)}"`) : ""}
                  </div>`).join("")}
                </div>` : ""}
                ${algorithm.cost_metadata?.level === "configuration_dependent" ? `<p data-cost-warning class="basis-full pl-6 text-[10px] leading-snug text-amber-200/80" title="${escapeHtml(algorithm.cost_metadata.explanation || "")}">Configuration-dependent cost. ${escapeHtml(algorithm.cost_metadata.explanation || "Workload varies with data and settings; server limits apply.")}</p>` : ""}
                ${CATEGORICAL_INPUT_WARNINGS.has(algorithm.id) ? `<p data-compatibility-warning role="note" class="basis-full pl-6 text-[10px] leading-snug text-amber-200">${escapeHtml(CATEGORICAL_INPUT_WARNINGS.get(algorithm.id))}</p>` : ""}
              </div>
            `).join("")}
          </div>
        </div>
      </div>
    `;
  }).join("");
  const openFamilyId = dropdownState.retain(families.map((family) => family.familyId));
  if (openFamilyId) {
    const card = Array.from(container.querySelectorAll?.("[data-family-card]") || [])
      .find((item) => item.dataset.familyCard === openFamilyId);
    const menu = card?.querySelector("[data-variant-menu]");
    const toggle = card?.querySelector("[data-variant-toggle]");
    menu?.classList.remove("hidden");
    toggle?.setAttribute("aria-expanded", "true");
  }
  if (focus?.attribute) {
    const card = Array.from(container.querySelectorAll?.("[data-family-card]") || [])
      .find((item) => item.dataset.familyCard === focus.family);
    const candidate = Array.from((card || container).querySelectorAll(`[${focus.attribute}]`))
      .find((item) => (item.value || item.dataset.variantKey || item.dataset.duplicateConfiguration || item.dataset.renameConfiguration || item.dataset.deleteConfiguration || "") === focus.value);
    candidate?.focus();
  }

  if (typeof container.addEventListener === "function" && !container.dataset.variantSelectionListener) {
    container.addEventListener("change", (event) => {
      const owner = event.target.closest?.("[data-parameter-owner], [data-variant-parameter-owner]");
      if (!owner) return;
      owner.querySelectorAll("[data-parameter-control][data-requires]").forEach((label) => {
        let requirements;
        try {
          requirements = parseParameterRequirements(label.dataset.requires);
          delete label.dataset.requirementsError;
          label.removeAttribute("aria-invalid");
        } catch (error) {
          label.dataset.requirementsError = error.message;
          label.setAttribute("aria-invalid", "true");
          console.error("Invalid parameter requirement metadata; conditional controls were left visible.", error);
          return;
        }
        const matches = ([name, allowed]) => {
          const controller = owner.querySelector(`[data-parameter="${name}"]`);
          const current = controller?.multiple
            ? Array.from(controller.selectedOptions, (option) => option.value)
            : controller?.type === "checkbox" ? controller.checked : controller?.value;
          const values = Array.isArray(current) ? current : [current];
          return values.some((item) => allowed.some((choice) => String(choice) === String(item)));
        };
        const active = Object.entries(requirements.all).every(matches) &&
          (!Object.keys(requirements.any).length || Object.entries(requirements.any).some(matches));
        const input = label.querySelector("[data-parameter]");
        const keepVisibleForExplicitValidation = input?.dataset.parameterType === "count_fraction";
        label.hidden = !active && !keepVisibleForExplicitValidation;
        if (input) input.disabled = !active && !keepVisibleForExplicitValidation;
        const mode = label.querySelector("[data-parameter-mode]");
        if (mode) mode.disabled = !active && !keepVisibleForExplicitValidation;
      });
      owner.querySelectorAll("[data-parameter-control]").forEach((label) => {
        const mode = label.querySelector("[data-parameter-mode]")?.value;
        const number = label.querySelector('[data-parameter-type="count_fraction"]');
        const native = label.querySelector("[data-parameter-native]");
        if (number) number.hidden = mode === "none" || mode === "native";
        if (native) native.hidden = mode !== "native";
      });
    });
    container.addEventListener("change", () => {
      container.querySelectorAll("[data-family-card], [data-algorithm-card]").forEach((card) => {
        const checked = Array.from(card.querySelectorAll('[data-algorithm-selection]:checked, [data-selection-variant]:checked:not([data-native-default="true"]), [data-saved-instance-selection]:checked'));
        const names = checked.map((input) =>
          input.parentElement.querySelector(`label[for="${input.id}"]`)?.textContent.trim()
        ).filter(Boolean);
        const label = card.querySelector("[data-variant-label]");
        if (label) {
          label.textContent = names.length === 1 ? names[0] : names.length ? `${names.length} selected` : "Select variant";
        }
        const count = card.querySelector("[data-family-selection-count]");
        if (count) count.textContent = `${checked.length} selected`;
      });
    });
    container.dataset.variantSelectionListener = "true";
  }
  container.querySelectorAll?.("[data-parameter-owner], [data-variant-parameter-owner]").forEach((owner) => {
    owner.dispatchEvent(new Event("change", { bubbles: true }));
  });

  container.onclick = (event) => {
    const resetButton = event.target.closest("[data-parameter-reset]");
    if (resetButton) {
      const owner = resetButton.closest("[data-parameter-owner], [data-variant-parameter-owner]");
      owner.querySelectorAll("[data-parameter]").forEach((input) => {
        if (input.type === "checkbox") input.checked = input.dataset.default === "true";
        else if (input.multiple) {
          let defaults = [];
          try { defaults = JSON.parse(input.dataset.default || "[]"); } catch { defaults = []; }
          Array.from(input.options).forEach((option) => { option.selected = defaults.includes(option.value); });
        }
        else {
          input.value = input.dataset.default ?? "";
          const control = input.closest?.("[data-parameter-control]");
          const mode = control?.querySelector("[data-parameter-mode]");
          if (mode) mode.value = mode.dataset.defaultMode || "count";
          const native = control?.querySelector("[data-parameter-native]");
          if (native) native.value = native.dataset.defaultNative || native.options?.[0]?.value || "";
        }
      });
      if (owner?.dataset?.variantDefinitionParam) {
        const control = owner.querySelector(`[data-parameter="${owner.dataset.variantDefinitionParam}"]`);
        if (control) {
          let value = owner.dataset.variantDefinitionValue;
          try { value = JSON.parse(value); } catch { /* Keep the serialized value. */ }
          control.value = String(value);
        }
      }
      owner.querySelector("[data-config-panel]")?.dispatchEvent(new Event("change", { bubbles: true }));
      owner.querySelectorAll("[data-parameter]").forEach((input) => input.dispatchEvent?.(new Event("input", { bubbles: true })));
      return;
    }
    const variantToggle = event.target.closest("[data-variant-toggle]");
    if (variantToggle) {
      const card = variantToggle.closest("[data-family-card]");
      toggleFamilyDropdown(container, dropdownState, card.dataset.familyCard);
      return;
    }
    const configToggle = event.target.closest("[data-config-toggle]");
    if (configToggle) {
      const option = configToggle.closest("[data-parameter-owner], [data-variant-parameter-owner]");
      const panel = option.querySelector("[data-config-panel]");
      const opening = panel.classList.contains("hidden");
      container.querySelectorAll("[data-config-panel]").forEach((item) => {
        item.classList.add("hidden");
        item.style.position = "";
        item.style.left = "";
        item.style.top = "";
        item.style.maxHeight = "";
        item.style.overflowY = "";
      });
      panel.classList.toggle("hidden", !opening);
      if (opening && typeof configToggle.getBoundingClientRect === "function") {
        const bounds = configToggle.getBoundingClientRect();
        const viewportWidth = globalThis.innerWidth || 1024;
        const viewportHeight = globalThis.innerHeight || 768;
        const width = Math.min(320, viewportWidth - 24);
        const left = Math.max(12, Math.min(bounds.left, viewportWidth - width - 12));
        const top = Math.max(12, Math.min(bounds.bottom + 4, viewportHeight - 300));
        panel.style.position = "fixed";
        panel.style.left = `${left}px`;
        panel.style.top = `${top}px`;
        panel.style.maxHeight = `${Math.max(180, viewportHeight - top - 12)}px`;
        panel.style.overflowY = "auto";
      }
      configToggle.setAttribute("aria-expanded", String(opening));
    }
  };
  return families;
}

export function selectedAlgorithmIds(container) {
  return Array.from(container.querySelectorAll("[data-algorithm-selection]:checked"), (input) => input.value);
}

export function setSelectedAlgorithmIds(container, ids) {
  const selected = new Set(ids || []);
  container.querySelectorAll("[data-algorithm-selection]").forEach((input) => {
    input.checked = selected.has(input.value) && !input.disabled;
  });
}

export function readAlgorithmParameters(container, selected = selectedAlgorithmIds(container)) {
  const selectedIds = new Set(selected);
  const values = {};
  container.querySelectorAll("[data-algorithm-selection]").forEach((selection) => {
    if (!selectedIds.has(selection.value)) return;
    const parameters = {};
    const defaultOwner = selection.parentElement.querySelector?.('[data-selection-variant][data-native-default="true"]')?.closest?.('[data-variant-option]')?.querySelector('[data-variant-parameter-owner]');
    const owner = defaultOwner || selection.parentElement.querySelector?.(":scope > [data-parameter-owner]") || selection.parentElement;
    owner.querySelectorAll("[data-parameter]").forEach((input) => {
      if (input.disabled) return;
      if (input.type === "checkbox") {
        parameters[input.dataset.parameter] = input.checked;
      } else if (input.dataset.parameterType === "json") {
        try {
          parameters[input.dataset.parameter] = input.value.trim() ? JSON.parse(input.value) : null;
        } catch {
          throw new Error(`${input.dataset.parameter} must be a valid JSON value.`);
        }
      } else if (input.dataset.parameterType === "choice_list") {
        parameters[input.dataset.parameter] = Array.from(input.selectedOptions, (option) => option.value);
      } else if (input.dataset.parameterType === "integer_or_auto") {
        const text = input.value.trim();
        if (text === "auto") parameters[input.dataset.parameter] = "auto";
        else if (/^[1-9]\d*$/.test(text) && Number.isSafeInteger(Number(text))) {
          parameters[input.dataset.parameter] = Number(text);
        } else {
          throw new Error(`${input.dataset.parameter} must be 'auto' or a positive integer.`);
        }
      } else if (input.dataset.parameterType === "count_fraction") {
        const control = input.closest("[data-parameter-control]");
        const mode = control?.querySelector("[data-parameter-mode]")?.value || "count";
        if (mode === "none") parameters[input.dataset.parameter] = { __mlbench_numeric_mode__: "none", value: null };
        else if (mode === "native") parameters[input.dataset.parameter] = {
          __mlbench_numeric_mode__: "native",
          value: control.querySelector("[data-parameter-native]")?.value,
        };
        else {
          const number = input.value === "" ? NaN : Number(input.value);
          if (!Number.isFinite(number) || (mode === "count" && !Number.isSafeInteger(number))) {
            throw new Error(`${input.dataset.parameter} ${mode} must be a valid ${mode === "count" ? "integer" : "fraction"}.`);
          }
          parameters[input.dataset.parameter] = { __mlbench_numeric_mode__: mode, value: number };
        }
      } else {
        parameters[input.dataset.parameter] = input.type === "number"
          ? (input.value === "" ? null : Number(input.value))
          : input.value;
      }
    });
    if (Object.keys(parameters).length) values[selection.value] = parameters;
  });
  return values;
}

export function readParameterOwner(owner) {
  const parameters = {};
  owner.querySelectorAll("[data-parameter]").forEach((input) => {
    if (input.disabled) return;
    if (input.type === "checkbox") parameters[input.dataset.parameter] = input.checked;
    else if (input.dataset.parameterType === "json") {
      try { parameters[input.dataset.parameter] = input.value.trim() ? JSON.parse(input.value) : null; }
      catch { throw new Error(`${input.dataset.parameter} must be a valid JSON value.`); }
    } else if (input.dataset.parameterType === "choice_list") {
      parameters[input.dataset.parameter] = Array.from(input.selectedOptions, (option) => option.value);
    } else if (input.dataset.parameterType === "count_fraction") {
      const control = input.closest("[data-parameter-control]");
      const mode = control?.querySelector("[data-parameter-mode]")?.value || "count";
      if (mode === "none") parameters[input.dataset.parameter] = { __mlbench_numeric_mode__: "none", value: null };
      else if (mode === "native") parameters[input.dataset.parameter] = { __mlbench_numeric_mode__: "native", value: control.querySelector("[data-parameter-native]")?.value };
      else {
        const number = input.value === "" ? NaN : Number(input.value);
        if (!Number.isFinite(number) || (mode === "count" && !Number.isSafeInteger(number))) throw new Error(`${input.dataset.parameter} ${mode} must be a valid ${mode === "count" ? "integer" : "fraction"}.`);
        parameters[input.dataset.parameter] = { __mlbench_numeric_mode__: mode, value: number };
      }
    } else if (input.dataset.parameterType === "integer_or_auto") {
      const text = input.value.trim();
      if (text === "auto") parameters[input.dataset.parameter] = "auto";
      else if (/^[1-9]\d*$/.test(text) && Number.isSafeInteger(Number(text))) parameters[input.dataset.parameter] = Number(text);
      else throw new Error(`${input.dataset.parameter} must be 'auto' or a positive integer.`);
    } else parameters[input.dataset.parameter] = input.type === "number" ? (input.value === "" ? null : Number(input.value)) : input.value;
  });
  return parameters;
}
