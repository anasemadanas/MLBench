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

function parameterControls(algorithm, values, disabled) {
  const parameters = algorithm.parameters || algorithm.default_parameters || {};
  const schemas = algorithm.parameter_schema || {};
  const names = new Set([...Object.keys(parameters), ...Object.keys(schemas)]);
  return Array.from(names, (name) => {
    const defaultValue = parameters[name];
    const value = values?.[name] ?? defaultValue ?? "";
    const schema = algorithm.parameter_schema?.[name] || {};
    const type = schema.type || (typeof defaultValue === "number" ? "number" :
      typeof defaultValue === "boolean" ? "checkbox" : "text");
    const label = schema.label || name.replaceAll("_", " ");
    const disabledAttribute = disabled ? "disabled" : "";
    const minimum = Number.isFinite(schema.minimum) ? `min="${schema.minimum}"` : "";
    const maximum = Number.isFinite(schema.maximum) ? `max="${schema.maximum}"` : "";
    const step = schema.type === "integer" ? 'step="1"' : 'step="any"';
    const numericAttributes = [minimum, maximum, step].filter(Boolean).join(" ");
    const help = schema.help ? `<span class="text-[10px] text-slate-500">${escapeHtml(schema.help)}</span>` : "";
    const control = Array.isArray(schema.options)
      ? `<select data-parameter="${escapeHtml(name)}" ${disabledAttribute} class="max-w-32 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-white">${schema.options.map((option) =>
        `<option value="${escapeHtml(option)}" ${String(value) === String(option) ? "selected" : ""}>${escapeHtml(option)}</option>`
      ).join("")}</select>`
      : type === "checkbox"
      ? `<input type="checkbox" data-parameter="${escapeHtml(name)}" ${value ? "checked" : ""} ${disabledAttribute} class="accent-sky-500">`
      : `<input type="${type === "integer" ? "number" : type}" data-parameter="${escapeHtml(name)}" value="${escapeHtml(value)}" ${disabledAttribute} ${type === "number" || type === "integer" ? numericAttributes : ""} class="w-24 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-white">`;
    return `<label class="inline-flex items-center gap-2 text-xs text-slate-400">${escapeHtml(label)}${control}${help}</label>`;
  }).join("");
}

function parameterEditor(algorithm, values, selectable) {
  const controls = parameterControls(algorithm, values, !selectable);
  if (!controls) return "";
  return `
    <button type="button" data-config-toggle aria-expanded="false" aria-label="Configure ${escapeHtml(algorithm.variant_name || algorithm.name)}"
      class="shrink-0 rounded-lg border border-slate-700 px-2 py-1 text-xs text-slate-400 hover:border-sky-500/50 hover:text-sky-300">Configure</button>
    <div data-config-panel class="absolute right-0 top-full z-40 hidden w-64 max-w-[80vw] rounded-lg border border-slate-800 bg-slate-950 p-2 shadow-xl">
      <div class="flex flex-wrap items-center gap-x-3 gap-y-2">${controls}</div>
    </div>
  `;
}

export function renderAlgorithmFamilies(container, algorithms, {
  paradigm,
  category = null,
  selected = [],
  parameterValues = {},
  showParameters = true,
} = {}) {
  const families = groupAlgorithmFamilies(algorithms, paradigm, category)
    .map((family) => ({ ...family, available: family.variants.filter(isSelectable) }))
    .filter((family) => family.available.length);
  container.innerHTML = families.map((family) => {
    const multipleVariants = family.available.length > 1;
    if (!multipleVariants) {
      const algorithm = family.available[0];
      const selectable = isSelectable(algorithm);
      return `
        <div class="min-w-0 rounded-xl border border-slate-800 bg-slate-950/60 p-3 hover:border-slate-700">
          <div class="flex min-w-0 items-center gap-2.5">
            <input id="${escapeHtml(algorithm.id)}-selection" type="checkbox" data-algorithm-selection value="${escapeHtml(algorithm.id)}"
              ${selected.includes(algorithm.id) && selectable ? "checked" : ""}
              ${selectable ? "" : "disabled"} class="shrink-0 accent-sky-500">
            <label for="${escapeHtml(algorithm.id)}-selection" title="${escapeHtml(algorithm.description || "")}"
              class="min-w-0 flex-1 cursor-pointer truncate text-xs font-bold leading-snug text-white">${escapeHtml(family.familyName)}</label>
            ${showParameters ? `<div data-parameter-owner class="relative shrink-0">${parameterEditor(algorithm, parameterValues[algorithm.id], selectable)}</div>` : ""}
          </div>
        </div>
      `;
    }

    const selectedVariants = family.available.filter((algorithm) => selected.includes(algorithm.id));
    const buttonLabel = selectedVariants.length === 1
      ? selectedVariants[0].variant_name || selectedVariants[0].name
      : selectedVariants.length
        ? `${selectedVariants.length} selected`
        : "Select variant";
    return `
      <div data-family-card class="relative min-w-0 rounded-xl border border-slate-800 bg-slate-950/60 p-3 hover:border-slate-700">
        <div class="flex min-w-0 items-center gap-2">
          <span class="min-w-0 flex-1 truncate text-xs font-bold leading-snug text-white" title="${escapeHtml(family.familyName)}">${escapeHtml(family.familyName)}</span>
          <button type="button" data-variant-toggle aria-expanded="false"
            class="max-w-[65%] shrink-0 truncate rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs font-semibold text-sky-300 hover:border-sky-500/50">
          <span data-variant-label>${escapeHtml(buttonLabel)}</span> <span aria-hidden="true">▾</span>
          </button>
        </div>
        <div data-variant-menu class="absolute left-0 right-0 top-full z-30 mt-1 hidden rounded-xl border border-slate-700 bg-slate-900 p-2 shadow-xl">
          <div class="max-h-64 space-y-1 overflow-y-auto">
            ${family.available.map((algorithm) => `
              <div class="flex flex-wrap items-center gap-2 rounded-lg px-2 py-2 hover:bg-slate-800/70">
                <input id="${escapeHtml(algorithm.id)}-selection" type="checkbox" data-algorithm-selection value="${escapeHtml(algorithm.id)}"
                  ${selected.includes(algorithm.id) ? "checked" : ""} class="shrink-0 accent-sky-500">
                <label for="${escapeHtml(algorithm.id)}-selection" title="${escapeHtml(algorithm.description || "")}"
                  class="min-w-0 flex-1 cursor-pointer text-xs font-semibold text-slate-100">${escapeHtml(algorithm.variant_name || algorithm.name)}</label>
                ${showParameters ? `<div data-parameter-owner class="relative ml-auto">${parameterEditor(algorithm, parameterValues[algorithm.id], true)}</div>` : ""}
                <p class="basis-full pl-6 text-[11px] text-slate-400">${escapeHtml(algorithm.description || "")}</p>
              </div>
            `).join("")}
          </div>
        </div>
      </div>
    `;
  }).join("");

  if (typeof container.addEventListener === "function" && !container.dataset.variantSelectionListener) {
    container.addEventListener("change", () => {
      container.querySelectorAll("[data-family-card]").forEach((card) => {
        const checked = Array.from(card.querySelectorAll("[data-algorithm-selection]:checked"));
        const names = checked.map((input) =>
          input.parentElement.querySelector(`label[for="${input.id}"]`)?.textContent.trim()
        ).filter(Boolean);
        const label = card.querySelector("[data-variant-label]");
        if (label) {
          label.textContent = names.length === 1 ? names[0] : names.length ? `${names.length} selected` : "Select variant";
        }
      });
    });
    container.dataset.variantSelectionListener = "true";
  }

  container.onclick = (event) => {
    const variantToggle = event.target.closest("[data-variant-toggle]");
    if (variantToggle) {
      const card = variantToggle.closest("[data-family-card]");
      const menu = card.querySelector("[data-variant-menu]");
      const opening = menu.classList.contains("hidden");
      container.querySelectorAll("[data-variant-menu]").forEach((item) => item.classList.add("hidden"));
      container.querySelectorAll("[data-variant-toggle]").forEach((button) => button.setAttribute("aria-expanded", "false"));
      menu.classList.toggle("hidden", !opening);
      variantToggle.setAttribute("aria-expanded", String(opening));
      return;
    }
    const configToggle = event.target.closest("[data-config-toggle]");
    if (configToggle) {
      const option = configToggle.closest("[data-parameter-owner]");
      const panel = option.querySelector("[data-config-panel]");
      const opening = panel.classList.contains("hidden");
      panel.classList.toggle("hidden", !opening);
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
    selection.parentElement.querySelectorAll("[data-parameter]").forEach((input) => {
      parameters[input.dataset.parameter] = input.type === "checkbox"
        ? input.checked
        : input.type === "number"
          ? (input.value === "" ? null : Number(input.value))
          : input.value;
    });
    if (Object.keys(parameters).length) values[selection.value] = parameters;
  });
  return values;
}
