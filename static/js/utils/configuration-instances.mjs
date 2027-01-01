export function availableConfigurationAlgorithms(catalog, selectedIds, instances = []) {
  const selected = selectedIds instanceof Set ? selectedIds : new Set(selectedIds || []);
  const configured = new Set((instances || []).map((instance) => instance.algorithm_id));
  return (catalog || []).filter((algorithm) =>
    selected.has(algorithm.id) &&
    algorithm.availability !== "unavailable" &&
    algorithm.implementation_status !== "unimplemented" &&
    !configured.has(algorithm.id)
  );
}

export function defaultConfigurationParameters(algorithm) {
  return structuredClone(algorithm?.parameters || algorithm?.default_parameters || {});
}

export function createConfigurationInstance(algorithmId, parameters = {}, createId) {
  if (typeof algorithmId !== "string" || !algorithmId) throw new TypeError("A stable algorithm ID is required.");
  if (typeof createId !== "function") throw new TypeError("A configuration ID factory is required.");
  return { instance_id: createId(), algorithm_id: algorithmId, label: "", parameters: structuredClone(parameters || {}) };
}

export function configurationCopyLabel(label, instances = [], algorithmId = null) {
  const source = String(label || algorithmId || "Configuration").trim();
  const base = source.replace(/(?:\s+(?:—\s*)?copy(?:\s+\d+)?)+$/i, "").trim() || "Configuration";
  const used = new Set((instances || [])
    .filter((item) => !algorithmId || item.algorithm_id === algorithmId)
    .map((item) => String(item.label || "").trim().toLocaleLowerCase()));
  let suffix = 1;
  let candidate;
  do {
    candidate = `${base} copy${suffix > 1 ? ` ${suffix}` : ""}`;
    suffix += 1;
  } while (used.has(candidate.toLocaleLowerCase()));
  return candidate;
}

export function duplicateConfigurationInstance(instance, createId, instances = []) {
  if (!instance || typeof instance !== "object" || typeof createId !== "function") {
    throw new TypeError("A configuration instance and ID factory are required.");
  }
  return {
    ...structuredClone(instance),
    instance_id: createId(),
    label: configurationCopyLabel(instance.label || instance.algorithm_id, instances, instance.algorithm_id),
  };
}

export function removeConfigurationInstance(instances, instanceId) {
  return (instances || []).filter((instance) => instance.instance_id !== instanceId);
}

export function defaultSelectedAlgorithmIds(catalog) {
  return (catalog || []).filter((item) =>
    item.availability !== "unavailable" &&
    item.implementation_status !== "unimplemented" &&
    !item.cost_metadata?.exclude_from_automatic_selection
  ).map((item) => item.id);
}

export function removeSelectionVariantInstances(instances) {
  return (instances || []).filter((instance) => !instance.selection_variant_key);
}


export function copyConfigurationSearchSpace(spaces, sourceInstanceId, algorithmId, targetInstanceId) {
  const next = structuredClone(spaces || {});
  const source = next[sourceInstanceId] ?? next[algorithmId];
  if (source !== undefined) next[targetInstanceId] = structuredClone(source);
  return next;
}

export function removeConfigurationSearchSpace(spaces, instanceId) {
  const next = structuredClone(spaces || {});
  delete next[instanceId];
  return next;
}
