const algorithmKinds = new Set(["algorithm", "algorithm implementation", "algorithm variant", "statistical estimator", "regression model"]);
const slug = (value) => String(value || "entry").toLowerCase().normalize("NFKD").replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
const sectionAliases = Object.freeze({ dimensionality_reduction: "representation", anomaly_detection: "anomaly", semi_supervised: "semi", self_supervised: "self" });
const sectionIdFor = (value) => sectionAliases[value] || value;

/** Normalize runtime identities and educational article identities without name-based joins. */
export function buildKnowledgeCatalog(registry = [], sections = [], educationalEntries = [], runtimeArticles = {}, unimplementedReferences = [], optionGroups = [], optionMappings = {}) {
  const runtime = new Map();
  const sectionById = new Map(sections.map((section) => [section.id, section]));
  for (const item of registry) {
    if (!item?.id || item.compatibility_alias_of || item.availability === "unavailable" || item.status === "invalid") continue;
    runtime.set(item.id, {
      identity: `runtime:${item.id}`, kind: "runtime", runtimeId: item.id, name: item.variant_name || item.name || item.id,
      paradigm: item.paradigm || item.learning_paradigm || "other", task: item.category || item.task_type || "other",
      family: item.family_name || item.name || item.id, support: item.status === "deprecated" ? "deprecated" : ["restricted", "confirmation_required"].includes(item.availability) ? "restricted" : "supported",
      registry: item, article: null, variants: [], options: [], implementations: [item.implementation_metadata].filter(Boolean),
      sectionId: sectionIdFor(item.category || item.task_type || "other"), sectionTitle: sectionById.get(sectionIdFor(item.category || item.task_type))?.title || item.category || item.task_type || "Other",
      sectionLetter: sectionById.get(sectionIdFor(item.category || item.task_type))?.letter || "", familyContext: null,
      articleContent: runtimeArticles[item.id] || null,
    });
  }
  const educational = new Map();
  for (const section of sections) for (const family of section.groups || []) for (const entry of family.entries || []) {
    if (!algorithmKinds.has(entry.kind)) {
      const stableId = `topic:${section.id}:${slug(family.name)}:${slug(entry.name)}`;
      if (!educational.has(stableId)) educational.set(stableId, {
        identity: stableId, kind: "topic", educationalId: stableId, runtimeId: null, name: entry.name,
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
  for (const record of runtime.values()) record.optionGroups = (optionMappings[record.runtimeId] || []).map((groupId) => {
    const group = optionGroupsById.get(groupId);
    if (!group) return null;
    const schema = record.registry.parameter_schema?.[group.parameter] || null;
    const effective = record.registry.parameters?.[group.parameter] ?? record.registry.default_parameters?.[group.parameter];
    const nativeDefaults = record.registry.implementation_metadata?.native_constructor_defaults || {};
    const supportedValues = schema ? (schema.options || []).map(String) : [];
    return Object.freeze({ ...group, schema, nativeDefault: Object.hasOwn(nativeDefaults, group.parameter) ? nativeDefaults[group.parameter] : group.nativeDefault,
      effectiveDefault: effective, supportStatus: schema ? "supported" : "unsupported",
      values: Object.freeze(group.values.map((value) => Object.freeze({ value,
        supportStatus: schema && (!supportedValues.length || supportedValues.includes(String(value))) ? "supported" : "unsupported" }))) });
  }).filter(Boolean);
  return Object.freeze([...runtime.values(), ...educational.values()].map((record) => Object.freeze(record)));
}

export function knowledgeCatalogCounts(catalog, registeredCount) {
  const runtime = catalog.filter((item) => item.kind === "runtime");
  const educational = catalog.filter((item) => item.kind === "educational");
  return Object.freeze({ registered: registeredCount, selectable: runtime.length, scientificIdentities: catalog.length,
    educationalOnly: educational.length, independentArticles: new Set([...runtime, ...educational].map((item) => item.identity)).size });
}

function normalizedSearchText(value) {
  return String(value ?? "").normalize("NFKD").toLowerCase().replace(/[\u0300-\u036f]/g, " ").replace(/[^a-z0-9]+/g, " ").trim().replace(/\s+/g, " ");
}

/** Build one local, immutable-per-catalog search index for both Knowledge Center views. */
export function buildKnowledgeSearchIndex(catalog) {
  const index = new Map();
  for (const record of catalog) {
    const searchable = normalizedSearchText(JSON.stringify(record));
    index.set(record.identity, Object.freeze({ text: searchable, compact: searchable.replaceAll(" ", "") }));
  }
  return index;
}

/** Match phrases, partial names, and multiword queries against canonical identities. */
export function searchKnowledgeCatalog(index, query) {
  const phrase = normalizedSearchText(query);
  if (!phrase) return null;
  const compact = phrase.replaceAll(" ", "");
  const terms = phrase.split(" ").filter(Boolean);
  const matches = new Set();
  for (const [identity, item] of index) {
    if (item.text.includes(phrase) || item.compact.includes(compact) || terms.every((term) => item.text.includes(term))) matches.add(identity);
  }
  return matches;
}

/** Shared input binding; the page owns rendering and reapplies filters in its callback. */
export function bindKnowledgeSearch(input, render) {
  const onInput = () => render(input.value);
  input.addEventListener("input", onInput);
  return () => input.removeEventListener("input", onInput);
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
    const entry = record.sourceEntry || record.article || {
      ...record.registry, name: record.name, kind: "algorithm", runtime_id: record.runtimeId,
      support_status: record.support, implementation: record.registry?.implementation_metadata?.class || "Registry implementation",
      library_availability: "Current authoritative discovery record.", variants: "See live registry parameter schema.",
      objective: "See the executable article linked from the registry-backed configuration.",
      cost: "See discovery cost metadata and the active configuration.",
    };
    section.groups.get(record.family).entries.push(entry);
  }
  return [...sections.values()].map((section) => ({ ...section, groups: [...section.groups.values()] }));
}
