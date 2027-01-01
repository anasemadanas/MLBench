const algorithmKinds = new Set(["algorithm", "algorithm implementation", "algorithm variant", "statistical estimator", "regression model"]);
const slug = (value) => String(value || "entry").toLowerCase().normalize("NFKD").replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");

/** Normalize runtime identities and educational article identities without name-based joins. */
export function buildKnowledgeCatalog(registry = [], sections = []) {
  const runtime = new Map();
  for (const item of registry) {
    if (!item?.id || item.compatibility_alias_of || item.availability === "unavailable" || item.status === "invalid") continue;
    runtime.set(item.id, {
      identity: `runtime:${item.id}`, kind: "runtime", runtimeId: item.id, name: item.variant_name || item.name || item.id,
      paradigm: item.paradigm || item.learning_paradigm || "other", task: item.category || item.task_type || "other",
      family: item.family_name || item.name || item.id, support: item.status === "deprecated" ? "deprecated" : ["restricted", "confirmation_required"].includes(item.availability) ? "restricted" : "supported",
      registry: item, article: null, variants: [], options: [], implementations: [item.implementation_metadata].filter(Boolean),
      sectionId: item.category || item.task_type || "other", sectionTitle: item.category || item.task_type || "Other",
      sectionLetter: "", familyContext: null,
    });
  }
  const educational = new Map();
  for (const section of sections) for (const family of section.groups || []) for (const entry of family.entries || []) {
    if (!algorithmKinds.has(entry.kind)) continue;
    const ids = [...new Set([...(entry.runtime_id ? [entry.runtime_id] : []), ...(entry.runtime_ids || [])])];
    for (const runtimeId of ids) {
      const record = runtime.get(runtimeId);
      if (record) {
        record.article = entry;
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
        sectionId: section.id, sectionTitle: section.title, sectionLetter: section.letter, familyContext: family,
      });
    } else {
      const stableId = `topic:${section.id}:${slug(family.name)}:${slug(entry.name)}`;
      educational.set(stableId, {
        identity: stableId, kind: "topic", educationalId: stableId, runtimeId: null, name: entry.name,
        paradigm: section.id, task: section.id, family: family.name, scientificFamily: family.name,
        support: entry.support_status || "not_applicable", article: entry, variants: [], options: [],
        implementations: [entry.implementation].filter(Boolean), sectionId: section.id, sectionTitle: section.title,
        sectionLetter: section.letter, familyContext: family,
      });
    }
  }
  return Object.freeze([...runtime.values(), ...educational.values()].map((record) => Object.freeze(record)));
}

export function knowledgeCatalogCounts(catalog, registeredCount) {
  const runtime = catalog.filter((item) => item.kind === "runtime");
  const educational = catalog.filter((item) => item.kind === "educational");
  return Object.freeze({ registered: registeredCount, selectable: runtime.length, scientificIdentities: catalog.length,
    educationalOnly: educational.length, independentArticles: new Set(catalog.map((item) => item.identity)).size });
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
    section.groups.get(record.family).entries.push(record.sourceEntry || record.article || record.registry);
  }
  return [...sections.values()].map((section) => ({ ...section, groups: [...section.groups.values()] }));
}
