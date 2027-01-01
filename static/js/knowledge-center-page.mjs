import {
  KNOWLEDGE_VERSION, algorithmTopics, algorithmDifficulty, topics,
  nativeEstimatorReference, formatKnowledgeValue, parameterDefaultDisclosure, knowledgeCatalogNeedsNativeDefaultRefresh,
  classificationSymbolDefinitions, classificationWorkedExamples,
  selectableAlgorithms, validateKnowledgeCoverage, parameterExplanation, knowledgeCatalogIsFresh,
  groupKnowledgeCatalog, algorithmSupportStatus,
  parameterOptionDescription, parameterOptionStatus, parameterOptionRecords, educationalEntries, unimplementedReferences, matchesSupportFilter, knowledgeSupportStatuses,
} from "./knowledge-content.mjs";
import { algorithms as fetchAlgorithms } from "./api/benchmark-api.js";
import { buildKnowledgeCatalog, catalogEncyclopediaSections, knowledgeCatalogCounts } from "./knowledge-catalog.mjs";
import { sharedSupervisedOptionGroups, supervisedOptionMappings } from "./supervised-options.mjs";

const $ = (selector) => document.querySelector(selector);
const escapeHtml = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const state = { catalog: [], registryCount: 0, installedVersions: {}, mode: "beginner" };
let canonicalCatalog = [];
let encyclopediaSections = [];
let encyclopediaSearchText = () => "";
let matchesEncyclopediaType = () => true;
let encyclopediaModulePromise = null;
const legacyResourceDestinations = new Map();
const legacyGuideDestinations = new Map([
  ["topic/metrics", "/mathematical-foundations.html"], ["topic/evaluation", "/mathematical-foundations.html"],
  ["topic/preprocessing", "/mathematical-foundations.html"], ["topic/workflows", "/mathematical-foundations.html"],
  ["topic/paradigms", "/advanced-methods.html"], ["topic/glossary", "/mathematical-foundations.html"],
]);

function readCatalog() {
  try {
    const value = JSON.parse(sessionStorage.getItem("mlbench.knowledge.algorithm-catalog.v1") || "[]");
    return Array.isArray(value) ? value : [];
  } catch { return []; }
}

function readCatalogUpdatedAt() {
  try { return sessionStorage.getItem("mlbench.knowledge.algorithm-catalog-updated-at.v1"); }
  catch { return null; }
}

function readRegistryCount() {
  try {
    const count = Number(sessionStorage.getItem("mlbench.knowledge.registry-count.v1"));
    return Number.isInteger(count) && count >= 0 ? count : null;
  } catch { return null; }
}

function readInstalledVersions() {
  try {
    const versions = JSON.parse(sessionStorage.getItem("mlbench.knowledge.installed-versions.v1") || "{}");
    return versions && typeof versions === "object" && !Array.isArray(versions) ? versions : {};
  } catch { return {}; }
}

function algorithmSearchText(item) {
  const params = Object.entries(item.parameter_schema || {}).map(([name, schema]) => `${name} ${[...(schema.options || []), ...(schema.restricted_options || []), ...(schema.unsupported_options || []), ...(schema.deprecated_options || [])].join(" ")} ${schema.help || ""} ${schema.description || ""} ${parameterExplanation(name, schema)}`).join(" ");
  const topic = canonicalCatalog.find((record) => record.runtimeId === item.id)?.articleContent || topics[algorithmTopics[item.id]];
  const implementation = item.implementation_metadata || {};
  const cost = item.cost_metadata || {};
  return `${item.id} ${item.name} ${item.variant_name} ${item.family_name} ${item.description} ${item.paradigm} ${item.category} ${implementation.library} ${implementation.module} ${implementation.class} ${topic?.title} ${topic?.beginner} ${topic?.advanced} ${topic?.math} ${topic?.objective} ${JSON.stringify(cost)} ${params}`.toLowerCase();
}

const categoryNames = Object.freeze({
  classification: "Classification", regression: "Regression", clustering: "Clustering",
  dimensionality_reduction: "Dimensionality Reduction", anomaly_detection: "Anomaly Detection",
  value_based: "Reinforcement Learning",
});

function categoryLabel(category, paradigm) {
  if (["semi_supervised", "self_supervised", "reinforcement"].includes(paradigm)) return categoryNames[paradigm] || paradigm.replaceAll("_", " ");
  return categoryNames[category] || categoryNames[paradigm] || String(category || "Algorithms").replaceAll("_", " ");
}

function entrySearchText(item) {
  return [item.name, item.official_name, item.family_name, item.category, item.explanation, item.implementation, item.reason,
    ...(item.references || [])].join(" ").toLowerCase();
}

function familyLabel(item) {
  return canonicalCatalog.find((record) => record.runtimeId === item.id)?.family || item.family_name || topics[algorithmTopics[item.id]]?.title || item.name || item.id;
}

function encyclopediaSlug(value) {
  return String(value).toLowerCase().normalize("NFKD").replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
}

let encyclopediaTopicLookup = new Map();

async function ensureEncyclopedia() {
  if (!encyclopediaModulePromise) {
    encyclopediaModulePromise = import("./knowledge-encyclopedia.mjs").then((module) => {
      const allSections = module.encyclopediaSections;
      const runtimeArticles = Object.fromEntries(Object.entries(algorithmTopics).map(([id, topicId]) => [id, {
        ...topics[topicId], symbols: topics[topicId].symbols || classificationSymbolDefinitions[topicId],
        workedExample: topics[topicId].workedExample || classificationWorkedExamples[topicId],
      }]));
      canonicalCatalog = buildKnowledgeCatalog(state.catalog, allSections, educationalEntries, runtimeArticles, unimplementedReferences, sharedSupervisedOptionGroups, supervisedOptionMappings);
      encyclopediaSections = catalogEncyclopediaSections(canonicalCatalog).sort((a, b) => a.letter.localeCompare(b.letter));
      for (const section of encyclopediaSections.filter((item) => !["classification", "regression", "clustering", "representation", "anomaly", "semi", "self", "reinforcement"].includes(item.id))) {
        const destination = ["foundations", "evaluation", "optimization"].includes(section.id) ? "/mathematical-foundations.html" : "/advanced-methods.html";
        legacyResourceDestinations.set(`encyclopedia-${section.id}`, `${destination}#resource-${section.id}`);
        for (const group of section.groups) for (const entry of group.entries) {
          const id = `encyclopedia-topic-${section.id}-${encyclopediaSlug(group.name)}-${encyclopediaSlug(entry.name)}`;
          legacyResourceDestinations.set(id, destination);
        }
        for (const group of section.groups) legacyResourceDestinations.set(`encyclopedia-family-${section.id}-${encyclopediaSlug(group.name)}`, `${destination}#resource-family-${section.id}-${encyclopediaSlug(group.name)}`);
      }
      encyclopediaSearchText = module.encyclopediaSearchText;
      matchesEncyclopediaType = module.matchesEncyclopediaType;
      encyclopediaTopicLookup = new Map(encyclopediaSections.flatMap((part) => part.groups.flatMap((familyItem) => familyItem.entries.map((entry) => [entry.name.toLowerCase(), {
        id: `${part.id}-${encyclopediaSlug(familyItem.name)}-${encyclopediaSlug(entry.name)}`,
      }]))));
      updateEncyclopediaFilters();
      updateFamilyFilter();
      renderEncyclopedia($("#knowledgeSearch").value.trim());
      renderAlgorithms();
      return module;
    }).catch((error) => {
      encyclopediaModulePromise = null;
      const host = $("#encyclopediaList");
      if (host) host.innerHTML = `<p class="empty">Educational detail content could not be loaded. ${escapeHtml(error.message || "Try again later.")}</p>`;
      return null;
    });
  }
  return encyclopediaModulePromise;
}

function encyclopediaStatus(entry) {
  const runtimeId = entry.runtime_id || entry.runtime_ids?.[0];
  const canonical = runtimeId ? canonicalCatalog.find((record) => record.runtimeId === runtimeId) : null;
  const status = canonical?.support || entry.support_status;
  return knowledgeSupportStatuses[status] || knowledgeSupportStatuses.unsupported;
}

function supervisedArticleDetails(article) {
  if (!article) return "";
  const options = article.options.map((item) => `<tr><th>${escapeHtml(item.name)}</th><td>${escapeHtml(item.category)}</td><td>${escapeHtml(item.operation)}</td><td>${escapeHtml(item.compatibility)}</td><td>${escapeHtml(item.availability)}</td><td>${escapeHtml(item.nativeDefault)}</td><td>${escapeHtml(item.mlbenchDefault)}</td><td>${escapeHtml(item.cost)}</td><td><span class="status-pill support-red">Unsupported / educational only</span></td><td><a href="${escapeHtml(item.reference)}" target="_blank" rel="noopener noreferrer">Reference</a></td></tr>`).join("");
  const references = article.references.map((url) => `<li><a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(new URL(url).hostname)}</a></li>`).join("");
  return `<section class="supervised-article-details"><h6>Independent scientific article</h6><dl><dt>Scientific definition</dt><dd>${escapeHtml(article.definition)}</dd><dt>Formulation</dt><dd><code>${escapeHtml(article.formulation)}</code></dd><dt>Symbols</dt><dd>${escapeHtml(article.symbols)}</dd><dt>Objective / learning principle</dt><dd>${escapeHtml(article.objective)}</dd><dt>Training</dt><dd>${escapeHtml(article.training)}</dd><dt>Prediction</dt><dd>${escapeHtml(article.prediction)}</dd><dt>Worked numerical example</dt><dd>${escapeHtml(article.workedExample)}</dd><dt>Assumptions and data requirements</dt><dd>${escapeHtml(article.assumptions)}</dd><dt>Advantages</dt><dd>${escapeHtml(article.strengths)}</dd><dt>Limitations</dt><dd>${escapeHtml(article.limitations)}</dd><dt>Computational complexity</dt><dd>${escapeHtml(article.complexity)}</dd><dt>Preprocessing</dt><dd>${escapeHtml(article.preprocessing)}</dd><dt>Evaluation and interpretation</dt><dd>${escapeHtml(article.evaluation)}</dd><dt>Library implementations</dt><dd>${article.implementations.map(escapeHtml).join(" ")}</dd></dl>${options ? `<h6>Variants and option-level support</h6><div class="table-scroll"><table class="supervised-option-table"><thead><tr><th>Option</th><th>Scientific category</th><th>Purpose</th><th>Compatibility</th><th>Native availability</th><th>Native default</th><th>MLBench default</th><th>Cost</th><th>MLBench support</th><th>Reference</th></tr></thead><tbody>${options}</tbody></table></div>` : ""}${references ? `<details><summary>Scientific and official references</summary><ul>${references}</ul></details>` : ""}</section>`;
}

function scientificOptionsHtml(record) {
  if (!record?.optionGroups?.length) return "";
  return `<section class="scientific-option-groups"><h4>Scientific option categories</h4>${record.optionGroups.map((group) => `<details class="scientific-option-group"><summary>${escapeHtml(group.category)} · <code>${escapeHtml(group.parameter)}</code><span class="status-pill ${group.supportStatus === "supported" ? "support-green" : "support-red"}">${group.supportStatus === "supported" ? "MLBench parameter exposed" : "Educational only"}</span></summary><p>${escapeHtml(group.principle)}</p><p><strong>Compatibility:</strong> ${escapeHtml(group.compatibility)}</p><p><strong>Native:</strong> ${escapeHtml(group.library)} ${escapeHtml(group.version)} · constructor default/behavior: <code>${escapeHtml(formatKnowledgeValue(group.nativeDefault))}</code></p><p><strong>MLBench effective default:</strong> ${group.effectiveDefault === undefined ? "Parameter is not exposed" : `<code>${escapeHtml(formatKnowledgeValue(group.effectiveDefault))}</code>`}</p><ul>${group.values.map((item) => `<li><code>${escapeHtml(item.value)}</code> <span class="status-pill ${item.supportStatus === "supported" ? "support-green" : "support-red"}">${item.supportStatus === "supported" ? "supported" : "unsupported"}</span></li>`).join("")}</ul><p><strong>References:</strong> ${(group.references || [group.reference]).map((url) => `<a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer">scikit-learn 1.10.0</a>`).join(" · ")}</p></details>`).join("")}</section>`;
}

function encyclopediaEntryHtml(section, group, entry) {
  const status = encyclopediaStatus(entry);
  const id = `${section.id}-${encyclopediaSlug(group.name)}-${encyclopediaSlug(entry.name)}`;
  const familyId = `encyclopedia-family-${section.id}-${encyclopediaSlug(group.name)}`;
  const related = String(group.related || "").split(",").map((name) => name.trim()).filter(Boolean).map((name) => {
    const match = encyclopediaTopicLookup.get(name.toLowerCase());
    return match ? `<a href="#encyclopedia-topic-${escapeHtml(match.id)}">${escapeHtml(name)}</a>` : escapeHtml(name);
  }).join(", ");
  const refs = [...new Set([...(entry.references || []), ...(group.references || [])])];
  const refHtml = refs.map((url) => `<li><a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(new URL(url).hostname)}</a></li>`).join("");
  const aliasHtml = entry.aliases?.length ? `<p><strong>Aliases:</strong> ${entry.aliases.map(escapeHtml).join(", ")}</p>` : "";
  const optionRecord = canonicalCatalog.find((item) => item.runtimeId === entry.runtime_id);
  const scientificOptions = scientificOptionsHtml(optionRecord);
  const registry = entry.runtime_id ? `<p><strong>MLBench executable:</strong> <a href="#algorithm/${escapeHtml(entry.runtime_id)}">Open discovered estimator</a></p><p><strong>Configuration reference:</strong> the executable card is the source of truth for the installed constructor, native/discovery default values, supported options and declared restrictions. Educational descriptions do not override that live schema.</p>` : `<p><strong>MLBench usage:</strong> educational reference only; this entry has no executable registry ID and cannot be selected, configured, or run in benchmark workflows. Consult the linked external implementation documentation for its own API and requirements.</p>`;
  return `<details class="encyclopedia-entry" id="encyclopedia-topic-${escapeHtml(id)}" data-encyclopedia-entry data-kind="${escapeHtml(entry.kind)}" data-status="${escapeHtml(entry.support_status)}" data-library-text="${escapeHtml(`${entry.implementation} ${entry.library_availability}`.toLowerCase())}"><summary><span>${escapeHtml(entry.name)}</span><span class="status-pill ${status.className}">${escapeHtml(status.label)}</span></summary><div class="encyclopedia-body"><nav class="knowledge-breadcrumb" aria-label="Knowledge hierarchy"><a href="#encyclopedia-${escapeHtml(section.id)}">${escapeHtml(section.title)}</a><span aria-hidden="true">›</span><a href="#${escapeHtml(familyId)}">${escapeHtml(group.name)}</a><span aria-hidden="true">›</span><span>${escapeHtml(entry.name)}</span></nav><p><strong>Category and family:</strong> ${escapeHtml(section.title)} → ${escapeHtml(group.name)} · ${escapeHtml(entry.kind)}</p>${aliasHtml}<p><strong>Purpose:</strong> ${escapeHtml(entry.description || group.purpose)}</p>${supervisedArticleDetails(entry.article)}${scientificOptions}<p><strong>Mathematical foundation:</strong> <code>${escapeHtml(group.math)}</code></p><p><strong>Operating principle:</strong> ${escapeHtml(group.process)}</p><p><strong>Assumptions:</strong> ${escapeHtml(group.assumptions)}</p><p><strong>Variants and options:</strong> ${escapeHtml(entry.variants)}</p><p><strong>Objective:</strong> ${escapeHtml(entry.objective)}</p><p><strong>Complexity:</strong> ${escapeHtml(group.complexity)}</p><p><strong>Suitable use:</strong> ${escapeHtml(group.strengths)}</p><p><strong>Avoid / caution:</strong> ${escapeHtml(group.limits)}</p><p><strong>Input requirements:</strong> ${escapeHtml(group.inputs)}</p><p><strong>Practical example:</strong> ${escapeHtml(group.example)}</p><p><strong>Relevant visual explanations:</strong> <a href="#demoSection">local interactive demonstrations</a> and <a href="#visualGuideSection">visual workflow guides</a> (illustrative; no model is fitted).</p><p><strong>Related topics:</strong> ${related || escapeHtml(group.related)}</p><p><strong>Implementation and availability:</strong> ${escapeHtml(entry.implementation)} Availability: ${escapeHtml(entry.library_availability)}.</p>${registry}<p><strong>Computational cost:</strong> ${escapeHtml(entry.cost)} Family context: ${escapeHtml(group.complexity)}</p>${refHtml ? `<details><summary>Official and scientific references</summary><ul>${refHtml}</ul></details>` : ""}</div></details>`;
}

function updateEncyclopediaFilters() {
  if (!encyclopediaSections.length) return;
  const categorySelect = $("#encyclopediaCategoryFilter");
  const category = categorySelect.value;
  categorySelect.innerHTML = `<option value="">All categories A–S</option>${encyclopediaSections.map((item) => `<option value="${escapeHtml(item.id)}">${escapeHtml(item.letter)} · ${escapeHtml(item.title)}</option>`).join("")}`;
  if (encyclopediaSections.some((item) => item.id === category)) categorySelect.value = category;
}

function renderEncyclopedia(search = "") {
  if (!encyclopediaSections.length) return;
  const categoryFilter = $("#encyclopediaCategoryFilter").value;
  const typeFilter = $("#encyclopediaTypeFilter").value;
  const statusFilter = $("#supportFilter").value;
  const paradigmFilter = $("#paradigmFilter").value;
  const familyFilter = $("#familyFilter").value;
  const needle = search.trim().toLowerCase();
  const visibleSections = encyclopediaSections.map((part) => ({
    ...part,
    groups: part.groups.map((group) => ({ ...group, entries: group.entries.filter((entry) =>
      matchesEncyclopediaType(entry, typeFilter) && (!familyFilter || group.name === familyFilter) &&
      (!paradigmFilter || (entry.runtime_id ? canonicalCatalog.find((record) => record.runtimeId === entry.runtime_id)?.paradigm === paradigmFilter : (["classification", "regression"].includes(part.id) ? paradigmFilter === "supervised" : part.id === paradigmFilter))) &&
      (!statusFilter || statusFilter === "all" || (entry.runtime_id ? canonicalCatalog.find((record) => record.runtimeId === entry.runtime_id)?.support : entry.support_status) === statusFilter) &&
      (!needle || encyclopediaSearchText(part, group, entry).includes(needle))) })).filter((group) => group.entries.length),
  })).filter((part) => (!categoryFilter || part.id === categoryFilter) && part.groups.length).sort((a, b) => a.letter.localeCompare(b.letter));
  $("#encyclopediaNavigation").innerHTML = (visibleSections.length ? visibleSections : [...encyclopediaSections].sort((a, b) => a.letter.localeCompare(b.letter))).map((part) => `<a href="#encyclopedia-${escapeHtml(part.id)}">${escapeHtml(part.letter)} · ${escapeHtml(part.title)}</a>`).join("");
  const expandFamilies = Boolean(needle || typeFilter || (statusFilter && statusFilter !== "all"));
  $("#encyclopediaList").innerHTML = visibleSections.map((part) => `<section class="encyclopedia-category" id="encyclopedia-${escapeHtml(part.id)}"><h3><span>${escapeHtml(part.letter)}.</span> ${escapeHtml(part.title)}</h3><p>${escapeHtml(part.summary)}</p>${part.groups.map((group) => `<details class="encyclopedia-family" id="encyclopedia-family-${escapeHtml(part.id)}-${escapeHtml(encyclopediaSlug(group.name))}" ${expandFamilies ? "open" : ""}><summary>${escapeHtml(group.name)} <small>${group.entries.length} topics</small></summary><div class="encyclopedia-family-summary"><p><strong>Definition:</strong> ${escapeHtml(group.purpose)}</p><p><strong>Assumptions:</strong> ${escapeHtml(group.assumptions)}</p><p><strong>Complexity:</strong> ${escapeHtml(group.complexity)}</p></div><div class="encyclopedia-entry-grid">${group.entries.map((entry) => encyclopediaEntryHtml(part, group, entry)).join("")}</div></details>`).join("")}</section>`).join("") || `<p class="empty">No encyclopedia topic matches these filters.</p>`;
  const counts = knowledgeCatalogCounts(canonicalCatalog, state.registryCount);
  const visibleCount = visibleSections.reduce((sum, part) => sum + part.groups.reduce((n, group) => n + group.entries.length, 0), 0);
  $("#encyclopediaCount").textContent = `${counts.registered} registered · ${counts.selectable} selectable · ${counts.independentArticles} independent articles · ${counts.educationalOnly} educational-only algorithms · ${visibleCount} encyclopedia results`;
}

function updateFamilyFilter() {
  const select = $("#familyFilter");
  const current = select.value;
  const families = [...new Set([...canonicalCatalog.map((record) => record.family), ...state.catalog.map(familyLabel)])].sort((a, b) => a.localeCompare(b));
  select.innerHTML = `<option value="">All families</option>${families.map((name) => `<option value="${escapeHtml(name)}">${escapeHtml(name)}</option>`).join("")}`;
  if (families.includes(current)) select.value = current;
}

function parameterHtml(item) {
  const values = item.parameters || item.default_parameters || {};
  const schemas = item.parameter_schema || {};
  const names = new Set([...Object.keys(values), ...Object.keys(schemas)]);
  if (!names.size) return `<p>No user-facing parameters are declared for this algorithm.</p>`;
  return `<div class="parameter-list">${Array.from(names, (name) => {
    const schema = schemas[name] || {};
    const defaultInfo = parameterDefaultDisclosure(item, name);
    const value = Object.hasOwn(values, name) ? defaultInfo.value : (schema.required ? "required" : "not declared");
    const options = parameterOptionRecords(schema);
    const conditions = [schema.requires ? `requires ${JSON.stringify(schema.requires)}` : "", schema.requires_any ? `requires any ${JSON.stringify(schema.requires_any)}` : "", schema.restriction_reason || ""].filter(Boolean).join(" · ");
    const range = [schema.minimum !== undefined ? `min ${schema.minimum}${schema.exclusive_minimum ? " exclusive" : ""}` : "", schema.maximum !== undefined ? `max ${schema.maximum}${schema.exclusive_maximum ? " exclusive" : ""}` : "", schema.nullable ? "None allowed" : ""].filter(Boolean).join(" · ");
    const parameterStatus = schema.restriction_reason || schema.restricted_options?.length || schema.requires || schema.requires_any ? "supported with restrictions" : "supported";
    const css = parameterStatus === "supported with restrictions" ? "support-amber" : "support-green";
    const optionRows = options.map(({ value: option, status, description }) => {
      const statusClass = status === "deprecated" ? "support-gray" : status === "unsupported" ? "support-red" : status === "supported with restrictions" || status === "not applicable" ? "support-amber" : "support-green";
      return `<tr><th scope="row"><code>${escapeHtml(formatKnowledgeValue(option))}</code></th><td><span class="status-pill ${statusClass}">${escapeHtml(status)}</span></td><td>${escapeHtml(description)}</td></tr>`;
    }).join("");
    const domain = range || (options.length ? "Declared discrete values" : "No finite option set is declared; consult the type and conditional constraints.");
    return `<details class="parameter"><summary><code>${escapeHtml(name)}</code><span class="status-pill ${css}">${escapeHtml(parameterStatus)}</span><small>${escapeHtml(defaultInfo.effectiveLabel)}: ${escapeHtml(value)}</small></summary><div class="parameter-details"><p><strong>Native constructor default:</strong> ${escapeHtml(defaultInfo.nativeLabel)}</p><p><strong>Type and MLBench value domain:</strong> ${escapeHtml(schema.type || typeof values[name] || "not declared")}${domain ? ` · ${escapeHtml(domain)}` : ""}</p>${conditions ? `<p><strong>Compatibility / MLBench restriction:</strong> ${escapeHtml(conditions)}</p>` : ""}<p>${escapeHtml(parameterExplanation(name, schema))}</p>${optionRows ? `<table class="parameter-options"><thead><tr><th>Value</th><th>MLBench status</th><th>Compatibility and support reason</th></tr></thead><tbody>${optionRows}</tbody></table>` : `<p class="muted">No discrete options apply to this parameter.</p>`}</div></details>`;
  }).join("")}</div>`;
}

function educationalHtml(item) {
  const status = item.support_status || "unsupported";
  const statusMetadata = knowledgeSupportStatuses[status] || knowledgeSupportStatuses.unsupported;
  const label = statusMetadata.label;
  const supportClass = statusMetadata.className;
  const refs = (item.references || []).map((reference) => `<li><a href="${escapeHtml(reference)}" target="_blank" rel="noopener noreferrer">${escapeHtml(reference)}</a></li>`).join("");
  const registryLink = item.registry_id ? `<p><a href="#algorithm/${escapeHtml(item.registry_id)}">Open the implemented registry entry</a></p>` : "";
  const reasonLabel = status === "supported" ? "MLBench status:" : "Why unavailable here:";
  return `<details class="educational-entry" data-educational-entry data-support="${escapeHtml(status)}"><summary><span>${escapeHtml(item.official_name || item.name)}</span><span class="status-pill ${supportClass}">${escapeHtml(label)}</span></summary><div><p>${escapeHtml(item.explanation)}</p><p><strong>Implementation/library:</strong> ${escapeHtml(item.implementation)}</p><p><strong>${reasonLabel}</strong> ${escapeHtml(item.reason)}</p>${registryLink}${refs ? `<details><summary>Reliable references</summary><ul class="reference-list">${refs}</ul></details>` : ""}</div></details>`;
}

function articleBodyHtml(item) {
  const canonical = canonicalCatalog.find((record) => record.runtimeId === item.id);
  const topic = canonical?.articleContent;
  if (!topic) return "";
  const meta = item.implementation_metadata || {};
  const implementation = meta.implementation === "custom" ? "Custom MLBench implementation" : "Native library implementation";
  const title = item.variant_name || item.name || item.id;
  const referenceItems = [...topic.references];
  const nativeReference = nativeEstimatorReference(meta);
  if (nativeReference) referenceItems.unshift(nativeReference);
  const references = referenceItems.map((reference) => /^https?:/.test(reference)
    ? `<li><a href="${escapeHtml(reference)}" target="_blank" rel="noreferrer">${escapeHtml(reference)}</a></li>`
    : `<li>${escapeHtml(reference)}</li>`).join("");
  const symbols = topic.symbols;
  const symbolDefinitions = symbols
    ? `<p><strong>Symbol definitions:</strong> ${escapeHtml(symbols)}</p>`
    : "";
  const workedExample = topic.workedExample || topic.example;
  const scientificFamily = topic.scientificFamily
    ? `<p><strong>Scientific family:</strong> ${escapeHtml(topic.scientificFamily)}</p>`
    : "";
  const beginner = `<p>${escapeHtml(topic.beginner)}</p><p><strong>Good fit:</strong> ${escapeHtml(topic.suitable)}</p><p><strong>Small worked example:</strong> ${escapeHtml(workedExample)}</p><p><strong>Common mistake:</strong> ${escapeHtml(topic.mistakes[0])}</p>`;
  const advanced = `<p>${escapeHtml(topic.advanced)}</p><p class="math">${escapeHtml(topic.math)}</p>${symbolDefinitions}<p><strong>Objective / loss:</strong> ${escapeHtml(topic.objective)}</p><h4>Workflow</h4><ol>${topic.workflow.map((step) => `<li>${escapeHtml(step)}</li>`).join("")}</ol><h4>Assumptions</h4><ul>${topic.assumptions.map((value) => `<li>${escapeHtml(value)}</li>`).join("")}</ul><h4>Tradeoffs and use</h4><p><strong>Advantages:</strong> ${topic.pros.map(escapeHtml).join(" ")}</p><p><strong>Limitations:</strong> ${topic.cons.map(escapeHtml).join(" ")}</p><p><strong>Suitable:</strong> ${escapeHtml(topic.suitable)}</p><p><strong>Not suitable:</strong> ${escapeHtml(topic.unsuitable)}</p><p><strong>Scaling:</strong> ${escapeHtml(topic.scaling)}</p><p><strong>Missing values:</strong> ${escapeHtml(topic.missing)}</p><p><strong>Categorical inputs:</strong> ${escapeHtml(topic.categorical)}</p><p><strong>Complexity:</strong> ${escapeHtml(topic.complexity)}</p><h4>Common mistakes</h4><ul>${topic.mistakes.map((value) => `<li>${escapeHtml(value)}</li>`).join("")}</ul>`;
  const provenance = [implementation, meta.library, meta.module && meta.class ? `${meta.module}.${meta.class}` : ""].filter(Boolean).map(escapeHtml).join(" · ");
  const supportedTasks = Array.isArray(item.supported_tasks) ? item.supported_tasks : [];
  const taskContract = supportedTasks.length ? `<p><strong>Discovered supported task contracts:</strong> ${supportedTasks.map(escapeHtml).join(", ")}</p>` : "";
  const crossReferences = canonicalCatalog.find((record) => record.runtimeId === item.id)?.crossReferences || [];
  const crossReferenceHtml = crossReferences.length ? `<details class="article-cross-references"><summary>Related educational records</summary><ul>${crossReferences.map((entry) => `<li><strong>${escapeHtml(entry.name)}:</strong> ${escapeHtml(entry.explanation)} ${entry.references?.[0] ? `<a href="${escapeHtml(entry.references[0])}" target="_blank" rel="noopener noreferrer">Reference</a>` : ""}</li>`).join("")}</ul></details>` : "";
  const costMetadata = item.cost_metadata || {};
  const paradigm = item.paradigm || item.learning_paradigm || "supervised";
  const category = categoryLabel(item.category || item.task_type, paradigm);
  const task = item.task_type || item.category || "learning";
  const dataContract = task === "classification" ? "Assign the categorical target and verify that the selected training partition contains the required classes." : task === "regression" ? "Assign a finite numeric target; estimator-specific shape, sign, and sample constraints remain in its Configure help." : task === "value_based" ? "Configure the supported environment and bounded episode/step controls; this paradigm does not use a tabular target column." : task === "self_training" || paradigm === "semi_supervised" ? "Provide features and the intended partially labeled target representation; keep any label mask aligned with the selected rows." : "Select the feature columns required by the estimator. A target is optional unless an evaluation or comparison workflow explicitly needs reference labels.";
  const costGuide = costMetadata.requires_workload_confirmation ? "The configuration requires the existing explicit, configuration-bound workload confirmation and remains subject to server limits." : costMetadata.level && costMetadata.level !== "ordinary" ? "Review the displayed configuration/data-dependent cost warning; server-side resource guards remain authoritative." : "No elevated cost warning is declared for the current default; workload still depends on data and evaluation settings.";
  const usage = `<section class="mlbench-usage"><h4>How to use in MLBench</h4><p><strong>Selection path:</strong> ${escapeHtml(paradigm.replaceAll("_", " "))} → ${escapeHtml(category)} → ${escapeHtml(familyLabel(item))} → ${escapeHtml(title)}. Select the entry from its family menu; the available Configure fields and variants come from the live registry record.</p><p><strong>Data and target:</strong> ${escapeHtml(dataContract)}</p><p><strong>Preprocessing and evaluation:</strong> Use the dataset-role and preprocessing controls on the relevant learning page. Choose only evaluation options presented as compatible there; learned preprocessing stays inside applicable training folds.</p><p><strong>Cost and execution:</strong> ${escapeHtml(costGuide)} Run from the originating learning page to keep progress and results with that experiment.</p><p><strong>Interpretation:</strong> Read the metrics for the selected task and evaluation method; open retained fitted inspection or dashboard actions when offered for this result. These views reuse recorded results/artifacts and do not imply a new fit.</p><p><strong>Export:</strong> Use the originating result page's available result/configuration export or generated Python action. Artifact export and prediction are offered only where the selected implementation supports them.</p></section>`;
  const costDetail = costMetadata.level && costMetadata.level !== "ordinary"
    ? `<h4>Computational cost and restrictions</h4><p>${escapeHtml(costMetadata.explanation || "Cost depends on the active data and configuration.")}${costMetadata.warning_fit_units ? ` Warning threshold: ${escapeHtml(costMetadata.warning_fit_units)} estimator-fit units; this is an estimate, not a measured fit-call count.` : ""}${costMetadata.requires_workload_confirmation ? " Explicit workload confirmation and server hard limits apply." : ""}</p>`
    : "<p><strong>Computational cost:</strong> ordinary baseline metadata; actual work still depends on data size, evaluation and configuration.</p>";
  const parameters = state.mode === "advanced"
    ? `<h4>Parameters and native variants</h4>${parameterHtml(item)}`
    : `<details><summary>Show schema parameters and defaults</summary>${parameterHtml(item)}</details>`;
  const cost = item.cost_metadata || {};
  const deprecated = item.status === "deprecated" || item.implementation_status === "deprecated";
  const supportState = algorithmSupportStatus(item);
  const restricted = supportState === "restricted";
  const support = deprecated
    ? `<p class="support-status support-gray"><strong>Deprecated:</strong> verify migration guidance before using a saved legacy result.</p>`
      : restricted
      ? `<p class="support-status support-amber"><strong>Supported with restrictions:</strong> ${escapeHtml(item.availability_reason || item.resource_warning || "Review the discovery restrictions before use.")}</p>`
      : `<p class="support-status support-green"><strong>Supported:</strong> this selectable implementation is available under the current app contract and applicable validation/resource limits.</p>`;
  return `<p class="article-breadcrumb"><strong>Scientific hierarchy:</strong> ${escapeHtml(paradigm.replaceAll("_", " "))} → ${escapeHtml(category)} → ${escapeHtml(familyLabel(item))} → ${escapeHtml(title)} → library implementation / options</p>${support}${scientificFamily}${state.mode === "beginner" ? beginner : advanced}<h4>Implementation provenance</h4><p class="provenance">${provenance}</p><p>MLBench effective defaults and accepted options below come from live discovery. They are not treated as native constructor defaults. Any difference caused by a documented safety or reproducibility override must be checked against the linked installed class API; unverified native values are labelled as such.</p>${taskContract}${costDetail}${parameters}${scientificOptionsHtml(canonical)}${crossReferenceHtml}${usage}${references ? `<h4>References and documentation</h4><ul class="reference-list">${references}</ul>` : ""}<p><a href="#demoSection">See browser illustrations</a></p>`;
}

function articleHtml(item) {
  const title = item.variant_name || item.name || item.id;
  const paradigm = (item.paradigm || item.learning_paradigm || "supervised").replaceAll("_", "-");
  const level = algorithmDifficulty[item.id] || "beginner";
  const deprecated = item.status === "deprecated" || item.implementation_status === "deprecated";
  const supportState = algorithmSupportStatus(item);
  const guarded = item.cost_metadata && (item.cost_metadata.level !== "ordinary" || item.cost_metadata.requires_workload_confirmation);
  const stateBadge = supportState === "deprecated" ? `<span class="status-pill support-gray">Deprecated</span>` : supportState === "unsupported" ? `<span class="status-pill support-red">Unsupported</span>` : supportState === "restricted" ? `<span class="status-pill support-amber">Restricted</span>` : `<span class="status-pill support-green">Supported</span>`;
  const costBadge = guarded ? `<span class="status-pill support-amber">Cost varies by configuration</span>` : "";
  return `<details class="card" id="algorithm-${escapeHtml(item.id)}" data-algorithm-card data-id="${escapeHtml(item.id)}" data-paradigm="${escapeHtml(paradigm)}" data-family="${escapeHtml(familyLabel(item))}" data-difficulty="${escapeHtml(level)}"><summary><span class="card-title">${escapeHtml(title)}</span>${stateBadge}${costBadge}<p class="card-meta">${escapeHtml(familyLabel(item))} · ${escapeHtml(item.category || item.task_type || "algorithm")} · ${escapeHtml(paradigm)} · ${escapeHtml(level)}</p></summary><div class="card-body" data-lazy-body></div></details>`;
}

function hydrateDetails(details) {
  if (!details?.open) return;
  const body = details.querySelector("[data-lazy-body]");
  if (!body || body.dataset.loaded) return;
  const algorithmId = details.dataset.id;
  const item = algorithmId ? state.catalog.find((algorithm) => algorithm.id === algorithmId) : null;
  if (item) body.innerHTML = articleBodyHtml(item);
  body.dataset.loaded = "true";
}

function renderAlgorithms() {
  const search = $("#knowledgeSearch").value.trim().toLowerCase();
  const paradigm = $("#paradigmFilter").value;
  const family = $("#familyFilter").value;
  const difficulty = $("#difficultyFilter").value;
  const topicFilter = $("#topicFilter").value;
  const selectedStatus = $("#supportFilter").value;
  const matchesBase = (item) => (!paradigm || (item.paradigm || item.learning_paradigm) === paradigm) &&
    (!family || familyLabel(item) === family) &&
    (!topicFilter || topicFilter === "algorithm");
  const visible = state.catalog.filter((item) => matchesBase(item) && (!search || algorithmSearchText(item).includes(search)) &&
    (!difficulty || algorithmDifficulty[item.id] === difficulty) && matchesSupportFilter(item, selectedStatus));
  const canonicalEducational = canonicalCatalog.filter((record) => ["educational", "option"].includes(record.kind)).map((record) => ({
    id: record.educationalId, name: record.name, official_name: record.name, paradigm: record.paradigm, category: record.task, kind: record.article.kind,
    family_name: record.family, support_status: record.support, explanation: record.article.description || record.article.explanation || record.article.article?.definition || "",
    implementation: record.implementations.join(" · "), reason: record.article.article?.reason || "Educational reference only; no executable registry record.",
    references: record.article.references || [],
  }));
  const filteredCanonical = canonicalCatalog.filter((record) => record.kind === "runtime" && visible.some((item) => item.id === record.runtimeId));
  const visibleEducational = canonicalEducational.filter((item) => (!paradigm || item.paradigm === paradigm) && (!family || item.family_name === family) &&
    (!difficulty || difficulty === "advanced") && (!search || entrySearchText(item).includes(search)) &&
    (!selectedStatus || selectedStatus === "all" || item.support_status === selectedStatus));
  const hierarchy = groupKnowledgeCatalog(filteredCanonical.map((record) => ({ ...record.registry, family_name: record.family })), visibleEducational);
  $("#algorithmList").innerHTML = hierarchy.map((category) => `<details class="knowledge-category" ${search ? "open" : ""}><summary><strong>${escapeHtml(category.paradigm.replaceAll("_", " "))}</strong> → ${escapeHtml(categoryLabel(category.category, category.paradigm))}<small>${category.families.reduce((n, group) => n + group.algorithms.length + group.educational.length, 0)} descendants</small></summary>${category.families.map((group) => {
    const algorithms = group.algorithms.length ? `<div class="knowledge-estimators">${group.algorithms.map(articleHtml).join("")}</div>` : "";
    const educationalAlgorithms = group.educational.filter((item) => item.kind !== "option");
    const options = group.educational.filter((item) => item.kind === "option");
    const references = educationalAlgorithms.length ? `<div class="educational-list">${educationalAlgorithms.map(educationalHtml).join("")}</div>` : "";
    const optionBranch = options.length ? `<details class="taxonomy-options" ${search ? "open" : ""}><summary>Scientific options <small>${options.length}</small></summary><div class="educational-list">${options.map(educationalHtml).join("")}</div></details>` : "";
    return `<details class="knowledge-family" ${search ? "open" : ""}><summary>${escapeHtml(group.name)} <small>${group.algorithms.length + educationalAlgorithms.length + options.length} records</small></summary>${algorithms}${references}${optionBranch}</details>`;
  }).join("")}</details>`).join("") || `<p class="empty">No algorithm or option matches these filters. Try clearing a filter or search term.</p>`;
  renderEncyclopedia(search);
  if (topicFilter && topicFilter !== "algorithm") $("#algorithmSection").hidden = true;
  for (const id of ["guideSection", "demoSection", "datasetSection", "visualGuideSection", "libraryDirectorySection", "learningPathSection", "comparisonSection", "unimplementedSection"]) {
    const section = document.getElementById(id);
    if (section) section.hidden = false;
  }
}

function bindControls() {
  const renderAndLoadDetails = (event) => {
    renderAlgorithms();
    if (!encyclopediaSections.length && (event.currentTarget.id.startsWith("encyclopedia") || event.currentTarget.id === "knowledgeSearch")) void ensureEncyclopedia();
  };
  for (const selector of ["#knowledgeSearch", "#paradigmFilter", "#familyFilter", "#topicFilter", "#difficultyFilter", "#supportFilter", "#encyclopediaCategoryFilter", "#encyclopediaTypeFilter"]) $(selector).addEventListener("input", renderAndLoadDetails);
  for (const selector of ["#difficultyFilter", "#supportFilter", "#encyclopediaCategoryFilter", "#encyclopediaTypeFilter"]) $(selector).addEventListener("change", renderAndLoadDetails);
  document.querySelectorAll("[data-mode]").forEach((button) => button.addEventListener("click", () => {
    state.mode = button.dataset.mode;
    document.querySelectorAll("[data-mode]").forEach((item) => item.setAttribute("aria-pressed", String(item === button)));
    renderAlgorithms();
  }));
  document.querySelectorAll("[data-knowledge-view]").forEach((button) => button.addEventListener("click", () => {
    const taxonomy = button.dataset.knowledgeView === "taxonomy";
    $("#encyclopediaNavigation").hidden = taxonomy;
    $("#encyclopediaList").hidden = taxonomy;
    $("#algorithmSection").hidden = !taxonomy;
    document.querySelectorAll("[data-knowledge-view]").forEach((tab) => tab.setAttribute("aria-selected", String(tab === button)));
  }));
  $("#taxonomyExpandAll").addEventListener("click", () => document.querySelectorAll("#algorithmList details").forEach((branch) => { branch.open = true; }));
  $("#taxonomyCollapseAll").addEventListener("click", () => document.querySelectorAll("#algorithmList details").forEach((branch) => { branch.open = false; }));
  $("#algorithmList").addEventListener("toggle", (event) => hydrateDetails(event.target), true);
  window.addEventListener("hashchange", openHashTarget);
}

async function openHashTarget() {
  const hash = decodeURIComponent(location.hash.slice(1));
  if (hash.startsWith("algorithm/")) {
    const id = hash.slice("algorithm/".length);
    const card = document.getElementById(`algorithm-${id}`);
    if (card) { card.open = true; hydrateDetails(card); card.scrollIntoView({ block: "start", behavior: "smooth" }); }
  } else if (hash.startsWith("topic/")) {
    const key = hash.slice("topic/".length);
    const section = document.getElementById(`topic-${key}`);
    if (section) { section.open = true; hydrateDetails(section); section.scrollIntoView({ block: "start", behavior: "smooth" }); }
    else if (legacyGuideDestinations.has(hash)) location.assign(legacyGuideDestinations.get(hash));
  } else if (hash.startsWith("encyclopedia-topic-")) {
    await ensureEncyclopedia();
    const target = document.getElementById(hash);
    if (target) { target.open = true; target.closest(".encyclopedia-family")?.setAttribute("open", ""); target.scrollIntoView({ block: "start", behavior: "smooth" }); }
    else if (legacyResourceDestinations.has(hash)) {
      const destination = legacyResourceDestinations.get(hash);
      location.assign(destination.includes("#") ? destination : `${destination}#${encodeURIComponent(hash)}`);
    }
  } else if (hash.startsWith("encyclopedia-")) {
    await ensureEncyclopedia();
    const target = document.getElementById(hash);
    if (target) target.scrollIntoView({ block: "start", behavior: "smooth" });
    else if (legacyResourceDestinations.has(hash)) location.assign(legacyResourceDestinations.get(hash));
  }
}

async function initialize() {
  const cachedCatalog = readCatalog();
  const cachedRegistryCount = readRegistryCount();
  state.installedVersions = readInstalledVersions();
  state.registryCount = cachedRegistryCount ?? cachedCatalog.length;
  state.catalog = selectableAlgorithms(cachedCatalog);
  let discoveryError = null;
  if (!state.catalog.length || cachedRegistryCount === null || !knowledgeCatalogIsFresh(readCatalogUpdatedAt()) || knowledgeCatalogNeedsNativeDefaultRefresh(cachedCatalog)) {
    try {
      const discovery = await fetchAlgorithms();
      state.registryCount = Array.isArray(discovery.algorithms) ? discovery.algorithms.length : state.catalog.length;
      state.catalog = selectableAlgorithms(discovery.algorithms);
      state.installedVersions = discovery.installed_versions || {};
    }
    catch (error) { discoveryError = error; }
  }
  if (!Object.keys(state.installedVersions).length) state.installedVersions = Object.assign({}, ...state.catalog.map((item) => item.implementation_metadata?.installed_versions || {}));
  const coverage = validateKnowledgeCoverage(state.catalog);
  const status = $("#coverageStatus");
  if (!state.catalog.length) {
    status.textContent = "No algorithm catalog was passed from the benchmark page. Open Knowledge Center from MLBench after its existing discovery request; the guides and demonstrations remain available here.";
    $("#catalogNotice").hidden = false;
    $("#catalogNotice").textContent = "Algorithm entries are populated from the app's existing discovery response. No fallback registry or additional API request is used.";
  } else if (!coverage.ok) {
    status.textContent = `Catalog coverage check: ${coverage.total} selectable algorithms; missing guides: ${coverage.missing.join(", ") || "none"}; obsolete guide IDs: ${coverage.unknown.join(", ") || "none"}; duplicate topic IDs: ${coverage.duplicates.join(", ") || "none"}.`;
    $("#catalogNotice").hidden = false;
    $("#catalogNotice").textContent = "The registry and educational topic map differ. See the coverage details above before relying on full coverage.";
  } else {
    status.textContent = `${coverage.total} selectable algorithms covered · aliases reuse their canonical topic · Knowledge Center v${KNOWLEDGE_VERSION}.`;
  }
  if (discoveryError) {
    $("#catalogNotice").hidden = false;
    $("#catalogNotice").textContent = `Could not refresh the algorithm snapshot (${discoveryError.message || "discovery request failed"}). ${state.catalog.length ? "Showing the saved snapshot; its age or coverage should be treated as unverified." : "Algorithm guides remain unavailable until discovery succeeds."}`;
  }
  updateFamilyFilter();
  bindControls();
  renderAlgorithms();
  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver((entries) => {
      if (entries.some((entry) => entry.isIntersecting)) {
        observer.disconnect();
        void ensureEncyclopedia();
      }
    }, { rootMargin: "700px 0px" });
    observer.observe($("#encyclopediaSection"));
  } else {
    void ensureEncyclopedia();
  }
  openHashTarget();
}

initialize();
