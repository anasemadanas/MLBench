import {
  KNOWLEDGE_VERSION, algorithmTopics, algorithmDifficulty, topics,
  nativeEstimatorReference, formatKnowledgeValue, parameterDefaultDisclosure, knowledgeCatalogNeedsNativeDefaultRefresh,
  classificationSymbolDefinitions, classificationWorkedExamples,
  selectableAlgorithms, validateKnowledgeCoverage, parameterExplanation, knowledgeCatalogIsFresh,
  algorithmSupportStatus,
  parameterOptionDescription, parameterOptionStatus, parameterOptionRecords, educationalEntries, unimplementedReferences, matchesSupportFilter, knowledgeSupportStatuses,
  renderKnowledgeEntryHtml, renderLegacyKnowledgeSources,
  highlightKnowledgeText,
} from "./knowledge-content.mjs";
import { algorithms as fetchAlgorithms } from "./api/benchmark-api.js";
import { bindKnowledgeSearch, bindKnowledgeViewTabs, buildKnowledgeCatalog, buildKnowledgeFullTextIndex, buildKnowledgeSearchIndex, buildKnowledgeTaxonomy, catalogEncyclopediaSections, catalogTaxonomyEntries, compareKnowledgeTaxonomyChildren, knowledgeCatalogCounts, layoutKnowledgeTaxonomyGraph, projectKnowledgeTaxonomy, searchKnowledgeCatalog } from "./knowledge-catalog.mjs";
import { sharedSupervisedOptionGroups, supervisedOptionMappings } from "./supervised-options.mjs";

const $ = (selector) => document.querySelector(selector);
const escapeHtml = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const state = { catalog: [], registryCount: 0, installedVersions: {}, mode: "beginner" };
let canonicalCatalog = [];
let canonicalTaxonomy = null;
let canonicalLibraries = [];
let taxonomyNodeById = new Map();
let taxonomyRecordByIdentity = new Map();
let activeTaxonomyDomains = [];
let activeTaxonomyCategoryByKey = new Map();
let encyclopediaSections = [];
let matchesEncyclopediaType = () => true;
let encyclopediaModulePromise = null;
let knowledgeSearchIndex = new Map();
let knowledgeFullTextIndex = null;
let knowledgeFullTextIndexPromise = null;
let activeSearchMode = "quick";
let searchRequestVersion = 0;
let searchResultIds = null;
let runtimeSearchRecords = new Map();
let educationalSearchRecords = new Map();
let canonicalSearchRecords = new Map();
let sourceSearchRecords = new WeakMap();
let activeKnowledgeView = "encyclopedia";
let graphExpandedNodeIds = new Set();
let graphViewport = { x: 0, y: 0, scale: 1 };
let graphSelectedNodeId = null;
let graphMatchLimit = 40;
let graphWasRequested = false;
let graphDragging = null;
let graphPointerCleanup = null;
let graphViewportFrame = 0;
const graphLayoutCache = new Map();
let graphMatchedIdentities = [];
const graphChildLimits = new Map();
let graphOmitted = { parentId: null, count: 0 };
let graphAtVisibleLimit = false;
let registryReady = false;
let currentSearchQuery = "";
let encyclopediaEntryLookup = new Map();
let taxonomyEducationalById = new Map();
let taxonomyEducationalCatalog = [];
let preSearchExpansionSnapshot = null;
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

const categoryNames = Object.freeze({
  classification: "Classification", regression: "Regression", clustering: "Clustering",
  dimensionality_reduction: "Dimensionality Reduction", anomaly_detection: "Anomaly Detection",
  value_based: "Reinforcement Learning",
});

function categoryLabel(category, paradigm) {
  if (category === "contrastive_learning") return "Contrastive Representation Learning";
  if (["semi_supervised", "self_supervised", "reinforcement"].includes(paradigm)) return categoryNames[paradigm] || paradigm.replaceAll("_", " ");
  return categoryNames[category] || categoryNames[paradigm] || String(category || "Algorithms").replaceAll("_", " ");
}

function familyLabel(item) {
  return canonicalCatalog.find((record) => record.runtimeId === item.id)?.family || item.family_name || topics[algorithmTopics[item.id]]?.title || item.name || item.id;
}

function encyclopediaSlug(value) {
  return String(value).toLowerCase().normalize("NFKD").replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
}

function indexEncyclopediaEntries(sections) {
  encyclopediaEntryLookup = new Map();
  for (const section of sections) for (const group of section.groups) for (const entry of group.entries) {
    const id = `encyclopedia-topic-${section.id}-${encyclopediaSlug(group.name)}-${encyclopediaSlug(entry.name)}`;
    encyclopediaEntryLookup.set(id, { section, group, entry });
  }
}

let encyclopediaTopicLookup = new Map();

function encyclopediaSearchRecord(section, entry) {
  const runtimeId = entry.runtime_id || entry.runtime_ids?.[0];
  if (runtimeId && runtimeSearchRecords.has(runtimeId)) return runtimeSearchRecords.get(runtimeId);
  const articleId = entry.article?.id;
  if (articleId && educationalSearchRecords.has(articleId)) return educationalSearchRecords.get(articleId);
  return sourceSearchRecords.get(entry) || null;
}

function matchesCatalogSearch(record) {
  return !searchResultIds || Boolean(record && searchResultIds.has(record.identity));
}

async function ensureEncyclopedia() {
  if (!encyclopediaModulePromise) {
    encyclopediaModulePromise = Promise.all([import("./knowledge-encyclopedia.mjs"), import("./knowledge-libraries.mjs")]).then(([module, libraries]) => {
      canonicalLibraries = libraries.libraryEntries;
      const allSections = module.encyclopediaSections;
      const runtimeArticles = Object.fromEntries(Object.entries(algorithmTopics).map(([id, topicId]) => [id, {
        ...topics[topicId], symbols: topics[topicId].symbols || classificationSymbolDefinitions[topicId],
        workedExample: topics[topicId].workedExample || classificationWorkedExamples[topicId],
      }]));
      canonicalCatalog = buildKnowledgeCatalog(state.catalog, allSections, educationalEntries, runtimeArticles, unimplementedReferences, sharedSupervisedOptionGroups, supervisedOptionMappings);
      canonicalTaxonomy = buildKnowledgeTaxonomy(canonicalCatalog, libraries.libraryEntries);
      taxonomyNodeById = new Map(canonicalTaxonomy.nodes.map((node) => [node.id, node]));
      taxonomyRecordByIdentity = new Map(canonicalCatalog.map((record) => [record.identity, record]));
      knowledgeSearchIndex = buildKnowledgeSearchIndex(canonicalCatalog, libraries.libraryEntries);
      taxonomyEducationalCatalog = makeTaxonomyEducationalRecords(canonicalCatalog);
      registryReady = true;
      runtimeSearchRecords = new Map(canonicalCatalog.filter((record) => record.runtimeId).map((record) => [record.runtimeId, record]));
      educationalSearchRecords = new Map(canonicalCatalog.filter((record) => record.educationalId).map((record) => [record.educationalId, record]));
      canonicalSearchRecords = new Map(canonicalCatalog.map((record) => [record.identity, record]));
      sourceSearchRecords = new WeakMap(canonicalCatalog.filter((record) => record.sourceEntry && typeof record.sourceEntry === "object").map((record) => [record.sourceEntry, record]));
      encyclopediaSections = catalogEncyclopediaSections(canonicalCatalog).sort((a, b) => a.letter.localeCompare(b.letter));
      indexEncyclopediaEntries(encyclopediaSections);
      for (const section of encyclopediaSections.filter((item) => !["classification", "regression", "clustering", "representation", "anomaly", "semi", "self", "reinforcement"].includes(item.id))) {
        const destination = ["foundations", "evaluation", "optimization"].includes(section.id) ? "/mathematical-foundations.html" : "/advanced-methods.html";
        legacyResourceDestinations.set(`encyclopedia-${section.id}`, `${destination}#resource-${section.id}`);
        for (const group of section.groups) for (const entry of group.entries) {
          const id = `encyclopedia-topic-${section.id}-${encyclopediaSlug(group.name)}-${encyclopediaSlug(entry.name)}`;
          legacyResourceDestinations.set(id, destination);
          const aliases = [...(entry.legacyArticleNames || []), ...(entry.legacyArticleIds || [])];
          for (const source of entry.legacySources || []) {
            const sourceSection = source.originalSectionId || section.id;
            const sourceFamily = source.originalFamily || group.name;
            aliases.push(`encyclopedia-topic-${sourceSection}-${encyclopediaSlug(sourceFamily)}-${encyclopediaSlug(source.name)}`);
          }
          for (const alias of aliases) {
            const legacyId = alias.startsWith("encyclopedia-topic-") ? alias
              : `encyclopedia-topic-${section.id}-${encyclopediaSlug(group.name)}-${encyclopediaSlug(alias)}`;
            legacyResourceDestinations.set(legacyId, `${window.location.pathname}#${id}`);
          }
        }
        for (const group of section.groups) legacyResourceDestinations.set(`encyclopedia-family-${section.id}-${encyclopediaSlug(group.name)}`, `${destination}#resource-family-${section.id}-${encyclopediaSlug(group.name)}`);
      }
      legacyResourceDestinations.set("encyclopedia-family-optimization-search-bayesian-optimization-and-automl", "/hyperparameter-optimization.html");
      matchesEncyclopediaType = module.matchesEncyclopediaType;
      encyclopediaTopicLookup = new Map(encyclopediaSections.flatMap((part) => part.groups.flatMap((familyItem) => familyItem.entries.map((entry) => [entry.name.toLowerCase(), {
        id: `${part.id}-${encyclopediaSlug(familyItem.name)}-${encyclopediaSlug(entry.name)}`,
      }]))));
      updateEncyclopediaFilters();
      updateFamilyFilter();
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

function encyclopediaRuntimeRecords(entry) {
  const ids = [...new Set([...(entry.runtime_id ? [entry.runtime_id] : []), ...(entry.runtime_ids || [])])];
  return ids.map((id) => canonicalCatalog.find((record) => record.runtimeId === id)).filter(Boolean);
}

function encyclopediaStatus(entry) {
  const canonical = encyclopediaRuntimeRecords(entry)[0];
  const status = canonical?.support || entry.support_status;
  return knowledgeSupportStatuses[status] || knowledgeSupportStatuses.unsupported;
}

function runtimeAvailabilityLabel(record) {
  if (record.availability === "available") return "Available in this runtime";
  if (record.availability === "unavailable") return "Implemented; optional backend unavailable";
  return `Availability: ${record.availability || "unknown"}`;
}

function runtimeContractHtml(records) {
  if (!records.length) return "";
  return records.map((record) => {
    const metadata = record.registry?.implementation_metadata || {};
    const parameters = Object.entries(record.registry?.parameter_schema || {});
    const defaults = record.registry?.default_parameters || {};
    const parameterRows = parameters.map(([name, schema]) => `<tr><th><code>${escapeHtml(name)}</code></th><td>${escapeHtml(schema.type || "unspecified")}</td><td>${escapeHtml(formatKnowledgeValue(defaults[name]))}</td><td>${escapeHtml([schema.minimum !== undefined ? `min ${schema.minimum}` : "", schema.maximum !== undefined ? `max ${schema.maximum}` : "", ...(schema.options || []).map((value) => `supported: ${value}`), ...(schema.restricted_options || []).map((value) => `restricted: ${value}`), ...(schema.deprecated_options || []).map((value) => `deprecated: ${value}`), ...(schema.unsupported_options || []).map((value) => `unsupported: ${value}`)].filter(Boolean).join("; ") || schema.description || "No additional registry restriction")}</td></tr>`).join("");
    const resourceOverrides = metadata.resource_overrides || {};
    const restrictions = [record.availabilityReason, record.registry?.resource_warning,
      Object.keys(resourceOverrides).length ? `MLBench resource overrides: ${JSON.stringify(resourceOverrides)}` : null,
      ...(record.registry?.optional_dependencies || []).map((name) => `Optional backend: ${name}`)].filter(Boolean);
    return `<section class="runtime-contract" data-runtime-id="${escapeHtml(record.runtimeId)}" data-support="${escapeHtml(record.support)}" data-availability="${escapeHtml(record.availability)}"><h4>Registry implementation: ${escapeHtml(record.runtimeId)}</h4><p><strong>Support:</strong> ${escapeHtml(knowledgeSupportStatuses[record.support]?.label || record.support)} · <strong>Availability:</strong> ${escapeHtml(runtimeAvailabilityLabel(record))}</p><p><strong>Provenance:</strong> ${escapeHtml([metadata.library, metadata.class, metadata.module, ...Object.entries(metadata.installed_versions || {}).map(([name, version]) => `${name} ${version}`)].filter(Boolean).join(" · ") || "Registry implementation; detailed provenance not reported")}</p>${parameterRows.length ? `<p><strong>Exposed parameters and constraints from live registry:</strong></p><div class="table-scroll"><table class="supervised-option-table"><thead><tr><th>Parameter</th><th>Type</th><th>Default</th><th>Restrictions</th></tr></thead><tbody>${parameterRows}</tbody></table></div>` : ""}${restrictions.length ? `<p><strong>Restrictions:</strong> ${restrictions.map(escapeHtml).join("; ")}</p>` : ""}</section>`;
  }).join("");
}

function supportStatusClass(status) {
  const normalized = String(status || "not_applicable").trim().toLowerCase().replaceAll(" ", "_");
  const key = ({ partial: "partially_supported", restricted: "restricted", supported_with_restrictions: "restricted",
    unavailable: "unavailable_in_version", unavailable_in_installed_version: "unavailable_in_version" })[normalized] || normalized;
  return knowledgeSupportStatuses[key]?.className || knowledgeSupportStatuses.not_applicable.className;
}

function supervisedArticleDetails(article) {
  if (!article) return "";
  const options = article.options.map((item) => `<tr><th>${highlightKnowledgeText(item.name, currentSearchQuery)}</th><td>${highlightKnowledgeText(item.category, currentSearchQuery)}</td><td>${highlightKnowledgeText(item.operation, currentSearchQuery)}</td><td>${highlightKnowledgeText(item.compatibility, currentSearchQuery)}</td><td>${highlightKnowledgeText(item.availability, currentSearchQuery)}</td><td>${highlightKnowledgeText(item.nativeDefault, currentSearchQuery)}</td><td>${highlightKnowledgeText(item.mlbenchDefault, currentSearchQuery)}</td><td>${highlightKnowledgeText(item.cost, currentSearchQuery)}</td><td><span class="status-pill support-red">Unsupported / educational only</span></td><td><a href="${escapeHtml(item.reference)}" target="_blank" rel="noopener noreferrer">Reference</a></td></tr>`).join("");
  const references = article.references.map((url) => `<li><a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(new URL(url).hostname)}</a></li>`).join("");
  const relatedMethods = article.relatedMethods?.length ? `<dt>Related but distinct methods</dt><dd>${article.relatedMethods.map(escapeHtml).join(" ")}</dd>` : "";
  return `<section class="supervised-article-details"><h6>Independent scientific article</h6><dl><dt>Scientific definition</dt><dd>${escapeHtml(article.definition)}</dd><dt>Formulation</dt><dd><code>${escapeHtml(article.formulation)}</code></dd><dt>Symbols</dt><dd>${escapeHtml(article.symbols)}</dd><dt>Objective / learning principle</dt><dd>${escapeHtml(article.objective)}</dd><dt>Training</dt><dd>${escapeHtml(article.training)}</dd><dt>Prediction</dt><dd>${escapeHtml(article.prediction)}</dd><dt>Worked numerical example</dt><dd>${escapeHtml(article.workedExample)}</dd><dt>Assumptions and data requirements</dt><dd>${escapeHtml(article.assumptions)}</dd><dt>Advantages</dt><dd>${escapeHtml(article.strengths)}</dd><dt>Limitations</dt><dd>${escapeHtml(article.limitations)}</dd><dt>Computational complexity</dt><dd>${escapeHtml(article.complexity)}</dd><dt>Preprocessing</dt><dd>${escapeHtml(article.preprocessing)}</dd><dt>Evaluation and interpretation</dt><dd>${escapeHtml(article.evaluation)}</dd><dt>Library implementations</dt><dd>${article.implementations.map(escapeHtml).join(" ")}</dd>${relatedMethods}</dl>${options ? `<h6>Variants and option-level support</h6><div class="table-scroll"><table class="supervised-option-table"><thead><tr><th>Option</th><th>Scientific category</th><th>Purpose</th><th>Compatibility</th><th>Native availability</th><th>Native default</th><th>MLBench default</th><th>Cost</th><th>MLBench support</th><th>Reference</th></tr></thead><tbody>${options}</tbody></table></div>` : ""}${references ? `<details><summary>Scientific and official references</summary><ul>${references}</ul></details>` : ""}</section>`;
}

function scientificOptionsHtml(record) {
  if (!record?.optionGroups?.length) return "";
  const highlight = (value) => highlightKnowledgeText(value, currentSearchQuery);
  return `<section class="scientific-option-groups"><h4>Scientific option categories</h4>${record.optionGroups.map((group) => {
    const groupStatus = group.supportStatus || "not_applicable";
    const groupLabel = groupStatus === "supported" ? "MLBench parameter exposed" : groupStatus === "unsupported" ? "Educational only" : groupStatus;
    return `<details class="scientific-option-group"><summary><span>${highlight(group.category)} · native <code>${highlight(group.nativeParameter || group.parameter)}</code>${group.nativeParameter && group.nativeParameter !== group.parameter ? ` · MLBench <code>${highlight(group.parameter)}</code>` : ""}</span><span class="status-pill ${supportStatusClass(groupStatus)}">${escapeHtml(groupLabel)}</span></summary><p>${highlight(group.principle)}</p><p><strong>Compatibility:</strong> ${highlight(group.compatibility)}</p><p><strong>Native:</strong> ${highlight(group.library)} ${highlight(group.version)} · constructor default/behavior: <code>${highlight(formatKnowledgeValue(group.nativeDefault))}</code></p><p><strong>MLBench effective default:</strong> ${group.effectiveDefault === undefined ? "Parameter is not exposed" : `<code>${highlight(formatKnowledgeValue(group.effectiveDefault))}</code>`}</p><ul>${group.values.map((item) => `<li><code>${highlight(item.value)}</code> <span class="status-pill ${supportStatusClass(item.supportStatus)}">${escapeHtml(item.supportStatus)}</span></li>`).join("")}</ul><p><strong>References:</strong> ${(group.references || [group.reference]).filter(Boolean).map((url) => `<a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer">${highlight(new URL(url).hostname)}</a>`).join(" · ")}</p></details>`;
  }).join("")}</section>`;
}

function encyclopediaEntryHtml(section, group, entry) {
  const highlight = (value) => highlightKnowledgeText(value, currentSearchQuery);
  const status = encyclopediaStatus(entry);
  const runtimeRecords = encyclopediaRuntimeRecords(entry);
  const availabilityBadges = runtimeRecords.map((record) => `<span class="status-pill ${record.availability === "available" ? "support-green" : "support-amber"}" data-runtime-availability="${escapeHtml(record.availability)}">${escapeHtml(runtimeRecords.length > 1 ? `${record.runtimeId}: ` : "")}${escapeHtml(runtimeAvailabilityLabel(record))}</span>`).join(" ");
  const id = `${section.id}-${encyclopediaSlug(group.name)}-${encyclopediaSlug(entry.name)}`;
  const familyId = `encyclopedia-family-${section.id}-${encyclopediaSlug(group.name)}`;
  const related = String(group.related || "").split(",").map((name) => name.trim()).filter(Boolean).map((name) => {
    const match = encyclopediaTopicLookup.get(name.toLowerCase());
    return match ? `<a href="#encyclopedia-topic-${escapeHtml(match.id)}">${escapeHtml(name)}</a>` : escapeHtml(name);
  }).join(", ");
  const refs = [...new Set([...(entry.references || []), ...(group.references || [])])];
  const canonicalArticleRecord = entry.article?.id ? canonicalCatalog.find((record) => record.educationalId === entry.article.id) : null;
  const taxonomyPath = canonicalArticleRecord ? taxonomyPrimaryPath(canonicalArticleRecord.identity) : null;
  const hierarchyText = taxonomyPath ? [taxonomyPath.domain, taxonomyPath.paradigm, taxonomyPath.task, group.name, entry.name].filter(Boolean).join(" → ") : `${section.title} → ${group.name} → ${entry.name}`;
  const preservedSources = [...(entry.legacySources || []), ...(canonicalArticleRecord?.crossReferences || [])];
  const refHtml = refs.map((url) => `<li><a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(new URL(url).hostname)}</a></li>`).join("");
  const aliasHtml = entry.aliases?.length ? `<p><strong>Aliases:</strong> ${entry.aliases.map(escapeHtml).join(", ")}</p>` : "";
  const optionRecord = canonicalCatalog.find((item) => item.runtimeId === entry.runtime_id);
  const scientificOptions = scientificOptionsHtml(optionRecord);
  const variants = [...(optionRecord?.variantDefinitions || []), ...(Array.isArray(entry.article?.variants) ? entry.article.variants : [])];
  const uniqueVariants = [...new Map(variants.filter((variant) => variant && (variant.id || variant.name)).map((variant) => [variant.id || variant.name, variant])).values()];
  const variantStatuses = uniqueVariants.length ? `<section class="encyclopedia-variants"><h4>Variants and implementation status</h4><ul>${uniqueVariants.map((variant) => {
    const variantStatus = variant.supportStatus || variant.support_status || optionRecord?.support || "not_applicable";
    const label = knowledgeSupportStatuses[variantStatus]?.label || String(variantStatus).replaceAll("_", " ");
    return `<li><span>${highlight(variant.name || variant.id)}</span><span class="status-pill ${supportStatusClass(variantStatus)}">${escapeHtml(label)}</span>${variant.description ? `<p>${highlight(variant.description)}</p>` : ""}</li>`;
  }).join("")}</ul></section>` : "";
  const registry = runtimeRecords.length ? `<p><strong>MLBench executable${runtimeRecords.length === 1 ? "" : "s"}:</strong> ${runtimeRecords.map((record) => `<a href="#algorithm/${escapeHtml(record.runtimeId)}">${escapeHtml(record.runtimeId)}</a>`).join(", ")} · ${availabilityBadges}</p><p><strong>Configuration reference:</strong> executable IDs, exposed parameters, defaults, provenance and restrictions below come from the current discovery registry.</p>${runtimeContractHtml(runtimeRecords)}` : `<p><strong>MLBench usage:</strong> educational reference only; this entry has no executable registry ID and cannot be selected, configured, or run in benchmark workflows. Consult the linked external implementation documentation for its own API and requirements.</p>`;
  const effectiveSupport = runtimeRecords[0]?.support || entry.support_status;
  const effectiveAvailability = runtimeRecords[0]?.availability || "not_applicable";
  const implementationSummary = runtimeRecords.length ? `<p><strong>Scientific implementation:</strong> ${highlight(entry.implementation)}</p>` : `<p><strong>Implementation and availability:</strong> ${highlight(entry.implementation)} Availability: ${highlight(entry.library_availability)}.</p>`;
  return `<details class="encyclopedia-entry" id="encyclopedia-topic-${escapeHtml(id)}" data-encyclopedia-entry data-encyclopedia-article data-loaded="true" data-kind="${escapeHtml(entry.kind)}" data-status="${escapeHtml(effectiveSupport)}" data-availability="${escapeHtml(effectiveAvailability)}" data-library-text="${escapeHtml(`${entry.implementation} ${entry.library_availability}`.toLowerCase())}"><summary><span>${highlight(entry.name)}</span><span class="status-pill ${status.className}">${escapeHtml(status.label)}</span> ${availabilityBadges}</summary><div class="encyclopedia-body"><nav class="knowledge-breadcrumb" aria-label="Knowledge hierarchy">${escapeHtml(hierarchyText)}</nav><p><strong>Scientific classification:</strong> ${highlight(section.title)} → ${highlight(group.name)} · ${escapeHtml(entry.kind)}</p>${aliasHtml}<p><strong>Purpose:</strong> ${highlight(entry.description || group.purpose)}</p>${supervisedArticleDetails(entry.article)}${variantStatuses}${scientificOptions}<p><strong>Mathematical foundation:</strong> <code>${highlight(group.math)}</code></p><p><strong>Operating principle:</strong> ${highlight(group.process)}</p><p><strong>Assumptions:</strong> ${highlight(group.assumptions)}</p><p><strong>Variants and options:</strong> ${highlight(entry.variants)}</p><p><strong>Objective:</strong> ${highlight(entry.objective)}</p><p><strong>Complexity:</strong> ${highlight(group.complexity)}</p><p><strong>Suitable use:</strong> ${highlight(group.strengths)}</p><p><strong>Avoid / caution:</strong> ${highlight(group.limits)}</p><p><strong>Input requirements:</strong> ${highlight(group.inputs)}</p><p><strong>Practical example:</strong> ${highlight(group.example)}</p><p><strong>Relevant visual explanations:</strong> <a href="#demoSection">local interactive demonstrations</a> and <a href="#visualGuideSection">visual workflow guides</a> (illustrative; no model is fitted).</p><p><strong>Related topics:</strong> ${related || highlight(group.related)}</p>${implementationSummary}${registry}<p><strong>Computational cost:</strong> ${highlight(entry.cost)} Family context: ${highlight(group.complexity)}</p>${renderLegacyKnowledgeSources(preservedSources, currentSearchQuery)}${refHtml ? `<details><summary>Official and scientific references</summary><ul>${refHtml}</ul></details>` : ""}</div></details>`;
}

function updateEncyclopediaFilters() {
  if (!encyclopediaSections.length) return;
  const categorySelect = $("#encyclopediaCategoryFilter");
  const category = categorySelect.value;
  categorySelect.innerHTML = `<option value="">All learning categories</option>${encyclopediaSections.map((item) => `<option value="${escapeHtml(item.id)}">${escapeHtml(item.title)}</option>`).join("")}`;
  if (encyclopediaSections.some((item) => item.id === category)) categorySelect.value = category;
}

function knowledgeLibraryMatchesHtml() {
  const matchingIds = searchResultIds?.libraryMatches;
  if (!currentSearchQuery || !matchingIds?.size) return "";
  const entries = canonicalLibraries.filter((library) => matchingIds.has(library.id));
  const rows = entries.map((library) => {
    const parent = library.parent_library_name ? `<span class="knowledge-library-parent">part of ${escapeHtml(library.parent_library_name)}</span>` : "";
    const components = (library.components || []).map((component) => component.name).join(", ");
    const href = `/library-directory.html?q=${encodeURIComponent(currentSearchQuery)}`;
    return `<li><a href="${escapeHtml(href)}">${highlightKnowledgeText(library.name, currentSearchQuery)}</a> <small>${escapeHtml(library.identity_type || "project")}</small>${parent}${components ? `<span class="knowledge-library-components">Includes: ${highlightKnowledgeText(components, currentSearchQuery)}</span>` : ""}</li>`;
  }).join("");
  return `<section class="knowledge-library-matches" aria-label="Matching software libraries"><h2>Library and component matches</h2><p>${entries.length} matching library identities; open the directory for full details.</p><ul>${rows}</ul></section>`;
}

function renderEncyclopedia(search = "") {
  currentSearchQuery = search;
  if (!activeTaxonomyDomains.length) {
    $("#encyclopediaNavigation").innerHTML = "";
    $("#encyclopediaList").innerHTML = knowledgeLibraryMatchesHtml() || `<p class="empty">No encyclopedia records match these filters.</p>`;
    $("#encyclopediaCount").textContent = "0 matching records";
    updateSearchStatus(search, 0);
    return;
  }
  const domainAnchor = (domain) => `encyclopedia-domain-${encyclopediaSlug(domain.id)}`;
  $("#encyclopediaNavigation").innerHTML = activeTaxonomyDomains.map((domain) =>
    `<a href="#${escapeHtml(domainAnchor(domain))}">${highlightKnowledgeText(domain.name, search)} <small>${domain.count}</small></a>`).join("");
  const identities = new Set();
  for (const domain of activeTaxonomyDomains) {
    const categories = [...domain.categories, ...domain.paradigms.flatMap((paradigm) => paradigm.categories)];
    for (const category of categories) for (const family of category.families) {
      for (const item of family.algorithms) {
        const identity = runtimeSearchRecords.get(item.id)?.identity;
        if (identity) identities.add(identity);
      }
      for (const item of family.educational) identities.add(item.canonical_id);
    }
  }
  $("#encyclopediaList").innerHTML = activeTaxonomyDomains.map((domain) => taxonomyDomainHtml(domain, search, "encyclopedia")).join("") + knowledgeLibraryMatchesHtml();
  $("#encyclopediaCount").textContent = `${knowledgeCatalogCounts(canonicalCatalog, state.registryCount).independentArticles} unique records · ${identities.size} matching records`;
  updateSearchStatus(search, identities.size);
}

function hydrateEncyclopediaBranch(details) {
  hydrateTaxonomyBranch(details, "encyclopedia");
}

function openCanonicalEncyclopediaPath(sectionId, familyName = "") {
  for (const domain of activeTaxonomyDomains) {
    const branch = [...domain.categories.map((category) => ({ category, paradigm: null })),
      ...domain.paradigms.flatMap((paradigm) => paradigm.categories.map((category) => ({ category, paradigm }))) ]
      .find(({ category }) => category.legacySectionId === sectionId && (!familyName || category.families.some((family) => family.name === familyName)));
    if (!branch) continue;
    const root = document.getElementById(`encyclopedia-domain-${encyclopediaSlug(domain.id)}`);
    if (root) { root.open = true; hydrateEncyclopediaBranch(root); }
    if (branch.paradigm) {
      const paradigmNode = [...(root?.querySelectorAll(".knowledge-paradigm") || [])].find((node) => node.dataset.paradigmKey === branch.paradigm.key);
      if (paradigmNode) { paradigmNode.open = true; hydrateEncyclopediaBranch(paradigmNode); }
    }
    const categoryNode = document.getElementById(`encyclopedia-${sectionId}`);
    if (categoryNode) { categoryNode.open = true; hydrateEncyclopediaBranch(categoryNode); }
    const family = familyName && branch.category.families.find((item) => item.name === familyName);
    const familyNode = family?.legacySectionId
      ? document.getElementById(`encyclopedia-family-${family.legacySectionId}-${encyclopediaSlug(family.name)}`)
      : null;
    if (familyNode) { familyNode.open = true; hydrateEncyclopediaBranch(familyNode); }
    return familyNode || categoryNode || root;
  }
  return null;
}

function educationalSummaryHtml(item) {
  const status = knowledgeSupportStatuses[item.support_status] || knowledgeSupportStatuses.not_applicable;
  const excerpt = searchResultIds?.excerpts?.get(item.canonical_id);
  const excerptHtml = excerpt ? `<span class="knowledge-search-excerpt"><span>${escapeHtml(excerpt.section)}:</span> ${highlightKnowledgeText(excerpt.text, currentSearchQuery)}</span>` : "";
  const options = item.source_record?.article?.options || item.source_record?.options || [];
  const optionsHtml = options.length ? `<details class="taxonomy-article-options"><summary>Variants and options (${options.length})</summary>${options.map((option) => `<details><summary>${highlightKnowledgeText(option.name, currentSearchQuery)} · ${highlightKnowledgeText(option.category, currentSearchQuery)}</summary><p>${highlightKnowledgeText(option.operation, currentSearchQuery)}</p><p><strong>Compatibility:</strong> ${highlightKnowledgeText(option.compatibility, currentSearchQuery)}</p></details>`).join("")}</details>` : "";
  return `<details class="educational-entry" data-taxonomy-educational="${escapeHtml(item.canonical_id)}"><summary><span>${highlightKnowledgeText(item.official_name || item.name, currentSearchQuery)}</span>${item.support_status === "not_applicable" ? "" : `<span class="status-pill ${status.className}" aria-label="${escapeHtml(status.label)}">${escapeHtml(status.label)}</span>`}</summary>${excerptHtml}${optionsHtml}</details>`;
}

function hydrateTaxonomyBranch(details, view = "taxonomy") {
  if (!details?.open) return;
  if (details.matches(".knowledge-domain") && !details.dataset.loaded) {
    const domain = activeTaxonomyDomains.find((item) => item.id === details.dataset.taxonomyDomain);
    const content = details.querySelector(".knowledge-domain-content");
    if (!domain || !content) return;
    content.innerHTML = domain.paradigms.map((paradigm) => taxonomyParadigmHtml(paradigm, currentSearchQuery, view)).join("") + domain.categories.map((category) => taxonomyCategoryHtml(category, currentSearchQuery, view)).join("");
    details.dataset.loaded = "true";
    return;
  }
  if (details.matches(".knowledge-paradigm") && !details.dataset.loaded) {
    const domain = activeTaxonomyDomains.find((item) => item.paradigms.some((paradigm) => paradigm.key === details.dataset.paradigmKey));
    const paradigm = domain?.paradigms.find((item) => item.key === details.dataset.paradigmKey);
    const content = details.querySelector(".knowledge-paradigm-content");
    if (!paradigm || !content) return;
    content.innerHTML = paradigm.categories.map((category) => taxonomyCategoryHtml(category, currentSearchQuery, view)).join("");
    details.dataset.loaded = "true";
    return;
  }
  if (details.matches(".knowledge-category") && !details.dataset.loaded) {
    const category = activeTaxonomyCategoryByKey.get(details.dataset.categoryKey);
    if (!category) return;
    details.querySelector(".knowledge-category-content").innerHTML = category.families.map((family) => taxonomyFamilyHtml(family, view)).join("");
    details.dataset.loaded = "true";
    return;
  }
  if (details.matches(".knowledge-family") && !details.dataset.loaded) {
    const category = details.closest(".knowledge-category");
    const item = activeTaxonomyCategoryByKey.get(category?.dataset.categoryKey);
    const family = item?.families.find((value) => value.name === details.dataset.familyName);
    if (!family) return;
    details.innerHTML = `${details.querySelector(":scope > summary").outerHTML}${taxonomyFamilyContentHtml(family, view)}`;
    details.dataset.loaded = "true";
    return;
  }
  const identity = details.dataset.taxonomyEducational;
  if (!identity || details.dataset.loaded) return;
  const item = taxonomyEducationalById.get(identity);
  if (!item) return;
  const template = document.createElement("template");
  template.innerHTML = renderKnowledgeEntryHtml({ ...item, search_query: currentSearchQuery });
  const article = template.content.firstElementChild;
  if (article) { article.open = true; article.dataset.loaded = "true"; details.replaceWith(article); }
}

function taxonomyFamilyContentHtml(group, view = "taxonomy") {
  if (view === "taxonomy") {
    const records = [
      ...group.algorithms.map((item) => runtimeSearchRecords.get(item.id)).filter(Boolean),
      ...group.educational.map((item) => taxonomyRecordByIdentity.get(item.canonical_id)).filter(Boolean),
    ];
    return `<ul class="taxonomy-record-list">${records.map((record) => {
      const status = knowledgeSupportStatuses[record.support] || knowledgeSupportStatuses.not_applicable;
      const availability = record.kind === "runtime" ? `<span class="status-pill ${record.availability === "available" ? "support-green" : "support-amber"}" data-runtime-availability="${escapeHtml(record.availability)}">${escapeHtml(runtimeAvailabilityLabel(record))}</span>` : "";
      return `<li><span>${escapeHtml(record.name)}</span>${record.support === "not_applicable" ? "" : `<span class="status-pill ${status.className}">${escapeHtml(status.label)}</span>`}${availability}<button type="button" data-taxonomy-open-article="${escapeHtml(record.identity)}">Read full article</button></li>`;
    }).join("")}</ul>`;
  }
  const algorithms = group.algorithms.length ? `<div class="knowledge-estimators">${group.algorithms.map(articleHtml).join("")}</div>` : "";
  const educationalAlgorithms = group.educational.filter((item) => item.kind !== "option");
  const options = group.educational.filter((item) => item.kind === "option");
  const context = group.familyContext;
  const contextHtml = view === "encyclopedia" && context ? `<section class="knowledge-family-overview"><p><strong>Family scope:</strong> ${highlightKnowledgeText(context.purpose || "", currentSearchQuery)}</p>${context.math ? `<p class="math">${highlightKnowledgeText(context.math, currentSearchQuery)}</p>` : ""}${context.process ? `<p><strong>Typical workflow:</strong> ${highlightKnowledgeText(context.process, currentSearchQuery)}</p>` : ""}${context.assumptions ? `<p><strong>Assumptions:</strong> ${highlightKnowledgeText(context.assumptions, currentSearchQuery)}</p>` : ""}${context.complexity ? `<p><strong>Cost:</strong> ${highlightKnowledgeText(context.complexity, currentSearchQuery)}</p>` : ""}${context.strengths ? `<p><strong>Strengths:</strong> ${highlightKnowledgeText(context.strengths, currentSearchQuery)}</p>` : ""}${context.limits ? `<p><strong>Limitations:</strong> ${highlightKnowledgeText(context.limits, currentSearchQuery)}</p>` : ""}${context.inputs ? `<p><strong>Inputs:</strong> ${highlightKnowledgeText(context.inputs, currentSearchQuery)}</p>` : ""}${context.example ? `<p><strong>Example:</strong> ${highlightKnowledgeText(context.example, currentSearchQuery)}</p>` : ""}</section>` : "";
  const references = educationalAlgorithms.length ? `<div class="educational-list">${educationalAlgorithms.map(educationalSummaryHtml).join("")}</div>` : "";
  const optionBranch = options.length ? `<details class="taxonomy-options" ${currentSearchQuery ? "open" : ""}><summary>Scientific options <small>${options.length}</small></summary><div class="educational-list">${options.map(educationalSummaryHtml).join("")}</div></details>` : "";
  return `${contextHtml}${algorithms}${references}${optionBranch}`;
}

function taxonomyFamilyHtml(group, view = "taxonomy") {
  const count = group.algorithms.length + group.educational.length;
  const open = currentSearchQuery && !group.familyOnly ? "open" : "";
  const label = group.domainOnly ? `${count} descendants` : group.familyOnly ? `${count} descendants · family match` : `${count} records`;
  const legacyId = view === "encyclopedia" && group.legacySectionId ? ` id="encyclopedia-family-${escapeHtml(group.legacySectionId)}-${escapeHtml(encyclopediaSlug(group.name))}"` : "";
  return `<details class="knowledge-family"${legacyId} data-family-name="${escapeHtml(group.name)}" ${open}><summary>${highlightKnowledgeText(group.name, currentSearchQuery)} <small>${label}</small></summary>${currentSearchQuery && !group.familyOnly ? taxonomyFamilyContentHtml(group, view) : ""}</details>`;
}

function taxonomyPrimaryPath(identity, group = null, category = null) {
  let recordNode = taxonomyNodeById.get(`record:${identity}`);
  if (!recordNode && group) recordNode = canonicalTaxonomy.nodes.find((node) => node.type === "family" && node.name === group.name &&
    (!category || node.paradigm === category.paradigm || node.task?.toLowerCase() === category.category?.toLowerCase() || !node.paradigm));
  if (!recordNode) return { domain: "Machine Learning", paradigm: "", task: "Other methods" };
  if (recordNode.type === "family") {
    const path = [];
    let node = recordNode;
    while (node) { path.push(node); node = taxonomyNodeById.get(node.parentIds[0]); }
    return { domain: path.find((item) => item.type === "domain")?.name || "Machine Learning",
      paradigm: path.find((item) => item.type === "paradigm")?.name || "", task: path.find((item) => item.type === "task")?.name || "Other methods" };
  }
  const path = [];
  let node = taxonomyNodeById.get(recordNode.primaryParentId);
  while (node) { path.push(node); node = taxonomyNodeById.get(node.parentIds[0]); }
  return {
    domain: path.find((item) => item.type === "domain")?.name || "Machine Learning",
    paradigm: path.find((item) => item.type === "paradigm")?.name || "",
    task: path.find((item) => item.type === "task")?.name || "Other methods",
  };
}

function taxonomyCategoryHtml(category, search, view = "taxonomy") {
  const categoryKey = category.taxonomyKey;
  const descendants = category.domainOnly ? `${category.families.length} families` : category.families.reduce((n, group) => n + group.algorithms.length + group.educational.length + Number(group.familyOnly), 0);
  const childHtml = search ? category.families.map((family) => taxonomyFamilyHtml(family, view)).join("") : "";
  const open = search ? "open" : "";
  const legacyId = view === "encyclopedia" && category.legacySectionId ? ` id="encyclopedia-${escapeHtml(category.legacySectionId)}"` : "";
  return `<details class="knowledge-category"${legacyId} data-category-key="${escapeHtml(categoryKey)}" ${open}><summary>${highlightKnowledgeText(category.taskName, search)} <small>${descendants} ${search ? "results" : "descendants"}</small></summary><div class="knowledge-category-content">${search ? childHtml : ""}</div></details>`;
}

function taxonomyParadigmHtml(paradigm, search, view = "taxonomy") {
  return `<details class="knowledge-paradigm" data-paradigm-key="${escapeHtml(paradigm.key)}" ${search ? "open" : ""}><summary>${highlightKnowledgeText(paradigm.name, search)} <small>${paradigm.categories.reduce((n, item) => n + item.families.reduce((sum, group) => sum + group.algorithms.length + group.educational.length + Number(group.familyOnly), 0), 0)} descendants</small></summary><div class="knowledge-paradigm-content">${search ? paradigm.categories.map((category) => taxonomyCategoryHtml(category, search, view)).join("") : ""}</div></details>`;
}

function taxonomyDomainHtml(domain, search, view = "taxonomy") {
  const anchor = view === "encyclopedia" ? ` id="encyclopedia-domain-${escapeHtml(encyclopediaSlug(domain.id))}"` : "";
  const categoryHtml = (category) => taxonomyCategoryHtml(category, search, view);
  const paradigms = domain.paradigms.map((paradigm) => view === "encyclopedia"
    ? `<details class="knowledge-paradigm" data-paradigm-key="${escapeHtml(paradigm.key)}" ${search ? "open" : ""}><summary>${highlightKnowledgeText(paradigm.name, search)} <small>${paradigm.categories.reduce((n, item) => n + item.families.reduce((sum, group) => sum + group.algorithms.length + group.educational.length + Number(group.familyOnly), 0), 0)} descendants</small></summary><div class="knowledge-paradigm-content">${search ? paradigm.categories.map(categoryHtml).join("") : ""}</div></details>`
    : taxonomyParadigmHtml(paradigm, search)).join("");
  return `<details class="knowledge-domain"${anchor} data-taxonomy-domain="${escapeHtml(domain.id)}" ${search ? "open" : ""}><summary>${highlightKnowledgeText(domain.name, search)} <small>${domain.count} unique records</small></summary><div class="knowledge-domain-content">${search ? paradigms + domain.categories.map(categoryHtml).join("") : ""}</div></details>`;
}

function graphFilteredRecords(search) {
  const paradigm = $("#paradigmFilter").value, family = $("#familyFilter").value, status = $("#supportFilter").value;
  const category = $("#encyclopediaCategoryFilter").value, type = $("#encyclopediaTypeFilter").value, difficulty = $("#difficultyFilter").value;
  const topic = $("#topicFilter").value;
  const familyMatches = [...(searchResultIds?.familyMatches?.values() || [])];
  const domainMatches = [...(searchResultIds?.domainMatches?.values() || [])];
  return canonicalCatalog.filter((record) => (!paradigm || record.paradigm === paradigm) && (!family || record.family === family) &&
    (!status || status === "all" || record.support === status) && (!category || record.sectionId === category) &&
    (!type || matchesEncyclopediaType(record.sourceEntry || { kind: record.kind === "runtime" ? "algorithm" : "concept" }, type)) &&
    (!difficulty || (record.runtimeId ? algorithmDifficulty[record.runtimeId] === difficulty : difficulty === "advanced")) &&
    (!topic || topic === "algorithm") && (!search || searchResultIds?.has(record.identity) ||
      familyMatches.some((match) => match.sectionId === record.sectionId && match.displayName === record.family) ||
      domainMatches.some((match) => match.sectionId === record.sectionId)));
}

function graphMatchingRecordIdentities(search) {
  if (!search) { graphMatchedIdentities = []; return graphMatchedIdentities; }
  graphMatchedIdentities = graphFilteredRecords(search).filter((record) => taxonomyNodeById.has(`record:${record.identity}`))
    .sort((a, b) => (searchResultIds?.rank.get(a.identity) ?? 99) - (searchResultIds?.rank.get(b.identity) ?? 99) || a.identity.localeCompare(b.identity))
    .map((record) => record.identity);
  return graphMatchedIdentities;
}

function graphVisibleModel(search) {
  const recordMatches = graphMatchingRecordIdentities(search);
  const matchedNodeIds = [];
  for (const match of searchResultIds?.familyMatches?.values() || []) {
    const family = canonicalTaxonomy.nodes.find((node) => node.type === "family" && !node.recordIdentity && node.name === match.displayName && node.sectionId === match.sectionId);
    if (family) matchedNodeIds.push(family.id);
  }
  for (const match of searchResultIds?.domainMatches?.values() || []) {
    for (const node of canonicalTaxonomy.nodes) if (node.type === "domain" && node.name.toLowerCase().includes(String(match.title || "").toLowerCase())) matchedNodeIds.push(node.id);
  }
  for (const libraryId of searchResultIds?.libraryMatches || []) {
    const node = taxonomyNodeById.get(`library-entry:${libraryId}`);
    if (node) matchedNodeIds.push(node.id);
  }
  const projection = projectKnowledgeTaxonomy(canonicalTaxonomy, {
    matchingIdentities: recordMatches,
    matchedNodeIds,
    expandedNodeIds: [...graphExpandedNodeIds],
    matchLimit: graphMatchLimit,
    childLimits: Object.fromEntries(graphChildLimits),
    hasSearch: Boolean(search),
  });
  const omitted = projection.omitted[0];
  graphOmitted = omitted ? { parentId: omitted.nodeId, count: omitted.count } : { parentId: null, count: 0 };
  return { projection, recordMatches };
}

function graphNodeAncestors(nodeId) {
  const result = [];
  let node = taxonomyNodeById.get(nodeId);
  while (node?.parentIds?.length) {
    node = taxonomyNodeById.get(node.primaryParentId || node.parentIds[0]);
    if (node) result.unshift(node);
  }
  return result;
}

function layoutTaxonomyGraph(projection) {
  const key = projection.visibleIds.join("|");
  if (graphLayoutCache.has(key)) return graphLayoutCache.get(key);
  const result = layoutKnowledgeTaxonomyGraph(projection, canonicalTaxonomy.rootId);
  const layout = { ...result, positions: new Map(result.positions.map((point) => [point.id, point])) };
  graphLayoutCache.set(key, layout);
  if (graphLayoutCache.size > 12) graphLayoutCache.delete(graphLayoutCache.keys().next().value);
  return layout;
}

function graphPathHasMatch(nodeId, matchSet) {
  if (matchSet.has(nodeId)) return true;
  return graphNodeAncestors(nodeId).some((node) => matchSet.has(node.id));
}

function taxonomyGraphNodeHtml(node, point, selected, matched) {
  const hasChildren = node.childIds.some((id) => taxonomyNodeById.has(id));
  const isOpen = graphExpandedNodeIds.has(node.id);
  const label = node.name.length > 26 ? `${node.name.slice(0, 24)}…` : node.name;
  const graphType = ({ root: "domain", algorithm: "record", educational: "record", option: "option", "scientific-option": "option",
    "algorithm-variant": "variant", "variant-category": "option-category", "option-category": "option-category", "configuration-value": "configuration",
    "library-implementation": "implementation" })[node.type] || node.type;
  const statusClass = supportStatusClass(node.support).replace("support-", "").replaceAll("_", "-");
  const className = `graph-node graph-node-${graphType} graph-node-status-${statusClass}${matched ? " graph-node-match" : ""}${selected ? " graph-node-selected" : ""}`;
  const expanded = hasChildren ? ` aria-expanded="${isOpen}"` : "";
  const supportLabel = knowledgeSupportStatuses[node.support]?.label || "Not applicable";
  const statusLabel = node.type === "algorithm" ? `${supportLabel}; ${node.availability === "available" ? "available" : node.availability === "unavailable" ? "optional backend unavailable" : `availability ${node.availability || "unknown"}`}` : supportLabel;
  return `<g class="${className}" data-graph-node-id="${escapeHtml(node.id)}" data-support="${escapeHtml(node.support || "not_applicable")}" data-availability="${escapeHtml(node.availability || "not_applicable")}" role="button" tabindex="0" aria-label="${escapeHtml(`${node.name}, ${node.type}, ${statusLabel}${hasChildren ? isOpen ? ", expanded" : ", collapsed" : ""}`)}"${expanded}><rect x="${point.x}" y="${point.y}" width="174" height="48" rx="8"></rect><title>${escapeHtml(node.name)} · ${escapeHtml(statusLabel)}</title><text x="${point.x + 87}" y="${point.y + 21}">${escapeHtml(label)}</text><text class="graph-node-meta" x="${point.x + 87}" y="${point.y + 37}">${escapeHtml(node.type)} · ${escapeHtml(statusLabel)}</text></g>`;
}

function graphSelectionHtml(node) {
  if (!node) return `<p>Select a graph node to inspect its scientific path.</p>`;
  const path = graphNodeAncestors(node.id).map((ancestor) => `<button type="button" data-graph-ancestor-id="${escapeHtml(ancestor.id)}">${escapeHtml(ancestor.name)}</button>`).join(' <span aria-hidden="true">›</span> ');
  const record = node.recordIdentity ? taxonomyRecordByIdentity.get(node.recordIdentity) : null;
  const status = record ? knowledgeSupportStatuses[record.support] || knowledgeSupportStatuses.not_applicable : null;
  const outgoingLimit = Math.max(0, 12 - node.parentIds.length);
  const relations = [
    ...node.parentIds.map((id) => ({ node: taxonomyNodeById.get(id), edge: canonicalTaxonomy.edges.find((edge) => edge.source === id && edge.target === node.id) })),
    ...node.childIds.slice(0, outgoingLimit).map((id) => ({ node: taxonomyNodeById.get(id), edge: canonicalTaxonomy.edges.find((edge) => edge.source === node.id && edge.target === id) })),
  ].filter(({ node: related, edge }) => related && edge);
  const relationHtml = relations.length ? `<ul class="graph-relations">${relations.map(({ node: related, edge }) => `<li><span>${escapeHtml(edge.relation.replaceAll("-", " "))}</span><span>${escapeHtml(related.name)}</span></li>`).join("")}</ul>${node.parentIds.length + node.childIds.length > relations.length ? `<small>${node.parentIds.length + node.childIds.length - relations.length} additional relationships are available through graph expansion.</small>` : ""}` : "";
  return `<nav class="graph-breadcrumb" aria-label="Selected node ancestors">${path} <span>${escapeHtml(node.name)}</span></nav><p><strong>Scientific level:</strong> ${escapeHtml(node.type)}${record ? ` · <span class="status-pill ${status.className}">${escapeHtml(status.label)}</span>${record.kind === "runtime" ? ` · <span class="status-pill ${record.availability === "available" ? "support-green" : "support-amber"}">${escapeHtml(runtimeAvailabilityLabel(record))}</span>` : ""}` : ""}</p>${relationHtml}${record ? `<button type="button" id="graphOpenArticle">Open full Encyclopedia article</button>` : `<p>Expand or collapse this node to explore its documented relationships.</p>`}`;
}

function renderTaxonomyGraph(search = "") {
  if (!canonicalTaxonomy) return;
  if (!graphWasRequested) graphExpandedNodeIds = new Set([canonicalTaxonomy.rootId]);
  graphWasRequested = true;
  const { projection, recordMatches } = graphVisibleModel(search);
  graphAtVisibleLimit = projection.capped;
  if (graphSelectedNodeId && !projection.visibleIds.includes(graphSelectedNodeId)) graphSelectedNodeId = null;
  const layout = layoutTaxonomyGraph(projection);
  const matchSet = new Set([...recordMatches.map((identity) => `record:${identity}`), ...projection.matchedLibraryNodes]);
  const visibleNodes = projection.nodes;
  const visibleEdges = projection.edges;
  const svg = $("#taxonomyGraph");
  const innerWidth = Math.max(1100, layout.width + 80), innerHeight = Math.max(600, layout.height + 60);
  const edges = visibleEdges.map((edge) => {
    const source = layout.positions.get(edge.source), target = layout.positions.get(edge.target);
    if (!source || !target) return "";
    const hit = matchSet.size > 0 && graphPathHasMatch(edge.target, matchSet);
    const sx = source.x + 174, sy = source.y + 24, tx = target.x, ty = target.y + 24;
    return `<path class="graph-edge${hit ? " graph-edge-match" : ""}${edge.relation === "cross-classifies" ? " graph-edge-cross" : ""}" d="M ${sx} ${sy} C ${sx + 50} ${sy}, ${tx - 50} ${ty}, ${tx} ${ty}" data-edge-id="${escapeHtml(edge.id)}" aria-label="${escapeHtml(edge.relation)}"><title>${escapeHtml(edge.relation.replaceAll("-", " "))}: ${escapeHtml(taxonomyNodeById.get(edge.source)?.name || "")} → ${escapeHtml(taxonomyNodeById.get(edge.target)?.name || "")}</title></path>`;
  }).join("");
  const nodes = visibleNodes.map((node) => taxonomyGraphNodeHtml(node, layout.positions.get(node.id), node.id === graphSelectedNodeId,
    matchSet.size > 0 && (matchSet.has(node.id) || graphNodeAncestors(node.id).some((ancestor) => matchSet.has(ancestor.id))))).join("");
  svg.setAttribute("viewBox", `0 0 ${innerWidth} ${innerHeight}`);
  svg.innerHTML = `<g class="taxonomy-graph-camera" transform="translate(${graphViewport.x} ${graphViewport.y}) scale(${graphViewport.scale})">${edges}${nodes}</g>`;
  const matched = search ? projection.matchCount : 0;
  const shown = search ? projection.shownMatchCount : visibleNodes.filter((node) => node.type === "algorithm" || node.recordIdentity).length;
  const hasMoreMatches = search && shown < matched && !graphAtVisibleLimit;
  $("#graphShowMore").hidden = graphAtVisibleLimit || (!hasMoreMatches && !graphOmitted.count);
  $("#graphShowMore").textContent = hasMoreMatches ? `Show next matches (${Math.min(40, matched - shown)})` : `Show ${Math.min(40, graphOmitted.count)} more branch nodes`;
  $("#graphStatus").textContent = search
    ? `${matched} unique search matches; showing paths for ${shown}. ${visibleNodes.length} visible nodes and ${visibleEdges.length} edges.${graphAtVisibleLimit ? " The visible graph limit (160 nodes / 480 edges) is reached; reset or collapse branches to explore other relationships." : graphOmitted.count ? ` ${graphOmitted.count} additional relationships are available through focused expansion.` : ""}`
    : `${visibleNodes.length} visible nodes and ${visibleEdges.length} edges.${graphAtVisibleLimit ? " The visible graph limit (160 nodes / 480 edges) is reached; reset or collapse branches to explore other relationships." : graphOmitted.count ? ` ${graphOmitted.count} additional relationships are available through progressive expansion.` : " Expand a branch to inspect descendants."}`;
  $("#graphSelection").innerHTML = graphSelectionHtml(taxonomyNodeById.get(graphSelectedNodeId));
  updateSearchStatus(search, matched);
}

function fitTaxonomyGraph() {
  if (!canonicalTaxonomy) return;
  const { projection } = graphVisibleModel(currentSearchQuery);
  const layout = layoutTaxonomyGraph(projection);
  const width = layout.width + 80, height = layout.height + 60;
  const scale = Math.max(.25, Math.min(1.5, 1120 / width, 620 / height));
  graphViewport = { x: (width - layout.width * scale) / 2, y: (height - layout.height * scale) / 2, scale };
  renderTaxonomyGraph(currentSearchQuery);
}

function updateGraphViewport() {
  if (graphViewportFrame) return;
  graphViewportFrame = requestAnimationFrame(() => {
    graphViewportFrame = 0;
    document.querySelector("#taxonomyGraph .taxonomy-graph-camera")?.setAttribute("transform", `translate(${graphViewport.x} ${graphViewport.y}) scale(${graphViewport.scale})`);
  });
}

function openCanonicalRecord(identity) {
  const record = taxonomyRecordByIdentity.get(identity);
  if (!record) return;
  if (record.runtimeId) {
    $("#taxonomyTab")?.click();
    const targetHash = `#algorithm/${encodeURIComponent(record.runtimeId)}`;
    if (location.hash === targetHash) void openHashTarget();
    else location.hash = targetHash;
    return;
  }
  const lookup = [...encyclopediaEntryLookup.entries()].find(([, item]) => item.entry.article?.id === record.educationalId || item.entry.name === record.name);
  if (!lookup) return;
  const [id] = lookup;
  document.querySelector("#encyclopediaTab")?.click();
  location.hash = id;
}

function openCanonicalEncyclopediaArticle(identity) {
  const record = taxonomyRecordByIdentity.get(identity);
  if (!record) return;
  for (const selector of ["#knowledgeSearch", "#paradigmFilter", "#familyFilter", "#topicFilter", "#difficultyFilter", "#supportFilter", "#encyclopediaCategoryFilter", "#encyclopediaTypeFilter"]) {
    const control = $(selector);
    if (control) control.value = selector === "#supportFilter" ? "all" : "";
  }
  $("#encyclopediaTab").click();
  renderAlgorithms();
  const family = openCanonicalEncyclopediaPath(record.sectionId, record.family);
  const target = record.runtimeId
    ? document.getElementById(`algorithm-${record.runtimeId}`)
    : document.querySelector(`#encyclopediaList [data-taxonomy-educational="${CSS.escape(identity)}"]`);
  let article = target;
  if (!article) {
    const template = document.createElement("template");
    if (record.runtimeId && record.registry) template.innerHTML = articleHtml(record.registry);
    else {
      const source = record.sourceEntry || record.article || record.crossReferences?.[0] || {};
      template.innerHTML = renderKnowledgeEntryHtml({
        canonical_id: identity,
        name: record.name,
        official_name: record.name,
        source_kind: source.kind || record.kind,
        support_status: record.support,
        explanation: record.articleContent?.purpose || source.description,
        objective: record.articleContent?.math,
        limitations: record.articleContent?.limits,
        references: record.articleContent?.references || source.references || [],
        source_record: source,
        legacy_sources: record.crossReferences || source.legacySources || [],
      });
    }
    article = template.content.firstElementChild;
    if (article) $("#encyclopediaList").append(article);
  }
  if (!article) return;
  article.open = true;
  if (record.runtimeId) hydrateDetails(article);
  else hydrateEncyclopediaBranch(article);
  article.scrollIntoView({ block: "start", behavior: "smooth" });
  if (family) family.open = true;
}

function updateTaxonomySelection(details) {
  const selection = $("#taxonomySelection");
  if (!selection || !details) return;
  const level = details.matches(".knowledge-domain") ? "Domain" : details.matches(".knowledge-paradigm") ? "Learning paradigm" : details.matches(".knowledge-category") ? "Scientific task" : "Scientific family";
  const title = details.querySelector(":scope > summary")?.textContent.trim().replace(/\s+\d+\s+(?:unique records|descendants|records)$/, "") || "Selected category";
  const count = details.querySelector(":scope > summary small")?.textContent.trim();
  selection.innerHTML = `<p><strong>${escapeHtml(level)}:</strong> ${escapeHtml(title)}${count ? ` · ${escapeHtml(count)}` : ""}</p>`;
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
    const parameterClass = supportStatusClass(parameterStatus);
    const optionRows = options.map(({ value: option, status, description }) =>
      `<tr><th scope="row"><code>${escapeHtml(formatKnowledgeValue(option))}</code></th><td><span class="status-pill ${supportStatusClass(status)}">${escapeHtml(status)}</span></td><td>${escapeHtml(description)}</td></tr>`).join("");
    const domain = range || (options.length ? "Declared discrete values" : "No finite option set is declared; consult the type and conditional constraints.");
    return `<details class="parameter"><summary><code>${escapeHtml(name)}</code><span class="status-pill ${parameterClass}">${escapeHtml(parameterStatus)}</span><small>${escapeHtml(defaultInfo.effectiveLabel)}: ${escapeHtml(value)}</small></summary><div class="parameter-details"><p><strong>Native constructor default:</strong> ${escapeHtml(defaultInfo.nativeLabel)}</p><p><strong>Type and MLBench value domain:</strong> ${escapeHtml(schema.type || typeof values[name] || "not declared")} · ${escapeHtml(domain)}</p>${conditions ? `<p><strong>Compatibility / MLBench restriction:</strong> ${escapeHtml(conditions)}</p>` : ""}<p>${escapeHtml(parameterExplanation(name, schema))}</p>${optionRows ? `<div class="table-scroll"><table class="parameter-options"><thead><tr><th>Value</th><th>MLBench status</th><th>Compatibility and support reason</th></tr></thead><tbody>${optionRows}</tbody></table></div>` : `<p class="muted">No discrete options apply to this parameter.</p>`}</div></details>`;
  }).join("")}</div>`;
}

function articleBodyHtml(item) {
  const canonical = canonicalCatalog.find((record) => record.runtimeId === item.id);
  const topic = canonical?.articleContent || topics[algorithmTopics[item.id]];
  if (!topic) return "";
  const articleText = (value) => highlightKnowledgeText(value, currentSearchQuery);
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
    ? `<p><strong>Symbol definitions:</strong> ${articleText(symbols)}</p>`
    : "";
  const workedExample = topic.workedExample || topic.example;
  const scientificFamily = topic.scientificFamily
    ? `<p><strong>Scientific family:</strong> ${escapeHtml(topic.scientificFamily)}</p>`
    : "";
  const beginner = `<p>${articleText(topic.beginner)}</p><p><strong>Good fit:</strong> ${articleText(topic.suitable)}</p><p><strong>Small worked example:</strong> ${articleText(workedExample)}</p><p><strong>Common mistake:</strong> ${articleText(topic.mistakes[0])}</p>`;
  const advanced = `<p>${articleText(topic.advanced)}</p><p class="math">${articleText(topic.math)}</p>${symbolDefinitions}<p><strong>Objective / loss:</strong> ${articleText(topic.objective)}</p><h4>Workflow</h4><ol>${topic.workflow.map((step) => `<li>${articleText(step)}</li>`).join("")}</ol><h4>Assumptions</h4><ul>${topic.assumptions.map((value) => `<li>${articleText(value)}</li>`).join("")}</ul><h4>Tradeoffs and use</h4><p><strong>Advantages:</strong> ${topic.pros.map(articleText).join(" ")}</p><p><strong>Limitations:</strong> ${topic.cons.map(articleText).join(" ")}</p><p><strong>Suitable:</strong> ${articleText(topic.suitable)}</p><p><strong>Not suitable:</strong> ${articleText(topic.unsuitable)}</p><p><strong>Scaling:</strong> ${articleText(topic.scaling)}</p><p><strong>Missing values:</strong> ${articleText(topic.missing)}</p><p><strong>Categorical inputs:</strong> ${articleText(topic.categorical)}</p><p><strong>Complexity:</strong> ${articleText(topic.complexity)}</p><h4>Common mistakes</h4><ul>${topic.mistakes.map((value) => `<li>${articleText(value)}</li>`).join("")}</ul>`;
  const provenance = [implementation, meta.library, meta.module && meta.class ? `${meta.module}.${meta.class}` : ""].filter(Boolean).map(escapeHtml).join(" · ");
  const libraryMappings = canonicalLibraries.flatMap((library) => (library.implementation_mappings || [])
    .filter((mapping) => mapping.algorithmId === item.id || mapping.canonicalIdentity === canonical?.identity)
    .map((mapping) => ({ library, mapping })));
  const libraryDetails = libraryMappings.length ? `<details class="article-library-implementations"><summary>Related library implementations (${libraryMappings.length})</summary><ul>${libraryMappings.map(({ library, mapping }) => `<li><strong>${escapeHtml(library.name)}</strong>: ${escapeHtml(mapping.className)}${mapping.importPath ? ` · <code>${escapeHtml(mapping.importPath)}</code>` : ""}${mapping.api ? ` · <a href="${escapeHtml(mapping.api)}" target="_blank" rel="noopener noreferrer">Official API</a>` : ""}${mapping.equivalence ? `<p>${escapeHtml(mapping.equivalence)}</p>` : ""}</li>`).join("")}</ul></details>` : "";
  const supportedTasks = Array.isArray(item.supported_tasks) ? item.supported_tasks : [];
  const taskContract = supportedTasks.length ? `<p><strong>Discovered supported task contracts:</strong> ${supportedTasks.map(escapeHtml).join(", ")}</p>` : "";
  const crossReferences = canonicalCatalog.find((record) => record.runtimeId === item.id)?.crossReferences || [];
  const crossReferenceHtml = crossReferences.length ? `<details class="article-cross-references"><summary>Related educational records</summary><ul>${crossReferences.map((entry) => `<li><strong>${articleText(entry.name)}:</strong> ${articleText(entry.explanation)} ${entry.references?.[0] ? `<a href="${escapeHtml(entry.references[0])}" target="_blank" rel="noopener noreferrer">Reference</a>` : ""}</li>`).join("")}</ul></details>` : "";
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
  return `<p class="article-breadcrumb"><strong>Scientific hierarchy:</strong> ${escapeHtml(paradigm.replaceAll("_", " "))} → ${escapeHtml(category)} → ${escapeHtml(familyLabel(item))} → ${escapeHtml(title)} → library implementation / options</p>${support}${scientificFamily}${state.mode === "beginner" ? beginner : advanced}<h4>Implementation provenance</h4><p class="provenance">${provenance}</p>${libraryDetails}<p>MLBench effective defaults and accepted options below come from live discovery. They are not treated as native constructor defaults. Any difference caused by a documented safety or reproducibility override must be checked against the linked installed class API; unverified native values are labelled as such.</p>${taskContract}${costDetail}${parameters}${scientificOptionsHtml(canonical)}${crossReferenceHtml}${usage}${references ? `<h4>References and documentation</h4><ul class="reference-list">${references}</ul>` : ""}<p><a href="#demoSection">See browser illustrations</a></p>`;
}

function articleHtml(item) {
  const title = item.variant_name || item.name || item.id;
  const paradigm = (item.paradigm || item.learning_paradigm || "supervised").replaceAll("_", "-");
  const level = algorithmDifficulty[item.id] || "beginner";
  const deprecated = item.status === "deprecated" || item.implementation_status === "deprecated";
  const supportState = algorithmSupportStatus(item);
  const guarded = item.cost_metadata && (item.cost_metadata.level !== "ordinary" || item.cost_metadata.requires_workload_confirmation);
  const stateBadge = supportState === "deprecated" ? `<span class="status-pill support-gray">Deprecated</span>` : supportState === "unsupported" ? `<span class="status-pill support-red">Unsupported</span>` : supportState === "restricted" ? `<span class="status-pill support-amber">Restricted</span>` : `<span class="status-pill support-green">Supported</span>`;
  const availabilityBadge = item.availability === "unavailable" ? `<span class="status-pill support-amber" data-runtime-availability="unavailable">Optional backend unavailable</span>` : `<span class="status-pill support-green" data-runtime-availability="${escapeHtml(item.availability || "unknown")}">${item.availability === "available" ? "Available" : `Availability ${escapeHtml(item.availability || "unknown")}`}</span>`;
  const costBadge = guarded ? `<span class="status-pill support-amber">Cost varies by configuration</span>` : "";
  const record = runtimeSearchRecords.get(item.id);
  const excerpt = record && searchResultIds?.excerpts?.get(record.identity);
  const excerptHtml = excerpt ? `<span class="knowledge-search-excerpt"><span>${escapeHtml(excerpt.section)}:</span> ${highlightKnowledgeText(excerpt.text, currentSearchQuery)}</span>` : "";
  return `<details class="card" id="algorithm-${escapeHtml(item.id)}" data-algorithm-card data-id="${escapeHtml(item.id)}" data-support="${escapeHtml(supportState)}" data-availability="${escapeHtml(item.availability || "unknown")}" data-paradigm="${escapeHtml(paradigm)}" data-family="${escapeHtml(familyLabel(item))}" data-difficulty="${escapeHtml(level)}"><summary><span class="card-title">${highlightKnowledgeText(title, currentSearchQuery)}</span>${stateBadge}${availabilityBadge}${costBadge}<p class="card-meta">${highlightKnowledgeText(familyLabel(item), currentSearchQuery)} · ${highlightKnowledgeText(categoryLabel(item.category || item.task_type, item.paradigm || item.learning_paradigm), currentSearchQuery)} · ${escapeHtml(paradigm)} · ${escapeHtml(level)}</p>${excerptHtml}</summary><div class="card-body" data-lazy-body></div></details>`;
}

function hydrateDetails(details) {
  if (!details?.matches("details.card[data-algorithm-card]") || !details.open) return;
  const body = details.querySelector(":scope > [data-lazy-body]");
  if (!body || body.dataset.loaded) return;
  const algorithmId = details.dataset.id;
  const item = algorithmId
    ? state.catalog.find((algorithm) => algorithm.id === algorithmId) || canonicalCatalog.find((record) => record.runtimeId === algorithmId)?.registry
    : null;
  if (item) body.innerHTML = articleBodyHtml(item);
  body.dataset.loaded = "true";
}

function makeTaxonomyEducationalRecords(catalog) {
  return catalog.filter((record) => record.kind !== "runtime").map((record) => ({
    canonical_id: record.identity,
    name: record.name,
    official_name: record.name,
    family_name: record.family,
    paradigm: record.paradigm,
    support_status: record.support,
    source_kind: record.sourceEntry?.kind || record.kind,
    source_record: record.sourceEntry || record,
  }));
}

function renderAlgorithms() {
  const search = $("#knowledgeSearch").value.trim();
  currentSearchQuery = search;
  if (!registryReady || !knowledgeSearchIndex.size) { updateSearchStatus(search, 0, Boolean(search)); return; }
  searchResultIds = searchKnowledgeCatalog(knowledgeSearchIndex, search, activeSearchMode === "full-text" ? knowledgeFullTextIndex : null);
  const paradigm = $("#paradigmFilter").value;
  const family = $("#familyFilter").value;
  const difficulty = $("#difficultyFilter").value;
  const topicFilter = $("#topicFilter").value;
  const selectedStatus = $("#supportFilter").value;
  const matchesBase = (item) => (!paradigm || (item.paradigm || item.learning_paradigm) === paradigm) &&
    (!family || familyLabel(item) === family) &&
    (!topicFilter || topicFilter === "algorithm");
  if (activeKnowledgeView === "taxonomy" || activeKnowledgeView === "encyclopedia") {
  const visible = state.catalog.filter((item) => matchesBase(item) && matchesCatalogSearch(runtimeSearchRecords.get(item.id)) &&
    (!difficulty || algorithmDifficulty[item.id] === difficulty) && matchesSupportFilter(item, selectedStatus));
  const categoryFilter = $("#encyclopediaCategoryFilter").value;
  const typeFilter = $("#encyclopediaTypeFilter").value;
  const visibleRuntimeIds = new Set(visible.map((item) => item.id));
  const filteredCanonical = canonicalCatalog.filter((record) => record.kind === "runtime" && visibleRuntimeIds.has(record.runtimeId) &&
    (!categoryFilter || record.sectionId === categoryFilter) && matchesEncyclopediaType(record.sourceEntry || { kind: "algorithm" }, typeFilter));
  const canonicalEducational = taxonomyEducationalCatalog;
  const visibleEducational = canonicalEducational.filter((item) => (!paradigm || item.paradigm === paradigm) && (!family || item.family_name === family) &&
    (!categoryFilter || canonicalSearchRecords.get(item.canonical_id)?.sectionId === categoryFilter) &&
    matchesEncyclopediaType(canonicalSearchRecords.get(item.canonical_id)?.sourceEntry || { kind: item.source_kind }, typeFilter) &&
    (!difficulty || difficulty === "advanced") && matchesCatalogSearch(canonicalSearchRecords.get(item.canonical_id)) &&
    (!selectedStatus || selectedStatus === "all" || item.support_status === selectedStatus));
  const recordPassesTaxonomyFilters = (record) => (!paradigm || record.paradigm === paradigm) && (!family || record.family === family) &&
    (!categoryFilter || record.sectionId === categoryFilter) &&
    matchesEncyclopediaType(record.sourceEntry || { kind: record.kind === "runtime" ? "algorithm" : "concept" }, typeFilter) &&
    (!difficulty || (record.runtimeId ? algorithmDifficulty[record.runtimeId] === difficulty : difficulty === "advanced")) &&
    (!topicFilter || topicFilter === "algorithm") && (!selectedStatus || selectedStatus === "all" || record.support === selectedStatus);
  const includedIdentities = new Set([
    ...filteredCanonical.map((record) => record.identity),
    ...visibleEducational.map((item) => item.canonical_id),
  ]);
  const matchedFamilyNodes = new Set();
  for (const match of searchResultIds?.familyMatches?.values() || []) {
    if ((paradigm && match.paradigm !== paradigm) || (family && match.displayName !== family) || (categoryFilter && match.sectionId !== categoryFilter) || (difficulty && difficulty !== "advanced")) continue;
    for (const node of canonicalTaxonomy.nodes) if (node.type === "family" && !node.recordIdentity && node.name === match.displayName && node.sectionId === match.sectionId) {
      matchedFamilyNodes.add(node.id);
      for (const id of node.childIds) {
        const recordNode = taxonomyNodeById.get(id);
        const record = recordNode?.recordIdentity && taxonomyRecordByIdentity.get(recordNode.recordIdentity);
        if (record && recordPassesTaxonomyFilters(record)) includedIdentities.add(record.identity);
      }
    }
  }
  for (const match of searchResultIds?.domainMatches?.values() || []) {
    if ((paradigm && match.paradigm !== paradigm) || (family && !canonicalCatalog.some((record) => record.sectionId === match.sectionId && record.family === family)) || (categoryFilter && match.sectionId !== categoryFilter)) continue;
    for (const node of canonicalTaxonomy.nodes) if (node.type === "family" && !node.recordIdentity && node.sectionId === match.sectionId) {
      matchedFamilyNodes.add(node.id);
      for (const id of node.childIds) {
        const recordNode = taxonomyNodeById.get(id);
        const record = recordNode?.recordIdentity && taxonomyRecordByIdentity.get(recordNode.recordIdentity);
        if (record && recordPassesTaxonomyFilters(record)) includedIdentities.add(record.identity);
      }
    }
  }
  const familyIds = new Set(matchedFamilyNodes);
  for (const identity of includedIdentities) {
    let node = taxonomyNodeById.get(`record:${identity}`);
    while (node) {
      if (node.type === "family" && !node.recordIdentity) familyIds.add(node.id);
      node = taxonomyNodeById.get(node.primaryParentId || node.parentIds[0]);
    }
  }
  taxonomyEducationalById = new Map(canonicalEducational.map((item) => [item.canonical_id, item]));
  const domains = new Map();
  activeTaxonomyCategoryByKey = new Map();
  const familyGroupFor = (familyNode) => {
    const records = familyNode.childIds.map((id) => taxonomyNodeById.get(id)).filter((node) => node?.recordIdentity && includedIdentities.has(node.recordIdentity));
    const algorithms = records.map((node) => taxonomyRecordByIdentity.get(node.recordIdentity)).filter((record) => record?.runtimeId).map((record) => record.registry);
    const educational = records.map((node) => taxonomyEducationalById.get(node.recordIdentity)).filter(Boolean);
    algorithms.sort((a, b) => (searchResultIds?.rank.get(runtimeSearchRecords.get(a.id)?.identity) ?? 99) - (searchResultIds?.rank.get(runtimeSearchRecords.get(b.id)?.identity) ?? 99) || String(a.name).localeCompare(String(b.name)));
    educational.sort((a, b) => (searchResultIds?.rank.get(a.canonical_id) ?? 99) - (searchResultIds?.rank.get(b.canonical_id) ?? 99) || String(a.name).localeCompare(String(b.name)));
    const legacySectionId = records.map((node) => taxonomyRecordByIdentity.get(node.recordIdentity)?.sectionId)
      .find((id) => encyclopediaSections.some((section) => section.id === id)) || "";
    const familyContext = records.map((node) => taxonomyRecordByIdentity.get(node.recordIdentity)?.familyContext).find(Boolean) || null;
    return { name: familyNode.name, algorithms, educational, familyOnly: matchedFamilyNodes.has(familyNode.id), canonicalNodeId: familyNode.id, legacySectionId, familyContext };
  };
  const tasksByNode = new Map();
  for (const familyId of familyIds) {
    const familyNode = taxonomyNodeById.get(familyId), taskNode = taxonomyNodeById.get(familyNode?.parentIds[0]);
    if (!familyNode || !taskNode) continue;
    const paradigmNode = taxonomyNodeById.get(taskNode.parentIds[0]);
    const domainNode = taxonomyNodeById.get(paradigmNode?.type === "paradigm" ? paradigmNode.parentIds[0] : taskNode.parentIds[0]);
    if (!domainNode) continue;
    if (!domains.has(domainNode.id)) domains.set(domainNode.id, { id: domainNode.id, name: domainNode.name, countIds: new Set(), paradigms: new Map(), categories: [] });
    const domain = domains.get(domainNode.id);
    const task = tasksByNode.get(taskNode.id) || { category: taskNode.name, paradigm: paradigmNode?.type === "paradigm" ? paradigmNode.name : "", taskName: taskNode.name, taxonomyKey: taskNode.id, families: [] };
    task.families.push(familyGroupFor(familyNode));
    tasksByNode.set(taskNode.id, task);
    for (const item of task.families.at(-1).algorithms) domain.countIds.add(runtimeSearchRecords.get(item.id)?.identity);
    for (const item of task.families.at(-1).educational) domain.countIds.add(item.canonical_id);
    if (paradigmNode?.type === "paradigm") {
      if (!domain.paradigms.has(paradigmNode.id)) domain.paradigms.set(paradigmNode.id, { key: paradigmNode.id, name: paradigmNode.name, categories: [] });
      domain.paradigms.get(paradigmNode.id).categories.push(task);
    } else domain.categories.push(task);
    activeTaxonomyCategoryByKey.set(task.taxonomyKey, task);
  }
  for (const domain of domains.values()) {
    for (const paradigm of domain.paradigms.values()) paradigm.categories = [...new Map(paradigm.categories.map((task) => [task.taxonomyKey, task])).values()];
    domain.categories = [...new Map(domain.categories.map((task) => [task.taxonomyKey, task])).values()];
    for (const category of [...domain.categories, ...[...domain.paradigms.values()].flatMap((paradigm) => paradigm.categories)]) {
      category.legacySectionId = category.families.map((family) => family.legacySectionId).find(Boolean) || "";
    }
  }
  activeTaxonomyDomains = [...domains.values()].map((domain) => ({
    ...domain, count: domain.countIds.size,
    paradigms: [...domain.paradigms.values()].map((paradigm) => ({ ...paradigm,
      categories: paradigm.categories.sort((a, b) => compareKnowledgeTaxonomyChildren(paradigm.name, a.taskName, b.taskName)) }))
      .sort((a, b) => compareKnowledgeTaxonomyChildren(domain.name, a.name, b.name)),
    categories: domain.categories.sort((a, b) => compareKnowledgeTaxonomyChildren(domain.name, a.taskName, b.taskName)),
  })).sort((a, b) => compareKnowledgeTaxonomyChildren("Machine Learning Knowledge Center", a.name, b.name));
  const taxonomyCount = includedIdentities.size;
  if (activeKnowledgeView === "taxonomy") {
    $("#algorithmList").innerHTML = activeTaxonomyDomains.map((domain) => taxonomyDomainHtml(domain, search)).join("") + knowledgeLibraryMatchesHtml() || `<p class="empty">No scientific record or library matches these filters. Try clearing a filter or search term.</p>`;
    updateSearchStatus(search, taxonomyCount);
  }
  }
  if (activeKnowledgeView === "encyclopedia") renderEncyclopedia(search);
  if (activeKnowledgeView === "graph") renderTaxonomyGraph(search);
  if (topicFilter && topicFilter !== "algorithm") $("#algorithmSection").hidden = true;
  for (const id of ["guideSection", "demoSection", "datasetSection", "visualGuideSection", "libraryDirectorySection", "learningPathSection", "comparisonSection", "unimplementedSection"]) {
    const section = document.getElementById(id);
    if (section) section.hidden = false;
  }
}

function updateSearchModeHelp() {
  const description = $("#knowledgeSearchDescription");
  if (!description) return;
  description.textContent = activeSearchMode === "full-text"
    ? "Full-Text Search also scans local article explanations, equations, compatibility notes, and references. Its index builds only when you search."
    : "Quick Search finds names, aliases, scientific categories, variants, options, libraries, and support metadata.";
}

function updateSearchStatus(query, count, loading = false) {
  const status = $("#knowledgeSearchStatus");
  if (!status) return;
  const normalizedQuery = String(query || "").trim();
  if (!normalizedQuery) { status.textContent = ""; return; }
  const mode = activeSearchMode === "full-text" ? "Full-Text Search" : "Quick Search";
  status.textContent = loading
    ? `${mode} is searching local Knowledge Center content…`
    : count === 0 ? `No records match “${normalizedQuery}” in ${mode}.`
      : `${count} canonical ${count === 1 ? "record matches" : "records match"} “${normalizedQuery}” in ${mode}.`;
}

function updateFamilyFilter() {
  const select = $("#familyFilter");
  if (!select) return;
  const selected = select.value;
  const families = [...new Set([
    ...canonicalCatalog.map((record) => record.family),
    ...state.catalog.map((record) => record.family_name),
  ].filter(Boolean))].sort((left, right) => left.localeCompare(right));
  select.innerHTML = `<option value="">All families</option>${families.map((family) => `<option value="${escapeHtml(family)}">${escapeHtml(family)}</option>`).join("")}`;
  select.value = families.includes(selected) ? selected : "";
}

function expansionToken(details) {
  if (details.matches(".knowledge-domain")) return { type: "domain", value: details.dataset.taxonomyDomain };
  if (details.matches(".knowledge-paradigm")) return { type: "paradigm", value: details.dataset.paradigmKey };
  if (details.matches(".knowledge-category")) return { type: "category", value: details.dataset.categoryKey };
  if (details.matches(".knowledge-family")) return { type: "family", value: details.dataset.familyName };
  if (details.matches(".card[data-algorithm-card]")) return { type: "algorithm", value: details.dataset.id };
  if (details.matches(".educational-entry[data-taxonomy-educational]")) return { type: "educational", value: details.dataset.taxonomyEducational };
  if (details.matches(".encyclopedia-entry[id]")) return { type: "article", value: details.id };
  return null;
}

function captureKnowledgeExpansion() {
  const snapshot = { encyclopedia: [], taxonomy: [] };
  for (const [view, selector] of [["encyclopedia", "#encyclopediaList"], ["taxonomy", "#algorithmList"]]) {
    const host = $(selector);
    for (const details of host.querySelectorAll("details[open]")) {
      if (!expansionToken(details)) continue;
      const path = [];
      let current = details;
      while (current && current !== host) {
        const token = expansionToken(current);
        if (token) path.push(token);
        current = current.parentElement?.closest("details") || null;
      }
      if (path.length) snapshot[view].push(path.reverse());
    }
  }
  return snapshot;
}

function restoreKnowledgeExpansion(snapshot) {
  for (const [view, paths] of Object.entries(snapshot || {})) {
    const host = view === "encyclopedia" ? $("#encyclopediaList") : $("#algorithmList");
    for (const path of paths || []) {
      let scope = host;
      for (const token of path) {
        const selector = ({
          domain: ".knowledge-domain", paradigm: ".knowledge-paradigm", category: ".knowledge-category",
          family: ".knowledge-family", algorithm: "details.card[data-algorithm-card]",
          educational: ".educational-entry[data-taxonomy-educational]", article: ".encyclopedia-entry[id]",
        })[token.type];
        const property = ({ domain: "taxonomyDomain", paradigm: "paradigmKey", category: "categoryKey", family: "familyName", algorithm: "id", educational: "taxonomyEducational", article: "id" })[token.type];
        const next = [...scope.querySelectorAll(selector || "")].find((item) => (token.type === "article" ? item.id : item.dataset[property]) === token.value);
        if (!next) break;
        next.open = true;
        if (["domain", "paradigm", "category", "family", "educational"].includes(token.type)) hydrateTaxonomyBranch(next, view);
        if (token.type === "algorithm") hydrateDetails(next);
        scope = next;
      }
    }
  }
}

function bindControls() {
  let unbindSearch = null;
  const renderAndLoadDetails = async (context) => {
    unbindSearch?.cancelPending();
    if (context?.view) activeKnowledgeView = context.view;
    const query = $("#knowledgeSearch").value.trim();
    const requestVersion = ++searchRequestVersion;
    if (query && !currentSearchQuery && !preSearchExpansionSnapshot) preSearchExpansionSnapshot = captureKnowledgeExpansion();
    if (!registryReady) {
      updateSearchStatus(query, 0, Boolean(query));
      return;
    }
    if (!knowledgeSearchIndex.size) await ensureEncyclopedia();
    if (requestVersion !== searchRequestVersion) return;
    if (activeSearchMode === "full-text" && query) {
      updateSearchStatus(query, 0, true);
      knowledgeFullTextIndexPromise ||= buildKnowledgeFullTextIndex(canonicalCatalog);
      knowledgeFullTextIndex = await knowledgeFullTextIndexPromise;
      if (requestVersion !== searchRequestVersion || activeSearchMode !== "full-text" || query !== $("#knowledgeSearch").value.trim()) return;
    }
    renderAlgorithms();
    if (!query && preSearchExpansionSnapshot) {
      restoreKnowledgeExpansion(preSearchExpansionSnapshot);
      preSearchExpansionSnapshot = null;
    }
    if (!encyclopediaSections.length) void ensureEncyclopedia();
  };
  unbindSearch = bindKnowledgeSearch($("#knowledgeSearch"), renderAndLoadDetails, 180);
  $("#knowledgeSearchMode").addEventListener("change", () => {
    activeSearchMode = $("#knowledgeSearchMode").value === "full-text" ? "full-text" : "quick";
    updateSearchModeHelp();
    void renderAndLoadDetails();
  });
  for (const selector of ["#paradigmFilter", "#familyFilter", "#topicFilter", "#difficultyFilter", "#supportFilter", "#encyclopediaCategoryFilter", "#encyclopediaTypeFilter"]) $(selector).addEventListener("input", renderAndLoadDetails);
  for (const selector of ["#difficultyFilter", "#supportFilter", "#encyclopediaCategoryFilter", "#encyclopediaTypeFilter"]) $(selector).addEventListener("change", renderAndLoadDetails);
  document.querySelectorAll("[data-mode]").forEach((button) => button.addEventListener("click", () => {
    state.mode = button.dataset.mode;
    document.querySelectorAll("[data-mode]").forEach((item) => item.setAttribute("aria-pressed", String(item === button)));
    renderAlgorithms();
  }));
  bindKnowledgeViewTabs(document.querySelectorAll("[data-knowledge-view]"), {
    encyclopedia: [$("#encyclopediaNavigation"), $("#encyclopediaList")], taxonomy: $("#algorithmSection"), graph: $("#graphSection"),
  }, renderAndLoadDetails);
  $("#encyclopediaList").addEventListener("toggle", (event) => hydrateEncyclopediaBranch(event.target), true);
  $("#taxonomyExpandAll").addEventListener("click", () => {
    for (const selector of [".knowledge-domain", ".knowledge-paradigm", ".knowledge-category", ".knowledge-family"]) {
      for (const branch of document.querySelectorAll(`#algorithmList ${selector}`)) { branch.open = true; hydrateTaxonomyBranch(branch); }
    }
    for (const article of document.querySelectorAll("#algorithmList details")) {
      article.open = true;
      hydrateTaxonomyBranch(article);
      hydrateDetails(article);
    }
  });
  $("#taxonomyCollapseAll").addEventListener("click", () => document.querySelectorAll("#algorithmList details").forEach((branch) => { branch.open = false; }));
  $("#algorithmList").addEventListener("click", (event) => {
    const articleButton = event.target.closest("[data-taxonomy-open-article]");
    if (articleButton) { openCanonicalEncyclopediaArticle(articleButton.dataset.taxonomyOpenArticle); return; }
    const summary = event.target.closest(".knowledge-domain > summary,.knowledge-paradigm > summary,.knowledge-category > summary,.knowledge-family > summary");
    if (summary) updateTaxonomySelection(summary.parentElement);
  });
  $("#graphShowMore").addEventListener("click", () => {
    if (currentSearchQuery && graphMatchLimit < graphMatchedIdentities.length) graphMatchLimit += 40;
    else if (graphOmitted.parentId) graphChildLimits.set(graphOmitted.parentId, (graphChildLimits.get(graphOmitted.parentId) || 40) + 40);
    renderTaxonomyGraph(currentSearchQuery);
  });
  $("#graphFit").addEventListener("click", fitTaxonomyGraph);
  $("#graphReset").addEventListener("click", () => { graphExpandedNodeIds = new Set(canonicalTaxonomy ? [canonicalTaxonomy.rootId] : []); graphChildLimits.clear(); graphSelectedNodeId = null; graphViewport = { x: 0, y: 0, scale: 1 }; graphMatchLimit = 40; renderTaxonomyGraph(currentSearchQuery); });
  $("#graphZoomIn").addEventListener("click", () => { graphViewport.scale = Math.min(3, graphViewport.scale * 1.2); updateGraphViewport(); });
  $("#graphZoomOut").addEventListener("click", () => { graphViewport.scale = Math.max(.25, graphViewport.scale / 1.2); updateGraphViewport(); });
  $("#graphSelection").addEventListener("click", (event) => {
    const ancestorId = event.target.closest("[data-graph-ancestor-id]")?.dataset.graphAncestorId;
    if (ancestorId) { graphSelectedNodeId = ancestorId; for (const ancestor of graphNodeAncestors(ancestorId)) graphExpandedNodeIds.add(ancestor.id); renderTaxonomyGraph(currentSearchQuery); return; }
    if (event.target.closest("#graphOpenArticle")) {
      const node = taxonomyNodeById.get(graphSelectedNodeId);
      if (node?.recordIdentity) openCanonicalEncyclopediaArticle(node.recordIdentity);
    }
  });
  const graphSvg = $("#taxonomyGraph");
  const onGraphNodeActivate = (nodeId) => {
    const node = taxonomyNodeById.get(nodeId);
    if (!node) return;
    graphSelectedNodeId = nodeId;
    if (node.childIds.length) {
      if (graphExpandedNodeIds.has(nodeId)) graphExpandedNodeIds.delete(nodeId);
      else graphExpandedNodeIds.add(nodeId);
    }
    renderTaxonomyGraph(currentSearchQuery);
  };
  graphSvg.addEventListener("click", (event) => {
    const group = event.target.closest("[data-graph-node-id]");
    if (group) onGraphNodeActivate(group.dataset.graphNodeId);
  });
  graphSvg.addEventListener("keydown", (event) => {
    if (!["Enter", " "].includes(event.key)) return;
    const group = event.target.closest("[data-graph-node-id]");
    if (group) { event.preventDefault(); onGraphNodeActivate(group.dataset.graphNodeId); }
  });
  graphSvg.addEventListener("wheel", (event) => {
    event.preventDefault(); graphViewport.scale = Math.max(.25, Math.min(3, graphViewport.scale * (event.deltaY < 0 ? 1.12 : .89))); updateGraphViewport();
  }, { passive: false });
  graphSvg.addEventListener("pointerdown", (event) => {
    if (event.target.closest("[data-graph-node-id]")) return;
    graphDragging = { x: event.clientX, y: event.clientY }; graphSvg.setPointerCapture?.(event.pointerId);
  });
  graphSvg.addEventListener("pointermove", (event) => {
    if (!graphDragging) return;
    graphViewport.x += event.clientX - graphDragging.x; graphViewport.y += event.clientY - graphDragging.y;
    graphDragging = { x: event.clientX, y: event.clientY }; updateGraphViewport();
  });
  const stopGraphDrag = () => { graphDragging = null; };
  graphSvg.addEventListener("pointerup", stopGraphDrag); graphSvg.addEventListener("pointercancel", stopGraphDrag); graphSvg.addEventListener("pointerleave", stopGraphDrag);
  $("#algorithmList").addEventListener("toggle", (event) => {
    updateTaxonomySelection(event.target);
    hydrateTaxonomyBranch(event.target);
    hydrateDetails(event.target);
  }, true);
  $("#encyclopediaList").addEventListener("toggle", (event) => {
    hydrateEncyclopediaBranch(event.target);
    hydrateDetails(event.target);
  }, true);
  window.addEventListener("hashchange", openHashTarget);
}

async function openHashTarget() {
  const hash = decodeURIComponent(location.hash.slice(1));
  if (hash.startsWith("algorithm/")) {
    const id = hash.slice("algorithm/".length);
    await ensureEncyclopedia();
    if (activeKnowledgeView !== "taxonomy") $("#taxonomyTab")?.click();
    let card = document.getElementById(`algorithm-${id}`);
    if (!card && runtimeSearchRecords.has(id)) {
      $("#knowledgeSearch").value = "";
      for (const selector of ["#paradigmFilter", "#familyFilter", "#topicFilter", "#difficultyFilter", "#encyclopediaCategoryFilter", "#encyclopediaTypeFilter"]) $(selector).value = "";
      $("#supportFilter").value = "all";
      renderAlgorithms();
      const record = runtimeSearchRecords.get(id);
      const targetNode = taxonomyNodeById.get(`record:${record.identity}`);
      const path = [];
      let node = targetNode;
      while (node && node.type !== "root") { path.unshift(node); node = taxonomyNodeById.get(node.primaryParentId || node.parentIds[0]); }
      let parent = $("#algorithmList");
      for (const branch of path) {
        let element = null;
        if (branch.type === "domain") element = [...parent.querySelectorAll(".knowledge-domain")].find((item) => item.dataset.taxonomyDomain === branch.id);
        else if (branch.type === "paradigm") element = [...parent.querySelectorAll(".knowledge-paradigm")].find((item) => item.dataset.paradigmKey === branch.id);
        else if (branch.type === "task") element = [...parent.querySelectorAll(".knowledge-category")].find((item) => item.dataset.categoryKey === branch.id);
        else if (branch.type === "family") element = [...parent.querySelectorAll(".knowledge-family")].find((item) => item.dataset.familyName === branch.name);
        if (element) { element.open = true; hydrateTaxonomyBranch(element); parent = element; }
      }
      card = document.getElementById(`algorithm-${id}`);
    }
    if (card) { card.open = true; hydrateDetails(card); card.scrollIntoView({ block: "start", behavior: "smooth" }); }
  } else if (hash.startsWith("topic/")) {
    const key = hash.slice("topic/".length);
    const section = document.getElementById(`topic-${key}`);
    if (section) { section.open = true; hydrateDetails(section); section.scrollIntoView({ block: "start", behavior: "smooth" }); }
    else if (legacyGuideDestinations.has(hash)) location.assign(legacyGuideDestinations.get(hash));
  } else if (hash.startsWith("encyclopedia-topic-")) {
    await ensureEncyclopedia();
    if (activeKnowledgeView !== "encyclopedia") $("#encyclopediaTab").click();
    let target = document.getElementById(hash);
    const record = encyclopediaEntryLookup.get(hash);
    if (!target && record) {
      if ($("#knowledgeSearch").value || $("#encyclopediaCategoryFilter").value || $("#familyFilter").value || $("#supportFilter").value !== "all") {
        $("#knowledgeSearch").value = "";
        $("#encyclopediaCategoryFilter").value = "";
        $("#familyFilter").value = "";
        $("#supportFilter").value = "all";
        renderAlgorithms();
      }
      const family = openCanonicalEncyclopediaPath(record.section.id, record.group.name);
      if (family && !document.getElementById(hash)) {
        const template = document.createElement("template");
        template.innerHTML = encyclopediaEntryHtml(record.section, record.group, record.entry);
        if (template.content.firstElementChild) family.append(template.content.firstElementChild);
      }
      target = document.getElementById(hash);
    }
    if (target) { target.open = true; hydrateEncyclopediaBranch(target); target = document.getElementById(hash) || target; target.closest(".encyclopedia-family")?.setAttribute("open", ""); target.scrollIntoView({ block: "start", behavior: "smooth" }); }
    else if (legacyResourceDestinations.has(hash)) {
      const destination = legacyResourceDestinations.get(hash);
      location.assign(destination.includes("#") ? destination : `${destination}#${encodeURIComponent(hash)}`);
    }
  } else if (hash.startsWith("encyclopedia-family-")) {
    await ensureEncyclopedia();
    if (activeKnowledgeView !== "encyclopedia") $("#encyclopediaTab").click();
    const record = encyclopediaSections.flatMap((section) => section.groups.map((group) => ({ section, group,
      id: `encyclopedia-family-${section.id}-${encyclopediaSlug(group.name)}` })).filter((item) => item.id === hash))[0];
    if (record) {
      $("#knowledgeSearch").value = "";
      $("#encyclopediaCategoryFilter").value = "";
      $("#familyFilter").value = "";
      $("#supportFilter").value = "all";
      renderAlgorithms();
      const family = openCanonicalEncyclopediaPath(record.section.id, record.group.name);
      if (family) { family.open = true; hydrateEncyclopediaBranch(family); family.scrollIntoView({ block: "start", behavior: "smooth" }); }
    } else if (legacyResourceDestinations.has(hash)) location.assign(legacyResourceDestinations.get(hash));
  } else if (hash.startsWith("encyclopedia-")) {
    await ensureEncyclopedia();
    if (activeKnowledgeView !== "encyclopedia") $("#encyclopediaTab").click();
    const sectionId = hash.slice("encyclopedia-".length);
    const target = document.getElementById(hash) || openCanonicalEncyclopediaPath(sectionId);
    if (target) target.scrollIntoView({ block: "start", behavior: "smooth" });
    else if (legacyResourceDestinations.has(hash)) location.assign(legacyResourceDestinations.get(hash));
  }
}

async function initialize() {
  bindControls();
  updateSearchModeHelp();
  const cachedCatalog = readCatalog();
  const cachedRegistryCount = readRegistryCount();
  state.installedVersions = readInstalledVersions();
  state.registryCount = cachedRegistryCount ?? cachedCatalog.length;
  state.catalog = selectableAlgorithms(cachedCatalog);
  const needsDiscoveryRefresh = !state.catalog.length || cachedRegistryCount === null || !knowledgeCatalogIsFresh(readCatalogUpdatedAt()) || knowledgeCatalogNeedsNativeDefaultRefresh(cachedCatalog);
  if (!Object.keys(state.installedVersions).length) state.installedVersions = Object.assign({}, ...state.catalog.map((item) => item.implementation_metadata?.installed_versions || {}));
  registryReady = true;
  const status = $("#coverageStatus");
  const notice = $("#catalogNotice");
  const updateCatalogStatus = (refreshError = null, refreshing = false) => {
    const coverage = validateKnowledgeCoverage(state.catalog);
    if (state.catalog.length && coverage.ok) {
      status.textContent = refreshing ? `Showing the saved snapshot while the existing discovery request refreshes ${coverage.total} selectable algorithms.`
        : `${coverage.total} selectable algorithms covered · aliases reuse their canonical topic · Knowledge Center v${KNOWLEDGE_VERSION}.`;
      notice.hidden = !refreshing && !refreshError;
      if (refreshing) notice.textContent = "Educational content is ready. Runtime execution and parameter metadata are being refreshed from the existing discovery request.";
      else if (refreshError) notice.textContent = `Educational content is available. Could not refresh the saved executable snapshot (${refreshError.message || "discovery request failed"}); runtime metadata may be stale.`;
    } else if (state.catalog.length) {
      status.textContent = `Catalog coverage check: ${coverage.total} selectable algorithms; missing guides: ${coverage.missing.join(", ") || "none"}; obsolete guide IDs: ${coverage.unknown.join(", ") || "none"}; duplicate topic IDs: ${coverage.duplicates.join(", ") || "none"}.`;
      notice.hidden = false;
      notice.textContent = "The registry and educational topic map differ. See the coverage details above before relying on full coverage.";
    } else {
      status.textContent = "Educational content is ready. The executable algorithm catalog is unavailable until discovery succeeds.";
      notice.hidden = !refreshError;
      notice.textContent = refreshError
        ? `Educational articles remain available. The executable catalog could not be loaded (${refreshError.message || "discovery request failed"}).`
        : "Runtime algorithm and parameter status will appear when the existing discovery request completes.";
    }
  };
  updateCatalogStatus(null, needsDiscoveryRefresh);
  await ensureEncyclopedia();
  if (!encyclopediaSections.length) {
    status.textContent = "Local educational content could not be initialized. Reload the page; the executable discovery request is separate.";
    notice.hidden = false;
    notice.textContent = "The local Knowledge Center modules failed to initialize. Check the browser console and served JavaScript assets.";
  }
  if (needsDiscoveryRefresh) {
    void fetchAlgorithms().then(async (discovery) => {
      if (!Array.isArray(discovery.algorithms)) throw new Error("The discovery response did not include an algorithm catalog.");
      state.registryCount = discovery.algorithms.length;
      state.catalog = selectableAlgorithms(discovery.algorithms);
      state.installedVersions = discovery.installed_versions || {};
      encyclopediaModulePromise = null;
      knowledgeFullTextIndex = null;
      knowledgeFullTextIndexPromise = null;
      updateCatalogStatus();
      await ensureEncyclopedia();
    }).catch((error) => updateCatalogStatus(error));
  }
  updateFamilyFilter();
  const initializationSearchVersion = searchRequestVersion;
  const startupQuery = $("#knowledgeSearch").value.trim();
  if (startupQuery) {
    await ensureEncyclopedia();
    if (activeSearchMode === "full-text" && $("#knowledgeSearch").value.trim()) {
      knowledgeFullTextIndexPromise ||= buildKnowledgeFullTextIndex(canonicalCatalog);
      knowledgeFullTextIndex = await knowledgeFullTextIndexPromise;
    }
  }
  if (initializationSearchVersion === searchRequestVersion) renderAlgorithms();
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
