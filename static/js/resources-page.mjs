const escapeHtml = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const slug = (value) => String(value).toLowerCase().normalize("NFKD").replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
const root = document.querySelector("[data-resource-page]");
const search = document.querySelector("#resourceSearch");
const status = document.querySelector("#resourceStatus");
const content = document.querySelector("#resourceContent");
const empty = document.querySelector("#resourceEmpty");
const libraryFilterIds = ["libraryCategoryFilter", "libraryDomainFilter", "libraryIntegrationFilter", "libraryAvailabilityFilter", "libraryMaintenanceFilter"];
const libraryFilters = libraryFilterIds.map((id) => document.getElementById(id)).filter(Boolean);
let activeLibraries = [];

function cardHtml(title, body, searchable = "") {
  return `<details class="resource-card" data-search-text="${escapeHtml(`${title} ${searchable}`.toLowerCase())}"><summary>${escapeHtml(title)}</summary><div class="resource-card-body">${body}</div></details>`;
}

function renderLibraryDirectory(module) {
  if (search && !search.value) search.value = new URLSearchParams(location.search).get("q") || "";
  const runtime = (() => { try { return JSON.parse(sessionStorage.getItem("mlbench.knowledge.algorithm-catalog.v1") || "[]"); } catch { return []; } })();
  activeLibraries = module.synchronizeLibraryImplementations(module.libraryEntries, runtime).map((library) => ({
    ...library,
    maintenanceStatus: /archived|retired|discontinued/i.test(library.maintenance || "") ? "archived" : /maintenance phase|maintenance only/i.test(library.maintenance || "") ? "maintenance" : "unverified",
  }));
  const selectValues = [
    [...new Set(activeLibraries.map((item) => item.category))].sort(),
    [...new Set(activeLibraries.flatMap((item) => item.scientific_domains || []))].sort(),
  ];
  libraryFilters.slice(0, 2).forEach((select, index) => {
    const prompt = index === 0 ? "All categories" : "All domains";
    select.innerHTML = `<option value="all">${prompt}</option>${selectValues[index].map((value) => `<option value="${escapeHtml(value)}">${escapeHtml(value)}</option>`).join("")}`;
  });
  const groups = new Map();
  for (const library of activeLibraries) {
    const group = groups.get(library.category) || [];
    group.push(library);
    groups.set(library.category, group);
  }
  content.innerHTML = [...groups].map(([category, libraries]) => `<section class="resource-group"><h2>${escapeHtml(category)}</h2>${libraries.map((library) => {
    const links = [["Homepage", library.homepage], ["Documentation", library.documentation], ["API reference", library.api_reference], ["Source repository", library.source]].filter(([, href]) => href);
    const mappings = library.mappings.map((mapping) => {
      const href = mapping.algorithmId ? `/knowledge-center.html#algorithm/${encodeURIComponent(mapping.algorithmId)}`
        : mapping.articleHash ? `/knowledge-center.html#${encodeURIComponent(mapping.articleHash)}` : "/knowledge-center.html";
      const implementationLabel = mapping.role === "infrastructure" ? "MLBench infrastructure dependency" : mapping.executable ? mapping.implementation === "custom" ? "MLBench custom implementation" : "MLBench native library implementation" : "Not verified in the current registry";
      const availabilityLabel = mapping.availabilityStatus === "available" ? "Available" : mapping.availabilityStatus === "unavailable" ? "Optional backend unavailable" : `Availability ${mapping.availabilityStatus}`;
      const provenance = [mapping.implementationMetadata.library, mapping.implementationMetadata.class, ...Object.entries(mapping.implementationMetadata.installed_versions || {}).map(([name, version]) => `${name} ${version}`)].filter(Boolean).join(" · ");
      const parameterNames = Object.keys(mapping.parameterSchema);
      const parameterDetails = parameterNames.length || Object.keys(mapping.restrictions).length || mapping.optionalDependencies.length
        ? `<details class="library-mapping-details"><summary>Registry parameters and restrictions</summary>${parameterNames.length ? `<p><strong>Exposed parameters and supported values:</strong> <code>${escapeHtml(JSON.stringify(mapping.parameterSchema))}</code></p><p><strong>Defaults:</strong> <code>${escapeHtml(JSON.stringify(mapping.defaults))}</code></p>` : ""}${mapping.optionalDependencies.length ? `<p><strong>Optional dependencies:</strong> ${mapping.optionalDependencies.map(escapeHtml).join(", ")}</p>` : ""}${mapping.availabilityReason ? `<p><strong>Availability:</strong> ${escapeHtml(mapping.availabilityReason)}</p>` : ""}${Object.keys(mapping.restrictions).length ? `<p><strong>Restrictions:</strong> <code>${escapeHtml(JSON.stringify(mapping.restrictions))}</code></p>` : ""}</details>` : "";
      return `<li><a href="${escapeHtml(href)}">${escapeHtml(mapping.className)}</a>${mapping.importPath ? ` <code>${escapeHtml(mapping.importPath)}</code>` : ""}${mapping.api ? ` · <a href="${escapeHtml(mapping.api)}" target="_blank" rel="noopener noreferrer">API</a>` : ""}${mapping.equivalence ? `<p class="mapping-note">${escapeHtml(mapping.equivalence)}</p>` : ""} <span class="status-pill">${implementationLabel}</span> <span class="status-pill ${mapping.availabilityStatus === "available" ? "support-green" : "support-amber"}" data-implementation-availability="${escapeHtml(mapping.availabilityStatus)}">${escapeHtml(availabilityLabel)}</span>${provenance ? `<p><strong>Provenance:</strong> ${escapeHtml(provenance)}</p>` : ""}${parameterDetails}</li>`;
    }).join("");
    const version = library.verifiedInstalledVersion || library.version;
    const verificationGaps = library.verification_gaps?.length ? `<details class="library-verification-gaps"><summary>Unverified metadata and compatibility questions</summary><ul>${library.verification_gaps.map((gap) => `<li>${escapeHtml(gap)}</li>`).join("")}</ul></details>` : "";
    const parent = activeLibraries.find((candidate) => candidate.id === library.parent_library_id);
    const children = activeLibraries.filter((candidate) => candidate.parent_library_id === library.id);
    const components = library.components || [];
    const componentHtml = components.length ? `<h4>Components and capabilities</h4><ul>${components.map((component) => `<li>${activeLibraries.some((candidate) => candidate.id === component.id) ? `<a href="#library-${escapeHtml(slug(component.id))}"><strong>${escapeHtml(component.name)}</strong></a>` : `<strong>${escapeHtml(component.name)}</strong>`} — ${escapeHtml(component.purpose)} ${component.representative ? `<span>${escapeHtml(component.representative)}</span>` : ""} ${component.requirements ? `<span>${escapeHtml(component.requirements)}</span>` : ""} ${component.distribution ? `<code>${escapeHtml(component.distribution)}</code>` : ""} ${component.import_namespace ? `<code>${escapeHtml(component.import_namespace)}</code>` : ""} ${component.documentation ? `<a href="${escapeHtml(component.documentation)}" target="_blank" rel="noopener noreferrer">Documentation</a>` : ""}${component.api_reference ? ` · <a href="${escapeHtml(component.api_reference)}" target="_blank" rel="noopener noreferrer">API reference</a>` : ""}</li>`).join("")}</ul>` : "";
    const parentHtml = parent ? `<p><strong>Parent project:</strong> <a href="#library-${escapeHtml(slug(parent.id))}">${escapeHtml(parent.name)}</a></p>` : "";
    const integrationDescription = library.integrationStatus === "executable" ? "Provides an existing MLBench estimator implementation; see each exact class mapping below." : library.integrationStatus === "supporting" ? "Used as supporting infrastructure by existing custom implementations; it is not an estimator backend." : library.integration_status;
    const body = `<p>${escapeHtml(library.purpose || library.domains)}</p>${parentHtml}<dl><dt>Identity type</dt><dd>${escapeHtml(library.identity_type)}</dd><dt>Distribution</dt><dd>${escapeHtml(library.distribution || "Not applicable or not verified")}</dd><dt>Import namespace</dt><dd>${escapeHtml(library.import_namespace || "Not applicable or not verified")}</dd><dt>Scientific domains</dt><dd>${escapeHtml(library.scientific_domains.join("; "))}</dd><dt>Applicable learning paradigms</dt><dd>${escapeHtml(library.learning_paradigms.join("; ") || "Not applicable or not verified")}</dd><dt>Availability</dt><dd>${escapeHtml(library.verifiedInstalledVersion ? `Installed version verified from the current discovery snapshot: ${library.verifiedInstalledVersion}.` : library.availability)}</dd><dt>MLBench integration</dt><dd>${escapeHtml(integrationDescription)}</dd><dt>License</dt><dd>${escapeHtml(library.license)}</dd><dt>Version</dt><dd>${escapeHtml(version)}</dd><dt>Maintenance</dt><dd>${escapeHtml(library.maintenance)}</dd><dt>Representative capabilities</dt><dd>${escapeHtml(library.representative || "See official documentation.")}</dd><dt>Compatibility / cost</dt><dd>${escapeHtml(library.requirements)}</dd><dt>Verification</dt><dd>${escapeHtml(library.verification || "Existing record; not re-verified in this phase.")}${library.verified_on ? ` (${escapeHtml(library.verified_on)})` : ""}</dd></dl>${componentHtml}<ul>${links.map(([label, href]) => `<li><a href="${escapeHtml(href)}" target="_blank" rel="noopener noreferrer">${escapeHtml(label)}</a></li>`).join("")}</ul>${verificationGaps}${mappings.length ? `<h4>Scientific algorithm mappings</h4><ul>${mappings}</ul>` : "<p>No canonical algorithm-to-library implementation mapping has been verified.</p>"}`;
    const searchText = [...Object.values(library).flat(4), parent?.name, ...children.map((item) => item.name)].filter(Boolean).join(" ").toLowerCase();
    return `<details id="library-${escapeHtml(slug(library.id))}" class="resource-card library-card" data-library-id="${escapeHtml(library.id)}" data-category="${escapeHtml(library.category)}" data-domains="${escapeHtml(library.scientific_domains.join("|"))}" data-integration="${library.integrationStatus}" data-availability="${library.availabilityStatus}" data-maintenance="${library.maintenanceStatus}" data-search-text="${escapeHtml(searchText)}"><summary>${escapeHtml(library.name)} <span class="status-pill">${library.integrationStatus === "executable" ? "MLBench estimator integration" : library.integrationStatus === "supporting" ? "MLBench infrastructure" : library.maintenanceStatus === "archived" ? "Archived" : "Educational reference"}</span></summary><div class="resource-card-body">${body}</div></details>`;
  }).join("")}</section>`).join("");
  const applyLibraryFilters = () => {
    const [category, domain, integration, availability, maintenance] = libraryFilters.map((filter) => filter.value || "all");
    const visibleIds = new Set(module.filterLibraryEntries(activeLibraries, {
      query: search?.value || "", category, domain, integration, availability, maintenance,
    }).map((item) => item.id));
    for (const card of content.querySelectorAll(".library-card")) {
      card.hidden = !visibleIds.has(card.dataset.libraryId);
    }
    for (const group of content.querySelectorAll(".resource-group")) group.hidden = !group.querySelector(".library-card:not([hidden])");
    if (empty) empty.hidden = visibleIds.size > 0;
    status.textContent = `${visibleIds.size} of ${activeLibraries.length} unique library records match. Installed packages and executable integrations are counted separately.`;
  };
  search?.addEventListener("input", applyLibraryFilters);
  for (const filter of libraryFilters) filter.addEventListener("change", applyLibraryFilters);
  applyLibraryFilters();
}

function renderEncyclopedia(modules, page, catalog = []) {
  const sections = page === "mathematics"
    ? modules.encyclopediaSections.filter((section) => ["foundations", "evaluation", "optimization"].includes(section.id))
    : page === "optimization"
      ? modules.encyclopediaSections.filter((section) => section.id === "optimization").map((section) => ({
        ...section, groups: section.groups.filter((family) => family.resourcePage === "optimization"),
      }))
    : modules.encyclopediaSections.filter((section) => ["deep", "generative", "time-series", "paradigms", "specialized", "responsible", "ml-systems"].includes(section.id));
  content.innerHTML = sections.map((section) => `<section class="resource-group" id="resource-${escapeHtml(section.id)}"><h2>${escapeHtml(section.title)}</h2><p>${escapeHtml(section.summary)}</p>${section.groups.map((family) => {
    const familyId = `resource-family-${section.id}-${slug(family.name)}`;
    return `<details class="resource-family" id="${escapeHtml(familyId)}" data-optimization-family="${escapeHtml(family.name)}"><summary>${escapeHtml(family.name)}</summary><div class="resource-card-body"><p><strong>Scientific purpose:</strong> ${escapeHtml(family.purpose)}</p><p><strong>Mathematical formulation:</strong> <code>${escapeHtml(family.math)}</code></p><p><strong>Operating principle:</strong> ${escapeHtml(family.process)}</p><p><strong>Assumptions:</strong> ${escapeHtml(family.assumptions)}</p><p><strong>Complexity:</strong> ${escapeHtml(family.complexity)}</p><p><strong>Advantages:</strong> ${escapeHtml(family.strengths)}</p><p><strong>Limitations:</strong> ${escapeHtml(family.limits)}</p>${family.entries.map((entry) => {
      const refList = [...new Set([...(entry.references || []), ...(family.references || [])])].map((url) => `<li><a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(new URL(url, location.origin).hostname)}</a></li>`).join("");
      const runtime = [...(entry.runtime_ids || []), ...(entry.runtime_id ? [entry.runtime_id] : [])];
      const statusLabel = modules.knowledgeSupportStatuses[entry.support_status]?.label || "Unverified";
      const runtimeLink = runtime.length ? `<p><strong>MLBench:</strong> ${runtime.map((id) => `<a href="/knowledge-center.html#algorithm/${escapeHtml(id)}">${escapeHtml(id)}</a>`).join(", ")}</p>` : `<p><strong>MLBench:</strong> educational only; no executable ID is declared.</p>`;
      const body = `<p>${escapeHtml(entry.description || "No entry-specific description is recorded.")}</p><p><strong>Implementation:</strong> ${escapeHtml(entry.implementation)}</p><p><strong>Declared variants:</strong> ${escapeHtml(entry.variants)}</p><p><strong>Objective:</strong> ${escapeHtml(entry.objective)}</p><p><strong>Cost:</strong> ${escapeHtml(entry.cost)}</p><p><strong>Support status:</strong> ${escapeHtml(statusLabel)}</p>${runtimeLink}<ul>${refList}</ul>`;
      const relatedSearchNames = (entry.cross_references || []).map((id) => catalog.find((record) => record.educationalId === id || record.identity === id)?.name).filter(Boolean);
      const searchable = [entry.name, entry.kind, ...(entry.aliases || []), ...relatedSearchNames, entry.variants, entry.description, entry.implementation, entry.objective, entry.cost, entry.library_availability, entry.support_status, ...(entry.references || []), family.name, family.purpose, family.math, family.process].join(" ");
      const canonicalHash = `encyclopedia-topic-${section.id}-${slug(family.name)}-${slug(entry.name)}`;
      const canonicalIdentity = entry.article?.id ? `education:${entry.article.id}` : `topic:${section.id}:${slug(family.name)}:${slug(entry.name)}`;
      const relatedLinks = (entry.cross_references || []).map((id) => catalog.find((record) => record.educationalId === id || record.identity === id)).filter(Boolean).map((record) => {
        const relatedHash = `encyclopedia-topic-${record.sectionId}-${slug(record.family)}-${slug(record.name)}`;
        return `<li><a href="/knowledge-center.html#${encodeURIComponent(relatedHash)}">${escapeHtml(record.name)}</a> <span>(${escapeHtml(record.family)})</span></li>`;
      }).join("");
      const crossReferenceHtml = relatedLinks ? `<p><strong>Related canonical Knowledge Center articles:</strong></p><ul>${relatedLinks}</ul>` : "";
      const articleLink = `<p><a class="resource-link" href="/knowledge-center.html#${encodeURIComponent(canonicalHash)}">Open canonical Knowledge Center article</a></p>`;
      return `<details class="resource-card" id="${escapeHtml(canonicalHash)}" data-canonical-identity="${escapeHtml(canonicalIdentity)}" data-search-text="${escapeHtml(searchable.toLowerCase())}" data-optimization-kind="${escapeHtml(entry.kind)}" data-optimization-status="${escapeHtml(entry.support_status || "not_applicable")}"><summary>${escapeHtml(entry.name)} <span class="status-pill">${escapeHtml(statusLabel)}</span></summary><div class="resource-card-body">${body}${crossReferenceHtml}${articleLink}</div></details>`;
    }).join("")}</div></details>`;
  }).join("")}</section>`).join("");
  status.textContent = `${sections.reduce((count, section) => count + section.groups.reduce((sum, family) => sum + family.entries.length, 0), 0)} canonical educational entries loaded locally.`;
}

async function renderDemos(module) {
  content.innerHTML = module.demoDefinitions.map(([id, title, description]) => `<details class="resource-card" data-demo-id="${escapeHtml(id)}" data-search-text="${escapeHtml(`${id} ${title} ${description}`.toLowerCase())}"><summary>${escapeHtml(title)}</summary><div class="resource-card-body"><p>${escapeHtml(description)} Deterministic teaching illustration; no MLBench estimator is fitted.</p><div data-demo-target></div></div></details>`).join("");
  content.addEventListener("toggle", async (event) => {
    const item = event.target.closest("details[data-demo-id]");
    const host = item?.querySelector("[data-demo-target]");
    if (!item?.open || !host || host.dataset.loaded) return;
    host.dataset.loaded = "loading";
    try {
      const demo = await import("./knowledge-demos.mjs");
      demo.renderDemo(item.dataset.demoId, host);
      host.dataset.loaded = "true";
    } catch {
      host.dataset.loaded = "error";
      host.textContent = "This local demonstration is unavailable.";
    }
  }, true);
  status.textContent = `${module.demoDefinitions.length} bounded, browser-local demonstrations. No benchmark, training, prediction, or explanation request is made.`;
}

function appendOptimizationDemos(module) {
  const ids = new Set(["hpo-grid-random", "hpo-halving", "hpo-acquisition", "hpo-exploration", "hpo-pareto", "hpo-evolution"]);
  const definitions = module.demoDefinitions.filter(([id]) => ids.has(id));
  if (!definitions.length) return;
  const section = document.createElement("section");
  section.className = "resource-group optimization-demos";
  section.innerHTML = `<h2>Bounded educational demonstrations</h2><p>These deterministic synthetic examples illustrate search mechanics. They do not fit MLBench models or call external services.</p>${definitions.map(([id, title, description]) => `<details class="resource-card" data-demo-id="${escapeHtml(id)}" data-search-text="${escapeHtml(`${id} ${title} ${description}`.toLowerCase())}"><summary>${escapeHtml(title)}</summary><div class="resource-card-body"><p>${escapeHtml(description)}</p><div data-demo-target></div></div></details>`).join("")}`;
  content.append(section);
  content.addEventListener("toggle", async (event) => {
    const item = event.target.closest("details[data-demo-id]");
    const host = item?.querySelector("[data-demo-target]");
    if (!item?.open || !host || host.dataset.loaded) return;
    host.dataset.loaded = "loading";
    try {
      const demo = await import("./knowledge-demos.mjs");
      demo.renderDemo(item.dataset.demoId, host);
      host.dataset.loaded = "true";
    } catch { host.dataset.loaded = "error"; host.textContent = "This local demonstration is unavailable."; }
  }, true);
}

function bindOptimizationFilters(module, catalog, searchIndex) {
  const familyFilter = document.querySelector("#optimizationFamilyFilter");
  const supportFilter = document.querySelector("#optimizationSupportFilter");
  const modeFilter = document.querySelector("#optimizationSearchMode");
  const filterControls = [familyFilter, supportFilter, modeFilter].filter(Boolean);
  let fullTextPromise = null;
  let fullTextIndex = null;
  let requestVersion = 0;
  const searchOpenedFamilies = new Set();
  if (search && !search.value) search.value = new URLSearchParams(location.search).get("q") || "";
  if (familyFilter) {
    const families = [...new Set([...content.querySelectorAll(".resource-family[data-optimization-family]")].map((item) => item.dataset.optimizationFamily))];
    familyFilter.innerHTML = `<option value="all">All scientific categories</option>${families.map((name) => `<option value="${escapeHtml(name)}">${escapeHtml(name)}</option>`).join("")}`;
  }
  const update = async () => {
    const currentVersion = ++requestVersion;
    const query = search?.value.trim() || "";
    if (modeFilter?.value === "full-text" && query && !fullTextIndex) {
      fullTextPromise ||= import("./knowledge-catalog.mjs").then((knowledge) => knowledge.buildKnowledgeFullTextIndex(catalog));
      status.textContent = "Building the local full-text index for this optimization catalog…";
      try { fullTextIndex = await fullTextPromise; }
      catch { status.textContent = "Full-text search is unavailable; Quick Search remains local and usable."; return; }
      if (currentVersion !== requestVersion) return;
    }
    const matches = query ? module.searchKnowledgeCatalog(searchIndex, query, modeFilter?.value === "full-text" ? fullTextIndex : null) : null;
    const matchingIds = matches || new Set();
    let visible = 0;
    for (const card of content.querySelectorAll(".resource-card[data-canonical-identity]")) {
      const matched = !query || matchingIds.has(card.dataset.canonicalIdentity);
      const familyMatched = familyFilter?.value === "all" || card.closest(".resource-family")?.dataset.optimizationFamily === familyFilter.value;
      const statusMatched = supportFilter?.value === "all" || card.dataset.optimizationStatus === supportFilter.value;
      card.hidden = !(matched && familyMatched && statusMatched);
      if (!card.hidden) visible += 1;
    }
    for (const family of content.querySelectorAll(".resource-family")) {
      const hasVisible = Boolean(family.querySelector(".resource-card[data-canonical-identity]:not([hidden])"));
      family.hidden = !hasVisible;
      if (query && hasVisible && !family.open) { family.open = true; searchOpenedFamilies.add(family); }
      else if (!query && searchOpenedFamilies.has(family)) { family.open = false; searchOpenedFamilies.delete(family); }
    }
    for (const group of content.querySelectorAll(".resource-group")) {
      if (!group.classList.contains("optimization-demos")) group.hidden = !group.querySelector(".resource-family:not([hidden])");
    }
    if (empty) empty.hidden = visible > 0;
    status.textContent = query
      ? `${visible} canonical optimization records match in ${modeFilter?.value === "full-text" ? "Full-Text Search" : "Quick Search"}. Records stay inside their scientific families.`
      : `${visible} canonical optimization records. Search is local; method records remain educational-only.`;
    const nextUrl = new URL(location.href);
    if (query) nextUrl.searchParams.set("q", query); else nextUrl.searchParams.delete("q");
    history.replaceState(null, "", `${nextUrl.pathname}${nextUrl.search}${nextUrl.hash}`);
  };
  search?.addEventListener("input", () => { void update(); });
  for (const control of filterControls) control.addEventListener("change", () => { void update(); });
  void update();
}

function renderDatasetTutorials(module) {
  content.innerHTML = module.datasetTutorials.map((item) => {
    const body = `<p><strong>Dataset file:</strong> <code>${escapeHtml(item.file)}</code></p><p><strong>Learning objective:</strong> Understand how roles and data assumptions shape a valid experiment.</p><p><strong>Roles and structure:</strong> ${escapeHtml(item.roles)}</p><p><strong>Data requirements / preprocessing:</strong> ${escapeHtml(item.preprocessing || "Use the stated feature and target roles; apply any learned preprocessing through the benchmark's fold-local configuration.")}</p><p><strong>Recommended configuration:</strong> ${escapeHtml(item.recipe)}</p><p><strong>Compatible evaluation:</strong> ${escapeHtml(item.evaluation)}</p><p><strong>Interpretation:</strong> ${escapeHtml(item.interpret)}</p>${item.commonErrors ? `<p><strong>Common errors:</strong> ${escapeHtml(item.commonErrors)}</p>` : ""}<p>Opening a tutorial does not upload a dataset or submit a benchmark.</p><p><a href="/index.html#datasetSection">Open Dataset workspace</a></p>`;
    return cardHtml(item.paradigm, body, Object.values(item).join(" "));
  }).join("");
  status.textContent = `${module.datasetTutorials.length} tutorial recipes refer to existing local examples; no upload or benchmark is automatic.`;
}

async function initialize() {
  const page = root?.dataset.resourcePage;
  const loaders = {
    libraries: async () => renderLibraryDirectory(await import("./knowledge-libraries.mjs")),
    mathematics: async () => {
      const [encyclopedia, contentModule] = await Promise.all([import("./knowledge-encyclopedia.mjs"), import("./knowledge-content.mjs")]);
      renderEncyclopedia({ ...encyclopedia, knowledgeSupportStatuses: contentModule.knowledgeSupportStatuses }, page);
    },
    demonstrations: async () => renderDemos(await import("./knowledge-content.mjs")),
    datasets: async () => renderDatasetTutorials(await import("./knowledge-content.mjs")),
    advanced: async () => {
      const [encyclopedia, contentModule] = await Promise.all([import("./knowledge-encyclopedia.mjs"), import("./knowledge-content.mjs")]);
      renderEncyclopedia({ ...encyclopedia, knowledgeSupportStatuses: contentModule.knowledgeSupportStatuses }, page);
    },
    optimization: async () => {
      const [encyclopedia, contentModule, knowledge, libraries] = await Promise.all([
        import("./knowledge-encyclopedia.mjs"), import("./knowledge-content.mjs"),
        import("./knowledge-catalog.mjs"), import("./knowledge-libraries.mjs"),
      ]);
      const cachedRegistry = (() => { try { return JSON.parse(sessionStorage.getItem("mlbench.knowledge.algorithm-catalog.v1") || "[]"); } catch { return []; } })();
      const catalog = knowledge.buildKnowledgeCatalog(cachedRegistry, encyclopedia.encyclopediaSections, contentModule.educationalEntries, {}, contentModule.unimplementedReferences);
      const source = knowledge.catalogEncyclopediaSections(catalog);
      const searchIndex = knowledge.buildKnowledgeSearchIndex(catalog, libraries.libraryEntries);
      renderEncyclopedia({ ...encyclopedia, encyclopediaSections:source, knowledgeSupportStatuses:contentModule.knowledgeSupportStatuses }, page, catalog);
      appendOptimizationDemos(contentModule);
      bindOptimizationFilters(knowledge, catalog, searchIndex);
    },
  };
  if (!page || !loaders[page]) return;
  try { await loaders[page](); }
  catch {
    status.textContent = "This educational resource could not be loaded. Reload the page or open another Resources page.";
    content.innerHTML = "";
  }
  if (page !== "libraries" && page !== "optimization") search?.addEventListener("input", () => {
    const needle = search.value.trim().toLowerCase();
    for (const card of content.querySelectorAll("[data-search-text]")) card.hidden = Boolean(needle && !card.dataset.searchText.includes(needle));
    for (const family of content.querySelectorAll(".resource-family")) family.hidden = Boolean(needle && !family.querySelector("[data-search-text]:not([hidden])"));
    for (const group of content.querySelectorAll(".resource-group")) group.hidden = Boolean(needle && !group.querySelector("[data-search-text]:not([hidden]), .resource-family:not([hidden])"));
  });
  if (location.hash) {
    const target = document.getElementById(decodeURIComponent(location.hash.slice(1)));
    if (target) {
      target.open = true;
      target.closest(".resource-family")?.setAttribute("open", "");
      target.closest(".resource-group")?.scrollIntoView({ block: "start" });
    }
  }
}

void initialize();
