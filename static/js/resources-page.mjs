const escapeHtml = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const slug = (value) => String(value).toLowerCase().normalize("NFKD").replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
const root = document.querySelector("[data-resource-page]");
const search = document.querySelector("#resourceSearch");
const status = document.querySelector("#resourceStatus");
const content = document.querySelector("#resourceContent");

function cardHtml(title, body, searchable = "") {
  return `<details class="resource-card" data-search-text="${escapeHtml(`${title} ${searchable}`.toLowerCase())}"><summary>${escapeHtml(title)}</summary><div class="resource-card-body">${body}</div></details>`;
}

function renderLibraryDirectory(module) {
  const runtime = (() => { try { return JSON.parse(sessionStorage.getItem("mlbench.knowledge.algorithm-catalog.v1") || "[]"); } catch { return []; } })();
  const groups = new Map();
  for (const library of module.libraryEntries) {
    const group = groups.get(library.category) || [];
    group.push(library);
    groups.set(library.category, group);
  }
  content.innerHTML = [...groups].map(([category, libraries]) => `<section class="resource-group"><h2>${escapeHtml(category)}</h2>${libraries.map((library) => {
    const links = [["Homepage", library.homepage], ["Documentation", library.documentation], ["API reference", library.api_reference], ["Source repository", library.source]].filter(([, href]) => href);
    const algorithms = runtime.filter((item) => item.implementation_metadata?.library === library.name);
    const crossLinks = algorithms.length ? `<h4>MLBench implementations</h4><ul>${algorithms.map((item) => `<li><a href="/knowledge-center.html#algorithm/${escapeHtml(item.id)}">${escapeHtml(item.name || item.id)}</a></li>`).join("")}</ul>` : "<p>MLBench executable integration: none declared in the cached discovery snapshot.</p>";
    const body = `<p>${escapeHtml(library.domains)}</p><dl><dt>Availability</dt><dd>${escapeHtml(library.availability)}</dd><dt>MLBench integration</dt><dd>${escapeHtml(library.integration_status)}</dd><dt>License</dt><dd>${escapeHtml(library.license)}</dd><dt>Version</dt><dd>${escapeHtml(library.version)}</dd><dt>Maintenance</dt><dd>${escapeHtml(library.maintenance)}</dd><dt>Representative methods</dt><dd>${escapeHtml(library.representative)}</dd><dt>Compatibility / cost</dt><dd>${escapeHtml(library.requirements)}</dd></dl><ul>${links.map(([label, href]) => `<li><a href="${escapeHtml(href)}" target="_blank" rel="noopener noreferrer">${escapeHtml(label)}</a></li>`).join("")}</ul>${crossLinks}`;
    return cardHtml(library.name, body, Object.values(library).join(" "));
  }).join("")}</section>`).join("");
  status.textContent = `${module.libraryEntries.length} educational library records. External availability does not mean installed or integrated.`;
}

function renderEncyclopedia(modules, page) {
  const sections = page === "mathematics"
    ? modules.encyclopediaSections.filter((section) => ["foundations", "evaluation", "optimization"].includes(section.id))
    : modules.encyclopediaSections.filter((section) => ["deep", "generative", "time-series", "paradigms", "specialized", "responsible", "ml-systems"].includes(section.id));
  content.innerHTML = sections.map((section) => `<section class="resource-group" id="resource-${escapeHtml(section.id)}"><h2>${escapeHtml(section.title)}</h2><p>${escapeHtml(section.summary)}</p>${section.groups.map((family) => {
    const familyId = `resource-family-${section.id}-${slug(family.name)}`;
    return `<details class="resource-family" id="${escapeHtml(familyId)}"><summary>${escapeHtml(family.name)}</summary><div class="resource-card-body"><p><strong>Scientific purpose:</strong> ${escapeHtml(family.purpose)}</p><p><strong>Mathematical formulation:</strong> <code>${escapeHtml(family.math)}</code></p><p><strong>Operating principle:</strong> ${escapeHtml(family.process)}</p><p><strong>Assumptions:</strong> ${escapeHtml(family.assumptions)}</p><p><strong>Complexity:</strong> ${escapeHtml(family.complexity)}</p><p><strong>Advantages:</strong> ${escapeHtml(family.strengths)}</p><p><strong>Limitations:</strong> ${escapeHtml(family.limits)}</p>${family.entries.map((entry) => {
      const refList = [...new Set([...(entry.references || []), ...(family.references || [])])].map((url) => `<li><a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(new URL(url, location.origin).hostname)}</a></li>`).join("");
      const runtime = [...(entry.runtime_ids || []), ...(entry.runtime_id ? [entry.runtime_id] : [])];
      const statusLabel = modules.knowledgeSupportStatuses[entry.support_status]?.label || "Unverified";
      const runtimeLink = runtime.length ? `<p><strong>MLBench:</strong> ${runtime.map((id) => `<a href="/knowledge-center.html#algorithm/${escapeHtml(id)}">${escapeHtml(id)}</a>`).join(", ")}</p>` : `<p><strong>MLBench:</strong> educational only; no executable ID is declared.</p>`;
      const body = `<p>${escapeHtml(entry.description || "No entry-specific description is recorded.")}</p><p><strong>Implementation:</strong> ${escapeHtml(entry.implementation)}</p><p><strong>Declared variants:</strong> ${escapeHtml(entry.variants)}</p><p><strong>Objective:</strong> ${escapeHtml(entry.objective)}</p><p><strong>Cost:</strong> ${escapeHtml(entry.cost)}</p><p><strong>Support status:</strong> ${escapeHtml(statusLabel)}</p>${runtimeLink}<ul>${refList}</ul>`;
      const searchable = [entry.name, entry.kind, ...(entry.aliases || []), entry.variants, entry.description, entry.implementation, entry.objective, entry.cost, entry.library_availability, entry.support_status, ...(entry.references || []), family.name, family.purpose, family.math, family.process].join(" ");
      return `<details class="resource-card" id="encyclopedia-topic-${escapeHtml(`${section.id}-${slug(family.name)}-${slug(entry.name)}`)}" data-search-text="${escapeHtml(searchable.toLowerCase())}"><summary>${escapeHtml(entry.name)} <span class="status-pill">${escapeHtml(statusLabel)}</span></summary><div class="resource-card-body">${body}</div></details>`;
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
  };
  if (!page || !loaders[page]) return;
  try { await loaders[page](); }
  catch {
    status.textContent = "This educational resource could not be loaded. Reload the page or open another Resources page.";
    content.innerHTML = "";
  }
  search?.addEventListener("input", () => {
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
