import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { resolveParadigmRoute, setParadigmPageVisibility } from "../static/js/utils/paradigm-routing.mjs";

test("direct routes resolve every paradigm page before asynchronous discovery", async () => {
  const routes = [
    ["?task=classification", "supervised"],
    ["?task=regression", "supervised"],
    ["?paradigm=unsupervised&task_type=clustering", "unsupervised"],
    ["?paradigm=unsupervised&task_type=dimensionality_reduction", "unsupervised"],
    ["?paradigm=unsupervised&task_type=anomaly_detection", "unsupervised"],
    ["?paradigm=semi_supervised", "semi_supervised"],
    ["?paradigm=self_supervised", "self_supervised"],
    ["?paradigm=reinforcement", "reinforcement"],
  ];
  for (const [search, expected] of routes) {
    assert.equal(resolveParadigmRoute(search).page, expected, search);
  }

  const source = await readFile(new URL("../static/js/paradigm-pages.js", import.meta.url), "utf8");
  assert.ok(source.indexOf("setPage(route.page)") < source.indexOf("loadAlgorithms().then"));
  assert.doesNotMatch(source, /setPage\("supervised"\)/);
  assert.match(source, /finishParadigmJob\(route\.page, route\.jobId/);
});

test("invalid routes fall back safely and job details retain their originating page", () => {
  assert.deepEqual(resolveParadigmRoute("?paradigm=unknown&job_id=job-123"), {
    page: "supervised",
    taskType: null,
    jobId: "job-123",
  });
  assert.deepEqual(resolveParadigmRoute("?paradigm=experiment-history"), {
    page: "experiment-history",
    taskType: null,
    jobId: null,
  });
  assert.deepEqual(resolveParadigmRoute("?paradigm=reinforcement&job_id=job-rl"), {
    page: "reinforcement",
    taskType: null,
    jobId: "job-rl",
  });
});

test("advanced navigation activates populated main panels across direct loads, refreshes, and repeated navigation", async () => {
  const source = await readFile(new URL("../static/js/paradigm-pages.js", import.meta.url), "utf8");
  const template = source.match(/panels\.innerHTML\s*=\s*`([\s\S]*?)`;\s*document\.body\.appendChild\(panels\)/)?.[1];
  assert.ok(template, "existing Advanced page template is present");
  const definitions = [
    ["semi_supervised", "Semi-Supervised Learning", ["semiDatasetFile", "semiTarget", "semiAlgorithm", "runSemi", "semiStatus", "semiResult"]],
    ["self_supervised", "Self-Supervised Learning", ["sslDatasetFile", "sslEvalDatasetFile", "sslAlgorithm", "runSSL", "sslStatus", "sslResult"]],
    ["reinforcement", "Reinforcement Learning", ["rlEnvironmentFile", "rlEnvironmentName", "rlAlgorithm", "rlEpisodes", "runRL", "rlStatus", "rlResult"]],
  ];
  const panels = definitions.map(([id]) => {
    const markup = template.match(new RegExp(`<section data-paradigm-panel="${id}"[\\s\\S]*?<\\/section>`))?.[0];
    assert.ok(markup, `${id} section uses the canonical route ID`);
    return {
      dataset: { paradigmPanel: id },
      markup,
      classes: new Set(["hidden"]),
      classList: { toggle(name, force) { if (force) this.owner.classes.add(name); else this.owner.classes.delete(name); }, owner: null },
    };
  });
  const supervisedPanel = { classes: new Set(), classList: { toggle(name, force) { if (force) this.owner.classes.add(name); else this.owner.classes.delete(name); }, owner: null } };
  const panelsContainer = { classes: new Set(), classList: { toggle(name, force) { if (force) this.owner.classes.add(name); else this.owner.classes.delete(name); }, owner: null } };
  for (const element of [...panels, supervisedPanel, panelsContainer]) element.classList.owner = element;

  for (const [id, heading, requiredIds] of definitions) {
    const search = `?paradigm=${id}`;
    for (const navigationContext of ["direct URL", "refresh", "from supervised", "from unsupervised", "repeated navigation"]) {
      const route = resolveParadigmRoute(search);
      setParadigmPageVisibility(route.page, { supervisedPanel, panelsContainer, paradigmPanels: panels });
      assert.equal(panelsContainer.classes.has("hidden"), false, `${id}: main container visible after ${navigationContext}`);
      const active = panels.find((panel) => panel.dataset.paradigmPanel === id);
      assert.equal(active.classes.has("hidden"), false, `${id}: content panel visible after ${navigationContext}`);
      assert.ok(active.markup.includes(`<h2 class="text-xl font-bold">${heading}</h2>`), `${id}: heading remains in the active content`);
      for (const requiredId of requiredIds) assert.ok(active.markup.includes(`id="${requiredId}"`), `${id}: ${requiredId} remains in the active content`);
      assert.ok(panels.filter((panel) => panel !== active).every((panel) => panel.classes.has("hidden")));
    }
  }

  assert.ok(source.indexOf("setPage(route.page)") < source.indexOf("loadAlgorithms().then"), "page activation precedes asynchronous discovery");
  assert.match(source, /\.catch\(\(error\)\s*=>\s*\{[\s\S]*?getElementById\("sslStatus"\)/, "discovery errors are reported without hiding the activated panel");
});
