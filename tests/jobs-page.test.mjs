import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

test("Job Manager uses owner-scoped job APIs, bounded existing charts, and adaptive polling", async () => {
  const page = await readFile(new URL("../static/js/jobs-page.mjs", import.meta.url), "utf8");
  const html = await readFile(new URL("../static/jobs.html", import.meta.url), "utf8");
  assert.match(html, /Background Job Manager/);
  assert.match(page, /\/api\/jobs/);
  assert.match(page, /"cancel"/);
  assert.match(page, /"retry"/);
  assert.match(page, /include_result=1/);
  assert.match(page, /workload_estimate_mismatch/);
  assert.match(page, /Math\.min\(10000/);
  assert.match(page, /textContent =/);
  assert.match(page, /paradigmVisuals\(model\)\.slice\(0, 3\)/);
  assert.match(page, /failed with HTTP \$\{response\.status\}/);
  assert.match(page, /Open detailed result views/);
  assert.match(page, /Number\(item\.toPrecision\(5\)\)/);
  assert.doesNotMatch(page, /JSON\.stringify\(model\.metrics \|\| \{\}\)/);
  assert.match(html, /overflow-x-hidden/);
  const charts = await readFile(new URL("../static/js/utils/paradigm-result-visuals.mjs", import.meta.url), "utf8");
  assert.match(charts, /const esc =/);
});
