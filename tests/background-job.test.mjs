import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { waitForBackgroundResult } from "../static/js/utils/background-job.mjs";

test("background result polling keeps running page work in place until a retained result is ready", async () => {
  const states = [
    { status: "queued", stage: "queued" },
    { status: "running", stage: "training" },
    { status: "completed", stage: "complete", result: { models: [{ algorithm_id: "kmeans" }] } },
  ];
  const seen = [];
  const waited = [];
  const job = await waitForBackgroundResult("job-1", async () => states.shift(), {
    onStatus: (current) => seen.push(current.status),
    wait: async (milliseconds) => waited.push(milliseconds),
  });
  assert.deepEqual(seen, ["queued", "running", "completed"]);
  assert.deepEqual(waited, [1000, 1500]);
  assert.deepEqual(job.result.models, [{ algorithm_id: "kmeans" }]);
});

test("failed or incomplete jobs return actionable failures", async () => {
  await assert.rejects(
    waitForBackgroundResult("job-2", async () => ({ status: "failed", error: "Estimator failed" }), { wait: async () => {} }),
    /Estimator failed/,
  );
  await assert.rejects(
    waitForBackgroundResult("job-3", async () => ({ status: "completed" }), { wait: async () => {} }),
    /without a result payload/,
  );
});

test("all originating experiment pages render job results without redirecting to Job Manager", async () => {
  const app = await readFile(new URL("../static/js/app.js", import.meta.url), "utf8");
  const paradigms = await readFile(new URL("../static/js/paradigm-pages.js", import.meta.url), "utf8");
  assert.match(app, /waitForBackgroundResult\(submitted\.job\.job_id, \(id\) => getBackgroundJob/);
  assert.match(app, /resultsRenderer\.renderResults\(job\.result\)/);
  assert.doesNotMatch(app, /location\.assign\(`\/jobs\.html\?job_id=/);
  assert.match(paradigms, /finishParadigmJob\("unsupervised"/);
  assert.match(paradigms, /finishParadigmJob\("semi_supervised"/);
  assert.match(paradigms, /finishParadigmJob\("self_supervised"/);
  assert.match(paradigms, /finishParadigmJob\("reinforcement"/);
  assert.doesNotMatch(paradigms, /location\.assign\(`\/jobs\.html\?job_id=/);
});
