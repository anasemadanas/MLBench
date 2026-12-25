import test from "node:test";
import assert from "node:assert/strict";

import { benchmarkOutcome } from "../static/js/utils/benchmark-outcome.mjs";

test("benchmark outcome reports all algorithm failures", () => {
  const outcome = benchmarkOutcome([{ status: "error" }, { status: "error" }]);
  assert.equal(outcome.tone, "error");
  assert.match(outcome.message, /all selected algorithms failed/);
});

test("benchmark outcome distinguishes partial success", () => {
  const outcome = benchmarkOutcome([{ status: "success" }, { status: "error" }]);
  assert.equal(outcome.tone, "warn");
  assert.match(outcome.message, /1 model\(s\) succeeded and 1 failed/);
});

test("benchmark outcome reports success only when every model succeeds", () => {
  const outcome = benchmarkOutcome([{ status: "success" }]);
  assert.equal(outcome.tone, "success");
});

test("benchmark outcome warns when a model has failed repeats", () => {
  const outcome = benchmarkOutcome([{ status: "success", failed_repeats: 2 }]);
  assert.equal(outcome.tone, "warn");
  assert.match(outcome.message, /2 repeat\(s\) also failed/);
});
