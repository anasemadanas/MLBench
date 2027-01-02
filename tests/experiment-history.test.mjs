import test from "node:test";
import assert from "node:assert/strict";
import {
  EXPERIMENT_LIMITS,
  compareExperiments,
  createExperimentRecord,
  jsonBytes,
  metricDirection,
  migrateExperimentRecord,
  safeClone,
  summarizeExperiment,
  validateExperimentRecord,
} from "../static/js/utils/experiment-schema.mjs";
import { createExperimentStorage, experimentDatabaseNameForScope } from "../static/js/utils/experiment-storage.mjs";

test("account histories use distinct IndexedDB names without absorbing legacy guest records", () => {
  const first = experimentDatabaseNameForScope(`user:${"a".repeat(32)}`);
  const second = experimentDatabaseNameForScope(`user:${"b".repeat(32)}`);
  assert.notEqual(first, second);
  assert.notEqual(first, experimentDatabaseNameForScope("guest:anonymous"));
  assert.equal(experimentDatabaseNameForScope("user:../escape"), experimentDatabaseNameForScope("guest:anonymous"));
});

test("experiment history preserves same-algorithm configuration identities", () => {
  const record = fixture({
    config: { learning_paradigm: "supervised", task: "classification", algorithms: ["logistic_regression"],
      algorithm_instances: [{ instance_id: "cfg_history1234", algorithm_id: "logistic_regression", label: "SAGA", parameters: { solver: "saga" } }] },
    result: { models: [
      { algorithm_id: "logistic_regression", configuration_instance_id: "logistic_regression", name: "LBFGS", status: "success", metrics: { accuracy: 0.8 } },
      { algorithm_id: "logistic_regression", configuration_instance_id: "cfg_history1234", configuration_label: "SAGA", name: "SAGA", status: "success", metrics: { accuracy: 0.9 } },
    ] },
  });
  assert.equal(record.configuration.algorithm_instances[0].instance_id, "cfg_history1234");
  assert.deepEqual(record.result.models.map((model) => model.configuration_instance_id), ["logistic_regression", "cfg_history1234"]);
  assert.deepEqual(summarizeExperiment(record).metrics.map((model) => model.id), ["logistic_regression", "cfg_history1234"]);
});

test("saved Voting and Stacking composition arrays and structured weights keep their JSON types", () => {
  const baseEstimators = ["logistic_regression", "decision_tree_clf", "naive_bayes"];
  const weights = [0.25, 0.5, 0.75];
  const record = fixture({
    config: {
      learning_paradigm: "supervised", task: "classification", algorithms: ["voting_clf", "stacking_clf"],
      roles: { x: "num", target: "target_clf" }, evaluation_method: "stratified_kfold", n_splits: 5,
      algorithm_params: {
        voting_clf: { base_estimators: [...baseEstimators], weights: [...weights], voting: "soft" },
        stacking_clf: { base_estimators: [...baseEstimators], cv: 3, final_estimator: "logistic_regression" },
      },
    },
  });
  assert.deepEqual(record.configuration.algorithm_params.voting_clf.base_estimators, baseEstimators);
  assert.deepEqual(record.configuration.algorithm_params.voting_clf.weights, weights);
  assert.deepEqual(record.configuration.algorithm_params.stacking_clf.base_estimators, baseEstimators);
  assert.equal(record.configuration.algorithm_params.voting_clf.voting, "soft");
  assert.equal(record.configuration.algorithm_params.stacking_clf.cv, 3);
});

const fixture = (overrides = {}) => createExperimentRecord({
  id: "experiment_0001",
  config: { learning_paradigm: "supervised", task: "classification", algorithms: ["logistic_regression"], roles: { x: "num", target: "target_clf" }, evaluation_method: "stratified_k_fold", n_splits: 5, workload_confirmation: { accepted: true, estimated_fit_units: 5001 }, algorithm_params: { logistic_regression: { C: 1 } } },
  dataset: { name: "customers.csv", rows: 100, columns: 3, fingerprint: "sha256:abc" },
  catalog: [{ id: "logistic_regression", name: "Logistic Regression", implementation_metadata: { library: "scikit-learn", module: "sklearn.linear_model", class: "LogisticRegression", implementation: "native" } }],
  result: { runtime_versions: { sklearn: "1.8" }, models: [{ algorithm_id: "logistic_regression", algorithm_name: "Logistic Regression", status: "success", metrics: { accuracy: 0.9 }, training_time: 0.02, fold_results: [{ fold: 1, metrics: { accuracy: 0.9 } }], prediction_values: Array(500).fill(1), fitted_model: { secret: "removed" } }] },
  ...overrides,
});

function clone(value) { return value === undefined ? undefined : structuredClone(value); }

class FakeRequest {}

class FakeTransaction {
  constructor(database, names) {
    this.database = database;
    this.names = names;
    this.pending = 0;
    this.finished = false;
    this.aborted = false;
  }
  objectStore(name) {
    if (!this.names.includes(name)) throw new Error("Store not in transaction");
    const map = this.database.stores.get(name);
    const request = (operation) => {
      const output = new FakeRequest();
      this.pending += 1;
      setTimeout(() => {
        if (this.aborted) return;
        try { output.result = operation(map); output.onsuccess?.(); }
        catch (error) { output.error = error; output.onerror?.(); this.error = error; }
        this.pending -= 1;
        this.completeIfIdle();
      }, 0);
      return output;
    };
    return {
      get: (key) => request((items) => clone(items.get(key))),
      getAll: () => request((items) => [...items.values()].map(clone)),
      put: (value) => request((items) => { items.set(value.id, clone(value)); return value.id; }),
      delete: (key) => request((items) => items.delete(key)),
    };
  }
  completeIfIdle() {
    if (this.pending || this.finished || this.aborted) return;
    setTimeout(() => {
      if (this.pending || this.finished || this.aborted) return;
      this.finished = true;
      this.oncomplete?.();
    }, 0);
  }
  abort() {
    if (this.finished) return;
    this.aborted = true;
    this.error ||= Object.assign(new Error("Transaction aborted"), { name: "AbortError" });
    setTimeout(() => this.onabort?.(), 0);
  }
}

class FakeDatabase {
  constructor() { this.stores = new Map(); this.objectStoreNames = { contains: (name) => this.stores.has(name) }; }
  createObjectStore(name) { this.stores.set(name, new Map()); }
  transaction(names) { return new FakeTransaction(this, Array.isArray(names) ? names : [names]); }
}

class FakeIndexedDB {
  constructor() { this.database = new FakeDatabase(); }
  open() {
    const request = new FakeRequest();
    setTimeout(() => {
      request.result = this.database;
      request.onupgradeneeded?.();
      request.onsuccess?.();
    }, 0);
    return request;
  }
}

test("experiment record is compact, versioned, and excludes executable or raw prediction objects", () => {
  const record = fixture();
  assert.equal(record.schema_version, 1);
  assert.equal(record.dataset.name, "customers.csv");
  assert.equal(record.result.models[0].fitted_model, undefined);
  assert.equal(record.result.models[0].prediction_values, undefined);
  assert.deepEqual(record.result.models[0].effective_parameters, { C: 1 });
  assert.equal(record.configuration.workload_confirmation, undefined);
  assert.deepEqual(record.result.models[0].fold_results[0].metrics, { accuracy: 0.9 });
  assert.ok(record.algorithm_provenance[0].implementation_metadata.class === "LogisticRegression");
  assert.ok(jsonBytes(record) < 10_000);
});

test("record validation enforces IDs, schema, config, and per-record byte limit", () => {
  const record = fixture();
  assert.equal(validateExperimentRecord(record).id, record.id);
  assert.throws(() => validateExperimentRecord({ ...record, schema_version: 99 }), /Unsupported/);
  assert.throws(() => validateExperimentRecord({ ...record, id: "bad" }), /ID is invalid/);
  assert.throws(() => validateExperimentRecord({ ...record, notes: "x".repeat(EXPERIMENT_LIMITS.maxRecordBytes + 100) }), /5 MiB/);
});

test("safe cloning strips prototype keys and schema migration upgrades a legacy record", () => {
  const cloned = safeClone(JSON.parse('{"__proto__":{"polluted":true},"constructor":"x","name":"safe"}'));
  assert.deepEqual(cloned, { name: "safe" });
  const record = fixture();
  const legacy = { ...record };
  delete legacy.schema_version;
  const migrated = migrateExperimentRecord(legacy);
  assert.equal(migrated.schema_version, 1);
  assert.ok(migrated.id);
  assert.throws(() => migrateExperimentRecord({ ...record, schema_version: 2 }), /newer/);
});

test("comparison reports incompatibilities and does not rank incomparable records", () => {
  const left = fixture();
  const right = { ...fixture({ id: "experiment_0002" }), name: "Other", configuration: { ...left.configuration, evaluation_method: "holdout" } };
  const result = compareExperiments([left, right]);
  assert.equal(result.comparable, false);
  assert.deepEqual(result.best, []);
  assert.match(result.warning, /evaluation method/);
  const comparable = compareExperiments([left, { ...left, id: "experiment_0003", name: "Same setup" }]);
  assert.equal(comparable.comparable, true);
  assert.equal(comparable.best[0].top.algorithm_name, "Logistic Regression");
  assert.equal(comparable.algorithmRows[0].fold_statistics.accuracy.mean, 0.9);
});

test("comparison rejects incompatible positive-class and AUC aggregation contracts", () => {
  const baseline = fixture({ config: { ...fixture().configuration, auc_aggregation: "pooled_oof", positive_class: "yes" } });
  const differentAuc = { ...baseline, id: "experiment_0002", configuration: { ...baseline.configuration, auc_aggregation: "mean_valid_folds" } };
  const aucComparison = compareExperiments([baseline, differentAuc]);
  assert.equal(aucComparison.comparable, false);
  assert.ok(aucComparison.differences.includes("AUC aggregation"));
  assert.deepEqual(aucComparison.best, []);

  const differentPositive = { ...baseline, id: "experiment_0003", configuration: { ...baseline.configuration, positive_class: "no" } };
  const positiveComparison = compareExperiments([baseline, differentPositive]);
  assert.equal(positiveComparison.comparable, false);
  assert.ok(positiveComparison.differences.includes("positive class"));
});

test("dashboard metric directions include supported MLBench score names", () => {
  assert.equal(metricDirection("f1_score"), "higher");
  assert.equal(metricDirection("calinski_harabasz_index"), "higher");
  assert.equal(metricDirection("mean_squared_log_error"), "lower");
  assert.equal(metricDirection("prediction_time"), "lower");
  assert.equal(metricDirection("outlier_fraction"), null);
});

test("IndexedDB storage saves, reads summaries and details, updates, and deletes atomically", async () => {
  const storage = createExperimentStorage(new FakeIndexedDB());
  const record = fixture();
  const summary = await storage.save(record);
  assert.equal(summary.id, record.id);
  assert.equal((await storage.listSummaries()).length, 1);
  assert.equal((await storage.get(record.id)).name, record.name);
  const updated = { ...record, name: "Renamed locally", modified_at: "2026-12-28T00:00:00.000Z" };
  await storage.save(updated, { allowUpdate: true });
  assert.equal((await storage.listSummaries())[0].name, "Renamed locally");
  await storage.remove([record.id]);
  assert.equal((await storage.listSummaries()).length, 0);
  assert.equal(await storage.get(record.id), null);
});

test("saved records remain available through a new storage handle for the same IndexedDB", async () => {
  const database = new FakeIndexedDB();
  const record = fixture();
  await createExperimentStorage(database).save(record);
  assert.equal((await createExperimentStorage(database).get(record.id)).name, record.name);
});

test("storage rejects duplicate IDs and handles unavailable IndexedDB clearly", async () => {
  const storage = createExperimentStorage(new FakeIndexedDB());
  const record = fixture();
  await storage.save(record);
  await assert.rejects(storage.save(record), /already exists/);
  await assert.rejects(createExperimentStorage(null).listSummaries(), /does not provide IndexedDB/);
});

test("summary size accounting stays bounded to metadata and metric summaries", () => {
  const record = fixture();
  const summary = summarizeExperiment(record);
  assert.ok(summary.bytes < EXPERIMENT_LIMITS.maxRecordBytes);
  assert.equal(summary.metrics[0].metrics.accuracy, 0.9);
});
