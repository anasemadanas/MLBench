import { EXPERIMENT_LIMITS, jsonBytes, migrateExperimentRecord, summarizeExperiment } from "./experiment-schema.mjs";
import { accountInfo } from "../auth-client.mjs";

const DATABASE_NAME = "mlbench-experiment-history";
const DATABASE_VERSION = 1;
const SUMMARIES = "experimentSummaries";
const DETAILS = "experimentDetails";

export function experimentDatabaseNameForScope(scope) {
  if (typeof scope !== "string" || !/^user:[a-f0-9]{32}$/.test(scope)) return DATABASE_NAME;
  return `${DATABASE_NAME}-${scope.slice(5)}`;
}

function requestResult(request) {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error || new Error("IndexedDB request failed."));
  });
}

function transactionResult(transaction) {
  return new Promise((resolve, reject) => {
    transaction.oncomplete = () => resolve();
    transaction.onerror = () => reject(transaction.error || new Error("Experiment storage transaction failed."));
    transaction.onabort = () => reject(transaction.error || new Error("Experiment storage transaction was cancelled."));
  });
}

export function createExperimentStorage(indexedDB = globalThis.indexedDB) {
  let databasePromise;
  function open() {
    if (!indexedDB) return Promise.reject(new Error("Local experiment history is unavailable because this browser does not provide IndexedDB."));
    if (!databasePromise) databasePromise = (async () => {
      const scope = typeof window === "undefined" ? "guest" : (await accountInfo()).storage_namespace;
      const name = experimentDatabaseNameForScope(scope);
      return new Promise((resolve, reject) => {
      const request = indexedDB.open(name, DATABASE_VERSION);
      request.onupgradeneeded = () => {
        const database = request.result;
        if (!database.objectStoreNames.contains(SUMMARIES)) database.createObjectStore(SUMMARIES, { keyPath: "id" });
        if (!database.objectStoreNames.contains(DETAILS)) database.createObjectStore(DETAILS, { keyPath: "id" });
      };
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error || new Error("Could not open local experiment history."));
      request.onblocked = () => reject(new Error("Experiment history is blocked by another open MLBench tab. Close the other tab and retry."));
      });
    })().catch((error) => { databasePromise = null; throw error; });
    return databasePromise;
  }

  async function listSummaries() {
    const database = await open();
    const transaction = database.transaction(SUMMARIES, "readonly");
    const completed = transactionResult(transaction);
    const summaries = await requestResult(transaction.objectStore(SUMMARIES).getAll());
    await completed;
    if (!Array.isArray(summaries) || summaries.length > EXPERIMENT_LIMITS.maxRecords || summaries.some((item) => !item || typeof item.id !== "string" || typeof item.name !== "string" || !Array.isArray(item.metrics) || !Number.isFinite(Number(item.bytes)))) {
      throw new Error("Experiment history contains a corrupted summary or exceeds its record limit. Delete the corrupted record or export a backup before cleanup.");
    }
    return summaries;
  }

  async function get(id) {
    const database = await open();
    const transaction = database.transaction(DETAILS, "readonly");
    const completed = transactionResult(transaction);
    const record = await requestResult(transaction.objectStore(DETAILS).get(id));
    await completed;
    if (!record) return null;
    try { return migrateExperimentRecord(record); }
    catch (error) { throw new Error(`Saved experiment “${String(id).slice(0, 100)}” is corrupted: ${error.message}`); }
  }

  async function save(input, { allowUpdate = false } = {}) {
    const record = migrateExperimentRecord(input);
    let policyError = null;
    const database = await open();
    const transaction = database.transaction([SUMMARIES, DETAILS], "readwrite");
    const completed = transactionResult(transaction);
    const summaries = transaction.objectStore(SUMMARIES);
    const details = transaction.objectStore(DETAILS);
    const existingRequest = details.get(record.id);
    existingRequest.onsuccess = () => {
      const existing = existingRequest.result;
      if (existing && !allowUpdate) { policyError = new Error("An experiment with this ID already exists. Choose an explicit new ID or update the saved record."); transaction.abort(); return; }
      const allRequest = summaries.getAll();
      allRequest.onsuccess = () => {
        const previous = (allRequest.result || []).find((item) => item.id === record.id);
        const bytes = jsonBytes(record);
        const total = (allRequest.result || []).reduce((sum, item) => sum + (Number(item.bytes) || 0), 0) - (Number(previous?.bytes) || 0) + bytes;
        if ((!previous && allRequest.result.length >= EXPERIMENT_LIMITS.maxRecords) || total > EXPERIMENT_LIMITS.maxAggregateBytes) {
          policyError = new Error(!previous && allRequest.result.length >= EXPERIMENT_LIMITS.maxRecords
            ? `Experiment limit reached (${EXPERIMENT_LIMITS.maxRecords}). Export or delete a record before saving.`
            : "The 50 MiB local experiment storage limit would be exceeded. Export a backup or delete records to free space.");
          transaction.abort();
          return;
        }
        details.put(record);
        summaries.put(summarizeExperiment(record));
      };
      allRequest.onerror = () => transaction.abort();
    };
    existingRequest.onerror = () => transaction.abort();
    try { await completed; }
    catch (error) {
      if (policyError) throw policyError;
      const summariesNow = await listSummaries().catch(() => []);
      if (summariesNow.length >= EXPERIMENT_LIMITS.maxRecords) throw new Error(`Experiment limit reached (${EXPERIMENT_LIMITS.maxRecords}). Export or delete a record before saving.`);
      throw new Error(error?.name === "QuotaExceededError" ? "Browser storage quota was exceeded. Export a backup or delete records to free local space." : error?.message || "Could not save the experiment.");
    }
    return summarizeExperiment(record);
  }

  async function remove(ids) {
    const uniqueIds = [...new Set(ids)];
    const database = await open();
    const transaction = database.transaction([SUMMARIES, DETAILS], "readwrite");
    const completed = transactionResult(transaction);
    const summaries = transaction.objectStore(SUMMARIES);
    const details = transaction.objectStore(DETAILS);
    for (const id of uniqueIds) { summaries.delete(id); details.delete(id); }
    await completed;
    return uniqueIds.length;
  }

  return { listSummaries, get, save, remove };
}

export const experimentDatabaseName = DATABASE_NAME;
