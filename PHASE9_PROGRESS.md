# Phase 9 — Experiment Management & Local History

## Implemented

- Added an **Experiment History** page to the existing paradigm navigation. All five learning paradigms can save completed or imported results locally; saving does not run a benchmark.
- Added browser IndexedDB storage with separate `experimentSummaries` and `experimentDetails` object stores. The record schema is version 1, validates imported and stored data, migrates minimally complete legacy version 0 records, and rejects records from a future schema version.
- Records retain configuration, selected algorithm IDs and implementation provenance, dataset metadata, runtime versions, model status/errors, metrics, bounded fold summaries, effective/configured parameters, confusion matrices, bounded feature-importance and visualization summaries, and editable metadata. They exclude raw datasets, fitted estimators, pipelines, prediction arrays, and tree artifacts.
- Added save, rename, description, tags, notes, favorite, search, paradigm/dataset/algorithm filters, date/name/metric sorting, pagination, duplicate-configuration restore, individual delete, and bulk delete. Destructive actions require confirmation.
- Restore checks current algorithm availability and paradigm/task compatibility, parameter schemas and supported values, current feature/target columns, and form-specific option/range constraints. It drops stale workload-confirmation tokens so a future benchmark must obtain a fresh confirmation. Restore only changes client-side settings; it does not upload a dataset or start training. Missing original data is surfaced for review.
- Added saved-result detail view with metric/status/time tables, retained fold summaries, errors, confusion matrices, feature-importance summaries, visualization-summary data, configuration, provenance, and runtime versions. Expired server-side tree artifacts are explicitly unavailable.
- Integrated saved results with the Phase 8 Python, Jupyter Notebook, and requirements generator using its existing local code-generation path.
- Added side-by-side experiment comparison with metric/time/fold summaries, configuration differences, dataset/target/evaluation/preprocessing/feature-selection/metric-definition/runtime warnings, and CSV/JSON exports. “Best” rankings are only shown for comparable experiments and supported metric directions; no significance is claimed.
- Added single, multi-record, and full-history JSON exports plus browser-side JSON import. Imports enforce record, file, count, schema, and aggregate-size limits; duplicate IDs require an explicit choice to skip or import under new IDs. Imported text is escaped in the UI and never executed.
- Storage, quota, blocked/unavailable IndexedDB, corrupted-summary/detail, duplicate-ID, and size-limit failures display actionable messages. No saved records are silently removed.

## Storage Limits and Measurement

- Maximum 100 saved experiments, 5 MiB per record, 50 MiB aggregate, and 10 records per comparison.
- Before setting those limits, inspected the existing `dataset/.classification_repro_results.json` representative result at **1,772,493 bytes** (about **1.69 MiB**). It is an existing result file, not a measurement of a browser-stored Phase 9 record. Actual compact records vary; oversized records are rejected rather than truncated.
- The UI loads at most 100 compact summaries for filtering and sorting. Full details are read from IndexedDB only when a record is opened, compared, exported, or backed up.

## Files Changed for Phase 9

- `static/index.html` — History navigation and supervised Save Experiment action.
- `static/js/app.js` — supervised experiment context and safe local configuration restore.
- `static/js/paradigm-pages.js` — save actions and context/restore integration for the other four paradigms.
- `static/js/experiment-history.js` — History workspace, local actions, import/export, comparison, and Phase 8 generator bridge.
- `static/js/utils/experiment-schema.mjs` — versioned record validation/migration, compact summaries, and comparison logic.
- `static/js/utils/experiment-storage.mjs` — IndexedDB transactions, separate summary/detail storage, bounds, and error handling.
- `tests/experiment-history.test.mjs` — schema, safety, comparison, persistence, CRUD, limits, and unavailable-storage tests.
- `PHASE9_PROGRESS.md` — this implementation and verification record.

## HTTP and Training Impact

- History code has no `fetch`, `XMLHttpRequest`, benchmark API, or estimator-fit path. Save, open, search/filter/sort, restore, compare, import/export, and delete operate on browser state and IndexedDB only: **0 additional HTTP requests** and **0 additional model fits** by implementation.
- An explicit later benchmark run continues to use existing APIs and workload protections. History does not cache results across users or send local records to the server.

## Verification

- Focused `node --test tests/experiment-history.test.mjs`: **8 passed, 0 failed**.
- Final JavaScript regression suite, `node --test tests/*.test.mjs`: **83 passed, 0 failed, 0 skipped**.
- Final Python regression suite, `.venv\Scripts\python.exe -m unittest discover -q`: **228 passed, 0 failed**.
- Syntax checks passed for the Phase 9 modules and modified app modules.
- The suites emit expected warnings and test-generated error traces from existing validation/error-path tests; both suites completed successfully.
- Actual browser verification was unavailable: Computer Use reported no browser inventory and that the browser access host was unavailable. Consequently, IndexedDB behavior was verified with a deterministic IndexedDB test double, including persistence across newly created storage handles, but not across a real browser page reload in this session.

## Remaining Limitations

- Browser quota is user-agent/profile dependent; the app's 50 MiB accounting is an application bound and cannot guarantee the browser will grant that much quota.
- IndexedDB is scoped to the browser origin/profile and is not synchronized or shared across devices, profiles, or separate Wasmer instances.
- Dataset IDs and server-side tree artifacts may expire. The saved result still opens locally, while unavailable artifacts or a missing original dataset are labeled rather than recreated.
- Legacy records that do not contain a valid configuration and compact result cannot be safely restored or imported as complete experiments.
- Real-browser accessibility, layout, download prompts, and reload persistence remain unverified because the browser host was unavailable.

## AGENTS.md Compliance

- Preserved the existing Flask/browser-module architecture and stable APIs; no route, dependency, algorithm, server-side storage, or framework was added.
- Kept history operations local, bounded, explicit, and separate from training. Unsafe imported values are validated and escaped; no user-provided content is executed.
- No deviations from the applicable AGENTS.md instructions were required. The only verification limitation is the unavailable browser host stated above.
