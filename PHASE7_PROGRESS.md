# Phase 7 — Dataset Management & Data Quality

## Implemented

- Added a browser-only dataset workspace to supervised, unsupervised, semi-supervised, and self-supervised pages (including the self-supervised downstream evaluation dataset).
- The editor supports editable cells, adding/deleting rows, adding/renaming/deleting/reordering columns, display sorting and search, row selection and bulk editing, clipboard copy/paste, explicit type conversion, undo/redo, discard, and restoration of the preserved original upload.
- Cleaning actions are explicit and confirmed: missing-value replacement/removal, duplicate removal, whitespace trimming, categorical text normalization, and selected-column value replacement. Quality summaries report missingness, distinct/constant columns, possible IDs and high-cardinality columns, class counts/imbalance, invalid numeric values, IQR/Z-score outliers, and heuristic leakage warnings.
- Added local CSV, quality JSON, quality CSV, and operation-history JSON exports. Benchmark execution remains blocked while editor changes are unsaved. Applying changes uploads once through the existing dataset upload route, adopts the returned ID, preserves the original ID, refreshes metadata, and clears stale results. Configuration selections tied to removed columns are cleared and users are asked to review target/features.

## Architecture and request counts

- Existing preview responses remain bounded previews and are not treated as complete datasets. The existing dataset GET routes accept the optional `include_data=true` query only when the user opens the editor or explicitly restores a dataset. No route, dependency, discovery call, training path, polling, or server-side export was added.
- With the editor closed: existing upload behavior is unchanged (one existing upload/preview request). Opening the editor adds one GET for complete editor data. Editing a cell, cleaning, changing types, sorting, filtering/searching, selecting, copy/paste, quality refresh, and exporting each generate **0 HTTP requests**. Apply sends one existing upload request and does not run training. Restore sends one existing GET. A subsequent benchmark reuses the active dataset ID.
- The full response is limited to 2,000 rows, 30 columns, 60,000 cells, 8 MiB measured DataFrame memory, and 4 MiB serialized response. Browser limits match rows/columns/cells; the table displays 25 rows per page, and undo history is bounded to 30 entries/4 MiB. Requests above the server limits fail with an actionable 413 response before complete data is sent.
- Editor operations retain bounded patches for undo/redo rather than an original full-dataset copy. Existing server parsed-dataset caching is reused. Statistical preprocessing remains in the existing training pipelines and remains fold-local.

## Changed files

- `app.py` — bounded opt-in full-data responses on existing dataset GET routes.
- `static/js/api/benchmark-api.js` — optional editor-data query on the existing getter.
- `static/index.html`, `static/js/app.js`, `static/js/paradigm-pages.js` — workspace placement and dataset/result/config integration.
- `static/js/dataset-workspace.js`, `static/js/utils/dataset-editor.mjs` — workspace and bounded local edit/quality/export model.
- `tests/test_upload_flow.py`, `tests/dataset-editor.test.mjs` — API, preservation, limits, editing, quality, and no-request regressions.
- `PHASE7_PROGRESS.md` — this report.

## Verification

- Focused JavaScript editor tests: **6 passed, 0 failed**.
- Focused Python upload-flow tests: **12 passed, 0 failed**. These cover preview contract, opt-in complete data, 2,001-row rejection, and old/new dataset IDs with original contents preserved after an edit-style upload.
- Final Python suite: `.venv\Scripts\python.exe -W ignore -m unittest discover -s tests -q` — **228 passed, 0 failed/errors**, 118.144 seconds.
- Final JavaScript suite: `node --test tests/*.test.mjs` — **68 passed, 0 failed**, 354 ms.
- `node --check` succeeded for the changed browser modules; `git diff --check` reported no whitespace errors (only existing line-ending normalization notices).
- The full regression suite includes existing classification/regression benchmark API coverage. No additional estimator training path was introduced by the editor.

## Limitations and deviations

- Direct browser UI verification could not run: Computer Use reported that the browser access host was unavailable and no browser was returned. Flask API tests and browser-module tests passed; the later runtime regression check below additionally exercises the live HTTP upload/editor/apply/restore endpoints.
- The editor deliberately declines datasets beyond the stated limits and does not edit nested cell objects. CSV apply preserves tabular values but may normalize source file format to CSV.
- Quality findings such as identifier, outlier, and leakage detection are heuristics, not conclusions. Data cleaning is permanent only after explicit Apply; the original upload remains stored under its original dataset ID.
- No AGENTS.md deviation, dependency, or endpoint was introduced.

## Runtime regression investigation — 2026-12-28

### Confirmed root cause

- The frontend's original guard in `static/js/dataset-workspace.js` rejected responses without `editor_data.columns`, `editor_data.rows`, and `preview` with “The server did not return complete editor data.”
- `static/js/api/benchmark-api.js` correctly constructs one GET to `/api/paradigms/{paradigm}/datasets/{dataset_id}?include_data=true` when opening or restoring the editor.
- The first live service on port 5000 was stale. Its listener was PID **17748**, launched with the project `.venv` and `app.py` at **18:07:23 +03:00**; the current `app.py` was modified at **19:09:48 +03:00**. A live GET with `include_data=true` returned the bounded preview shape (no `editor_data`), even though the ID and paradigm were valid. This is the response that triggered the frontend guard.
- Restarted the stale application from `C:\Users\D4RK\Documents\Git\MLBench` with `.venv\Scripts\python.exe app.py`. The live listener PID became **29080** (launcher PID **30624**), and `/api/health` returned `ok`. After restart, the same GET returned `editor_data` with all 100 rows and 7 columns plus `preview`.
- The live static JavaScript asset hash matched the working-tree asset; its response had `Cache-Control: no-cache`. This ruled out a stale static asset after restart. The stale component was the loaded backend process.

### Fix and safety behavior

- Restarted the stale process to load the existing current backend handler that honors `include_data=true`; no backend route or response format was added.
- Replaced the generic frontend response guard with a focused contract validator. It checks the active dataset ID, named columns, row widths, preview totals, and the existing row/column/cell limits. A preview-only response now says to restart the current server and explicitly states that preview rows were not substituted.
- Added actionable handling for expired/wrong-paradigm IDs, oversized responses, server failures, and malformed/incomplete response bodies. The bounded preview path remains separate.
- Removed the exact temporary upload IDs created for the live verification after the checks completed; the source CSVs and pre-existing uploaded datasets were left untouched.

### Live HTTP workflow verification

- Used the running server at `http://127.0.0.1:5000` and the existing `dataset/classification_binary.csv` (100 rows, 7 columns) for supervised, unsupervised, semi-supervised, self-supervised pretraining, and self-supervised downstream evaluation.
- For each of the five slots, the test uploaded the original dataset, opened complete editor data, locally changed one cell, applied through the existing upload route, restored the original ID, and reopened the applied dataset. All five passed; original row values remained intact, applied values appeared on the new ID, and all complete editor responses had 100 rows and 7 columns.
- The workflow used 10 existing-route uploads and 20 editor GETs total (four GETs per slot for initial open, post-apply open, restore, and reopen). Each open used exactly one GET. Local cell editing used **0 requests**. No benchmark endpoint was called and there were **0 estimator fits**.
- Focused regression tests after the contract validator and actionable error mapping: `node --test tests/dataset-editor.test.mjs tests/benchmark-api.test.mjs` — **11 passed, 0 failed**. This includes preview-only rejection, response integrity/limits, expired/oversized/server-failure messages, and the one-request `include_data=true` URL test. JavaScript syntax checks passed for the changed modules.
- Runtime-fix source changes: `static/js/dataset-workspace.js`, `static/js/utils/dataset-editor.mjs`, `tests/dataset-editor.test.mjs`, and `tests/benchmark-api.test.mjs`; the backend response route was already correct in the current source. The stale process was restarted; no backend code or API contract changed.
- A real browser interaction remains unavailable because the browser access host is offline. The live HTTP workflow and module-level request/contract tests passed, but they do not verify browser rendering or click behavior.
