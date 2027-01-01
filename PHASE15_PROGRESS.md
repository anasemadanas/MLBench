# Phase 15 — Data and Prediction Tables

## Implemented

- Added one browser-local shared table in `static/js/data-table.mjs` and integrated it with Dataset Preview, Dataset Editor, Model Manager predictions and neighbors, supervised retained predictions, and retained unsupervised, semi-supervised, self-supervised, dimensionality-reduction, and reinforcement results.
- The table supports sticky headers and row labels, bounded 100-row pages, sorting, global search, per-column filters, row/cell selection, column visibility/order/resize, compact and comfortable density, numeric/probability bars, signed diverging bars, categorical markers, missing/boolean indicators, reset, clipboard, and CSV/JSON export. Exports cover all, filtered, and selected rows using currently visible columns; CSV strings are protected against formula injection.
- Prediction views preserve source row IDs and estimator class order. They show available actual values, predictions, probabilities, decision scores, correctness, and regression residual/error fields. Residual is defined as `actual − predicted`; absolute and squared errors are derived from that value. Unavailable values remain missing.
- Supervised side-by-side comparison is available only for retained records with identical fold/source-row keys and matching actual targets. It reports exclusions, supports local selection of 2–8 algorithms, and reuses stored predictions only. It does not infer identities across runs or incompatible partitions.
- Model Manager sends `include_features=true` as part of its existing batch prediction request; the existing backend response-size and row limits remain authoritative. No endpoint was added. Prediction scores use the estimator's existing `decision_function` when supported, and are explicitly marked unavailable otherwise.
- Dataset Editor continues editing by original underlying row index, so sorting and filtering do not redirect edits. Existing undo/redo, clipboard, cleaning, conversion, apply, and restore paths remain in place.

## Resource and scientific limits

- At most 100 table rows are rendered in the DOM at once. Numeric indicator ranges are calculated on table mount or data update, not each sort/filter interaction, and indicators are disabled above 20,000 rows. Table search, sorting, selection, configuration, and exports issue no requests.
- Prediction row feature data is included only in the existing explicit batch-prediction action. Model fitting, prediction, and metric computation are not performed by table interactions.
- Existing retained results do not contain cluster membership probabilities or original source row IDs for all semi/self-supervised outputs. The UI shows the returned order and labels that limitation instead of fabricating identities or scores.
- The current application provides a dark-only page theme. The table uses the existing MLBench dark design; a light theme cannot be verified or integrated without a broader theme facility.
- No browser performance/RSS measurement was taken. The stated limits are code-level bounds, not measured speed or memory claims.

## Verification

- Focused JavaScript checks: `node --test tests/data-table.test.mjs tests/dataset-editor.test.mjs tests/model-manager.test.mjs tests/data-explorer.test.mjs tests/supervised-errors.test.mjs` — **26 passed, 0 failed**.
- Focused API/backend checks: `.venv/Scripts/python.exe -m unittest tests.test_model_management -q` — **7 passed, 0 failed**.
- Final Python regression suite: `.venv/Scripts/python.exe -m unittest discover -s tests -q` — **263 passed, 0 failed** (49.069 seconds).
- Final JavaScript regression suite: `node --test tests/*.test.mjs` — **118 passed, 0 failed** (16.805 seconds).
- `node --check` passed for `data-table.mjs`, `supervised-results.mjs`, `model-manager-page.mjs`, `app.js`, `dataset-workspace.js`, and `paradigm-pages.js`. `git diff --check` reported no whitespace errors.
- Browser verification was unavailable: the computer-use browser host reported that browser access was unavailable. API and unit tests do not establish an interactive browser session.

## Files involved

`static/js/data-table.mjs`, `static/index.html`, `static/js/app.js`, `static/js/dataset-workspace.js`, `static/js/model-manager-page.mjs`, `static/js/paradigm-pages.js`, `static/js/supervised-results.mjs`, `core/model_management.py`, `app.py`, `tests/data-table.test.mjs`, `tests/model-manager.test.mjs`, and `tests/supervised-errors.test.mjs`.
