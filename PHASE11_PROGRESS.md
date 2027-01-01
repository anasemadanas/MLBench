# Phase 11 — Interactive Analytics Dashboard

## Status

Phase 11 is complete. No Phase 12 work was started.

## Architecture and Data Sources

- Added the standalone `/dashboard.html` page and linked it from the existing navigation and result/history actions.
- Reuses the existing `Chart.js` browser dependency, Phase 9 `experiment-storage.mjs` IndexedDB records, existing metric direction helpers, and the compact algorithm catalog already cached by the Phase 10 discovery flow.
- Current results are projected into a bounded `sessionStorage` snapshot when a benchmark completes or a result file is imported. This is not an experiment-history save and does not retain raw datasets, fitted estimators, tree artifacts, or full prediction arrays.
- Saved experiment summaries are read first. Full saved records are read from IndexedDB only for selected experiment IDs. No second result database was introduced.
- The projection covers all five learning paradigms and keeps only finite metrics, bounded fold summaries, confusion data, retained prediction diagnostics, embeddings, anomaly scores, reward/loss curves, and bounded feature explanation values when present.
- Imported experiment results continue to use the existing Phase 9 import and validation path.

## Dashboard Features

- KPI cards show selected algorithms, model success/failure counts, best available metric, fastest training/prediction times, dataset dimensions, evaluation strategy/fold count, summed recorded training time, and learning paradigms. Recorded model training time is identified separately from total benchmark duration.
- Leaderboard supports metric direction-aware sort, metric and time ordering, search, family and algorithm filters, top-N, missing-value omission, fold mean/standard deviation, and compatibility warnings. Incompatible records receive no rank. Rendered leaderboard rows are capped at 200; CSV retains all filtered rows.
- Supported data-driven views include metric and fold comparisons, relative metric heatmap/radar profiles, training/prediction cost charts, retained binary ROC and precision-recall curves, retained calibration bins, confusion-matrix comparisons, actual-versus-predicted, residuals, retained embeddings, anomaly score distributions, reinforcement reward curves, pretraining losses, and labeled feature-explanation comparisons.
- ROC/PR/calibration charts are only generated from retained binary probability rows. No probabilities, predictions, representations, or model internals are reconstructed. Sampled data and approximate curve sources are labeled.
- Users can filter individual algorithm series, select a bar/line presentation for applicable charts, hide/reorder sections, use compact layout, open charts fullscreen, and reset local preferences. Preferences are stored in `localStorage` only.
- CSV leaderboard/comparison, JSON summary, SVG/PNG chart downloads, and print are generated in the browser. Chart instances are disposed when the visible dashboard is rebuilt; charts render on intersection or explicit render/print.

## Limits and HTTP/Compute

- At most 10 experiments are selected, 200 models are projected per record, 300 points are retained per model series, 100 fold values are displayed in fold charts, 8 confusion/feature explanation tables are rendered per corresponding view, and 200 leaderboard rows are displayed.
- Current dashboard snapshots are capped at 4 MiB in session storage. If storage is unavailable or the snapshot exceeds the cap, the benchmark result remains intact and the dashboard displays the reason.
- Dashboard filters, chart settings, exports, and layout operations use browser memory/storage only: **0 MLBench API requests, 0 polling requests, and 0 estimator fits** from those interactions. The dashboard page and its local modules/styles are loaded on navigation. It reuses the existing Chart.js CDN dependency, which may make one external asset request on page open if not cached; it does not add an MLBench endpoint or API request.
- Workload confirmation, concurrency, dataset caching, and benchmark execution paths were not changed.

## Asset Sizes

Measured after implementation:

| Asset | Bytes |
| --- | ---: |
| `static/dashboard.html` | 4,363 |
| `static/css/dashboard.css` | 7,416 |
| `static/js/dashboard-page.mjs` | 23,176 |
| `static/js/utils/dashboard-data.mjs` | 14,398 |
| `static/js/utils/dashboard-charts.mjs` | 22,493 |
| `tests/dashboard.test.mjs` | 8,495 |

The dashboard-specific code is loaded only after opening the standalone page.

## Modified Files for Phase 11

- `static/dashboard.html`
- `static/css/dashboard.css`
- `static/js/dashboard-page.mjs`
- `static/js/utils/dashboard-data.mjs`
- `static/js/utils/dashboard-charts.mjs`
- `static/index.html`
- `static/js/app.js`
- `static/js/paradigm-pages.js`
- `static/js/experiment-history.js`
- `static/js/utils/experiment-schema.mjs`
- `tests/dashboard.test.mjs`
- `tests/experiment-history.test.mjs`
- `PHASE11_PROGRESS.md`

Several existing application files already contained work from Phases 1–10; only dashboard navigation/result projection hooks and the metric direction coverage were touched for this phase.

## Verification

- Focused JavaScript tests: `node --test tests/dashboard.test.mjs tests/experiment-history.test.mjs` — **16 passed, 0 failed**.
- Final JavaScript regression suite: `node --test tests/*.test.mjs` — **99 passed, 0 failed, 0 skipped**.
- Final Python regression suite: `.venv\Scripts\python.exe -m unittest discover -q` — **228 passed, 0 failed**. Expected validation-path logs and estimator/library warnings were emitted by existing tests.
- Flask test-client serving check: `/dashboard.html`, its CSS, page module, data module, and chart module each returned **HTTP 200** with appropriate MIME types.
- Static checks confirmed the dashboard page module has no `fetch`, `XMLHttpRequest`, estimator `.fit`, `.predict`, or `predict_proba` execution path.
- Browser host inventory reported that the browser access host and native pipe were unavailable. Actual browser navigation/rendering/download behavior therefore could not be exercised in this session; no visual-browser success is claimed.

## Known Limitations

- Classification diagnostic curves require probability rows retained in the current result; saved Phase 9 records intentionally omit raw prediction arrays, so they may show metrics/tables without diagnostic curves.
- Some paradigm-specific visualizations depend on result artifacts that the existing API actually retains. Missing outputs are omitted rather than recalculated.
- PNG export depends on the existing Chart.js canvas being renderable. Tables provide CSV/JSON/print output; chart-only image actions report when a table cannot be rasterized.
- Radar and heatmap cells are explicitly relative per-metric normalizations for compatible selected results, not an aggregate score or statistical comparison.
- Interactive cross-browser visual and assistive-technology testing remains pending because the browser host was unavailable.

## AGENTS.md Compliance

The implementation reused existing storage, result metadata, and visualization infrastructure; kept the dashboard client-side; preserved benchmark/evaluation behavior; added no dependency or server route; bounded projections and rendering; and did not modify unrelated algorithm or training code. This follows the applicable SOLID, KISS, DRY, YAGNI, performance, scientific correctness, and test requirements.
