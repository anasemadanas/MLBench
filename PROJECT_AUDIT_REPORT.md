# ML Benchmark Studio — Comprehensive Audit Report

Audit date: 2026-12-23  
Project: C:\Users\D4RK\Documents\Git\Supervised\ml_benchmark_project

Scope: read-only inspection and safe verification. No application code, settings, algorithms, or existing dataset files were changed. This report is the only file created for this audit.

> Historical status: this report records the repository as inspected on 2026-12-23. The separate installable Python Plugin System described below was subsequently removed, including its `/api/plugins` routes, manager, manifests, examples, and dashboard upload controls. Trusted local `ALGORITHM` auto-discovery remains; the plugin-endpoint execution risk and route inventory below are historical, not current. See README.md for the current architecture.

## Executive summary

Inspected backend, routes, frontend modules, CSS, algorithms, plugin system, tests, dependencies, documentation, manifests, examples, and hidden agent-hook files. There is no algorithms/ directory; built-ins are under supervised/. The current live service returns the correct JavaScript MIME for .mjs. The full Python suite passed (12 tests), Node association tests passed (2), AST parsing passed for project Python sources, and API smoke checks passed.

Two correctness issues were confirmed: one-row regression holdout yields R²=NaN inside a JSON response; and whitespace normalization can introduce duplicate column names after the duplicate check. An important security risk exists beyond trusted local use: unauthenticated plugin endpoints accept Python code and the server binds to all interfaces.

Real browser actions could not be automated because browser access is unavailable. Interactive clicks, DOM rendering, mode switching, charts, persistence, and downloads/imports are marked unverified.

## 1. Project architecture

### Backend
- app.py initializes Flask, static serving, MJS MIME mapping, API routes, and development server on 0.0.0.0:5000.
- data_loader.py parses CSV, JSON, delimited TXT, and XLSX (first worksheet).
- dataset_store.py persists uploads and metadata in uploads/ under UUIDs and expires them after 30 days.
- benchmark.py validates roles/options, optionally samples rows, creates shared holdout/CV splits, fits fold-local preprocessing and estimator clones, computes OOF predictions and metrics.
- Built-in classifiers/regressors are in supervised/classification and supervised/regression.
- plugin_system/manager.py manages custom Python algorithms; plugins/algorithms contains manifests; examples/algorithm_plugins has examples.

### Routes
| Route | Responsibility |
|---|---|
| GET / | Serves static/index.html |
| Flask static route | Serves files under static/; no custom JS fallback |
| POST /api/preview | Multipart dataset upload, persistence, parsing, preview response |
| GET /api/datasets/<dataset_id> | Restore uploaded dataset preview |
| POST /api/benchmark | Reads dataset_id or dataset plus config; executes benchmark |
| GET /api/health | Health check |
| GET /api/algorithms | Built-ins and plugins |
| POST /api/plugins/validate | Validate plugin source |
| POST /api/plugins | Install plugin |
| PATCH /api/plugins/<plugin_id> | Toggle plugin |
| DELETE /api/plugins/<plugin_id> | Remove plugin |

### Frontend/data flow
index.html loads Tailwind and Chart.js via CDNs and /js/app.js as an ES module. app.js imports benchmark-api.js, formatters.js, model-normalizers.js, algorithm-association.mjs, and file-types.js via relative paths.

The Upload Dataset label targets input#csvFile. The change listener passes the File to handleDatasetUpload. The API client posts FormData field dataset to /api/preview. Flask stores/parses the upload and returns dataset_id, columns, filename, samples, and counts. Frontend state is set, roles are assigned, preview/column UI is rendered, and dataset ID plus task/roles go to localStorage. Benchmark sends dataset_id and serialized config to /api/benchmark.

Pandas-derived type detection drives initial roles. Last column becomes the task target; earlier columns default numeric/categorical. Users can override roles. Standard models use fold-local imputation, optional scaling, one-hot encoding; categorical ID3/Categorical NB receive raw frames. GaussianNB has guarded sparse-to-dense conversion. Classification reports accuracy, weighted precision/recall/F1, MCC, score-based AUC, confusion counts. Regression reports R², MAE, MSE, RMSE, MAPE. Results populate table/chart/detail inspector. Config and results use Blob download and file-input import handlers.

## 2. Files inspected

- Backend: app.py, benchmark.py, data_loader.py, dataset_store.py.
- Plugins: plugin_system/__init__.py and manager.py; classification/regression manifests; example_centroid.py and example_ridge.py.
- Classification: __init__.py, categorical_id3.py, categorical_naive_bayes.py, decision_tree_clf.py, decision_tree_id3.py, knn.py, logistic_regression.py, naive_bayes.py, random_forest_clf.py, svm.py.
- Regression: __init__.py, decision_tree_reg.py, linear_regression.py, ridge_regression.py; supervised/__init__.py.
- Frontend: static/index.html, static/js/app.js, api/benchmark-api.js, and all four utility modules.
- All six static/css files.
- Tests: __init__.py, algorithm-association.test.mjs, test_categorical_algorithms.py, test_result_diagnostics.py, test_upload_flow.py.
- README.md, requirements.txt, root .gitignore, hidden .github/modernize agent-hook files.

uploads/ contains an existing CSV and metadata; they were not opened, changed, or deleted. No package.json/frontend build manifest exists.

## 3. Findings

### High — unauthenticated Python plugin execution reachable on LAN
Evidence: app.py:141–164 exposes validate/install, app.py:188–190 binds to 0.0.0.0, plugin_system/manager.py:104–115 writes submitted source and :164–181 imports/executes it. Root cause: no auth or sandbox. Affects the host process/files and LAN users. No malicious code was run. Repair priority: restrict network access or add authentication and isolation.

### High — regression holdout can emit JSON NaN
Evidence: benchmark.py:179–185 permits one test row; :391 calls aggregate r2_score unguarded; :402 uses it as rank_score; app.py:121 serializes response. Reproduced with four rows, 10% holdout and LinearRegression: HTTP 200 contained r2=NaN and rank_score=NaN. NaN is not standard JSON and strict browser parsing may fail. Affects regression UI, ranking and export. Represent undefined R² as null and rank finite results only.

### Medium — normalized headers can become duplicates
Evidence: data_loader.py:53 checks duplicates before :55 strips whitespace. Headers such as a and space-a-space pass then normalize to duplicate a. Affects role lookup, selected features and preprocessing. Normalize before duplicate/empty checks and test.

### Medium — frontend reports success when every algorithm fails
Evidence: benchmark.py:420–428 returns per-model error records in an otherwise normal response. app.js:495–521 displays “Benchmark completed successfully” after any HTTP success; renderResults detects successful count but does not set an all-failed status. The user can receive a false success message.

### Medium — debug_details config is exported but not imported
Evidence: app.js:454–465 exports debug_details; import handler around :974–998 does not restore its checkbox. Config round trips can change diagnostics.

### Medium — raw exception strings returned to clients
Evidence: app.py:83–86, :99–100, :122–124, :150–151, :163–164, :175–176 and :183–184 return str(exc). Root cause: broad catches serialize internal parser/runtime/plugin details. Could disclose paths or implementation info; public errors should be safe while details remain server-side.

### Medium — loader coverage misses advertised formats/edge cases
data_loader.py:12–49 implements CSV, JSON, TXT, XLSX. Tests cover CSV/XLSX but omit JSON/TXT, malformed workbook, empty upload, and whitespace-collision headers.

### Low — CSS modules are not loaded by active dashboard
index.html:7–9 loads CDN Tailwind/Chart.js and inline styles; no stylesheet link to css/main.css. main.css imports the other CSS modules. CSS changes in the repository do not affect the active page. Tailwind CDN production warning is real but unrelated to MIME/upload.

### Low — malformed TXT can be accepted as fixed-width data
data_loader.py:42–46 broadly falls back to read_fwf after delimiter sniffing fails; malformed delimited input may be interpreted unexpectedly. Add tests before changing parser behavior.

### Low — development server binds all interfaces
app.py:188–190 uses 0.0.0.0; README:108 documents LAN access and cautions against public exposure. This compounds plugin risk.

## 4. Category checks

- Syntax/imports: AST parsing passed for 24 Python sources; Node checks/tests passed; imports exist.
- Static/MIME: no custom route/fallback found. Live MJS is 200 text/javascript; app.js is 200 application/javascript.
- HTML IDs/listeners: no missing static selector IDs; actualPredCanvas is created dynamically. Upload label, listener, FormData name and URL align.
- API field names: client sends dataset, dataset_id, config exactly as Flask reads them; preview fields align.
- CSV/XLSX: upload, preview, restore and benchmark integration tests passed; XLSX uses openpyxl/first sheet.
- Classification/regression: Play Tennis tests passed; regression K-Fold smoke R²=1.0; one-row holdout defect reproduced.
- Persistence: dataset IDs/task/roles go to localStorage; server expiry is 30 days. Browser refresh was not exercised.
- Metrics: OOF classification checks pass; regression NaN and all-model failure UX findings above.
- Export/import: source handlers exist; actual browser file picker/download behavior unverified.
- Existing uploads data preserved.

## 5. Actual verification

1. python -m unittest discover -v — 12 passed.
2. node --test tests/algorithm-association.test.mjs — 2 passed.
3. Python AST parse over project source — all parsed.
4. Node syntax checks for app.js, benchmark-api.js, algorithm-association.mjs — passed.
5. Flask smoke: GET / 200 HTML; GET /api/health and /api/algorithms 200 JSON; missing preview/benchmark/plugin-file requests 400 JSON; invalid dataset restore 404 JSON.
6. Live HTTP: MJS 200 text/javascript; app.js 200 application/javascript.
7. CSV/XLSX preview, restore, benchmark, sample/column checks, and replacement-dataset test passed.
8. Regression K-Fold smoke passed. Four-row 10% holdout reproduced NaN R²/rank_score.
9. Not performed: real browser console/click, rendered preview/roles, interactive mode switch, charts, refresh restore, config/results download/import. Browser bridge and Playwright/Selenium/Puppeteer/jsdom were unavailable; source/API checks are not represented as browser tests.

Scikit-learn emitted a FutureWarning about a future metric averaging default; tests passed.

## 6. Prioritized repair plan

1. Secure plugin routes/execution and decide network exposure.
2. Make undefined one-row R² null and rank finite values; add edge test.
3. Normalize then validate headers; test duplicates/empty names.
4. Correct all-model-failed status.
5. Round-trip debug_details config.
6. Return safe public errors while retaining server logs.
7. Add JSON/TXT and malformed/empty upload tests.
8. Run browser E2E for initialization, upload, role rendering, task switching, results, persistence and import/export.
9. Decide/document whether legacy CSS modules are intentionally unused.

No application repairs were performed during this audit.

