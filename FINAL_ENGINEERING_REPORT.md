# Final Architecture and Performance Engineering Report

## Scope and environment

Read-only inspection and focused resource protections were completed in the existing Flask and browser architecture. No dependency, route, algorithm, or frontend request flow was added. Measurements used the repository `.venv`, Flask's test client, and deterministic synthetic data (seed 41). Performance numbers are local measurements, not deployment guarantees.

At the start of this closure, the applicable instruction file was the global `C:\Users\D4RK\.codex\AGENTS.md`; no project or parent instruction file or override existed. This closure added the project-level `AGENTS.md` to make MLBench's permanent engineering constraints explicit. Both instruction sets were followed.

## Architecture and request path

- `app.py` remains the HTTP boundary. It loads/reuses uploaded datasets through `dataset_store.py`, calls paradigm-specific runners, and serves existing discovery, report, and visualization routes.
- `benchmark.py` owns supervised split, fold-local preprocessing, estimator fitting, metrics, and retained visualization data. Existing preprocessing/search infrastructure remains in use.
- Browser interactions for algorithm selection, parameter edits, data exploration, result charts, and export are local. The algorithm discovery response is shared; report and tree artifacts load only when requested/visible.
- Existing parsed-data caching, upload limits, workload estimation, and in-tab duplicate-run protection remain intact. The new benchmark semaphore is process-local and rejects rather than queues excess work.
- No new HTTP request or request payload was introduced. No new dependency was added.

### Request-count sample

The baseline Flask test-client walkthrough issued 11 requests (HTML/health/discovery, one preview upload, three benchmark runs, report create/read, tree contexts/artifact). Request bodies totaled 745,425 bytes and uncompressed response bodies 1,191,146 bytes. The same flow remains 11 requests after this work. Normal exploration/chart interactions remain zero-request. Re-running the same-dataset benchmark uses the existing parsed-frame cache.

| Request | Method | Trigger | Request bytes | Baseline uncompressed response bytes |
|---|---:|---|---:|---:|
| `/` | GET | Open app | 0 | 32,327 |
| `/api/health` | GET | Startup health check | 0 | 16 |
| `/api/algorithms` | GET | Startup discovery (shared promise) | 0 | 623,427 |
| `/api/preview` | POST | Upload one dataset | 589,463 | 136,809 |
| `/api/benchmark` | POST | Run one-model benchmark | 912 | 48,614 |
| `/api/benchmark` | POST | Run multi-model benchmark | 951 | 140,180 |
| `/api/benchmark` | POST | Repeat run using dataset ID | 909 | 48,614 |
| `/api/reports` | POST | Save report | 153,190 | 49 |
| `/api/reports/<id>` | GET | Open report | 0 | 141,137 |
| `/api/visualizations/<run>/<algorithm>` | GET | Open tree selector / get fold contexts | 0 | 204 |
| `/api/visualizations/<run>/<algorithm>?repeat=<n>&fold=<n>&tree_index=<n>` | GET | Open selected tree artifact | 0 | 19,769 |

Bytes are test-client HTTP body sizes, not TLS/network overhead. Report creation and artifact retrieval are optional user actions. Dataset upload occurs once; the repeated benchmark uses its dataset ID. No compression middleware or server setting existed in the repository, so the app now uses Python's standard-library gzip for accepted JSON bodies of at least 1 KiB. `/api/algorithms` measured 623,427 bytes plain and 59,666 bytes compressed (90.4% smaller) with identical decoded JSON. The discovery API's redundant `discovery` envelope remains for response compatibility; no client-side discovery round trip was added.

## Reproducible workload measurements

Synthetic supervised workload: 1,800 rows, 16 numeric columns plus one eight-level categorical column, binary target, 5-fold stratified CV, logistic regression and a 40-tree random forest, seed 41, permutation importance disabled.

| Measurement | Before | After | Notes |
|---|---:|---:|---|
| Wall time | 30.49 s | 19.21 s | 36.99% lower in these local runs |
| Process CPU time | 28.58 s | 15.63 s | 45.31% lower |
| Python `tracemalloc` peak before serialized tree storage | 50.79 MiB | 72.46 MiB | The earlier post-limit run exposed retained Python tree dictionaries |
| Python `tracemalloc` peak after serialized tree storage | — | 41.94 MiB | 42.1% below the prior 72.46 MiB run; 17.4% below the original 50.79 MiB run |
| Reported estimator training time, logistic / forest | 0.311 / 3.879 s | 0.158 / 2.443 s | Timers exclude some orchestration and visualization work |
| Reported prediction time, logistic / forest | 0.0046 / 0.3681 s | 0.0021 / 0.1782 s | Same synthetic task configuration |
| Outer estimator fits | 10 | 10 | Five folds × two algorithms; the forest fits 200 trees total |

The baseline profile showed up to 20 workers in OpenBLAS/OpenMP and 20 joblib CPUs. After the cap, a fresh process reported `joblib.cpu_count() == 2` and OpenBLAS at 2 threads. The result reports the forest's requested `n_jobs=-1` and effective value `2`. A Windows `GetProcessMemoryInfo` sample after serialized tree storage measured working set 154.14 MiB before the workload, 241.37 MiB peak (+87.23 MiB), and 16.14 MiB of retained serialized tree JSON. This is one process/workload sample, not a before/after RSS comparison. The earlier 72.46 MiB Python-allocation peak came from storing nested tree dictionaries; retaining serialized JSON strings cut that measured Python peak to 41.94 MiB. RSS includes native allocations and is reported separately.

The unbounded baseline accepted two overlapping benchmark requests (both 200, maximum active training calls 2). The new regression test holds one request in training and verifies a simultaneous request gets HTTP 429 immediately; only one training call occurs. Default process concurrency is one; `MLBENCH_MAX_CONCURRENT_BENCHMARKS` can set a bounded value up to eight. This is per Python process, not a cross-instance lock.

## Changes and evidence

- `core/common/resource_limits.py`: adds environment-configurable limits, clamps estimator `n_jobs` (including nested estimators), reports requested/effective values, and provides the nonblocking route guard. `MLBENCH_MAX_ESTIMATOR_JOBS` defaults to 2 and is capped at 16.
- `app.py`: loads resource controls before numerical libraries, applies one shared semaphore to all five execution routes, and gzip-compresses accepted large JSON responses without changing endpoint payloads.
- `benchmark.py`, `core/unsupervised.py`, `core/semi_supervised.py`, `core/self_supervised.py`: apply estimator worker limits before fitting. Reinforcement learning has no estimator worker pool; its existing aggregate step limit and the shared route slot bound its work.
- `static/js/app.js` and `app.py`: omit the repeated metadata field when creating a report; the server still accepts legacy explicit metadata and falls back to `result.report_metadata`. A representative 1,800-row result request fell from 45,244 to 44,692 bytes (552 bytes, 1.2%); report contents remain unchanged.
- `tree_visualization.py`: retains bounded tree artifacts as serialized JSON strings instead of Python object graphs, then decodes only when an artifact is requested. This lowers retained Python memory while preserving lazy tree views and the existing artifact API.
- `AGENTS.md`: adds permanent project guidance for scientific correctness, HTTP efficiency, resource bounds, and focused verification.
- `tree_visualization.py`: replaces scalar `np.isclose(total, 1.0)` with the equivalent scalar tolerance check (`1e-8 + 1e-5`) after the sample-count guard. Baseline profiling attributed about 1.96 s to 54,412 scalar `np.isclose` calls during forest visualization; the equivalent check avoids that repeated NumPy call.
- `tests/test_performance_controls.py`: verifies nested estimator worker caps and proves concurrent training is rejected without queueing or starting a second fit.

## Verification

Targeted verification: `python -m unittest tests.test_performance_controls tests.test_tree_visualization tests.test_four_paradigms tests.test_self_supervised` — 48 passed, 0 failed, 0 errors, 0 skipped.

Final full regression run for this closure: `.venv\Scripts\python.exe -m unittest discover -s tests` — **205 passed, 0 failed, 0 errors, 0 skipped** (88.008 s). `node --test tests/*.test.mjs` — **50 passed, 0 failed, 0 skipped** (169 ms). Both commands exited successfully; Python emitted expected estimator warnings and intentional failure-path logs.

## Limitations

- Worker limits and the benchmark semaphore are process-local. Multi-process or multi-instance hosting can run one permitted job per process; deployment-wide admission control would need platform coordination, intentionally not introduced here.
- Native thread environment limits take effect when numerical runtimes initialize. Hosts that import NumPy/scikit-learn before `app.py` may already have initialized native pools; estimator-level `n_jobs` clamping applies to supervised, unsupervised, semi-supervised, and self-supervised factories.
- A 429 response requires the user to retry after active work finishes. No request is queued, which bounds memory and concurrent training.
- Tree artifact retrieval now parses the retained JSON string when requested, adding a bounded parse cost to that optional request. The cache remains process-local and subject to its existing 64 MiB serialized-size cap and TTL.
- Permutation importance remains the largest optional compute path observed (baseline profile: about 22.45 s cumulative across ten calls for the measured explainability workload). Existing sample/work limits remain in place; users should expect it to cost more than ordinary metrics.
- Measurements are workload- and machine-specific. They do not establish Wasmer or multi-instance compatibility.

## Runtime and algorithm visibility closure

- Root cause of the upload crash: `/api/preview` returns `statistics[column]` objects, with numeric counts in `statistics[column].histogram` and bin records in `histogram_bins`. `showDatasetPreview()` selected the object and called `.map()` on the object itself. The summary histogram now reads its `histogram` array through `renderPreviewHistogram()`; the Data Explorer continues to render from `histogram_bins`.
- Coverage includes the actual preview upload route and the numeric, categorical, mixed, missing-value, and constant-column shapes. The regression test explicitly confirms that the old expression (`firstHistogram[1].map`) throws for the API object and that the corrected helper renders bars.
- Naive Bayes visibility issue: all six estimator IDs were in discovery, but only Gaussian and custom categorical shared the `naive_bayes` family. The four native variants appeared as separate families. All six now share one family and remain independently selectable by stable ID.
- Parameter schemas now expose only estimator-supported settings: Gaussian `priors` and `var_smoothing`; Multinomial, Bernoulli, Complement, and scikit-learn Categorical `alpha`, `force_alpha`, `fit_prior`, and `class_prior`; Bernoulli additionally `binarize`; Complement additionally `norm`; Categorical additionally `min_categories`; custom Categorical only `alpha`. JSON prior arrays are parsed by the UI and validated before factory use.
- Actual API plus frontend renderer counts: API 77 IDs, all available; frontend-selectable 76 because it intentionally omits the `decision_tree_id3` compatibility alias for `decision_tree_clf`. Counts by visible task view: supervised classification 26, supervised regression 23, unsupervised clustering 11, dimensionality reduction 6, anomaly detection 3, semi-supervised 3, self-supervised 2, reinforcement 2. Sum: 76. No other registered IDs were filtered or unavailable.
- Executed a real HTTP upload to `/api/preview` with numeric, constant, categorical, mixed, and all-missing columns, then rendered the returned payload using the browser-side summary and Data Explorer modules. Both rendered successfully. Native browser automation was unavailable in this session (`browser access host is unavailable`), so an actual visible-browser click-through could not be completed.
- Naive Bayes execution test uses negative-valued numeric features. Multinomial and Complement completed through the existing nonnegative MinMax preprocessing; CategoricalNB completed through the existing categorical encoding/discretization path. All six variants completed the benchmark request.

Targeted tests for these closure fixes: Python `tests.test_upload_flow`, `tests.test_algorithm_execution`, and `tests.test_estimator_parameters` — 33 passed; JavaScript `tests/data-explorer.test.mjs` and `tests/algorithm-selection.test.mjs` — 15 passed.

- Final regression verification after these fixes: Python .venv\\Scripts\\python.exe -m unittest discover -s tests — 207 passed, 0 failed/errors/skipped (120.954 s); JavaScript node --test tests/*.test.mjs — 54 passed, 0 failed/skipped (171.527 ms). The Python run emitted existing sklearn deprecation/convergence and intentionally exercised error-path logs; it completed with OK.

## Benchmark runtime and forest verification

- The UI message `Benchmark finished, but all selected algorithms failed` is emitted by `benchmarkOutcome()` only when the response contains zero successful models. `/api/benchmark` returns each model's `error` and traceback; `supervised-results.mjs` places those in the visible `Algorithm errors` section and the selected model detail panel. Existing frontend regression tests verify the message and escaped per-algorithm tracebacks.
- I could not reproduce that user-reported all-failed run with the available project fixtures. The failing dataset and submitted configuration were not supplied, so the exact per-algorithm root cause cannot be established from the generic summary alone. This is a remaining diagnostic limitation, not evidence that those user models succeeded.
- One confirmed Random Forest defect was reproducible in the factories: `random_forest_clf.create_model(random_state=23)` and its regressor counterpart silently replaced the selected seed with 42. Both factories now preserve a selected seed while retaining the existing default of 42; the Random Forest discovery schemas expose that setting. Bounded `n_jobs` remains enforced by the shared estimator worker limiter.
- `RandomForestClassifier`, `RandomForestRegressor`, `ExtraTreesClassifier`, and `ExtraTreesRegressor` are the native scikit-learn classes. Discovery exposes the compatible criteria and advanced tree options, including conditional `max_samples` and OOB settings. Invalid OOB-without-bootstrap combinations are rejected by parameter validation. Nonnegative Poisson regression remains data-dependent and can fail when target values are negative, as required by scikit-learn.
- Actual Flask API smoke run: all 76 frontend-selectable IDs executed and returned successful model results across task-appropriate supervised, unsupervised, semi-supervised, self-supervised, and reinforcement requests. The synthetic tabular data had 48 rows, eight numeric features, and one categorical feature. Small forest, epoch, and RL settings bounded the smoke workload. A preliminary invalid-input probe also confirmed that an embedding dimension larger than the selected feature count is rejected with a direct parameter error; that is a dataset/configuration constraint.
- Four forest estimators were compared with direct scikit-learn fits using the same holdout rows, fitted preprocessing, parameters, and random seeds. Predictions and task metrics matched; binary and multiclass probabilities matched by estimator class order. Random Forest cross-validation predictions matched direct fold-local fits. Grid Search and Random Search selected parameters and predictions matched direct `GridSearchCV` and `RandomizedSearchCV` pipelines. Native feature importance and benchmark JSON serialization succeeded. Random Forest tree artifacts were retained and readable; Extra Trees are not in the existing tree-visualization registry, though their native feature importance is available.
- Browser click-through was unavailable: the computer-use inventory reported no browser and `browser access host is unavailable`. Flask API and frontend renderer integration tests ran locally instead.

Changed for this task: `algorithms/supervised/classification/random_forest_clf.py`, `algorithms/supervised/regression/random_forest_reg.py`, and `tests/test_forest_runtime.py`. Existing frontend error rendering required no change.

Verification: focused forest tests — 5 passed; focused API algorithm execution tests — 2 passed; focused JavaScript error-rendering tests — 4 passed. Final regression suites: `.venv\\Scripts\\python.exe -W ignore -m unittest discover -s tests` — 212 passed, 0 failed/errors/skipped (96.301 s); `node --test tests/*.test.mjs` — 54 passed, 0 failed/skipped (210.933 ms). The Python suite logs an intentional estimator-failure traceback from an existing error-path test and finishes `OK`.

## Workload confirmation and classification sampling

- The supervised benchmark now uses server-configurable `MLBENCH_SOFT_WORKLOAD_FIT_LIMIT` (default 5,000) and `MLBENCH_HARD_WORKLOAD_FIT_LIMIT` (default 15,000). Startup rejects a hard limit below the soft limit. The hard limit is a **proposed, unproven default**, not a measured safe capacity: the existing local profile covers a small workload (10 outer estimator fits, 19.21 s, 241.37 MiB peak process working set), and cannot establish safety at 15,000 heterogeneous fit units. Operators should set a lower hard limit for constrained hosts. Existing independent preprocessing (5,000 work units), permutation prediction (50 million calls), per-model/search, upload, and concurrency protections remain mandatory; confirmation does not override them.
- Requests at or below the soft limit proceed normally. A request above it and at or below the hard limit must carry explicit acceptance and a SHA-256 digest bound to its configuration. Browser/server canonicalization covers numeric values consistently, including exponent-range values such as `1e-6`. The server recalculates workload before fitting, rejects a higher-than-client estimate with the server estimate and limits, and never retries. A later explicit Run click uses that server estimate only while the submitted configuration is unchanged; it then shows the local high-workload dialog again. Aggregate repeated-evaluation work is confirmed once before child folds run, while child execution retains the same hard cap.
- The browser reuses its existing estimator and algorithm discovery response. The local dialog shows fit units, both limits, percent over soft, selected algorithms, evaluation method/folds/repeats, search candidates, major algorithm contributors, estimated feature-matrix size, and relevant CPU/memory warnings. The optional lightweight preset first lists its proposed changes, then applies them only after explicit acceptance. It reduces eligible outer folds/repeats, ensemble sizes, search CV/iterations/candidate lists, RFE cost, and permutation importance. A session-local button restores the prior configuration. No preset is applied silently, and no extra request or endpoint was added.
- A server-previewed numeric target with many unique values or an identifier-like target triggers an advisory local choice; selecting Regression is explicit. No target task is changed automatically. Classification targets above the existing 1,000-class safety ceiling remain rejected by the server.
- Ordinary classification Row Limits use deterministic, seeded stratified sampling without replacement. The allocator preserves every class and the minimum count needed by the selected stratified evaluation when feasible. The benchmark result contains original and selected class distributions (bounded to 50 displayed labels); the UI labels the selected distribution. If the original data has a rare class, the server names it, reports its count and maximum feasible stratified fold count, and explains that a smaller Row Limit cannot fix it. If the Row Limit is the cause, the UI offers All Rows or an explicit fold adjustment. Group, time-series, and predefined-split methods still reject Row Limits, so group isolation and chronology are preserved.
- Nested search validation remains separate: before fit, the backend inspects each outer training fold, reports classes and counts that cannot support inner stratified CV, and gives its maximum feasible inner fold count. For supported holdout/stratified splitters, the browser also recommends a feasible inner-fold count from the selected class distribution; time and group splitters are skipped locally because counts alone cannot establish feasibility. Choosing a change is explicit and the backend remains authoritative.
- Focused tests covered below/above-soft confirmation, hard-limit rejection despite acceptance, configuration changes, higher server estimates, digest stability, local preset proposals, deterministic imbalanced sampling, rare original classes, nested-search fold recommendations, group/time Row Limit restrictions, and local dialog code paths. Final regression: `.venv\\Scripts\\python.exe -m unittest discover -v` — **218 passed, 0 failed, 0 errors** (61.642 s); `node --test tests/*.test.mjs` — **60 passed, 0 failed, 0 skipped** (180.685 ms). Python emitted existing scikit-learn future warnings and expected tracebacks in tests that intentionally exercise error handling.
- No live browser click-through was available in this run. A focused JavaScript regression test verifies that opening/using the confirmation and preset dialog helpers invokes no fetch/API helper; the actual end-to-end visual and accessibility behavior remains unverified in a browser.

Remaining limitations: fit units do not predict wall time or peak RSS uniformly across estimators, so the 15,000 hard default needs representative host measurements before it can be called safe. Preview distributions are intentionally bounded; unusually high-cardinality targets get server-side validation rather than a full browser-side class listing. Preset restoration is held in page state and is not persisted across reloads.

## Frontend Run button regression

- Root cause: `configurationDigest()` unconditionally called `crypto.subtle.digest()` before `/api/benchmark` and before the request-level `try/catch`. Web Crypto is unavailable on insecure LAN HTTP origins, so the promise rejected before the button entered its loading state; the browser had an unhandled rejection and no user-facing error. Normal small workloads were affected because digest generation ran for every submission, even without a high-workload confirmation.
- Fix: retain SHA-256 when Web Crypto is available; on HTTP origins without it, use a deterministic FNV-1a 64-bit configuration checksum. The server validates both encodings against its own canonical configuration. The fallback preserves configuration binding for the confirmation UX; it is not a cryptographic security boundary. The hard workload limit and backend validation remain authoritative. The supervised run wrapper now reports preflight exceptions and restores an interrupted loading state in `finally`.
- Verified all five click listeners: supervised (`runBenchmark`), unsupervised, semi-supervised, self-supervised, and reinforcement. The four non-supervised buttons already use `runWithLock`, which blocks duplicate runs and restores disabled/text state in `finally`; no changes were needed there. Supervised cancellation happens before disabling the button, and the existing decision lock prevents duplicate submissions during dialogs.
- Browser DevTools and live click-through were unavailable because the browser access host was unavailable. Focused regression tests simulated missing Web Crypto, verified the fallback digest is accepted by Flask validation, checked that preflight errors are surfaced, and covered listeners/locks for all five paradigms. Focused Python: 2 passed; focused JavaScript: 7 passed; JavaScript syntax checks passed. No dependency, endpoint, or request was added.

## Legacy workload rejection

- Removed the second hard rejection from `estimated_total_model_fits()`. That function now only estimates work; `validate_workload_confirmation()` is the single authoritative boundary for soft-limit confirmation and hard-limit rejection. Repeated evaluation validates the aggregate before child runs, and its internal children keep the aggregate-confirmed path while retaining the hard cap.
- With effective defaults/overrides in a fresh process, soft is 5,000 and hard is 15,000 (`MLBENCH_SOFT_WORKLOAD_FIT_LIMIT`, `MLBENCH_HARD_WORKLOAD_FIT_LIMIT`). Tests patch computed units at 4,999, 5,000, 5,001, 6,950, 6,965, 15,000, and 15,001; no thousands of estimator fits are performed. A bounded API regression submits all 27 currently selectable classification IDs at 6,950 units, verifies the unconfirmed request is rejected before estimator creation, then verifies confirmation returns successful results for every selected ID.
- Live HTTP verification confirmed the stale runtime: PID 27384 (Python 3.14 venv launcher, command `...\\MLBench\\.venv\\Scripts\\python.exe app.py`, started 12:34) returned 77 algorithms but no `workload_limits` from `/api/algorithms`. A real upload followed by a benchmark request selecting its 30 announced classification algorithms at 5 stratified folds returned HTTP 400 with the old `per-request limit is 5000` response at 6,985 units. The live process environment was read directly and has no `MLBENCH_*` variables. Its response differs from current source defaults, which are 5,000/15,000. The process restart was rejected by the command tool's policy, so the live fix remains unverified until that process is restarted.
- Focused workload-control module: `.venv\\Scripts\\python.exe -W ignore -m unittest tests.test_performance_controls -v` — **29 passed, 0 failed/errors**. `git diff --check` passed. The exact legacy error text no longer exists in source. Fresh source import reports 5,000/15,000 effective defaults.
