# MLBench Performance Baseline — Phase 14

Updated: 2026-12-31

## Scope and method

This is a local, bounded baseline for the Phase 14 loopback application. The probe `tools/performance_baseline.py` starts Waitress on `127.0.0.1` with four HTTP threads, creates independent cookie sessions, uploads a deterministic 40-row / 2-numeric-feature / balanced-binary-target CSV (589 bytes), and executes staged workloads at 1, 5, 10, 20, and 50 simulated users. Responses request gzip; byte counts include HTTP entity bodies after wire compression and exclude headers/TCP overhead. The client decompresses JSON only for parsing. Latencies are individual request samples; percentiles use nearest-rank. This is HTTP-client evidence, not browser-observed Network-panel evidence.

The probe instruments `DecisionTreeClassifier.fit` in-process for native estimator fit counts and `app.load_dataset` for parser calls. These counts do not include preprocessing `.fit`/`.fit_transform` calls. Queue depth and active jobs are sampled every 5 ms. CPU and process RSS/peak RSS use Windows `GetProcessTimes` and `GetProcessMemoryInfo`; these are process-level readings, not host-wide CPU utilization. RSS samples include the in-process Waitress server and the probe client. Each level's CPU/wall/RSS delta covers its full A+B+C stage and (for the one-user level) the representative synchronous search and model lifecycle.

## Environment

- Windows 11, build 26200; Intel Core i5-13500, 20 logical processors.
- Physical RAM: 31.77 GiB; available at inventory time: 16.28 GiB.
- Python 3.14.10; Flask 3.1.3; Waitress 3.0.2; NumPy 2.5.5; pandas 3.1.2; SciPy 1.18.1; scikit-learn 1.10.0; openpyxl 3.1.5.
- Optional explainability packages installed in this environment: SHAP 0.54.1 and LIME 0.2.0.1. No JavaScript package manifest or lockfile is present; frontend tests use Node's built-in test runner.
- Waitress: 4 request threads. Python thread count at probe start: 6. Native BLAS/OpenMP environment caps: 2 each for OpenBLAS, OMP, and MKL.
- Effective runtime inspection after importing the application via `threadpoolctl.threadpool_info()` showed the loaded NumPy OpenBLAS, SciPy OpenBLAS, and scikit-learn OpenMP pools each capped at 2 threads. A bare NumPy import outside MLBench's startup order reported 20 OpenBLAS threads; the application import applies the cap before numerical libraries initialize.
- Effective application limits: 1 concurrent benchmark/job worker; 8 queued jobs; estimator/native worker cap 2; 100 stored datasets globally; parsed-frame cache 64 MiB / 600 s; completed job results 8 MiB per result / 64 MiB total.
- Guest/default per-owner quotas, equal for accounts at their default: 10 datasets / 32 MiB, 2 retained models / 16 MiB artifacts, one concurrent benchmark, and 10 prediction requests per minute. Global fitted-model storage is capped at 20 models; these values were read from the active runtime modules and account quota configuration.
- Fresh process `import app` startup, three trials including interpreter startup: 1.444, 1.428, and 1.403 seconds; median 1.428 s.
- Idle/ready application process RSS at the start of the one-user workload: 173.5 MiB. Highest process peak during the staged run: 296.9 MiB. No claim is made that this represents a public-hosting process or a cold OS cache.

## Staged local concurrency results

Workload A runs three HTTP calls per simulated user: `GET /`, `GET /api/algorithms`, and `GET /api/datasets`. Workload B uploads and restores one dataset per session, submits a one-estimator holdout job, and polls to completion. Workload C reuses the same dataset ID for a five-fold job and polls to completion. Poll counts vary because the script stops on the first terminal result; that response includes the result payload. There is no separate result-fetch request.

| Users | A requests | A median / P95 / max (ms) | A response bodies (MiB) | A req/s | Upload+restore requests | Upload+restore median / P95 (ms) | Upload req/s | B accepted / 429 | C accepted / 429 | C peak active / queued | CPU seconds (stage) | RSS end / peak (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 11.18 / 47.97 / 47.97 | 0.14 | 47.09 | 2 | 29.79 / 51.38 | 32.75 | 1 / 0 | 1 / 0 | 1 / 0 | 0.50 | 182.7 / 201.2 |
| 5 | 15 | 45.19 / 208.94 / 208.94 | 0.72 | 55.34 | 10 | 61.83 / 133.66 | 55.67 | 5 / 0 | 5 / 0 | 1 / 4 | 1.53 | 194.9 / 201.2 |
| 10 | 30 | 175.84 / 334.48 / 355.43 | 1.45 | 52.01 | 20 | 84.77 / 283.34 | 52.29 | 10 / 0 | 9 / 1 | 1 / 8 | 3.02 | 206.9 / 211.3 |
| 20 | 60 | 392.91 / 708.58 / 811.36 | 2.90 | 49.86 | 40 | 141.40 / 652.63 | 46.15 | 12 / 8 | 11 / 9 | 1 / 8 | 4.80 | 229.0 / 233.2 |
| 50 | 150 | 591.47 / 1,559.21 / 1,673.13 | 7.24 | 49.90 | 100 | 352.96 / 1,889.81 | 39.68 | 18 / 32 | 14 / 36 | 1 / 8 | 9.92 | 284.2 / 296.9 |

All accepted jobs completed. Rejections were HTTP 429 from the existing bounded admission behavior. Since jobs completed while the submission burst was still arriving, accepted counts can exceed the instantaneous 1+8 active/queue capacity over the duration of a burst; sampled queue depth never exceeded 8 and active training never exceeded 1. Sampled queue wait median/P95 and execution median were:

| Users | B wait median / P95 ms | B execution median ms | C wait median / P95 ms | C execution median ms |
|---:|---:|---:|---:|---:|
| 1 | 0.4 / 0.4 | 87.6 | 0.3 / 0.3 | 141.7 |
| 5 | 109.3 / 183.6 | 48.7 | 276.8 / 516.6 | 134.8 |
| 10 | 206.3 / 428.8 | 51.3 | 551.3 / 1,024.7 | 143.1 |
| 20 | 294.6 / 457.2 | 59.3 | 712.4 / 1,169.4 | 142.8 |
| 50 | 427.5 / 514.4 | 60.7 | 842.8 / 1,221.1 | 150.3 |

The 50-user burst therefore did not start 50 estimators at once: it started at most one, retained at most eight queued tasks, and rejected requests beyond available admission as the worker remained occupied. Workload A throughput was 47.1, 55.3, 52.0, 49.9, and 49.9 requests/s at 1/5/10/20/50 users. Upload/restore throughput was 32.8, 55.7, 52.3, 46.2, and 39.7 requests/s. B submit+poll throughput was 14.2, 51.0, 44.9, 52.2, and 69.8 requests/s; C was 13.6, 29.7, 35.0, 36.2, and 39.2 requests/s. Measurements show growing tail latency under this four-thread local server; they do not establish capacity for a different host or worker configuration.

## HTTP workflow audit

| Workflow/action | Observed or source-derived requests | Evidence / interpretation |
|---|---|---|
| Initial HTML plus discovery and dataset list | Measured: 3 per simulated user (`GET /`, `GET /api/algorithms`, `GET /api/datasets`) | Workload A. It does not enumerate browser-loaded CSS/ES modules; browser host was unavailable. The three API/document bodies total about 0.14 MiB compressed per cold simulated session in this run. |
| Dataset upload and immediate preview | Measured: 1 `POST /api/preview` | Upload response includes preview and `dataset_id`; measured request body was 589 B and response body 1,156 B compressed. One parser call per new upload. |
| Restore/preview saved dataset | Measured: 1 `GET /api/paradigms/supervised/datasets/{id}` per user | Cache hit after upload; no additional `load_dataset` invocation. |
| Select algorithm / configure parameters | Source-derived: 0 | Uses current discovery metadata and local configuration state. Not observed in a browser. |
| Synchronous search benchmark | Measured representative: 1 `POST /api/benchmark` (567 B request, 1,691 B gzip response, 79.7 ms); success | Small holdout Decision Tree with two `max_depth` candidates and two-fold inner search. Five actual `DecisionTreeClassifier.fit` calls were observed. The returned fit-unit field was not captured by the probe; five is an instrumented estimator-call count, not a workload estimate. |
| Background job submit/result | Measured: one `POST /api/jobs` per submitted task; 2–41 `GET /api/jobs/{id}?include_result=1` calls per stage and user cohort as jobs reached terminal states | Terminal polling response contains the result; no second result retrieval. 429 counts are in the concurrency table. |
| Final-model train, inspect, predict, export | Measured one-user sample: `POST /api/models/train-final` (700 B request, 1,301 B gzip response, 20.6 ms); one `GET /api/models/{id}?include_inspection=1` (2,811 B gzip, 2.9 ms); one `POST /api/models/{id}/predict` (36 B request, 231 B response, 4.9 ms); one `GET /api/models/{id}/download` (8,761 B, 1.2 ms). | Training made one instrumented estimator fit. Inspection, prediction, and export made zero additional fit calls. The model was deleted after measurement. |
| Dashboard opening and rendering | Source-derived: 0 API requests | Reads browser-local result snapshots and renders locally. Not browser-observed in this run. |
| Experiment History and client-side result exports | Source-derived: 0 API requests for local history/export actions | Results/exports use browser storage and Blob downloads; model artifact export is the measured `GET` above. Not browser-observed. |
| Theme switching | Source-derived: 0 API requests | Local theme preference and chart refresh; not browser-observed. |
| Knowledge Center | Source-derived: 1 coalesced `GET /api/algorithms` on absent/stale session snapshot; 0 while its five-minute session snapshot is valid | Based on the existing request wrapper and five-minute snapshot policy, not browser-observed. |
| Model Manager list | Existing route is one `GET /api/models`; not included in the measured final-model detail lifecycle. | No repeated list request was generated by the probe. |
| Explainability | Not executed | A real SHAP/LIME call adds compute and could alter the process cache; it needs a separate bounded workload. Existing explainability cache is capped at 16 entries / 20 MiB / 30 min and its route has one compute slot. |

Request and response byte counts exclude HTTP headers and TCP/IP framing. Response sizes reflect gzip only when the server returned `Content-Encoding: gzip`. Initial static asset/module request counts, browser retry behavior, theme repaint, Dashboard tab transfer, and Console/Network panels remain unverified without browser access.

## Dataset parsing, cache, and storage

- Upload parse calls were exactly 1, 5, 10, 20, and 50 for the five cohorts; after each upload, the saved-dataset restore, holdout job, CV job, search benchmark, and final-model train produced **zero additional parser calls** for those same IDs.
- Dataset count and disk accounting before and after the complete probe were unchanged: 36 files / 79,272 bytes. The probe removed only its own temporary fixture uploads by matching the exact generated filename and SHA-256; parsed cache was empty after temporary dataset cleanup. The existing 64 MiB / 10-minute parsed-frame bound was not changed.
- Multiple tasks reused each session's existing `dataset_id`; no repeat uploads were performed inside a benchmark, job, search, or final-model lifecycle.
- This verifies reuse for this fixture and process. It does not measure cache eviction under a near-capacity workload or multiple process workers.

## Fit counts and scientific execution

- Holdout stage B: actual `DecisionTreeClassifier.fit` calls equaled accepted jobs (1, 5, 10, 12, 18); each accepted one-estimator holdout request fitted once.
- Five-fold stage C: actual fit calls were 5, 25, 50, 55, and 70, matching five outer-fold fits per accepted job (1, 5, 10, 11, 14 accepted jobs).
- A separate one-user GaussianProcessClassifier holdout required and received a configuration-digest-bound explicit confirmation at an estimated 1 fit unit. It returned HTTP 200/success and made 1 actual native fit (52.2 ms request latency, 589 B request / 1,617 B gzip response). No guard was bypassed; the one-user CPU/RSS row includes this probe.
- Nested search: 5 native estimator fits (two candidate values × two inner folds plus selected-candidate refit), successful.
- Final model: 1 native estimator fit. Inspection, single prediction, and binary model download caused 0 additional estimator fits.
- Preprocessing fit calls, evaluation prediction calls, repeated cross-validation, permutation importance, explainability, and high-cost estimator internals were not separately instrumented. Fit counts above are not equivalent to workload-fit units.

## Limits, bottlenecks, and optimization decisions

- The 50-user lightweight stage reached a median 591 ms, P95 1.56 s, maximum 1.67 s across the 150 measured requests. Dataset upload/restore P95 was 1.89 s. These are reproducible local observations under a four-thread Waitress service, one benchmark worker, and two native threads; they are not a hosting capacity promise.
- The bounded worker and queue behaved as configured and kept concurrent estimator execution at one. Rejections were expected backpressure, not failures of accepted jobs.
- No defect or redundant parse/fit was confirmed by these measurements. No production optimization was made: there is no comparable pre-change baseline, and changing worker/queue limits or dataset-store locking from a single local measurement would be speculative. No performance improvement is claimed.
- For Phases 15–22, additional libraries should be optional and lazy where possible, must honor the current two-thread cap, declare binary/runtime compatibility for Python 3.14 and NumPy 2.x, avoid import-time heavyweight initialization on core routes, and supply bounded artifact/workload measurements before activation. This is a recommendation, not an architecture change.

## Dependency vulnerability audit

Audit date: 2026-12-31. Commands used:

```powershell
pip-audit -r requirements.txt
pip-audit -r requirements-explainability.txt
pip-audit -r requirements.txt -r requirements-explainability.txt --format json
```

The core manifest alone reported no known vulnerabilities. The combined core plus optional explainability manifest reported one **moderate** finding: **Pillow 13.0.0, CVE-2026-137940 / GHSA-rr9w-vmjp-9cg9**, CVSS 4.0 score 5.7. A crafted TIFF can create a mode-I image with `INT32_MIN`; Pillow `ImageMath` integer division/modulo by `-1` can trap and crash the process. The reviewed GitHub advisory says affected versions are `<=13.0.0` and lists no patched version as of this audit. Pillow is transitive through the optional explainability image stack in this environment, not a direct core requirement. MLBench accepts tabular formats and no direct `PIL.ImageMath` / `ImageMath` call was found in application code, so the specific trigger is not on the inspected upload or explanation path; this does not make the installed dependency fixed. No dependency or lockfile was changed. A compatibility review is needed before any pin/upgrade once an upstream fixed release exists. [GitHub advisory GHSA-rr9w-vmjp-9cg9](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9).

## Verification and limitations

- Reproducible command: `\.venv\Scripts\python.exe tools\performance_baseline.py` (local-only, bounded; full five-level run completed; script cleans its own uploads and deletes its temporary final model).
- Script syntax: `\.venv\Scripts\python.exe -m py_compile tools/performance_baseline.py` passed.
- Focused existing resource/concurrency/ownership tests: `\.venv\Scripts\python.exe -m unittest tests.test_performance_controls tests.test_background_jobs tests.test_upload_flow tests.test_authentication -q` passed **68/68** in **8.519 s**. Expected negative-path workload and parser diagnostics were emitted by test fixtures.
- `git diff --check` passed; Git emitted pre-existing LF/CRLF normalization notices.
- The pre-phase complete regression evidence remains 458/458 Python and 251/251 JavaScript tests. Those suites were not rerun because this phase added a development-only measurement script and documentation without changing shared application code.
- Browser verification is blocked: Computer Use reported no browsers, unavailable browser host, and missing Windows native pipe. Therefore no visual acceptance, actual browser Network request count, Console check, responsive UI observation, or browser-side cache verification is claimed.
- The probe does not test 20/50 concurrent compute-heavy fits (by design), repeated CV, SHAP/LIME, account-specific upload races, job cancellation races, database contention, process restart persistence, multi-process servers, or public-host load. No capacity is extrapolated from these results.
