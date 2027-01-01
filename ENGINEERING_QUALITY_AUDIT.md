# MLBench Engineering Quality Audit — Phase 13

Updated: 2026-12-31

## Scope and evidence

This is a targeted review of the current modular-monolith implementation and the security/resource boundaries named in Phase 13. It inspected `app.py`, `benchmark.py`, `data_loader.py`, the `core` execution, validation, preprocessing, discovery, job, inspection and model-management modules, `dataset_store.py`, `model_store.py`, `auth_store.py`, `benchmark_report_store.py`, `tree_visualization.py`, frontend dynamic rendering call sites, requirements, and the relevant ownership/upload tests. The review did not repeat the algorithm coverage audit, did not execute destructive tests, and did not run the Phase 14 concurrency/load test.

Applicable instructions: the user-provided global and MLBench-specific `AGENTS.md` instructions. Skills used: `architecture-review` and `security-audit` from `.agents/skills`. Their evidence-first, minimal-change, safe-local-review procedures were followed. No instruction conflict was found.

## Architecture and dependency direction

MLBench remains a single-process Flask modular monolith. `app.py` is the HTTP composition root: it applies session/CSRF boundaries, request sizing, rate limits, owner scoping, route validation, and calls domain/application modules. `benchmark.py` coordinates supervised evaluation. `core/` contains paradigm execution, shared validation and preprocessing, discovery/factories, model management, inspection, explainability, and serialization. `dataset_store.py`, `model_store.py`, `benchmark_report_store.py`, and `tree_visualization.py` are bounded process-local stores; `auth_store.py` owns the durable SQLite account boundary. Browser ES modules use returned results for local rendering, editing, and exports.

Observed dependency direction is generally from Flask routes into core/store modules. Core execution does not import the Flask application. `core/model_management.py` reuses benchmark construction/validation helpers, which is an intentional shared execution dependency but creates coupling between final-model training and the benchmark coordinator. `app.py`, `benchmark.py`, and `static/js/app.js` have broad orchestration responsibilities; their size alone is not evidence for a rewrite. No circular import was confirmed in the inspected paths. A broad module-graph proof was not performed.

Existing useful patterns include a discovery registry and factory (`core/discovery.py`, `core/execution/supervised_factory.py`), sklearn preprocessing/evaluation pipelines, explicit per-paradigm execution modules, bounded store/repository-like modules, and a job-operation dispatch boundary. These reduce duplication or preserve training-fold isolation. No new pattern or layer was justified by this review.

## Findings and corrections

| Priority | Finding and evidence | Impact | Resolution / verification |
|---|---|---|---|
| P1 | Unexpected exceptions in preview/upload, dataset restore, algorithm discovery, and paradigm benchmark handlers were converted to public JSON with `str(exc)`. CSV/JSON/text/Excel parser exceptions were also included in user-facing upload errors. A library or filesystem exception can contain an absolute path or internal implementation detail. | Unnecessary internal information disclosure through public API responses. | Added `_unexpected_api_error()` to retain exception details in server logs and return a generic HTTP 500 response. Supervised benchmark and paradigm routes retain actionable validation `ValueError`/`TypeError` messages as client errors, while unexpected exceptions are sanitized. `data_loader.py` logs parser diagnostics and raises format-specific safe messages. Focused tests inject path-bearing exceptions into upload, parser, and discovery and assert details remain in logs but not responses. Failed upload cleanup is scoped to the current owner. |
| P2 | The three main orchestration modules combine multiple related responsibilities and merit future extraction only when a concrete boundary defect or change pressure appears. | Higher change-locality cost; no demonstrated current correctness or security failure from module size alone. | Deferred broad restructuring. The existing route, execution, registry, validation, store, and browser-module boundaries remain intact. |
| P2 | Dependency advisory scanning could not be executed because `pip_audit` is not installed in the existing virtual environment. | Current third-party vulnerability status is not established by this review. | No dependency was installed. The declared requirement ranges and local environment are not a vulnerability scan; this remains an explicit verification limitation. |

No P0 issue was confirmed. No ownership bypass, unsafe user-supplied pickle/joblib loading, arbitrary callable estimator parameter, or direct file-path exposure was confirmed in the inspected paths. This is not a claim that all paths are vulnerability-free.

## Security and trust boundaries

- Account passwords use Werkzeug scrypt hashes; unknown-user authentication performs dummy-hash work. SQLite statements use parameters except for update identifiers selected from fixed allowlists. Account quotas are capped at guest defaults.
- Account sessions have HttpOnly and SameSite=Lax cookies, session-version invalidation, and CSRF tokens for authenticated or authentication mutations. Unsafe requests reject cross-origin `Origin` and cross-site Fetch Metadata. `Secure` cookies are configurable and default off for local HTTP; deployments using HTTPS must set `MLBENCH_SESSION_COOKIE_SECURE=1` and a stable `MLBENCH_SESSION_SECRET`.
- Guest and account resources use distinct owner scopes. Dataset, model, tree-artifact, job, and report access checks are owner-scoped in their route/store paths. IDs are random; dataset IDs are normalized UUIDs and generated filesystem paths are rooted under the upload directory.
- Uploads are bounded by request, file, storage, row/column, and format validation. `.xlsx` expansion and batch prediction have separate bounds. Upload files are parsed as tabular data; imported reinforcement environments accept constrained JSON, not Python objects.
- Pickle is used only for MLBench-created fitted estimators in bounded model storage. There is no arbitrary model-file import endpoint and no API deserializes a user-provided model. The artifact download is an explicit trusted-model export and is labeled as executable when loaded; downloaded pickle must be treated as trusted only when it originated from the user's own MLBench session.
- Result JSON uses strict finite-value normalization; job/report/artifact stores have count, byte, and TTL bounds. UI paths inspected interpolate dynamic content through escaping helpers or DOM `textContent`; this was a targeted review, not an exhaustive browser-side taint proof.
- Error logs can contain technical diagnostics and must remain protected by the host's log access controls. API responses now avoid raw details on unexpected failures in the corrected paths.

## Resource management, reliability, and concurrency

The reviewed stores use locks and explicit TTL/capacity bounds. Dataset uploads serialize capacity checks and deduplication under the dataset-store lock. Queued/running jobs protect referenced datasets from deletion/expiry. Benchmark and inference operations use bounded semaphores; the benchmark decorator releases reservations in `finally`, and job execution releases the shared slot in `finally`. Model/report/tree stores reject or evict according to their documented policies; fitted-model capacity rejects rather than silently evicting. Parsed dataset frames and public artifacts are bounded and expiring.

Cancellation is cooperative at operation boundaries; a native estimator call is not forcibly interrupted. All stores and the job executor are process-local, so multiple workers do not share reservations, models, jobs, or report artifacts. This is an architectural deployment limit, not a fix target for this phase. Concurrent-user load testing remains deferred to Phase 14. No race defect was confirmed by the targeted inspection; this review does not establish concurrency correctness under adversarial load.

## Maintainability and single sources of truth

Runtime discovery metadata remains the catalog source for algorithm identity and supported parameter schemas; backend validators are authoritative. Shared resource limits, quotas, JSON safety, configuration-instance handling, and result formatting have dedicated modules. No new duplicate authority was introduced. Existing historical compatibility behavior was left in place. No dead code was removed because non-use was not established in scope.

## Verification

- Focused Python command: `.\.venv\Scripts\python.exe -m unittest tests.test_upload_flow.UploadFlowTests.test_unexpected_upload_failure_is_logged_but_internal_path_is_not_returned tests.test_upload_flow.UploadFlowTests.test_unexpected_discovery_failure_uses_safe_api_error tests.test_upload_flow.UploadFlowTests.test_parser_error_details_are_logged_but_not_returned tests.test_authentication.AuthenticationTests.test_two_accounts_and_guest_cannot_access_dataset_or_report tests.test_authentication.AuthenticationTests.test_guest_isolation_quota_and_origin_rejection tests.test_audit_repairs -q` passed **13/13**.
- `python -m pip_audit -r requirements.txt` — unavailable: the active `.venv` has no `pip_audit` module. No package was installed.
- Browser inspection was not repeated because Phase 13 changes no UI behavior. Prior project status records the local browser host/native pipe as unavailable; this phase makes no browser acceptance claim.
- Complete commands: `.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"` passed **458/458** in **143.459 s**; `node --test tests/*.test.mjs` passed **251/251** in **20.328 s**. `py_compile app.py data_loader.py tests/test_upload_flow.py`, `node --check static/js/app.js`, and `git diff --check` exited 0. Git emitted line-ending normalization notices, with no whitespace errors.

## Deferred improvements and remaining risks

- Extracting route groups from `app.py`, decomposing orchestration in `benchmark.py`/`static/js/app.js`, and formalizing dependency injection are deferred because no concrete defect requires a compatibility-risking restructure.
- Dependency vulnerability status remains unknown until an approved scanner is available in the environment. This audit does not establish security certification or production readiness.
- Default `SESSION_COOKIE_SECURE=0` is appropriate for the documented local HTTP workflow and must be overridden on HTTPS deployments.
- In-process ownership, rate limits, job bounds, and caches are per process; they are not shared coordination for multiple worker processes.
- Browser-side injection review was sampled, and network/visual acceptance was unavailable. Phase 14 load testing was not performed.
