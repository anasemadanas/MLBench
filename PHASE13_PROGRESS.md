# Phase 13 — Model Management, Export & Prediction

## Delivered

- Added `/model-manager.html` with a standalone model list, search, capability matrix, detail view, rename/description, confirmed deletion, trusted artifact download, schema/metadata/Python/requirements exports, single prediction, and bounded batch prediction.
- Added a contextual **Train Final Model** action to the completed supervised results page. It reuses the retained dataset ID and reviewed config; it does not re-upload data or retain CV fold estimators.
- Final training supports all **50 currently discovered supervised classification/regression algorithms**, including the two custom categorical estimators and composed estimators. It preserves each fitted preprocessing/selection pipeline. Optional tuning uses internal CV on the declared selected rows and refits the selected search pipeline on those rows; no outer-test score or CV fold winner is reused.
- The combined `GET /api/models` returns the current **77-algorithm capability matrix**, retained model summaries, limits, and defaults needed for local workload estimates. The other 27 algorithms have their native method metadata shown, but this manager does not claim final-model support for non-supervised paradigms.
- Prediction uses the stored fitted pipeline without refitting. Feature names/order, role, input type, target labels, effective parameters, preprocessing/selection, seed, dataset identity/sampling, runtime versions, training time, artifact size, workload, tuning procedure, and separately labeled benchmark evidence are retained.
- Single and batch prediction expose probabilities only when `predict_proba` is available; decision scores are separate. Non-finite outputs are rejected or optional outputs are omitted with an explanation. Batch output preserves row order and optional reference labels, capped at 2,000 rows, 200 columns, 8 MiB upload, 32 MiB expanded `.xlsx`, and 4 MiB JSON response.

## Limits and security

- Process-memory storage defaults: 20 artifacts globally, 5 per signed browser session, 24 MiB per artifact, 96 MiB aggregate, and 12-hour TTL. Environment controls: `MLBENCH_MAX_MODELS`, `MLBENCH_MAX_MODELS_PER_SESSION`, `MLBENCH_MAX_MODEL_ARTIFACT_BYTES`, `MLBENCH_MAX_MODEL_STORAGE_BYTES`, and `MLBENCH_MODEL_TTL_SECONDS`; upper bounds are 100 models, 32 MiB per artifact, 128 MiB aggregate, and 30 days. Capacity failures reject; artifacts are not silently evicted.
- Final training uses the existing benchmark concurrency slot and fit/preprocessing/workload validation. Inference is bounded to two concurrent requests per process. Oversized requests are rejected before parsing or prediction.
- High final-model workload confirmation is local and configuration-digest bound. If the server estimate is higher, the first request starts no fit; only a later explicit submit can confirm the server estimate. Configuration changes invalidate that retained estimate. Hard fit and preprocessing caps remain authoritative.
- Artifacts are protocol-5 pickle bytes created only from MLBench-controlled fitted estimators. No model-file import or arbitrary deserialization endpoint exists. Artifact downloads and the generated Python example prominently warn that loading pickle can execute code.
- Access uses unguessable model IDs plus a signed Flask session owner check. This is not authentication. Storage is process-local: restart, worker changes, or separate Wasmer instances can make models unavailable. Set `MLBENCH_SESSION_SECRET` for a stable signing key where appropriate; shared storage is intentionally not introduced.
- Browser-side metadata/schema/requirements/Python and prediction CSV exports require no export request. A manager open makes one combined model/capability GET; details, training, inference, rename/delete, and artifact download each happen only on explicit actions. The original uploaded dataset is referenced by ID, not re-uploaded. ZIP packaging was omitted because it is optional and no existing client ZIP utility is present.

## Verification

- Targeted Python: `7` tests passed; targeted JavaScript: `3` passed. Covered API upload-to-final-model flow, classification and regression, custom categorical ID3, preprocessing serialization/prediction parity, class probability alignment, batch row order/actual labels, internal search/refit metadata, workload confirmation and hard-limit rejection, session isolation, path traversal, absent model import, TTL, count and artifact-size limits, and all 77 capability records.
- Final full Python regression: `248` tests passed, `0` failures/errors/skips. Final full JavaScript regression: `110` passed, `0` failures/skips. After the later metadata, ZIP-size, storage-cap, workload-confirmation, and capability-label adjustments, focused Python (`7`) and JavaScript (`3`) tests passed again. `py_compile` and `node --check` passed.
- Test environment: Python 3.14.10, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, SciPy 1.18.1. One small classification pipeline serialized to **3,451 bytes** in the local API smoke test; no process-RSS measurement was taken.
- Browser automation was unavailable in this session (browser host and native pipe reported unavailable). Verification therefore used Flask's actual API test-client routes plus JavaScript tests, not an interactive browser session.

## Remaining limitations

- Model persistence is in-memory and per process; it is not durable or shared across workers/instances. There is no authentication or cross-device model recovery.
- Non-supervised models are listed with native method/capability information but are not trained or retained by Model Manager. Transformation/anomaly operations are not exposed as product actions yet.
- Excel batch input follows the current loader and supports `.xlsx`; legacy `.xls` is not supported by that loader. ZIP export and arbitrary model restoration are not implemented.
- The test suite emits existing scikit-learn deprecation, convergence, and benchmark fixture warnings; they were not globally suppressed.

## Phase 13 files

- `app.py`, `core/model_management.py`, `model_store.py`
- `static/index.html`, `static/js/app.js`, `static/model-manager.html`, `static/css/model-manager.css`, `static/js/model-manager-page.mjs`
- `tests/test_model_management.py`, `tests/model-manager.test.mjs`
