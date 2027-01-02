# Phase 20 — Anomaly Detection and Dimensionality Reduction Coverage

Updated: 2027-01-02. Status: **Phase 20 complete for the verified local Windows scope.** Linux runtime, browser visual acceptance and production deployment are not claimed.

## Work Package A — PyOD anomaly detection

### Environment and package evidence

| Item | Evidence |
|---|---|
| Core runtime | Windows 11; Python 3.14.10; NumPy 2.5.5; pandas 3.1.2; scikit-learn 1.10.0; SciPy 1.18.1. |
| Selected distribution | PyOD 3.6.11, BSD-2-Clause, isolated under `%TEMP%\\mlbench-phase20-compat`; project core requirements were not changed. `requirements-pyod.txt` pins the verified PyOD version. |
| Core compatibility | PyOD universal Python wheel and Windows runtime fits verified in the isolated Python 3.14 environment. PyOD depends on Numba and Matplotlib among other scientific packages; a Linux cp314 binary-only resolution was incomplete because the resolver found no matching `kiwisolver` wheel for Matplotlib. Linux runtime compatibility is not claimed. |
| Optional behavior | Discovery is AST-based and imports no PyOD models at startup. Missing PyOD reports `unavailable` with `requirements-pyod.txt`; actual version is exposed in provenance when installed. |
| Runtime caveat | HBOS and INNE may incur first-fit Numba compilation. No compilation occurs at application startup. Native workers are bounded to one where supported. |

### Executable detector coverage

All eight rows below ran through a single API request on a deterministic 100-row, four-feature fixture, plus a second independent ECOD configuration (nine native fits, one HTTP request). Each produced aligned training labels, native training decision scores and native fitted threshold. The adapter preserves higher-is-more-anomalous score direction, normalizes native labels (`1` anomaly/`0` normal) to MLBench (`-1` anomaly/`+1` normal), and does not present scores as probabilities.

| Stable ID | Exact native class | Exposed native controls | Bound / limitation |
|---|---|---|---|
| `pyod_hbos` | `pyod.models.hbos.HBOS` | `n_bins`, `alpha`, `tol`, `contamination` | Histogram storage/work estimated before preprocessing/fit; numeric finite dense input. |
| `pyod_ecod` | `pyod.models.ecod.ECOD` | `contamination` | Empirical-tail temporary arrays and work bounded; numeric finite dense input. |
| `pyod_cblof` | `pyod.models.cblof.CBLOF` | `n_clusters`, `alpha`, `beta`, `use_weights`, `contamination` | Conservative clustering iteration estimate; rejects cluster count >= sample count; dense input. |
| `pyod_abod` | `pyod.models.abod.ABOD` | `n_neighbors`, named `metric`, `p`, `contamination` | Native mode fixed to `fast`; quadratic work and neighborhood scratch estimated. |
| `pyod_loda` | `pyod.models.loda.LODA` | `n_bins`, `n_random_cuts`, `contamination` | Projection count included in work/storage budget; seeded where native class accepts seed. |
| `pyod_knn` | `pyod.models.knn.KNN` | `n_neighbors`, `method`, named `metric`, `p`, `contamination` | Pairwise worst-case work estimated; no arbitrary callable metric or unrestricted workers. |
| `pyod_pca` | `pyod.models.pca.PCA` | `n_components`, `n_selected_components`, `whiten`, `svd_solver`, `tol`, `iterated_power`, `weighted`, `standardization`, `contamination` | SVD-like work and dense memory bounded; does not claim anomaly variance/probability artifacts. |
| `pyod_inne` | `pyod.models.inne.INNE` | `n_estimators`, `max_samples`, `contamination` | Aggregate ensemble work estimated; first Numba execution may compile. |

Preprocessing is the existing unsupervised preprocessing pipeline. The adapter rejects non-finite matrices and dense conversion above the existing 256 MiB temporary-memory cap. The centralized preflight sums work and retained output estimates across selected algorithm instances and runs before preprocessing/fitting. The phase does not increase any resource budget.

### Evaluation and artifact contract

- `labels`, `anomaly_scores`, and `anomaly_score_threshold` are retained for every successful detector result and aligned to the submitted row order.
- For PyOD, training labels correspond to native `decision_scores_ > threshold_`; threshold derives from the configured contamination and is not an estimate of true prevalence.
- Existing clustering-style external agreement metrics remain available when reference labels are selected. ROC-AUC and average precision are added only for aligned finite scores and two reference classes with an identifiable anomaly class. Standard `0/1`, `-1/+1`, and boolean cases infer the anomalous label; other encodings are omitted with an explicit status unless `reference_anomaly_label` is provided. Single-class reference labels leave ROC-AUC/AP undefined and omitted.
- Reference labels are excluded from feature matrix selection and do not influence fitting or preprocessing. No automatic threshold optimization is performed.
- Retained fitted estimators use the existing model inspection/artifact path. The phase does not add unseen-row model-manager prediction claims.

### Candidate dispositions

| Candidate | Decision | Concrete evidence / blocker |
|---|---|---|
| HBOS, ECOD, CBLOF, fast ABOD, LODA, KNN, PCA, INNE | Integrated and runtime verified | Eight distinct native classes add histogram, empirical-tail, cluster-relative, angular, random-projection, neighbor-distance, PCA-score and isolation-ensemble methods. |
| COPOD | Deferred | Official PyOD documentation describes ECOD as its refined, recommended successor and COPOD as retained for backwards compatibility; duplicating both adds little distinct coverage for this phase. |
| SOS | Deferred | Native scoring materializes pairwise probability/affinity state with quadratic memory; no additional capability justifies it under the current hard memory cap. A native bounded direct fit was explored, but it is not registered. |
| COF | Deferred | Fast native mode uses pairwise work/memory; memory mode trades it for higher computation. It substantially overlaps the available local-neighbor detector while adding less suitable resource behavior. |
| Feature Bagging | Deferred | Import/runtime requires the additional `combo` package; isolated PyOD installation lacks it, and no additional ensemble dependency is justified for this checkpoint. |
| SUOD | Deferred | Additional ensemble/dependency and worker orchestration do not fit the current bounded optional adapter contract without a larger resource design. |
| PyOD IForest, LOF, OCSVM | Not registered | Existing scikit-learn counterparts already cover these families; PyOD wrappers do not justify duplicate registry identities here. |
| Deep-learning PyOD methods | Deferred | Would require large neural dependencies and a separate training/resource contract. |

### Work Package A verification

`$env:PYTHONPATH="$env:TEMP\\mlbench-phase20-compat\\Lib\\site-packages;$PWD\\.venv\\Lib\\site-packages"; .\\.venv\\Scripts\\python.exe -m unittest tests.test_optional_anomaly_backends -v` passed **7/7** on the isolated PyOD run. It covers lazy optional availability/provenance, clone and native score-threshold semantics for all eight classes, one API request/nine fits with independent configuration, row-aligned outputs and independently recomputed reference AUC/AP, invalid contamination, single-class undefined metrics, summed resource rejection before fitting, and startup plus an existing Isolation Forest API run. The combined final Phase 20 suites passed **13/13** across isolated Windows Python 3.14 environments. `node --test tests/knowledge-center.test.mjs tests/python-code-generator.test.mjs` passed **75/75**, including unique runtime article mappings and selected optional requirement generation. Base-environment registry/startup checks passed; optional runtime cases skip when their isolated wheels are absent from `.venv`. No browser verification was performed. Linux runtime and production deployment remain unverified.

## Work Package B — Dimensionality reduction

### Package compatibility and selected native implementations

| Candidate | Disposition | Package and platform evidence | Integrated contract |
|---|---|---|---|
| UMAP | Selected | `umap-learn==0.6.1`; official universal wheel supports Python >=3.10 and classifiers include 3.14. Windows 3.14 fit/transform verified; Linux cp314 binary-only wheel resolution succeeded, runtime not tested. BSD-3-Clause. | `umap` uses native `UMAP`; sparse input is supported. Native transform works. `n_jobs=1` and `low_memory=True` are resource controls, `compatibility_layout=True` preserves current 0.5 layout behavior, and transform seed follows the requested seed. |
| openTSNE | Selected | `openTSNE==1.0.4`; Windows CPython 3.14 and manylinux cp314 wheels resolved; Windows 3.14 fit/transform verified. BSD-3-Clause. | Native `TSNE` returns a retained `Embedding`; actual `Embedding.transform` places new rows. Perplexity that native openTSNE would silently lower is rejected before work; `n_iter` minimum 300 preserves a post-early-exaggeration optimization stage. |
| PaCMAP | Selected | `pacmap==0.9.1` plus `faiss-cpu==1.16.1`; Windows 3.14 runtime verified, Linux cp314 binary wheels resolved. Apache-2.0 PaCMAP. | Native PaCMAP fit and transform; adapter retains bounded dense training basis because native transform requires `basis`. Native iteration schedule is kept and included in preflight work/memory. |
| TriMap | Deferred | Universal package metadata requires `torch>=2.1`; its Annoy dependency resolves from source rather than a compatible wheel in the checked Python 3.14 target. | Native transform exists, but dependency footprint and build path are not justified alongside three distinct selected objectives. |
| PHATE | Deferred | PHATE 2.0.0 adds Graphtools, PyGSP, deprecated, tasklogger and Matplotlib; project library metadata records GPL-2.0. | Deferred due broad graph stack and license footprint while UMAP, openTSNE and PaCMAP provide distinct local, global and t-SNE objectives. No runtime test is claimed. |

Official package/API sources used: [UMAP PyPI](https://pypi.org/project/umap-learn/), [UMAP API](https://umap-learn.readthedocs.io/en/latest/api.html), [UMAP transform](https://umap-learn.readthedocs.io/en/latest/transform.html), [UMAP reproducibility](https://umap-learn.readthedocs.io/en/latest/reproducibility.html), [openTSNE PyPI](https://pypi.org/project/openTSNE/), [openTSNE documentation](https://opentsne.readthedocs.io/en/stable/), [PaCMAP PyPI](https://pypi.org/project/pacmap/), [PaCMAP API](https://pacmap-docs.readthedocs.io/en/latest/api.html), [TriMap PyPI](https://pypi.org/project/trimap/), and [PHATE PyPI](https://pypi.org/project/phate/).

### Runtime, resource and Knowledge Center contracts

Stable IDs `umap`, `opentsne` and `pacmap` are lazy optional modules with pinned requirement groups, native class provenance and actual installed-version discovery. Sparse input is accepted by UMAP; openTSNE and PaCMAP dense conversions reject non-finite input and enforce the existing 256 MiB cap. Resource preflight estimates each backend and all selected instances before preprocessing or fitting. openTSNE rejects perplexity above `(n_samples - 1) / 3` so its native automatic lowering cannot make the executed configuration differ from the request. PaCMAP accounts for the retained transform basis. `evaluate_trustworthiness` is opt-in, uses a deterministic sample capped at 500 rows, and reports sample count and metric; no trustworthiness run is launched by default. Embedding axes are identified as learned coordinates, and explained variance is not fabricated. Knowledge Center articles, Library Directory metadata, and generated Python requirements include these backends; PaCMAP generation adds FAISS.

`tests.test_optional_dimensionality_backends` covers lazy registration/provenance, contextual parameter validation, native fit and genuine transform for each selected backend, API execution of three backends plus an independent configuration, finite row-aligned embeddings, optional bounded trustworthiness, sparse UMAP input, aggregate resource rejection, and openTSNE no-adjustment guard. The optional-wheel suite passed **6/6** in isolated Windows Python 3.14; all six dimensionality tests also pass in the compatible optional environment. The combined anomaly and dimensionality Phase 20 suites passed **13/13** on the latest run. Node knowledge and code-generation tests passed **75/75**. Linux package-wheel resolution succeeded for the selected dimensionality packages but Linux runtime was not run. Browser visual acceptance was not performed. No Phase 21 work is included.
