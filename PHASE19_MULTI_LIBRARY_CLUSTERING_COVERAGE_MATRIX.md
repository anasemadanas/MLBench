# Phase 19 — Multi-Library Clustering Coverage Matrix

Updated: 2027-01-02. Phase 19 is complete for the verified local Windows scope. This records the existing tabular feature-matrix contract; it does not claim graph or time-series support or production deployment compatibility.

## Implemented optional backends

| Registry ID | Library / implementation | Runtime evidence | Contract and limitations |
|---|---|---|---|
| `fuzzy_cmeans` | scikit-fuzzy 0.5.0 `cmeans` and `cmeans_predict` through an sklearn estimator adapter | Native fit/predict, clone, membership normalization, independently recomputed FPC, Flask API, retained artifacts, and resource checks passed | Finite numeric input; Euclidean objective only; hard labels are `argmax` of native memberships; sampled membership rows are capped at 256; memberships are not classification probabilities |
| `hdbscan_external` | hdbscan 0.8.44 native `HDBSCAN` | Native fit and Flask API, clone, all-noise/single-cluster cases, row-aligned labels and strengths, and persistence artifacts passed | One core-distance worker; no prediction-data retention or unseen-row prediction; external `min_samples` includes the point itself, unlike sklearn HDBSCAN; strengths are not calibrated probabilities |
| `pyclustering_cure` | pyclustering 0.10.1.2 CURE adapter | Pure-Python native fit through Flask API, clone, parameters, and source-row label alignment passed under Python 3.14 / NumPy 2.5 | CCORE forced off; no native centers or unseen-row predictions are exposed; quadratic work guarded |
| `pyclustering_rock` | pyclustering 0.10.1.2 ROCK adapter | Pure-Python native fit through Flask API, clone, parameters, and source-row label alignment passed under Python 3.14 / NumPy 2.5 | CCORE forced off; the app's encoded numeric matrix does not preserve raw categorical similarity semantics; quadratic work guarded |
| `pyclustering_bang` | pyclustering 0.10.1.2 BANG adapter | Pure-Python native fit through Flask API, clone, parameters, and source-row label alignment passed under Python 3.14 / NumPy 2.5 | CCORE off; no unseen-row prediction; level-sensitive work guarded |

Optional packages remain in `requirements-hdbscan.txt`, `requirements-scikit-fuzzy.txt`, and `requirements-pyclustering.txt`. Discovery reports actionable install requirements without importing unavailable packages. Base-environment Flask startup and existing K-Means API execution pass with these packages absent.

## Remaining candidate decisions

| Candidate | Status | Concrete evidence or blocker |
|---|---|---|
| K-Medoids via scikit-learn-extra 0.3.1 | Deferred | `sklearn_extra.cluster` import fails with installed sklearn 1.10 because `sklearn.utils.extmath.stable_cumsum` is unavailable. |
| CLARA via scikit-learn-extra 0.3.1 | Deferred | Same package import failure; no usable native implementation in this runtime. |
| CommonNN via scikit-learn-extra 0.3.1 | Deferred | Same package import failure; no usable native implementation in this runtime. |
| K-Medoids via `kmedoids` 0.5.5 | Deferred | Isolated native fit works, but package is GPL-3.0-or-later and its precomputed distance input is quadratic in rows; licensing review and a bounded native distance contract are unresolved. |
| K-Modes | Deferred | `kmodes` 0.12.2 native fit works, but needs raw categorical values and a categorical distance/objective. The current unsupervised pipeline emits encoded numeric feature matrices. |
| K-Prototypes | Deferred | Same raw mixed-category contract mismatch as K-Modes; encoded one-hot numeric data changes its categorical objective. |
| X-Means | Deferred | pyclustering execution fails on NumPy 2 because its implementation references removed `numpy.warnings`; no compatible verified native alternative is in the current dependency set. |
| G-Means | Deferred | Same pyclustering / NumPy 2 runtime failure; no compatible verified native alternative is in the current dependency set. |
| Louvain community detection | Deferred | NetworkX Louvain works on graph input, but MLBench owns tabular feature matrices and has no graph edge/weight, vertex identity, ownership, or alignment contract. A k-NN graph cannot be silently substituted. |
| Leiden community detection | Deferred | `igraph` / `leidenalg` require graph input, which the app contract does not provide; igraph's GPL license also needs review. |
| Label propagation community detection | Deferred | NetworkX graph label propagation exists, but the same explicit graph input and vertex alignment contract is absent. |
| Time-series clustering | Deferred | `tslearn` algorithms consume sequence tensors shaped by series, time steps and dimensions. The current dataset is a 2D tabular matrix with no sequence grouping, time-axis, or padding/missing-time contract. |

Candidate evidence reflects the existing local Python 3.14 / sklearn 1.10 / NumPy 2.5 environment and previously completed native checks; it is not an exhaustive package survey.

## Resource, metric, and artifact contracts

- The shared pre-fit guard sums estimated work across every independent configuration in a request. It applies the existing operation and temporary-memory limits and does not raise either budget. Tests reject 30 individually legal but collectively excessive Fuzzy C-Means configurations before fitting.
- Hierarchical and other pairwise methods use conservative quadratic work and dense temporary-storage estimates. Agglomerative inspection retains at most 300 merge records; no refit is done for inspection. Native K-Means, Bisecting K-Means and Gaussian Mixture repeated initializations are included in fit-work estimates.
- Fuzzy work includes rows × features × clusters × `max_iter`; temporary storage includes dense input and four membership-sized buffers. The native iteration maximum is 1,000.
- HDBSCAN, CURE and ROCK use conservative quadratic proxies; CURE's work includes representative-point count. BANG work grows with configured levels (exponent capped at 12). These operation and byte estimates are conservative guards, not elapsed-time or peak-RSS predictions.
- Applicable cluster metrics use the configured distance for Fuzzy C-Means and external HDBSCAN. Davies–Bouldin and Calinski–Harabasz are omitted for non-Euclidean distance. Noise points are excluded from internal distance metrics; all-noise and single-cluster results retain undefined metrics as `null`. Every reported internal distance metric is explicitly labeled as an independent evaluation on the preprocessed matrix, not the estimator's native clustering objective. External label-agreement scores are calculated only when a separate reference column is supplied.
- `_matrix` excludes the reference column before preprocessing. A regression check changes reference labels and confirms the transformed feature matrix is unchanged.
- Fuzzy memberships and HDBSCAN strengths are sampled to at most 256 rows, persistence and cluster sizes to at most 200 entries, and centers only when a fitted estimator actually exposes bounded `cluster_centers_`. Full aligned labels remain available as the primary result artifact. No medoids or CURE hierarchy are invented.
- CURE, ROCK and BANG expose fitted-row labels only. Fuzzy C-Means has native prediction; external HDBSCAN is fitted with `prediction_data=False`. No new unsupervised model manager was introduced. Existing retained-estimator ownership remains the artifact contract.
- Graph construction and automatic cluster-count searches are not supported by the new implementations. X-Means/G-Means compatibility failures are documented above; no automatic search is implied.

## Knowledge Center recovery integrity

Git history and current diffs were inspected, along with the available VS Code Local History/storage paths and current taxonomy/discovery tests. No matching historical snapshot or Git version containing the previous Phase 18/19 article wording was found. Structural checks verify independent identities, all 122 non-alias mappings, Phase 18 implementation entries, Phase 19 articles, taxonomy/search aliases and links, educational-only records, and support/library states. Current wording is supported by the implementation matrices and registry; it is not represented as an exact recovery of unavailable prose.

## Verification

- `python -m unittest tests.test_optional_clustering_backends -v` in the isolated combined optional-backend environment — **12/12 passed**. This includes one `/api/unsupervised` request executing all five IDs plus a second independent Fuzzy C-Means configuration (six native fits, one HTTP request), output alignment, native parameter checks, artifacts, all-noise/single-cluster semantics, reference exclusion, and aggregate/repeated-initialization resource rejection.
- `python -m unittest tests.test_optional_clustering_backends.OptionalClusteringRegistryTests -v` in the base project environment without optional backend packages — **2/2 passed**, including Flask startup, registry availability and existing K-Means API execution.
- Combined Phase 18/19, algorithm execution, model inspection and Phase 09 resource suite — **80/80 passed** after the final Fuzzy C-Means schema correction, internal-metric interpretation update and repeated-initialization estimate fix.
- Previously completed Knowledge Center, generated-code and workload Node regression suites — **91/91 passed**. Browser visual behavior, Linux, Wasmer and production deployment are not claimed.
