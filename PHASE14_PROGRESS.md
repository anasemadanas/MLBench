# Phase 14 — Algorithm Internals & Fitted Model Visualization

## Status

Phase 14 implementation and final regression verification are complete. The current discovery response contains **77 algorithms**: 50 supervised, 20 unsupervised, 3 semi-supervised, 2 self-supervised, and 2 reinforcement. No `PROJECT_STATUS.md` is present, so this report records the phase status.

## Capability matrix

| Algorithm family / stable IDs | Inspection source and available values | UI / limits | Unsupported or qualified behavior |
|---|---|---|---|
| Decision trees: `decision_tree_clf`, `decision_tree_id3`, `decision_tree_reg` | Existing fitted `tree_` nodes: conditions, values, impurity, sample counts, class order, leaf results, and transformed feature names | Existing zoomable SVG tree view, node details, SVG/PNG export | Custom categorical ID3 is represented as its actual multiway branches in a bounded summary; it is not converted into a binary CART tree |
| Forests / tree ensembles: `random_forest_*`, `extra_trees_*`, `bagging_*`, `adaboost_*`, `gradient_boosting_*` | Fitted estimator trees, feature importances when exposed, component counts, and estimator indices | Existing tree renderer extended to member/stage selection; local exports | Gradient Boosting members are explicitly labeled additive regression-tree contributions. They are not presented as independent class predictions |
| Histogram Gradient Boosting: `hist_gradient_boosting_clf`, `hist_gradient_boosting_reg` | Estimator class, scalar parameters, and public fitted attributes that are available | Generic fitted summary | Internal predictor trees are not read because the installed estimator does not expose them through a stable public fitted interface |
| Naive Bayes: `naive_bayes`, `multinomial_nb`, `bernoulli_nb`, `complement_nb`, `categorical_nb`, `categorical_naive_bayes` | Class order, priors/counts, feature counts/log values, Gaussian means/variances, smoothing/threshold parameters, and custom category-count mappings when exposed | Bounded feature/class tables and JSON/CSV export | ComplementNB values are labeled complement feature weights, not conditional likelihoods. Custom categorical Bayes counts and priors retain its own probability formulation |
| Linear / generalized linear estimators | Fitted coefficients, intercepts, class order, and feature names from the transformed estimator input | Bounded tables; exports stay in the browser | Coefficients are not back-transformed or described as original-scale effects. Nonlinear estimators receive no linear equation |
| SVM: `svm`, `nu_svc`, `svr`, `nu_svr`, `linear_svc`, `linear_svr`, `one_class_svm` | Public support-vector counts/vectors, dual coefficients, intercepts, and kernel parameters when present | Bounded tables and local export | No fabricated two-dimensional decision boundary |
| LDA / QDA: `lda`, `qda` | Fitted means/priors and covariance/discriminant data only if the selected solver actually exposes it | Bounded tables | No covariance matrix is generated when the estimator did not retain one |
| Nearest neighbors: `knn`, `knn_reg` | Final retained Model Manager model; explicit query goes through its fitted preprocessing pipeline and native `kneighbors` | Model Manager “Inspect nearest neighbors”, max 20; displays fitted-row indices, distances, available target/labels, weights, and metric | Benchmark fold models are discarded, so no neighbor-query action is offered for them. Target values use sklearn’s fitted `_y` attribute when present; this private attribute is a compatibility limitation |
| Neural networks: `mlp_clf`, `mlp_reg`, `linear_autoencoder`, `linear_contrastive` | Layer sizes, bounded weight/bias matrices or custom projection/encoder/decoder weights, and retained training losses | Generic bounded model tables; retained SSL result data remains available locally | Large matrices/loss series are clipped and disclosed. No graph of thousands of edges is generated |
| Voting / stacking ensembles: `voting_clf`, `voting_reg`, `stacking_clf`, `stacking_reg` | Fitted component count/types and public final estimator attributes | Generic fitted summary | Component weights are not called feature importance. Nested component internals are not recursively serialized |
| Clustering and anomaly detection (20 unsupervised IDs) | Fitted estimator summaries: centers, cluster sizes, core indices, reachability, mixture weights/means/covariance, hierarchy arrays, offsets, and result labels/scores where present | Same lazy inspector; returned embeddings/labels remain the existing result data | Isolation Forest is identified as an anomaly estimator, not an ordinary class tree. LOF neighbor graph internals and unretained fit rows are not reconstructed |
| Semi-supervised (3 IDs) | Fitted label distributions/transduction where exposed, plus retained known/inferred labels and predictions | Same lazy inspector and existing result data | The fit uses the actual semi-supervised training partition; no labels are inferred again for viewing |
| Self-supervised (2 IDs) | Fitted representation weights/attributes, existing embeddings and loss history | Same lazy inspector and existing result data; embedding display is capped at 500 rows | Separate downstream evaluation remains labeled as such; no pretraining or probe is repeated for viewing |
| Reinforcement (2 IDs) | Existing agent Q-table plus training/evaluation reward data | Same lazy inspector and result detail view | No additional episodes are run. Q-table cells are bounded by existing GridWorld limits |

The capability metadata is attached to the existing `/api/algorithms` response and the existing Model Manager capability response. It uses discovery IDs and implementation provenance; extraction itself checks actual fitted attributes rather than display-name patterns. Unsupported operations include an explicit reason in the response metadata.

## Artifact architecture and correctness

- `core/model_inspection.py` extracts summaries from already-fitted objects. It does not call `fit`, `predict`, `transform`, scoring, or calibration methods.
- `tree_visualization.py` remains the single artifact store and existing retrieval route. Benchmark summaries are generated after each fit, keyed by run/algorithm/repeat/fold and session owner. Fitted CV models are not kept.
- Store policy: 2-hour TTL, 128 artifacts, 16 MiB per artifact, and 64 MiB aggregate. Eviction now removes the oldest insertion, retaining the newest artifacts from the active run.
- Supervised result JSON includes only small context IDs/availability, not fitted arrays. Non-supervised inspection summaries are also loaded only by an explicit view action.
- Final deployable model details use the existing model route with `include_inspection=true`; ordinary metadata loading does not unpickle the estimator.
- A KNN query is an explicit action on a retained final model. It reuses its stored preprocessing pipeline, returns at most 20 native neighbors, and performs no fit.
- Features are named at the estimator input stage where that mapping is available. Fold summaries remain separate and are labeled holdout, repeat/fold, or paradigm-specific fitted source; incompatible folds are never combined.
- All rendering and JSON/CSV export work is browser-side. No endpoints or dependencies were added.

## Representative artifact sizes

Measured using 30 rows, two numeric features, default-sized fitted summaries except the explicitly small four-tree forest:

| Example | Serialized inspection payload |
|---|---:|
| Logistic Regression | 843 bytes |
| Gaussian Naive Bayes | 726 bytes |
| Decision Tree (`max_depth=4`) | 3,230 bytes |
| Random Forest (`n_estimators=4`, `max_depth=4`) | 17,412 bytes |

These are representative samples, not worst-case bounds; the hard artifact limits above remain authoritative.

## Request / computation impact

- Opening existing benchmark pages does not fetch inspection artifacts.
- Clicking a benchmark inspection link uses the existing context and artifact GETs; repeat/fold/member selection reuses the existing retrieval route. Chart/export interaction after retrieval is local.
- Opening Model Manager still uses its existing combined request. Clicking “Inspect fitted model” makes one explicit GET using the existing model detail route. Neighbor inspection is one explicit existing prediction POST.
- Summary extraction runs after already-required fitting and adds no estimator fits or predictions. Its array inspection is bounded to 2,000 matrix cells / 500 vector values and 200 feature names; custom ID3 traversal is capped at 3,000 nodes.
- The store is process-local. Artifacts expire on TTL, eviction, or worker/process restart; separate Wasmer instances do not share the store.

## Verification

- Focused Python coverage exercised tree/forest and boosting structures, Naive Bayes values, linear coefficients, categorical ID3 branches, KNN preprocessing/distances, artifact ownership, explicit Model Manager inspection, and Q-table retrieval.
- Final Python regression suite: **261 passed, 0 failed, 0 skipped, 0 errors** (`unittest discover`, 75.597 seconds).
- Final JavaScript regression suite: **111 passed, 0 failed, 0 skipped, 0 errors** (`node --test tests/*.test.mjs`, 15.918 seconds).
- Direct artifact size measurements are listed above. Tests verify store capacity evicts oldest and retains recent artifacts.
- Browser UI automation was not performed. Flask/API integration, response contracts, browser module syntax, and JavaScript unit tests were verified; these are not claimed as a manual browser session.

## Modified files

`app.py`, `benchmark.py`, `core/model_inspection.py`, `core/model_management.py`, `core/reinforcement.py`, `core/result_schema.py`, `core/self_supervised.py`, `core/semi_supervised.py`, `core/unsupervised.py`, `tree_visualization.py`, `static/js/model-manager-page.mjs`, `static/js/paradigm-pages.js`, `static/js/supervised-results.mjs`, `static/js/tree-visualization-page.js`, `static/model-manager.html`, `tests/model-manager.test.mjs`, `tests/test_benchmark_report.py`, `tests/test_forest_runtime.py`, `tests/test_model_inspection.py`, `tests/test_self_supervised.py`, `tests/test_tree_visualization.py`, and this report.

## Remaining limitations

- HistGradientBoosting predictor trees are intentionally unavailable through stable public attributes.
- Cluster dendrogram drawing and richer heatmap/chart views are not implemented; supported hierarchy, matrix, and score data are presented as bounded tables/JSON.
- Retained benchmark artifacts are process-local and may expire or be evicted under load. The UI then reports the artifact as unavailable rather than rebuilding it.
- Native KNN neighbor target lookup relies on sklearn’s private fitted `_y` attribute where the estimator exposes it; a future sklearn change may remove that part while distances/indices remain available.
- No actual browser-session verification was performed.

## Corrective UI verification (2026-12-29)

### Root cause and evidence

- `static/js/supervised-results.mjs` had changed the original algorithm-ID eligibility check to a strict `inspection_available === true` check and returned an em dash for every successful result without that flag. This made supported View actions disappear silently when metadata was absent or a bounded artifact was not retained/was evicted. The existing store has TTL, byte, and artifact-count limits, so unavailable contexts are a legitimate state as well.
- Available Git history for this file contains only the initial repository commit; it cannot identify a later commit that introduced the conditional. The current source comparison confirms the earlier code showed tree buttons for the supported IDs without this metadata gate.
- I could not inspect the user's actual browser session: the browser access host was unavailable. No MLBench process was found on the development ports. Port 8000 belongs to `python -m uvicorn app.main:app` and returns 404 for both `/` and `/api/algorithms`, so it is not an MLBench service. The reported runtime cause cannot be tied to that unrelated process.

### Corrections

- Successful supervised result rows now always show the supported algorithm-specific action. When its retained artifact is unavailable, the action remains visible but disabled and states that the artifact was not retained or expired; the API retains its explicit 404 explanation.
- Restored `View Tree` for CART trees and categorical multiway ID3, `View Forest` for Random Forest and Extra Trees, and `View Ensemble Trees` for Bagging, AdaBoost, and Gradient Boosting. The existing tree page keeps its tree/member selector, node details, zoom, pan, and SVG/PNG export.
- Categorical ID3 now serializes its actual multiway branches into the existing tree artifact contract and renderer. It is not converted into a binary CART tree.
- Supervised inspection controls now use algorithm-specific labels for Naive Bayes, linear estimators, SVM, MLP, clustering, component models, and Q-learning/SARSA. Other paradigm result links use corresponding centroid, dendrogram, component, anomaly, and Q-table labels. KNN neighbor queries remain available only through compatible retained final models in Model Manager.
- Added bounded local SVG views from retained attributes: Naive Bayes fitted likelihood/mean heatmaps, linear coefficient bars, MLP layer architecture, cluster centroid projection, hierarchical dendrogram, component loadings/available explained variance, and RL Q-table heatmap. Captions identify estimator-space/probability limitations. No model is retrained and no endpoint or dependency was added.
- Repeated clicks on the same supervised inspection action focus the already-open per-run/per-algorithm window, reusing its loaded artifact.

### Verification

- `python -m unittest tests.test_tree_visualization -q`: **14 passed**. Includes benchmark-to-artifact retention for categorical ID3, existing tree/forest serialization, fold contexts, and API route ownership/selection.
- `python -m unittest tests.test_model_inspection -q`: **12 passed**. Existing bounded fitted-attribute inspection coverage remains green.
- `node --test tests/supervised-errors.test.mjs tests/tree-visualization.test.mjs`: **12 passed**. Includes algorithm-specific action mapping, visible unavailable state metadata, binary tree rendering, and categorical multiway branch rendering.
- `node --check` passed for `supervised-results.mjs`, `app.js`, `tree-visualization-page.js`, `tree-visualization-renderer.js`, and `paradigm-pages.js`; Python bytecode compilation passed for `benchmark.py` and `tree_visualization.py`.
- Actual browser verification remains unverified because the browser integration is unavailable and the discovered HTTP service is unrelated. Flask route tests and module tests do not establish the user's live UI result.

Corrective UI changes touched `benchmark.py`, `tree_visualization.py`, `static/js/app.js`, `static/js/paradigm-pages.js`, `static/js/supervised-results.mjs`, `static/js/tree-visualization-page.js`, `static/js/tree-visualization-renderer.js`, `tests/supervised-errors.test.mjs`, and `tests/test_tree_visualization.py`, in addition to this report.
