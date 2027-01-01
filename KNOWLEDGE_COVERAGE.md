# Knowledge Coverage — Phase 16.6-A Supervised Encyclopedia

Updated: 2027-01-01. Counts were measured from live discovery and the existing Knowledge Center modules in this working tree; they are not a claim of exhaustive coverage of machine learning research.

## Critical family-content reconciliation (current correction)

The tracked pre-correction Knowledge Center source at `b61f4db` exposed **19 sections / 54 families / 364 A–S topics**. Each of those **364** records now maps to a canonical identity; the reconciliation check found **0 missing**. The current A–S presentation has **19 sections / 53 families / 363 rows** because one duplicate alias row, `Passive-Aggressive`, is nested under the canonical `Passive-Aggressive Classifier` article. Its original description and variant text remain expandable and searchable. Ten pre-overlay source records are retained under article details with their original family/section, variants, implementation, cost, availability, and references.

The taxonomy now consumes **144** previously omitted A–S family/method/variant topic records from the same canonical catalog as the Encyclopedia. It also retains the **50** new supervised articles, all **62** educational source records (including nine explicit cross-references to those stable article IDs), and all **four** legacy reference records. `KNOWLEDGE_FAMILY_RECONCILIATION.md` lists every available A–S record, each educational source record, every restored nested source record, its canonical identity, rendering path, and accessibility status.

Focused regression verification: `node --test tests/knowledge-center.test.mjs` passed **37/37**. The added rendered-output checks exercise every canonical taxonomy entry, all 363 current A–S rows, search text, support state, stable identities, and preservation of the original 364 baseline mappings. Content older than source baseline `b61f4db` remains unverifiable; the targeted Codex-session search found no separate recoverable source snapshot.

## Phase 16.6-A — Supervised scientific inventory (current; PARTIAL)

Live discovery: **110 registered / 109 selectable / one hidden compatibility alias / zero diagnostics**; scikit-learn **1.10.0**. The 109 selectable executable algorithms retain **109/109 independent article mappings**. The supervised executable subset is **33 classification + 37 regression = 70**; the other three discovered classification-category records are semi-supervised entries and one registry record is the hidden alias.

This change adds **50 independent educational-only articles**: **32 classification** and **18 regression**. Those IDs are listed below; each resolves exactly once inside its scientific family and has a method-specific definition, formulation/symbols, objective or learning principle, training and prediction account, worked example, assumptions, strengths, limitations, complexity, preprocessing, evaluation guidance, implementation context, and source links. They have no executable registry ID. Article records are separate from runtime discovery. Combined independent article records are **159** (109 executable plus 50 educational-only); this count does not imply that every established supervised algorithm has an article.

| Measure | Verified count | Interpretation |
|---|---:|---|
| Executable algorithms | 109/109 | Runtime discovery; one of 110 registered IDs is a hidden compatibility alias. |
| Existing executable articles | 109/109 | Preserved; registry-backed Configure panels remain the source for live parameters/defaults. |
| New educational-only articles | 50 | 32 classification and 18 regression. |
| New article option records | 50 | One curated, sometimes compound option record per new article; not a count of all individual native values. |
| Unique HTTPS reference URLs in the new records | 65 | URL presence only; not a fresh independent verification of every claim or link's current availability. |
| Supervised runtime parameter schemas / enumerated option values | 571 / 378 | From discovery; schemas are not a complete list of meaningful native options omitted from MLBench. |
| Supervised native implementation/default records | 68 / 67 verified defaults | The custom categorical implementations and the Polynomial Regression composite do not have a single ordinary native estimator signature/default record. |
| Optional external supervised libraries installed in the checked `.venv` | 0 among XGBoost, LightGBM, CatBoost, imbalanced-learn, statsmodels, Orange, River, mlxtend, pomegranate, pyGAM, PyTorch, TensorFlow, JAX, H2O and mlpack | Discovery also reports their corresponding package versions unavailable. This is environment evidence, not a claim that those libraries are generally unavailable. |

**Classification educational IDs:** `clf_c45`, `clf_c50`, `clf_chaid`, `clf_quest`, `clf_conditional_tree`, `clf_oblique_tree`, `clf_oner`, `clf_ripper`, `clf_cn2`, `clf_bayesian_network`, `clf_bayesian_logistic`, `clf_lvq`, `clf_lssvm`, `clf_rvm`, `clf_blending`, `clf_balanced_rf`, `clf_easy_ensemble`, `clf_rusboost`, `clf_balanced_bagging`, `clf_rbf_network`, `clf_elm`, `clf_ordinal`, `clf_multilabel`, `clf_multiclass_reduction`, `clf_cost_sensitive`, `clf_xgboost`, `clf_lightgbm`, `clf_catboost`, `clf_decision_list`, `clf_assoc_rule`, `clf_passive_aggressive`, `clf_rda`.

**Regression educational IDs:** `reg_lars`, `reg_wls`, `reg_gls`, `reg_spline`, `reg_gam`, `reg_negative_binomial`, `reg_binomial_glm`, `reg_lad`, `reg_lts`, `reg_pcr`, `reg_kriging`, `reg_loess`, `reg_multioutput`, `reg_distributional`, `reg_xgboost`, `reg_lightgbm`, `reg_catboost`, `reg_neural`.

**Option-level support and scientific coverage:** the 50 displayed option records explicitly say they are unsupported by MLBench and show native availability/default information separately. However, those records combine multiple names in several cases and do **not** enumerate every variant, solver, optimizer, numerical method, loss, kernel, link, initialization, schedule, stopping rule, or omitted native parameter. Runtime metadata covers exposed configuration but does not close omitted-option documentation. Therefore broad supervised option coverage remains **PARTIAL**, and the 65 URLs are not treated as proof of technical correctness.

**Exact unfinished runtime option scope — classification IDs:** `adaboost_clf`, `bagging_clf`, `bernoulli_nb`, `categorical_id3`, `categorical_naive_bayes`, `categorical_nb`, `complement_nb`, `decision_tree_clf`, `dummy_clf`, `extra_tree_clf`, `extra_trees_clf`, `gaussian_process_clf`, `gradient_boosting_clf`, `hist_gradient_boosting_clf`, `knn`, `lda`, `linear_svc`, `logistic_regression`, `mlp_clf`, `multinomial_nb`, `naive_bayes`, `nearest_centroid`, `nu_svc`, `perceptron`, `qda`, `radius_neighbors_clf`, `random_forest_clf`, `ridge_classifier`, `ridge_classifier_cv`, `sgd_clf`, `stacking_clf`, `svm`, `voting_clf`.

**Exact unfinished runtime option scope — regression IDs:** `adaboost_reg`, `ard_regression`, `bagging_reg`, `bayesian_ridge`, `decision_tree_reg`, `dummy_reg`, `elastic_net`, `extra_tree_reg`, `extra_trees_reg`, `gamma_reg`, `gaussian_process_reg`, `gradient_boosting_reg`, `hist_gradient_boosting_reg`, `huber_reg`, `isotonic_reg`, `knn_reg`, `lasso`, `linear_regression`, `linear_svr`, `mlp_reg`, `nu_svr`, `orthogonal_matching_pursuit`, `orthogonal_matching_pursuit_cv`, `pls_regression`, `poisson_reg`, `polynomial_reg`, `quantile_reg`, `radius_neighbors_reg`, `random_forest_reg`, `ransac_reg`, `ridge_regression`, `sgd_reg`, `stacking_reg`, `svr`, `theil_sen_reg`, `tweedie_reg`, `voting_reg`.

For each runtime ID, the outstanding items are native options that are not presently described individually in the Knowledge Center; the live schema keys are available from discovery, but this pass did not enumerate and verify every omitted constructor option. For educational-only methods, the unfinished option scope maps to all 50 article IDs listed above. Expand those option inventories with purpose, compatibility, native/library version availability, native and MLBench defaults where applicable, cost, and individual MLBench support state. Additional algorithm-family articles may also be needed beyond these 50 to make the inventory comprehensive; no exhaustive global algorithm count is asserted. The 50 current compound option records are present in `static/js/supervised-encyclopedia.mjs`; they are not a checklist of all unfinished option IDs.

Focused verification: `node --test tests/knowledge-center.test.mjs` — **29 passed, 0 failed, 0 skipped** (1.295 s). `node --check` passed for the changed JS modules and focused test. A direct trailing-whitespace scan passed for the seven Phase 16.6-A files; Git currently sees these files as untracked, so `git diff --check` does not include their contents. Browser visual acceptance and external reference-by-reference verification were not performed.

### Historical checkpoints

## Phase 16.5-E/F — Anomaly and semi-supervised scientific documentation (historical checkpoint; superseded by Phase 16.6-A above)

Live discovery confirms **110 registered / 109 selectable / one hidden alias / zero diagnostics** with scikit-learn **1.10.0**. Seven new algorithm-specific articles plus the revised LOF article close independent executable article coverage to **109/109**. Anomaly Detection is **5/5**: `isolation_forest`, `elliptic_envelope`, `local_outlier_factor`, `one_class_svm`, `sgd_one_class_svm`. Semi-Supervised Learning is **3/3**: `label_propagation`, `label_spreading`, `self_training`. LOF documentation distinguishes native novelty mode from MLBench's current transductive anomaly-scoring path. Label Propagation and Label Spreading documentation distinguishes fitted-graph transduction from the installed estimators' inductive `predict` calls on MLBench's held-out partition.

| E/F measure | Actual coverage | Evidence and limit |
|---|---:|---|
| Independent articles / unique mappings | 8/8; 109/109 overall | Each runtime ID maps to its own article; no family fallback is counted. |
| Scientific formulations, symbols, examples, fit/score and evaluation guidance | 8/8 | Article fields are checked for all eight; anomaly score conventions and semi-supervised label provenance are explicit. |
| Native constructor defaults | 8/8 verified | Live discovery reports verified native-default records; effective MLBench values remain separate in the runtime parameter panel. |
| Runtime parameter schemas / listed values | 52 schemas / 40 option values | Every enumerated option retains its registry-derived status; this is not an inventory of omitted native capabilities. |
| New educational-only alternatives | 12 algorithms | Anomaly: COPOD, ECOD, ABOD, CBLOF, LODA, Deep SVDD. Semi-supervised: Tri-Training, FixMatch, MixMatch, ReMixMatch, Mean Teacher, and VAT. None has a selectable registry ID. |

Scientific content distinguishes Isolation Forest expected path length and score orientation; Elliptic Envelope's MCD and robust Mahalanobis distance; LOF's local-density ratio and novelty/outlier modes; One-Class SVM's ν-boundary, kernels and score sign; SGDOneClassSVM's linear primal/SGD schedule and external kernel-approximation requirement; hard-clamped Label Propagation versus normalized soft-clamped Label Spreading; and Self-Training's confidence/top-k pseudo-label selection and wrapper refits. The installed Label Propagation and Label Spreading implementations expose `predict`/`predict_proba`; MLBench uses these for held-out rows after training-partition fit, while `transduction_` remains a separate fitted-graph result. It explains ROC-AUC/PR-AUC and threshold metrics only when reference labels exist, and never treats pseudo-labels as verified labels.

**Exact remaining E/F option gaps (article scope is complete; option-level closure is not):**

- IsolationForest native `n_jobs`, `verbose`, and `warm_start` are not user-configurable; MLBench uses a fixed worker-bound execution path. Its reproducibility override is effective `random_state=42` versus native `None`.
- EllipticEnvelope native `random_state` is not exposed (native default remains `None`).
- LOF native `metric_params` and `n_jobs` are not configurable. Native `novelty=True` supports a fit-then-new-row workflow, but MLBench's current anomaly executor calls `fit_predict` on the submitted matrix; separate unseen-row inference is not claimed and novelty mode is not a compatible benchmark path.
- OneClassSVM's native `gamma` override is not exposed (native default `scale` is preserved); `verbose` is also omitted. The gamma restriction is independently listed as an educational unsupported option.
- SGDOneClassSVM native `random_state` and `verbose` controls are not exposed. Nonlinear kernel approximation is not composed into this estimator by MLBench.
- LabelPropagation and LabelSpreading native `n_jobs` is omitted; arbitrary callable kernels remain unsupported by the safe JSON contract.
- SelfTrainingClassifier's arbitrary native `estimator` object and `verbose` are not exposed; MLBench uses its validated declarative base-estimator composition rather than deserializing Python objects.
- Dynamic registry panels cover exposed values/defaults, but each omitted/restricted item above does not yet have a complete standalone option record with formal definition, compatibility, individual cost and its own support-status matrix entry.

Focused verification: `node --test tests/knowledge-center.test.mjs` — **28 passed, 0 failed, 0 skipped** (1.355 s). Tests cover the 109/109 independent mappings, the 5/5 and 3/3 category articles, live schema/default provenance, score-orientation, inductive held-out prediction versus transduction, leakage safeguards, educational-only status, and preservation of previous phases. JavaScript syntax checks passed for changed modules/test; `git diff --check` exited 0 with existing LF/CRLF notices. Node emitted the existing parent package module-type warning. No full suites or browser checks were run.

## Phase 16.5-D — Dimensionality-reduction scientific documentation (historical checkpoint; superseded by E/F)

Live discovery confirms **110 registered / 109 selectable / one hidden alias / zero diagnostics** and **14 dimensionality-reduction estimators** under scikit-learn **1.10.0**. All 14 IDs now resolve to distinct articles; overall independent executable article coverage is **102/109**. The 12 newly mapped IDs are `pca`, `kernel_pca`, `incremental_pca`, `factor_analysis`, `dictionary_learning`, `minibatch_dictionary_learning`, `tsne`, `isomap`, `locally_linear_embedding`, `truncated_svd`, `gaussian_random_projection`, and `sparse_random_projection`. The two prior independent articles, FastICA and NMF, were reviewed and expanded with estimator-specific science and usage.

| Dimensionality-reduction measure | Actual coverage | Evidence and limit |
|---|---:|---|
| Independent algorithm articles | 14/14 | Each of the 14 runtime IDs maps to a unique scientific topic; generic PCA/manifold/SVD family topics remain introductions, not article substitutes. |
| Mathematical formulations and symbols | 14/14 | Each article has its own formula/model, symbol definitions, worked example, fit/transform contract, assumptions, advantages, limitations, complexity, preprocessing and interpretation. |
| Native constructor defaults | 14/14 | Live discovery reports `native_defaults_status=verified` for every estimator; values and effective MLBench parameters remain rendered from registry metadata. |
| Runtime parameter schemas / listed option values | 114 schemas / 116 listed values | Each schema option retains its individual runtime status. This is the exposed MLBench surface, not a full inventory of all native library capabilities. |
| Educational alternatives | 7 new entries | PaCMAP, TriMap, classical MDS, nonmetric MDS, Neighborhood Components Analysis, and VAE are educational-only; UMAP remains educational-only. They do not create executable IDs. Existing KernelPCA callable-kernel restriction remains separate. |
| Option-level native/API gap | Not exhaustive | Some meaningful native methods and combinations absent from MLBench still need individual compatibility, default, cost, support-status and direct-reference records. Listed Configure choices and article explanations do not certify every omitted native option. |

Scientific distinctions documented include centered PCA versus uncentered TruncatedSVD; exact/iterative/randomized decompositions; KernelPCA's centered Gram matrix; IncrementalPCA's batch updates and full-load MLBench limitation; Factor Analysis latent covariance; batch and mini-batch sparse dictionary learning; t-SNE's local-probability KL objective; Isomap geodesics; LLE reconstruction weights; Gaussian/sparse JL projections; FastICA independence contrasts; and NMF nonnegative divergence, solver and initialization compatibility. Linear component variance, reconstruction, neighborhood preservation and distance distortion are not conflated. t-SNE layout separation is explicitly not treated as clustering evidence.

The remaining **7/109** executable article gaps are `label_propagation`, `label_spreading`, `self_training`, `isolation_forest`, `elliptic_envelope`, `one_class_svm`, and `sgd_one_class_svm`.

Focused verification: `node --test tests/knowledge-center.test.mjs` — **26 passed, 0 failed, 0 skipped** (1.284 s). The new tests verify 14 distinct routes/articles, mathematical and usage fields, live schemas/default provenance, educational-only alternatives, and preserved classification/regression/clustering coverage. The test file also refreshes live Flask discovery. JavaScript syntax checks passed for the two changed modules and test; `git diff --check` exited 0 with existing LF/CRLF notices. Node emitted the existing parent package module-type warning. No estimator, runtime parameter, dependency, endpoint, or training behavior was modified; browser and full suites were not run.

## Phase 16.5-C — Clustering scientific documentation (historical checkpoint)

Live baseline: **110 registered / 109 selectable / one hidden alias / zero discovery diagnostics**. All **13 clustering algorithms** now route to unique scientific articles via `clusteringArticleTopics`, raising independent article coverage to **90/109** (classification 33, regression 37, clustering 13, plus 7 previously independent algorithms).

The completed clustering IDs are `kmeans`, `minibatch_kmeans`, `bisecting_kmeans`, `dbscan`, `hdbscan`, `optics`, `mean_shift`, `agglomerative`, `birch`, `gaussian_mixture`, `bayesian_gaussian_mixture`, `spectral_clustering`, and `affinity_propagation`.

| Clustering measure | Actual coverage | Evidence and limit |
|---|---:|---|
| Independent scientific articles | 13/13 | Each registry ID resolves to a unique algorithm article; taxonomy includes partition/centroid, divisive/hierarchical, density, probabilistic, graph/spectral, and message-passing families. |
| Formulae, objectives and symbol definitions | 13/13 | Appropriate objective or non-objective distinction is included (for example, density reachability and message passing do not minimize K-Means inertia). Presence is tested, not every derivation formally proved. |
| Worked examples and usage | 13/13 | Each article has a small worked example and training/assignment/evaluation workflow; per-estimator capability limits are stated. |
| Runtime schemas / listed option values | 79 schemas / 84 listed values | Native defaults are verified for **13/13**; Configure's MLBench values and status derive from live discovery. |
| Educational alternatives | 3 algorithms / 3 options | K-Medoids, Fuzzy C-Means, and Louvain remain educational-only. HDBSCAN new-row prediction and callable DBSCAN metric remain unsupported options; Spectral Clustering's AMG solver is **unavailable in this environment** because `pyamg` is not installed. All six remain outside the executable registry. |
| Option-level native/API gap | Not exhaustive | Every meaningful omitted native option has not been exhaustively catalogued with purpose, compatibility, default, cost, support state and reference. Runtime-listed options are not a full inventory of library capabilities. |

The remaining **19/109** independent-article gaps are `label_propagation`, `label_spreading`, `self_training`, `pca`, `kernel_pca`, `incremental_pca`, `factor_analysis`, `dictionary_learning`, `minibatch_dictionary_learning`, `tsne`, `isomap`, `locally_linear_embedding`, `truncated_svd`, `gaussian_random_projection`, `sparse_random_projection`, `isolation_forest`, `elliptic_envelope`, `one_class_svm`, and `sgd_one_class_svm`.

Focused verification: `node --test tests/knowledge-center.test.mjs` — **25 passed, 0 failed, 0 skipped** (1.307 s). Coverage checks preserve 33 classification and 37 regression articles and validate all 13 clustering routes against live schemas/defaults. `node --check` passed for the changed modules/test and `git diff --check` exited 0 (existing LF/CRLF notices). Node emitted the existing package module-type warning. Browser verification and full suites were not run. Phase 16.5-C is **Partial** due the explicit native option inventory gap.

## Phase 16.5-A — Classification scientific documentation (checkpoint, superseded by 16.5-B)

Live baseline: **110 registered / 109 selectable / one hidden alias / zero discovery diagnostics**. Learning-paradigm classification contains **33 selectable IDs**. All 33 have a distinct algorithm-specific article selected by `classificationArticleTopics`; the existing family assignment remains separately in `algorithmTopics` so shared family introductions do not masquerade as articles. The 33 article IDs are:

`naive_bayes`, `multinomial_nb`, `bernoulli_nb`, `complement_nb`, `categorical_nb`, `categorical_naive_bayes`, `categorical_id3`, `sgd_clf`, `decision_tree_clf`, `dummy_clf`, `knn`, `logistic_regression`, `lda`, `qda`, `linear_svc`, `nu_svc`, `svm`, `perceptron`, `ridge_classifier`, `ridge_classifier_cv`, `gaussian_process_clf`, `mlp_clf`, `random_forest_clf`, `extra_tree_clf`, `extra_trees_clf`, `bagging_clf`, `adaboost_clf`, `gradient_boosting_clf`, `hist_gradient_boosting_clf`, `voting_clf`, `stacking_clf`, `radius_neighbors_clf`, `nearest_centroid`.

| Classification measure | Actual coverage | Evidence and limit |
|---|---:|---|
| Independent scientific articles | 33/33 | Dedicated article keys, not family fallback. Combined with the eight pre-existing independent non-classification articles, overall coverage is **41/109**. |
| Algorithm-specific formulation and symbol definitions | 33/33 | Each article includes a formulation plus a separate algorithm-specific symbol glossary. Presence is tested; mathematical proofs and every edge case were not independently re-derived. |
| Worked examples | 33/33 | Each has a small deterministic numeric or process example; they are explanatory and are not benchmark claims. Presence/size is tested, not every arithmetic step independently machine-checked. |
| Algorithm-specific usage guides | 33/33 | Each has training, prediction, and evaluation instructions plus data/preprocessing recommendations and a worked example. The UI also renders the exact family path and live registry schema. |
| Runtime implementation metadata | 33/33 | Live discovery has exact implementation provenance for all. Native constructor defaults are marked verified for 31; two custom implementations correctly have no native constructor default. |
| Runtime parameter schemas / listed values | 270 schemas / 209 listed values | Values/defaults and listed option records come from discovery; all 209 are accepted by the current MLBench schema and are individually represented as supported by the schema UI. Discovery emits 0 restricted/unsupported/deprecated/not-applicable option arrays for classifiers, so absence from those lists does not establish native unavailability. |
| Educational unsupported/deprecated classifier options | 6 records | Callable SVC kernel, deprecated LogisticRegression `liblinear`, deprecated SVC probability calibration, custom covariance-estimator objects, callable neighbor metric, composite/callable Gaussian Process kernel. They remain educational and non-executable. |
| Native options omitted from executable schema | Not exhaustive | A complete per-option native API inventory with individual compatibility, native default, computational cost and official reference remains outstanding; no absent schema option is inferred unsupported. |

The remaining **68/109** IDs without independent articles are non-classification algorithms: `decision_tree_reg`, `dummy_reg`, `knn_reg`, `radius_neighbors_reg`, `gaussian_process_reg`, `linear_regression`, `bayesian_ridge`, `pls_regression`, `ard_regression`, `isotonic_reg`, `orthogonal_matching_pursuit`, `orthogonal_matching_pursuit_cv`, `ridge_regression`, `lasso`, `elastic_net`, `huber_reg`, `sgd_reg`, `linear_svr`, `nu_svr`, `svr`, `ransac_reg`, `theil_sen_reg`, `quantile_reg`, `gamma_reg`, `poisson_reg`, `tweedie_reg`, `mlp_reg`, `random_forest_reg`, `extra_tree_reg`, `extra_trees_reg`, `bagging_reg`, `adaboost_reg`, `gradient_boosting_reg`, `hist_gradient_boosting_reg`, `voting_reg`, `stacking_reg`, `label_propagation`, `label_spreading`, `self_training`, `kmeans`, `minibatch_kmeans`, `bisecting_kmeans`, `dbscan`, `hdbscan`, `optics`, `mean_shift`, `agglomerative`, `birch`, `gaussian_mixture`, `bayesian_gaussian_mixture`, `spectral_clustering`, `affinity_propagation`, `pca`, `kernel_pca`, `incremental_pca`, `factor_analysis`, `dictionary_learning`, `minibatch_dictionary_learning`, `tsne`, `isomap`, `locally_linear_embedding`, `truncated_svd`, `gaussian_random_projection`, `sparse_random_projection`, `isolation_forest`, `elliptic_envelope`, `one_class_svm`, `sgd_one_class_svm`.

Focused verification command at the Phase 16.5-A checkpoint: `node --test tests/knowledge-center.test.mjs` — **23 passed, 0 failed, 0 skipped** (1.318 s). The suite checked all 33 mappings, scientific fields, worked examples, symbol definitions, references, runtime schema/default presence and per-value status conversion. Phase 16.5-B below supersedes its 41/109 overall count. Its broader native option inventory gap is still open.

## Phase 16.5-B — Regression scientific documentation (checkpoint, superseded by 16.5-C)

Live baseline remains **110 registered / 109 selectable / one hidden alias / zero discovery diagnostics**. Regression has **37 selectable IDs**, now all routed to independent articles via `regressionArticleTopics`. Combined with 33 independent classification articles and 7 previously independent articles from other categories, overall independent article coverage is **77/109**.

The 37 regression IDs are: `linear_regression`, `decision_tree_reg`, `dummy_reg`, `knn_reg`, `radius_neighbors_reg`, `ridge_regression`, `lasso`, `elastic_net`, `bayesian_ridge`, `ard_regression`, `pls_regression`, `isotonic_reg`, `orthogonal_matching_pursuit`, `orthogonal_matching_pursuit_cv`, `huber_reg`, `sgd_reg`, `linear_svr`, `nu_svr`, `svr`, `ransac_reg`, `theil_sen_reg`, `quantile_reg`, `gamma_reg`, `poisson_reg`, `tweedie_reg`, `polynomial_reg`, `gaussian_process_reg`, `mlp_reg`, `random_forest_reg`, `extra_tree_reg`, `extra_trees_reg`, `bagging_reg`, `adaboost_reg`, `gradient_boosting_reg`, `hist_gradient_boosting_reg`, `voting_reg`, `stacking_reg`.

| Regression measure | Actual coverage | Evidence and limit |
|---|---:|---|
| Independent scientific articles | 37/37 | Dedicated algorithm article keys; no family fallback is counted. Polynomial Regression retains its composite `PolynomialFeatures → LinearRegression` article. |
| Formulations and symbol definitions | 37/37 | Each article has an objective/model formula and symbol explanation; this does not claim independent proof verification of every mathematical statement. |
| Small worked examples | 37/37 | Deterministic numeric/process examples; no benchmark outcomes are represented as examples. |
| Algorithm-specific usage guides | 37/37 | Per-article training, prediction and evaluation steps, data/target requirements, preprocessing advice and interpretation guidance. |
| Runtime parameter schemas / listed values | 301 schemas / 169 listed values | Values, effective defaults, conditions and listed-value support statuses are rendered from live discovery. The installed schema reports all listed values as accepted; it emits no regression restricted/unsupported/deprecated option arrays. |
| Native constructor defaults | 36/37 verified | The remaining record is `polynomial_reg`, a two-component adapter with separate component defaults, not one native estimator signature. |
| Explicit unsupported regression options | 1 educational record | RANSAC custom callable loss is documented as unsupported by the JSON-safe MLBench parameter contract; it remains non-executable. |
| Native options absent from MLBench | Not exhaustive | The all-option matrix (including purpose, native default, compatibility, cost, support status and official reference for every omitted option) remains incomplete. Absence from a schema is not treated as unsupported. |

The remaining **32/109** independent-article gaps are: `label_propagation`, `label_spreading`, `self_training`, `kmeans`, `minibatch_kmeans`, `bisecting_kmeans`, `dbscan`, `hdbscan`, `optics`, `mean_shift`, `agglomerative`, `birch`, `gaussian_mixture`, `bayesian_gaussian_mixture`, `spectral_clustering`, `affinity_propagation`, `pca`, `kernel_pca`, `incremental_pca`, `factor_analysis`, `dictionary_learning`, `minibatch_dictionary_learning`, `tsne`, `isomap`, `locally_linear_embedding`, `truncated_svd`, `gaussian_random_projection`, `sparse_random_projection`, `isolation_forest`, `elliptic_envelope`, `one_class_svm`, `sgd_one_class_svm`.

Focused command `node --test tests/knowledge-center.test.mjs` passed **24/24** (0 failed, 0 skipped; 1.461 s). It verifies exact regression IDs and unique article resolution, formulas/symbols/examples/references, all 37 live constructor provenance and effective schema records, 301 schemas / 169 declared options, 36 verified native-default records plus the composite exception, individual status conversion, RANSAC callable-loss status, and preservation of all 33 classification articles. `node --check` passed for both changed JavaScript modules and the test file. `git diff --check` exited 0; Git printed existing LF/CRLF working-copy notices. No full suite or browser investigation was run. Formula checks are structured content/presence checks rather than a formal proof audit. Phase 16.5-B remains **Partial** because exhaustive option-level scientific details for native options omitted from MLBench are not complete.

## Phase 16.3 resources and Mandatory Addendum — measured current coverage

| Requirement | Measured coverage | Exact remaining gap |
|---|---:|---|
| Runtime inventory | 110 registered / 109 selectable / 1 hidden alias / 0 diagnostics | None in this runtime count. It is separate from educational counts. |
| Dedicated resource routes/separation | 5 canonical pages: libraries, mathematics, demonstrations, datasets, advanced methods | Complete at source/DOM structure level: full library cards, tutorials, learning paths/comparison tables, generic guides, demo controls, SVG gallery, and external-reference cards were removed from main Knowledge Center and replaced with compact links. Legacy section anchors remain; prior family/topic anchors route to their dedicated page. Browser navigation/rendering remains unverified. |
| Existing canonical encyclopedia | 19 sections / 45 families / 323 topics | Records provide a curated educational catalogue; this is not a claim of complete per-option coverage for every algorithm. |
| Runtime option statuses | 830 parameter schemas; 174 have discrete option lists; 618 listed values | Current discovery emits 618 supported listed values and no restricted/unsupported/deprecated/not-applicable option arrays. A native value absent from MLBench discovery is not automatically documented with an individual status. |
| Educational family-local entries | 42 entries: classification 16, regression 2, clustering 5, dimensionality reduction 2, anomaly detection 3, semi-supervised 3, self-supervised 4, reinforcement 7 | Individual article status exists, but variants and options within those entries do not all have separate records. |
| Explicit educational option entries | 15: 13 unsupported by the MLBench configuration contract and 2 deprecated | Names and families are listed below. Other native/established options have not been exhaustively inventoried, so these 15 are known entries, not a complete option-gap list. |
| Mathematical methods added for this correction | 15 distinct educational-only entries with definition, variants, objective, cost, status and references | Full derivations, worked examples, convergence proofs/conditions, and library/version comparisons for every method are not all present. Current SciPy links are source references, not proof that each method is used by an MLBench estimator. |
| Interactive demonstrations | 19 deterministic browser-local definitions and implementations | Coverage is representative, not one demonstration for every listed solver, optimizer, criterion, estimator variant, or option. Some examples are deliberately conceptual and label that limitation. |
| Dataset tutorials | 17 recipes using repository files across all eight categories | The pages do not run tests/uploads automatically and do not provide fabricated expected results. Some tutorials share broad category-level guidance rather than a verified per-estimator recipe for every runtime ID. |
| Library directory | 63 records | Existing per-record verification limitations remain: external version, license, maintenance, and direct API references are not all independently rechecked. |
| Browser interaction | Not verified | Browser host/native pipe unavailable in the existing environment; DOM source tests do not establish visual, focus, responsive, or theme acceptance. |

Known option-level educational records (all non-executable):

- **Classification:** Callable SVC kernel (unsupported); LogisticRegression `liblinear` solver (deprecated); SVC probability calibration (deprecated); custom covariance-estimator objects (unsupported); callable neighbor metric (unsupported); composite/callable Gaussian Process kernel (unsupported).
- **Regression:** RANSAC custom callable loss (unsupported).
- **Clustering:** HDBSCAN prediction for new observations (unsupported); callable DBSCAN distance (unsupported).
- **Dimensionality Reduction:** KernelPCA callable kernel (unsupported).
- **Anomaly Detection:** LOF novelty prediction (unsupported); One-Class SVM `gamma` control (unsupported in the current MLBench schema; present in sklearn 1.10.0).
- **Semi-Supervised:** Label Propagation custom callable kernel (unsupported).
- **Reinforcement:** Softmax/Boltzmann and UCB action selection (unsupported by the current Q-Learning configuration).

These exact records are discoverable in `static/js/knowledge-content.mjs`. Beyond them, the precise unresolved option identifiers are not currently represented in authoritative educational metadata: native signatures provide parameter names/defaults, while MLBench schemas list accepted values only. A full option matrix must compare each implementation ID + parameter name against the installed API/reference and established variants; inventing a list from absent schema values would falsely label unknown values as unsupported.

### Historical Phase 16.2 independent-article baseline (superseded above)

Live discovery and current mappings reproduce the requested baseline: **109 selectable IDs**; **16 IDs with unique topic keys**; **93 IDs sharing family-level topic keys** across **25 shared keys**; **102/103 native implementations with verified constructor signatures** (the remaining estimator is the composite `polynomial_reg` adapter); **63 library entries**, of which **62 have an API-reference URL**. The 16 unique topic records all contain the existing 18 fields (title, beginner and advanced explanation, math, objective, workflow, assumptions, tradeoffs, suitability, scaling, missing/categorical guidance, complexity, mistakes, example, and references). This confirms field presence and distinct key assignment, not complete individual verification of every scientific claim, variant, option, or usage step.

Polynomial Regression's article now documents a composite `Pipeline(PolynomialFeatures → LinearRegression)` rather than claiming one native estimator signature. Against installed scikit-learn 1.10.0, it records native `PolynomialFeatures(degree=2, include_bias=True, interaction_only=False, order='C')` and the MLBench `include_bias=False` override; relevant `LinearRegression` defaults are `fit_intercept=True`, `positive=False`. The duplicated bias term is omitted because the downstream intercept already represents it. No estimator behavior changed.

The following 93-ID family-topic mapping was the pre-Phase-16.5-A snapshot. Classification entries were subsequently given a separate article-selection map; this table is retained only as the historical shared-family assignment:

| Shared topic key | IDs still lacking independent articles |
|---|---|
| `tree_cart` | `decision_tree_clf`, `decision_tree_reg` |
| `dummy` | `dummy_clf`, `dummy_reg` |
| `neighbors` | `knn`, `knn_reg`, `nearest_centroid`, `radius_neighbors_clf`, `radius_neighbors_reg` |
| `linear_classification` | `logistic_regression`, `lda`, `qda`, `linear_svc`, `nu_svc`, `svm`, `perceptron`, `ridge_classifier`, `ridge_classifier_cv` |
| `gaussian_process` | `gaussian_process_clf`, `gaussian_process_reg` |
| `linear_regression` | `linear_regression`, `bayesian_ridge`, `pls_regression`, `ard_regression`, `isotonic_reg`, `orthogonal_matching_pursuit`, `orthogonal_matching_pursuit_cv` |
| `regularized_regression` | `ridge_regression`, `lasso`, `elastic_net` |
| `robust_regression` | `huber_reg`, `sgd_reg`, `linear_svr`, `nu_svr`, `svr`, `ransac_reg`, `theil_sen_reg`, `quantile_reg`, `gamma_reg`, `poisson_reg`, `tweedie_reg` |
| `neural` | `mlp_clf`, `mlp_reg` |
| `forest` | `random_forest_clf`, `random_forest_reg`, `extra_tree_clf`, `extra_tree_reg`, `extra_trees_clf`, `extra_trees_reg` |
| `bagging` | `bagging_clf`, `bagging_reg` |
| `boosting` | `adaboost_clf`, `adaboost_reg`, `gradient_boosting_clf`, `gradient_boosting_reg`, `hist_gradient_boosting_clf`, `hist_gradient_boosting_reg` |
| `voting` | `voting_clf`, `voting_reg` |
| `stacking` | `stacking_clf`, `stacking_reg` |
| `semi` | `label_propagation`, `label_spreading`, `self_training` |
| `cluster_centroid` | `kmeans`, `minibatch_kmeans`, `bisecting_kmeans` |
| `cluster_density` | `dbscan`, `hdbscan`, `optics`, `mean_shift` |
| `cluster_hierarchical` | `agglomerative`, `birch` |
| `cluster_mixture` | `gaussian_mixture`, `bayesian_gaussian_mixture` |
| `cluster_spectral` | `spectral_clustering`, `affinity_propagation` |
| `reduce_pca` | `pca`, `kernel_pca`, `incremental_pca`, `factor_analysis`, `dictionary_learning`, `minibatch_dictionary_learning` |
| `reduce_tsne` | `tsne`, `isomap`, `locally_linear_embedding` |
| `reduce_svd` | `truncated_svd`, `gaussian_random_projection`, `sparse_random_projection` |
| `anomaly_isolation` | `isolation_forest`, `elliptic_envelope` |
| `anomaly_boundary` | `one_class_svm`, `sgd_one_class_svm` |

At that historical point, scientific acceptance was **16/109 independent articles**. Phase 16.5-A above supersedes the classification portion of the gap and records the current **41/109** overall independent articles and exact 68 remaining IDs.

### Requested closure measures at the historical Phase 16.2 snapshot (superseded above)

| Measure | Count | Interpretation |
|---|---:|---|
| Independent algorithm articles | 16 / 109 | Based on unique topic-key assignment, not generated card count. 93 IDs remain listed above. |
| Independent mathematical formulations | 16 / 109 | Each unique topic has a non-empty math field; the other IDs only inherit a family topic formulation. This does not mean those 16 derivations were all independently re-derived during this pass. |
| Algorithm variants | Not certified per article | Variant prose exists within topic text and runtime schemas, but no complete article-level variant inventory was measured. |
| Solvers and optimizers | Not certified per article | 830 runtime parameter schemas are discoverable, but these include ordinary hyperparameters and are not a solver/optimizer coverage count. |
| Configuration references | 109 / 109 cards show runtime schema values; 16 / 109 have unique topic-specific workflows | The generated cards expose Configure fields from discovery; the remaining usage guides are family-level and do not meet this closure request. |
| Option-level support statuses | 618 / 618 MLBench-declared option values have a status; 0 native-absent options comprehensively audited | Listed runtime options are treated as accepted by the MLBench schema. Unsupported native options not represented in schemas require separately researched records and are incomplete. |
| Verified practical usage guides | 16 / 109 have a unique topic workflow field; 0 / 109 independently browser-verified here | The 109 generated usage panels are not counted as 109 unique guides. |
| Official scientific references | 16 / 16 independent topic records now include at least one HTTPS reference | This is a link-presence result, not a fresh external verification of every citation. A few missing links (GaussianNB, custom categorical NB, ID3, custom SSL, Q-Learning and SARSA) were added in this correction. |
| Educational-only algorithm records | 25 algorithm-kind entries | Separately, the educational registry has 42 total entries (25 algorithm, 15 option, 1 legacy, 1 implementation-reference); these do not add executable IDs. |
| Library reference verification | 63 library entries; 62 API-reference links; 4 link updates/spot checks recorded in Phase 16.2 | Link presence is measured; directory-wide officialness, version, license, maintenance and API-link verification remains incomplete. |
| Page/module source size | 5 page shells: 2,029 / 2,078 / 2,038 / 1,927 / 2,026 bytes; shared renderer 10,960 bytes; canonical content module 112,544 bytes; demo module 14,752 bytes; encyclopedia module 114,572 bytes | File sizes are local source bytes. Actual transferred bytes, compression, browser cache behavior, parse/render latency, and visual layout were not measured. Dedicated pages dynamically import only their relevant content path; a browser Network trace was unavailable. |

Focused verification after separation: `node --test tests/knowledge-center.test.mjs tests/resources-pages.test.mjs` passed **27/27** (0 failed, 0 skipped; 1.272 s). It includes runtime discovery/count checks, page destinations, absence of duplicated full sections, legacy redirect source checks, educational option status/separation, no-fetch/training assertions, local fixture checks, explicit numerical-method status/reference checks, and finite outputs for all 19 demos. One existing Node `MODULE_TYPELESS_PACKAGE_JSON` warning appears in a Knowledge Center test; it is not a test failure. No full Python or JavaScript suite was rerun because this correction changed only educational UI modules, focused tests, and documentation.

### Addendum completeness decision

**Partial, not complete.** The support pill on a runtime option is sourced from that exact option's schema list; the UI does not infer a missing option's support status from its parent estimator. However, runtime schemas enumerate only MLBench-accepted values, not the entire native library API. Consequently this pass cannot truthfully claim a per-option status, scientific derivation, compatibility matrix, native default, cost, implementation list, and official direct reference for every supported and unsupported option across the full runtime and educational catalog. The remaining work is a measured content-data gap, not an executable feature gap.

## Phase 16.1 organization correction

The scientific encyclopedia retains **19 domains, 44 families, and 308 topics**. The structured runtime map still covers **109/109 selectable IDs**; the 93 registered ID baseline is historical and is superseded by the Phase 17 runtime inventory (110 registered / 109 selectable). The library directory now has **63 entries**: the previous 31 plus PaCMAP, TriMap, Darts, Prophet, StatsForecast, Hyperopt, Ray Tune, auto-sklearn, FLAML, AutoGluon, Captum, NLTK, spaCy, OpenCV, torchvision, PyTorch Geometric, DGL, Flower, TensorFlow Federated, lifelines, scikit-survival, Surprise, implicit, RecBole, DoWhy, EconML, H2O-3, MLflow, mlpack, RLlib, sktime, and hdbscan. It is positioned after the page's search/filter controls and grouped by library domain.

Executable article cards now render a category → family → algorithm/variant hierarchy, schema-derived parameter type/default/options/range/conditions, implementation provenance, resource guidance, references, and a practical MLBench workflow section. Educational encyclopedia entries link to the live registry card when supported; entries with no registry ID explicitly state that they are educational-only. The A–S encyclopedia module is dynamically imported when its section approaches the viewport or a user searches/navigates to it; the smaller library directory remains available at the top. This adds a local module load when the encyclopedia is requested but no backend endpoint or training call.

Exact limitations: shared family material is still reused across many runtime IDs instead of each having a separately researched chapter. Not every external library's API page, license file, release compatibility, or maintenance status has been independently verified. External versions and maintenance remain explicitly unverified where not measured. The new native constructor map is unavailable for the polynomial adapter and does not enumerate every native option value; per-estimator preprocessing/evaluation/inspection prose and external examples remain partly generic. Browser layout and focus behavior were not visually accepted.

## Phase 16.2 scientific/configuration closure — measured coverage

This correction does not redo taxonomy, layout, navigation, or directory expansion. Live discovery remains **110 registered / 109 selectable / one hidden compatibility alias / zero diagnostics**. Educational counts remain **19 domains, 44 encyclopedia families, 308 topics, and 63 libraries**.

| Requirement | Measured coverage | Exact remaining scope |
|---|---:|---|
| Selectable IDs in the structured topic map | 109 / 109 | None for ID mapping; map coverage does not mean independent article coverage. |
| Runtime IDs with a unique topic assignment (proxy only) | 16 / 109 | 93 IDs reuse family-level prose through 25 shared topic keys: `tree_cart`, `dummy`, `neighbors`, `linear_classification`, `gaussian_process`, `linear_regression`, `regularized_regression`, `robust_regression`, `neural`, `forest`, `bagging`, `boosting`, `voting`, `stacking`, `semi`, `cluster_centroid`, `cluster_density`, `cluster_hierarchical`, `cluster_mixture`, `cluster_spectral`, `reduce_pca`, `reduce_tsne`, `reduce_svd`, `anomaly_isolation`, and `anomaly_boundary`. Exact mapped IDs are members of these keys in `static/js/knowledge-content.mjs`. Unique topic assignment does not by itself certify every requested scientific field. |
| Independent educational-only science explanations | Not certified | The 308 records have structured names/content, but no reviewed per-entry scientific-completeness flag exists; no aggregate completion claim is made. |
| Native constructor defaults separately exposed | 102 / 103 native implementations have signature-derived defaults; one constructor signature is unavailable | `polynomial_reg` exposes adapter/pipeline provenance instead of a directly importable class path. Six custom implementations have no native estimator default. |
| Effective MLBench defaults visibly distinguished | 109 / 109 cards | 60 native estimator records have at least one raw value with a repr/type difference from the installed signature default. Some are harmless representation normalization, not behavioral overrides. Per-field display shows both where introspection succeeded. |
| Complete native option compatibility references | Partial | Discovery schemas remain authoritative for values accepted by MLBench. Native parameter names/defaults are shown; comprehensive native enum compatibility, option-specific cost, and rationale prose are not yet verified for all 109. |
| Per-estimator MLBench usage guides | 109 / 109 generated | Evaluation, preprocessing, inspection, and export details remain partly generated from shared task/family metadata instead of individually verified. |
| Library reference fields | 63 / 63 homepage, docs, source, and license fields; 62 / 63 API-reference links | Hyperopt has no separate API-reference URL recorded; its official documentation is linked. Only selected official references were checked in this correction. |
| Installed versions / maintenance | Five records identify installed package versions; maintenance is explicitly unassessed for 63 / 63 | External versions, licenses, and maintenance status were not independently checked for every library. |

Discovery now returns `native_constructor_defaults` and `native_defaults_status` as separate metadata for native scikit-learn implementations. It uses installed constructor signatures, imports no optional ML library, keeps MLBench `parameters` unchanged, serializes tuples as lists, tags native infinity as a JSON-safe special value, and omits arbitrary defaults. Installed scikit-learn 1.10.0 confirms examples such as DecisionTreeClassifier `max_depth`: native `null`, MLBench effective `0`; RandomForestClassifier `random_state`: native `null`, effective `42`. Other raw differences include harmless type/representation normalization; they are not all classified as behavior changes. These existing runtime settings are documented, not changed. `polynomial_reg` remains unverified because its adapter provenance is not a direct importable class signature.

On 2026-12-31, official reference spot checks added/verified API references for mlxtend (representative classifier API), River, pomegranate, and LIME. Hyperopt remains without a separate API-reference link instead of inventing one. The 63-entry directory remains educational metadata, not a claim of installation or MLBench support.

Focused verification for this correction: `node --test tests/knowledge-center.test.mjs` passed **19/19**; `\.venv\Scripts\python.exe -m unittest tests.test_four_paradigms.FourParadigmTests.test_native_constructor_defaults_are_json_safe_and_separate_from_mlbench_values tests.test_four_paradigms.FourParadigmTests.test_discovery_finds_builtin_and_validates_metadata -v` passed **2/2**. JavaScript `node --check` passed for the changed Knowledge Center modules/tests, Python `py_compile` passed for discovery/test modules, and `git diff --check` exited 0 (working-copy LF/CRLF notices only). No full suite was rerun because this correction adds discovery metadata and local Knowledge Center display only. Browser acceptance was not repeated; the previously observed browser-host/native-pipe unavailability remains.

## Runtime and educational counts

| Count | Measured value | Meaning |
|---|---:|---|
| Registered algorithm IDs | 110 | 109 selectable implementations plus hidden `decision_tree_id3` compatibility alias. |
| Selectable algorithm IDs | 109 | Executable choices from the current discovery response. |
| Runtime IDs documented by the structured algorithm topic map | 109 / 109 | `static/js/knowledge-content.mjs`; aliases and educational-only records are excluded. |
| Educational encyclopedia sections | 19 | Ordered A–S sections. |
| Educational families | 44 | Family records within the sections. |
| Educational topics | 308 | Preserved Phase 16 baseline; Phase 17 corrected support labels and consolidated runtime method references without adding encyclopedia topics. |
| Library references | 63 | Educational library index; this is not the count of installed or supported backends. |
| Structured topic kinds | 127 algorithm/estimator records, 37 methods, 17 concepts, 4 implementation records | Counts from `knowledge-encyclopedia.mjs`, based on each entry's declared `kind`. These kinds overlap semantically and must not be summed as unique scientific algorithms. |
| Educational unsupported algorithms | 25 | Non-executable educational alternatives after removing ten newly executable installed scikit-learn entries and adding the GAM example. |
| Phase 17 native estimators | 17 | All verified against installed scikit-learn 1.10.0; no new dependency. |

## Selectable coverage by learning category

| Category | Selectable and documented |
|---|---:|
| Classification | 33 / 33 |
| Regression | 37 / 37 |
| Clustering | 13 / 13 |
| Dimensionality Reduction | 14 / 14 |
| Anomaly Detection | 5 / 5 |
| Semi-Supervised Learning | 3 / 3 |
| Self-Supervised Learning | 2 / 2 |
| Reinforcement Learning | 2 / 2 |
| **Total** | **109 / 109** |

## Phase 17 metadata and support corrections

The Knowledge Center algorithm map now documents each new selectable ID and its current family. Existing educational records for PLS, ARD, Isotonic, Affinity Propagation, Factor Analysis, random projections, Isomap/LLE, Elliptic Envelope, and SGD One-Class SVM were removed from the “unsupported” educational list because they are executable now. Encyclopedia records were changed to cite the exact installed scikit-learn class/runtime ID; educational-only methods remain non-executable. Isotonic is explicitly restricted to one numeric feature after preprocessing. PassiveAggressiveClassifier remains unavailable because it is not exposed by the installed scikit-learn 1.10.0 package.

Native options and defaults come from runtime discovery metadata. Arbitrary callables, estimator instances, array-valued initializers, callbacks, and unbounded parallelism remain restricted by the existing safe configuration contract. Educational references do not count toward runtime coverage or registry IDs.

## Payload and source-verification limits

On-disk source sizes measured with PowerShell `Get-Item`: `knowledge-content.mjs` = 103,240 bytes, `knowledge-libraries.mjs` = 28,246 bytes, `knowledge-encyclopedia.mjs` = 103,582 bytes, and `knowledge-center-page.mjs` = 49,051 bytes. The initial content/page/library source total is 180,537 bytes, while the 103,582-byte A–S encyclopedia module is loaded dynamically near the section or on demand. The module sources total 235,068 bytes before transfer encoding; actual HTTP transfer size, compression/cache behavior, and browser render latency were not measured. These are source-byte counts, not measured network or performance improvements.

Phase 17's 17 newly executable scikit-learn constructors/options were checked against the installed package and exercised by focused API tests. The broader 308-topic scientific reference collection is carried forward from Phase 16; not every citation or external library in that encyclopedia was re-verified during Phase 17. Its entries remain curated rather than exhaustive.

## Phase 16.6-A.1 UI consolidation addendum

The Knowledge Center had two simultaneously rendered algorithm presentations: the A–S encyclopedia and a separate runtime/educational family list. They were fed by different sources, and the latter emitted the stale-looking 91/90/90/43/134 counter from its current session snapshot. Live core.discovery.discover(refresh=True) in this checkout returned **110 registered IDs, 109 selectable IDs, and 1 compatibility alias**. The existing API snapshot refresh policy remains unchanged.

The page now offers mutually exclusive Encyclopedia and Taxonomy Tree tabs, removes the redundant family section heading/intro/count, and keeps compact taxonomy rows. Existing article anchors and encyclopedia content remain in place. Focused
ode --test tests/knowledge-center.test.mjs passed **29/29**;
ode --check static/js/knowledge-center-page.mjs passed. Browser rendering was not verified in this environment. The tabs currently use the existing encyclopedia metadata and runtime/educational hierarchy renderers respectively; full canonical metadata unification, browser acceptance, and the original A.1 exhaustive scientific-option verification remain open and are not claimed complete.

## Phase 16.6-A.1 continuation — consolidation follow-up

Dynamic discovery was refreshed directly in-process with discover(refresh=True): **110 registered / 109 selectable / one compatibility alias**. The algorithm sections in knowledge-encyclopedia.mjs contain 188 records across the eight learning sections, but only 77 entries currently carry runtime IDs; the independent knowledge-content.mjs map routes all 109 runtime IDs. This confirms the metadata-unification gap. The current two-tab correction prevents simultaneous duplicate full views, but it does not yet provide a single normalized collection consumed by both renderers. No name-only identity merge was made because similarly named methods can represent different scientific implementations.

Browser verification is blocked by the environment: cua.getState() reported Browser access host is unavailable and Computer Use native pipe is unavailable. No screenshots were captured. The original option audit remains open for the exact supervised IDs listed above; references and current option records have not been re-audited claim-by-claim in this continuation. Existing focused suite remains **29/29** and syntax check passed; no additional tests were added in this continuation.

## Phase 16.6-A.2 — Canonical catalog and UI consolidation

Added static/js/knowledge-catalog.mjs as the normalization boundary. Runtime records are keyed only by authoritative registry ID; hidden aliases/unavailable/invalid records are excluded from selectable identities. Encyclopedia runtime links join only through explicit untime_id/untime_ids. Entries with no runtime IDs remain separate educational identities based on their explicit article ID or stable section/family slug; no name-similarity join is used in this layer. Encyclopedia and taxonomy counters now use the normalized collection. Taxonomy rows are expandable by paradigm/task and family, support expand/collapse all, auto-expand matching ancestors for search, and include educational-only entries in the family hierarchy. Educational entries use compact expandable rows. No discovery request, runtime endpoint, estimator, or dependency was added/changed.

Focused regression coverage now includes explicit identity separation, alias exclusion, ID mapping, unique identities, dynamic counts and live 109-ID coverage.
ode --test tests/knowledge-center.test.mjs: **31 passed, 0 failed**.
ode --check passed for knowledge-catalog.mjs, knowledge-center-page.mjs, and the test module. Browser verification remains pending because the browser host and Windows native pipe were unavailable in the previous attempt. The original scientific option expansion remains outside A.2 and Phase 16.6-B remains unstarted.

## Phase 16.6-A.3 — Content reconciliation and responsive article repair

Reconciliation evidence: the current source contains 109 stable runtime article mappings (lgorithmTopics/the Knowledge Center mapping test) and 50 supervised educational article IDs (supervisedEducationalArticles). The canonical catalog regression fixture asserts every one of the 109 selectable IDs occurs exactly once, excludes aliases, and asserts all 50 educational article IDs remain present as distinct educational identities. Existing eight-paradigm and A–S content tests continue to cover the broader educational corpus. No articles were intentionally removed in this change. Pre-consolidation Git blobs are unavailable for comparison: the relevant Knowledge Center files are untracked in this working tree and git log has no path history, so no historical before/after content diff can be claimed.

Responsive root cause: .supervised-option-table forced a 70rem minimum inside article content without a containing scroll rule; table cells used large minimum widths, while broad wrapping rules could split long scientific strings. The stylesheet now places wide option tables in a local bounded horizontal scroller, constrains article containers, sets ordinary word wrapping, and makes the article directory a single-column hierarchy. Narrow screens use stacked definition lists; all table columns remain available through local scrolling. Source-level CSS tests cover these rules. Actual browser rendering/screenshots remain unavailable (browser host and Windows native pipe unavailable).


ode --test tests/knowledge-center.test.mjs: **32 passed, 0 failed**.
ode --check passed for knowledge-catalog.mjs, knowledge-center-page.mjs, and knowledge-center.test.mjs. No scientific option claims were expanded or reverified in this phase. Remaining A.3 limitation: the encyclopedia's detailed section renderer still traverses the source sections to retain unique family narratives; the canonical catalog now supplies runtime identity/status/counts and the Taxonomy hierarchy, but the detailed article DOM is not yet fully generated from catalog records alone. Therefore shared-catalog rendering and visual acceptance remain partial.

## Phase 16.6-A.4 — Canonical renderer migration

`buildKnowledgeCatalog` now receives current discovery, all 19 A–S sections, all 62 `educationalEntries`, and the 109 runtime article map. It holds 109 runtime identities, 50 supervised article identities, A–S topic/algorithm records, and educational-entry records under stable source-qualified IDs; registry-backed educational cross-references attach by explicit `registry_id`. `catalogEncyclopediaSections` is the presentation adapter for the detailed Encyclopedia and derives all lettered sections and families from canonical records. Taxonomy derives from the same `canonicalCatalog`. Article detail lookup, scientific-family search, status, counts, and deep links resolve through canonical runtime identities. Existing family context, article options, implementations, and references remain on their source records. A–S currently has **364 source topics**, and the separate educational source has **62 records (43 algorithm records, 17 option records)**; source-level tests assert every entry is carried into the catalog and new educational records are reachable in the derived view. Runtime mapping remains **109/109**, supervised educational IDs **50/50**.

Removed the independent renderer traversal of `module.encyclopediaSections` for algorithm enumeration; the module is read only as canonical source input and for legacy destination metadata. Educational options render under a family-level “Scientific options” branch; registry parameter controls remain inside their executable algorithm article. Focused tests: `node --test tests/knowledge-center.test.mjs` **33/33**. Syntax checks passed for `knowledge-catalog.mjs`, `knowledge-center-page.mjs`, and the test. Historical Git versions remain unavailable because these source files are untracked; no historical recovery claim is made. Browser visual verification remains unavailable as previously recorded; no screenshots are claimed. No runtime behavior or API request path changed.

## Mandatory educational content recovery follow-up

The available-source reconciliation found four records in `unimplementedReferences` that had no renderer consumer. Added these stable canonical IDs and restored their reference links to the Encyclopedia:

- `legacy-reference:gradient-boosted-tree-libraries:xgboost-lightgbm-and-catboost`
- `legacy-reference:other-scikit-learn-estimators-not-integrated-into-mlbench:additional-scikit-learn-estimators`
- `legacy-reference:pytorch-and-tensorflow-keras:deep-neural-network-frameworks`
- `legacy-reference:ppo-sac-dqn-and-related-methods:advanced-reinforcement-learning`

Reconciliation of currently available sources: **109 runtime IDs**, **50 supervised educational article IDs**, **62 educational entries (43 algorithm records and 17 option records)**, **364 A–S records**, and **4 formerly unrendered legacy reference records**. Tests assert all records remain in the canonical catalog; the 43 unsupported educational algorithm records remain non-executable and present in taxonomy input; all 17 option records are retained; the four reference records resolve in the derived encyclopedia view with their source links. No content is marked missing among currently available modules. Historical Git recovery is unverifiable because the Knowledge Center source paths are untracked and have no available prior blobs. No browser claim is made.

`node --test tests/knowledge-center.test.mjs` passed **33/33** after adding the recovery assertions. Syntax checks passed for the catalog, renderer, and test module.

## Phase 16.6-A.5 — Verified supervised option mappings (PARTIAL)

Added 12 canonical shared option groups in `static/js/supervised-options.mjs`: Logistic Regression solvers; SVC kernels; classification and regression tree split criteria; CART split search; SGD loss functions; SGD/MLP learning-rate schedules; Naive Bayes additive smoothing; inverse `C` regularization; direct `alpha` regularization; Elastic-Net mixing; and RidgeCV alpha candidate grids. The installed `.venv` reports scikit-learn **1.10.0**. Constructor signatures were inspected for the mapped native estimators; every mapped parameter is asserted against both the live discovery schema and verified native constructor-default metadata.

Live discovery reconciliation: **27/70** outstanding supervised runtime IDs have explicit option-group mappings, yielding **107 parent/value relationships**: **92 supported by the current MLBench schemas and 15 unsupported there**. Native defaults and effective MLBench defaults are sourced separately per algorithm when available. Discrete values are filtered against each algorithm's live schema. Shared descriptions link to five unique official scikit-learn 1.10 documentation pages (linear models, SVM, trees, Naive Bayes, and neural networks). This is a bounded verified slice, not exhaustive option coverage.

**Exact remaining executable IDs without a shared option-group mapping (43):** `adaboost_clf`, `adaboost_reg`, `ard_regression`, `bagging_clf`, `bagging_reg`, `bayesian_ridge`, `categorical_id3`, `categorical_naive_bayes`, `dummy_clf`, `dummy_reg`, `gamma_reg`, `gaussian_process_clf`, `gaussian_process_reg`, `gradient_boosting_clf`, `gradient_boosting_reg`, `hist_gradient_boosting_clf`, `hist_gradient_boosting_reg`, `huber_reg`, `isotonic_reg`, `knn`, `knn_reg`, `lda`, `linear_regression`, `naive_bayes`, `nearest_centroid`, `nu_svr`, `orthogonal_matching_pursuit`, `orthogonal_matching_pursuit_cv`, `perceptron`, `pls_regression`, `poisson_reg`, `polynomial_reg`, `qda`, `quantile_reg`, `radius_neighbors_clf`, `radius_neighbors_reg`, `ransac_reg`, `stacking_clf`, `stacking_reg`, `theil_sen_reg`, `tweedie_reg`, `voting_clf`, `voting_reg`.

The **50** educational-only supervised article records retain their prior compound option material; their applicable options have not yet all been expanded into individual verified records. Existing educational content remains intact. New regression coverage tests exact mapping parents, live parameter-schema/native-constructor agreement, per-value support derivation, native/effective default separation, and unchanged 110/109 registry counts. `node --test tests/knowledge-center.test.mjs` passed **35/35**; syntax checks passed for the option catalog, canonical catalog, renderer, and test.

