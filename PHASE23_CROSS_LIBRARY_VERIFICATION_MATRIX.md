# Phase 23 — Cross-Library Benchmark Verification Matrix

Updated: 2027-01-02

## Status and registry baseline

Phase 23 is **COMPLETE FOR THE VERIFIED LOCAL SCOPE**. Live project `.venv` discovery reports **139 registered identities: 114 available selectable algorithms, one hidden compatibility alias, 24 implemented-but-unavailable optional algorithms, and zero diagnostics**. Seven Phase 22 RL algorithms are available in the base environment. The 24 absent optional backends cover the supervised, clustering, anomaly, and dimensionality integrations previously verified in isolated Windows compatibility environments (Phases 18–20); the current base environment has no optional third-party package installed.

Scope was limited to risk-based verification and one confirmed correction. No algorithm, dependency, evaluation capability, or resource budget was added. Prior Phase 18–22 matrices are the source for historical isolated-runtime evidence; their claims are reused without implying those environments were rerun in Phase 23.

## Comparison contract

| Comparison layer | Required identity / interpretation | Verified MLBench evidence |
|---|---|---|
| Experiment identity | Dataset content identity/fingerprint, target role, selected feature roles, and preprocessing settings | Results now include a top-level fingerprint with dimensions. The digest binds ordered schema/dtypes, index and column values; categorical domains/order are included. Supervised results keep external-test fingerprints separate. Self-supervised results keep pretraining and downstream fingerprints separate. No user row contents or column names are returned by the fingerprint. |
| Split identity | Evaluation method, split count, seed, repeat seeds, outer row membership, and inner search folds | Results retain `fold_distribution`, repeat seeds, and per-fold optimization provenance. Deterministic tests replay identical splits and distinguish different seeds. Group, chronological, predefined, external-test, and repeated methods have separate semantics. |
| Implementation identity | Stable registry ID, implementation/library/class, installed version, native defaults, and effective configured parameters | Discovery provenance and per-result algorithm configuration are separate from MLBench effective defaults. External implementation identities and parameters are retained in Phase18–20 evidence. |
| Metric identity | Definition, positive class/averaging, score source, units, undefined policy, population, and aggregation | Classification result records positive class, metric averaging, AUC method/aggregation, and undefined values as null. Regression distinguishes decimal sklearn MAPE from MLBench `mape` percentage points. Fold-pooled metrics and arithmetic valid-fold means are explicitly different. |

Algorithm-family comparisons use identical data roles, preprocessing, split definitions, seeds, scoring, and resource limits when the adapters support those contracts. They compare measured predictive or structural behavior, not numerical equality between different estimators. Implementation-equivalence checks are restricted to the same mathematical method, data, split, and compatible native semantics; even then, floating-point behavior, initialization, solver, tie handling, categorical handling, and version differences are recorded rather than forced to match.

`data_fingerprint` uses the labeled algorithm `mlbench-pandas-hash-v1+sha256`: SHA-256 over ordered frame schema metadata and per-column/index `pandas.util.hash_pandas_object` 64-bit hashes. It is version-scoped (the pandas version is part of the hashed metadata). Categorical domains/order are included even when a category is unused in current rows. The value is a content identity, not authentication or proof of origin; it enables matching datasets when results are compared and therefore should be treated as linkable metadata. The runners do not persist raw values in the fingerprint field. RL has no tabular dataset; environment ID/configuration/seed remain its identity.

## Category verification coverage

| Learning category | Representative methods and evidence | Independent checks / comparison boundary | Remaining runtime limit |
|---|---|---|---|
| Classification | sklearn native and custom estimators in `test_benchmark_accuracy_audit.py`, `test_evaluation_configuration.py`, and execution tests; XGBoost, LightGBM, CatBoost and InterpretML in the Phase18 isolated compatibility suite | Binary, reversed/numeric/string labels and multiclass class/probability alignment; predictions, confusion matrix, accuracy, weighted precision/recall/F1, balanced accuracy, ROC AUC, average precision and log loss; reference metrics recomputed from retained aligned scores. | Optional external packages are absent in the current core `.venv`; their recorded Windows CPython 3.14 isolated tests are prior Phase18 evidence. No fresh external runtime was run in Phase23. |
| Regression | sklearn native and custom representatives through the benchmark accuracy/evaluation suites; four external estimator families in Phase18 | MAE, MSE/RMSE, R², explained variance, MAPE units/zero targets, MSLE domain, finite predictions, one-sample undefined R², fold aggregation and population standard deviation checked against sklearn or direct formulas. | External native fit evidence is from the isolated Phase18 environment; current core run verifies their absence does not break discovery/startup. |
| Clustering | sklearn methods plus Fuzzy C-Means, HDBSCAN, CURE, ROCK and BANG in Phase19 | Source-row label alignment; reference-column exclusion; noise/single-cluster undefined metrics; permutation-invariant label semantics; fuzzy memberships sum to one and hard labels are argmax; Euclidean-only FCM objective; HDBSCAN `min_samples` convention is documented. Internal metrics are not treated as native objective values. | Five optional Phase19 packages are unavailable in core; isolated native tests were recorded in Phase19. No cross-algorithm identical labels/objective requirement. |
| Dimensionality reduction | PCA/incremental PCA/TruncatedSVD and existing nonlinear implementations; UMAP, openTSNE and PaCMAP in Phase20 | Output dimensions, finite values, row alignment, actual fit/transform behavior, inductive versus transductive support, no fabricated explained variance, bounded trustworthiness, deterministic seed behavior and native parameter no-adjustment guards. Raw coordinates are not compared for rotationally invariant embeddings. | Three external DR packages unavailable in core; native Windows CPython 3.14 integration evidence is recorded in Phase20. Linux runtime remains unverified. |
| Anomaly detection | sklearn baselines and eight PyOD methods in Phase20 | Higher-is-more-anomalous normalized scores, threshold/label relationship, row alignment, reference ROC AUC and AP recomputed independently, undefined single-class reference behavior, and all-normal/all-anomalous applicability. Scores are not probabilities. | Eight PyOD methods absent in current core; the isolated Phase20 suite records native score/threshold behavior. |
| Semi-supervised learning | LabelPropagation, LabelSpreading and SelfTrainingClassifier | Labeled/unlabeled split is retained, hidden evaluation labels do not enter fit, and metrics are computed against held-out labels. Covered by paradigm and Phase21-related tests. | Existing estimators only; no new semi-supervised backend or training engine. |
| Self-supervised learning | Custom linear reconstruction and linear contrastive learners | Target-column exclusion, feature-only representation fitting, representation dimension, pair construction and downstream evaluation separation are covered by `test_self_supervised.py` and four-paradigm tests. The margin contrastive learner is not described as temperature-based SCARF/SimCLR. | Two MLBench custom implementations only; no optional neural runtime claim. |
| Reinforcement learning | Q-learning, SARSA, Expected SARSA, Double Q-learning, first/every-visit Monte Carlo Control, n-step SARSA and Dyna-Q | Small deterministic update checks; terminal/truncation target difference; exploration distributions and greedy evaluation isolation; episode counts, reward/discounted return, step and planning accounting. See Phase22 fixture counts below. | Tabular GridWorld only. No general Gymnasium space adapter, deep RL runtime, continuous action environment, or arbitrary environment code. |

### Classification and regression metric invariants

- Estimator class order is mapped to the authoritative application label order before probability metrics. Binary ROC AUC/AP use the selected positive-class column; multiclass ROC AUC is weighted one-vs-rest. AUC can use a compatible decision function only when probabilities are absent. One-class/invalid score cases stay undefined rather than becoming zero.
- Hard-label metric averaging follows the configured `metric_average` and positive-label rule. Confusion matrices use the full authoritative class list so a test partition containing one class retains a square full-class matrix.
- `mape = mean(abs((y - yhat)/y)) × 100` over nonzero targets. It is percentage points, excludes zero targets, and reports that count. `mean_absolute_percentage_error` retains sklearn's ratio units. MSLE is emitted only when actuals and predictions are nonnegative.
- OOF predictions are aggregated at the declared sample level. Pooled OOF AUC and mean of valid fold AUC are intentionally distinct; population standard deviation uses `ddof=0`. Undefined metrics serialize as JSON null under the strict result schema.

## Validation and search isolation

| Contract | Evidence |
|---|---|
| Dataset identity | Phase23 provenance tests check stable same-content hashes, and different hashes after value, row-order, or categorical-domain changes. The supervised runner emits separate source and external-test identities; unsupervised, semi-supervised, and self-supervised runners emit their input identities. |
| Shared outer splits | `test_evaluation_configuration.py`: deterministic replay, stratified/class-balanced and imbalanced OOF coverage, group-disjoint folds, chronological order, predefined folds and isolated external test rows. |
| Four search strategies | The same file exercises `grid_search`, `random_search`, `successive_halving_grid`, and `successive_halving_random` inside outer folds; a direct sklearn reference is fitted on the same nested time-series splits. Candidate fit counts follow strategy-specific behavior, not an assumed equality. |
| Fold-local preprocessing | Existing pipeline tests confirm transformations and selection fit on training partitions; nested inner-search preprocessing is exercised with the estimator pipeline inside `GridSearchCV`/other search objects. Outer evaluation labels are kept out of preprocessing/search fit. |
| Group/time isolation | Group-aware inner folds and outer disjointness are asserted; TimeSeriesSplit preserves time order and never trains on later rows. External-test rows are evaluated without entering fit. |
| Final refit and model state | Phase18 verifies external final-model train → predict → export → delete; model-management/inspection suites verify current core ownership and retained-artifact behavior. Inspection reads fitted attributes; no refit is required. |

Native parameters and MLBench effective defaults are not conflated. Tests and registry metadata preserve the native class and version, verified constructor defaults/constraints where available, and MLBench overrides (for example CPU/thread bounds). Cross-library differences in tree criteria, learning rate, leaf/depth semantics, missing values, categorical treatment, class weights, objectives, priors/smoothing, convergence and seed handling are documented in the native parameter schemas and prior phase matrices; the defaults were not changed to manufacture numerical equivalence.

## Clustering, embeddings, and anomaly interpretation

- Clustering labels are row-aligned; permutations of cluster IDs are semantically equivalent. Noise is treated according to each estimator's label convention and internal metrics are undefined where only one valid cluster remains. Fuzzy memberships are weights, not calibrated probabilities; native FPC/objective values are only compared within their method and configured metric. External HDBSCAN `min_samples` includes the point itself, unlike sklearn HDBSCAN's convention.
- Embedding tests validate shape, finite coordinates, row identity and transform availability. PCA-family explained variance appears only for fitted estimators that actually expose it. openTSNE and PaCMAP retain the data/basis required for genuine transform. Trustworthiness is optional, bounded and a local-geometry diagnostic; embeddings from different seeds or methods are not compared coordinate-wise.
- Anomaly adapters normalize larger score to greater anomalousness and preserve each detector's native threshold/labels. A reference-label column is excluded from model features and only used for post-fit ROC AUC/AP. All-one-class reference metrics remain null; detector scores are never presented as probabilities.

## Semi/self-supervised and RL boundaries

Semi-supervised results distinguish labeled, unlabeled and held-out rows; the hidden evaluation target is not passed to estimator fit. Self-supervised methods receive feature data only and report representation artifacts before downstream evaluation. No new training engines or weak-label callbacks were introduced.

RL uses the Phase22 update definitions and exact small-MDP fixtures. The combined direct-run fixture covered seven agents with 3 training and 2 evaluation episodes per agent: **21 training episodes / 84 steps and 14 evaluation episodes / 56 steps**, all truncated by the 4-step cap in this specific fixture; Dyna-Q used 60 planning updates. Estimated work was **140 environment + 60 planning = 200 units**. A separate one-request Flask client test exercised Dyna-Q with 2 training + 1 evaluation episodes and asserted **21 estimated work units**. These fixture counts are not convergence or performance claims.

## Resource, HTTP, fit and artifact accounting

No limit or worker capacity was increased. Current shared preflight limits, estimator-specific work/memory proxies, optional backend thread caps, bounded embeddings/memberships, and Phase22's environment-plus-planning cap remain in force. Current core tests include rejection before fitting/import and guest/account resource-guard integration. Fingerprinting adds one O(rows × columns) content pass per source frame (and one more for an external/downstream frame), with O(rows) temporary hash storage per column; it adds no model fits or retained row data. No elapsed-time benchmark is claimed.

| Historical isolated API evidence reused from prior phase matrices | Native configurations/fits | HTTP requests |
|---|---:|---:|
| Phase18 optional final-model flow | 8 final training configurations (four classifier + four regressor); each also predicted, exported, and deleted | 34 test-client calls: two dataset uploads plus eight each for train, predict, download, and delete |
| Phase19 clustering | Five IDs plus a second independent Fuzzy C-Means configuration | 1 `/api/unsupervised` request; six native configurations |
| Phase20 anomaly | Eight detectors plus an independent ECOD configuration | 1 `/api/unsupervised` request; nine native configurations |
| Phase20 dimensionality reduction | Three backends plus an independent UMAP configuration | 1 `/api/unsupervised` request; four native configurations |
| Phase22 reinforcement | One Dyna-Q HTTP smoke configuration; separate seven-agent core-run fixture | 1 `/api/reinforcement` POST; one Dyna-Q HTTP configuration. Direct-run counts above are not HTTP requests. |

The Phase18 count is derived directly from the recorded test loop (8 train/predict/download/delete cycles and 2 previews), not from global network telemetry. These request counts are test-client calls, not production traffic. Inspection tests use retained models and do not initiate retraining. No exhaustive algorithm × dataset × parameter benchmark was started.

## Confirmed defect and correction

| Severity | Reproduction and root cause | Correction | Regression evidence |
|---|---|---|---|
| Moderate: repeated evaluation requests fail before fitting | Running `run_benchmark` with `repeated_random_split` or `repeated_kfold` and a categorical feature reached the preflight estimate at `benchmark.py` and raised `TypeError: estimated_preprocessing_work() takes from 3 to 8 positional arguments but 9 were given`. The repeated-run caller supplied categorical feature count twice. | Removed the duplicate final argument. No estimator, split, metric, or resource threshold changed. | `test_repeated_evaluation.py` asserts repeated runs return a nonnegative preprocessing-work estimate; 13/13 repeated evaluation and 62/62 evaluation-configuration tests pass. The failure occurred in preflight, before any model fit. |

One old feature-selector test also supplied the union of `k` and `percentile` settings to both selector types, and `step` to `select_from_model`. Those settings are intentionally method-specific and correctly rejected by the validator. The test now passes only each method's supported options; production validation was unchanged.

No additional confirmed mathematical or cross-library defect was found in the covered representative paths. Expected scientific differences (native class order, criteria/regularization, cluster numbering/objectives, embedding orientation, optional evaluation limits, and RL policy semantics) remain documented instead of normalized away.

## Verification executed

Final focused suite set (project `.venv`, Windows CPython 3.14):

- Phase23 provenance: **3/3**
- Phase23 all-normal/all-anomalous anomaly fixture: **1/1**
- `test_benchmark_accuracy_audit.py` **7/7**
- `test_evaluation_configuration.py` **62/62**
- `test_repeated_evaluation.py` **13/13**
- `test_supervised_expansion02.py` **10/10**
- `test_four_paradigms.py` **15/15**
- Phase18/19/20 optional integration suites: **1 pass + 4 skips**, **2 pass + 10 skips**, **2 pass + 5 skips**, **2 pass + 4 skips** respectively. The skips mean external packages are absent in the core environment. Their native runtime/API evidence is from the isolated environments documented in prior phase matrices, not a new Phase23 installation.
- `test_self_supervised.py` **8/8**; Phase22 RL **12/12**; Phase22 workspace **3/3**.
- Broader affected batch: `test_algorithm_execution.py` **28/28**, model management **11/11**, model inspection **27/27**, Phase09 resource algorithms **8/8**, resource guard integration **5/5**, Phase03 resource protection **11/11**, final stabilization **12/12**.
- Combined listed test cases: **266 discovered, 243 passed, 23 optional-runtime skips, 0 failures**.
- `git diff --check` passed after the correction. No JavaScript source changed in Phase23; Knowledge Center regression evidence was reused from the 76/76 Phase22 run. Browser/UI, Linux runtime for external backends, and production deployment were not re-claimed.

## Remaining limits

Optional runtime tests were not re-executed in Phase23 because the packages are absent in the project core `.venv`, and the scope prohibits installing them merely to add test count. Prior isolated Windows evidence is preserved in Phase18–20 matrices. Linux external runtime and production deployment remain unverified. Algorithms outside the representative coverage matrix were not exhaustively executed. No claim of identical results across different algorithm families is made.
