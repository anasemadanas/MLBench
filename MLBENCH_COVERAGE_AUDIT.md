# MLBench Coverage Audit Against scikit-learn

Read-only audit of the current repository state, 2026-12-27. The codebase's declared dependency range is scikit-learn `>=1.4,<2`; the available Orange Python environment has scikit-learn 1.7.2, NumPy 2.3.5, pandas 2.3.3. The default `python` on PATH did not import sklearn during the prior audit; use an MLBench environment satisfying requirements before treating those installed versions as the user's deployment environment. No files other than this report were changed for this audit.

Status meanings: **Fully implemented** means the category/feature has an actual selectable backend and user-facing flow for its stated scope; **Partially implemented** means a limited set/subset; **Backend only** and **Frontend only** identify one-sided capability; **Missing** means no implementation; **Not applicable** means the concept does not apply to that paradigm.

## Coverage summary by requested category

| # | Category | Status | Evidence and scope |
|---:|---|---|---|
| 1 | Supervised classification | Partially implemented | 9 selectable IDs, 8 distinct estimators (Gini/entropy share one class; custom categorical NB and ID3). Missing many sklearn classifier families. `algorithms/supervised/classification/`, `benchmark.py:432-912`. |
| 2 | Supervised regression | Partially implemented | 4 estimators: DecisionTreeRegressor, LinearRegression, RandomForestRegressor, Ridge. `algorithms/supervised/regression/`. |
| 3 | Unsupervised learning | Partially implemented | KMeans, DBSCAN, AgglomerativeClustering, PCA, TSNE only. `core/unsupervised.py:16-140`. |
| 4 | Semi-supervised learning | Partially implemented | SelfTrainingClassifier, LabelPropagation, LabelSpreading. Classification only. `core/semi_supervised.py:16-145`. |
| 5 | Self-supervised learning | Partially implemented | Two active custom numeric-tabular estimators: linear contrastive and denoising autoencoder. `masked_prediction` and `representation_learning` package initializers contain no executable estimator. `core/self_supervised.py:16-150`. |
| 6 | Reinforcement learning | Partially implemented | Custom tabular Q-Learning and SARSA in GridWorld. No sklearn equivalent; only value-based task is advertised. `core/reinforcement.py`; `algorithms/reinforcement/value_based/`. |
| 7 | Ensemble learning | Partially implemented | RandomForestClassifier/Regressor and SelfTraining’s RandomForest base. No Voting, Stacking, Bagging, AdaBoost, GradientBoosting, HistGradientBoosting, ExtraTrees, or calibrated ensemble. |
| 8 | Naive Bayes variants | Partially implemented | GaussianNB native sklearn + custom CategoricalNaiveBayes. MultinomialNB, BernoulliNB, ComplementNB and sklearn CategoricalNB absent. See below. |
| 9 | Decision Tree variants | Partially implemented | sklearn DecisionTreeClassifier criterion `{gini, entropy}` and DecisionTreeRegressor; custom categorical multiway ID3. No C4.5/gain-ratio. Entropy alias is not ID3. |
| 10 | Random Forest and Extra Trees | Partially implemented | RandomForestClassifier and RandomForestRegressor, each fixed at 200 trees, seed 42, `n_jobs=-1`; ExtraTreesClassifier/Regressor missing. |
| 11 | Logistic Regression solvers and regularization | Partially implemented | One LogisticRegression default configuration with `max_iter=2000`; solver, C, penalty, l1_ratio, class_weight, and intercept are not schema-exposed. |
| 12 | SVM kernels and variants | Partially implemented | SVC with fixed RBF kernel and sklearn defaults otherwise. LinearSVC, NuSVC and configurable kernels absent. |
| 13 | KNN variants and distance metrics | Partially implemented | KNeighborsClassifier with exposed `n_neighbors` only; sklearn defaults for uniform weights, Minkowski p=2 and metric. No regressor or explicit metric/weights UI. |
| 14 | Neural Networks | Missing (sklearn supervised NN) | No MLPClassifier/MLPRegressor. Two small custom NumPy representation learners are self-supervised, not general-purpose supervised neural-network coverage. |
| 15 | Cross-validation and splitting | Partially implemented | `train_test_split`, KFold, StratifiedKFold, RepeatedKFold, RepeatedStratifiedKFold. UI exposes holdout, KFold, stratified KFold, repeated random split and repeated KFold. |
| 16 | Hyperparameter optimization | Missing | No GridSearchCV, RandomizedSearchCV, HalvingGridSearchCV, HalvingRandomSearchCV, cross_validate search loop, or nested CV. User-selected parameters are single-run values. |
| 17 | Evaluation metrics | Partially implemented | Classification accuracy, weighted P/R/F1, ROC AUC, MCC, confusion matrix; regression R²/RMSE/MAE/MSE/custom MAPE; clustering silhouette, Davies–Bouldin, Calinski–Harabasz. No broad sklearn scorer registry or user metric selection. |
| 18 | Preprocessing | Partially implemented | Fold-local median/mode imputation, one-hot encoding, optional StandardScaler. No missing indicators, robust/minmax/power/quantile/ordinal encoders, text/vectorization, target transforms or configurable pipelines. |
| 19 | Feature selection | Missing | No sklearn feature selector or UI/config support. PCA is dimensionality reduction, not feature selection. |
| 20 | Class imbalance handling | Partially implemented | Classification split stratification and weighted evaluation; no class_weight controls, sample weights, resampling, threshold selection, or imbalanced-learn dependency. |
| 21 | Model explainability | Partially implemented | Tree/forest visualization and forest feature importances. No permutation importance, partial dependence/ICE, inspection, SHAP/LIME, or unified explanation API. |
| 22 | Reproducibility | Partially implemented | Seed is configurable for benchmark/splits; estimator and custom stochastic algorithms generally receive explicit seeds. Exact results can still vary with sklearn/BLAS versions, platform, parallel RF execution, or algorithms without a meaningful seed. |

## Implemented algorithms and exact estimator identity

The supervised displayed variants are discovery metadata; backend factories resolve through `core/execution/supervised_factory.py` and `algorithms/supervised/{classification,regression}/__init__.py`.

| Algorithm/variant | Exact class and import | Exposed/default parameters | Status/limitations |
|---|---|---|---|
| Decision Tree classifier, Gini | `sklearn.tree.DecisionTreeClassifier` | criterion gini default; criterion may be entropy; random_state=42 | Native sklearn. Other tree controls are not exposed. |
| Decision Tree classifier, Entropy | Same class | criterion entropy; random_state=42 | A hyperparameter variant, not a distinct estimator or textbook ID3. Legacy ID `decision_tree_id3` aliases this factory. |
| KNN classifier | `sklearn.neighbors.KNeighborsClassifier` | n_neighbors=5; numeric scaling enabled | Native; only k surfaced. Distance/weights use sklearn defaults. |
| Logistic Regression | `sklearn.linear_model.LogisticRegression` | max_iter=2000; numeric scaling enabled; rest sklearn defaults | Native; solver and regularization are not surfaced. |
| Gaussian Naive Bayes | `sklearn.naive_bayes.GaussianNB` | sklearn defaults; scaling flag enabled | Native Gaussian likelihood model; it is not a categorical NB. |
| Random Forest classifier | `sklearn.ensemble.RandomForestClassifier` | n_estimators=200, random_state=42, n_jobs=-1 | Native; no forest/tree controls surfaced. |
| SVM (RBF) | `sklearn.svm.SVC` | kernel='rbf'; sklearn defaults, including gamma='scale', probability=False; numeric scaling enabled | Native. Probability-based AUC falls back to decision scores. |
| Decision Tree regressor | `sklearn.tree.DecisionTreeRegressor` | random_state=42; other sklearn defaults | Native. |
| Linear Regression | `sklearn.linear_model.LinearRegression` | sklearn defaults | Native OLS estimator. |
| Random Forest regressor | `sklearn.ensemble.RandomForestRegressor` | n_estimators=200, random_state=42, n_jobs=-1 | Native. |
| Ridge Regression | `sklearn.linear_model.Ridge` | alpha=1.0; numeric scaling enabled | Native. |
| Categorical ID3 | custom `CategoricalID3Classifier` | No exposed hyperparameters | Custom; entropy/information-gain multiway categorical tree. |
| Categorical Naive Bayes | custom `CategoricalNaiveBayes` | alpha=1.0; positive finite alpha configurable | Custom categorical estimator; not sklearn CategoricalNB. |
| K-Means | `sklearn.cluster.KMeans` | n_clusters=3, seed passed | Native. |
| DBSCAN | `sklearn.cluster.DBSCAN` | eps=0.5, min_samples=5 | Native; deterministic for fixed data/order and parameters; random_state is not a DBSCAN control. |
| Agglomerative Clustering | `sklearn.cluster.AgglomerativeClustering` | n_clusters=3 | Native; no random-state parameter. |
| PCA | `sklearn.decomposition.PCA` | n_components=2 | Native. |
| t-SNE | `sklearn.manifold.TSNE` | n_components=2, perplexity=30, seed passed | Native; sample-count dependent; no transform for new points in this wrapper. |
| Label Propagation | `sklearn.semi_supervised.LabelPropagation` | kernel='rbf', gamma=20, max_iter=1000 | Native; uses graph propagation. |
| Label Spreading | `sklearn.semi_supervised.LabelSpreading` | kernel='rbf', gamma=20, alpha=0.2, max_iter=30 | Native. |
| Self-Training | `sklearn.semi_supervised.SelfTrainingClassifier` with `RandomForestClassifier` | threshold=0.75, max_iter=10; base RF n_estimators=100 and seed | Native composition. |
| Linear Contrastive Representation | custom `LinearContrastive` | embedding_dim=8, epochs=100, learning_rate=.02, temperature=.5, seed=42 | Custom NumPy objective/training. No sklearn equivalent. |
| Denoising Autoencoder | custom `DenoisingAutoencoder` | embedding_dim=8, epochs=100, learning_rate=.01, mask_rate=.15, seed=42 | Custom NumPy encoder/decoder and gradient descent. Not an MLPClassifier/Regressor. |
| Q-Learning | custom `QLearningAgent` | learning_rate=.1, discount=.95, epsilon=.1, seed=42 | Tabular RL in GridWorld; outside sklearn. |
| SARSA | custom `SarsaAgent` | learning_rate=.1, discount=.95, epsilon=.1, seed=42 | Tabular RL in GridWorld; outside sklearn. |

No estimator implementation exists in `algorithms/self_supervised/masked_prediction/` or `representation_learning/` package initializers. They are structural folders, not selectable model classes. Exact source imports/metadata are in the algorithm module paths shown in the table and `core/discovery.py`.

## scikit-learn variant coverage

| Family | Available sklearn classes/capability relevant to current scope | MLBench status |
|---|---|---|
| Classification | LogisticRegression, SVC, LinearSVC, NuSVC, KNeighborsClassifier, DecisionTreeClassifier, RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, GradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier, VotingClassifier, StackingClassifier, MLPClassifier, calibrated classifiers | Partial: only listed existing classes in inventory; the rest missing. Solver/penalty/kernel/metric settings are not exposed just because estimator defaults are used. |
| Regression | LinearRegression, Ridge, Lasso, ElasticNet, HuberRegressor, SVR, LinearSVR, KNeighborsRegressor, trees/forests/extra-trees/boosting, MLPRegressor | Partial: four models listed above. |
| Naive Bayes | GaussianNB, MultinomialNB, BernoulliNB, ComplementNB, CategoricalNB | Partial: GaussianNB is native; categorical NB is custom. Other classes absent. Multinomial/Bernoulli variants require appropriate nonnegative/count/binary inputs; they should not be duplicate aliases of GaussianNB. |
| CV splitters | KFold, StratifiedKFold, GroupKFold, StratifiedGroupKFold, LeaveOneOut, LeavePOut, ShuffleSplit, StratifiedShuffleSplit, GroupShuffleSplit, TimeSeriesSplit, PredefinedSplit, RepeatedKFold, RepeatedStratifiedKFold | Partial: only KFold, StratifiedKFold, RepeatedKFold, RepeatedStratifiedKFold; holdout/repeated random split are built with `train_test_split`, not group/time-aware splitters. Group/time/predefined split data are not supported. |
| Search | GridSearchCV, RandomizedSearchCV, HalvingGridSearchCV, HalvingRandomSearchCV; successive-halving requires sklearn experimental enablement | Missing. No search object/inner CV or parameter distribution UI. |
| Metrics | Classification: accuracy, balanced_accuracy, precision/recall/F scores with binary/macro/micro/weighted/samples, ROC AUC, average precision, log_loss, MCC, kappa, Brier, top-k; regression: R², explained variance, MAE/MSE/RMSE/MedAE/MAPE/Pinball; clustering and pairwise metrics | Partial: only selected metrics listed in inventory. P/R/F1 use weighted average only in supervised benchmark; no metric selector. MAPE is custom and excludes target zeros rather than sklearn’s epsilon-based finite value. |
| Preprocessing | SimpleImputer, MissingIndicator, KNNImputer, IterativeImputer, StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler, Normalizer, PowerTransformer, QuantileTransformer, OneHotEncoder, OrdinalEncoder, KBinsDiscretizer, FunctionTransformer, ColumnTransformer, Pipeline, target transforms | Partial: ColumnTransformer/Pipeline/SimpleImputer/OneHotEncoder/StandardScaler only, plus numeric-only helper with median + StandardScaler. No configurable transformer catalog. |
| Feature selection | VarianceThreshold, SelectKBest/SelectPercentile, SelectFromModel, RFE/RFECV, SequentialFeatureSelector | Missing. |

The list describes the installed sklearn API family to compare against; not all candidate variants are appropriate for every task or input type. Variants such as Gini versus entropy, SVM kernel choice, logistic solver/penalty, and KNN distance are parameters of an estimator and should not ordinarily become separate duplicated estimator implementations.

## Frontend, schemas, metrics, and splitting

Algorithm choices are generated from backend discovery metadata, not a second hardcoded frontend estimator catalog (`static/js/utils/algorithm-selection.mjs:11-59`). Parameter editors render `default_parameters` and `parameter_schema`; a backend parameter with no schema is not necessarily user-configurable. The principal supervised controls live in `static/index.html` (evaluation method, fold count, repetitions, holdout size, seed, row limit, AUC aggregation) and are serialized by `static/js/app.js`.

Backend evaluation splitters (`benchmark.py:485-596`):

- Holdout: sklearn `train_test_split`, default test fraction .2, stratified for classification, seed default 42.
- KFold: shuffled `KFold`, default 5 folds.
- Stratified KFold: shuffled `StratifiedKFold`, classification default, 5 folds.
- Repeated random split: deterministic derived seeds and repeated holdout; stratified for classification.
- Repeated KFold: `RepeatedKFold` for regression and `RepeatedStratifiedKFold` for classification, with explicit seed derivation and duplicate-arrangement guard.

No GroupKFold, time-series CV, predefined split, leave-one-out, nested CV, or user-supplied split-index contract is present. The metric implementations use sklearn `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `roc_auc_score`, `matthews_corrcoef`, `confusion_matrix`, `r2_score`, `mean_squared_error`, and `mean_absolute_error`; RMSE is square root of MSE. Classification P/R/F1 are fixed to `average="weighted"`, `zero_division=0`. Binary/macro/micro/samples averaging is not configurable. Confusion matrix includes all observed target labels in string-sorted order. AUC supports pooled OOF or mean valid fold, binary probability or decision scores, and multiclass weighted OVR. A numeric-label binary AUC ordering defect was fixed in the current worktree and has regression tests; this coverage audit does not rerun tests.

Clustering metrics are silhouette, Davies–Bouldin, and Calinski–Harabasz. They are computed after fit on the same data used to form clusters, excluding DBSCAN noise where applicable. These are descriptive internal cluster scores, not held-out generalization estimates.

## Data-leakage review

| Pipeline | Finding | Status |
|---|---|---|
| Supervised preprocessing | `benchmark.py:662-675` creates and fits the preprocessor using each fold’s training rows, then transforms the held-out fold. This prevents imputation, scaling, and category vocabulary from learning from that fold’s test rows. | Safe for current pipeline. |
| Supervised model selection | No hyperparameter search exists, so no nested-CV leak currently occurs. Comparing many models on the same CV scores can still induce user-side selection bias; there is no untouched final test protocol enforced by app. | Partially covered; selection bias is user workflow risk. |
| Row limiting | Sample selection occurs before validation (`benchmark.py:505-517`); classification sampling uses labels to preserve strata. This is an evaluation population choice, not estimator preprocessing, but should be reported as selected-subset evaluation. | Explicit configuration behavior. |
| Semi-supervised | `core/semi_supervised.py:44-71` separates labeled test positions before fitting the preprocessor. The preprocessor is fitted on training rows including intentionally unlabeled training examples; that is valid transductive/semi-supervised training data. The held-out test rows are excluded. | Safe for the current split design. |
| Self-supervised pretraining | Pretraining consumes selected feature matrix without target labels (`core/self_supervised.py:75-78`). If a separate downstream dataset is supplied, embeddings are transformed by the pretrained algorithm and the probe is fit on its train split (`:99-110`). Numeric preprocessing is fit on pretraining data before transformation; no downstream labels enter pretraining. | Label-safe; transductive access to all unlabeled pretraining rows is intended. |
| Unsupervised | Imputation/scaling and fit use all selected rows (`core/unsupervised.py:16-35, run_unsupervised`). There is no held-out evaluation claim; clustering scores are in-sample. | Not a leakage-safe predictive generalization estimate, by design. |
| Feature selection/tuning/resampling | No feature-selection or search/resampling component exists to assess. | Missing; no hidden pre-fold fitting found. |

## Missing feature recommendations

| Priority | Candidate | Why it fits current architecture | Scope guard |
|---|---|---|---|
| Essential | Balanced accuracy and configurable P/R/F1 averaging; expose macro/weighted/binary and clearly define positive label | sklearn metrics already installed; small extension to metrics/config/result contract | Do not duplicate estimator IDs to represent averaging. Preserve current weighted default for compatibility. |
| Essential | Add ExtraTreesClassifier/Regressor as actual native estimators | Distinct sklearn ensemble algorithm family, not a hyperparameter alias of Random Forest | Add only these two classes/factories and schema for meaningful tree count/controls. |
| Essential | Add sklearn CategoricalNB as a distinct native variant and label custom estimator’s formula honestly | Gives users a standard categorical likelihood implementation for comparison | Keep existing custom estimator only if its distinct formula remains documented; do not claim exact Orange/sklearn parity. |
| Recommended | Add GridSearchCV or RandomizedSearchCV as an evaluation strategy that wraps current estimator + preprocessing pipeline | sklearn-native and fits factory architecture | Search pipeline must include preprocessing so every candidate/fold refits transforms; use inner CV and outer evaluation to avoid reporting tuned-on-test scores. Start with RandomizedSearchCV for bounded runtime. |
| Recommended | Add group-aware and time-aware split options where user supplies group/time column | Addresses leakage and dependence in grouped/time series datasets | Do not infer groups from arbitrary features; require explicit role and validate fold constraints. |
| Recommended | Expose select model parameters already supported by metadata (logistic C/solver/penalty, SVC kernel/C/gamma, KNN weights/metric/p, forest depth/features) | Reuses current `parameter_schema` generated frontend controls | Validate legal parameter combinations and keep variants as estimator parameters. |
| Recommended | Add class weights and balanced accuracy; consider threshold choice after probability calibration | Uses sklearn-native estimator and metric support | Resampling requires fold-local fit/resample; avoid adding imbalanced-learn unless a concrete method is selected. |
| Advanced | Feature selection (`SelectKBest`, `SelectFromModel`, RFE) | Native sklearn options compose with existing pipeline | Must be inside fold-fitted pipeline and expose task-appropriate scoring. |
| Advanced | MLPClassifier/MLPRegressor; voting/stacking/boosting families | Fills neural-net and ensemble gaps with sklearn estimators | Add after parameter/search controls and runtime budgets; no separate implementations for solver variants. |
| Advanced | Explainability with permutation importance and partial dependence | `sklearn.inspection` can build on existing prediction interface | Compute using held-out data and label estimates as post-hoc associations, not causal explanations. |
| Advanced | Calibration, PR AUC/AP, log loss, kappa, regression MedAE/explained variance | Additional sklearn scores improve beyond current headline metrics | Include positive-class conventions, undefined-class behavior, and multioutput policies explicitly. |

## Phased implementation roadmap

1. **Coverage correctness:** preserve the current factory/discovery contract; add metric averaging and balanced accuracy as configuration/result additions; add tests for label order, rare classes, and folds with undefined metrics. Keep default behavior stable.
2. **Estimator breadth and parameter schemas:** add Extra Trees and native CategoricalNB as actual sklearn estimator classes; expose a limited, validated subset of logistic/SVM/KNN/tree/forest controls through metadata. Do not make parameter settings separate algorithms.
3. **Leakage-safe selection:** implement a search evaluation mode using sklearn SearchCV around a `Pipeline`/`ColumnTransformer`, with inner search CV and outer evaluation. Then add group/time split modes only with explicit user-provided split roles.
4. **Analysis capabilities:** add feature selection inside the pipeline, more task-appropriate metrics, then post-hoc explainability. Add MLP and additional ensemble models only with runtime/parameter controls.

## Files and dependencies inspected

Backend: `benchmark.py`, `core/unsupervised.py`, `core/semi_supervised.py`, `core/self_supervised.py`, `core/reinforcement.py`, `core/common/preprocessing.py`, `core/discovery.py`, `core/parameter_validation.py`, `core/execution/supervised_factory.py`, and all `algorithms/**.py` source files. UI/config: `static/index.html`, `static/js/app.js`, `static/js/paradigm-pages.js`, `static/js/utils/algorithm-selection.mjs`. Dependencies: `requirements.txt`.

Declared dependencies: Flask (server/routes), pandas (table IO), NumPy (numeric arrays/custom algorithms), scikit-learn (estimators, preprocessing, splitters, metrics), openpyxl (Excel reader engine). SciPy is imported directly by `benchmark.py` for sparse-matrix handling but is not listed directly in `requirements.txt`; it is normally a transitive scikit-learn dependency, so explicitly declaring it is a reproducibility recommendation. Orange is not imported by MLBench and is not a dependency. No code or dependencies were changed.
