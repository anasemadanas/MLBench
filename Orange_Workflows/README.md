# MLBench Orange workflows

## Availability and scope

The `Orange_Workflows/` folder contains **15 existing `.ows` workflows**: 9 classification, 4 regression, and 2 cross-model comparisons. They are independent Orange Canvas files; they are not connected to MLBench's website, API, registry, or server.

The prior asset metadata says these files were authored for Orange 3.40.0. Orange is **not installed in the current MLBench virtual environment or the other checked Python environments**, and no Orange Canvas executable was found. Thus, 3.40.0 is a historical workflow target, not a version verified on this machine. No workflow has been opened or run in this phase.

All existing workflows were statically inspected. Their Test and Score settings had `n_folds=2` despite the titles and earlier docs claiming five folds; these settings now store 5. Classification workflows retain Orange's stratified-CV setting. The File widget's saved recent-path state was removed from the one workflow that contained absolute paths. It now opens without a remembered dataset and asks the user to browse.

## Open and run existing workflows

1. Install/open an Orange version that supports the listed Orange3 widget identities, then open a file from `Classification`, `Regression`, or `Comparison`.
2. In **Choose dataset** (File), browse to a CSV or XLSX file. Paths are not embedded; choose a file on the current machine.
3. In **Set target and features**, put the intended label in **Target** and predictors in **Features**. Remove IDs and leakage columns.
4. In **Test and Score**, inspect the configured 5-fold results. Classification uses stratification. Orange's seed, learner implementation, transformations, and split realization need not match MLBench.
5. The **Row-level predictions** branch receives a model trained on all rows and the same selected rows. It is an in-sample inspection branch, not held-out or out-of-fold predictions. Use Test and Score for evaluation.

The Preprocess widget supplies imputation and normalization as a preprocessor to Test and Score. This keeps those operations in the evaluator's training-fold pipeline. Orange's imputation/normalization definitions differ from MLBench's estimator-specific pipeline; do not interpret the scores as an exact MLBench reproduction.

## Existing workflow inventory and suggested data

| Folder | Workflow files | Suggested examples from `dataset/` | Role guidance |
|---|---|---|---|
| Classification | `Categorical_ID3.ows`, `Categorical_Naive_Bayes.ows`, `Decision_Tree_Entropy.ows`, `Decision_Tree_Gini.ows`, `Gaussian_Naive_Bayes.ows`, `K_Nearest_Neighbors.ows`, `Logistic_Regression.ows`, `Random_Forest.ows`, `SVM_RBF.ows` | `classification_mixed.csv`, `classification_binary.csv`, `classification_multiclass.csv`, `small_dataset.csv`, `naive_bayes_nonnegative.csv` | Choose a class label as Target; exclude `case_id`, row IDs, and reference columns. `dept` is categorical in mixed examples. |
| Regression | `Decision_Tree_Regressor.ows`, `Linear_Regression.ows`, `Random_Forest_Regressor.ows`, `Ridge_Regression.ows` | `regression.csv`, `regression_ready.csv`, `regression_outliers.csv`, `regression_count_target.csv` | Select a continuous target; exclude sample IDs and any post-outcome fields. Some estimators have target-domain restrictions in MLBench that do not transfer to Orange. |
| Comparison | `All_Classification_Models.ows`, `All_Regression_Models.ows` | The corresponding classification or regression examples above | Every learner receives the same selected data and shared Test and Score evaluator. |

The 20 generated Phase 06 examples remain in `dataset/`; no copies or embedded datasets were added to workflows. `dataset/README.md` documents row/column roles, labels to exclude, value domains, missingness, and known provenance limitations. `hotel_bookings.csv` is large and has documented missingness, duplicates, and possible target leakage; it is not a default demonstration.

## What the existing learner labels mean

| Orange learner | Current workflow claim / clarification |
|---|---|
| Tree | Orange's own tree learner. It is not MLBench's categorical multiway ID3. The prior ID3 workflow settings request binary trees. It is not a scikit-learn Gini or entropy variant; the earlier Gini/Entropy labels are now explicitly marked as Orange's native split behavior. |
| Naive Bayes | Orange's own learner. Its documented default preprocessing discretizes numeric variables into four equal-frequency bins. It is not MLBench CategoricalNB with `alpha=1` and is not sklearn GaussianNB. The workflow labels now make this distinction explicit. |
| Logistic Regression | Orange's widget has its own regularization controls. Its controls are not scikit-learn solver choices, and workflow files do not establish solver parity. |
| kNN / SVM / Random Forest | Orange-native learners with Orange defaults and parameter meanings. The files do not encode a full MLBench parameter-equivalent configuration or establish matching seeds. Orange Random Forest is not Extra Trees. |
| Linear Regression | Orange supports optional L1, L2 (Ridge), and L1/L2 regularization. The saved workflow does not persist an explicit learner setting; the Ridge file now tells the user to select L2 before calling it Ridge. |
| Tree and forest variants | Supported Orange learner controls are not scikit-learn criterion/solver variants. No Cartesian expansion or one-workflow-per-parameter collection was added. |

The names `Categorical_ID3.ows`, `Categorical_Naive_Bayes.ows`, `Gaussian_Naive_Bayes.ows`, and `Ridge_Regression.ows` are retained for file compatibility; their canvas titles and this mapping clarify where Orange differs. Orange's official docs describe its Tree as an in-house learner and its Naive Bayes numeric discretization; its Linear Regression widget offers optional L1/L2/Elastic Net regularization. See [Tree](https://orangedatamining.com/widget-catalog/model/tree/), [Naive Bayes](https://orangedatamining.com/widget-catalog/model/naivebayes/), and [Linear Regression](https://orangedatamining.com/widget-catalog/model/linearregression/).

## Supported areas not yet represented by `.ows` files

Official Orange documentation describes native k-Means (including silhouette-based cluster-count exploration), DBSCAN, Hierarchical Clustering (using a distance matrix), PCA (with explained-variance scree plot), and Outliers methods. These do not have workflows in the current collection. They are listed as candidates, not as tested compatibility with the unavailable local Orange installation. No new `.ows` was hand-authored because widget loading, channel compatibility, and serialized settings could not be verified here.

Orange also documents t-SNE, but it is a nonlinear embedding and does not provide PCA-style explained variance. High-cost hierarchical, t-SNE, and outlier workflows should be run only on appropriately sized data. For DBSCAN and clustering examples, exclude `reference_cluster`, `broad_group`, and other reference labels from the input features; use them only for later external inspection.

No exact native workflow is claimed for MLBench's precomputed pairwise-kernel contract, reinforcement-learning environments, self-supervised objectives, or its semi-supervised algorithms. No unrelated Orange widgets or custom Python Script blocks are used as substitutes. Installed add-ons and optional-widget availability could not be checked on this machine.

## Evaluation, leakage, and metric limits

Orange Test and Score supports its own cross-validation and other sampling modes, but this collection is configured for five-fold CV. The saved workflow format does not reproduce MLBench's split seed or promise identical row assignments. It also does not configure MLBench's repeated cross-validation, repeated random split, group isolation, chronological split, nested hyperparameter search, or explicit external train/test roles. Do not compare the resulting metrics as if the split contracts were identical.

Preprocessing is connected to Test and Score as a preprocessor, rather than applying a transformed full data table before CV. This avoids fitting those configured preprocessing operations on held-out folds. The implementation and default learner preprocessing can still differ. Reference labels and identifier fields must be removed from predictors manually.

For classification, Orange provides its own scores and visualizations. The existing workflows connect Confusion Matrix, ROC Analysis, Calibration Plot, and a Lift Curve where applicable. Lift is not a Precision-Recall curve. The widget's internal display name may be “Performance Curve”; its saved qualified identity is Orange's Lift Curve. For regression, use Test and Score for CV metrics and the Predictions branch only for in-sample row inspection.

## Verification record

Static validation parses all 15 XML files; checks unique node/link IDs, node references, Orange3 project metadata, File inputs, channel fields, and safe pickle opcode structure; verifies 5-fold settings; and checks that no local absolute path remains in saved File settings. Pickle payloads are inspected with `pickletools` only and are never unpickled or executed.

Static XML checks do **not** prove that the current Orange release can load every widget, interpret every serialized setting, or execute every connection. Orange runtime verification remains pending until an Orange installation is available. No add-on/dependency was installed.


## Phase 09 additions and compatibility

MLBench now offers native scikit-learn BisectingKMeans and IncrementalPCA using the existing full-dataset API. IncrementalPCA batches native fitting and transformation after dataset parsing/preprocessing; it is not end-to-end out-of-core. The existing Orange workflow collection has no validated equivalent for the divisive BisectingKMeans strategy or MLBench's IncrementalPCA batch, artifact, and evaluation contract. No `.ows` workflow was added because Orange is unavailable locally and widget channels/settings could not be verified. Reuse `dataset/clustering_circles.csv` and `dataset/dimensionality_reduction.csv` in MLBench as documented; do not infer Orange parity from the shared data.


Phase 17 expanded MLBench with additional installed scikit-learn estimators documented in `Model_Mapping.md`. Existing Orange workflows were not extended because Orange is unavailable locally; names, defaults, preprocessing, and evaluation are not claimed equivalent.
