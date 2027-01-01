# MLBench to Orange model mapping

## Verification boundary

The workflow assets were authored with Orange 3.40.0 metadata, but Orange is not installed in the current MLBench environment or the other checked Python environments, and no Canvas executable was found. Version 3.40.0 is therefore a historical target, not a runtime version confirmed now. The matrix below distinguishes documented Orange behavior from matching MLBench behavior. No exact score equivalence is claimed.

## Existing workflow coverage

| MLBench area / workflow | Orange widget identity in `.ows` | Mapping | Difference and status |
|---|---|---|---|
| Categorical ID3 | `Orange.widgets.model.owtree.OWTreeLearner` | Partial | Orange Tree is its own general learner; saved setting asks for binary trees. It is not MLBench's categorical-only, multiway ID3. |
| Categorical Naive Bayes | `Orange.widgets.model.ownaivebayes.OWNaiveBayes` | Partial | Orange Naive Bayes does not expose MLBench's categorical-only `alpha=1` contract; documented default preprocessing discretizes continuous attributes into four equal-frequency bins. |
| Gaussian Naive Bayes | `Orange.widgets.model.ownaivebayes.OWNaiveBayes` | Partial | Same Orange Naive Bayes widget; not sklearn `GaussianNB`. |
| Decision Tree Gini / Entropy | `Orange.widgets.model.owtree.OWTreeLearner` | Partial | The two saved learners have no distinct serialized settings. Orange's native split behavior is not sklearn Gini/entropy selection. Their canvas labels were corrected. |
| K-Nearest Neighbors | `Orange.widgets.model.owknn.OWKNNLearner` | Partial | Orange-native controls and preprocessing; not a verified parameter-for-parameter match to MLBench KNN variants. |
| Logistic Regression | `Orange.widgets.model.owlogisticregression.OWLogisticRegression` | Partial | Orange documents regularization controls; this does not imply support for each sklearn solver. Orange seed, solver and numeric behavior are not matched. |
| Random Forest | `Orange.widgets.model.owrandomforest.OWRandomForest` | Partial | Orange Random Forest is available as a learner, but tree count, randomization, defaults, and implementation are not MLBench's `n_estimators=200`, seed 42, or sklearn implementation. It is not Extra Trees. |
| SVM (RBF) | `Orange.widgets.model.owsvm.OWSVM` | Partial | Orange SVM implementation and defaults are not asserted to match sklearn SVC; exact kernel settings and probability behavior need local runtime inspection. |
| Decision Tree Regressor | `Orange.widgets.model.owtree.OWTreeLearner` | Partial | Orange's general tree learner handles numeric targets; it is not sklearn's regressor implementation/defaults. |
| Linear Regression | `Orange.widgets.model.owlinearregression.OWLinearRegression` | Partial | Same model family. Orange offers optional L1, L2, and L1/L2 penalties; numerical solver/preprocessing defaults differ. |
| Ridge Regression | `Orange.widgets.model.owlinearregression.OWLinearRegression` | Partial, requires user setting | Select L2 in the widget to make the learner Ridge. The workflow has no explicit serialized learner configuration, so its title alone does not establish L2/alpha parity with MLBench. |
| Boosting, neural networks, Extra Trees, other MLBench estimators | Not present in these workflow files | Not represented | Whether a current local Orange core/add-on widget is installed and its options could not be verified. No workflow or exact mapping is claimed. |

Source behavior is supported by Orange documentation for [Tree](https://orangedatamining.com/widget-catalog/model/tree/), [Naive Bayes](https://orangedatamining.com/widget-catalog/model/naivebayes/), and [Linear Regression](https://orangedatamining.com/widget-catalog/model/linearregression/). Those docs do not establish that the target local runtime is installed or that every serialized widget loads.

## Native capabilities documented by Orange but absent from this collection

| Area | Documented Orange capability | Relevant limits |
|---|---|---|
| Clustering | k-Means with fixed/range `k` and silhouette scoring; DBSCAN; Hierarchical Clustering | Hierarchical widget consumes a distance matrix. Clustering labels must not be included as features. No `.ows` in this collection connects these widgets. |
| Dimensionality reduction | PCA with selectable components and scree/explained-variance display; t-SNE embeddings | t-SNE does not provide PCA explained variance. No `.ows` in this collection uses either widget. |
| Anomaly detection | Outliers widget documents One-Class SVM, LOF, Isolation Forest, and covariance-based options | Score/label conventions differ from MLBench; availability and settings on the local runtime are unverified. No `.ows` in this collection uses it. |
| Semi/self-supervised, reinforcement, precomputed kernel | No exact workflow in this collection | Do not substitute unrelated supervised widgets. The pairwise precomputed-kernel matrix contract and RL environments are not ordinary tabular learner inputs. |

Official descriptions: [k-Means](https://orangedatamining.com/widget-catalog/unsupervised/kmeans/), [DBSCAN](https://orangedatamining.com/widget-catalog/unsupervised/DBSCAN/), [Hierarchical Clustering](https://orangedatamining.com/widget-catalog/unsupervised/hierarchicalclustering/), [PCA](https://orangedatamining.com/widget-catalog/unsupervised/PCA/), and [Outliers](https://orangedatamining.com/widget-catalog/unsupervised/outliers/). These references establish published widget descriptions, not locally installed availability or `.ows` runtime compatibility.

## Evaluation and preprocessing

| Concern | MLBench | Existing Orange files |
|---|---|---|
| CV default | Five folds, stratified classification, controlled seed | The workflow settings now save five folds; classification files save stratification. The Orange seed/split realization is not equivalent. |
| Other methods | Holdout, K-fold, Stratified K-fold, repeated split/CV, group, chronology, external test, nested search | Current files only save the five-fold CV path. Group/time isolation, nested candidate search, and equivalent split reuse are not configured. |
| Preprocessing | Estimator-dependent impute/encode/scale within each training fold | Orange Preprocess is wired to Test and Score as a fold-fitted preprocessor. Orange methods/defaults differ from MLBench. |
| Predictions | MLBench reports applicable held-out/OOF outputs | Orange's connected model prediction branch trains on all selected rows and applies to those rows; treat it as in-sample inspection, not OOF evaluation. |
| Metrics | Defined by MLBench's documented implementation and aggregation | Orange scores and aggregation belong to Orange Test and Score. Similar metric names do not ensure identical units, averaging, undefined-value handling, or evaluated rows. |
| Visualization | MLBench's supported diagnostics | Orange workflows use native Confusion Matrix, ROC, Calibration, Lift, and Scatter views. Lift is not a Precision-Recall curve. The saved qualified widget identity for its legacy “Performance Curve” display name is `OWLiftCurve`. |

The exact data/target role, learned preprocessing, estimator defaults, class handling, aggregation, and evaluation split must be aligned before interpreting numeric differences. The presence of the same input file is insufficient.

## Dataset compatibility

All `.ows` files use the Orange File widget and manual file selection. One workflow contained absolute saved recent paths; that File-widget state was removed. The workflow files do not embed any dataset copies. Use the role guidance in `README.md` and `dataset/README.md`: select a target explicitly, drop IDs, exclude post-outcome columns, and keep reference cluster labels outside clustering inputs. The MLBench precomputed-kernel train and cross-kernel CSVs are not drop-in inputs to these workflows; `reinforcement.json` is not a tabular Orange workflow input.

## Cost and runtime restrictions

Orange was not installed, so add-ons and optional widgets were not inventoried. No Orange dependency was added. The documented unsupervised candidates include methods whose cost can grow quickly with sample count; no new automatically executing branches were introduced. Static XML validation has no estimator execution or memory measurement and cannot validate runtime widget/channel compatibility.


## Phase 09 mapping boundary

MLBench's native BisectingKMeans is not represented by the existing Orange workflows. Orange's documented k-Means controls do not establish parity with sklearn's recursive bisecting strategy. MLBench IncrementalPCA uses native incremental fit/transform batches, but the MLBench parser/preprocessor and retained embedding remain full-memory; this does not establish equivalence with Orange PCA. Orange is unavailable for channel/settings verification, so no new `.ows` assets or runtime equivalence claims were added.


## Phase 17 additions — no Orange parity claim

MLBench now exposes additional native scikit-learn IDs: RidgeClassifier/RidgeClassifierCV; PLSRegression, ARDRegression, IsotonicRegression (single numeric feature), OrthogonalMatchingPursuit/OMP-CV; AffinityPropagation; FactorAnalysis, Gaussian/Sparse Random Projection, DictionaryLearning/MiniBatchDictionaryLearning, Isomap and LocallyLinearEmbedding; EllipticEnvelope and SGDOneClassSVM. The workflow collection has no verified Orange-native equivalent for this set. This is a documentation boundary, not a claim that Orange lacks related widgets. Orange remains uninstalled in this environment, so no new `.ows` was authored or runtime-validated.
