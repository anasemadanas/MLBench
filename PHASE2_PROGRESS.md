# MLBench Phase 2 Progress

## Status

**Phase 2 complete.** The parameter requirements are complete within the documented limitations below. This finalization adds explicit provenance to the existing discovery response and UI details, and declares SciPy (already a direct runtime import and scikit-learn dependency) explicitly. It does not add algorithms, runtime packages, requests, workflows, or later-phase features.

## Implemented

- Kept all 77 registered algorithm IDs and their original `default_parameters` unchanged. Discovery reports 77 algorithms and zero diagnostics.
- Added 266 supplemental controls across 60 algorithms. The catalog covers supervised classifiers and regressors, semi-supervised estimators, clustering, dimensionality reduction, and anomaly detection. Existing self-supervised and reinforcement-learning controls remain available.
- Enriched all 483 parameter schema entries with a readable label and help text; numeric and integer controls have valid bounds except values such as Bernoulli's unconstrained numeric `binarize` threshold.
- Expanded meaningful controls for tree and ensemble estimators, Naive Bayes and discriminant estimators, linear and SGD models, SVM, KNN, MLP, clustering, decomposition, and anomaly detection.
- Added depth and minimum information-gain controls to the custom categorical ID3 implementation.
- Ensured new values reach their native estimator or custom factory. Added factory mappings for sentinel defaults such as unlimited tree leaves, automatic Mean Shift bandwidth, automatic OPTICS radius, automatic Kernel PCA gamma, and string-backed numeric UI choices.
- Added conditional controls and backend validation for SVM kernels, elastic-net Logistic Regression, bootstrap-only forest settings, KNN metric/search compatibility, NMF solver/loss compatibility, Self-Training criteria, early-stopping settings, and stacked-CV limits.
- Added bounded values for estimator counts, iteration counts, leaf counts, kernel cache size, MLP architecture, and cross-validation. Existing workload limits and dataset protections remain in place.
- Added a UI reset-to-default control, hides inactive conditional settings, omits disabled settings from requests, and explains sample- and feature-dependent limits. Parameter editing remains local; settings are sent only with the benchmark request.
- No runtime dependency was newly introduced. Declared SciPy explicitly because MLBench imports it directly; the compatible range is `scipy>=1.6,<2.0`.
- Added library, exact module, class, and native/custom implementation metadata for all 77 registered algorithms to the existing `/api/algorithms` discovery response. Algorithm cards expose it from the existing response in their Configure details; variant menus show it alongside descriptions. No additional HTTP request is made.

## Remaining limitations

- Parameters requiring class-specific arrays, arbitrary estimator objects, callable values, or nested structured objects remain unexposed. Examples include per-class priors, covariance estimators, monotonic constraint vectors, and custom base estimators.
- Some options are omitted when they are deprecated in the installed scikit-learn version or can trigger substantial additional work, including probability calibration for SVMs and some full-tree or pairwise distance controls.
- Parameter bounds cap individual settings. Actual runtime still depends on dataset shape, estimator behavior, CPU availability, and the existing request-level workload limits.
- The legacy `decision_tree_id3` compatibility alias remains parameterless; the active categorical ID3 implementation has the new tree controls.

## Verification

Environment: `C:\Users\D4RK\AppData\Local\MLBench-phase1-venv\Scripts\python.exe`, scikit-learn 1.10.0.

- `tests.test_estimator_parameters`: 8 tests passed after naming verification. Tests construct registered estimator defaults, verify more than 200 supplemental values reach estimators, check sentinel defaults, reject invalid combinations and excessive values, check schema labels/help/ranges, and protect the ID3/CART/smoothing distinctions.
- Focused post-fix Python run: 9 tests passed, including the Phase 2 tests and supervised frontend-shaped execution/catalog tests.
- Pre-naming Python regression suite: `python -m unittest discover -s tests -q` — 172 tests passed, 0 failed, 0 skipped, 0 errors.
- Final JavaScript regression suite: `node --test tests/*.test.mjs` — 38 passed, 0 failed, 0 skipped, 0 cancelled.
- Final targeted UI run: `node --test tests/algorithm-selection.test.mjs` — 8 passed, 0 failed.

## Algorithm naming and library verification

The registry metadata was checked against each module's direct imports and factory. Internal IDs are unchanged. Six implementations are custom NumPy/Pandas algorithms or agents; the two custom classifiers implement their learning algorithms themselves while inheriting scikit-learn's estimator API. No Orange import or Orange training integration was found.

### Corrected names and descriptions

- `categorical_naive_bayes`: renamed from “Categorical Naive Bayes (Laplace)” to “Custom Categorical Naive Bayes”. Additive smoothing is the `alpha` setting (default 1.0), not a separate Naive Bayes algorithm.
- `categorical_id3`: custom multiway categorical ID3 using entropy and information gain.
- `decision_tree_clf`: named as a CART-style scikit-learn decision tree. Entropy changes the split criterion; it does not make the binary tree ID3.
- `decision_tree_id3`: labeled as a legacy alias for scikit-learn `DecisionTreeClassifier(criterion="entropy")`, explicitly not ID3.
- `svm`: renamed from “SVM (RBF)” to “Support Vector Classifier (SVC)”; RBF is the default kernel setting and other supported kernels are configurable.
- `knn`: renamed “K-Nearest Neighbors Classifier” to make its task explicit.

### Registry-to-estimator map

| Stable ID | Display name | Library | Exact module and estimator/class | Implementation |
|---|---|---|---|---|
| `q_learning` | Q-Learning | NumPy | `algorithms.reinforcement.value_based.q_learning.QLearningAgent` | Custom tabular agent |
| `sarsa` | SARSA | NumPy | `algorithms.reinforcement.value_based.sarsa.SarsaAgent` | Custom tabular agent |
| `linear_contrastive` | Linear Contrastive Representation | NumPy | `algorithms.self_supervised.contrastive_learning.linear_contrastive.LinearContrastive` | Custom NumPy implementation |
| `linear_autoencoder` | Denoising Autoencoder | NumPy | `algorithms.self_supervised.reconstruction.autoencoder.DenoisingAutoencoder` | Custom NumPy implementation |
| `label_propagation` | Label Propagation | scikit-learn | `sklearn.semi_supervised.LabelPropagation` | Native |
| `label_spreading` | Label Spreading | scikit-learn | `sklearn.semi_supervised.LabelSpreading` | Native |
| `self_training` | Self-Training | scikit-learn | `sklearn.semi_supervised.SelfTrainingClassifier` | Native |
| `adaboost_clf` | AdaBoost Classifier | scikit-learn | `sklearn.ensemble.AdaBoostClassifier` | Native |
| `bagging_clf` | Bagging Classifier | scikit-learn | `sklearn.ensemble.BaggingClassifier` | Native |
| `bernoulli_nb` | Bernoulli Naive Bayes | scikit-learn | `sklearn.naive_bayes.BernoulliNB` | Native |
| `categorical_id3` | Categorical ID3 Classifier (multiway) | NumPy, pandas; sklearn estimator API | `algorithms.supervised.classification.categorical_id3.CategoricalID3Classifier` | Custom |
| `categorical_naive_bayes` | Custom Categorical Naive Bayes | NumPy, pandas; sklearn estimator API | `algorithms.supervised.classification.categorical_naive_bayes.CategoricalNaiveBayes` | Custom |
| `categorical_nb` | Categorical Naive Bayes (scikit-learn) | scikit-learn | `sklearn.naive_bayes.CategoricalNB` | Native |
| `complement_nb` | Complement Naive Bayes | scikit-learn | `sklearn.naive_bayes.ComplementNB` | Native |
| `decision_tree_clf` | CART-Style Decision Tree Classifier | scikit-learn | `sklearn.tree.DecisionTreeClassifier` | Native |
| `decision_tree_id3` | CART Decision Tree Classifier (entropy; legacy alias) | scikit-learn | `sklearn.tree.DecisionTreeClassifier` | Native alias (CART entropy; not ID3) |
| `dummy_clf` | Dummy Classifier | scikit-learn | `sklearn.dummy.DummyClassifier` | Native |
| `extra_trees_clf` | Extra Trees Classifier | scikit-learn | `sklearn.ensemble.ExtraTreesClassifier` | Native |
| `gradient_boosting_clf` | Gradient Boosting Classifier | scikit-learn | `sklearn.ensemble.GradientBoostingClassifier` | Native |
| `hist_gradient_boosting_clf` | Histogram Gradient Boosting Classifier | scikit-learn | `sklearn.ensemble.HistGradientBoostingClassifier` | Native |
| `knn` | K-Nearest Neighbors Classifier | scikit-learn | `sklearn.neighbors.KNeighborsClassifier` | Native |
| `lda` | Linear Discriminant Analysis | scikit-learn | `sklearn.discriminant_analysis.LinearDiscriminantAnalysis` | Native |
| `linear_svc` | Linear SVM Classifier | scikit-learn | `sklearn.svm.LinearSVC` | Native |
| `logistic_regression` | Logistic Regression | scikit-learn | `sklearn.linear_model.LogisticRegression` | Native |
| `mlp_clf` | Multi-layer Perceptron Classifier | scikit-learn | `sklearn.neural_network.MLPClassifier` | Native |
| `multinomial_nb` | Multinomial Naive Bayes | scikit-learn | `sklearn.naive_bayes.MultinomialNB` | Native |
| `naive_bayes` | Gaussian Naive Bayes | scikit-learn | `sklearn.naive_bayes.GaussianNB` | Native |
| `nu_svc` | Nu-Support Vector Classifier | scikit-learn | `sklearn.svm.NuSVC` | Native |
| `qda` | Quadratic Discriminant Analysis | scikit-learn | `sklearn.discriminant_analysis.QuadraticDiscriminantAnalysis` | Native |
| `random_forest_clf` | Random Forest | scikit-learn | `sklearn.ensemble.RandomForestClassifier` | Native |
| `sgd_clf` | SGD Classifier | scikit-learn | `sklearn.linear_model.SGDClassifier` | Native |
| `stacking_clf` | Stacking Classifier | scikit-learn | `sklearn.ensemble.StackingClassifier (LogisticRegression, ExtraTreesClassifier, GaussianNB)` | Native composite |
| `svm` | Support Vector Classifier (SVC) | scikit-learn | `sklearn.svm.SVC` | Native |
| `voting_clf` | Voting Classifier | scikit-learn | `sklearn.ensemble.VotingClassifier (LogisticRegression, ExtraTreesClassifier, GaussianNB)` | Native composite |
| `adaboost_reg` | AdaBoost Regressor | scikit-learn | `sklearn.ensemble.AdaBoostRegressor` | Native |
| `bagging_reg` | Bagging Regressor | scikit-learn | `sklearn.ensemble.BaggingRegressor` | Native |
| `bayesian_ridge` | Bayesian Ridge Regression | scikit-learn | `sklearn.linear_model.BayesianRidge` | Native |
| `decision_tree_reg` | Decision Tree Regressor | scikit-learn | `sklearn.tree.DecisionTreeRegressor` | Native |
| `dummy_reg` | Dummy Regressor | scikit-learn | `sklearn.dummy.DummyRegressor` | Native |
| `elastic_net` | Elastic Net Regression | scikit-learn | `sklearn.linear_model.ElasticNet` | Native |
| `extra_trees_reg` | Extra Trees Regressor | scikit-learn | `sklearn.ensemble.ExtraTreesRegressor` | Native |
| `gradient_boosting_reg` | Gradient Boosting Regressor | scikit-learn | `sklearn.ensemble.GradientBoostingRegressor` | Native |
| `hist_gradient_boosting_reg` | Histogram Gradient Boosting Regressor | scikit-learn | `sklearn.ensemble.HistGradientBoostingRegressor` | Native |
| `huber_reg` | Huber Regression | scikit-learn | `sklearn.linear_model.HuberRegressor` | Native |
| `knn_reg` | K-Nearest Neighbors Regressor | scikit-learn | `sklearn.neighbors.KNeighborsRegressor` | Native |
| `lasso` | Lasso Regression | scikit-learn | `sklearn.linear_model.Lasso` | Native |
| `linear_regression` | Linear Regression | scikit-learn | `sklearn.linear_model.LinearRegression` | Native |
| `linear_svr` | Linear Support Vector Regressor | scikit-learn | `sklearn.svm.LinearSVR` | Native |
| `mlp_reg` | Multi-layer Perceptron Regressor | scikit-learn | `sklearn.neural_network.MLPRegressor` | Native |
| `nu_svr` | Nu-Support Vector Regressor | scikit-learn | `sklearn.svm.NuSVR` | Native |
| `polynomial_reg` | Polynomial Regression | scikit-learn | `sklearn.pipeline.Pipeline: sklearn.preprocessing.PolynomialFeatures + sklearn.linear_model.LinearRegression` | Native composition |
| `random_forest_reg` | Random Forest Regressor | scikit-learn | `sklearn.ensemble.RandomForestRegressor` | Native |
| `ridge_regression` | Ridge Regression | scikit-learn | `sklearn.linear_model.Ridge` | Native |
| `sgd_reg` | SGD Regressor | scikit-learn | `sklearn.linear_model.SGDRegressor` | Native |
| `stacking_reg` | Stacking Regressor | scikit-learn | `sklearn.ensemble.StackingRegressor (Ridge, ExtraTreesRegressor, KNeighborsRegressor)` | Native composite |
| `svr` | Support Vector Regressor | scikit-learn | `sklearn.svm.SVR` | Native |
| `voting_reg` | Voting Regressor | scikit-learn | `sklearn.ensemble.VotingRegressor (Ridge, ExtraTreesRegressor, KNeighborsRegressor)` | Native composite |
| `isolation_forest` | Isolation Forest | scikit-learn | `sklearn.ensemble.IsolationForest` | Native |
| `local_outlier_factor` | Local Outlier Factor | scikit-learn | `sklearn.neighbors.LocalOutlierFactor` | Native |
| `one_class_svm` | One-Class SVM | scikit-learn | `sklearn.svm.OneClassSVM` | Native |
| `agglomerative` | Agglomerative Clustering | scikit-learn | `sklearn.cluster.AgglomerativeClustering` | Native |
| `bayesian_gaussian_mixture` | Bayesian Gaussian Mixture | scikit-learn | `sklearn.mixture.BayesianGaussianMixture` | Native |
| `birch` | BIRCH | scikit-learn | `sklearn.cluster.Birch` | Native |
| `dbscan` | DBSCAN | scikit-learn | `sklearn.cluster.DBSCAN` | Native |
| `gaussian_mixture` | Gaussian Mixture | scikit-learn | `sklearn.mixture.GaussianMixture` | Native |
| `hdbscan` | HDBSCAN | scikit-learn | `sklearn.cluster.HDBSCAN` | Native |
| `kmeans` | K-Means | scikit-learn | `sklearn.cluster.KMeans` | Native |
| `mean_shift` | Mean Shift | scikit-learn | `sklearn.cluster.MeanShift` | Native |
| `minibatch_kmeans` | Mini-Batch K-Means | scikit-learn | `sklearn.cluster.MiniBatchKMeans` | Native |
| `optics` | OPTICS | scikit-learn | `sklearn.cluster.OPTICS` | Native |
| `spectral_clustering` | Spectral Clustering | scikit-learn | `sklearn.cluster.SpectralClustering` | Native |
| `fast_ica` | Fast ICA | scikit-learn | `sklearn.decomposition.FastICA` | Native |
| `kernel_pca` | Kernel PCA | scikit-learn | `sklearn.decomposition.KernelPCA` | Native |
| `nmf` | Non-negative Matrix Factorization | scikit-learn | `sklearn.decomposition.NMF` | Native |
| `pca` | PCA | scikit-learn | `sklearn.decomposition.PCA` | Native |
| `truncated_svd` | Truncated SVD | scikit-learn | `sklearn.decomposition.TruncatedSVD` | Native |
| `tsne` | t-SNE | scikit-learn | `sklearn.manifold.TSNE` | Native |

### Dependencies and tested versions

Declared in `requirements.txt`: Flask, NumPy, pandas, scikit-learn, SciPy, and openpyxl. SciPy is directly imported by `benchmark.py`, `core/unsupervised.py`, and `core/common/optimization.py`; it is now explicitly declared with `>=1.6,<2.0`. The tested scikit-learn 1.10.0 installation requires SciPy `>=1.12.0`, which is satisfied by the resolved environment.

Installed versions: scikit-learn 1.10.0, NumPy 2.5.5, pandas 3.1.2, Flask 3.1.3, SciPy 1.18.1, and openpyxl 3.1.5. Requirements allow scikit-learn `>=1.4,<2.0`; only 1.10.0 was exercised. Compatibility across every allowed version was not verified, and estimator APIs can change between versions.

Finalization changes: explicit SciPy declaration, complete discovery provenance, UI display, and associated Python/JavaScript assertions.

### Finalization checklist

- [x] All documented Phase 2 parameter requirements implemented; limitations above are intentionally unexposed settings, not incomplete requirements.
- [x] Stable IDs/defaults and existing parameter request behavior preserved.
- [x] All 77 discovered algorithms provide library, module, class, and native/custom metadata via the existing discovery response.
- [x] Existing UI surfaces that show algorithm details render the provenance from that same response.
- [x] SciPy explicitly declared; no new runtime dependency or HTTP endpoint/request added.
- [x] Final Python regression suite: `\.venv\Scripts\python.exe -m unittest discover -s tests -q` — 174 passed, 0 failed, 0 skipped, 0 errors.
- [x] Final JavaScript regression suite: `node --test tests/*.test.mjs` — 38 passed, 0 failed, 0 skipped, 0 cancelled.

