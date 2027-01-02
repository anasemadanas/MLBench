# MLBench Expansion Progress

## Implemented

- [x] Native Naive Bayes variants, Random Forest/Extra Trees, Logistic Regression solvers and regularization, SVM variants/kernels, CART controls, KNN classification/regression, Polynomial Regression, Bagging/Boosting/Voting/Stacking, and MLPClassifier/MLPRegressor.
- [x] Retained estimator defaults and per-estimator preprocessing behavior. Added parameter validation and version compatibility for the installed scikit-learn API.
- [x] Native clustering, dimensionality reduction, and anomaly detection estimators remain available.
- [x] Added K-Fold, Stratified K-Fold, Repeated K-Fold, Group K-Fold, Stratified Group K-Fold, ShuffleSplit, StratifiedShuffleSplit, GroupShuffleSplit, TimeSeriesSplit, Leave-One-Out, Leave-P-Out, Leave-One-Group-Out, Leave-P-Groups-Out, PredefinedSplit, holdout, and external test evaluation.
- [x] Added GridSearchCV, RandomizedSearchCV, HalvingGridSearchCV, and HalvingRandomSearchCV, nested inside outer evaluation folds. Search is bounded to 100 candidates and 2,000 estimated fits per model.
- [x] Preprocessing options include numeric/categorical imputation, scaling, and one-hot/ordinal encoding. Settings fit inside training folds and inner search pipelines; the default remains per-estimator behavior.
- [x] Feature selection includes VarianceThreshold and SelectKBest with F statistics or mutual information. It fits inside outer folds and inner search pipelines.
- [x] Classification metrics include accuracy, macro/micro/weighted/binary P/R/F1, ROC AUC, average precision, log loss, Brier score, top-3 accuracy, balanced accuracy, Cohen's kappa, MCC, Hamming loss, and Jaccard.
- [x] Regression metrics include R², MAE/MSE/RMSE, zero-excluding MAPE, scikit-learn MAPE, median absolute error, max error, explained variance, pinball loss, and MSLE when targets/predictions are nonnegative.
- [x] Clustering reference metrics include ARI, NMI, homogeneity, completeness, V-measure, and Fowlkes-Mallows. Reference labels are excluded from clustering features.
- [x] Added native class-weight controls where supported and balanced evaluation metrics. No resampling dependency was added.
- [x] Added opt-in, bounded permutation importance on held-out folds and retained tree/forest visualizations.
- [x] Dataset preview now displays descriptive summaries and a compact numeric histogram.
- [x] Results record Python, NumPy, pandas, and scikit-learn versions and the configured random seed.
- [x] No dependencies were added.

## Verification

Environment: `C:\Users\D4RK\AppData\Local\MLBench-phase1-venv` (repository requirements installed; scikit-learn 1.10.0).

- Discovery: 77 algorithms; 0 metadata diagnostics.
- Operational smoke runs: all 27 built-in classifiers and 23 regressors succeeded on deterministic synthetic data. Earlier unsupervised smoke runs covered 11 clustering, 6 dimensionality-reduction, and 3 anomaly-detection estimators.
- Targeted suite: `tests.test_evaluation_configuration`, `tests.test_four_paradigms`, `tests.test_upload_flow`, and `tests.test_native_estimator_extensions` — 57 passed.
- Full suite: `python -m unittest discover -s tests` — 153 passed, 0 failed, 0 errors, 0 skipped.
- Python compilation, JavaScript syntax checks, and `git diff --check` passed.

## Remaining Limitations

- Class imbalance handling uses estimator class weights and balanced metrics. Resampling is not included because it requires a non-scikit-learn dependency.
- Permutation importance runs serially for three repeats on up to 300 held-out rows and 200 transformed features. Tuned pipelines report that feature-name mappings are unavailable for this calculation.
- Top-level feature selection is unavailable for Stacking because each base learner owns a preprocessing pipeline.
- Stacking is rejected with TimeSeriesSplit because sklearn stacking requires complete inner out-of-fold predictions. For group evaluation, stacking uses group-disjoint inner folds.
- `requirements.txt` remains the dependency manifest; a locked dependency set was not added. Wasmer compatibility remains unverified because the repository has no Wasmer manifest or deployment pipeline.
