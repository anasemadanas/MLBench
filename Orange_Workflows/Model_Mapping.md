# MLBench to Orange model mapping

Environment checked: Orange 3.40.0. All Orange widgets below are available in that installation. These mappings are demonstrations and compatible native approximations where noted; they do not imply numeric equivalence with MLBench.

## Shared preprocessing and evaluation

| Concern | MLBench | Orange workflow |
|---|---|---|
| Missing values | Numeric median imputation; categorical most-frequent imputation | Orange Impute step in Preprocess; Orange's per-variable defaults can differ from MLBench |
| Categorical features | One-hot encoding with unknown categories ignored | Orange learners handle discrete features through Orange's own transformations; not an exact one-hot pipeline match |
| Scaling | StandardScaler for KNN, Logistic Regression, SVM, Gaussian/Categorical NB; otherwise no scaling | Orange Normalize step is shared before Test and Score to provide a fold-fitted normalized feature matrix. Orange's normalization formula and shared scope differ from MLBench's per-model StandardScaler choices |
| Validation default | 5 folds; classification StratifiedKFold; shuffle=True; default random_state=42 | Orange Test and Score: shuffled 5-fold CV; classification stratification enabled. Orange does not expose MLBench's seed in this workflow setup |
| Other evaluation choices | Holdout (default test fraction 0.2), K-fold, Stratified K-fold, repeated random split, repeated K-fold; user-selected seed | User can change Test and Score sampling mode. Repeated methods, exact seed, row sampling, and identical split reproduction are not configured |
| Metrics | Classification: accuracy, precision, recall, F1, AUC, MCC. Regression: R², RMSE, MAE, MSE, MAPE | Orange 3.40.0 exposes these requested metrics in Test and Score, including MCC and MAPE. It also provides specificity, log loss, sMAPE, and CVRMSE. Confusion Matrix and ROC are separate connected views |

## Classification

| MLBench algorithm | MLBench configuration | Orange widget | Compatibility notes |
|---|---|---|---|
| Categorical ID3 (entropy, multiway) | Native multiway categorical ID3; no hyperparameters | Tree | Not exact: Orange Tree is a general tree learner, not MLBench's categorical-only multiway ID3 |
| Categorical Naive Bayes (Laplace) | `alpha=1.0`; categorical-only; scaled preprocessing flag is enabled in factory | Naive Bayes | Not exact: Orange's Naive Bayes is not the same categorical-only estimator, and Laplace alpha is not matched |
| Decision Tree (scikit-learn) | `criterion="gini"`; random_state=42 | Tree | Orange tree implementation and defaults differ; no seed parity asserted |
| Decision Tree (Entropy criterion; sklearn) | Entropy criterion; random_state=42 | Tree | Orange Tree's entropy option is an approximation; tree growth behavior differs |
| K-Nearest Neighbors | `n_neighbors=5`; scale numeric features | kNN | Orange's neighborhood metric, weighting, and preprocessing defaults may differ |
| Logistic Regression | scikit-learn default solver/regularization, `max_iter=2000`; scale numeric features | Logistic Regression | Orange implementation and regularization defaults differ |
| Gaussian Naive Bayes | scikit-learn GaussianNB; scale numeric features | Naive Bayes | Orange Naive Bayes handles discrete and continuous features; not guaranteed to be GaussianNB-equivalent |
| Random Forest | 200 trees; random_state=42; n_jobs=-1 | Random Forest | Tune Orange's tree count and other controls to approximate; split/seed behavior differs |
| SVM (RBF) | RBF SVC defaults; scale numeric features | SVM | Orange SVM defaults and probability configuration can differ; evaluation AUC depends on available probabilities |

## Regression

| MLBench algorithm | MLBench configuration | Orange widget | Compatibility notes |
|---|---|---|---|
| Decision Tree Regressor | scikit-learn defaults; random_state=42 | Tree | Orange tree behavior/defaults differ |
| Linear Regression | Ordinary least squares | Linear Regression | Similar model family; preprocessing/solver details differ |
| Random Forest Regressor | 200 trees; random_state=42; n_jobs=-1 | Random Forest | Tune tree count; Orange defaults, randomization, and implementation differ |
| Ridge Regression | `alpha=1.0`; scale numeric features | Linear Regression | No Ridge learner is included in the checked core widgets. This workflow maps to Linear Regression and is **not** a Ridge implementation. It is explicitly marked as a compatibility limitation, not a substitute claim |

## Unsupported exact matches

Orange 3.40.0 does not provide a native categorical-only multiway ID3 or a categorical Naive Bayes widget with the MLBench alpha interface. It also has no built-in Precision–Recall Curve or generic Performance Curve widget. The installed widgets include Lift Curve, which is a distinct diagnostic. No custom Python Script learner was inserted and no add-on/dependency was installed; these workflows therefore expose the available native widgets and document approximations rather than silently substituting an algorithm.
