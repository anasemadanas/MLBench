# MLBench Orange workflows

Generated for the installed Orange Data Mining **3.40.0** environment. The folder contains one workflow for each of MLBench's 9 supervised classification algorithms and 4 supervised regression algorithms, plus shared comparison workflows.

## Open and run

1. Start Orange Canvas and open a workflow from `Classification`, `Regression`, or `Comparison`.
2. In **Choose dataset** (the File widget), browse to your CSV, XLSX, or other format supported by Orange. No dataset path is saved in the workflow.
3. Open **Set target and features** (Select Columns). Move the intended label to **Target** for classification or regression, and keep predictors in **Features**. Exclude ID fields and leakage columns.
4. The comparison workflow evaluates all listed learners together. Individual workflows evaluate the selected learner and include a row-level Predictions branch.
5. Open **Test and Score** to inspect metrics. The workflows use shuffled 5-fold cross-validation; classification is stratified. Choose metrics in that widget as needed. Evaluation Results feed the diagnostic widgets.

Preprocess has Orange's Impute and Normalize steps configured and emits a Preprocessor object into Test and Score. Orange then fits preprocessing within each training fold, which avoids fitting imputation and normalization on held-out rows. Select Columns forwards the chosen target and predictors to both evaluation and inspection widgets.

## Metrics and visualization

Orange 3.40.0's scorer list includes classification AUC, accuracy (CA), F1, precision, recall, MCC, specificity, and log loss; regression MSE, RMSE, MAE, MAPE, sMAPE, R², and CVRMSE. Confusion Matrix and ROC Analysis are connected for classification; Calibration Plot and Lift Curve receive the same evaluation results. Orange 3.40.0 has no built-in Precision–Recall Curve or generic Performance Curve widget. Lift Curve is included but is not a Precision–Recall curve.

Scatter Plot is connected through the feature-list signal to explore selected feature relationships. Predictions shows row-level outputs using Orange's learner implementation; its implementation can differ from MLBench as described in `Model_Mapping.md`.

## Presentation suggestions

- Begin with `Comparison/All_Classification_Models.ows` or `Comparison/All_Regression_Models.ows` for a shared comparison.
- Open an individual workflow to explain the learner and its prediction branch.
- Use `Confusion Matrix` and `ROC Analysis` for classification errors and discrimination; use `Calibration Plot` to discuss probability quality. For regression, inspect prediction rows and feature relationships alongside the score table.
- State the Orange/MLBench differences in `Model_Mapping.md` when presenting exact algorithm equivalence or metric values.

## Important limits

The MLBench benchmark supports holdout, K-fold, stratified K-fold, repeated random split, and repeated K-fold. Orange Test and Score is configured here for 5-fold CV (stratified for classification); the UI does not expose the MLBench seed through this workflow format, so fold assignments and scores need not match exactly. Orange's learners also have different defaults, preprocessing, and algorithm implementations. The two categorical-only MLBench algorithms have no exact native Orange counterpart. No add-ons or dependencies were installed.
