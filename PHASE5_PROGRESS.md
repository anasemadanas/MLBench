# MLBench Phase 5 Progress

## Status

Phase 5 preprocessing and feature selection work is complete. Existing defaults, stable algorithm IDs, performance controls, dataset reuse, API shape, and fold-local evaluation behavior are preserved. Configuration changes are read and estimated in the browser; they do not issue requests.

## Implemented

- Scaling options now cover StandardScaler, MinMaxScaler, RobustScaler, and MaxAbsScaler, while `auto` and `none` remain supported.
- Numeric missing-value strategies cover mean, median, most frequent, constant zero, bounded KNN, and bounded IterativeImputer. Categorical strategies retain most-frequent and constant-missing behavior. Infinite numeric values become missing values before imputation.
- Encoding supports one-hot, ordinal with an explicit unknown value, and scikit-learn TargetEncoder. Target encoding uses internal cross-fitting for training rows and is rejected for group/time split modes. Its CV count is checked against the smallest applicable training fold/class count before fitting. The implementation selects the TargetEncoder constructor supported by the installed scikit-learn API.
- Numeric discretization supports uniform, quantile, and k-means KBinsDiscretizer strategies, with bounded bin counts and fixed random state.
- Feature selection supports VarianceThreshold, SelectKBest, SelectPercentile, F statistics or mutual information, and opt-in SelectFromModel and RFE. Classification/regression scoring is task-specific. Model-based selection uses 32 bounded ExtraTrees; RFE is limited to 200 input features and bounded step fractions.
- Feature names are carried from the fitted ColumnTransformer through selection into fold results. One-hot unknown categories are ignored; ordinal unknown categories map to -1. Sparse outputs remain sparse, and one-hot expansion is checked against the 20,000-feature cap before encoder fitting.
- KNN imputation is limited to 2,500 rows and 100 million estimated distance-feature operations per fit. Iterative imputation is limited to 200 million estimated operations per fit. Combined preprocessing work across splits/search is capped at 5,000 million estimated units.
- Feature-selection fit work and expensive preprocessing are included in backend workload limits and local frontend estimates. Parameter controls only update local UI state and workload estimates.

## Scientific correctness and verification

- Preprocessing and feature selection remain inside each training fold. Search uses a Pipeline so inner CV refits transformations and selectors exclusively on each inner training partition. No validation or held-out data is used to fit learned transforms.
- Group/time-aware split behavior is preserved; target encoding is rejected for group and chronological evaluation because its internal cross-fitting splitter cannot preserve those constraints.
- Direct comparisons against scikit-learn passed for all four scalers, KNN and iterative imputation, all three discretization strategies, target-encoder cross-fitted outputs, and F/MI feature-selection support. Sparse output, unseen categories, transformed feature names, caps, and invalid target-encoder CV were also exercised.
- Tested environment: scikit-learn 1.10.0, pandas 3.1.2, NumPy 2.5.5. No dependency was added.
- Final regression suite: Python unittest **194 passed, 0 failed, 0 errors, 0 skipped**; JavaScript Node tests **45 passed, 0 failed, 0 skipped**.

## Limitations

- Workload figures are bounded estimates, not wall-clock predictions. Iterative imputation's cubic feature term and target-encoding/discretization estimates are conservative approximations.
- scikit-learn 1.10 emits deprecation warnings for TargetEncoder's `shuffle` and `random_state` parameters; the code switches to an explicit splitter when that constructor API removes those parameters. The tested 1.10 run succeeds.
- SelectFromModel and RFE are deliberately opt-in and capped. Target encoding is intentionally unavailable with group or time-series evaluation. Constant numeric imputation uses zero and categorical constant imputation uses the `missing` token.
- Feature-name metadata follows the transformed columns available from scikit-learn. Estimators that bypass MLBench-managed preprocessing retain their existing input behavior and cannot use the shared selector pipeline.
