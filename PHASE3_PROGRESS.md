# MLBench Phase 3 Progress

## Status

Phase 3 evaluation and optimization work is complete within the limitations below. Phase 1, Phase 2, dataset caching, workload limits, and existing request paths remain in place. No new dependency, endpoint, or algorithm was added.

## Verified evaluation behavior

- The backend generates outer split indices once before iterating selected estimators. Algorithms in the same run therefore use identical outer train/test rows.
- Group splitters keep groups disjoint. TimeSeriesSplit consumes rows after stable chronological sorting by the assigned time column; inner search uses TimeSeriesSplit with the configured gap as well.
- Preprocessing and feature selection stay inside each outer training fold. Search uses a scikit-learn Pipeline, so preprocessing and selection are refit inside each inner training fold and again for the chosen outer-fold estimator.
- GridSearchCV, RandomizedSearchCV, HalvingGridSearchCV, and HalvingRandomSearchCV remain native scikit-learn implementations with `n_jobs=1` for the search layer and refit enabled inside each outer training fold.
- Inner CV now rejects insufficient training rows/classes/groups and invalid time-series gap/fold combinations before fitting. ROC AUC search rejects binary-only scoring on multiclass targets and validates that each required inner validation partition contains the target classes. Regression scorers that require non-negative or strictly positive targets validate that domain before fitting.
- Unknown scorers and scorers for the wrong learning task are rejected before fitting. Existing random-state propagation for outer splitters and randomized searches remains unchanged.

## Completed fixes

- Replaced the successive-halving estimate based on `log2` with the candidate schedule used by scikit-learn's default factor-three halving search. Estimates now include every candidate's inner-CV fits and the final refit in each outer fold.
- Workload estimates account for underlying estimator work in tree ensembles, voting, and stacking. Stacking includes its base estimator out-of-fold fits, full-data base fits, and final estimator fit. Both per-model and aggregate limits use these fit units.
- Removed nested parallelism from Voting and Stacking: their Extra Trees members run serially while the outer composite can parallelize its independent estimator work. Search itself remains serial, preventing search-by-estimator worker multiplication.
- Added a local UI workload estimate that updates with selected algorithms, split/search settings, and parameter controls without making a request. The benchmark response also records `estimated_fit_units`.
- Added direct comparison coverage for time-series nested Grid Search against `GridSearchCV` and `TimeSeriesSplit` on identical outer and inner folds.

## Remaining limitations

- `estimated_fit_units` counts underlying estimator fits, not wall-clock time, peak memory, or iteration cost within an individual fit (for example, MLP epochs). Dataset shape, sparse/dense expansion, CPU count, and convergence still affect actual runtime.
- The browser cannot inspect full group or predefined-split columns without uploading/reparsing data. Its displayed estimate uses a row-count upper bound for Leave-Group-Out and Predefined Split methods; the server computes/enforces the actual workload before training.
- Local estimates are guidance. Backend candidate, per-model, and aggregate limits are authoritative.
- Only the installed scikit-learn version was exercised. The project allows a version range, so compatibility across every allowed release is not established.

## Verification

Environment: repository `.venv`, scikit-learn 1.10.0, SciPy 1.18.1, NumPy 2.5.5, pandas 3.1.2.

- Targeted Python evaluation/performance tests: 56 passed, 0 failed, 0 errors; final focused checks for all new validation and workload cases: 8 passed, 0 failed.
- Targeted local workload estimator tests: 3 passed, 0 failed.
- Final complete Python regression suite: 182 passed, 0 failed, 0 skipped, 0 errors (`python -m unittest discover -s tests -q`).
- Final complete JavaScript regression suite: 41 passed, 0 failed, 0 skipped, 0 cancelled (`node --test tests/*.test.mjs`).

## Checklist

- [x] Shared outer evaluation folds and fold-local preprocessing/feature selection retained.
- [x] Native inner CV splitters preserve group isolation and chronological ordering.
- [x] Search scoring and dataset-dependent inner-fold constraints validated before fitting.
- [x] Successive-halving, refit, tree-ensemble, voting, and stacking work included in limits.
- [x] Composite parallelism bounded to one active job layer.
- [x] Local workload estimate remains client-side and uses no additional HTTP request.
- [x] Final full Python and JavaScript regression suites.
