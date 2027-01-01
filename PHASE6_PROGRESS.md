# MLBench Phase 6 Progress

## Status

Data Explorer and estimator explainability work is complete. Existing preview and benchmark endpoints are reused; no endpoint or dependency was added. Exploration settings, sorting, filtering, chart rendering, and exports are browser-local.

## Data Explorer

- Extended the existing dataset preview response with finite numeric histogram bin bounds/counts, quartiles and 1.5×IQR outlier counts, missing ratios, categorical top-20 distributions, class count/imbalance summaries, and a fixed-seed numeric sample.
- The additional sample contains at most 300 rows and the first 20 numeric columns. The existing response still includes the original five-row preview. High-cardinality class summaries above 10,000 distinct values are explicitly unavailable instead of aggregating an unbounded distribution.
- The collapsed Data Explorer renders on open from the existing preview object. It provides numeric histograms, box plots, categorical and class distributions, scatter plots, and a Pearson correlation matrix bounded to 20 features. Scatter/correlation views identify the bounded sample and state that correlation does not imply causation.
- Column type, missing ratio, and unique count are shown in a locally filterable and sortable table. Summary JSON/CSV and chart SVG/PNG downloads are generated in the browser. These interactions do not upload data, call an API, or train a model.

## Explainability

- Each already-fitted outer-fold estimator is inspected for native `feature_importances_` and linear `coef_`; the fitted estimator is not refit or retained. Pipeline estimator coefficients/importance use the fitted preprocessor and selector's transformed feature names.
- Linear binary classifier coefficients map to `classes_[1]`; multiclass coefficients map by estimator class order. Output is distinguished from native estimator importance and from held-out permutation importance. Results are aggregated by transformed feature name, retaining at most 50 candidates per fold and reporting the top 20.
- Existing permutation importance remains opt-in, uses held-out rows, a maximum of 300 rows per fold, at most 200 transformed features, three repeats, and one worker. Its estimated prediction-evaluation workload is included in the server's 50-million aggregate limit and the local frontend estimate. Tuned pipelines continue to report permutation importance as unavailable rather than refitting.
- Selected feature names are retained up to 100 per fold with total/truncation metadata and displayed in the report. Existing tree visualizations continue to use retained fitted-fold artifacts; forest importance payloads are capped at 100 features.
- Partial dependence remains unavailable because the app does not retain the fitted estimator needed to compute it; no model is retained or retrained solely for that view.

## Verification

- Backend tests cover preview statistics, outlier and class distribution counts, bounded sample shape, transformed coefficient mapping against direct scikit-learn fold fits, native forest importance, permutation work limits, and selected-feature reporting.
- Browser-side tests cover local explorer rendering, sample/correlation labels, filtering/sorting, local JSON/CSV export data, report explanation labels, and the absence of fetch/training dependencies in the explorer renderer.
- Final complete regression run: Python unittest **199 passed, 0 failed, 0 errors, 0 skipped**; JavaScript Node tests **50 passed, 0 failed, 0 skipped**.

## Remaining limitations

- Scatter and correlation use the bounded numeric sample; correlation is Pearson correlation, not a causal or adjusted effect. Histograms and summary statistics use the full dataset at preview time.
- Class distributions are exact only through 10,000 unique values; larger cardinalities are marked unavailable to keep preview aggregation bounded.
- Native and coefficient summaries include up to 50 candidate features per fold and display at most 20 aggregated features. Coefficient magnitudes depend on feature scaling and should not be interpreted as causal effects.
- Permutation workload is an estimate based on scoring calls and sample sizes, not a wall-clock prediction. Search-tuned estimators do not receive permutation importance because the current pipeline does not retain a consistent transformed matrix/model context for that calculation.
