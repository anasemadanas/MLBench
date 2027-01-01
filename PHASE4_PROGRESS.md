# MLBench Phase 4 Progress

## Status

Phase 4 metric and visualization work is complete. No new endpoint, dependency, estimator, or model fitting path was introduced.

## Metric review and corrections

- Classification point metrics use `sklearn.metrics` with explicit binary positive-class selection and `zero_division=0`; macro, micro, weighted, and binary averaging remain distinct. Multiclass AUC uses probability-aligned weighted one-vs-rest scores. AUC and score metrics remain unavailable (`null`) when the estimator does not provide usable scores or an evaluation fold cannot define them.
- Regression metrics were checked against direct `sklearn.metrics` calls. `mape` is the app's percent-valued variant, excluding zero targets and reporting the excluded count; `mean_absolute_percentage_error` retains sklearn's ratio-valued definition. MSLE remains unavailable outside its non-negative domain.
- Undefined Cohen's kappa is now emitted as `null` instead of a non-finite JSON number. Per-class precision/recall/F1 explicitly use `zero_division=0`.
- Clustering internal scores (silhouette, Davies-Bouldin, Calinski-Harabasz) and optional reference-label agreement scores are calculated with sklearn. Anomaly detection reports counts/fraction and, when reference labels are supplied, label-agreement metrics; it does not invent a positive ground-truth anomaly class.
- Existing confusion matrix labels/order and hard-count semantics are unchanged.
- Cross-validation views now show each fold and a population mean ± SD over available fold scores. This remains distinct from the overall pooled out-of-fold metric. Repeated evaluations continue to show repeat-level mean and SD.

## Visualization work

- Fixed binary ROC, precision-recall, and calibration charts to use the configured positive class rather than assuming the second displayed class is positive. Multiclass probability charts use one-vs-rest class columns aligned by label.
- Added client-rendered precision-recall curves and ten-bin uniform calibration curves from already-retained prediction probabilities. Diagnostics sample at most 2,000 rows per class. These are descriptive curves and do not trigger probability calibration or model fitting.
- Replaced the supervised regression detail's sample-order line graph with an Actual vs Predicted scatter plot (including the identity reference) and a Residuals vs Predicted scatter plot (including the zero reference). It uses the retained prediction rows, capped at 500.
- Added a cross-validation score distribution chart and fold mean ± SD to the report. Existing comparison charts and confusion matrix tables remain available.
- Report charts are collapsed until opened and export to SVG or PNG in the browser. Chart interactions use existing report data and make no request or training call. Existing lazy tree artifact loading remains unchanged.

## Limitations

- Probability-based ROC, precision-recall, and calibration charts are unavailable when row-level scores were not retained (for example, debug details are disabled or the estimator has no score method). The reported metric values remain available where computable.
- Calibration is estimated from existing scores with uniform bins; no calibration model is fitted.
- Learning/convergence curves are not generated because the current evaluation results do not retain per-iteration training histories. Creating them would require additional training, which Phase 4 forbids.
- Regression diagnostic details are bounded to 500 rows; probability diagnostic curves use at most 2,000 deterministic row samples per class for rendering.
- Browser PNG export depends on the browser's local SVG-to-canvas support.

## Verification

- Direct sklearn reference assertions cover classification averaging, selected-positive binary AUC/Brier, multiclass weighted OVR AUC, regression metrics, and clustering internal scores.
- Targeted Python checks after correcting a fixture that initially used inconsistent debug-detail settings: 3 passed, 0 failed across regression metric references, non-finite metric handling, and clustering metric references.
- Targeted JavaScript chart/report checks: 13 passed, 0 failed, 0 skipped, 0 cancelled. Modified JavaScript modules passed `node --check`.
- Final complete Python regression suite: 183 passed, 0 failed, 0 skipped, 0 errors (`python -m unittest discover -s tests -q`).
- Final complete JavaScript regression suite: 43 passed, 0 failed, 0 skipped, 0 cancelled (`node --test tests/*.test.mjs`).

## Checklist

- [x] Validate existing classification, regression, clustering, and anomaly metrics and undefined values.
- [x] Compare supported metric calculations to sklearn references.
- [x] Preserve fold-level results and add available-fold mean/SD summaries.
- [x] Add missing classification probability diagnostics and correct positive-class orientation.
- [x] Add scatter-based actual/predicted and residual charts and cross-validation score distribution.
- [x] Keep report chart rendering and SVG/PNG exports client-side without additional requests or fits.
- [x] Avoid learning curves that would need new fitting or retained training histories.
- [x] Run the final complete Python and JavaScript regression suites and record results.
