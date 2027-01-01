# MLBench dataset library

This is the existing example-data directory used for manually choosing files in MLBench and Orange. MLBench does not automatically scan it, upload files at startup, or maintain a second dataset catalog. Browser dataset discovery remains the saved-upload Dataset Manager (`GET /api/datasets`); its session ownership and expiry are unchanged; the default per-owner dataset count is 10 across supported upload formats. The files documented here are local examples that a user may select and upload.

## Reproducible examples added for Phase 06

The following 20 small synthetic CSVs are generated locally by `generate_examples.py` with NumPy seed **202606**. They contain no third-party observations. Running `python dataset/generate_examples.py` creates missing files and preserves existing files; `--overwrite` regenerates only these named examples. No expected model scores are asserted. No separate data license is declared for these new files.

| File | Rows × columns | Roles and distribution | Purpose and restrictions |
|---|---:|---|---|
| `classification_mixed.csv` | 80 × 5 | `case_id` identifier; `tenure_years`, `monthly_spend` numeric; `department` categorical; `approved` binary target | Mixed-type classifier, encoding, scaling, and kernels; drop `case_id`. |
| `classification_imbalanced.csv` | 100 × 3 | `signal_a`, `signal_b`; `segment`: 90 common / 10 rare | Imbalance, class weights, PR metrics, stratified evaluation. Small rare-class support limits high-fold stratification. |
| `classification_nonlinear.csv` | 100 × 3 | Numeric `arc_x`, `arc_y`; `arc_class`: 50 upper / 50 lower | Nonlinear boundaries and linear-versus-kernel comparisons. |
| `classification_missing.csv` | 64 × 4 | Numeric `measurement_x`, `measurement_y`; categorical `material`; binary `class_label`. Missing values are intentionally present in one numeric and one categorical feature. | Fold-local numeric/categorical imputation and mixed preprocessing. Target is complete. |
| `naive_bayes_nonnegative.csv` | 80 × 9 | Eight non-negative integer count features; balanced `class_label` | Multinomial and Complement NB input domain. No feature values are negative. |
| `bernoulli_nb.csv` | 80 × 9 | Eight 0/1 binary features; balanced `class_label` | Bernoulli NB. Inputs are already binary; do not interpret them as continuous counts. |
| `regression_count_target.csv` | 80 × 3 | Numeric `dose`, `exposure`; non-negative integer `event_count`, including zero | Poisson and non-negative count-target examples. Do not apply Gamma regression because the target may be zero. |
| `regression_zero_target.csv` | 72 × 3 | Numeric `input_level`, categorical `region`; continuous `response` with eight exact zero targets | Quantile and ordinary regression; demonstrates MAPE's zero-target limitation. Do not alter zeros to make percentage metrics finite. |
| `regression_outliers.csv` | 80 × 2 | Numeric `predictor`, `response`; deterministic large residuals at five rows | Huber, RANSAC, Theil–Sen and least-squares comparisons. Outliers are intentional. |
| `evaluation_group_time.csv` | 72 × 4 | `observed_at` timestamp-like ISO date; `site_id` has three groups; `month_index` numeric; `demand` numeric target | Group K-Fold or Time Series Split. Assign **only the applicable** `site_id` group or `observed_at` time role for a run; drop the other auxiliary column. |
| `external_train.csv` / `external_test.csv` | 48 × 4 / 12 × 4 | Matching `sample_id`, `signal`, `group`, `target` schema and order | External regression test example. Drop `sample_id`; train and test target is `target`. |
| `clustering_moons.csv` | 120 × 3 | Numeric `x`, `y`; `reference_cluster`: 60 per moon | Nonlinear cluster geometry; reference labels are evaluation-only and must be excluded from features. |
| `clustering_circles.csv` | 120 × 3 | Numeric `x`, `y`; 60 inner / 60 outer reference labels | Concentric rings for Spectral, DBSCAN and density-based demonstrations; exclude reference label from input. |
| `clustering_variable_density.csv` | 135 × 3 | Numeric `x`, `y`; dense (55), wide (45), small (25), and scattered-noise (10) reference groups | Different density, unequal cluster sizes, and noise. Labels are references, not features. |
| `clustering_hierarchical.csv` | 120 × 4 | Numeric `x`, `y`; broad `broad_group` and four leaf `reference_cluster` labels | Hierarchical cluster structure. Exclude both labels from features; choose one reference column for external comparison. |
| `dimensionality_reduction_nonnegative.csv` | 80 × 12 | Twelve numeric non-negative features generated from three latent factors | NMF, PCA and t-SNE. NMF accepts this file without a non-negativity transform; the other existing reduction file includes negative values. |
| `anomaly_patterns.csv` | 100 × 4 | Numeric `x`, `y`; `anomaly_reference` is 90 normal / 10 anomalous; `reference_kind` distinguishes 5 isolated and 5 clustered anomalies | Multivariate anomaly scores. Both reference columns must be dropped from model features. MLBench's existing score-direction convention is unchanged. |
| `precomputed_kernel_train.csv` | 24 × 26 | `sample_id`, `class_reference` (12 left / 12 right), and 24 `kernel::<train-id>` columns | Finite symmetric PSD RBF Gram matrix with IDs aligned to row order. Set one Kernel sample ID role, target role and Kernel roles; ordinary features/preprocessing are not allowed. |
| `precomputed_kernel_prediction.csv` | 6 × 24 | Six prediction rows and 24 columns in the training reference-ID order | Cross-kernel matrix orientation is **K(test, train)**. Keep the exact `kernel::<train-id>` column names/order. The existing MLBench batch-prediction contract accepts the kernel columns only, so the CSV deliberately has no sample-ID or reference-label columns; generated test-row identity is t00–t05 by file row order. |

## Existing datasets retained

These files predate the Phase 06 generator and were not replaced, renamed, or deleted. The prior README described the six 100-row numeric synthetic examples as seed-42 data, but no corresponding generator was present in this directory; the exact generation process therefore cannot currently be reproduced from source.

| File | Actual contents / roles | Data quality, provenance and intended use |
|---|---|---|
| `classification_binary.csv` | 100 × 7; six numeric features; `approval_status` 50 approved / 50 declined | Existing synthetic binary example; no missing or duplicate full rows observed. Previously documented seed 42; source generator absent. |
| `classification_multiclass.csv` | 100 × 7; six numeric features; `species_group` counts 34 / 34 / 32 | Existing synthetic multiclass example; no missing or duplicate full rows observed. Previously documented seed 42; source generator absent. |
| `regression.csv` | 100 × 7; six numeric features; positive continuous `energy_demand` (observed range 25 to about 685.34) | Existing synthetic regression and positive-target example; no missing or duplicate full rows observed. Previously documented seed 42; source generator absent. |
| `clustering.csv` | 100 × 7; six numeric features; four reference groups of 25 | Existing synthetic clustering example; keep `reference_cluster` out of features. Previously documented seed 42; source generator absent. |
| `dimensionality_reduction.csv` | 100 × 6 numeric features; values include negatives | Existing synthetic PCA/t-SNE/ICA example; not valid as-is for NMF. Previously documented seed 42; source generator absent. |
| `anomaly_detection.csv` | 100 × 7; six numeric features; 92 normal / 8 anomaly-reference labels | Existing synthetic outlier example; exclude `is_anomaly_reference` from input. Previously documented seed 42; source generator absent. |
| `semi_supervised.csv` | 100 × 7; six numeric features; `class_label`: 42 positive, 38 negative, 20 blank/unlabeled | Existing synthetic data; blanks are intentional unlabeled values supported by MLBench. Do not reveal hidden labels or impute the target. |
| `self_supervised.csv` | 100 × 6 numeric features, no target | Existing synthetic numeric pretraining example. A separate evaluation dataset is required for downstream evaluation. |
| `small_dataset.csv` | 20 × 5; numeric age, income and credit score; categorical `dept`; `approved` has 12 Yes / 8 No | Mixed, small classification fixture. No missing values or duplicate rows observed. Source/license and generation method were not recorded. |
| `regression_ready.csv` | 25 × 5; three numeric features, categorical `dept`, numeric `salary_k` target | Small mixed regression example; no missing values observed. Source/license and generation method were not recorded. |
| `data.csv` | 14 × 6 Play Tennis-style rows; `Day` identifier, four categorical predictors, `Decision` 9 Yes / 5 No | Keep `Day` out of features. Provenance and license for this local copy were not recorded; not a large-sample CV fixture. |
| `data.xlsx` | Same 14 × 6 table as `data.csv`; first-sheet name is visibly garbled in this local workbook | Retained Excel parser example. Columns and rows parse; repair of this legacy workbook is out of scope. Provenance/license not recorded. |
| `hotel_bookings.csv` | 119,390 × 32; mixed real-world booking fields; `is_canceled` is a possible classification target | Hotel Booking Demand data from António, de Almeida and Nunes (2019), DOI [10.1016/j.dib.2018.11.126](https://doi.org/10.1016/j.dib.2018.11.126), article states CC BY 4.0. Local file has 129,425 missing cells and 31,994 repeated full rows; these were observed and left untouched, and their intent is not inferred. `company`, `agent`, `children`, and other sparse fields need explicit missing-value handling. `reservation_status` and `reservation_status_date` may leak post-outcome information when predicting cancellation; exclude them for a leakage-safe task. At 16,855,599 bytes it is a retained large example, not a small default demonstration. |
| `hotel_bookings.csv.zip` | Compressed copy of `hotel_bookings.csv` | Retained archive; the contained CSV was verified byte-identical to the uncompressed file. Avoid keeping both in an upload workflow. |
| `reinforcement.json` | GridWorld 4×4, Q-Learning/SARSA, 8 training and 4 evaluation episodes, 30-step cap, seed 42 | Configuration object for the existing RL API, not a tabular dataset. No external environment or algorithm is introduced. |

`dataset/.classification_repro_results.json` is a retained benchmark-result artifact, not an input dataset, and is excluded from the dataset storage totals below. `ALGORITHM_TEST_REPORT.md`, `index.html`, `dashboard.html`, `ml_benchmark.py`, old `.ows` files, `model me.pkcls`, `ml_benchmark_project.rar`, and `hotel_booking_analytic-main.zip` are retained legacy report/application/workflow/model/archive material, not recommended dataset examples. Their contents are not modified by Phase 06.

## Orange Workflows compatibility

The 15 existing `Orange_Workflows/` File widgets use manual file selection; no saved absolute dataset path remains. Users choose targets/features in Select Columns and must exclude IDs and reference labels. Group and timestamp columns need explicit role semantics in MLBench; Orange's current workflows do not encode MLBench's Group K-Fold or exact Time Series Split contract. The special `precomputed_kernel_*.csv` files can be opened as tabular data but are **not** drop-in inputs to the existing Orange SVM workflows: MLBench's explicit kernel-ID/reference-column contract and pairwise prediction orientation require MLBench's precomputed-kernel path. `reinforcement.json` is not an Orange tabular input. Orange was unavailable during Phase 07, so widget loading and execution remain unverified; details are in `Orange_Workflows/README.md` and `Model_Mapping.md`.

Orange's existing workflows accept manually selected CSV/XLSX inputs and manually assigned targets. Their 5-fold settings and non-equivalent learner labels are statically checked, but the unavailable Orange runtime prevented canvas-level compatibility verification. The mappings document algorithm, preprocessing, seed, and metric differences; using the same dataset does not imply identical scores.

## Verification notes

The Phase 06 regression tests read these files through MLBench's existing `load_dataset` parser, validate missing and specialized domains, verify the generated files contain no accidental repeated full rows, verify the training Gram matrix is square/symmetric/PSD and the cross-kernel columns match training reference IDs, and submit representative actual API runs for classification, robust regression, group and time evaluation, external test evaluation, clustering, dimensionality reduction, anomaly detection, semi-supervised, self-supervised, reinforcement, and precomputed SVM. No application startup download, runtime dataset discovery catalog, dependency, or storage-policy change is part of this library.

Data-file size totals (CSV/XLSX/JSON/ZIP input files, excluding the benchmark-result JSON artifact and non-data legacy files) were **18,290,445 bytes** before the 20 generated CSVs and **18,349,528 bytes** after them, an increase of **59,083 bytes**. This total includes the retained 16.86 MB Hotel Booking CSV and its compressed copy; it is not the size of the recommended small examples alone.


## Phase 09 estimator examples

`clustering_circles.csv` is reusable as a small BisectingKMeans example; keep `reference_cluster` out of the input features and use it only for external cluster inspection. The existing numeric `dimensionality_reduction.csv` can be used for IncrementalPCA. IncrementalPCA fits and transforms bounded row batches, but MLBench still parses and preprocesses the full dataset and retains the full embedding in memory, so these examples do not demonstrate end-to-end out-of-core processing.
