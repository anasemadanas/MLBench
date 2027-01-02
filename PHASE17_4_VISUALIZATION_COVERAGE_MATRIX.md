# Phase 17.4 — Scientific Visualization and Dashboard Coverage

Updated: 2027-01-02

## Phase 17.3 closure checks

| Check | Evidence | Disposition |
|---|---|---|
| Resources-page demo count | `demoDefinitions` contains 25 entries. Existing coverage tests reject duplicate IDs, call `renderDemo` for every ID, and require finite bounded output. Resources pages consume this shared definition list and shared renderer. | Updated one stale assertion from 19 to 25; no product content changed. |
| Feature Ranking sample population | Ranking output reports the rows used and full row count, sample/all-row status, included columns, truncation at 50 columns, sampled/full target-class counts when available, and per-score effective `n`. | Confirmed distinction remains explicit. |
| Gini terminology | `gini_gain` is target Gini impurity before the split minus the feature-group-size-weighted post-split Gini impurity. | Label “Gini Reduction” and explanatory text match the calculation. |

## Visualization matrix

| Learning category | Existing and implemented visuals | Artifacts and scientific meaning | Population, bound, evidence and restriction |
|---|---|---|---|
| Classification | Raw confusion counts; row normalization; **column normalization added**; per-class precision/recall/F1; retained binary ROC, PR, calibration, **cumulative gain and lift added**; class/score charts where saved artifacts support them; fold metrics and algorithm comparisons. | Stored labels, class order, confusion matrix, retained class probability values, positive-class metadata and evaluation rows. Gain/lift use threshold-grouped cumulative positives over the retained population. | Uses retained predictions only; sampled rows are identified. Binary probability charts require both classes and stored probabilities; no decision-function scores are mislabeled as probabilities, and no calibration/training is added. Per-class values come directly from the stored matrix. |
| Regression | Actual-vs-predicted with identity reference; **residual-vs-predicted, residual-vs-actual, residual distribution, absolute-error distribution and nearest-rank error quantiles added**; fold metrics and compatible model comparisons. | Stored actual/predicted pairs. Residual sign is consistently `actual − predicted`; quantiles are 50th/90th/95th/99th nearest-rank values. | Uses at most 300 retained rows from existing bounded dashboard snapshots and states sampled population size. Quantiles and histograms are descriptive retained-row summaries, not authoritative full-population metrics or assumption tests. |
| Clustering | Existing 2D/3D retained-coordinate view, sizes/noise counts, internal metric table, actual fitted cluster-center table, and hierarchical merge SVG. | Stored assignments, labels, centers, visualization coordinates, retained hierarchy children and native distances when supplied. | Coordinate views cap at 300 rows. No projection/model fit is run; unsupported centers are omitted. A merge-order-only hierarchy is labeled as merge order, not distance. Silhouette stays the backend retained metric. |
| Dimensionality reduction | Existing retained 2D/3D embeddings, component axis selectors, explained variance and ratio, cumulative ratio, singular values, fitted components/loading table. | Stored transformed coordinates and estimator scientific details only. | At most 300 coordinate rows; no automatic projection. Variance/loadings are shown only when present in the retained method artifact. Feature names are unavailable in the generic retained loading artifact and are labeled by index. |
| Anomaly detection | Existing score distribution, fitted threshold when retained with matching higher-is-more-anomalous convention, score counts and retained coordinate scatter. | Stored anomaly scores, labels, explicit convention and optional fitted threshold source. | Score display capped by snapshot limit; threshold omitted for historical outputs without a compatible fitted artifact. Predicted anomalies are not described as verified truth. |
| Semi-supervised | Existing labeled/unlabeled counts, label coverage, confusion/evaluation metrics and retained training/evaluation sample table where aligned artifacts exist. | Stored masks, withheld/naturally-unlabeled flags, inferred labels and separate evaluation labels. | Sample tables are bounded and do not synthesize missing masks or labels. Historical results lacking aligned samples retain aggregate coverage only. Hidden evaluation labels are not rendered as training labels. |
| Self-supervised | Existing stored representation scatter and pretraining-loss curve; downstream metrics shown as separate result artifacts. | Stored representation rows and loss history. | Representation coordinates are plotted only when the method retained them; no automatic projection or downstream fit. Downstream performance is not presented as reconstruction or pretraining quality. |
| Reinforcement | Existing separated training/evaluation episode rewards, stored moving average, cumulative reward, episode lengths, success indicators and retained Q-table. | Saved episode histories and fitted tabular values. | History charts are bounded and identify sampling. Cumulative reward only uses an unsampled complete retained series. Viewing does not resume training or evaluation. Available success indicators are not generalized beyond their environment contract. |

## Shared dashboard behavior and verification

- Existing optional dashboard, local result storage, saved experiment selection, metric compatibility checks, lazy chart rendering, 300-point chart cap, 100-fold-row cap, 10 experiment cap, exports, theme-aware shared chart configuration and fitted-model inspection links remain in use.
- Chart construction reads stored results and artifacts. Dashboard rendering has no estimator `fit`, `predict`, or API request path. No new endpoint, dependency, or executable estimator identity was added.
- Verification: `node --test tests/resources-pages.test.mjs tests/dashboard.test.mjs tests/feature-ranking.test.mjs` passed **34/34**; the complete `node --test tests/*.test.mjs` suite passed **332/332**. JavaScript syntax checks and `git diff --check` passed. Real browser verification of dashboard layouts/themes is unavailable in this session; visual/mobile acceptance is not claimed.
- Chart exports are local SVG/PNG through existing controls. Tabular charts do not provide SVG/PNG image export. Print/PDF remains browser print behavior; no server-side generation is introduced.

## Progress

| Checkpoint | State | Verification / remaining |
|---|---|---|
| Phase 17.3 corrections | Complete | Demo count assertion reconciled to 25; ranking population and Gini definition confirmed. |
| Classification and regression | Implemented | Focused and complete frontend suites pass; dashboard browser verification unavailable. |
| Other six categories and shared dashboard | Existing coverage preserved and mapped | Source/test coverage reviewed. Browser verification unavailable. |
