# Phase 12 — Statistical Analysis & Scientific Algorithm Comparison

## Status

Phase 12 is complete. No model fitting, prediction, raw dataset retrieval, polling, or dependency installation was added. Existing Phase 1–11 work remains in place. No deviation from applicable `AGENTS.md` instructions.

## Implemented workspace and data flow

- Added a standalone `/statistical-analysis.html` workspace and sidebar entry. Experiment History and Interactive Dashboard have optional links to it; benchmark pages were not rearranged.
- Sources are current completed result snapshots plus saved/imported Experiment History records from existing IndexedDB. The page projects selected records into small in-memory summaries, not a second store. It shows one scalar measurement per algorithm and dataset block; folds and repeated CV results are not observations.
- Records are grouped by a stored dataset fingerprint where available, otherwise by the stored filename. Duplicate records for the same algorithm and dataset become an ambiguous/missing matrix cell, never an arbitrary choice. Inference requires a user attestation that distinct dataset identities are independent. MLBench cannot establish independence from a filename or fingerprint.
- Task, supervised target, evaluation method, split parameters, target/feature roles, preprocessing, feature selection, row sampling, metric aggregation, optimization evaluation settings, and runtime versions must be known and match. Records missing key definitions disable inference. Descriptive summaries remain available.
- Missing, undefined, failed, or ambiguous observations remain visible. Complete-pair/block inference is only allowed after a separate explicit exclusion acknowledgement. Missing metrics are never filled with zero.
- Browser code sends one bounded POST to `/api/statistical-analysis` only after the user explicitly selects “Run statistical analysis.” It contains IDs, labels, numeric measurements, test settings, and acknowledgements; no dataset or full experiment objects. Backend limits: 10 algorithms, 50 dataset blocks, 45 pairwise tests, 128 KiB payload, and two concurrent analyses. No other analysis endpoint or dependency was introduced.
- Matrix filtering, descriptive summaries, visualizations, chart interaction and PNG/SVG/JSON/CSV/print exports use local data. Chart rendering is lazy by visibility or user action. Opening the page or changing controls does not call the analysis endpoint.

## Statistical methods and availability

| Method | Availability and definition | Key assumptions/limitations |
| --- | --- | --- |
| Wilcoxon signed-rank | Exactly 2 algorithms; at least 2 complete independent dataset blocks. `scipy.stats.wilcoxon`, two-sided/greater/less. | Paired differences are symmetric around zero; zero differences are dropped (`zero_method="wilcox"`). Exact p-values only for at most 50 pairs without zeros or tied absolute differences; otherwise SciPy's asymptotic normal approximation is used and identified. Rank-biserial effect is reported; no unsupported CI is shown. |
| Paired t-test | Exactly 2 algorithms; at least 2 complete independent blocks and explicit user acknowledgement of approximately normal dataset-level differences. `scipy.stats.ttest_rel`. | Independent paired dataset units and approximately normal differences; normality is not automatically established. Reports Cohen's dz and a paired t CI/bound for mean raw A−B. Differences constant within floating-point tolerance yield null statistic/p/effect/CI rather than a fabricated huge statistic. |
| Pairwise Wilcoxon + Holm | Every selected algorithm pair is tested; each pair reports its own effective `n`; at most 45 pairs. | Same Wilcoxon assumptions. Holm step-down correction is over valid pairwise p-values; unavailable comparisons remain listed, not assigned a p-value. |
| Pairwise paired t + Holm | Same pairing and explicit normality acknowledgement as paired t; at most 45 pairs. | Marginal paired-t intervals are not multiplicity-adjusted simultaneous intervals. |
| Friedman + Nemenyi | At least 3 algorithms and at least 2 complete independent blocks; Friedman uses SciPy's tie-corrected statistic and chi-square p approximation. Mean ranks use average ties and rank 1 is best for the metric direction. | Complete matched blocks only. Incomplete blocks are excluded only with acknowledgement. Nemenyi uses SciPy's studentized-range asymptotic distribution; Friedman/Nemenyi is two-sided and does not use Holm. Critical difference is only shown with valid Nemenyi results and after a significant Friedman omnibus result. |

Alpha is limited to 0.01, 0.05, or 0.10. Higher/lower metric direction comes from MLBench's existing metric registry. Non-significance is not evidence of equivalence; significance does not establish practical importance or universal superiority. Descriptive values, `n`, missing counts, exclusions and warnings remain visible when inference is unavailable.

## Mathematical references and verification

- SciPy reference implementations: [Wilcoxon signed-rank](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html), [paired t-test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_rel.html), [Friedman test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.friedmanchisquare.html), [studentized range](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.studentized_range.html).
- Friedman/Nemenyi design and critical-difference reference: Demšar, “Statistical Comparisons of Classifiers over Multiple Data Sets,” [JMLR 7 (2006)](https://jmlr.org/papers/v7/demsar06a.html).
- Backend methods are compared directly against installed SciPy calls for test statistics, p-values, ranks, Nemenyi probabilities and paired-t intervals. Unit-test absolute tolerance is `1e-12` for the deterministic reference examples. Holm is checked against a known step-down example. This tolerance is test evidence for those examples, not a general accuracy guarantee for all floating-point inputs.
- Wilcoxon tied absolute differences use average ranks from SciPy; zeros are explicitly dropped. Friedman ties use SciPy's correction. An all-constant Friedman score matrix returns statistic 0 and p=1. Undefined all-zero Wilcoxon and numerically constant paired-t cases return unavailable results with an explanation.

## Resource and HTTP measurements

- No model fits or predictions are called from this feature. Statistical work is bounded by the limits above and is one small SciPy request.
- Page opening and local controls: **0 MLBench API requests**. Explicit analysis: **1 POST**. Chart interactions and exports after response: **0 additional requests**.
- A local Flask test-client check using 10 algorithms and 50 complete blocks (45 Nemenyi pairs) returned HTTP 200: serialized request body **9,683 bytes**, response **12,327 bytes**, elapsed **16.625 ms** on the current development environment. This is one local measurement, not a production network or latency guarantee.
- The installed test environment reported SciPy **1.18.1**, NumPy **2.5.5**, scikit-learn **1.10.0**, Flask **3.1.3**, Python **3.14**. SciPy was already declared as `scipy>=1.6,<2.0`; no dependency changes were needed. Nemenyi is honestly unavailable if the installed SciPy lacks `stats.studentized_range`.

## Visualizations and exports

- Added average-rank chart, pairwise p-value heatmap, effect-size chart where defined, confidence-interval SVG, paired-difference plot, dataset-level score plot and conditionally available Nemenyi critical-difference diagram.
- Charts and tables are clearly based on dataset-level observations. The CD diagram represents Nemenyi comparisons only, never Holm-adjusted pairwise results.
- JSON report, measurement matrix CSV, pairwise CSV, rank CSV, SVG/PNG and print output are created in the browser from already-held results. Canvas charts export directly; SVG-only charts and the p-value heatmap are rasterized locally for PNG. No chart endpoint, extra fit, or prediction path exists.

## Modified files for Phase 12

- `app.py` — one explicit bounded statistical analysis route.
- `core/statistical_analysis.py` — SciPy tests, validation, effects, intervals and limits.
- `static/statistical-analysis.html`, `static/css/statistical-analysis.css`, `static/js/statistical-analysis-page.mjs`, `static/js/utils/statistical-analysis-data.mjs` — standalone workspace, local source/matrix handling, request, charts and exports.
- `static/index.html`, `static/dashboard.html`, `static/js/experiment-history.js` — navigation and optional links.
- `static/js/knowledge-content.mjs` — concise links/topics for the statistical concepts.
- `tests/test_statistical_analysis.py`, `tests/statistical-analysis.test.mjs` — reference, boundary, source-flow and UI-data tests.
- `PHASE12_PROGRESS.md` — this record.

## Verification results

- Focused Python statistical tests: **13 passed, 0 failed**.
- Focused JavaScript statistical and Knowledge Center tests: **13 passed, 0 failed** (8 statistical-data/page tests and 5 Knowledge Center tests).
- Final full Python suite, `.venv\Scripts\python.exe -m unittest discover -v`: **241 passed, 0 failed**, 87.937 seconds.
- Final full JavaScript suite, `node --test tests/*.test.mjs`: **107 passed, 0 failed**, 15.648 seconds.
- `node --check` succeeded for both new JavaScript modules.
- Actual browser verification was unavailable: CUA reported no browser inventory and “The browser access host is unavailable.” The real page could not be opened in this environment. Route behavior was instead checked through Flask's actual route/test client; the measured result above is not represented as browser verification.

## Remaining limitations

- Independence is an explicit user assertion. A file name or fingerprint cannot prove that datasets are scientifically independent; aliases, renamed copies and related samples remain a user responsibility.
- Older experiment records without task/target/evaluation metadata are descriptive-only until sufficient definitions exist. Records sharing one dataset identity and algorithm but containing multiple runs are ambiguous and must be resolved by selecting compatible records.
- Legacy records commonly identify datasets by filename rather than content fingerprint; identical filenames are conservatively grouped and may require better identity metadata before comparison.
- Paired t normality is acknowledged, not automatically tested. Small independent dataset counts have limited power/resolution. Friedman p-values are approximate; Nemenyi is asymptotic. No test proves equivalence.
- Browser interactions, actual IndexedDB behavior in a live browser, chart pixels and export downloads could not be exercised because the browser host was unavailable. They have source/unit coverage, not end-to-end browser evidence.
