# Phase 10 — Educational Mode and Knowledge Center

## Implemented

- Added a standalone `static/knowledge-center.html` page linked from the existing navigation. Benchmark page layouts contain only small contextual Learn More links for algorithm configuration, preprocessing, evaluation, results, Experiment History, and Python export.
- Kept structured, versioned educational content in `static/js/knowledge-content.mjs`, rendering logic in `static/js/knowledge-center-page.mjs`, and interactive examples in `static/js/knowledge-demos.mjs`.
- Covered all **76 selectable algorithm IDs** with a runtime coverage validator. Compatibility aliases are omitted and share canonical entries. Display names, estimator classes, parameter defaults/schemas, and implementation provenance come from MLBench's existing algorithm discovery response.
- Added beginner and advanced presentation modes; search; family, paradigm, topic, and difficulty filters; accessible collapsible guides; and parameter explanations that use discovery schemas for accepted values and defaults.
- Added guides for supported classification, regression, clustering, anomaly, semi-supervised, self-supervised, and reinforcement metrics; averaging; confusion matrices; pooled OOF versus fold-averaged results; preprocessing; leakage; splits; search; reproducibility; and over/underfitting.
- Added ten deterministic browser illustrations: KNN, Naive Bayes, tree information gain, OLS, sigmoid, K-Means assignment, PCA projection, confusion metrics, Q-Learning, and conceptual bias/variance. They use bounded arithmetic/text/SVG; they do not fit or predict with MLBench estimators.
- Documented important implementation distinctions: smoothing configuration versus a Naive Bayes algorithm; sklearn CategoricalNB versus custom categorical Naive Bayes; categorical ID3 versus CART with entropy; and exact custom self-supervised and RL behavior.

## Loading, HTTP, and Compute

- Educational page, CSS, content, and renderer are loaded only after navigating to the Knowledge Center. Demonstration code is dynamically imported only when a demonstration is opened.
- The existing `/api/algorithms` request saves a selectable-only metadata projection in `sessionStorage`; the Knowledge Center makes no API request. The measured projection was **116,995 bytes** for the current catalog, while the discovery response itself is unchanged.
- Search, filters, mode switches, parameter explanations, guides, demonstrations, and Learn More navigation initiate **zero API requests** and **zero estimator fits**. No new route, endpoint, dependency, polling, server prediction, or generated image was added.

## Verification

- Focused JavaScript checks: `node --test tests/knowledge-center.test.mjs tests/algorithm-selection.test.mjs tests/benchmark-api.test.mjs` — **19 passed, 0 failed**.
- Focused Python upload-flow check: `.venv\Scripts\python.exe -m unittest tests.test_upload_flow -q` — **12 passed, 0 failed**.
- `node --check` passed for all new Knowledge Center modules and the modified discovery client.
- Flask static-serving check returned HTTP 200 for the page and all four Knowledge Center assets, with HTML, CSS, and JavaScript MIME types.
- Full JavaScript and Python regression suite results are recorded below after final verification.

## Remaining Limitations

- Real-browser layout, keyboard/screen-reader behavior, and interaction rendering were not verified in this session; the available browser host was unavailable in prior application work. Flask static serving and automated source/coverage checks passed.
- Algorithm detail pages share scientifically qualified family-level explanations where variants share an estimator family; exact class, implementation provenance, schema parameters, values, and defaults remain per-algorithm and dynamically sourced.
- Documentation links point to official library references where applicable. Custom MLBench implementation source paths are shown as provenance and are not packaged as separately browsable source pages.

## Final Regression Suite

- JavaScript: `node --test tests/*.test.mjs` — **91 passed, 0 failed, 0 skipped**.
- Python: `.venv\Scripts\python.exe -m unittest discover -q` — **228 passed, 0 failed**.
- Existing validation/error-path tests emitted their expected warnings and intentional exception logs; neither suite reported a failed test.
