# Phase 8 — Python Code Generator & Reproducible Experiments

## Implemented

- Added deterministic browser-side Python, Jupyter Notebook, and `requirements.txt` generation. The generator consumes the active experiment configuration, the existing `/api/algorithms` catalog response, and (for a completed run) its recorded configuration, effective fold-wise search details, and runtime version metadata.
- Coverage is dynamic across the current **77 available discovery IDs**: supervised **50**, unsupervised **20**, semi-supervised **3**, self-supervised **2**, and reinforcement **2**. The generator does not contain a second algorithm registry. Its output retains each stable ID and exact recorded implementation module/class/native-or-custom provenance.
- Added safe Python literals for JSON values, finite numbers, explicit Python floats and tuples. HistGradientBoosting `max_features` and its search-space candidates serialize as floats (`1.0`), matching estimator-specific normalization.
- The generated source calls the same MLBench entry points as the application: `benchmark.run_benchmark`, `core.unsupervised.run_unsupervised`, `core.semi_supervised.run_semi_supervised`, `core.self_supervised.run_self_supervised`, or `core.reinforcement.run_reinforcement`. This preserves estimator factories, fold-local preprocessing/feature selection, group and chronological isolation, split semantics, nested searches, custom implementations, metric calculations, seeds, row sampling, and result structure. The script includes the experiment configuration and references local files by filename; it never embeds dataset contents.
- Completed-run exports retain recorded runtime versions, pin generated requirements only when a version was actually recorded, and describe configured searches separately from fold-wise fitted parameters. Search is rerun from the configuration; stochastic/fold-wise results can vary.
- Added a local modal on supervised and all four other paradigm pages, accessible from configuration and results. It supports all selected algorithms or one algorithm, provenance comments, an optional metric-comparison PNG generated from returned metrics, code preview with lightweight syntax highlighting, clipboard copy, and local downloads. Notebook cells have valid v4 JSON structure and no fabricated outputs. Artifact generation is capped at 250,000 combined UTF-8 bytes.

## Architecture, dependencies, and HTTP

- Added `static/js/utils/python-code-generator.mjs` for serialization/templates/notebook structure and `static/js/python-code-generator.js` for the shared dialog, preview, copy, and downloads. Existing discovery/config/result objects are reused; no endpoint, dependency, estimator fit, model prediction, server-side Python execution, dataset download, or polling was added to code generation.
- Code generation, changing its scope/options, preview updates, clipboard copy, and all three downloads cause **0 additional HTTP requests**. The only training in Phase 8 verification was the explicitly requested representative script execution; clicking Generate in MLBench never executes generated code.
- Requirements include the MLBench runner's needed numerical stack and dependencies declared by selected algorithms. `openpyxl` is included only for XLSX data paths and `matplotlib` only when chart output is selected. Known versions from result metadata are pinned; unrecorded versions remain unpinned. Nothing was added to application `requirements.txt`.

## Modified files

- `static/index.html`, `static/js/app.js`, `static/js/paradigm-pages.js` — configuration/results actions and the shared generator dialog.
- `static/js/python-code-generator.js` — lazy dialog behavior, highlighting, copy and local downloads.
- `static/js/utils/python-code-generator.mjs` — serializers, runner templates, notebook creation, dependency list, and bounds.
- `tests/python-code-generator.test.mjs` — registry-wide coverage, syntax/notebook checks, safe values, type fidelity, and representative execution parity.
- `PHASE8_PROGRESS.md` — this report.

## Verification

- Focused generator suite: **7 passed, 0 failed**. It uses the live discovery implementation, generates code for every available discovered ID, checks safe serialization, HGB float typing, group/time/predefined/external/nested-search configuration retention, custom module metadata, notebook JSON/output structure, and no-request UI source.
- Parsed representative generated scripts with Python `ast.parse` for all five learning paradigms.
- Executed six lightweight generated scripts from existing 100-row files: binary classification (`logistic_regression`), regression (`linear_regression`), clustering (`kmeans`), semi-supervised (`label_propagation`), self-supervised (`linear_autoencoder`, 2 epochs), and reinforcement (`q_learning`, 2 training episodes). For each, compared serialized model status and metrics with a direct call to the corresponding MLBench runner using the same configuration; all matched and succeeded.
- Final Python regression suite: `.venv\Scripts\python.exe -W ignore -m unittest discover -s tests -q` — **228 passed, 0 failed/errors**, 103.517 seconds.
- Final JavaScript regression suite: `node --test tests/*.test.mjs` — **75 passed, 0 failed**, 19.812 seconds.
- Changed browser modules pass `node --check`; `git diff --check` found no whitespace errors (only the repository's existing line-ending normalization notice).

## Reproducibility limits and deviations

- The exports are **MLBench-source-checkout reproducible, not dependency-only standalone**. They import the project's canonical runners and algorithm discovery so all 77 IDs, custom implementations, evaluation strategies, and fold-local guarantees stay faithful. The preview, warning, and generated script explicitly say to place the referenced dataset under `dataset/` and make the MLBench source checkout importable. This also supplies exact custom implementations without substitution or copying source code into generated artifacts.
- For custom algorithms, execution depends on the exact modules listed in provenance; these are not independently vendored into exports. Library-version differences, stochastic estimators/searches, data-file changes, and missing local custom modules remain reproducibility limits.
- Optional plotting compares the first available numeric result metric across successful models. It does not recreate every application chart. No fitted model is retained and no additional fitting is performed for visualization.
- No AGENTS.md deviation, new dependency, endpoint, or backend execution path was introduced. Direct interactive browser verification was not available in this session; module tests and the full frontend regression suite passed.
