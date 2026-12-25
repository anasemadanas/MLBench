# ML Benchmark Studio

ML Benchmark Studio is a local web application for comparing built-in and trusted local algorithms across five learning paradigms: supervised classification and regression, unsupervised clustering and dimensionality reduction, semi-supervised classification, self-supervised representation learning, and value-based reinforcement learning in GridWorld.

## Project overview

The Flask server reads CSV, JSON, delimiter-separated TXT, and Excel XLSX files. Preview uploads are stored under the application-managed `uploads/` directory with unique IDs; the browser stores the active ID in localStorage and restores its preview and column roles after refresh. Saved files expire after 30 days and are excluded from version control. The supervised backend applies missing-value preprocessing independently within each evaluation fold, fits each selected estimator, measures fit and prediction time, and calculates task-specific metrics. Each other paradigm has its own execution and evaluation adapter.

Classification defaults to shuffled Stratified 5-Fold; regression defaults to shuffled 5-Fold. Both use random seed 42 by default. Users can select Holdout, K-Fold, Stratified K-Fold, repeated random splits, or repeated K-Fold where applicable. Classification reports accuracy, weighted precision, weighted recall, weighted F1, probability-based AUC when available, MCC, and a hard-prediction confusion matrix. AUC can use pooled out-of-fold scores or the mean of valid per-fold AUC scores. Regression reports R², RMSE, MAE, MSE, and MAPE; MAPE excludes zero-valued targets and reports how many values were excluded. Cross-validation fits preprocessing independently inside each fold and aggregates out-of-fold predictions so each row contributes once. Results also include per-fold metrics. Optional row limits select rows before evaluation using the configured random seed: classification uses stratified allocation that preserves the minimum class counts required by the chosen evaluation method, while regression uses random sampling without replacement. Infeasible class counts or limits are rejected rather than silently dropping rare classes or falling back to prefix truncation.

## Technology stack

- Python (3.10 or newer recommended)
- Flask 3.x for HTTP routes and static file serving
- pandas and NumPy for dataset handling and numeric operations
- scikit-learn for preprocessing, estimators, splitting, and metrics
- openpyxl as the pandas engine for `.xlsx` uploads
- HTML, CSS, and browser JavaScript ES modules
- Tailwind CSS and Chart.js, loaded from their public CDNs by `static/index.html`

Python dependencies are listed in `requirements.txt`. The frontend has no JavaScript package manager or build step.

## Project structure

```text
ml_benchmark_project/
├── app.py                         # Flask application and API routes
├── benchmark.py                   # Supervised benchmark orchestration and evaluation
├── data_loader.py                 # CSV, JSON, TXT, and XLSX loading
├── dataset_store.py               # Unique persisted dataset uploads and cleanup
├── requirements.txt               # Python runtime dependencies
├── README.md
├── core/
│   ├── common/                    # Shared category, preprocessing, file-format, and random-state utilities
│   ├── execution/                 # Execution contracts and supervised factory adapter
│   ├── discovery.py               # Trusted local algorithm metadata and contract discovery
│   ├── result_schema.py            # Common model and run result schemas
│   ├── unsupervised.py             # Clustering and dimensionality-reduction adapter
│   ├── semi_supervised.py          # Labeled/unlabeled classification adapter
│   ├── self_supervised.py          # Label-free pretraining adapter
│   └── reinforcement.py            # Environment and episode execution adapter
├── algorithms/                     # Built-in and trusted local algorithms by paradigm/task
└── static/
    ├── index.html                 # Dashboard UI
    ├── benchmark-report.html      # Multi-page report preview and print layout
    ├── css/                        # Dashboard and visualization stylesheets
    └── js/
        ├── app.js                 # Dashboard behavior and rendering
        ├── supervised-results.mjs # Supervised comparison, metrics, and detail rendering
        ├── benchmark-report-page.js # Report loading, fitted-tree retrieval, and export actions
        ├── benchmark-report-renderer.mjs # Exact-result report sections and inline charts
        ├── tree-visualization-page.js     # Tree and forest explorer
        ├── tree-visualization-renderer.js # SVG rendering and image export
        ├── api/benchmark-api.js   # Browser API client
        ├── utils/downloads.js    # Shared file download helper
        ├── paradigm-pages.js      # Paradigm-specific pages and workflows
        └── utils/                 # Format, file-type, and response normalization helpers
```

## Built-in algorithms

Supervised built-ins expose `create_model(**parameters)` and return a scikit-learn estimator plus a Boolean indicating whether numeric features should be scaled. Other paradigms use their own focused contracts; their adapters do not force every algorithm into the supervised `fit(X, y)` interface.

The discovery API also supplies family and variant metadata (`family_id`, `family_name`, `variant_id`, `variant_name`) for compact popover selectors. Existing algorithm IDs remain the values sent to execution and stored in configurations. Algorithms without family metadata appear as one-variant families. The Naive Bayes family currently contains Gaussian and Categorical (Laplace). The Decision Tree family contains the scikit-learn tree implementation, whose criterion is configurable as Gini or Entropy, and the distinct categorical multiway ID3 implementation; Gini and Entropy are parameter values, not separate algorithm variants. Other Naive Bayes variants are not currently available, and parameter choices such as SVM kernels remain configuration choices rather than separate variants unless implemented as distinct algorithms.

Discovery reports `implementation_status`, `availability`, `parameters`, and `supported_tasks` along with the existing metadata. Unimplemented metadata entries are displayed as unavailable and are rejected by algorithm loading; the UI never synthesizes future variants. Parameter controls are generated from each implementation's discovered parameter defaults and open only when requested, while each paradigm retains its own execution workflow and shared settings. K-Nearest Neighbors defaults to `n_neighbors=5`; the value is configurable and must be a positive integer no greater than the smallest training fold for the selected evaluation.

Failed algorithms remain isolated from one another. Each result includes its exception message and, when available, a serialized traceback; the supervised results page displays messages in a dedicated error panel and keeps tracebacks collapsed until requested.

## Architecture boundaries

- Flask routes own HTTP concerns and validate paradigm-specific file operations.
- `core/common/` holds reusable file-format validation, random-state validation, and feature preprocessing. `benchmark.py` and paradigm adapters consume these helpers rather than keeping copies.
- Each paradigm adapter owns its distinct execution and evaluation semantics. Shared result builders standardize model/run envelopes without sharing task-specific metrics.
- `core/discovery.py` caches trusted-local metadata discovery and validates algorithm contracts. Supervised built-in factories are loaded from discovered modules, while trusted external modules use the declared paradigm contract; adding an algorithm does not require editing the route layer or frontend catalog.
- `static/js/api/benchmark-api.js` owns HTTP requests. Shared frontend utilities own escaping and downloads, while each paradigm retains its own state and page behavior.

### Classification

| Algorithm | Module | Description and important parameters |
|---|---|---|
| Logistic Regression | `supervised/classification/logistic_regression.py` | Linear classifier; `max_iter=2000`; numeric scaling enabled. |
| K-Nearest Neighbors | `supervised/classification/knn.py` | Distance-based classifier; `n_neighbors=5`; numeric scaling enabled. |
| Support Vector Machine | `supervised/classification/svm.py` | RBF-kernel `SVC`; numeric scaling enabled. |
| Gaussian Naive Bayes | `supervised/classification/naive_bayes.py` | GaussianNB probabilistic classifier; no numeric scaling. |
| Categorical Naive Bayes | `supervised/classification/categorical_naive_bayes.py` | Category likelihoods with configurable positive Laplace `alpha` (default 1.0); missing and unseen values are handled as categorical outcomes. Numeric feature values are treated as categories. |
| Decision Tree (scikit-learn) | `supervised/classification/decision_tree_clf.py` | One implementation with configurable `criterion` (`gini` or `entropy`); `random_state=42`. |
| Legacy Decision Tree ID | `supervised/classification/decision_tree_id3.py` | Compatibility alias for `decision_tree_clf`, with entropy preserved for the legacy ID; not a separate implementation. |
| Categorical ID3 | `supervised/classification/categorical_id3.py` | Entropy and information gain with one multiway branch per categorical value; unseen values fall back to the current node majority class. Numeric feature values are treated as categories. |
| Random Forest | `supervised/classification/random_forest_clf.py` | 200 trees; `random_state=42`; all available jobs. |

### Regression

| Algorithm | Module | Description and important parameters |
|---|---|---|
| Linear Regression | `supervised/regression/linear_regression.py` | Ordinary least squares; no numeric scaling. |
| Ridge Regression | `supervised/regression/ridge_regression.py` | L2-regularized linear model; `alpha=1.0`; numeric scaling enabled. |
| Decision Tree Regressor | `supervised/regression/decision_tree_reg.py` | Tree regressor; `random_state=42`. |
| Random Forest Regressor | `supervised/regression/random_forest_reg.py` | 200 trees; `random_state=42`; all available jobs. |

Categorical ID3 and Categorical Naive Bayes are separate built-in estimators. Decision Tree Gini and Entropy are criterion settings of one scikit-learn implementation, while the old `decision_tree_id3` algorithm ID remains accepted as a compatibility alias. These implementations are not claimed to reproduce Orange exactly. Orange comparisons also depend on the selected Orange learner, its settings, preprocessing (including any numeric discretization), fold construction, and metric aggregation. Algorithm parameter schemas are discovered from metadata and validated before the corresponding factory is called.

Run backend tests with `python -m unittest discover -v` and JavaScript tests with `node --test tests/*.test.mjs`.

## Installation on Windows

Open PowerShell in the project directory. To clone, replace the placeholder with your repository URL; if you already have the project, skip the clone command and use `Set-Location`.

```powershell
git clone <repository-url> ml_benchmark_project
Set-Location .\ml_benchmark_project
```

Create and activate a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, activate from Command Prompt instead:

```cmd
venv\Scripts\activate.bat
```

Install the dependencies and start Flask:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000/>. The app binds to `0.0.0.0:5000`, so a phone on the same Wi-Fi network can connect using the computer's local IPv4 address, for example `http://192.168.1.25:5000/`. Find the address with `ipconfig`. Allow Python through Windows Firewall on a private network if prompted. Do not expose Flask's development server directly to the public internet.

## Using the application

1. Upload a CSV, JSON, TXT, or XLSX dataset. Preview shows sample rows, inferred types, and missing values. Excel uploads use the first worksheet.
2. Choose Classification or Regression. Assign exactly one target column (`target_clf` or `target_reg`) and mark usable features as numeric (`num`) or categorical (`cat`). Set unused columns to `drop`.
3. Select one or more built-in algorithms. Trusted local algorithms are discovered from their paradigm/task directory.
4. Choose an evaluation strategy. Classification starts with Stratified 5-Fold and regression with K-Fold. Set the random seed for reproducibility. “All rows” preserves whole-dataset behavior; a numeric Max Rows limit samples valid-target rows before splitting (stratified for classification, seeded random without replacement for regression).
5. Run the benchmark. Successful models are ranked by weighted F1 for classification or R² for regression. Train and prediction times appear in the comparison table.
6. Review the metric chart and select a model in Algorithm Detail Inspector to view classification confusion counts or regression actual/predicted values and errors.
7. Export `results.json`, export/import `config.json`, or select **Generate Report** to open the selected run in a separate tab.

## Tree visualization

Successful Decision Tree and Random Forest results include **View Tree** or **View Forest** actions that open a separate tab. The explorer uses the fitted estimator captured during benchmarking; it does not retrain the model. Select the exact repeat and fold for holdout, K-Fold, Stratified K-Fold, repeated random split, and repeated K-Fold runs. The forest explorer loads one selected tree at a time and shows the forest's feature importances in descending order. Tree diagrams support zoom, pan, fit-to-screen, and node inspection, with SVG and PNG export.

Visualization artifacts are JSON-compatible tree data kept in server memory for up to two hours. Retention is bounded to 128 artifacts and 64 MiB total, with a 16 MiB per-artifact and 30,000-node limit; older artifacts may be evicted during a large run, and unavailable data is reported with a prompt to rerun the benchmark.

## Benchmark reports

**Generate Report** opens a print-ready HTML report in a new tab using the selected benchmark result; it never runs the benchmark again. The report includes a cover, run comparison, a detailed section for every successful or failed algorithm, all available metrics, confusion matrices and prediction details for classification, regression prediction/residual charts when values were retained, and fold/repeat summaries. Decision Tree reports load the saved tree for each available fold/repeat; Random Forest reports show feature importance for the selected fitted forest and one explicitly identified member tree. Missing or expired visualization artifacts and unavailable metrics are labeled rather than reconstructed.

The report snapshot is held in server memory for up to two hours and is bounded to 32 entries, 96 MiB total, and 24 MiB per report. A report page can no longer be opened after its cache entry expires or the Flask process restarts. Imported legacy result files can be reported, but dataset names, original configuration, estimator parameters, predictions, or fitted-tree visualizations that are not present in the imported file or current server cache are identified as unavailable. The report page offers HTML preview, **Print Report**, and **Download PDF**; the PDF action opens the browser print dialog, where choose **Save as PDF**. Print styles use A4 pages, page breaks, and page-number headers/footers. No PDF package or network-hosted chart library is required.

## Local algorithm auto-discovery

The application scans supported `algorithms/<paradigm>/<category>/` directories for trusted local Python modules that declare a literal `ALGORITHM` metadata dictionary and implement that paradigm's factory contract. Discovery validates metadata, parameter schemas, directory/category consistency, dependencies, and required factory shape; invalid modules are reported as diagnostics without stopping the application. Duplicate IDs and duplicate family variants are rejected. The catalog is cached for normal discovery and algorithm loading; call `POST /api/algorithms/refresh` after adding or editing a module. `GET /api/discovery` returns the cached catalog. No upload, install, central algorithm registry, or frontend catalog edit is needed.

For example, a Supervised classification module belongs under `algorithms/supervised/classification/`, declares its ID, display name, description, paradigm, task type, default parameters, and (where appropriate) a `parameter_schema` in `ALGORITHM`, and exposes `create_estimator(parameters)` (or the built-in `create_model` factory when marked `built_in: True`). Schemas declare parameter types, allowed options, required values, and numeric bounds; the adapter rejects invalid or unsupported values before invoking a factory. Other paradigms use their documented specific interfaces; they are not forced to implement `fit(X, y)`. Only trusted source files already inside the project algorithm directories are discovered and executed. The web interface accepts datasets and supported environment/configuration files, never Python algorithm uploads.

## Troubleshooting

- **Python not found:** Install Python 3.10+ and enable the installer option that adds Python to `PATH`; reopen the terminal and check `python --version`.
- **Virtual environment activation blocked:** Use the CMD activation command above, or use a permitted PowerShell execution policy for your user.
- **Missing dependencies:** Activate the project environment and run `python -m pip install -r requirements.txt`.
- **Port 5000 already in use:** Stop the other process using port 5000, then restart `python app.py`. The current application uses port 5000.
- **Invalid dataset:** Use a readable CSV, JSON, delimited TXT, or `.xlsx` workbook with headers; check that the selected target has enough non-empty values and that feature roles are assigned. Excel uploads read the first worksheet.
- **Unsupported algorithm configuration:** Choose algorithms that match the selected classification or regression task.
- **Dataset not restored after refresh:** Check that the Flask server is running and that the saved dataset has not expired or been removed from the `uploads/` directory. If unavailable, upload it again.
- **Algorithm discovery diagnostic:** Check the module's Python syntax, literal `ALGORITHM` dictionary, unique ID, paradigm/category path, required factory, and installed dependencies.

## Five learning paradigms

The dashboard has separate Supervised, Unsupervised, Semi-Supervised, Self-Supervised, and Reinforcement pages. Supervised behavior remains unchanged and uses the existing benchmark pipeline. Unsupervised supports K-Means, DBSCAN, Agglomerative Clustering, PCA, and t-SNE. Semi-Supervised supports Self-Training, Label Propagation, and Label Spreading with a reproducible labeled ratio and a separate labeled evaluation split. Reinforcement supports Q-Learning and SARSA in the built-in GridWorld environment.

Each page owns its upload, config import/export, results import/export, and result state. Dataset identifiers are scoped on the server by learning paradigm. Import/export endpoints require the active paradigm identifier and reject mismatched files; legacy configuration and results without a paradigm marker remain accepted only by Supervised. Reinforcement imports supported GridWorld environment JSON separately and does not accept tabular datasets.

Self-Supervised supports numeric tabular data and has a dedicated input-only pretraining engine. The built-in Denoising Autoencoder learns a nonlinear representation from masked-feature reconstruction, and Linear Contrastive Representation learns from augmented positive pairs and negative pairs. Neither receives target labels during pretraining. Optional downstream evaluation requires a separate labeled evaluation dataset; a linear probe is trained and evaluated only after pretraining, and its metrics are stored separately from pretraining losses. These baselines use NumPy and the existing scikit-learn dependency; no deep-learning framework is required.

## Extending algorithms

Place a trusted Python module in the matching directory and implement that directory's contract:

```text
algorithms/supervised/classification/
algorithms/supervised/regression/
algorithms/unsupervised/clustering/
algorithms/unsupervised/dimensionality_reduction/
algorithms/semi_supervised/classification/
algorithms/self_supervised/contrastive_learning/
algorithms/self_supervised/masked_prediction/
algorithms/self_supervised/reconstruction/
algorithms/self_supervised/representation_learning/
algorithms/reinforcement/value_based/
```

Built-in algorithms and trusted local extension modules live under `algorithms/`, partitioned by paradigm and task. Discovered extension modules declare a literal `ALGORITHM` dictionary and validate through the local scanner. A new supervised built-in can provide `built_in: True` and `create_model(**parameters)`; a trusted external supervised estimator uses `create_estimator(parameters)`:

```python
ALGORITHM = {
    "id": "my_clusterer",
    "name": "My Clusterer",
    "description": "Example clustering algorithm",
    "learning_paradigm": "unsupervised",
    "task_type": "clustering",
    "default_parameters": {"n_clusters": 3},
}

def create_estimator(parameters=None):
    from sklearn.cluster import KMeans
    parameters = parameters or {}
    return KMeans(n_clusters=int(parameters.get("n_clusters", 3)))
```

Unsupervised estimators must implement `fit_predict()` or `fit_transform()` (or the matching fit/transform pair). Semi-supervised estimators must accept `-1` as an unlabeled class and implement `fit(X, y)` plus `predict(X)`; current discovery advertises classification only, not regression. Reinforcement modules must declare `create_agent(n_states, n_actions, parameters)` and expose `select_action(state)` and `update(...)`. The adapter reports training episodes separately from evaluation episodes; evaluation does not call `update`. An agent may expose `select_evaluation_action(state)` for a deterministic fixed evaluation policy. Evaluation episodes use separate seeds in the same environment distribution and are not represented as a held-out environment. Current execution advertises only the `value_based` task; policy-based and actor-critic tasks are not currently supported. Self-Supervised modules declare `learning_paradigm="self_supervised"`, a supported `task_type`, and `create_algorithm(parameters)`. The factory returns an object implementing `fit(X)` and `transform(X)`; `fit` receives only the explicitly selected, unlabeled pretraining feature matrix. Optional `training_loss_` and `reconstruction_loss_` attributes are reported as pretraining metrics. Metadata can declare package dependencies and `data_modalities`; discovery validates factory/interface shape and reports unavailable dependencies without taking down the app.

Use `GET /api/discovery` or `POST /api/algorithms/refresh` to inspect valid local modules and invalid-module diagnostics. Only add trusted local modules; uploaded web datasets are never treated as executable algorithm modules.

## Reinforcement environments

Reinforcement environments subclass `environments.base_environment.BaseEnvironment` and implement `reset(seed=None)` and `step(action)`. `step` returns `(observation, reward, terminated, truncated, info)`. A built-in example is `environments/examples/gridworld.py`.

## License and project notes

No license file or license declaration is currently present in this project. Add a license before redistributing the project under a specific license. The Flask development server is intended for local use.
