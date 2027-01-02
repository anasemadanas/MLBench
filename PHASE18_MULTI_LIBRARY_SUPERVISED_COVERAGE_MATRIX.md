# Phase 18 — Multi-Library Supervised Learning Coverage

Updated: 2027-01-02

## Local environment and compatibility spike

| Item | Observed |
|---|---|
| Platform | Windows 11, 64-bit AMD64, CPython 3.14.10, one logical processor, 34,114,818,048 bytes installed RAM. |
| Core scientific stack | NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, SciPy 1.18.1. |
| Packaging/deployment | `requirements.txt` is the only core dependency manifest found. No Wasmer manifest or deployment pipeline is present; production deployment compatibility is unverified. |
| Core environment before spike | XGBoost, LightGBM, CatBoost, statsmodels, imbalanced-learn, and InterpretML were absent from distribution metadata. |
| Isolation | Candidate boosting wheels installed only into `%TEMP%\mlbench-phase18-compat`, a temporary venv using the project environment's core packages. The repository `.venv` and core requirements were not changed for the spike. |

| Candidate | Version / current evidence | Wheel and license evidence | Preliminary disposition |
|---|---|---|---|
| XGBoost | 3.5.0; Python 3.14 Windows x64 wheel; native classifier/regressor construct, clone and fit in the project sklearn 1.10 pipeline. String labels require an adapter; binary/multiclass probability behavior is verified. | Windows wheel 55.7 MB; Apache-2.0; NumPy/SciPy are core dependencies. Upstream cautions against untrusted native model-file loading and unsafe pickle input; MLBench has no model import endpoint. | Implemented Priority A, optional CPU-only; no callbacks/early stopping/GPU. |
| LightGBM | 4.7.0; Python 3.14 Windows x64 wheel; both classifiers fit and predict in pipeline. | Windows wheel 1.4 MB; MIT; `narwhals` added by the package. CVE-2024-43598 is fixed in 4.6.0. CVE-2026-92786 affects through 4.7.0 during crafted text model parsing and SHAP prediction; upstream fix is not yet in a published release. MLBench exposes neither untrusted model import nor SHAP. | Implemented Priority A, optional CPU-only; documented security boundary; native categorical mode disabled. |
| CatBoost | 1.2.10; Python 3.14 Windows x64 wheel; classifier/regressor fit in the sklearn pipeline. | Windows wheel 101.7 MB; Apache-2.0; installation added graphviz, matplotlib, plotly, six and other package dependencies. | Implemented Priority A, optional CPU-only. |
| imbalanced-learn | 0.14.1 advertises Python 3.14 and sklearn >=1.4.2; the six requested native classifier classes construct. BalancedRandomForestClassifier.fit fails in the isolated environment with sklearn 1.10.0: `_validate_y_class_weight()` is called without the newly required `sample_weight` argument. | PyPI wheel 235 KB; MIT; depends on sklearn, scipy, numpy, sklearn-compat. | Deferred: actual runtime incompatibility, despite permissive declared sklearn range. No unverified IDs remain registered. |
| InterpretML | `interpret-core==0.7.8`, Python 3.14; ExplainableBoostingClassifier/Regressor clone and fit in sklearn pipeline. | Windows wheel 15.6 MB; MIT; `interpret-core` minimal runtime install. | Implemented as optional EBM classification/regression; internal holdout and callbacks disabled, rounds/bags/thread count bounded. |
| statsmodels | Python 3.14 artifacts exist; not installed in application or compatibility environments. | BSD-3-Clause. | Deferred: statsmodels results/formula APIs do not implement sklearn clone/fit/predict, and an adapter must preserve target, weight, CV, scoring, serialization and prediction contracts without changing those contracts. This work is outside a justified narrow adapter. |

## Incremental implementation ledger

| Library / estimator | Stable ID | Parameters and identity | Evaluation/resource integration | Runtime evidence | Remaining |
|---|---|---|---|---|---|
| XGBoost classifier / regressor | `xgboost_clf`, `xgboost_reg` | XGBoost 3.5.0; XGBClassifier + `XGBoostClassifierAdapter`, XGBRegressor. | Fold-local existing pipeline, 1 thread, `device=cpu`, centralized iteration/depth/work/memory guards. | Holdout-style CV benchmark and actual final-model API; string class labels, aligned probabilities, download and delete. | No early stopping or native categorical mode. XGBoost model-file loading remains untrusted input and is not provided. |
| LightGBM classifier / regressor | `lightgbm_clf`, `lightgbm_reg` | LightGBM 4.7.0; LGBMClassifier/LGBMRegressor. | Fold-local pipeline, 1 thread, `device_type=cpu`, centralized work/memory guards. | CV benchmark and actual final-model API; predict/probabilities, download and delete. | Security advisory CVE-2026-92786 affects malicious text-model loading with contribution prediction through 4.7.0. No model import or SHAP route exists; do not load untrusted model files. Native categorical mode/early stopping disabled. |
| CatBoost classifier / regressor | `catboost_clf`, `catboost_reg` | CatBoost 1.2.10; CatBoostClassifier/CatBoostRegressor. | Fold-local numeric preprocessing, CPU, one thread, `allow_writing_files=False`, centralized work/memory guards. | CV benchmark and actual final-model API; predictions, class probabilities, download and delete. | Native categorical mode and early stopping disabled; large optional installation. |
| EBM classifier / regressor | `ebm_clf`, `ebm_reg` | InterpretML 0.7.8 `interpret-core`; ExplainableBoostingClassifier/Regressor. | `validation_size=0`, `early_stopping_rounds=0`, callback disabled, `n_jobs=1`; max rounds/bags and work/memory checks. | CV benchmark and actual final-model API; classification probabilities; bounded retained-term inspection; download and delete. | Numeric fold-local preprocessing; no native categorical passthrough. |
| Balanced ensembles (four requested) | Not registered | imbalanced-learn 0.14.1 with sklearn 1.10.0. | Not applicable. | Isolated native runtime fit failed; no app estimator fitting made. | Do not expose until upstream compatibility with this sklearn contract is verified. |
| statsmodels | Not registered | Candidate only. | Not applicable. | No native fit or API claim. | See concrete estimator-contract blocker above. |

## Verified end-to-end results

- Registry changed from **110 registered / 109 available selectable** to **118 registered / 109 available selectable in the core environment**. The 8 optional IDs are present with `implementation_status=implemented`, `availability=unavailable`, actionable per-backend install requirements and zero discovery diagnostics when dependencies are absent. With the XGBoost/LightGBM/CatBoost/InterpretML packages in the isolated environment: **117 selectable + one hidden alias**.
- `python -m unittest tests.test_optional_supervised_backends -v` in the isolated compatibility environment exercises all 8 models, clone/pipeline fit, string classification labels/probability shape, regression, benchmark CV, EBM retained term inspection, and final model API training/predict/download/delete. Across the affected Python batch, all 72 tests passed in the isolated backend environment (none skipped); the combined Node frontend batch passed 91/91. The base environment passed 72 tests with four optional-backend runtime cases skipped.
- No GPU, custom objective, callback, external validation set, native categorical bridge, or arbitrary import path is exposed. All native thread settings are fixed at one.
- Python 3.14 Windows local compatibility is verified only. Linux binary execution and all Wasmer/production deployment compatibility remain unverified. Installation wheel sizes above are download sizes, not installed disk usage or runtime memory.
- `statsmodels` remains deferred for the exact estimator-contract mismatch. `imbalanced-learn` remains deferred for observed sklearn private-method runtime incompatibility. LightGBM's pending upstream malicious text-model import advisory is documented; MLBench does not import user model files or call SHAP/contribution prediction.
