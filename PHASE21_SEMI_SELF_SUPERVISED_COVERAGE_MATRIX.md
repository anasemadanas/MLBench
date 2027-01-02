# Phase 21 — Semi-Supervised and Self-Supervised Coverage

Updated: 2027-01-02. Status: **Partial — Work Package A checkpoint persisted; no new executable integration meets the current contracts yet.**

## Verified baseline

The project `.venv` is Windows CPython 3.14.10 with NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0 and SciPy 1.18.1. Live AST discovery returned **134 registered identities: 109 selectable implementations + 1 legacy compatibility alias + 24 optional implementations currently unavailable; 0 diagnostics**. Five selectable semi/self-supervised algorithms are available: native scikit-learn `LabelPropagation`, `LabelSpreading`, and `SelfTrainingClassifier`, plus MLBench's custom linear denoising autoencoder and margin-based contrastive learner. The latter's `temperature` parameter is a negative-pair distance margin, not an InfoNCE temperature.

Existing isolation contracts remain intact: semi-supervised preprocessing and estimator fitting use training rows only, with hidden/missing labels represented as `-1`; held-out labels are used only for independent scoring, and held-out features are excluded from fitting. Self-supervised pretraining receives selected numeric features only; downstream labeled evaluation is a separate explicit stage.

## Work Package A — semi-supervised checkpoint

Checkpoint persisted before Work Package B assessment. No new ID was added. Existing Self-Training, Label Propagation, and Label Spreading are distinct native scikit-learn classes and remain available.

| Candidate | Identity / objective | Evidence and disposition | Concrete blocker or limit |
|---|---|---|---|
| Pseudo-labeling / Self-Training | `sklearn.semi_supervised.SelfTrainingClassifier` | Already executable as `self_training`; confidence criterion and iteration controls are native, labeled/unlabeled sentinel semantics and workload are guarded. | No separate ID: that would duplicate the existing estimator/objective. |
| Graph label propagation | `sklearn.semi_supervised.LabelPropagation` | Already executable as `label_propagation`; inductive split keeps evaluation feature rows out of graph construction. | Dense graph/workload remains governed by existing pre-fit resource limits. |
| Graph label spreading | `sklearn.semi_supervised.LabelSpreading` | Already executable as `label_spreading`; native soft-clamping behavior is retained. | Distinct existing class; no additional duplicate registration. |
| Co-Training / Tri-Training | No suitable verified native estimator found in the assessed libraries | Educational coverage remains. | No maintained, compatible tabular estimator with this project's row/label, clone, scoring and resource contracts was verified. A custom multi-model training engine would be needed and is out of scope. |
| Mean Teacher / FixMatch / generic consistency regularization | Typically vision-oriented PyTorch methods | Educational coverage remains. | No verified tabular estimator compatible with the existing evaluator; augmentation, teacher state, training loop and workload accounting require a new framework integration. |
| VIME (TS3L) | Tabular mask estimation/reconstruction followed by consistency-regularized semi-supervised training | TS3L 0.70 metadata and source show VIME and its two stages. A binary-only `pip --dry-run` dependency-resolution check succeeded for Windows and manylinux x86_64 on CPython 3.14. | API is a PyTorch Lightning phase workflow (`VIMELightning`, custom datasets/collation, Trainer), not the current estimator contract. No isolated runtime fit was verified. No optional dependency or executable ID added. |
| Snorkel | Weak supervision via user-authored labeling functions and label model | Package/docs identify weak supervision, not ordinary unlabeled-row learning. | Requires labeling functions and abstention/source semantics absent from current input contract; executable callbacks are prohibited. |
| skweak | Weak supervision for NLP sequence labeling | Package is text/sequence-oriented and expects labeling functions and sequence spans. | Incompatible with numeric tabular rows and current input contract. |

## Work Package B — self-supervised assessment

| Candidate | Identity / objective | Evidence and disposition | Concrete blocker or limit |
|---|---|---|---|
| Linear denoising autoencoder | MLBench custom reconstruction | Existing `linear_autoencoder`; preserves feature-only training, fitted transform and epoch/work guards. | MLBench implementation, not attributed to an external package. |
| Linear contrastive learner | MLBench custom margin-based positive/negative pair objective | Existing `linear_contrastive`; preserves feature-only training and bounded fit work. | Not SCARF, SimCLR, BYOL, Barlow Twins or VICReg; its margin is not a temperature. |
| TS3L DAE | Tabular corruption + reconstruction | Package source/docs expose DAE and CPU Trainer examples; platform resolution succeeded in dry run. | Same phase-specific Lightning/data-module contract as above; runtime not installed or exercised. |
| TS3L SCARF | Tabular feature corruption + contrastive objective | Package source/docs expose SCARF and configurable feature corruption/contrastive training. | Requires Lightning training loop and its native dataset/collation path; no current `fit/transform` adapter or isolated runtime proof. |
| TS3L SubTab / SwitchTab | Multi-view / feature-subset tabular representation objectives | Package docs identify tabular models and distinct objectives. | More complex augmentation and multi-view output contracts; no current adapter or resource accounting. |
| Lightly / solo-learn | Vision SSL ecosystems | Their documented target is image/vision training. | No verified tabular estimator; no image augmentation is applied to tabular data. |
| pytorch-tabular DAE | Tabular denoising reconstruction | Official docs expose a DAE model and swap/zero corruption. | Package metadata requires `pandas<3.0`, conflicting with core pandas 3.1.2; no core dependency downgrade allowed. |
| TensorFlow / Keras | General deep-learning frameworks | No additional compatible tabular method was verified for this phase. | Would add an overlapping second deep-learning stack and bespoke training integration; deferred. |

## Dependency, runtime and security evidence

TS3L 0.70 is MIT-licensed and its wheel is a 75 kB universal Python wheel, but its unbounded requirements include `torch`, `pytorch_lightning`, and `torchmetrics`; the resolved CPython 3.14 dry-run selects a large CPU PyTorch distribution and multiple framework dependencies. The release is dated 2025-03-02. Dry-run verifies package resolution only, not import, training, CPU runtime, or safety. No candidate package was installed into the project environment, and core dependencies were not changed.

Candidate primary sources: [TS3L on PyPI](https://pypi.org/project/ts3l/0.70/), [TS3L project and VIME/SCARF documentation](https://github.com/Alcoholrithm/TabularS3L), [PyTorch Tabular DAE docs](https://pytorch-tabular.readthedocs.io/en/stable/apidocs_ssl/), [Snorkel](https://pypi.org/project/snorkel/), [skweak](https://pypi.org/project/skweak/), [Lightly](https://github.com/lightly-ai/lightly), and [solo-learn](https://github.com/vturrisi/solo-learn).

## Knowledge Center and verification

No new implementation identity or support state was introduced, so article identities and educational text need no replacement. The existing registry-derived support synchronization added for Phases 18–20 remains authoritative. `node --test tests/knowledge-center.test.mjs` passed **60/60**, including the focused Phase 18–20 cross-view support/availability synchronization regression. `.venv\Scripts\python.exe -m unittest discover -s tests -p test_self_supervised.py` passed **8/8**, and the equivalent `test_four_paradigms.py` command passed **15/15**, covering existing self-supervised label independence and semi-supervised evaluation isolation. A pytest invocation was unavailable because pytest is not installed in `.venv`; it was replaced with the repository tests' built-in unittest runner.

No optional runtime, model fit, training iteration, API call, browser interaction, Linux runtime, or deployment test is claimed for Phase 21. Next admissible step is to implement only after a tabular candidate can be adapted without leaking evaluation rows/labels and can fit within the shared pre-fit workload and retention contracts.
