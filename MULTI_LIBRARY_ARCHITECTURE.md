# Multi-Library Registry Architecture

## Phase 15 decision

Keep `core/discovery.py` as the executable catalog builder and `core/algorithm_provenance.py` as the single provenance map. Existing stable `id` values remain unchanged and continue to identify the MLBench execution/configuration contract. There is no second registry and no educational item is accepted by an execution API.

Discovery now adds an implementation identity derived from implementation kind + exact module/class (`implementation_id`), plus installed distribution versions obtained through `importlib.metadata`. Variants using the same concrete class share that implementation identity; separately implemented classes do not. This does not import optional backends. `/api/algorithms` returns the same catalog and includes `installed_versions`; absent optional distributions are represented as `null`. A version observed at runtime is not a compatibility guarantee.

## Scientific taxonomy

Use these distinct levels:

1. **Learning paradigm**: supervised, unsupervised, semi-supervised, self-supervised, reinforcement.
2. **Learning task**: classification, regression, clustering, dimensionality reduction, anomaly detection, and other declared tasks.
3. **Algorithm family**: a scientifically related group (for example, tree induction, margin methods, density clustering).
4. **Algorithm**: a method with a defined objective/procedure (CART, PLS, SAC).
5. **Algorithm variant**: a meaningful method variant (such as a native solver/criterion choice) only when it changes the method or execution contract.
6. **Library implementation**: a concrete implementation and exact class/API (for example, `sklearn.cluster.KMeans`). Distinct implementations are not presumed numerically equivalent.
7. **Solver/optimizer, kernel, criterion/splitter, objective/loss, regularizer, initialization, distance, smoothing**, and **hyperparameter**: typed method configuration concepts, not independent algorithms unless the literature defines a distinct method.

Corrected educational families distinguish Affinity Propagation exemplar/message passing from graph-community methods; PLS Regression from ordinary linear regression; BYOL bootstrap self-distillation and Barlow Twins redundancy reduction from contrastive learning; and masked image reconstruction MAE from the numeric denoising autoencoder. SAC is described as off-policy maximum-entropy stochastic actor-critic; TD3 as off-policy deterministic twin-delayed actor-critic for continuous control.

## Record contract

| Field | Authority and compatibility |
|---|---|
| `id`, `family_id`, `variant_id` | Existing discovery metadata; retain all current IDs and alias behavior. |
| `implementation_id` | Runtime-derived stable string from implementation kind + module + class. Variants using a shared class share it. New implementations get separate IDs; old IDs are not rewritten. |
| `implementation_metadata.library/module/class/implementation` | Existing `core/algorithm_provenance.py` authority. |
| `installed_versions` | Distribution metadata lookup; no optional import. Missing package is null. |
| `default_parameters`, `parameter_schema`, task/data contracts | Existing algorithm metadata and discovery validation remain authoritative. No static educational copy may override them. |
| conditional restrictions and cost metadata | Existing schemas and centralized `core/common/cost_metadata.py`/resource guards. |
| inspection/serialization capabilities | Existing inspection capability and fitted-artifact contracts; unsupported remains explicit. |
| documentation references | Educational content can link an executable ID but has no `id`, factory route, or execution capability of its own. |

When a backend is proposed, implement it behind existing factory/adapter dispatch only after a focused compatibility review. Load it lazily at the adapter boundary; discovery reports installed distributions without importing it. Validate safe JSON parameters before construction, enforce centralized workload/memory limits, preserve ownership and artifact rules, and test native defaults and saved configuration compatibility. Do not pass arbitrary objects, callables, pickle payloads, or unrestricted worker settings through configuration APIs.

## Educational support versus runtime

Educational entries live in `static/js/knowledge-content.mjs`, separate from executable discovery. The status vocabulary is `supported`, `partially_supported`, `restricted`, `unsupported`, `deprecated`, `unavailable_in_version`, and `not_applicable`. Implementation support, library installation/version availability, and computational cost are independent dimensions. Educational entries do not contribute to registry coverage warnings or selectable counts. The page defaults to All statuses and uses text as well as color.

## Current implementation limits

- Registry is currently a mixed native scikit-learn/custom NumPy-pandas catalog, not yet a general plugin framework.
- Provenance is one mapping keyed by existing executable IDs; external implementation selection and cross-library equivalence metadata remain future work.
- Current dependencies and environment do not establish a tested external-backend compatibility matrix.
- Installed version is evidence of presence only. The tested version is the current locked environment; accepted `requirements.txt` ranges are declarations, not tested version ranges.
- Preserve `ENGINEERING_QUALITY_AUDIT.md` and Phase 14 performance limits/evidence. This document makes no concurrency, hosting, or speed guarantee.

## References

- Registry/discovery: `core/discovery.py`, `core/algorithm_provenance.py`, `core/algorithm_factory.py`.
- Executable parameter matrix: `ALGORITHM_CONFIGURATION_AND_COVERAGE_AUDIT.md`.
- Runtime and version baseline: `PROJECT_STATUS.md`, `PERFORMANCE_BASELINE.md`, `DEPENDENCY_POLICY.md`.
