# Dependency Policy

## Current tested environment

The recorded environment is CPython 3.14.10 on Windows, measured 2026-12-29/31. `requirements.txt` declares supported ranges; `constraints-tested.txt` pins the core environment used for the current test evidence. Current observed versions include Flask 3.1.3, Waitress 3.0.2, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, scikit-learn 1.10.0, openpyxl 3.1.5, SHAP 0.54.1, LIME 0.2.0.1, and Pillow 13.0.0. Installed versions are reported by `/api/algorithms` using distribution metadata; this lookup does not import optional ML libraries.

Use a clean environment and explicitly pass both declaration and tested constraints when reproducing the core environment:

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt -c constraints-tested.txt
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
```

Do not run package installation or upgrades during application startup or user requests. Dependency changes require a deliberate compatibility/security review and regenerated test evidence. The exact constraint file records one tested environment, not a broad compatibility promise. Linux, alternate Python versions, and platform-specific native wheels must be verified separately before being declared supported.

## Optional dependencies

`requirements-explainability.txt` is the optional explainability group. `constraints-explainability-tested.txt` records the observed optional stack used with the core snapshot. Reproduce it with:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-explainability.txt -c constraints-tested.txt -c constraints-explainability-tested.txt
```

This is a historical tested snapshot, not a recommended clean deployment lock: it contains the Pillow version with the unresolved advisory below. Core discovery and execution must not import SHAP/LIME unless that capability is invoked. Do not infer optional backend compatibility from package presence alone.

Candidates listed in `ALGORITHM_MASTER_INVENTORY.md` are not installed or added to production requirements by Phase 15. For each candidate, evaluate Python/platform wheel support, transitive native libraries, licensing, maintenance/release activity, serialization safety, data contracts, and resource limits before approval.

## Vulnerability record

The Phase 14 development audit reported Pillow 13.0.0, CVE-2026-137940 / GHSA-rr9w-vmjp-9cg9, moderate (CVSS 4.0 score 5.7). At audit time the upstream advisory did not identify a fixed release. The described issue concerns ImageMath divide/modulo on specially crafted mode-I image data; MLBench's ordinary datasets are tabular, and no direct ImageMath call was identified. Pillow is transitive in the optional visualization/explainability tree. This status is unresolved; no remediation or safe-version claim is made. Recheck the advisory before changing the optional stack. Core-only dependency audit had no reported vulnerability in the cited Phase 14 run. See `PERFORMANCE_BASELINE.md` for audit tool/date and limitations.

## Compatibility and safety rules

- Pin direct production requirements through reviewed ranges and retain an exact tested constraints snapshot.
- Keep optional libraries in optional requirement groups; report unavailable features clearly.
- Do not load arbitrary plugins or execute serialized Python objects from saved configurations.
- Do not make runtime network calls to resolve/install versions.
- Keep dependency installation, vulnerability scans, and lock regeneration in development/CI workflows.
