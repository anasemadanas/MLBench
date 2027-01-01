---
name: refactoring
description: Perform a justified behavior-preserving refactor after approval.
---

# Refactoring

Follow applicable AGENTS.md and user scope. If no AGENTS.md exists, use safe, minimal, evidence-based engineering practices.

## Procedure
1. Identify concrete maintenance problem and existing contracts; establish baseline tests.
2. Propose smallest coherent change and compatibility risks; avoid unrelated formatting or architecture churn.
3. Preserve observable behavior and user changes; use incremental edits and existing abstractions.
4. Run regression checks and compare behavior; report residual debt without expanding scope.

## Output
Report scope, evidence, findings or changes, actual verification, limitations, and next actions. Do not commit, push, deploy, or expand scope without authorization.
