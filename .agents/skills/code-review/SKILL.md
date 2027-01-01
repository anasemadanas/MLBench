---
name: code-review
description: Review changes for correctness, regressions, security, maintainability and missing tests.
---

# Code Review

Follow applicable AGENTS.md and user scope. If no AGENTS.md exists, use safe, minimal, evidence-based engineering practices.

## Procedure
1. Inspect diff and surrounding code; identify intended behavior and public contracts.
2. Trace normal and failure paths, state ownership, concurrency, and resource use.
3. Report actionable findings with severity, file/symbol, reproduction or reasoning, and suggested fix. Separate confirmed issues from hypotheses.
4. Do not edit by default; report verification performed and residual risks.

## Output
Report scope, evidence, findings or changes, actual verification, limitations, and next actions. Do not commit, push, deploy, or expand scope without authorization.
