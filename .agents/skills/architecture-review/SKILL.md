---
name: architecture-review
description: Review architecture, boundaries, dependencies, and deployment trade-offs; use for architecture audits or major design decisions.
---

# Architecture Review

Follow applicable AGENTS.md and user scope. If no AGENTS.md exists, use safe, minimal, evidence-based engineering practices.

## Procedure
1. Map entry points, modules, runtime tiers, data ownership and dependency directions from actual files.
2. Identify concrete coupling, cycles, duplicated authority, and boundary violations; cite paths and symbols.
3. Compare the current design with the simplest viable alternative; distinguish logical layers from deployment tiers.
4. Rank findings by impact and confidence; propose targeted changes with migration and compatibility risks. Default to read-only.

## Output
Report scope, evidence, findings or changes, actual verification, limitations, and next actions. Do not commit, push, deploy, or expand scope without authorization.
