---
name: security-audit
description: Review repository security, trust boundaries, authorization and data handling.
---

# Security Audit

Follow applicable AGENTS.md and user scope. If no AGENTS.md exists, use safe, minimal, evidence-based engineering practices.

## Procedure
1. Map inputs, trust boundaries, sensitive data, authentication and authorization paths.
2. Inspect validation, injection risks, file handling, dependency exposure, secrets, and resource limits as applicable.
3. Use safe local checks only; do not attack external systems or expose secrets.
4. Report evidence, impact, remediation and coverage limitations; default read-only.

## Output
Report scope, evidence, findings or changes, actual verification, limitations, and next actions. Do not commit, push, deploy, or expand scope without authorization.
