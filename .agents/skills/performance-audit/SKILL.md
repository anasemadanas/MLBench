---
name: performance-audit
description: Investigate latency, CPU, memory, bandwidth, repeated requests or expensive computations.
---

# Performance Audit

Follow applicable AGENTS.md and user scope. If no AGENTS.md exists, use safe, minimal, evidence-based engineering practices.

## Procedure
1. Map triggers, endpoints, payloads, frequency, computation and cache behavior.
2. Measure baseline with available tools; distinguish measured from estimated costs.
3. Identify redundant work, unbounded operations and safe client-side opportunities. Evaluate cache keys, isolation, invalidation and limits.
4. Propose ranked optimizations and verification metrics; do not change architecture or train repeatedly without need. Default read-only.

## Output
Report scope, evidence, findings or changes, actual verification, limitations, and next actions. Do not commit, push, deploy, or expand scope without authorization.
