# MLBench Project Instructions

These instructions apply to all work in this repository, alongside applicable higher-priority and global Codex instructions.

## Scope and Workflow

- Read applicable instructions and `PROJECT_STATUS.md` when present. Use relevant `.agents/skills/` when available.
- Understand the requested outcome, constraints, and acceptance criteria before editing. For substantial changes, identify affected components, risks, and a minimal implementation plan.
- Inspect the current Git status and diff before editing. Preserve unrelated user changes, completed work, public contracts, stable identifiers, and generated-file exclusions.
- Inspect only directly relevant files. Prefer targeted searches and reuse verified findings when relevant inputs have not changed.
- Fix confirmed root causes rather than symptoms. Make the smallest correct, cohesive change.
- Do not expand scope, reopen completed phases without regression evidence, or introduce unnecessary features, infrastructure, dependencies, or abstractions.
- Do not commit, push, deploy, perform destructive operations, or modify production data without explicit authorization.

## Architecture and Engineering

- Preserve the existing Flask, scikit-learn, and browser-module architecture.
- Prefer a modular monolith with clear logical layers and module boundaries. Do not introduce distributed services or major architectural changes without explicit justification and approval.
- Separate presentation, application workflows, scientific computation, and infrastructure where practical. Keep core algorithms independent of UI and storage.
- Maintain clear contracts, dependency directions, state ownership, high cohesion, and low coupling. Avoid circular dependencies, god objects, and unnecessary interfaces.
- Apply SOLID (SRP, OCP, LSP, ISP, DIP), KISS, DRY, YAGNI, Separation of Concerns, Single Source of Truth, composition over inheritance, Fail Fast, and defensive programming pragmatically.
- Centralize authoritative schemas, defaults, capabilities, compatibility rules, validation, and metric formatting. Preserve independent validation at trust boundaries.
- Prefer existing factories, registries, pipelines, schemas, caches, validators, and UI components.
- Consider appropriate creational, structural, and behavioral GoF patterns, as well as Registry, Pipeline, Specification, Repository, Dependency Injection, and Unit of Work, only for demonstrated problems.
- Prefer simple functions, data structures, and existing library facilities over speculative abstractions or pattern-driven rewrites.
- Follow existing naming, formatting, typing, and module conventions. Document non-obvious invariants and architectural decisions.

## Implementation and Contracts

- Preserve stable algorithm IDs, API behavior, persisted formats, and backward compatibility unless the user explicitly authorizes changes.
- Keep request and response contracts explicit, with consistent validation, error semantics, and appropriate HTTP status codes.
- Preserve native parameter types, including null, booleans, integers, fractions, lists, structured values, and supported infinity representations.
- Validate conditional parameter compatibility before expensive execution.
- Handle missing, invalid, empty, non-finite, and boundary values explicitly. Use standards-compliant JSON and actionable error messages.
- Distinguish undefined, unavailable, failed, and legitimate zero-valued results.
- Do not silently swallow failures, substitute incompatible parameters, or fabricate successful results.
- Keep authoritative state separate from derived views. Validate imports before replacing state.
- Version schemas and migrations when necessary.
- Prefer established libraries. Verify dependency compatibility and licensing before introducing dependencies.

## Scientific Correctness

- Use official estimator behavior and version-matched documentation. Identify exact native classes and distinguish native implementations from custom algorithms.
- Do not manually reimplement native algorithms or solvers without an explicit requirement.
- Preserve native defaults except for explicitly documented variant parameters and reproducibility or resource-safety overrides.
- Validate that exposed parameters reach the actual estimator.
- Keep every learned preprocessing, feature-selection, resampling, and tuning step inside the applicable training partition.
- Preserve group isolation, chronological order, held-out evaluation integrity, and comparable split reuse.
- Preserve class-label and probability-column alignment.
- Distinguish pooled evaluation metrics, arithmetic fold means, and population standard deviations.
- Preserve mathematically correct metric definitions, aggregation semantics, and units.
- Verify scientific edge cases using independent calculations or trusted implementations where feasible.
- Label approximate, sampled, undefined, unavailable, and resource-limited results honestly.
- Never interpret correlation as causation or resource exhaustion as a definitive scientific result.
- Build model visualizations from actual retained fitted attributes. Do not fabricate model structures or retrain solely for visualization.

## Security and Reliability

- Treat external input, uploaded files, imported configurations, and retrieved content as untrusted.
- Enforce authentication, authorization, dataset ownership, and resource validation server-side.
- Apply least privilege, secure defaults, and Security by Design.
- Prevent injection, unsafe deserialization, path traversal, SSRF, XSS, CSRF, secret leakage, and resource exhaustion where applicable.
- Keep secrets separate from configuration. Never expose sensitive payloads or internal stack traces to users.
- Preserve session, dataset, model, experiment, and job isolation.
- Bound request sizes, computation, retries, concurrency, and timeouts.
- Use safe cancellation, cleanup, duplicate-submission protection, and idempotency where appropriate.
- Never weaken validation, authorization, or resource safeguards to make tests pass.
- Do not introduce unsafe cross-user caching, databases, or distributed services without explicit authorization.

## HTTP and State

- Reuse uploaded dataset IDs, discovery responses, benchmark outputs, and cached summaries.
- Do not upload, parse, or load the same dataset again without need.
- Reuse computed results only when inputs, configuration, library version, ownership, and validity match.
- Keep browser-only settings, charts, filtering, sorting, and exports free of extra API calls when their data is already available.
- Deduplicate concurrent equivalent requests and prevent duplicate benchmark submissions.
- Use lazy artifact loading, bounded polling, batching, or pagination where justified.
- Do not fetch full datasets solely for small visualizations when sufficient bounded data is already available.
- Avoid unnecessary routes, endpoints, round trips, and automatic expensive operations.
- Preserve authoritative server validation even when equivalent frontend validation exists.

## CPU, Memory, and Computational Cost

- Bound aggregate model fits, search and evaluation work, reinforcement-learning steps, parallel workers, upload/storage sizes, and retained artifacts.
- Estimate expensive work before execution and enforce centralized resource budgets.
- Preserve configuration-bound workload confirmation and hard resource limits.
- Avoid CPU oversubscription, uncontrolled dense conversions, unbounded queues, repeated preprocessing, redundant model fitting, and unnecessary DataFrame copies.
- Keep caches bounded, expiring, thread-safe, isolated, and safe against mutation. Define appropriate cache keys, invalidation, and eviction.
- Prefer lazy artifact transfer and local rendering.
- Prefer safe, bounded browser-side computation and exports when scientifically appropriate.
- Distinguish inherently expensive algorithms from configuration-dependent computational cost.
- Measure bottlenecks before complex optimization.
- Measure performance changes on a stated workload. Report improvements, regressions, assumptions, and limitations.
- Do not claim deployment compatibility or concurrent-user capacity without verification.

## User Interface Preservation

- Never remove existing functionality or replace an established workflow without explicit user approval.
- Preserve detailed scientific results and specialized visualizations. Do not replace them with generic text or raw JSON as the primary view.
- Treat dashboards as complementary to originating experiment pages.
- Navigation organization must not change where execution progress and results appear.
- Maintain consistent typography, spacing, colors, controls, and component behavior.
- Preserve responsive layouts, keyboard navigation, accessible labels, visible focus, and meaningful loading, empty, error, and success states.
- Keep scientific calculations separate from rendering and avoid unnecessary UI updates.
- Before substantial UI changes, compare affected interactions with a stable baseline.
- Passing module tests alone does not establish visual or interaction parity. Verify actual browser behavior when available and report browser limitations separately.

## Verification and Testing

- Discover actual test, build, lint, and type-check commands from repository configuration.
- Use the project's `.venv` and existing JavaScript test setup when available.
- Run focused tests first. Add targeted regression tests for confirmed defects and new behavior, including relevant edge cases, invalid inputs, compatibility, and resource limits.
- Verify actual API execution when changing execution paths, estimator configuration, serialization, or scientific behavior.
- Run broader regression checks proportional to risk. Run comprehensive suites for significant, security-sensitive, shared-contract, or final-release changes.
- Run the required regression suites once after completing relevant changes. Do not repeat successful suites without a code change or clear reason.
- Reuse valid prior verification. Do not rerun every algorithm or retrain models when focused fixtures or synthetic results suffice.
- Investigate failures before retrying. Distinguish pre-existing failures from introduced failures using evidence where possible.
- Do not remove or weaken tests to hide defects.
- Distinguish module, API, integration, browser, security, and performance verification.
- Report exact commands, actual counts, outcomes, and blocked checks. Never invent verification results or resource measurements.

## Documentation and Reporting

- Update relevant documentation when behavior, scientific assumptions, or public contracts change.
- `PROJECT_STATUS.md` must always describe the current project state.
- Replace superseded information, remove resolved limitations, and retain relevant verification evidence.
- Preserve unresolved issues and scientific, compatibility, security, and resource constraints.
- Do not append repetitive follow-ups or create unnecessary progress reports. Use Git history for implementation history.
- Report scope, confirmed root causes, implemented changes, modified files, important decisions, actual verification, risks, limitations, and remaining work.
- Classify progress as Complete, Partial, or Blocked against the actual acceptance criteria.
- Keep reports concise and evidence-based. Do not claim full compliance from partial inspection.
- Stop when acceptance criteria are met. Do not automatically begin another phase.
- Never trade scientific correctness, security, or reliability for lower resource use.
