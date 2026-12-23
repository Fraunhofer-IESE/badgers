# ADR-005: Baseline-based regression detection

Record of architecture decision (authoritative). Origin: in-repo ADR `docs/architecture/adr/` (kept in sync).

**Date:** 2026-06-24
**Level:** System architecture (SYS3)
**Status:** Accepted
**Motivated by:** [NFR-PERF-01](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements), [MOE-PERF-01](../../SYS1/SYS1-DOMAIN.md#6-measures-of-effectiveness-moe)
**Deciders:** badgers project team

---

## Context

Performance work (ADR-004) needs proof that an optimization did not regress another generator.
Absolute timings are machine-dependent, so a fixed threshold is meaningless.

## Decision

Benchmarks support a baseline workflow: `python -m benchmarks run --iterations 10`,
`benchmarks baseline save --name <ref>`, `benchmarks compare --baseline <ref>`. Regression
thresholds: >20 % time increase or >30 % memory increase flags a regression in `comparator.py`.

## Rationale

- **Performance:** quantitative gate for optimization work; regressions detected before merge
  ([NFR-PERF-01](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements), [MOE-PERF-01](../../SYS1/SYS1-DOMAIN.md#6-measures-of-effectiveness-moe)).

## Consequences

- Baselines are local-only (`.benchmarks/baselines/` gitignored), so the gate is advisory
  rather than CI-enforced.
- Baseline snapshots must be re-saved after intentional performance changes.

## Rejected Alternatives

| Alternative | Reason for rejection |
|---|---|
| Fixed absolute time thresholds | Machine-dependent; meaningless across environments |
