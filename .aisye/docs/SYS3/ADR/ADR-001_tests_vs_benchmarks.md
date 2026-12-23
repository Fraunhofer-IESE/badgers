# ADR-001: Strict separation of tests and benchmarks

Record of architecture decision (authoritative). Origin: in-repo ADR `docs/architecture/adr/` (kept in sync).

**Date:** 2026-06-23
**Level:** System architecture (SYS3)
**Status:** Accepted
**Motivated by:** [NFR-PERF-01](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements), [NFR-ACC-01](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements), [SHN-005](../../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn)
**Deciders:** badgers project team

---

## Context

The `benchmarks/` package originally duplicated functional assertions through
`FunctionalCheck` / `FunctionalResult`, so correctness was asserted in two places with two
different sets of expectations. When a generator changed, both had to be updated and drifted.

## Decision

Unit tests (`tests/`) and performance benchmarks (`benchmarks/`) serve distinct purposes and
must not overlap. Unit tests catch logic bugs (small, varied per-type fixtures, fast, exact
assertions); benchmarks measure performance only (medium-large standardized scenarios, timed
iterations, performance stats). `FunctionalCheck` / `FunctionalResult` were removed.

## Rationale

- **Correctness:** `tests/` is the single source of truth; no dual expectations ([NFR-ACC-01](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)).
- **Performance:** benchmarks stay focused on timing/regression detection ([NFR-PERF-01](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)).
- **Maintainability:** one expectation set per generator ([SHN-005](../../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn)).

## Consequences

- A generator bug can never be "caught" by a benchmark run — intentional.
- Benchmark scenarios are standardized, not per-test-configurable.

## Rejected Alternatives

| Alternative | Reason for rejection |
|---|---|
| Keep functional assertions in benchmarks | Two expectation sets drift; slower test signal |
