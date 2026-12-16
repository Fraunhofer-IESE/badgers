# ADR-003: Benchmark registration via auto-discovered modules

Record of architecture decision (authoritative). Origin: in-repo ADR `docs/architecture/adr/` (kept in sync).

**Date:** 2026-06-24
**Level:** System architecture (SYS3)
**Status:** Accepted
**Motivated by:** [NFR-PERF-01](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements), [NFR-MOD-02](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)
**Deciders:** badgers project team

---

## Context

Benchmark definitions were coupled to the runner: adding a generator to the suite meant editing
a central list, conflicting with `benchmarks/` staying a pure consumer of the library.

## Decision

Each generator category has a `_*.py` registration module in
`benchmarks/generators/<data_type>/` that imports generator classes and calls
`register(GeneratorBenchmark(...))`. The registry auto-discovers these modules. Constraint:
`OutlierSamplingGenerator` with the joint-histogram sampler only benchmarks on 2D scenarios
(`SCENARIO_SMALL_BLOBS`, at most 5 columns).

## Rationale

- **Performance verification:** every generator gets a benchmark with one `register()` call
  ([NFR-PERF-01](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)).
- **Extensibility:** benchmark definitions decoupled from the runner; the library is never
  imported by the benchmark's registry beyond generator imports ([NFR-MOD-02](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)).

## Consequences

- A typo in a filename silently drops a benchmark; mitigated by `tests/benchmarks/test_registry.py`.
- Scenario constraints (dimension limits) must be respected per sampler.

## Rejected Alternatives

| Alternative | Reason for rejection |
|---|---|
| Central benchmark list edited per generator | Couples consumer to runner; contradicts consumer-only boundary |
