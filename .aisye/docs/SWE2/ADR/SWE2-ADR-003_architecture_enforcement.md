# SWE2-ADR-003: Import-linter contracts as the architectural-enforcement mechanism

Record of architecture decision (software level, refines [ADR-007](../../SYS3/ADR/ADR-007_import_contracts.md)).

**Date:** 2026-12-16
**Level:** Software architecture (SWE2)
**Status:** Accepted
**Motivated by:** [NFR-MOD-01](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements), [SWR-NFR-MOD-01](../../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements), [SWR-NFR-MOD-02](../../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements)
**Deciders:** badgers project team (pending review)

---

## Context

SWE2 §3 documents dependency directions between SWCs. A documented architecture without a
mechanism decays; the layering must be checkable exactly at SWC granularity.

## Decision

Map each SWC boundary of SWE2 §6 to an `import-linter` contract in `pyproject.toml`, run by
`lint-imports` in CI ([ADR-007](../../SYS3/ADR/ADR-007_import_contracts.md)):

- `SWC-CORE-BASE/SEL/SMP/DGP` (all of `badgers.core`) must not import `badgers.generators`.
- `badgers.generators` must not import `badgers.core.dgp.backends` — backends arrive by
  injection ([SWR-IF-04](../../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements)).
- The library must not import `benchmarks` ([SWC-BENCH](../SWE2-SOFTWARE-ARCHITECTURE.md#6-container-descriptions) is a pure consumer).
- Layers contract: `generators → dgp → selectors → utils`.

## Rationale

- SWC boundaries are import boundaries in a source-level decomposition; import-linter
  checks exactly the artifact the architecture claims.
- Zero runtime cost: enforcement is development-time.

## Consequences

- A legitimate future exception needs a contract change (documented ADR), not an ignore
  list that would erode the architecture silently.
- Rules not expressible as import contracts (lazy-import hygiene for `pymc`, `dowhy`,
  `pytensor`) remain a dedicated test (`tests/core/test_import_hygiene.py`).

## Rejected Alternatives

| Alternative | Reason for rejection |
|---|---|
| Code review only | Not systematic; contracts catch violations before review |
| Runtime assertions of dependency direction | Runtime cost in a library with no runtime budget ([SWR-NFR-PERF-01](../../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements)) |
