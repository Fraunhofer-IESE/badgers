# ADR-004: Vectorized NumPy over Python loops

Record of architecture decision (authoritative). Origin: in-repo ADR `docs/architecture/adr/` (kept in sync).

**Date:** 2026-06-26
**Level:** System architecture (SYS3)
**Status:** Accepted
**Motivated by:** [NFR-PERF-02](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements), [SHN-008](../../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn)
**Deciders:** badgers project team

---

## Context

Generators often produce many samples at once. Per-row RNG calls and per-column pandas `.iloc`
accesses inside Python loops were orders of magnitude slower than batched NumPy operations
(e.g. an O(d²) `np.prod(sin_phis[:i])` pattern in `random_spherical_coordinate`).

## Decision

All generator implementations prefer batched/vectorized NumPy operations over Python-level
loops when `n_samples` can be large. Canonical patterns: (1) per-row RNG → batched RNG calls
(`size=(n, d)`), (2) per-column `.iloc`/`.choice` → integer array indexing
(`X.values[row_idx, np.arange(d)]`), (3) batch variants (`axis=`) for single-sample utilities.
Exceptions: small `n_samples` (≤ 10) and algorithms with inherent sequential state
(e.g. rejection sampling of unknown length).

## Rationale

- **Performance:** linear row scaling on the common path ([NFR-PERF-02](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)), acceptable
  benchmark-loop runtime ([SHN-008](../../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn)).

## Consequences

- Two APIs for some utilities (single-sample and batch).
- `DataFrame.iloc[:, i]` inside a loop is treated as a code smell in review.
- The O(d²) spherical-coordinate pattern was fixed to O(d) via `np.cumprod`.

## Rejected Alternatives

| Alternative | Reason for rejection |
|---|---|
| Python loops with per-row RNG calls | Orders of magnitude slower; violates linear scaling |
