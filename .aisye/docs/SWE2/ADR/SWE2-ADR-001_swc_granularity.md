# SWE2-ADR-001: One software component per system element (module granularity)

Record of architecture decision (software level, not mirrored in-repo).

**Date:** 2026-12-16
**Level:** Software architecture (SWE2)
**Status:** Accepted
**Motivated by:** [SYE-CORE-BASE](../../SYS3/SYS3-ARCHITECTURE.md#51-generator-foundation)…[SYE-BENCH](../../SYS3/SYS3-ARCHITECTURE.md#58-benchmark-framework), [NFR-MOD-01](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)
**Deciders:** badgers project team (pending review)

---

## Context

SYS3 §5 defines eight software-realized system elements (SYE). The software ships as one
pip package (OPT-MULTI-SWC not selected), so the SWC decomposition cannot use services or
deployables — it must choose a source-level granularity: per module, per package, or per
class.

## Decision

Define exactly one software component (SWC) per software-realized system element, at
package/subpackage granularity of the existing code tree:

`SWC-CORE-BASE`, `SWC-CORE-SEL`, `SWC-CORE-SMP`, `SWC-CORE-DGP`, `SWC-DGP-BE`,
`SWC-GEN-TAB`, `SWC-GEN-MOD`, `SWC-BENCH` (SWE2 §6).

Each SWC realizes exactly one SYE (TRR-12); its boundaries are import boundaries already
enforced by [ADR-007](../../SYS3/ADR/ADR-007_import_contracts.md) / [SWE2-ADR-003](SWE2-ADR-003_architecture_enforcement.md).

## Rationale

- One-to-one mapping keeps allocation (SWE2 §9) and verification (SWE5 §3) unambiguous.
- The import-contract boundaries in the code already match this granularity; no code
  restructuring is needed.
- Finer granularity (per class, e.g. separate SWC for `CausalGenerator`) would inflate
  bookkeeping without giving SWE3 or SWE5 more verification power.

## Consequences

- SWCs are not deployables: they share one process and one wheel; deployment is a single
  pip install (SYS3 §9).
- `SWC-BENCH` is an SWC although it is not shipped — TRR-12 requires every software SYE
  to be realized; its verification is development-time (SWE5).

## Rejected Alternatives

| Alternative | Reason for rejection |
|---|---|
| One SWC for the whole package | Destroys the TRR-16 allocation precision; SWE3/SWE5 could not verify per contract area |
| SWC per class (e.g., `CausalGenerator` separate) | Bookkeeping overhead without additional verification value; class-level detail belongs in SWE3 |
