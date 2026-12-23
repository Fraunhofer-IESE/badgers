# ADR-007: Enforce layering with import contracts

Record of architecture decision (authoritative). Origin: in-repo ADR `docs/architecture/adr/` (kept in sync).

**Date:** 2026-11-02
**Level:** System architecture (SYS3)
**Status:** Accepted
**Motivated by:** [NFR-MOD-01](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements), [NFR-MOD-02](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements), [SHN-006](../../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn)
**Deciders:** badgers project team

---

## Context

The documented layering (`core` below `generators`, generators backend-blind, `benchmarks/` a
pure consumer) was verified by nothing, and the previous architecture documentation had drifted
from the code. Prose cannot keep a layering true: either it is checked, or it is a wish.

## Decision

Express the layering as `import-linter` contracts in `pyproject.toml`, run `lint-imports` in CI
alongside the tests: `badgers.core` must not import `badgers.generators`;
`badgers.generators` must not import `badgers.core.dgp.backends` (backends arrive by injection);
`badgers.core.dgp` must not import generators; the library must not import `benchmarks`; layers
contract `generators → dgp → selectors → utils`.

## Rationale

- **Modularity:** structural claims cannot silently rot; a violating import fails the build
  ([NFR-MOD-01](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)).
- **Extensibility:** generators compose contracts without touching core ([NFR-MOD-02](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements), [SHN-006](../../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn)).

## Consequences

- One new dev dependency (`import-linter`) and one CI step.
- The `layers` contract is coarser than the real design (a layer cannot be a descendant module
  of another layer), so the backend rule is a separate `forbidden` contract.
- Import hygiene for optional heavy dependencies (`pymc`, `pytensor`, `dowhy`) is not expressible
  as a contract and stays a test (`tests/core/test_import_hygiene.py`).

## Rejected Alternatives

| Alternative | Reason for rejection |
|---|---|
| Prose-only architecture documentation | Documentation drifts from code; nothing enforces the layering |
