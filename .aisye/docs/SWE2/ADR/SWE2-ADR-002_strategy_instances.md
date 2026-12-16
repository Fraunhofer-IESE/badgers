# SWE2-ADR-002: Strategy parameters are instances; registry factories are construction helpers

Record of architecture decision (software level, not mirrored in-repo).

**Date:** 2026-12-16 (supersedes the proposed registry-resolution wording)
**Level:** Software architecture (SWE2)
**Status:** Accepted
**Motivated by:** [ADR-006](../../SYS3/ADR/ADR-006_shared_ood_samplers.md), [NFR-MOD-02](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements), [SWR-NFR-MOD-02](../../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements)
**Deciders:** badgers project team (siebert, 2026-12-16)

---

## Context

Generators take a strategy parameter (selector, OOD sampler). Two possible conventions:
pass strategy *instances*, or pass string *names* resolved through a registry at
`generate()` time. The selector contract has always been instance-only ("no registry, no
base class"); the outlier generators additionally accepted a string, resolved via
`create_out_of_distribution_sampler`.

## Decision

Strategy parameters are **instances** everywhere — one calling convention for all strategy
roles:

- Generators accept a `Selector` / `Sampler` instance (or `None` where a family default
  exists; the outlier default is a `ZScoreSampler()`).
- Strings are not accepted at `generate()` time; an invalid type raises a clear error.
- The `create_*_sampler(name)` factories in `badgers.core.sampling` remain public
  **construction helpers** for users, never called from a generator.

The outlier generators were aligned with this decision on 2026-12-16 (string branch
removed; docstrings, ADR-006 mirrors and in-repo docs updated).

## Rationale

- One convention across selector, sampler and DGP roles — the selector contract already
  defined it ([ADR-006](../../SYS3/ADR/ADR-006_shared_ood_samplers.md)).
- Type-safe: errors surface at construction/first call, not as a string-key miss at
  `generate()` time.
- Registry keys do not become part of the public API surface of `generate()`
  ([SWR-NFR-IOP-01](../../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements));
  a new strategy is used by instantiating it, not by registering a key
  ([NFR-MOD-02](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)).

## Consequences

- Callers construct and parameterize strategies themselves — consistent with the project
  principle "library, not decision maker".
- The string form of the outlier generators is no longer supported (removed 2026-12-16).
- `SWC-CORE-SMP` owns the sampler classes and the helper factories; `SWC-GEN-TAB` depends
  only on the `Sampler` type and the default instance it constructs.

## Rejected Alternatives

| Alternative | Reason for rejection |
|---|---|
| Name resolution at `generate()` time | Two conventions in one API; registry keys become de-facto public API; errors surface late |
| Module-level dispatch dictionaries in generators | Duplicated registries; generator-side edits for every new strategy |
