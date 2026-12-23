# ADR-006: Outlier value synthesis owned by shared OOD samplers

Record of architecture decision (authoritative). Origin: in-repo ADR `docs/architecture/adr/` (kept in sync).

**Date:** 2026-10-25
**Level:** System architecture (SYS3)
**Status:** Accepted
**Motivated by:** [NFR-MOD-02](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements), [NFR-MOD-01](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements), [SHN-006](../../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn)
**Deciders:** badgers project team

---

## Context

Outlier value synthesis was implemented inside the outlier generators. The causal outlier
generator needed the same algorithms and users wanted to reuse them in custom pipelines;
duplicating algorithms per generator meant a new strategy required a new generator class in two
places.

## Decision

All non-causal outlier value synthesis is delegated to the reusable OOD samplers in
`badgers.core.sampling`. One generic `OutlierSamplingGenerator` takes a sampler *instance*
as a `generate()` parameter (`None` defaults to `ZScoreSampler()`); the string registry
(`create_out_of_distribution_sampler`) stays a construction helper in core, never called by
a generator. `CausalOutlierPropagationGenerator` consumes the same samplers for its
perturbation nodes.

## Rationale

- **Extensibility:** a new strategy is a new sampler, not a new generator class, for both
  outlier families ([NFR-MOD-02](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements), [SHN-006](../../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn)).
- **Modularity:** one strategy set, one interface (`sample(rng, X, columns, n)`) ([NFR-MOD-01](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)).

## Consequences

- `badgers.core.sampling` becomes a public surface that must stay stable ([NFR-IOP-01](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)).
- The generator keeps its responsibilities outside synthesis: selector owns count/targets, the
  generator copies seed rows, replaces cells, appends rows, records `get_outliers_labels()`.

## Rejected Alternatives

| Alternative | Reason for rejection |
|---|---|
| Sampling algorithms inside each generator | Duplication; a strategy needs changes in two generator classes |
