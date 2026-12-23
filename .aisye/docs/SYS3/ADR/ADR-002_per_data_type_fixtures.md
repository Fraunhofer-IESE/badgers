# ADR-002: Per-data-type pytest fixture architecture

Record of architecture decision (authoritative). Origin: in-repo ADR `docs/architecture/adr/` (kept in sync).

**Date:** 2026-06-23
**Level:** System architecture (SYS3)
**Status:** Accepted
**Motivated by:** [NFR-ACC-01](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements), [SHN-007](../../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn)
**Deciders:** badgers project team

---

## Context

Tests were written as `unittest.TestCase` classes with a monolithic fixture module; fixtures
lived far from the tests that used them and parametrizing across input types was awkward.

## Decision

Use per-data-type `conftest.py` files with parametrized pytest fixtures
(`tests/generators/<data_type>/conftest.py`), type-prefixed fixture names
(`tabular_data`, `time_series_sine`, `graph_erdos_renyi`, `text_word_list`),
`test_<subject>__<behavior>` naming with a double-underscore separator, flat pytest functions
(no `unittest.TestCase`), and only numpy/pandas input types.

## Rationale

- **Statistical verification:** fixtures close to the semantics tests that verify generator
  behavior ([NFR-ACC-01](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements), [SHN-007](../../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn)).
- **Maintainability:** auto-discovered, directory-scoped fixtures; no monolithic fixture file.

## Consequences

- pytest's built-in parametrization covers the input-type matrix.
- Adding a modality means adding a `conftest.py` next to its tests.

## Rejected Alternatives

| Alternative | Reason for rejection |
|---|---|
| Monolithic fixture module | Fixtures drift from tests; awkward cross-type parametrization |
