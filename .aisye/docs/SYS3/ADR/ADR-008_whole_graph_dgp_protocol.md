# ADR-008: Whole-graph DGP backend contract (`fit` / `sample` / `intervene`)

Record of architecture decision (authoritative).

**Date:** 2026-12-22
**Level:** System architecture (SYS3), software design (SWE2)
**Status:** Accepted
**Motivated by:** [FR-CAUS-01](../../SYS2/SYS2-REQUIREMENTS.md#32-causal-dgp-based-tabular-generators-syf-caus), [FR-CAUS-02](../../SYS2/SYS2-REQUIREMENTS.md#32-causal-dgp-based-tabular-generators-syf-caus), [NFR-MOD-01](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements), [NFR-REPRO-01](../../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)
**Deciders:** badgers project team (siebert, accepted 2026-12-22)

---

## Context

The DGP backend protocol (`badgers.core.dgp/base.py`) requires
every backend to expose per-node evaluation verbs: `fit_node`, `response`, `draw_noise`,
`structural`, plus the `pick_parameters` hook (uncertainty pinning) and the generic cascade
algebra in `DGPMixin`. This forces adapters to *disassemble* causal libraries that are natively
whole-graph:

- **DoWhy/gcm** (`gcm.py`, ~350 lines): noise ownership inversion (badgers caches empirical
  residuals and draws them with its own rng), a stateful pending-capture coupling between
  `response` and `draw_noise` for classifier nodes, and per-backend NaN-cascade recipes.
- **PyMC** (`pymc.py`, ~400 lines): op-by-op graph rebuild to fight pytensor static shapes,
  so per-node parameter expressions can be evaluated at all.
- Every backend re-implements the same row-batch evaluation recipes; the "generic algebra" the
  protocol centralizes is the smallest part of each adapter.

Meanwhile, the *reason* for the per-node split (row-conditioned intervention) was assumed to be
irreducible, but spike evidence (2026-12-22) shows every candidate backend supports batched
per-row propagation internally:

| Backend | Mechanism | Measured (10k rows, 4-node linear-Gaussian, per-row pinned values) |
|---|---|---|
| DoWhy/gcm | vectorized `mechanism.evaluate(parents_matrix, noise_vector)` per node | 0.001 s |
| PyMC | compiled pytensor node functions on (n, d) parent matrices | 0.44 s |
| pgmpy LGBN (naive) | `simulate(do=…, evidence=…)` per row | ~77 s |
| pgmpy LGBN (affine batch) | do-surgery once, `mean0 + vals·Cᵀ + ε` (covariance independent of pinned values) | 0.002 s |

## Decision

1. **The DGP protocol is a whole-graph contract of three verbs: `fit(X)`, `sample(rng, n)`,
   `intervene(rows, nodes, values, rng)`, plus `graph` and `column_mapping`.**
   `response`, `draw_noise`, `structural`, `fit_node` and `pick_parameters` leave the public
   protocol. Per-node decomposition, noise drawing and NaN handling become backend-private
   implementation detail; the generic cascade algebra in `DGPMixin` is removed (backends own
   their cascades) or reduced to shared helpers no longer part of the contract.
2. **Batched per-row intervention is a backend implementation concern.** The contract states
   only the semantics (pin values at `nodes` on the given rows, recompute all descendants with
   fresh noise, touch nothing else). Each backend chooses its strategy: per-node vectorized
   sweeps (gcm, PyMC), the affine-batch trick (pgmpy linear-Gaussian), or per-row calls (small
   graphs). Performance is benchmarked per backend (ADR-005 compare gate).
3. **pgmpy joins as a third optional backend** (`badgers[dowhy]`, `badgers[pymc]`,
   `badgers[pgmpy]` extras; lazy imports preserved). A linear-Gaussian `PgmpyDGP` adapter
   (~60 lines under the whole-graph contract) is the first adapter that *delegates* instead of
   *disassembles* — the intended shape of the new protocol.
4. **Uncertainty pinning moves behind `intervene`/`sample`**: the PyMC backend resolves its ONE
   coherent posterior draw inside the call (from the caller's rng) instead of through the
   `pick_parameters` protocol hook and the `views.py` view layer.
5. **No backward compatibility**: pre-1.0 semver (SYS2 §10); the breaking change is documented
   in the changelog (NFR-IOP-01) and lands in the v0.2.0 release (PM decision 2026-12-22:
   v0.1.2 folded into v0.2.0).

## Rationale

- Badgers owns *selection, injection and labels*; causal machinery (fitting, sampling, do-surgery,
  batching) belongs to the backend library — one integration boundary instead of six per-node
  obligations ([FR-CAUS-02](../../SYS2/SYS2-REQUIREMENTS.md#32-causal-dgp-based-tabular-generators-syf-caus)).
- Spike evidence removes the performance objection: all three backends batch row-wise
  propagation with library-native mechanisms; none exposes per-row `do` values natively, so the
  per-node protocol was never buying expressiveness the libraries lack — it was paying for it.
- The reproducibility contract (NFR-REPRO-01) is unaffected: all randomness still enters
  through the caller's `rng`; backends must draw every random value from it (scalar `seed`
  plumbing in pgmpy becomes a documented adapter-internal adaptation).
- New-backend cost drops from ~350–400 lines of disassembly to ~60 lines of delegation, which
  is the practical meaning of "connecting to other causal inference backends".

## Consequences

- `tests/core/test_import_hygiene.py` wording extends to `pgmpy` (SWR-CAUS-02 criterion).
- `views.py` (uncertainty views) and `edits.py` (structure edits) are rewritten on the
  whole-graph contract; edit views that replace node mechanisms become backend-cooperative
  operations instead of per-node mechanism swaps.
- Conformance tests per backend are redefined against the three verbs (semantics-level, not
  per-node reference implementations).
- Version pin: `pgmpy>=1.1` (1.x API; 0.1.x renamed classes and sampling internals).
- Exact sample values are reproducible only within a pinned pgmpy version (its sampling
  internals changed across 1.x); tests use distribution-level checks. Recorded as RSK-07 (PM §6).

## Amendment 2026-12-22 — pgmpy backend dropped

Decision point 3 is **reversed**: pgmpy does not join as a backend. A six-strategy benchmark
(`benchmarks/generators/tabular_data/_causal_backends.py`, same graph / same interventions,
2000 rows, 200 intervened rows, median of 3) measured the propagation cost of every candidate
form: the algebra 0.7 ms, PyMC adapter 8.8 ms, native `pm.do` 174 ms, pgmpy per-row do-loop
383 ms, gcm per-row `interventional_samples` 1597 ms, gcm single-call (full-length value
sequence) 6.5 ms. pgmpy's API (`simulate(do=…)`) offers no vectorized path for per-row pinned
values, and the adapter would be a per-row loop or a bespoke reimplementation of the algebra
on top of pgmpy's CPD math — paying the library boundary to lose the performance. The
cross-backend equivalence tests in `tests/benchmarks/test_causal_backends.py` keep the pgmpy
strategy as a semantics reference. The two shipped backends remain DoWhy/gcm (`GcmDGP`)
and PyMC (`PymcDGP`). A version-pin consequence specific to a pgmpy adapter (RSK-07's
original wording) lapses with this decision; the RSK-07 concern stays for the shipped
libraries' internals.

## Rejected Alternatives

| Alternative | Reason for rejection |
|---|---|
| Keep the per-node protocol and translate each new library onto it | Adapter cost grows with every backend; the spike showed the per-node split buys no speed (batching is backend-private anyway) and no expressiveness libraries lack |
| Whole-graph `simulate(do=…, evidence=…)` per row as the only intervention path | ~77 s per 10k rows on pgmpy — acceptable only as a backend's private fallback, not the contract |
| Two-tier protocol (per-node *and* whole-graph verbs, backends pick) | Two conformance surfaces, the exact complexity the decision removes |
