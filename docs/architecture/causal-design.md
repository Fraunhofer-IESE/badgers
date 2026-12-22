# Causal defect family

The causal generators answer a different question from the rest of the library: not "replace
these cells with bad values" but "if this cell is bad, what does that imply for the rest of the
record?" That requires a model of how the columns depend on each other, and that model is the
`DGP`.

The design has four layers. Each layer knows only about the layer below it.

## 1. Structure — static, user-provided

- the structural `nx.DiGraph` (latent variables),
- the `column_mapping` (node → integer column),
- an optional observation `nx.DiGraph` (measurement nodes, `R_<name>` indicator nodes,
  derivation edges).

Validation lives in `badgers.core.causal_graph` as plain functions.

## 2. Fitted knowledge — the `DGP` protocol

A backend is a **whole-graph** causal engine behind three verbs (ADR-008):

| Verb | Meaning |
|---|---|
| `fit(X)` | fit every node's mechanism from the data (backend-private strategy) |
| `sample(rng, n)` | `n` fresh joint rows from the fitted model |
| `intervene(rows, nodes, values, rng)` | Pearl surgery on GIVEN rows: pin the nodes at `values` (per-row arrays), recompute ALL descendants with fresh noise, touch nothing else |

Plus the two structure attributes every consumer needs: `graph` and
`column_mapping`.

The per-node decomposition (noise drawing, batching, NaN handling,
parameter-uncertainty pinning) is the backend's PRIVATE implementation
detail — nothing outside the backend may depend on it. All randomness
enters through the caller's `rng` (the DGP stays immutable and rngless in
spirit: `sample`/`intervene` take the rng, nothing retains it).

## 3. Batched propagation — a backend concern

The contract states only the SEMANTICS of an intervention; the batched
per-row strategy is each backend's private choice:

- the gcm backend delegates per node to the mechanism's own
  `evaluate(parents, noise)` (rounded discrete predictions, class CDFs)
  while badgers draws the noise with the caller's rng;
- the PyMC backend resolves ONE coherent posterior draw per
  `sample`/`intervene` call (from the caller's rng) and runs its compiled
  node functions on whole (n, d) parent matrices.

Badgers ships NO backend of its own: every concrete mechanism lives in an
optional extra. There is no default backend — a missing `dgp=` is a hard
error.

NaN-cascade semantics are part of the contract: a NaN parent propagates
to the child; a NaN child with finite parents is recomputed to a finite
value.

## 4. Deficit algebra — written once, backend-blind

The intervention semantics are shared by every backend (the private
the topological cascade walk in the base class `badgers.core.dgp.base.DGP`):

- `intervene(rows, nodes, values=None, *, rng=None)` — Pearl surgery on given rows: fix the
  nodes, recompute **all** descendants in topological order with fresh noise; intervened nodes
  stay pinned.
- `sample(rng, n)` — draw a fresh dataset from the fitted model.

Parameter uncertainty is resolved INSIDE each call (one coherent draw per
cascade, chosen from the caller's rng) — there is no pinning hook in the
protocol.

## Backend selection

**Object injection only** — `dgp=...` in the constructor, or `use_dgp(dgp)`.

- Deficit semantics live in the generators; they never see which backend ran.
- The generator carries **no structure of its own**: `CausalGenerator.__init__` accepts only
  `random_generator=` and `dgp=`, and derives its `graph` / `column_mapping` views from the DGP.
- There is no generator-side `fit` and no implicit default backend — a missing `dgp=` is a hard
  error.
- Unfitted DGPs are fitted lazily on the first `generate(X)`.

```python
from badgers.core.dgp.backends import GcmDGP
from badgers.generators.tabular_data.missingness import CausalMissingnessGenerator

dgp = GcmDGP(make_gcm_scm(graph, column_mapping)).fit(X)   # fit ONCE, on clean X
missingness = CausalMissingnessGenerator(random_generator=rng, dgp=dgp)
drift = CausalDriftGenerator(random_generator=rng, dgp=dgp)   # share the same world
```

Sharing one fitted DGP across a pipeline guarantees a single coherent world for the whole
pipeline. Fitting lazily inside each generator would fit the second one on already-contaminated
data.

## Why this shape

| Decision | Reason |
|---|---|
| Whole-graph verbs (`fit`/`sample`/`intervene`) | Any SCM library can be adapted by wrapping it whole (ADR-008); the backend owns its own per-node machinery. |
| Immutable, rngless DGP | No hidden state; a cascade is a pure function of `(dgp, rng, rows)`. |
| No implicit default backend | Silent fallbacks make results irreproducible; an explicit `dgp=` is one line. |
