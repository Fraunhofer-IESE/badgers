# Runtime scenarios

Two flows carry almost all of the runtime behaviour. Everything else is a variation on them.

## Scenario 1 — a plain `generate()` call

A non-causal generator: the selector picks rows, the sampler (or the generator itself) writes
new values, the output is returned.

```mermaid
sequenceDiagram
    autonumber
    actor U as Caller
    participant G as Generator
    participant D as preprocess_inputs
    participant S as Selector
    participant M as Sampler

    U->>G: generate(X, **params)
    G->>D: validate + convert to numpy
    D-->>G: X (numpy)
    G->>S: selector(X, targets)
    S-->>G: {column: mask or score}
    G->>G: realize spec with rng.random(n) < spec
    G->>M: sample(rng, X, columns, n)
    M-->>G: replacement values
    G->>G: write values, record labels
    G-->>U: Xt
```

Key properties:

- The RNG is **always caller-supplied**; no generator holds global state.
- `preprocess_inputs` is the only place that knows about pandas vs numpy.
- The generator records per-row labels (`get_outliers_labels()`, …) so the caller can score
  the effect of the deficit afterwards.

## Scenario 2 — a causal cascade

A causal generator does not invent values; it asks a fitted `DGP` to propagate an
intervention through the graph.

```mermaid
sequenceDiagram
    autonumber
    actor U as Caller
    participant G as CausalGenerator
    participant DGP as DGP (fitted)

    U->>G: generate(X, **params)
    G->>G: _require_dgp(X) — fit lazily if unfitted
    G->>G: selector picks target rows
    G->>DGP: intervene(rows, nodes, values, rng=rng)
    Note over DGP: backend-private: resolve one coherent<br/>parameter draw from rng (pin)
    Note over DGP: topological walk over descendants,<br/>recompute each node, fresh noise
    DGP-->>G: intervened rows
    G-->>U: Xt
```

Key properties:

- The generator **never sees which backend ran**. Backend selection is object injection only
  (`dgp=...` in the constructor, or `use_dgp(dgp)`).
- A missing `dgp=` is a hard error — there is no implicit default backend.
- An unfitted DGP is fitted lazily on the first `generate(X)`. Fit it explicitly on clean data
  if the pipeline injects several deficits in sequence, otherwise the second generator fits on
  already-contaminated data.
- Parameter-uncertainty pinning is resolved inside the backend from the caller's rng — one
  coherent draw per `sample`/`intervene` call; the protocol has no pinning hook.

## Scenario 3 — chaining generators

`badgers.core.pipeline.Pipeline` applies generators in insertion order, threading `Xt` into the
next `generate`:

```python
from badgers.core.pipeline import Pipeline

pipeline = Pipeline({
    "noise": AdditiveNoiseGenerator(random_generator=rng),
    "outliers": OutliersGenerator(random_generator=rng),
})
Xt = pipeline.generate(X, params={"noise": {"distribution": dist}})
```

`params` is keyed by generator name; a generator with no entry is called with no extra
arguments. The pipeline is deliberately **not** compatible with `sklearn.pipeline.Pipeline`.
