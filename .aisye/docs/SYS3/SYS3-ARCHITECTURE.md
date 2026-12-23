# SYS3 — System Architectural Design

> **Purpose:** Describes how the system is structured: the forces that shape the
> architecture (architecture drivers), the subsystems and their responsibilities, the
> technology stack and the key interaction flows. Every significant design decision is
> recorded as an ADR in `docs/SYS3/ADR/`.
>
> **ASPICE equivalent:** SYS.3 (System Architectural Design).
>
> **Prerequisites:** NFRs from SYS2 §4 feed directly into the architecture drivers. The
> domain model from SYS1 §4 determines subsystem and data boundaries.
>
> **Output used by:** SWE1 (software requirements for the system elements allocated to
> software), SWE2 (the software architecture refines the subsystem structure), KNW (the
> model schema must match the subsystem boundaries), SYS4 (integration test cases per
> interaction scenario from §6, interfaces from §7), OPS (deployment architecture from §9).

**Document control** (see APPROACH §7.2)

| Status | Version | Authors | Reviewed by | Agreed with | Date |
|---|---|---|---|---|---|
| Draft | 0.1 | agent:copilot, human:siebert | siebert | badgers project team | 2026-12-11 |

**Grounding note:** this document describes the architecture that exists in the
repository ([docs/architecture/building-blocks.md](../../../docs/architecture/building-blocks.md),
import contracts enforced by `import-linter`, ADR log `docs/architecture/adr/0001–0007`).
As of the AISyE rollout (2026-12-11, siebert), the AISyE specifications under `.aisye/`
are the **authoritative** documentation: this document and the mirrored ADRs under
[ADR/](ADR/ADR-000_template.md) define the architecture of record; the in-repo ADR files remain the origin
history and are kept in sync with the mirrors.

---

## 1. Architecture Drivers

> Architecture drivers are the forces that shape design decisions. Business drivers are
> mapped to quality attributes, quality attributes to architecture decisions. A red dashed
> arrow marks a tension between two drivers.

```plantuml
@startuml
skinparam defaultFontSize 11
skinparam arrowColor #555555
skinparam packageStyle rectangle

skinparam rectangle {
  BackgroundColor<<business>>  #D6EAF8
  BorderColor<<business>>      #2E86C1
  FontColor<<business>>        #1A5276
  BackgroundColor<<quality>>   #D5F5E3
  BorderColor<<quality>>       #1E8449
  FontColor<<quality>>         #145A32
  BackgroundColor<<decision>>  #FDEBD0
  BorderColor<<decision>>      #CA6F1E
  FontColor<<decision>>        #784212
}

left to right direction

package "Business Drivers" {
  rectangle "Measure impact of data\nquality on pipelines"  <<business>> as B1
  rectangle "Reproducible, citable\nresearch (IESE)" <<business>> as B2
  rectangle "Open-source adoption\n(PyPI community)" <<business>> as B3
}

package "Quality Attributes" {
  rectangle "Reproducibility\n(NFR-REPRO-01)"   <<quality>> as QREP
  rectangle "Modularity &\nextensibility\n(NFR-MOD-01, NFR-MOD-02)" <<quality>> as QMOD
  rectangle "Performance &\nlinear scaling\n(NFR-PERF-01, NFR-PERF-02)" <<quality>> as QPERF
  rectangle "Local operation,\nno data egress\n(NFR-SEC-01)" <<quality>> as QSEC
}

package "Architecture Decisions" {
  rectangle "Layered contracts\narchitecture\n([ADR-007](ADR/ADR-007_import_contracts.md))"  <<decision>> as A7
  rectangle "Shared samplers &\nselector presets\n([ADR-006](ADR/ADR-006_shared_ood_samplers.md))" <<decision>> as A6
  rectangle "Vectorized NumPy,\nbenchmark baselines\n([ADR-004](ADR/ADR-004_vectorized_numpy.md), [ADR-005](ADR/ADR-005_baseline_regression_detection.md))" <<decision>> as A4
}

B1 --> QPERF : motivates
B1 --> QREP : motivates
B2 --> QREP : motivates
B3 --> QMOD : motivates
B3 --> QSEC : motivates
QREP --> A4 : shapes
QPERF --> A4 : shapes
QMOD --> A7 : shapes
QMOD --> A6 : shapes
QSEC --> A7 : shapes
QPERF .[#red;dashed]--> QMOD : tension: abstraction\nboundaries cost runtime\noverhead (accepted, small)

legend right
  |= Color    |= Level                 |
  |<#D6EAF8>  | Business driver        |
  |<#D5F5E3>  | Quality attribute      |
  |<#FDEBD0>  | Architecture decision  |
  | ——>        | motivates / shapes     |
  | .[#red]..> | tension                |
endlegend

@enduml
```

The drivers trace back to SYS1 (business drivers = [MSN-001](../SYS1/SYS1-DOMAIN.md#11-mission-msn),
[SH-001](../SYS1/SYS1-DOMAIN.md#3-stakeholders-sh)–[SH-006](../SYS1/SYS1-DOMAIN.md#3-stakeholders-sh))
and SYS2 (quality attributes = §4 NFRs).

---

## 2. Architecture Pattern

**Chosen pattern:** Layered architecture with dependency injection (one-way layering,
enforced by import contracts).

The system is a pure in-process Python library — no runtime services, no message bus, no
database. `badgers.core` holds modality-agnostic contracts (generator base, pipeline,
selectors, samplers, DGP protocol); `badgers.generators` implements concrete deficits per
modality on top of those contracts. Dependencies point strictly downward; the DGP backends
are injected into generators rather than named by them ([ADR-007](ADR/ADR-007_import_contracts.md)).

**Core principles:**
- **Library, not decision maker**: the system computes what the caller asks; it never
  decides which deficit, where, or how much — that is the caller's (P4, APPROACH §4).
- **Composition over reimplementation**: a generator is a composition of four small
  contracts (generate, selector, sampler, DGP), never a reimplementation of them.
- **Contracts before features**: adding a generator must not require touching
  `badgers.core`; if it does, the contract is missing something — fix the contract ([ADR-007](ADR/ADR-007_import_contracts.md)).
- **No data egress**: everything runs in-process on the user's machine; the only network
  activity is development-time (PyPI download, CI).

---

## 3. Technology Stack

| Layer | Technology | Rationale |
|---|---|---|
| Language | Python (CPython 3.11 and later; currently tested 3.11–3.14) | Project-wide constraint (tox matrix); NumPy 2.x compatibility (PM §1); newer versions adopted once released ([NFR-PORT-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)) |
| Numerical core | NumPy 2.x | Vectorized operations; benchmark-verified linear scaling ([ADR-004](ADR/ADR-004_vectorized_numpy.md)) |
| Data structures | pandas (tabular, time series), networkx-based graph containers, PIL stub for images | Modality-native representations; each generator package owns its representation ([SYE-GEN-TAB](#56-tabular-generators), [SYE-GEN-MOD](#57-other-modality-generators)) |
| Causal inference backends | DoWhy/gcm (`GcmDGP`), PyMC (`PymcDGP`) — lazy imports (pgmpy backend dropped 2026-12-22, benchmark evidence) | Two interchangeable backends behind the whole-graph DGP contract (`fit`/`sample`/`intervene`, [ADR-008](ADR/ADR-008_whole_graph_dgp_protocol.md)); heavy deps imported only on use ([SYE-DGP-BE](#55-dgp-backends)) |
| Package/distribution | pip, PyPI | Standard open-source distribution; development-time only |
| Docs | MkDocs (Material), PlantUML | Documentation-as-code in repo |
| CI/CD | GitHub Actions + tox (3.11–3.14 × Ubuntu/macOS/Windows), flake8, import-linter | Enforces portability ([NFR-PORT-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)), layering ([NFR-MOD-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)) and syntax hygiene |
| Benchmarks | In-repo `benchmarks/` framework with pytest-benchmark-style baselines | Regression detection against stored baselines ([ADR-003](ADR/ADR-003_benchmark_auto_registration.md), [ADR-005](ADR/ADR-005_baseline_regression_detection.md)); never a library dependency |
| Testing | pytest + hypothesis-style property tests | Statistical semantics verification ([NFR-ACC-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)) |

> There is deliberately **no** database, message broker, UI framework or monitoring stack:
> the SOI is an in-process library. Development-time tooling (CI, benchmarks, docs) is not
> part of the shipped package.

---

## 4. Component Overview

```plantuml
@startuml
!include <C4/C4_Component>
LAYOUT_WITH_LEGEND()
title Component Diagram — Badgers library

Person(user, "Data scientist / researcher", "Calls generators on own data")
Person(devr, "Library developer", "Adds generators on the contracts")
System_Ext(pypi, "PyPI", "Package distribution (development-time)")
System_Ext(ci, "CI infrastructure", "tox matrix, flake8, lint-imports, benchmarks")

System_Boundary(soi, "Badgers library") {

  Boundary(core, "badgers.core (contracts)") {
    Component(base, "base / pipeline / decorators", "Python", "generate(X, **params) contract; Pipeline chaining; input validation and type conversion")
    Component(sel, "selectors", "Python", "WHICH rows/cells get a deficit: value-free and value-driven presets")
    Component(smp, "sampling", "Python", "WHAT values are injected: OOD samplers (zscore, hypersphere, histogram, tree)")
    Component(dgp, "dgp (protocol)", "Python", "HOW a causal model propagates a deficit: fit / sample / intervene")
    Component(utils, "utils / causal_graph", "Python", "RNG helpers, probability normalization, DAG validation")
  }

  Boundary(backends, "dgp.backends (injected, lazy)") {
    Component(gcm, "GcmDGP", "DoWhy/gcm", "SCM via graphical causal models")
    Component(pymc, "PymcDGP", "PyMC", "SCM via Bayesian modelling")
  }

  Boundary(gens, "badgers.generators (per modality)") {
    Component(tab, "tabular_data", "Python", "outliers, noise, missingness, drift, imbalance — direct and causal")
    Component(ts, "time_series", "Python", "changepoints, missingness, noise, outliers, patterns, seasons, trends")
    Component(graph, "graph", "Python", "missingness")
    Component(txt, "text", "Python", "typos")
    Component(stub, "image / geolocated_data", "Python", "stubs (planned)")
  }

  Boundary(devtime, "Development-time (not shipped)") {
    Component(bench, "benchmarks framework", "Python", "Generator suite execution, baseline storage and compare")
    Component(tests, "tests", "pytest", "Semantics, reproducibility, import hygiene")
  }
}

Rel(user, tab, "Calls generate(X, **params) with seeded RNG")
Rel(user, ts, "Calls generate(X, **params)")
Rel(devr, gens, "Adds a generator by composing contracts")
Rel(tab, sel, "Uses selector presets")
Rel(tab, smp, "Uses OOD samplers")
Rel(tab, dgp, "Uses DGP mixin for causal generators")
Rel(dgp, gcm, "Delegates via injected backend")
Rel(dgp, pymc, "Delegates via injected backend")
Rel(gcm, utils, "Uses RNG/DAG helpers")
Rel(base, utils, "Uses helpers")
Rel(pypi, ci, "Releases built and tested by CI")
Rel(ci, bench, "Runs benchmark suite, compares baselines")

@enduml
```

---

## 5. Subsystem Descriptions

Granularity decision (2026-12-11, siebert): "middle" — `badgers.core` is split by contract,
generators are grouped per modality package. All elements are realized in software; there
are no hardware/firmware/mechanical elements (§7.3, §12.2 not applicable).

### 5.1 Generator Foundation

**ID:** `SYE-CORE-BASE` · **Realization:** `Software` (`badgers/core/base.py`, `pipeline.py`, `decorators/`, `utils.py`)

**Responsibility:** Defines the one-call contract `generate(X, **params) -> Xt`
(`GeneratorMixin`), sequential chaining (`Pipeline`), input validation and type conversion
per modality (`preprocess_inputs` — the decorator name is historical; it validates and
converts the input container to the expected array type, it does not rescale values) and
shared helpers (RNG helpers, probability normalization — the latter refers to probability
vectors summing to 1, not to data normalization).
Target-like data lives inside `X` so the same `Pipeline` can chain tabular, time-series
and graph generators.

**Interfaces:**
- Input: `X` (pandas DataFrame/Series, arrays, graphs) + keyword parameters, from the caller (in-process call)
- Output: `Xt` as `np.ndarray` (the input container is validated and converted before the generator body runs; labels do not re-wrap into the input container), plus per-family deficit labels (deficit-label getters; [FR-GT-01](../SYS2/SYS2-REQUIREMENTS.md#34-uniform-documented-deficit-label-reporting-syf-gt)…05)
- Provided to: all generator packages ([SYE-GEN-TAB](#56-tabular-generators), §5.7) via inheritance/composition

### 5.2 Selectors

**ID:** `SYE-CORE-SEL` · **Realization:** `Software` (`badgers/core/selectors/`)

**Responsibility:** Implements the observation-side contract
`selector(X, targets) -> dict[int, mask-or-score]` deciding WHICH rows/cells receive a
deficit, with the value-free and value-driven presets (Always, Bernoulli, ExactCount,
TopQuantile, Class, Proportional). Presets differ along two independent axes per SYS1
[Q8](../SYS1/SYS1-DOMAIN.md#9-open-questions) — decision source (value-blind vs
value-driven; the modules keep the historical names `value_free`/`value_driven`) and
decision granularity (row-uniform vs per-column); realization rule
`rng.random(n) < spec`. A SECOND contract family lives alongside: per-row
**multiplicities** (integer counts `>= 1` over the rows, returned as-is, no
realization) in the `multiplicities` module, consumed by `OversamplingGenerator`.

**Interfaces:**
- Input: `X`, target column positions, selector's own RNG ([FR-SEL-01](../SYS2/SYS2-REQUIREMENTS.md#33-unified-selector-contract-syf-sel)…04)
- Output: per-target mask/score mapping, consumed by generators ([SYE-GEN-TAB](#56-tabular-generators) etc.)
- Dependency: `utils` only (no generator, no backend imports — layering [ADR-007](ADR/ADR-007_import_contracts.md))

### 5.3 Samplers

**ID:** `SYE-CORE-SMP` · **Realization:** `Software` (`badgers/core/sampling.py`)

**Responsibility:** Owns out-of-distribution value synthesis (`Sampler.sample(rng, X,
columns, n)`): zscore, hypersphere, histogram, tree-ensemble and further strategies,
passed as instances to the generators (the `create_*_sampler` factories are construction
helpers, never called by a generator — [SWE2-ADR-002](../SWE2/ADR/SWE2-ADR-002_strategy_instances.md)).
Adding a strategy means adding a sampler, not a generator ([ADR-006](ADR/ADR-006_shared_ood_samplers.md)).

**Interfaces:**
- Input: RNG, input data, columns, sample count (from generator)
- Output: synthetic out-of-distribution values (to generator)
- Dependency: `utils` only

### 5.4 DGP Contract

**ID:** `SYE-CORE-DGP` · **Realization:** `Software` (`badgers/core/dgp/base.py` ? one base class `DGP`)

**Responsibility:** Defines the causal whole-graph contract (`fit` / `sample` /
`intervene`, per ADR-008). Badgers ships NO causal mechanism of its own —
every fitted mechanism, noise law and posterior draw belongs to an injected
backend. This is the mechanism by
which a deficit injected into a parent node propagates through the causal graph to the
child nodes that depend on it
([FR-CAUS-01](#54-dgp-contract), [FR-CAUS-03](#55-dgp-backends)).

**Interfaces:**
- Input: structural causal model definition + node edits (from generator)
- Output: simulated/intervened data (to generator)
- Delegation: whole-graph fit/propagation to an injected backend ([SYE-DGP-BE](#55-dgp-backends))

### 5.5 DGP Backends

**ID:** `SYE-DGP-BE` · **Realization:** `Software` (`badgers/core/dgp/backends/`, lazy imports)

**Responsibility:** Concrete SCM engines behind the whole-graph DGP contract (`fit` /
`sample` / `intervene`, [ADR-008](ADR/ADR-008_whole_graph_dgp_protocol.md)):
`GcmDGP` (DoWhy/gcm) and `PymcDGP` (PyMC).
Backends are injected into generators; a generator cannot name a backend. Each backend owns
its per-node evaluation and batched intervention strategy internally (vectorized
mechanism evaluation, one coherent parameter draw per cascade). A planned third backend on
pgmpy was **dropped** 2026-12-22: benchmark evidence (`benchmarks/generators/tabular_data/
_causal_backends.py`) shows pgmpy's per-row do-loop ~555× the algebra with no vectorized path.
Heavy third-party dependencies are imported lazily so the base install stays light
([ADR-007](ADR/ADR-007_import_contracts.md) layering).

**Interfaces:**
- Input: DGP protocol calls — `fit(X)`, `sample(rng, n)`, `intervene(rows, nodes, values, rng)`
  ([SYE-CORE-DGP](#54-dgp-contract), [ADR-008](ADR/ADR-008_whole_graph_dgp_protocol.md))
- Output: sampled / intervened row arrays (pinned nodes, recomputed descendants)
- Dependency direction: backends → DGP contract → utils; never the reverse

### 5.6 Tabular Generators

**ID:** `SYE-GEN-TAB` · **Realization:** `Software` (`badgers/generators/tabular_data/`)

**Responsibility:** Concrete tabular deficits — outliers, noise, missingness
(MCAR/MAR/MNAR), drift, imbalance, multiplicity — each as direct and (where applicable)
causal variant (`CausalGenerator` shared base). Value synthesis is family-specific:
the outlier family routes it through the shared OOD samplers
([SYE-CORE-SMP](#53-samplers), [ADR-006](ADR/ADR-006_shared_ood_samplers.md)), additive noise draws from a frozen scipy
distribution (`distribution.rvs`), missingness deletes rows, drift shifts values,
causal variants perform DGP surgery. The noise family additionally covers **label
noise** ([FR-TAB-07](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab), [FR-TAB-08](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab)): it corrupts the supervised target column (an integer
column position inside `X`) instead of the features — symmetric flips via the selector
contract (default `BernoulliSelector` over the target column) and class-conditional
flips via per-class rate draws, each replacing the target value with a uniformly chosen
other class value. Composes selectors ([SYE-CORE-SEL](#52-selectors)),
samplers ([SYE-CORE-SMP](#53-samplers)) and the DGP mixin
([SYE-CORE-DGP](#54-dgp-contract)); reports deficit labels per family semantics
([FR-TAB-01](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab)…08, [FR-CAUS-01](../SYS2/SYS2-REQUIREMENTS.md#32-causal-dgp-based-tabular-generators-syf-caus)…03, [FR-GT-01](../SYS2/SYS2-REQUIREMENTS.md#34-uniform-documented-deficit-label-reporting-syf-gt)…05).

**Interfaces:**
- Input: `X` + parameters + seeded RNG, from caller
- Output: `Xt` + deficit-label getters, to caller
- Downward dependencies only: core contracts; a backend arrives by injection

### 5.7 Other Modality Generators

**ID:** `SYE-GEN-MOD` · **Realization:** `Software` (`badgers/generators/time_series/`, `graph/`, `text/`, `image/` (stub), `geolocated_data/` (stub))

**Responsibility:** Non-tabular deficits on the same contracts: time series
(changepoints, missingness, noise, outliers, patterns, seasons, transmission errors,
trends), graph missingness, text typos; image and geolocated are stubs (Should/Could
scope, SYS2 §1). Reuses the selector contract unchanged (FR-SEL semantics apply in every
family that accepts selectors).

**Interfaces:**
- Input/Output: modality-native containers via the [SYE-CORE-BASE](#51-generator-foundation) preprocessing decorators
- Same downward-dependency rule as [SYE-GEN-TAB](#56-tabular-generators)

### 5.8 Benchmark Framework

**ID:** `SYE-BENCH` · **Realization:** `Software` (`benchmarks/`, in-repo only, not shipped)

**Responsibility:** Development-time harness executing the generator suite, storing
timing baselines (`.benchmarks/baselines/`) and comparing results to detect regressions
([ADR-001](ADR/ADR-001_tests_vs_benchmarks.md) separation of tests vs benchmarks, [ADR-003](ADR/ADR-003_benchmark_auto_registration.md) auto-registration, [ADR-005](ADR/ADR-005_baseline_regression_detection.md)
baseline regression detection). Supports [NFR-PERF-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)/[NFR-PERF-02](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) verification.

**Interfaces:**
- Input: registered generator suite (auto-discovered per modality)
- Output: timing results, baseline comparison reports (`.benchmarks/results/`)
- Boundary: consumes the library as a user would; never imported by it

---

## 6. Key Data Flows (Interaction Scenarios)

> Each flow is an interaction scenario (IAS) refining SYS2 use cases / FRs; SYS4 derives
> its integration test cases from these scenarios.

### 6.1 Interaction Scenario Overview

| IAS | Name | Refines (UC / FR) | Involved SYE |
|---|---|---|---|
| [IAS-UC01-01](#62-interaction-scenario-diagrams) | Single-generator deficit call | [UC-01](../SYS2/SYS2-REQUIREMENTS.md#71-use-case-descriptions), [FR-TAB-01](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab), [FR-GT-01](../SYS2/SYS2-REQUIREMENTS.md#34-uniform-documented-deficit-label-reporting-syf-gt) | [SYE-CORE-BASE](#51-generator-foundation), [SYE-GEN-TAB](#56-tabular-generators) |
| [IAS-UC01-02](#62-interaction-scenario-diagrams) | Pipeline chaining of generators | [UC-01](../SYS2/SYS2-REQUIREMENTS.md#71-use-case-descriptions), [FR-TAB-05](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab), [NFR-REPRO-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) | [SYE-CORE-BASE](#51-generator-foundation), [SYE-GEN-TAB](#56-tabular-generators) |
| [IAS-UC01-03](#62-interaction-scenario-diagrams) | Causal deficit propagation | [UC-01](../SYS2/SYS2-REQUIREMENTS.md#71-use-case-descriptions), [FR-CAUS-01](../SYS2/SYS2-REQUIREMENTS.md#32-causal-dgp-based-tabular-generators-syf-caus)…03 | [SYE-GEN-TAB](#56-tabular-generators), [SYE-CORE-DGP](#54-dgp-contract), [SYE-DGP-BE](#55-dgp-backends) |
| [IAS-UC02-01](#62-interaction-scenario-diagrams) | Selector-restricted generation | [UC-02](../SYS2/SYS2-REQUIREMENTS.md#71-use-case-descriptions), [FR-SEL-01](../SYS2/SYS2-REQUIREMENTS.md#33-unified-selector-contract-syf-sel)…04, [FR-TAB-03](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab) | [SYE-CORE-SEL](#52-selectors), [SYE-GEN-TAB](#56-tabular-generators) |
| [IAS-UC03-01](#62-interaction-scenario-diagrams) | Reading deficit labels after generation | [UC-03](../SYS2/SYS2-REQUIREMENTS.md#71-use-case-descriptions), [FR-GT-01](../SYS2/SYS2-REQUIREMENTS.md#34-uniform-documented-deficit-label-reporting-syf-gt), [FR-GT-02](../SYS2/SYS2-REQUIREMENTS.md#34-uniform-documented-deficit-label-reporting-syf-gt), [FR-GT-04](../SYS2/SYS2-REQUIREMENTS.md#34-uniform-documented-deficit-label-reporting-syf-gt) | [SYE-GEN-TAB](#56-tabular-generators) |
| [IAS-UC04-01](#62-interaction-scenario-diagrams) | Seeded reproduction of a run | [UC-04](../SYS2/SYS2-REQUIREMENTS.md#71-use-case-descriptions), [NFR-REPRO-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) | [SYE-CORE-BASE](#51-generator-foundation), [SYE-GEN-TAB](#56-tabular-generators) |
| [IAS-UC06-01](#62-interaction-scenario-diagrams) | Benchmark run and baseline compare | [UC-06](../SYS2/SYS2-REQUIREMENTS.md#71-use-case-descriptions), [NFR-PERF-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) | [SYE-BENCH](#58-benchmark-framework), [SYE-GEN-TAB](#56-tabular-generators) |

> Scenario IAS-UC05-01 (adding a novel generator) is a developer *workflow*, not a system
> data flow, and is therefore described in prose after the diagrams instead of as a
> sequence diagram.

### 6.2 Interaction Scenario Diagrams

```plantuml
@startuml
skinparam defaultFontSize 10
title IAS-UC01-01 — Single-generator deficit call (user-level flow)\nrefines UC-01 (FR-TAB-01, FR-GT-01)

participant "Caller (notebook/pipeline)" as SRC
participant "SYE-GEN-TAB\ngenerator" as GEN
participant "SYE-CORE-BASE\ninput conversion" as PRE

SRC -> GEN : generate(X, **params)
GEN -> PRE : input validation/type conversion\n(decorator wraps generate)
PRE --> GEN : converted input
GEN -> GEN : apply the deficit\n(value synthesis is family-specific:\nsampler / distribution draw / row drop /\nvalue shift / DGP surgery)
GEN --> SRC : Xt
note over SRC, GEN
  Labels are read afterwards via the family
  getter (IAS-UC03-01). The internal interaction
  with selectors, samplers and the DGP backend
  is documented separately as contract-crossing
  scenarios (IAS-UC02-01, IAS-UC01-03) because
  those are public, stable contracts (ADR-006/007).
end note
@enduml
```

> Value synthesis inside the generator is family-specific (see the self-message above);
> where a family uses a shared sampler ([SYE-CORE-SMP](#53-samplers)) or the DGP backend
> ([SYE-DGP-BE](#55-dgp-backends)), those contract crossings are covered by
> [IAS-UC02-01](#62-interaction-scenario-diagrams) and [IAS-UC01-03](#62-interaction-scenario-diagrams).

```plantuml
@startuml
skinparam defaultFontSize 10
title IAS-UC01-02 — Pipeline chaining of generators\nrefines UC-01 (FR-TAB-05, NFR-REPRO-01)

participant "Caller" as SRC
participant "SYE-CORE-BASE\nPipeline" as PIPE
participant "SYE-GEN-TAB\ngenerator 1..k" as GEN

SRC -> PIPE : Pipeline({'step1': gen1, ...,\n'stepk': genk}).generate(X,\nparams={'step1': {...}, ...})
PIPE -> GEN : gen1.generate(X)
GEN --> PIPE : X1
PIPE -> GEN : gen2.generate(X1)
GEN --> PIPE : X2
PIPE -> PIPE : intermediate results stay in\nthe pipeline; per-step labels live on\nthe corresponding generator instance\nand describe only that step\n(FR-GT-02); no pipeline-level label\ncomposition exists
PIPE --> SRC : Xt after last step
@enduml
```

```plantuml
@startuml
skinparam defaultFontSize 10
title IAS-UC01-03 — Causal deficit propagation\nrefines UC-01/UC-02 (FR-CAUS-01..03)

participant "Caller" as SRC
participant "SYE-GEN-TAB\ncausal generator" as GEN
participant "SYE-CORE-SEL" as SEL
participant "SYE-CORE-DGP" as DGP
participant "SYE-DGP-BE\nGcmDGP / PymcDGP\n(injected)" as BE

SRC -> GEN : generate(X, selector, ...)
GEN -> DGP : require fitted DGP on the\nORIGINAL X (lazily fit if unfitted)
DGP -> BE : whole-graph fit (backend engine)
BE --> DGP : fitted structural equations
GEN -> SEL : get_selected_fields(X, selector, rng)\n(realizes on UN-mutated X;\nselected rows are the seeds)
SEL --> GEN : bool field + seed rows
GEN -> GEN : copy seed rows, pin selected cells\nto OOD values (Pearl surgery)
GEN -> DGP : intervene(copied rows, pinned nodes)
DGP -> BE : backend-private per-node evaluation,\nfresh noise for descendants (caller rng)
DGP --> GEN : copied rows with pinned targets\nand recomputed descendants
GEN -> GEN : record labels, append rows
GEN --> SRC : Xt (defect visible in source\nattribute AND its dependents)
@enduml
```

```plantuml
@startuml
skinparam defaultFontSize 10
title IAS-UC02-01 — Selector-restricted generation\nrefines UC-02 (FR-SEL-01..04, FR-TAB-03)

participant "Caller" as SRC
participant "SYE-GEN-TAB\ngenerator" as GEN
participant "SYE-CORE-SEL\nClass / ExactCount / TopQuantile" as SEL

SRC -> GEN : generate(X, selector=ClassSelector(\ncolumns, class_column, proportions))
GEN -> SEL : get_selected_fields(X, selector, rng)
SEL -> SEL : compute specs against the UN-mutated\ninput (FR-SEL-03 invariant), realize\nrng.random(n) < spec in one helper
SEL --> GEN : bool field (n_rows, len(targets))
GEN -> GEN : apply deficit only to selected rows\n(combination per family convention)
GEN --> SRC : Xt
note over GEN : labels read afterwards via the\nfamily getter (see IAS-UC03-01)
@enduml
```

```plantuml
@startuml
skinparam defaultFontSize 10
title IAS-UC03-01 — Reading deficit labels after generation (target contract)\nrefines UC-03 (FR-GT-01, FR-GT-02, FR-GT-04)

note over SRC, GEN
  TARGET CONTRACT, not yet implemented for all families:
  today only outliers expose get_outliers_labels();
  other families report nothing or differently (TODO item 6).
  FR-GT-01/02/03 make this uniform in v1.
end note

participant "Caller" as SRC
participant "SYE-GEN-TAB\ngenerator instance" as GEN

SRC -> GEN : Xt = generate(X, **params)
SRC -> GEN : get_<deficit>_labels()\n(per-family getter)
GEN --> SRC : labels for rows modified /\ndropped / appended / untouched,\nwith documented input- vs\noutput-row reference
SRC -> SRC : compare pipeline metric on\naffected vs untouched rows\n(deficit attribution)
@enduml
```

```plantuml
@startuml
skinparam defaultFontSize 10
title IAS-UC04-01 — Seeded reproduction of a run\nrefines UC-04 (NFR-REPRO-01)

participant "Caller" as SRC
participant "SYE-GEN-TAB\ngenerator" as GEN

SRC -> SRC : create Generator(\nrandom_generator=default_rng(0))
SRC -> GEN : generate(X, **params)
GEN -> GEN : draw ALL randomness from the\ninjected random_generator only
GEN --> SRC : Xt
SRC -> SRC : recreate generator with\nidentical rng seed
SRC -> GEN : generate(X, **params)
GEN --> SRC : bit-identical Xt
note over SRC, GEN
  bit-identity holds within one library version
  (NFR-REPRO-01); bit-stability across versions
  is explicitly NOT promised.
end note
```

```plantuml
@startuml
skinparam defaultFontSize 10
title IAS-UC06-01 — Benchmark run and baseline compare\nrefines UC-06 (NFR-PERF-01)

participant "Developer / CI" as DEV
participant "SYE-BENCH\nbenchmarks framework" as BEN
participant "SYE-GEN-TAB\ngenerator suite" as GEN

DEV -> BEN : python -m benchmarks run --iterations N
BEN -> BEN : auto-discover registered\ngenerator benchmarks (ADR-003)
BEN -> GEN : execute suite, timed
GEN --> BEN : outputs (discarded)
BEN -> BEN : store timings to .benchmarks/results
DEV -> BEN : benchmarks baseline save --name <ref>
BEN -> BEN : snapshot baseline (.benchmarks/baselines/)
DEV -> BEN : benchmarks compare --baseline <ref>
BEN --> DEV : regression report (ADR-005)
@enduml
```

#### IAS-UC05-01 — Adding a novel generator (developer workflow, prose)

**ID:** `IAS-UC05-01` · Refines [UC-05](../SYS2/SYS2-REQUIREMENTS.md#71-use-case-descriptions), [NFR-MOD-02](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) · Involved SYE: [SYE-GEN-MOD](#57-other-modality-generators), [SYE-CORE-BASE](#51-generator-foundation), [SYE-CORE-SEL](#52-selectors), [SYE-CORE-SMP](#53-samplers)

This is a developer *workflow*, not a system data flow, and is therefore described as
prose rather than a sequence diagram. The
library developer picks a selector preset and, if needed, a sampler or DGP contract from
the core, subclasses `GeneratorMixin` in the appropriate modality package under
`badgers/generators/`, decorates `generate` with the modality's input conversion
decorator, and exports the class from the package `__init__.py`. These steps must not
require changes to `badgers/core/` — a change that would be needed indicates a missing
contract (fix the contract). The developer adds a test under
`tests/generators/<modality>/` ([ADR-002](ADR/ADR-002_per_data_type_fixtures.md) fixtures) and a benchmark registration under
`benchmarks/generators/<modality>/` ([ADR-003](ADR/ADR-003_benchmark_auto_registration.md)); the PR checklist (tox, pytest, flake8,
lint-imports, benchmarks compare) gates the merge. The layering rule is enforced by
import contracts ([ADR-007](ADR/ADR-007_import_contracts.md)), not by this workflow.

---

## 7. Interface Specification (Inter-Subsystem)

The system is an in-process library: inter-subsystem interfaces are **Python call
contracts** (function/method signatures), not protocols or topics. There is no message
bus. Payload schema = Python/numpy/pandas types; frequency = per call.

### 7.1 Internal Interfaces (Call Contracts)

| ID | Interface | Provider (SYE) | Consumer (SYE) | Signature / payload | Frequency |
|---|---|---|---|---|---|
| ISI-BASE-GEN | `generate(X, **params) -> Xt` | [SYE-CORE-BASE](#51-generator-foundation) | caller, [SYE-GEN-TAB](#56-tabular-generators), [SYE-GEN-MOD](#57-other-modality-generators) | container-agnostic input (DataFrame/array/list) + kwargs → `np.ndarray` out | per generator call |
| ISI-SEL-GEN | `selector(X, targets) -> dict[int, mask-or-score]` | [SYE-CORE-SEL](#52-selectors) | [SYE-GEN-TAB](#56-tabular-generators), [SYE-GEN-MOD](#57-other-modality-generators) | column positions → bool masks or float scores in [0, 1] | once per generate() |
| ISI-SMP-GEN | `Sampler.sample(rng, X, columns, n) -> values` | [SYE-CORE-SMP](#53-samplers) | [SYE-GEN-TAB](#56-tabular-generators), [SYE-GEN-MOD](#57-other-modality-generators) | RNG + data + columns → synthetic values | once per generate() |
| ISI-DGP-BE | `DGP.fit / sample / intervene` | [SYE-DGP-BE](#55-dgp-backends) | [SYE-CORE-DGP](#54-dgp-contract) | SCM definition → fitted whole-graph engine | per causal generate() |
| ISI-BASE-LBL | deficit-label getters (`*_labels_` / row-level getters; uniform accessor per [FR-GT-03](../SYS2/SYS2-REQUIREMENTS.md#34-uniform-documented-deficit-label-reporting-syf-gt)) | [SYE-GEN-TAB](#56-tabular-generators), [SYE-GEN-MOD](#57-other-modality-generators) | caller | per-family label semantics, input- vs output-row reference documented | after generate() |
| ISI-BENCH-GEN | benchmark registration & execution | [SYE-BENCH](#58-benchmark-framework) | [SYE-GEN-TAB](#56-tabular-generators), [SYE-GEN-MOD](#57-other-modality-generators) | auto-registered benchmark modules → timed runs | development-time |

### 7.2 External Interfaces [option: OPT-EXT]

> Not applicable — OPT-EXT not selected (tailoring.yaml). The library performs no runtime
> network access ([NFR-SEC-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)); the only external touchpoints are development-time
> (PyPI download, CI) and are not system interfaces.

### 7.3 Hardware-Software Interfaces [option: OPT-HW]

> Not applicable — OPT-HW not selected (tailoring.yaml); all system elements are software.

---

## 8. Security Architecture

### 8.1 Network Zoning [option: OPT-ZONES]

> Not applicable — OPT-ZONES not selected (tailoring.yaml). Single trust zone: the user's
> machine; the library performs no runtime network access.

### 8.2 Security Principles

| Principle | Implementation |
|---|---|
| Least privilege | Library code executes in the caller's process with no elevated capability; no filesystem writes outside explicit user/API output paths |
| Data flow control | No data leaves the user's machine; no telemetry, no runtime network calls ([NFR-SEC-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements), [SHN-009](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn)) |
| Encryption in transit | Not applicable at runtime (offline); development-time distribution via PyPI over HTTPS |
| Audit log | Not applicable in-library; changes auditable via git history and changelog ([NFR-IOP-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)) |
| Network isolation | CI, benchmarks and example datasets restricted to synthetic or public data ([NFR-SEC-02](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)) |

---

## 9. Deployment Architecture [option: OPT-DEPLOY]

> Not applicable — OPT-DEPLOY not selected (tailoring.yaml). Deployment model: a single
> pip package installed into any CPython 3.11–3.14 environment on workstation or CI
> runner (SYS1 §5.3); no clusters, servers or dedicated hardware.

---

## 10. ADR Overview

Mirrored from the in-repo ADR log (`docs/architecture/adr/` — decision origin).
Each mirror records its motivating NFR/SHN per TRR-10.

| ADR | Decision | In-repo source | Status |
|---|---|---|---|
| [ADR-001](ADR/ADR-001_tests_vs_benchmarks.md) | Separate fast tests from (slow) benchmark suite | `docs/architecture/adr/0001-tests-vs-benchmarks.md` | Accepted |
| [ADR-002](ADR/ADR-002_per_data_type_fixtures.md) | Per-data-type test fixtures per modality package | `docs/architecture/adr/0002-per-data-type-fixtures.md` | Accepted |
| [ADR-003](ADR/ADR-003_benchmark_auto_registration.md) | Benchmark auto-registration per generator module | `docs/architecture/adr/0003-benchmark-auto-registration.md` | Accepted |
| [ADR-004](ADR/ADR-004_vectorized_numpy.md) | Vectorized NumPy over Python loops in generator paths | `docs/architecture/adr/0004-vectorized-numpy.md` | Accepted |
| [ADR-005](ADR/ADR-005_baseline_regression_detection.md) | Stored baselines with compare step for performance regression detection | `docs/architecture/adr/0005-baseline-regression-detection.md` | Accepted |
| [ADR-006](ADR/ADR-006_shared_ood_samplers.md) | Shared out-of-distribution samplers in core, passed as instances | `docs/architecture/adr/0006-shared-ood-samplers.md` | Accepted |
| [ADR-007](ADR/ADR-007_import_contracts.md) | One-way layering enforced by import-linter contracts | `docs/architecture/adr/0007-import-contracts.md` | Accepted |

> New architecture decisions are recorded as ADR files in this folder (mirroring an
> in-repo ADR when one exists). The AISyE mirrors are the authoritative record; the
> in-repo files are updated to stay in sync.

---

## 11. Allocation and Traceability

> Allocates the system requirements to system elements and architecture decisions. These
> tables are the basis for SWE1 (which FRs concern software) and for the change impact
> analysis (TRR-23).

### 11.1 Functional Requirements → System Elements

> Every FR is allocated to at least one SYE (TRR-08). All elements are realized in
> software; each software-allocated FR is refined at software level (SWE1 §8).

| FR (SYS2) | System element(s) | Realization | Remark |
|---|---|---|---|
| [FR-TAB-01](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab) | [SYE-GEN-TAB](#56-tabular-generators), [SYE-CORE-BASE](#51-generator-foundation) | Software | One-call contract + tabular family |
| [FR-TAB-02](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab) | [SYE-GEN-TAB](#56-tabular-generators), [SYE-CORE-BASE](#51-generator-foundation) | Software | Uniform call semantics via input validation/type conversion decorators |
| [FR-TAB-03](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab) | [SYE-GEN-TAB](#56-tabular-generators), [SYE-CORE-SEL](#52-selectors) | Software | Selector-restricted deficits |
| [FR-TAB-04](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab) | [SYE-GEN-TAB](#56-tabular-generators) | Software | Family-specific parameter validation |
| [FR-TAB-05](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab) | [SYE-CORE-BASE](#51-generator-foundation) | Software | Pipeline chaining of generators |
| [FR-TAB-06](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab) | [SYE-GEN-TAB](#56-tabular-generators), [SYE-CORE-SMP](#53-samplers) | Software | Linear-scaling property; [ADR-004](ADR/ADR-004_vectorized_numpy.md) vectorization |
| [FR-TAB-07](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab) | [SYE-GEN-TAB](#56-tabular-generators), [SYE-CORE-SEL](#52-selectors) | Software | Symmetric label noise: target-column flips via the selector contract; rationale in SYS1 [Q10](../SYS1/SYS1-DOMAIN.md#9-open-questions) |
| [FR-TAB-08](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab) | [SYE-GEN-TAB](#56-tabular-generators), [SYE-CORE-SEL](#52-selectors) | Software | Class-conditional label noise: per-class rates via the new `ClassBernoulliSelector` preset (SYS1 [Q10](../SYS1/SYS1-DOMAIN.md#9-open-questions), resolved 2026-12-18) |
| [FR-CAUS-01](../SYS2/SYS2-REQUIREMENTS.md#32-causal-dgp-based-tabular-generators-syf-caus) | [SYE-GEN-TAB](#56-tabular-generators), [SYE-CORE-DGP](#54-dgp-contract) | Software | Deficit in parent node propagates to dependent child nodes |
| [FR-CAUS-02](../SYS2/SYS2-REQUIREMENTS.md#32-causal-dgp-based-tabular-generators-syf-caus) | [SYE-CORE-DGP](#54-dgp-contract), [SYE-DGP-BE](#55-dgp-backends) | Software | DGP contract + injected backend engines |
| [FR-CAUS-03](../SYS2/SYS2-REQUIREMENTS.md#32-causal-dgp-based-tabular-generators-syf-caus) | [SYE-CORE-DGP](#54-dgp-contract), [SYE-GEN-TAB](#56-tabular-generators) | Software | Whole-graph intervention semantics |
| [FR-SEL-01](../SYS2/SYS2-REQUIREMENTS.md#33-unified-selector-contract-syf-sel) | [SYE-CORE-SEL](#52-selectors) | Software | Selector contract + presets |
| [FR-SEL-02](../SYS2/SYS2-REQUIREMENTS.md#33-unified-selector-contract-syf-sel) | [SYE-CORE-SEL](#52-selectors) | Software | Preset set extensible without contract change |
| [FR-SEL-03](../SYS2/SYS2-REQUIREMENTS.md#33-unified-selector-contract-syf-sel) | [SYE-CORE-SEL](#52-selectors), [SYE-GEN-TAB](#56-tabular-generators) | Software | Masks computed on un-mutated input |
| [FR-SEL-04](../SYS2/SYS2-REQUIREMENTS.md#33-unified-selector-contract-syf-sel) | [SYE-CORE-SEL](#52-selectors) | Software | Two flavors documented (SYS1 [Q8](../SYS1/SYS1-DOMAIN.md#9-open-questions)) |
| [FR-GT-01](../SYS2/SYS2-REQUIREMENTS.md#34-uniform-documented-deficit-label-reporting-syf-gt) | [SYE-GEN-TAB](#56-tabular-generators), [SYE-GEN-MOD](#57-other-modality-generators) | Software | Per-family deficit-label reporting |
| [FR-GT-02](../SYS2/SYS2-REQUIREMENTS.md#34-uniform-documented-deficit-label-reporting-syf-gt) | [SYE-GEN-TAB](#56-tabular-generators), [SYE-GEN-MOD](#57-other-modality-generators) | Software | Label semantics (input-/output-row reference) documented per family |
| [FR-GT-03](../SYS2/SYS2-REQUIREMENTS.md#34-uniform-documented-deficit-label-reporting-syf-gt) | [SYE-CORE-BASE](#51-generator-foundation) | Software | Uniform label accessor (additive, planned) |
| [FR-GT-04](../SYS2/SYS2-REQUIREMENTS.md#34-uniform-documented-deficit-label-reporting-syf-gt) | [SYE-GEN-TAB](#56-tabular-generators) | Software | Dropped/appended rows label semantics |
| [FR-GT-05](../SYS2/SYS2-REQUIREMENTS.md#34-uniform-documented-deficit-label-reporting-syf-gt) | [SYE-GEN-MOD](#57-other-modality-generators) | Software | Non-tabular families report labels per family semantics |

### 11.2 Non-Functional Requirements → Implementation

> Every NFR references at least one ADR or SYE documenting its implementation (TRR-09).

| NFR (SYS2) | ADR | Affected system elements | Implementation strategy |
|---|---|---|---|
| [NFR-PERF-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) | [ADR-001](ADR/ADR-001_tests_vs_benchmarks.md), [ADR-003](ADR/ADR-003_benchmark_auto_registration.md), [ADR-005](ADR/ADR-005_baseline_regression_detection.md) | [SYE-BENCH](#58-benchmark-framework), [SYE-GEN-TAB](#56-tabular-generators) | Benchmark baselines + compare step gate regressions before release |
| [NFR-PERF-02](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) | [ADR-004](ADR/ADR-004_vectorized_numpy.md) | [SYE-GEN-TAB](#56-tabular-generators), [SYE-CORE-SMP](#53-samplers) | Vectorized NumPy in generator paths; scaling check via benchmark run |
| [NFR-REPRO-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) | — | [SYE-CORE-BASE](#51-generator-foundation), [SYE-GEN-TAB](#56-tabular-generators), [SYE-GEN-MOD](#57-other-modality-generators) | Single injected RNG per generator; all randomness from it; repeat-run test suite |
| [NFR-ACC-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) | — | [SYE-GEN-TAB](#56-tabular-generators), [SYE-GEN-MOD](#57-other-modality-generators) | Per-family semantics-verifying tests; [ADR-002](ADR/ADR-002_per_data_type_fixtures.md) fixtures |
| [NFR-REL-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) | — | [SYE-CORE-BASE](#51-generator-foundation), [SYE-GEN-TAB](#56-tabular-generators) | Fail-fast validation in input conversion decorators; no silent partial results |
| [NFR-SEC-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) | — | [SYE-CORE-BASE](#51-generator-foundation), [SYE-GEN-TAB](#56-tabular-generators), [SYE-GEN-MOD](#57-other-modality-generators) | No network/telemetry code paths; hygiene test |
| [NFR-SEC-02](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) | — | [SYE-BENCH](#58-benchmark-framework) | Repo data policy: synthetic/public datasets only |
| [NFR-MOD-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) | [ADR-007](ADR/ADR-007_import_contracts.md) | [SYE-CORE-BASE](#51-generator-foundation), [SYE-CORE-SEL](#52-selectors), [SYE-CORE-SMP](#53-samplers), [SYE-CORE-DGP](#54-dgp-contract), [SYE-DGP-BE](#55-dgp-backends), [SYE-GEN-TAB](#56-tabular-generators), [SYE-GEN-MOD](#57-other-modality-generators) | import-linter contracts enforce one-way layering; CI gate |
| [NFR-MOD-02](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) | [ADR-006](ADR/ADR-006_shared_ood_samplers.md), [ADR-007](ADR/ADR-007_import_contracts.md) | [SYE-CORE-SEL](#52-selectors), [SYE-CORE-SMP](#53-samplers), [SYE-CORE-DGP](#54-dgp-contract) | Generator addition without core changes; [ADR-006](ADR/ADR-006_shared_ood_samplers.md) shared samplers |
| [NFR-IOP-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) | — | [SYE-CORE-BASE](#51-generator-foundation) | Semver + changelog discipline on the public API |
| [NFR-PORT-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) | — | [SYE-CORE-BASE](#51-generator-foundation), [SYE-GEN-TAB](#56-tabular-generators), [SYE-GEN-MOD](#57-other-modality-generators) | tox matrix 3.11–3.14 × 3 OS in CI |

---

## 12. Architecture Analysis and Special Characteristics

### 12.1 Architecture Analysis

> Analysis against ASPICE SYS.3.BP3 criteria. FR/NFR identifiers are kept out of the first
> column (they are referenced in the Result column) per the checker's parsing rules.

| Criterion / aspect | Method | Result | Affected SYE / ADR |
|---|---|---|---|
| Suitability of reused elements | Review | The whole architecture reuses existing, reviewed in-repo code (core contracts, generators, benchmark framework) — no green-field risk; SYS2 §11 feasibility rows record per-requirement status | all SYE |
| Performance of the core data flow | Benchmark ([ADR-003](ADR/ADR-003_benchmark_auto_registration.md)/0005, `python -m benchmarks run`) | Vectorized paths ([ADR-004](ADR/ADR-004_vectorized_numpy.md)) meet baselines; regressions detected pre-release; supports PM §4 estimates | [SYE-BENCH](#58-benchmark-framework), [SYE-GEN-TAB](#56-tabular-generators), [ADR-004](ADR/ADR-004_vectorized_numpy.md), [ADR-005](ADR/ADR-005_baseline_regression_detection.md) |
| Tension: abstraction vs runtime overhead | Estimate + benchmark | One extra call layer per contract is negligible vs NumPy vectorized cost; accepted (§1 tension arrow) | [ADR-007](ADR/ADR-007_import_contracts.md), [ADR-004](ADR/ADR-004_vectorized_numpy.md) |
| Protocol granularity: per-node vs whole-graph | Spike evidence (2026-12-22): batched row-wise intervention on all three backends (gcm 0.001 s / PyMC 0.44 s / pgmpy affine-batch 0.002 s for 10k rows vs ~77 s per-row naive) | Whole-graph contract adopted; per-node verbs become backend-private ([ADR-008](ADR/ADR-008_whole_graph_dgp_protocol.md)); adapter cost drops from ~350–400 to ~60 lines (pgmpy) | [SYE-DGP-BE](#55-dgp-backends), [SYE-CORE-DGP](#54-dgp-contract), [ADR-008](ADR/ADR-008_whole_graph_dgp_protocol.md) |
| Extension without core modification | Review of PR history + lint-imports | Generators added to date required no core changes; enforced by import contracts in CI | [SYE-CORE-BASE](#51-generator-foundation), [SYE-CORE-SEL](#52-selectors), [SYE-CORE-SMP](#53-samplers), [SYE-CORE-DGP](#54-dgp-contract), [ADR-007](ADR/ADR-007_import_contracts.md) |
| Maintainability over life cycle | Review | Layering + four contracts keep per-family code small; changelog + semver govern API evolution ([NFR-IOP-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)) | [SYE-CORE-BASE](#51-generator-foundation) |
| Lazy backend imports | Analysis of packaging | Heavy causal backends (DoWhy/gcm, PyMC, pgmpy) imported on first use only; base install stays light | [SYE-DGP-BE](#55-dgp-backends) |
| Support for project estimates | PM §4 cross-check | Benchmark suite gives quantitative per-generator cost data supporting work-package estimates | [SYE-BENCH](#58-benchmark-framework) |

### 12.2 Special Characteristics [option: OPT-HW]

> Not applicable — OPT-HW not selected (tailoring.yaml); there are no non-software system
> elements.
