# SWE2 — Software Architectural Design

> **Purpose:** Describes the software architecture at container level (C4 level 2):
> which software containers make up the software, how they communicate, how they are
> deployed and which software-specific architecture decisions were made.
>
> **ASPICE equivalent:** SWE.2 (Software Architectural Design).
>
> **Boundary to SYS3:** The badgers system has no hardware subsystems; SYS3 and SWE2
> therefore describe the same software at different granularity. SYS3 defines system
> elements (SYE) and their call contracts; SWE2 decomposes them into software components
> (SWC) and their interfaces.
>
> **Prerequisites:** SYS3 (subsystem structure, technology stack, interfaces) and the
> software requirements from SWE1.
>
> **Output used by:** SWE3 (detailed design follows the container structure), SWE5
> (component verification against §6, integration verification against §4 and §7), SYS4
> (integration sequence takes the container interfaces into account).

**Document control** (see APPROACH §7.2)

| Status | Version | Authors | Reviewed by | Agreed with | Date |
|---|---|---|---|---|---|
| Agreed | 0.1 | agent:copilot | siebert | siebert | 2026-12-16 |

---

## 1. Software Architecture Drivers

The driving forces follow from SYS3 §1, broken down into their software implications:

| Driver | Software implication |
|---|---|
| **Modularity & extensibility** ([NFR-MOD-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements), [NFR-MOD-02](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)) | One-way layering `core → generators`; SWC boundaries = import boundaries; generators never name a DGP backend. → [SWE2-ADR-001](ADR/SWE2-ADR-001_swc_granularity.md), [SWE2-ADR-003](ADR/SWE2-ADR-003_architecture_enforcement.md) |
| **Performance & linear scaling** ([NFR-PERF-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements), [NFR-PERF-02](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)) | No runtime abstraction layers beyond function calls; no services, queues or serialization between SWCs; benchmarks verify scaling. → [ADR-004](../SYS3/ADR/ADR-004_vectorized_numpy.md) |
| **Reproducibility** ([NFR-REPRO-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)) | Single randomness source per generator call: the injected `random_generator` flows from the caller through selector, sampler and DGP; no global RNG in any SWC. |
| **Local operation, no data egress** ([NFR-SEC-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)) | Pure in-process library; optional heavy backends (DoWhy/gcm, PyMC) load lazily so the base install stays light and offline. → [SYE-DGP-BE](../SYS3/SYS3-ARCHITECTURE.md#55-dgp-backends) |
| **Extensible strategy surface** ([ADR-006](../SYS3/ADR/ADR-006_shared_ood_samplers.md)) | Strategy parameters (selectors, samplers) are instances; registry factories in core are construction helpers, never called by a generator. → [SWE2-ADR-002](ADR/SWE2-ADR-002_strategy_instances.md) |

> No schema-evolution driver: there are no persisted interchange schemas (no database,
> no message bus); the only API surface is the Python call contract ([SWR-NFR-IOP-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements)).

---

## 2. Architecture Pattern

**Layered library with dependency injection** (software refinement of SYS3 §2).

The software is a pure in-process Python library shipped as one pip package. `badgers.core`
provides the contracts (generator base, pipeline, selectors, samplers, DGP protocol);
`badgers.generators` implements concrete deficits per modality on top of them. Dependencies
point strictly downward and are enforced by import contracts ([SWE2-ADR-003](ADR/SWE2-ADR-003_architecture_enforcement.md));
DGP backends are injected into generators rather than named by them.

**Key decisions:**
- **SWC = SYE at module granularity**: one software component per system element, boundary
  = import boundary. → [SWE2-ADR-001](ADR/SWE2-ADR-001_swc_granularity.md)
- **Instances as the strategy interface**: selectors, samplers and DGPs are passed as instances;
  registry factories in core are construction helpers only. → [SWE2-ADR-002](ADR/SWE2-ADR-002_strategy_instances.md)
- **Import contracts as enforcement**: the architecture of §3 is checked, not trusted. →
  [SWE2-ADR-003](ADR/SWE2-ADR-003_architecture_enforcement.md)

---

## 3. C4 Container Diagram

```plantuml
@startuml
!include <C4/C4_Container>

LAYOUT_WITH_LEGEND()

title C4 Container Diagram — badgers Software Architecture (SWC decomposition)

Person(user, "Data scientist / researcher", "Calls generate(X, **params) on own data")
Person(devr, "Library developer", "Adds generators by composing contracts")
System_Ext(pypi, "PyPI", "Package distribution (development-time)")

System_Boundary(soi, "badgers (one pip package)") {

  Boundary(core, "Contracts  [badgers.core]") {
    Container(core_base, "SWC-CORE-BASE", "Python (badgers/core: base, pipeline, decorators, utils)", "generate() contract, Pipeline chaining, input validation and conversion, RNG helpers")
    Container(core_sel, "SWC-CORE-SEL", "Python (badgers/core/selectors)", "Selector presets; WHICH rows/cells get a deficit")
    Container(core_smp, "SWC-CORE-SMP", "Python (badgers/core/sampling)", "OOD sampler strategies; WHAT values are injected")
    Container(core_dgp, "SWC-CORE-DGP", "Python (badgers/core/dgp: base.py, one base class DGP)", "DGP whole-graph contract (fit/sample/intervene); HOW a deficit propagates in a causal graph")
  }

  Boundary(be, "DGP backends (injected, lazy)  [badgers.core.dgp.backends]") {
    Container(dgp_be, "SWC-DGP-BE", "Python + DoWhy/gcm, PyMC (lazy imports)", "Concrete SCM engines behind the DGP protocol")
  }

  Boundary(gens, "Generators  [badgers.generators]") {
    Container(gen_tab, "SWC-GEN-TAB", "Python (badgers/generators/tabular_data)", "Outliers, noise, missingness, drift, imbalance — direct and causal")
    Container(gen_mod, "SWC-GEN-MOD", "Python (badgers/generators: time_series, graph, text, stubs)", "Non-tabular deficits on the same contracts")
  }

  Boundary(dev, "Development-time (not shipped)") {
    Container(bench, "SWC-BENCH", "Python (benchmarks/ + CLI)", "Benchmark suite execution, baseline storage and compare")
  }
}

Rel(user, core_base, "import API; generate(X, **params) (Python call)")
Rel(user, gen_tab, "instantiate generator with seeded random_generator")
Rel(user, gen_mod, "instantiate generator with seeded random_generator")
Rel(devr, gens, "compose contracts (Python call)")
Rel(core_base, core_sel, "selector types")
Rel(core_base, core_smp, "sampler types + factory helpers")
Rel(core_base, core_dgp, "DGP protocol types")
Rel(gen_tab, core_base, "inherits/validates via preprocess_inputs")
Rel(gen_tab, core_sel, "consumes selector instance")
Rel(gen_tab, core_smp, "consumes sampler instance")
Rel(gen_tab, core_dgp, "uses the DGP whole-graph verbs for causal variants")
Rel(gen_mod, core_base, "inherits/validates via preprocess_inputs")
Rel(gen_mod, core_sel, "consumes selector instance")
Rel(core_dgp, dgp_be, "protocol calls (backend injected at construction)")
Rel(bench, gen_tab, "times generate() calls (development-time)")
Rel(bench, gen_mod, "times generate() calls (development-time)")
Rel(pypi, core_base, "wheel distribution (development-time)")

@enduml
```

---

## 4. C4 Dynamic Diagrams

> One sequence diagram at container level for each key data flow. SWE5 §4 verifies these
> flows during integration.

### 4.1 Flow 1 — Direct tabular generation (select → inject → label)

```plantuml
@startuml
skinparam defaultFontSize 10
skinparam sequenceArrowThickness 1.5

title C4 Flow — Direct tabular deficit generation

participant "Caller" as U
participant "SWC-GEN-TAB" as G
participant "SWC-CORE-BASE" as B
participant "SWC-CORE-SEL" as S
participant "SWC-CORE-SMP" as M

U -> G : generate(X, selector=..., sampler=..., seed=rng)
group Contract steps (family-independent, SYS3 §6.2)
  G -> B : preprocess_inputs(X)
  B --> G : np.ndarray X (validated, converted)
  G -> S : use selector instance
  S -> S : selector(X, targets) -> {target: mask or score}
  S --> G : selection specs
end
group Family-specific value synthesis
  G -> M : Sampler.sample(rng, X, columns, n)  [outlier family]
  M --> G : synthetic out-of-distribution values
  G -> G : inject values / delete rows / shift values (family algorithm)
end
G -> G : set deficit labels per family semantics
G --> U : Xt (np.ndarray) + label getters
@enduml
```

### 4.2 Flow 2 — Causal generation (fit → select parent → inject → propagate)

```plantuml
@startuml
skinparam defaultFontSize 10
skinparam sequenceArrowThickness 1.5

title C4 Flow — Causal DGP-based deficit propagation

participant "Caller" as U
participant "SWC-GEN-TAB" as G
participant "SWC-CORE-DGP" as D
participant "SWC-DGP-BE" as BE
participant "SWC-CORE-SEL" as S

U -> G : generate(X, dgp=..., selector=..., node=..., seed=rng)
G -> D : fit the original SCM lazily (dgp.fit on clean X)
D -> BE : whole-graph fit (backend injected)
BE --> D : fitted SCM
G -> S : selector(X, [node]) -> mask
S --> G : parent-node defect sites
G -> D : intervene: pin deficit values at parent node
D -> BE : backend-private per-node evaluation (noise from caller rng)
BE --> D : intervened values
D -> D : propagate deficit to child nodes via graph edges
D --> G : intervened dataset
G -> G : set causal deficit labels
G --> U : Xt (np.ndarray) + label getters
@enduml
```

### 4.3 Flow 3 — Development-time benchmark run

```plantuml
@startuml
skinparam defaultFontSize 10
skinparam sequenceArrowThickness 1.5

title C4 Flow — Benchmark suite execution (development-time)

participant "Developer / CI" as U
participant "SWC-BENCH" as B
participant "SWC-GEN-TAB" as G

U -> B : python -m benchmarks run --iterations N
B -> B : auto-discover registered benchmark modules
B -> G : instantiate generator with seeded RNG; call generate(X, **params)
G --> B : Xt + timing result
B -> B : store result; compare against stored baseline (.benchmarks/)
B --> U : timing report / regression verdict
@enduml
```

---

## 5. C4 Deployment Diagram [option: OPT-DEPLOY]

> Not applicable — OPT-DEPLOY not selected (tailoring.yaml). Deployment model: a single pip
> package installed into any CPython 3.11–3.14 environment on a workstation or CI runner
> (SYS3 §9); no clusters, servers or dedicated hardware.

---

## 6. Container Descriptions

> Every container is a software component (SWC) and realizes exactly one system element
> with realization software from SYS3 §5 (TRR-12).

| ID | Container | Realizes (SYE) | Technology | Deployment | Key responsibility |
|---|---|---|---|---|---|
| `SWC-CORE-BASE` | `badgers.core` (base, pipeline, decorators, utils) | [SYE-CORE-BASE](../SYS3/SYS3-ARCHITECTURE.md#51-generator-foundation) | Python 3.11–3.14 | In-process (one pip package) | `generate(X, **params)` contract, `Pipeline` chaining, input validation and conversion, RNG/probability helpers |
| `SWC-CORE-SEL` | `badgers.core.selectors` | [SYE-CORE-SEL](../SYS3/SYS3-ARCHITECTURE.md#52-selectors) | Python | In-process (one pip package) | Selector presets (instances, no registry) plus the multiplicity contract family; selection specs along the two axes (SYS1 [Q8](../SYS1/SYS1-DOMAIN.md#9-open-questions)) |
| `SWC-CORE-SMP` | `badgers.core.sampling` | [SYE-CORE-SMP](../SYS3/SYS3-ARCHITECTURE.md#53-samplers) | Python | In-process (one pip package) | OOD sampler strategies + factory helpers (`Sampler.sample`) |
| `SWC-CORE-DGP` | `badgers.core.dgp` (base.py, one base class DGP) | [SYE-CORE-DGP](../SYS3/SYS3-ARCHITECTURE.md#54-dgp-contract) | Python | In-process (one pip package) | Whole-graph DGP contract (`fit`/`sample`/`intervene`); no shipped backend, no edit vocabulary |
| `SWC-DGP-BE` | `badgers.core.dgp.backends` | [SYE-DGP-BE](../SYS3/SYS3-ARCHITECTURE.md#55-dgp-backends) | Python + DoWhy/gcm, PyMC (lazy imports, optional extras) | In-process (one pip package) | Concrete SCM engines behind the DGP protocol; never imported by generators |
| `SWC-GEN-TAB` | `badgers.generators.tabular_data` | [SYE-GEN-TAB](../SYS3/SYS3-ARCHITECTURE.md#56-tabular-generators) | Python + NumPy 2.x, pandas | In-process (one pip package) | Tabular deficit families (outliers, noise, missingness, drift, imbalance), direct and causal variants, deficit labels |
| `SWC-GEN-MOD` | `badgers.generators.{time_series,graph,text,image,geolocated_data}` | [SYE-GEN-MOD](../SYS3/SYS3-ARCHITECTURE.md#57-other-modality-generators) | Python + modality-native containers | In-process (one pip package) | Non-tabular deficits on the same contracts (time series, graph, text; image/geolocated stubs) |
| `SWC-BENCH` | `benchmarks/` | [SYE-BENCH](../SYS3/SYS3-ARCHITECTURE.md#58-benchmark-framework) | Python + CLI (`python -m benchmarks`) | In-repo only, not shipped | Benchmark auto-registration, timing runs, baseline storage and compare ([SWE2-ADR-001](ADR/SWE2-ADR-001_swc_granularity.md)) |

---

## 7. Software Interfaces

> All interfaces are internal call contracts (ISI, SYS3 §7.1); no REST API, message bus or
> external interfaces exist (OPT-EXT not selected — in-process library, SYS3 §7.2).

### 7.1 Internal Call Contracts

| Interface | Provider SWC | Consumer SWC | Contract | Traces to |
|---|---|---|---|---|
| Caller ↔ generator (`generate(X, **params) -> Xt`) | `SWC-CORE-BASE` (contract mechanism; generator packages provide family implementations) | Caller | [SWR-IF-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements) | [ISI-BASE-GEN](../SYS3/SYS3-ARCHITECTURE.md#71-internal-interfaces-call-contracts) |
| Generator ↔ selector (`selector(X, targets) -> {target: mask or score}`) | `SWC-CORE-SEL` | generators (tabular and other modalities) | [SWR-IF-02](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements) | [ISI-SEL-GEN](../SYS3/SYS3-ARCHITECTURE.md#71-internal-interfaces-call-contracts) |
| Generator ↔ sampler (`Sampler.sample(rng, X, columns, n) -> values`) | `SWC-CORE-SMP` | tabular outlier family | [SWR-IF-03](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements) | [ISI-SMP-GEN](../SYS3/SYS3-ARCHITECTURE.md#71-internal-interfaces-call-contracts) |
| DGP ↔ backend (`fit` / `sample` / `intervene`) | `SWC-DGP-BE` | DGP consumers (injected at construction) | [SWR-IF-04](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements) | [ISI-DGP-BE](../SYS3/SYS3-ARCHITECTURE.md#71-internal-interfaces-call-contracts) |
| Caller ↔ deficit-label getters | generator packages (family semantics) via the shared base mechanism | Caller | [SWR-IF-05](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements) | [ISI-BASE-LBL](../SYS3/SYS3-ARCHITECTURE.md#71-internal-interfaces-call-contracts) |
| Benchmark framework ↔ generators (timed runs) | generator modules (auto-registered) | benchmark CLI (development-time) | [SWR-IF-06](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements) | [ISI-BENCH-GEN](../SYS3/SYS3-ARCHITECTURE.md#71-internal-interfaces-call-contracts) |

### 7.2 External Interfaces [option: OPT-EXT]

> Not applicable — OPT-EXT not selected (tailoring.yaml). The software performs no runtime
> network access ([SWR-NFR-SEC-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements));
> the only external touchpoints are development-time (PyPI download, CI).

---

## 8. ADR Overview

| ADR | Decision | Status |
|---|---|---|
| [SWE2-ADR-001](ADR/SWE2-ADR-001_swc_granularity.md) | One SWC per system element, at module/package granularity | Accepted |
| [SWE2-ADR-002](ADR/SWE2-ADR-002_strategy_instances.md) | Strategy parameters are instances; registry factories are construction helpers | Accepted |
| [SWE2-ADR-003](ADR/SWE2-ADR-003_architecture_enforcement.md) | Import-linter contracts as the SWC-boundary enforcement mechanism | Accepted |

> System-level ADRs (SYS3 §10, ADR-001…007) remain authoritative for decisions already made
> at system level; the SWE2 ADRs above record software-level refinements.

---

## 9. Allocation: Software Requirements → Software Components

> Every software requirement from SWE1 is allocated to exactly one software component
> (TRR-16). Cross-cutting requirements are allocated to the component that provides the
> mechanism and marked as cross-cutting in the remark.

| Software requirement (SWE1) | Software component | Remark |
|---|---|---|
| [SWR-TAB-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#31-one-call-tabular-deficit-generators-swf-tab) | `SWC-GEN-TAB` | |
| [SWR-TAB-02](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#31-one-call-tabular-deficit-generators-swf-tab) | `SWC-GEN-TAB` | Seeded construction of generators |
| [SWR-TAB-03](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#31-one-call-tabular-deficit-generators-swf-tab) | `SWC-GEN-TAB` | Selection on un-mutated input (ordering per SWE1 §11.1) |
| [SWR-TAB-04](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#31-one-call-tabular-deficit-generators-swf-tab) | `SWC-GEN-TAB` | |
| [SWR-TAB-05](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#31-one-call-tabular-deficit-generators-swf-tab) | `SWC-CORE-BASE` | `Pipeline` chaining |
| [SWR-TAB-06](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#31-one-call-tabular-deficit-generators-swf-tab) | `SWC-GEN-TAB` | Mechanism note [ADR-004](../SYS3/ADR/ADR-004_vectorized_numpy.md) |
| [SWR-TAB-07](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#31-one-call-tabular-deficit-generators-swf-tab) | `SWC-GEN-TAB` | `noise/` subpackage; selector contract reuse |
| [SWR-TAB-08](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#31-one-call-tabular-deficit-generators-swf-tab) | `SWC-GEN-TAB` | `noise/` subpackage; per-class rates via the `ClassBernoulliSelector` core preset |
| [SWR-CAUS-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#32-causal-dgp-based-generators-swf-caus) | `SWC-GEN-TAB` | `CausalGenerator` lives in the tabular package |
| [SWR-CAUS-02](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#32-causal-dgp-based-generators-swf-caus) | `SWC-DGP-BE` | Backend contract stability; injected, never imported |
| [SWR-CAUS-03](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#32-causal-dgp-based-generators-swf-caus) | `SWC-CORE-DGP` | Propagation mechanism (whole-graph intervention semantics, the base class's cascade walk) |
| [SWR-CAUS-04](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#32-causal-dgp-based-generators-swf-caus) | `SWC-CORE-DGP` | Whole-graph protocol ([ADR-008](../SYS3/ADR/ADR-008_whole_graph_dgp_protocol.md)); per-node verbs become backend-private |
| [SWR-CAUS-05](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#32-causal-dgp-based-generators-swf-caus) | `SWC-DGP-BE` | `GcmDGP` adapter; lazy `dowhy` extra (pgmpy backend dropped 2026-12-22, benchmark evidence) |
| [SWR-CAUS-06](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#32-causal-dgp-based-generators-swf-caus) | `SWC-GEN-TAB` | Missingness-as-selectors (SYS1 Q6) in the missingness subpackage |
| [SWR-CAUS-07](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#32-causal-dgp-based-generators-swf-caus) | `SWC-GEN-TAB` | `*Classes` keep decision (SYS1 Q3, closed 2026-12-22): separate classes, naming convention `Classes` inserted before `Generator` |
| [SWR-SEL-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#33-unified-selector-contract-swf-sel) | `SWC-CORE-SEL` | |
| [SWR-SEL-02](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#33-unified-selector-contract-swf-sel) | `SWC-CORE-SEL` | |
| [SWR-SEL-03](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#33-unified-selector-contract-swf-sel) | `SWC-CORE-SEL` | Two-axes presets (SYS1 Q8) |
| [SWR-SEL-04](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#33-unified-selector-contract-swf-sel) | `SWC-CORE-SEL` | |
| [SWR-GT-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#34-deficit-label-reporting-swf-gt) | `SWC-GEN-TAB` | |
| [SWR-GT-02](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#34-deficit-label-reporting-swf-gt) | `SWC-GEN-TAB` | |
| [SWR-GT-03](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#34-deficit-label-reporting-swf-gt) | `SWC-CORE-BASE` | Uniform label accessor mechanism (additive) |
| [SWR-GT-04](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#34-deficit-label-reporting-swf-gt) | `SWC-GEN-TAB` | |
| [SWR-GT-05](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#34-deficit-label-reporting-swf-gt) | `SWC-GEN-MOD` | |
| [SWR-IF-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements) | `SWC-CORE-BASE` | Provider of the one-call contract |
| [SWR-IF-02](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements) | `SWC-CORE-SEL` | Provider of the selector interface |
| [SWR-IF-03](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements) | `SWC-CORE-SMP` | Provider of the sampler interface |
| [SWR-IF-04](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements) | `SWC-DGP-BE` | Provider of the backend interface (injected) |
| [SWR-IF-05](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements) | `SWC-GEN-TAB` | Family label getters (analog in the other-modality package) |
| [SWR-IF-06](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements) | `SWC-BENCH` | Development-time consumer |
| [SWR-NFR-PERF-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements) | `SWC-BENCH` | Cross-cutting: benchmark compare gate is the verification mechanism |
| [SWR-NFR-REL-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements) | `SWC-CORE-BASE` | Cross-cutting: fail-fast validation before transformation |
| [SWR-NFR-SEC-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements) | `SWC-CORE-BASE` | Cross-cutting: no network code paths anywhere in the library |
| [SWR-NFR-SEC-02](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements) | `SWC-BENCH` | Cross-cutting: synthetic/public datasets live in benchmarks, tests and examples |
| [SWR-NFR-MOD-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements) | `SWC-CORE-BASE` | Cross-cutting: import-linter contracts over all SWCs ([SWE2-ADR-003](ADR/SWE2-ADR-003_architecture_enforcement.md)) |
| [SWR-NFR-MOD-02](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements) | `SWC-CORE-BASE` | Cross-cutting: public-contract completeness |
| [SWR-NFR-IOP-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements) | `SWC-CORE-BASE` | Public API stability |
| [SWR-NFR-PORT-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements) | `SWC-CORE-BASE` | Cross-cutting: whole-package tox matrix |

---

## 10. Resource Budgets per Component [option: OPT-RESOURCES]

> Not applicable — OPT-RESOURCES not selected (tailoring.yaml). No hard CPU/memory budgets;
> performance is a quality goal verified by the benchmark framework ([SWR-NFR-PERF-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements)).

---

## 11. Architecture Analysis

> Analyze the software architecture (ASPICE SWE.2.BP3): functionality, timing, resource
> consumption (§10), concurrency, and the suitability of pre-existing or third-party
> components; support the estimates (PM §4). Record decisions as SWE2 ADRs (§8).

| Aspect | Method | Result | Affected SWC / ADR |
|---|---|---|---|
| Functional coverage | Allocation table §9 vs SWE1 register §2 | All 32 SWRs allocated to exactly one SWC; every software SYE realized (TRR-12, TRR-16) | all SWCs, [SWE2-ADR-001](ADR/SWE2-ADR-001_swc_granularity.md) |
| Timing of flow 4.1 (select → inject → label) | Benchmark scaling runs (SYS5 verification; [ADR-004](../SYS3/ADR/ADR-004_vectorized_numpy.md)) | Linear in rows in the common paths, verified by the benchmark component; assistant-session benchmark run currently blocked by sandbox (see §12) | tabular generators; benchmark framework |
| Timing of flow 4.2 (causal propagation) | Estimate + existing semantics tests | Propagation cost dominated by backend fitting; lazy fitting keeps the non-causal path unaffected | `SWC-CORE-DGP`, `SWC-DGP-BE` |
| Concurrency | Design review | Single-threaded, pure function calls; no shared mutable state beyond the per-call RNG → no concurrency analysis required; callers may parallelize across processes | all SWCs |
| Suitability of third-party components | Review of license, maturity, maintenance | NumPy 2.x, pandas, scipy: mature, permissive licenses, actively maintained; DoWhy/gcm and PyMC: heavier, optional extras behind lazy imports — base install stays light | `SWC-DGP-BE`, `SWC-GEN-TAB` |
| Enforcement of SWC boundaries | `lint-imports` in CI | Contracts encode §3 dependency directions; lazy-import hygiene covered by a dedicated test | [SWE2-ADR-003](ADR/SWE2-ADR-003_architecture_enforcement.md) |
| Estimate support (PM §4) | SWE1 §11 + benchmark baselines | Generator work is refinement of the status quo; remaining estimates driven by the label-accessor extension ([SWR-GT-03](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#34-deficit-label-reporting-swf-gt)) and modality stubs | core mechanism; other-modality package |

---

## 12. Open Questions and Risks

| Topic | Refining SWRs / elements | Open point |
|---|---|---|

