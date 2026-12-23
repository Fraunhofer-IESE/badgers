# SYS1 — Domain Analysis & Requirements Elicitation

> **Purpose:** Establish a shared understanding of the problem domain, the system of
> interest (SOI) and the current state of practice before requirements are written.
> Nothing in the downstream process areas (SYS2 ff., SWE1–SWE6) should be specified
> without the foundation laid here.
>
> **ASPICE equivalent:** SYS.1 (Requirements Elicitation).
>
> **Output used by:** SYS2 (use cases reference domain entities), SYS3 (research findings
> constrain architecture decisions), SWE1 (domain model and vocabulary are the basis for
> software requirements), KNW (knowledge schema mirrors the domain model), SWE3 (data
> models mirror the domain model), SYS5 (MOEs are the validation criteria).

**Document control** (see APPROACH §7.2)

| Status | Version | Authors | Reviewed by | Agreed with | Date |
|---|---|---|---|---|---|
| Draft | 0.1 | `agent:copilot` | `siebert` | `siebert` | 2026-12-07 |

---

## 1. Problem Statement

> Describe the core problem this system solves. Be specific: who has the problem, in
> which context, and what does it cost if it remains unsolved?

| Question | Answer |
|---|---|
| Who has the problem? | Data scientists and ML researchers (at Fraunhofer-IESE and in the open-source community) who build, benchmark and operate data analysis and ML pipelines. |
| What is the problem? | Data quality deficits (outliers, missing values, noise, drift, imbalance, label noise, typos, …) degrade pipelines, but their impact is hard to study systematically: test data with controlled deficits must be hand-crafted ad hoc per experiment, with inconsistent semantics, no deficit labels and no reproducibility. |
| In which context does it occur? | Offline data science work (notebooks, pipelines, benchmarks) on tabular data, time series, text, graphs, images and geolocated data; no runtime/production integration. |
| What does it cost if unsolved? | Robustness and quality claims about pipelines rest on uncontrolled experiments; results are hard to reproduce, compare and trust; data quality research lacks a shared tool and vocabulary. |
| What does success look like? | A user can augment any dataset with a parameterized, reproducible data quality deficit from a stable one-call API and know exactly which rows were affected. |

### 1.1 Mission (MSN)

| ID | Mission | Success criterion |
|---|---|---|
| MSN-001 | Enable data scientists to augment existing data with systematic, controlled and reproducible data quality deficits, so that the impact of data quality on data science pipelines can be measured and understood. | A pipeline builder can generate deficits (outliers, missing values, noise, drift, imbalance, …) from the library's public API on their own data, reproduce the same result with the same seed, and identify which input rows carry the deficit. |

### 1.2 Hazards (HAZ)

OPT-CRITICAL is not selected (tailoring.yaml): no systematic hazard analysis method is
applied. Hazards identified from the domain analysis are data- and experiment-integrity
hazards, not safety hazards; severity is rated accordingly. Every HAZ must be mitigated
by at least one NFR in SYS2 (TRR-04).

| ID | Hazard | Consequence | Severity | Mitigated by (SYS2) |
|---|---|---|---|---|
| `HAZ-EXP-01` | A generator's statistical semantics deviate from its documented behavior (e.g., an MCAR deficit is actually value-dependent). | Experiments and benchmarks built on wrong assumptions; conclusions about pipeline robustness are invalid; research results published on this basis are misleading. | Medium | `<NFR-…>` (filled in during SYS2) |
| `HAZ-EXP-02` | Generation is not reproducible (hidden RNG state, environment dependence) or changes silently between versions. | Results cannot be reproduced or compared across experiments and releases; silent output changes corrupt established benchmarks. | Medium | `<NFR-…>` (filled in during SYS2) |

---

## 2. System of Interest (SOI)

### 2.1 SOI Name and Short Description

```
Badgers: a Python library that augments existing data with parameterized, reproducible
data quality deficits (outliers, missing values, noise, drift, imbalance, typos, …) for
data scientists testing and benchmarking data science pipelines.
```

### 2.2 SOI Boundary

| Inside the SOI | Outside the SOI (external context) |
|---|---|
| Generator objects per modality and deficit family (`badgers.generators.*`), invoked by `generate(X, **params)` | The user's data science pipeline / model under test (a consumer of the generated data) |
| Core contracts: selector contract (which rows are affected), sampler contract (what values are produced), DGP contract (how a causal model propagates a deficit) | Data storage, I/O, databases (the user owns all data handling) |
| Deficit-label reporting on generators (row-level getters, `*_labels_` attributes) | The user's analysis, model training and evaluation logic |
| Reproducibility primitives: explicit seeded random generators, composition helpers (pipeline, decorators) | Package distribution (PyPI), CI infrastructure, documentation hosting |
| Tabular, time series, text, graph, image and geolocated generator families | Real production systems (badgers runs offline; no chaos engineering into live systems) |

### 2.3 Operating Modes

| Mode | Description | Key constraints |
|---|---|---|
| Normal generation | A user calls a generator's `generate(X, **params)` on their data and receives the transformed data `Xt`. | An explicit seeded `random_generator` is required (no default); the input `X` must match the generator's modality (e.g., DataFrame, Graph, time series format). |
| Composed generation | Several generators are chained (pipeline / decorator helpers) to apply multiple deficits in sequence. | Each step's output feeds the next step; labels of intermediate steps become harder to attribute — semantics documented per family. |
| Development of new generators | A developer implements a novel generator on top of the core contracts (selectors, samplers, DGPs, decorators). | The core never imports concrete generators; generator code must satisfy the import-linter contracts and the `generate(X, **params)` signature. |
| Benchmarking | The benchmark framework runs generators repeatedly to measure performance against baselines. | Runs are offline and reproducible; baselines live in `.benchmarks/baselines/`. |
| Degraded operation | None. A generator either performs its transformation or raises an error; there is no silent partial result. | Invalid inputs (wrong modality, invalid parameters) raise `TypeError`/`ValueError`, never produce uncontrolled output. |

---

## 3. Stakeholders (SH)

Stakeholders are all persons, organizations and authorities with a legitimate interest in
the system, its operation or its effects. They are the primary sources of stakeholder
needs (SHN).

| ID | Stakeholder | Category | Primary interest |
|---|---|---|---|
| SH-001 | Data scientists / ML engineers | Domain user | Augment their own datasets with realistic, controlled deficits to test and benchmark pipelines robustness. |
| SH-002 | Fraunhofer-IESE researchers (data quality research group) | Domain user / operator of the research | A shared, citable tool and vocabulary for data quality experiments; reproducible results for publications. |
| SH-003 | Open-source users of the PyPI package | Domain user (external) | Stable, documented API (`generate(X, **params)`); no surprises on upgrade; useful defaults. |
| SH-004 | Contributors / library developers | Developer | A clear, layered core structure (generators, selectors, samplers, DGP backends) with enforced import contracts, to add novel generators without touching the core. |
| SH-005 | Maintainers / release managers | Operator | Working CI (tox across Python 3.11–3.14, flake8, lint-imports), green PR checklist, reproducible benchmark baselines. |
| SH-006 | Badgers project team (product owner) | Customer | Library adoption and usefulness; a maintainable architecture that grows with new modalities and deficit families. |

---

## 4. Domain Model

> A lightweight conceptual model of the problem domain. It is not a data model or class
> diagram — it captures the real-world entities and relationships the system operates on.
>
> The domain diagram (§4.1) formalizes the model visually. Key entities (§4.2) and their
> relationships (§4.3) are defined in prose; the vocabulary (§4.4) establishes the shared
> language. Use domain language, not technical language. No software concepts here (no
> "database", "API", "service").


### 4.1 Domain Model Diagram

```plantuml
@startuml
!theme plain
hide empty members

package "Data quality testing domain" {

  class "Dataset" as Dataset {
    +modality : Modality
    +rows / instances : Records
    +annotations (e.g. class labels) : Values
  }

  class "Data Quality Deficit" as Deficit {
    +family : DeficitFamily
    +affected rows : Selection
    +intensity / parameters : Parameters
  }

  class "Modality" as Modality {
    TABULAR
    TIME_SERIES
    TEXT
    GRAPH
    IMAGE
    GEOLOCATED
  }

  class "DeficitFamily" as DeficitFamily {
    OUTLIERS
    MISSING_VALUES
    NOISE
    DRIFT
    IMBALANCE
    TYPO
    ...
  }

  class "Generator (domain actor's tool)" as GeneratorTool {
    +one call per deficit
    +seeded randomization
    +reports affected rows
  }

  class "Ground Truth" as GroundTruth {
    +affected rows of the input
    +selected vs. changed rows
  }

  class "Analysis Pipeline" as Pipeline {
    +model or data processing
    +evaluated against deficits
  }

  enum "DeficitFamily" as EF {
    OUTLIERS
    MISSING_VALUES
    NOISE
    DRIFT
    IMBALANCE
    TYPO
  }

  Dataset --> Pipeline : is analyzed by
  GeneratorTool --> Dataset : transforms
  GeneratorTool --> GroundTruth : reports
  GeneratorTool ..> EF : realizes one DeficitFamily
  GroundTruth --> Pipeline : enables evaluation
}

legend right
  |= Notation |= Meaning |
  | class | Domain entity |
  | enum | Enumeration of values |
  | A *-- B | Composition |
  | A --> B | Directed association |
  | ..> | Dependency |
endlegend

@enduml
```

### 4.2 Key Entities

| Entity | Definition | Example |
|---|---|---|
| Dataset | A collection of data in one modality (tabular records, a time series, text, a graph, images, geolocated points) that may carry annotations such as class labels or target values. | A pandas DataFrame of sensor readings with a fault-class label column. |
| Modality | The structural kind of data a dataset belongs to; determines which generators apply. | Tabular data; time series; text; graph; image; geolocated data. |
| Data quality deficit | A systematic deviation from intended data quality, injected into a dataset: value distortions, dropped or duplicated rows, missing cells, distribution shifts. | An outlier appended to a dataset; 10 % of cells set to NaN; drift applied to one class. |
| Deficit family | The category of the deficit by its quality problem: outliers, missing values, noise (feature noise and label noise), drift, imbalance, typos, transmission errors, changepoints, trends, … | The missing-values family covers MCAR, MAR and MNAR mechanisms. |
| Generator | A parameterized, seeded tool that applies one deficit (or a composition) to a dataset in a single call and reports which rows were affected. | `AdditiveNoiseGenerator.generate(X, distribution=norm(scale=0.5))`. |
| Deficit labels | The information about which rows (or cells) of the data carry or caused the last injected deficit, so the user can measure a pipeline's reaction. | `get_outliers_labels()` on an outlier generator; `missing_values_indices_` on a missingness generator. |
| Selection | The subset of rows (or cells) on which a deficit is applied. Two independent axes characterize how a selector decides (see Q8): **decision source** — value-blind (the decision ignores data values, e.g. random or exact count) or value-driven (the decision depends on data values, e.g. class restriction, top quantile) — and **decision granularity** — row-uniform (one yes/no per row, applied to all targeted columns) or per-column (a separate probability or mask per column, so individual cells can differ). | A `ClassSelector` is value-driven but row-uniform (a selected row is selected wholesale); a `TopQuantileSelector` is value-driven per-column; a `CountSelector` is value-blind and row-uniform. |
| Reference column | The column position a value-driven selector READS to make its decision (e.g. the column whose quantile is thresholded, the class column, the column whose values couple missingness in MAR). It is part of the selector's construction; the column(s) it writes are its `columns` scope. Self-coupling (the selector reads the same column it selects) is called **self mode**. | "Driver" (retired term: AISyE uses it for architecture/business drivers); the target column of supervised learning. |
| Multiplicity | The per-row integer COUNT answering "how many times does this row appear in the output" (`m[i] >= 1`; 1 = keep once). A second selector contract family in `badgers.core.selectors.multiplicities` — `__call__(X) -> (n,)` int array, used AS-IS by the consumer with no realization rule — in contrast to the deficit contract's `[0, 1]` specs realized as `rng.random(n) < spec`. Consumed by `OversamplingGenerator`; a multiplicity of 0 is invalid because oversampling never drops rows (that is the deficit contract's job). | A sampling *weight* (per-row loss/training weight in ML jargon); a fractional rate (multiplicities are counts). |
| Causal data-generating process (DGP) | An explicit model of relationships between data attributes (a causal graph over parent/child nodes), used to propagate a defect from a parent node to its dependent children. | Scaling an upstream edge coefficient in a DGP and recomputing downstream columns. |
| Analysis pipeline | The user's model or data processing under evaluation; it consumes both the original and the deficit-augmented datasets. | A classifier whose accuracy drop under injected noise is measured. |

### 4.3 Key Relationships

| Relationship | Cardinality | Description |
|---|---|---|
| Dataset — Modality | N — 1 | Every dataset has exactly one modality; modalities group applicable generators. |
| Dataset — Deficit | 1 — 0..N | One dataset can receive several deficits, sequentially or composed. |
| Deficit — DeficitFamily | N — 1 | Every deficit belongs to exactly one family. |
| Generator — Deficit | 1 — 1 | One generator call applies one deficit configuration to one dataset. |
| Generator — Deficit labels | 1 — 0..1 | A generator call can report labels telling what the deficit did to each row (modified/dropped/appended). |
| Deficit — Selection | 1 — 1 | Every deficit application is governed by a selection of affected rows/cells. |
| Deficit — DGP | 0..N — 0..1 | Causal deficits propagate through a DGP; direct deficits have none. |
| Dataset — Analysis pipeline | N — N | Pipelines consume many datasets (original and augmented). |

### 4.4 Domain Vocabulary

| Term | Definition | Not to be confused with |
|---|---|---|
| Generator | An object exposing `generate(X, **params) -> Xt` that augments input data with one data quality deficit. | A random data *synthesizer* that creates data from nothing; a sklearn *transformer* fitted on data. |
| Deficit | A systematic, controlled deviation from data quality injected into data. | A natural error, or a "bug" in the library. |
| Modality | The structural kind of data (tabular, time series, text, graph, image, geolocated). | A data *format* (CSV, Parquet) or storage technology. |
| Family | The deficit category by quality problem (outliers, missingness, noise, drift, imbalance, …). | The modality, or the implementation class. |
| Selector | The observation-side contract deciding WHICH rows/cells receive a deficit (`X -> {variable: mask or score}`). | The sampler that decides WHAT values are produced; an index list. |
| Sampler | A point-generation object that produces the values for injected rows/cells (e.g., out-of-distribution points). | The selector; the generator as a whole. |
| Direct generator | A generator that applies a deficit to existing data without a causal model. | The `*Classes` variants, which restrict a deficit to selected classes via a selector. |
| Causal generator | A generator that injects a defect into a parent node of a data-generating process (DGP) — a user-supplied causal graph — and propagates it to the child nodes (attributes that depend on it) by re-simulation. | A direct generator with a selector; a simulation of a full system. |
| DGP | A data-generating process: an explicit model of attribute relationships from which data is (re-)generated. | A machine-learned model; a probabilistic program's sampler API. |
| Deficit labels | Labels telling the user, row by row (or cell by cell), what the last injected deficit did: **modified** (deficit applied in place), **dropped** (row removed, e.g. imbalance), **appended** (row added, e.g. outliers), or **untouched**. Labels explicitly state whether they refer to the input rows or the output rows — the two can differ whenever rows are appended, dropped or copied. | "Ground truth" (ML jargon); "alignment" (internal shorthand for the input-/output-row distinction). |
| Reproducibility | The property that the same generator, parameters and seeded random generator produce identical results. | Determinism of statistics (a distribution's *shape*), or determinism across library versions (API stability). |
| API stability contract | The promise that the `generate(X, **params)` signature and core structure do not change (per README). | Bit-for-bit output stability across releases (not promised; only reproducibility within one version). |
| Target column | The column position inside a dataset that holds the supervised learning target (class labels for classification, signal values used as labels); the convention of this library is that target-like data lives inside `X` as a dedicated column. | A separate `y` argument (this library has no separate-target API); a feature column merely used by a selector as a read column. |
| Label noise | A deficit applied to the target column: some target values are replaced by wrong ones (flipped), while the features stay untouched — the supervised target is corrupted instead of the features. The two canonical noisy-labels models are **symmetric label noise** (one global flip rate) and **class-conditional label noise** (a per-class rate), both with the destination class uniformly chosen among the other class values (a full per-class transition matrix is deferred, see SYS2 §9.2). | Feature noise (values of feature columns distorted); missingness of the target column (values removed, not replaced by wrong ones). |

---

## 5. Operational Context

### 5.1 User Roles and Stakeholder Needs (SHN)

#### User Roles

| Role | SH reference | Description | Primary interaction with the SOI |
|---|---|---|---|
| Data scientist / researcher | [SH-001](#3-stakeholders-sh), [SH-002](#3-stakeholders-sh), [SH-003](#3-stakeholders-sh) | Practitioner or researcher building/evaluating ML or data-quality pipelines (IESE research or open-source community); medium Python expertise. | Calls generators on their own datasets to create deficit-augmented test data; designs reproducible, citable experiments. |
| Library developer | [SH-004](#3-stakeholders-sh) | Contributor implementing novel generators on the core contracts. | Extends `badgers.generators` using selectors, samplers, DGPs; must not break the core. |
| Maintainer | [SH-005](#3-stakeholders-sh), [SH-006](#3-stakeholders-sh) | Maintains releases, CI, and benchmark baselines. | Runs the PR checklist, tox matrix, benchmarks; publishes to PyPI. |

#### Stakeholder Needs (SHN)

| ID | Need | Source (SH) | Mission (MSN) | Linked MOE |
|---|---|---|---|---|
| SHN-001 | **One-call deficit generation** — "I want to augment my dataset with a specific data quality deficit (outliers, missing values, noise, drift, imbalance, typos, …) in a single, uniform call, regardless of modality, without hand-crafting test data." | [SH-001](#3-stakeholders-sh), [SH-002](#3-stakeholders-sh), [SH-003](#3-stakeholders-sh) | [MSN-001](#11-mission-msn) | `MOE-FUNC-01`, `MOE-FUNC-02` |
| SHN-002 | **Controlled selection** — "I want to decide where a deficit is applied: everywhere, on a random share of rows, on an exact count, or driven by data values (e.g., only one class, only high-value rows), with the same selection semantics across families." | [SH-001](#3-stakeholders-sh), [SH-002](#3-stakeholders-sh) | [MSN-001](#11-mission-msn) | `MOE-FUNC-02` |
| SHN-003 | **Deficit labels for affected rows** — "After generation I need labels that tell me exactly which rows (or cells) the deficit modified, dropped or appended, so I can measure how my pipeline reacts — independent of which generator family I used." | [SH-001](#3-stakeholders-sh), [SH-002](#3-stakeholders-sh) | [MSN-001](#11-mission-msn) | `MOE-INFO-01` |
| SHN-004 | **Reproducibility** — "The same generator, parameters and seed must always produce the same result, so my experiments and benchmarks are repeatable and comparable." | [SH-002](#3-stakeholders-sh), [SH-003](#3-stakeholders-sh), [SH-005](#3-stakeholders-sh) | [MSN-001](#11-mission-msn) | `MOE-REPRO-01` |
| SHN-005 | **Stable API** — "The one-call `generate(X, **params)` API and the core structure must not change unpredictably between versions; changes are documented." | [SH-003](#3-stakeholders-sh), [SH-005](#3-stakeholders-sh), [SH-006](#3-stakeholders-sh) | [MSN-001](#11-mission-msn) | `MOE-MAINT-01` |
| SHN-006 | **Extensible core** — "As a developer I want to add novel generators (new modalities or families) by reusing the core contracts (selector, sampler, DGP), without modifying the core or duplicating its logic." | [SH-004](#3-stakeholders-sh), [SH-006](#3-stakeholders-sh) | [MSN-001](#11-mission-msn) | `MOE-MAINT-02` |
| SHN-007 | **Verified statistical correctness** — "The deficits must do statistically what they claim (e.g., MCAR is value-blind, exact-count produces exactly n affected rows), so experiments rest on valid deficit labels." | [SH-002](#3-stakeholders-sh), [SH-005](#3-stakeholders-sh) | [MSN-001](#11-mission-msn) | `MOE-QUAL-01` |
| SHN-008 | **Reasonable performance** — "Generation of test data must be fast enough for benchmark loops (vectorized, no accidental Python-loop bottlenecks), so experiments run in acceptable time." | [SH-001](#3-stakeholders-sh), [SH-005](#3-stakeholders-sh) | [MSN-001](#11-mission-msn) | `MOE-PERF-01` |
| SHN-009 | **Local operation, no data egress** — "The library runs offline on the user's machine, requires no network, and collects no data, so I can safely use it on confidential datasets." | [SH-001](#3-stakeholders-sh), [SH-003](#3-stakeholders-sh), [SH-006](#3-stakeholders-sh) | [MSN-001](#11-mission-msn) | `MOE-SEC-01` |
| SHN-010 | **Supervised-target corruption (label noise)** — "I want to corrupt the supervised target column of my labeled dataset (symmetric or class-conditional label flips, per the noisy-labels literature), with the same one-call API, selection semantics and deficit labels as the feature-side deficits — so I can study how label noise degrades my pipeline." | [SH-001](#3-stakeholders-sh), [SH-002](#3-stakeholders-sh) | [MSN-001](#11-mission-msn) | `MOE-FUNC-01`, `MOE-FUNC-02`, `MOE-QUAL-01` |

### 5.2 Operational Scenarios

**Scenario 1 — Robustness analysis of a classifier under noise and missing values**
> A data scientist ([SH-001](#3-stakeholders-sh)) has a labeled tabular dataset and wants to know how much the accuracy of their classification pipeline degrades under realistic data quality deficits. They pick two generators for the tabular modality — additive noise with `distribution=norm(scale=0.5)` and an MCAR missingness configuration at 10 % — and call each on a copy of their dataset with a seeded `default_rng(0)`. They sweep the intensity parameters in a loop and record the pipeline's metric per deficit level. Without the system, they would hand-code each distortion; with it, every run is reproducible and the affected rows are known, so degradation can be attributed to the injected deficit.

**Scenario 2 — Controlled drift experiment restricted to one class**
> A researcher ([SH-002](#3-stakeholders-sh)) investigates concept-drift robustness of an ML pipeline. They want drift applied only to the rows of one class, so the observed performance drop is attributable to a known subset. They configure a drift generator for the tabular modality with a class selector restricting the shift to that class's rows, seeded and documented, and compare the pipeline's predictions on drifted vs. undrifted data. The published experiment cites the generator configuration; a colleague reproduces it bit-for-bit with the same seed.

**Scenario 3 — Benchmarking a pipeline across data quality levels**
> A maintainer ([SH-005](#3-stakeholders-sh)) runs the project's benchmark framework (`python -m benchmarks run`) to check that a recent refactor did not slow the generators. The framework executes the generator suite against baselines stored in `.benchmarks/baselines/` and compares timings; regressions are flagged before the next release. Separately, contributors add a novel generator by composing core selectors and samplers, and the import-linter contracts verify the new code respects the layering.

### 5.3 Deployment Environment

| Constraint | Description |
|---|---|
| Network | No runtime network access; the library runs fully offline. Distribution via PyPI; docs hosted by GitHub Pages (development-time only). |
| Hardware | Any workstation or CI runner supporting CPython 3.11–3.14; no dedicated hardware. |
| Data sovereignty | No data leaves the user's machine; no telemetry. Datasets in the repository (examples, benchmarks) must be synthetic or public. |
| Regulatory | None identified (OPT-CRITICAL not selected). |

---

## 6. Measures of Effectiveness (MOE)

> MOEs describe how to measure whether the system fulfills its mission. They are
> mission-oriented (not technical-internal) and form the basis for acceptance criteria in
> SYS2 and validation scenarios in SYS5. Every MOE has a category, a measurable target, a
> measurement method and a link to an operational scenario.

### 6.1 Functional Adequacy (FUNC)

| MOE | Description | Target | Measurement method | Derived from (SHN) |
|---|---|---|---|---|
| `MOE-FUNC-01: Family coverage` | The library provides working generators for the established deficit families (outliers, missing values, noise — feature noise and label noise — drift, imbalance) across the supported modalities (tabular, time series, text, graph). | Each of the five core families has at least one generator per listed modality it applies to; all are importable and callable. | Inventory check against `badgers/generators/` module listing; smoke test `generate()` per generator. | [SHN-001](#51-user-roles-and-stakeholder-needs-shn), [SHN-010](#51-user-roles-and-stakeholder-needs-shn) |
| `MOE-FUNC-02: Selection control` | Deficits can be applied to the whole data, a random share, an exact count, or data-driven subsets (classes, quantiles), uniformly via the selector contract. | All selector presets (Always, Bernoulli, ExactCount, TopQuantile, Class, ClassBernoulli, Proportional) are accepted by the generator families that take selectors. | Test suite run over selector × generator combinations. | [SHN-002](#51-user-roles-and-stakeholder-needs-shn) |

### 6.2 Information Quality (INFO)

| MOE | Description | Target | Measurement method | Derived from (SHN) |
|---|---|---|---|---|
| `MOE-INFO-01: Deficit-label availability` | Users can obtain labels telling, for every generator family, what the deficit did to each row (modified / dropped / appended / untouched) and whether the labels refer to input or output rows. | Every generator family exposes a label report (getter or recorded attribute); each states its input-/output-row reference and its modification kind. | Test suite asserting each generator reports labels after `generate()`; docstring review. | [SHN-003](#51-user-roles-and-stakeholder-needs-shn) |

### 6.3 Reproducibility (REPRO)

| MOE | Description | Target | Measurement method | Derived from (SHN) |
|---|---|---|---|---|
| `MOE-REPRO-01: Seeded reproducibility` | Identical generator + parameters + seed produce identical output, and results depend only on inputs, parameters and the seeded RNG. | 100 % identical outputs for repeated runs with the same seed, across all generators and modalities, within one version. | Repeat-run test suite (same seed twice → identical result); CI coverage across Python 3.11–3.14. | [SHN-004](#51-user-roles-and-stakeholder-needs-shn) |

### 6.4 Quality of Deficit Semantics (QUAL)

| MOE | Description | Target | Measurement method | Derived from (SHN) |
|---|---|---|---|---|
| `MOE-QUAL-01: Statistical correctness` | Each generator's deficit matches its documented statistical semantics (e.g., MCAR value-blind, exact count exact, class restriction exact). | 100 % of generators have documented semantics and at least one test verifying a defining property of those semantics. | Property-based/unit tests per generator (existing pytest suite); review of docstring vs. test claims. | [SHN-007](#51-user-roles-and-stakeholder-needs-shn) |

### 6.5 Performance (PERF)

| MOE | Description | Target | Measurement method | Derived from (SHN) |
|---|---|---|---|---|
| `MOE-PERF-01: Generation throughput` | Generating a deficit-augmented dataset is fast enough for benchmark loops on typical dataset sizes. | No regression beyond a defined threshold versus the stored benchmark baselines (`.benchmarks/baselines/`); no O(n²) accidental behavior on tabular generators. | `python -m benchmarks run --iterations <n>` compared against baselines; run in CI for release candidates. | [SHN-008](#51-user-roles-and-stakeholder-needs-shn) |

### 6.6 Maintainability and Evolution (MAINT)

| MOE | Description | Target | Measurement method | Derived from (SHN) |
|---|---|---|---|---|
| `MOE-MAINT-01: API stability` | The public `generate(X, **params)` API remains compatible within a minor version; breaking changes are versioned and documented. | Zero undocumented breaking changes in the public API between releases; changelog entry for each breaking change. | Changelog review per release; deprecation warnings before removals. | [SHN-005](#51-user-roles-and-stakeholder-needs-shn) |
| `MOE-MAINT-02: Core extension without core changes` | A novel generator can be implemented using only the public core contracts (selectors, samplers, DGPs, decorators). | New generators require no modifications in `badgers.core`; import-linter contracts pass. | `lint-imports` + `tests/core/test_import_hygiene.py`; review of new-generator PRs. | [SHN-006](#51-user-roles-and-stakeholder-needs-shn) |

### 6.7 Security and Data Protection (SEC)

| MOE | Description | Target | Measurement method | Derived from (SHN) |
|---|---|---|---|---|
| `MOE-SEC-01: Offline operation` | The library performs no network access and no telemetry at runtime. | Zero runtime network calls across all generators. | Import/runtime hygiene test (`tests/core/test_import_hygiene.py` and successor checks); dependency review. | [SHN-009](#51-user-roles-and-stakeholder-needs-shn) |

### 6.8 MOE Overview and Scenario Mapping

| MOE | Scenario 1 | Scenario 2 | Scenario 3 |
|---|---|---|---|
| `MOE-FUNC-01` | Primary | Primary | — |
| `MOE-FUNC-02` | Primary | Critical | Secondary |
| `MOE-INFO-01` | Primary | Secondary | — |
| `MOE-REPRO-01` | Critical | Critical | Secondary |
| `MOE-QUAL-01` | Primary | Critical | — |
| `MOE-PERF-01` | — | — | Critical |
| `MOE-MAINT-01` | — | Secondary | Critical |
| `MOE-MAINT-02` | — | — | Critical |
| `MOE-SEC-01` | Secondary | Secondary | — |

---

## 7. Literature Review [option: OPT-RESEARCH]

> Not applicable — OPT-RESEARCH not selected (tailoring.yaml).

## 8. Market Analysis [option: OPT-RESEARCH]

> Not applicable — OPT-RESEARCH not selected (tailoring.yaml).

---

## 9. Open Questions

| # | Question | Criticality | Status | Decision / ADR |
|---|---|---|---|---|
| Q1 | Which existing generators are the stable public surface for a release (the current `*Classes` variants, dummy MCAR/MAR/MNAR variants, and removed/merged twins from TODO.md items 2–5)? | Important | Open | To be decided in SYS2 (feature register) — feature set defines the next release scope |
| Q2 | Ground-truth alignment semantics: are labels aligned to the INPUT (row affected) or the OUTPUT (row carries deficit), uniformly across families? Currently split (outliers output-aligned, imbalance input-aligned). | Critical | Open | TODO.md item 6 tracks this; to be specified in SYS2/SWE1 ([SHN-003](#51-user-roles-and-stakeholder-needs-shn), [MOE-INFO-01](#6-measures-of-effectiveness-moe)) |
| Q3 | Should per-class parameterized variants (`GaussianNoiseClassesGenerator`, `*Classes` drift) remain separate generators or become thin configurations of the unified selector-driven generators? | Important | **Closed 2026-12-22 (WP-11)**: they REMAIN separate classes. Rationale: the per-class parameter has a different type (a `{class_value: magnitude}` dict vs one scalar) which forces dedicated validation and per-class application logic — merging would create a `float | dict` union parameter with murkier failure modes; the unified-selector architecture (TODO items 1, 4) already gives one coherent selection contract across both. Naming convention (recorded): a per-class variant is always named `Classes` inserted before `Generator` after its base generator (`GaussianNoiseClassesGenerator` ↔ `GaussianNoiseGenerator`, `RandomShiftClassesGenerator` ↔ `RandomShiftGenerator`). Revisit trigger: a third per-class variant appearing, or the deferred per-class parameter expressibility in the selector contract (SYS2, post-v0.2.0) | TODO.md items 1, 4; decision in SWE1/SWE2 (API shape) |
| Q4 | What does "affected" mean for causal generators — selected rows only, or also rows passively recomputed after an upstream defect? | Important | Open | TODO.md item 6; to be specified in SYS2 |
| Q5 | Re-introduce the removed `CausalEdgePerturbationGenerator` (relationship-level defects)? | Nice-to-have | Open | Future work in TODO.md; backlog item, no commitment |
| Q6 | Exact-count vs. i.i.d.-rate semantics for MCAR, and how `percentage_missing` maps onto selector intensity knobs. | Important | **Closed 2026-12-22 (WP-10)**: the MCAR preset keeps exact-count semantics (exactly `round(percentage_missing * n)` cells per column via `ExactCountSelector`, backward-compatible with the legacy numbers); i.i.d.-rate is available explicitly via `SelectorBasedMissingValueGenerator(BernoulliSelector(columns, rate=...))`. The presets `MissingCompletelyAtRandom`, `MissingAtRandom` (explicit `reference_columns` mapping), and `MissingNotAtRandom` (self-value coupling) replace the removed `Dummy*` variants; the legacy random-reference draw is not carried over. | TODO.md item 2; implementation in SWE3 |
| Q7 | Milestone dates for M2–M4 (release schedule). | Nice-to-have | Open | Human decision in PM §2 |
| Q8 | The selector contract supports presets that differ along two independent axes (decision source: value-blind vs value-driven; decision granularity: row-uniform vs per-column, e.g. TopQuantile reference-mode and Bernoulli rates produce per-column probabilities, ClassSelector/Always/ExactCount decide row-uniform). The contract itself is confirmed as ground truth (decision 2026-12-11); the axes are, however, only documented in generator docstrings. Document both axes once, in the domain vocabulary (§4.4) and the architecture docs, so users don't have to infer them from code. How a generator combines per-variable selections into its effect (e.g., OR over rows) is the consuming generator's responsibility, documented per family — not part of the selector contract. | Important | **Closed 2026-12-23**: the two axes are documented once in the domain vocabulary (§4.4 "Selection" term) and referenced by SYS2 [FR-SEL-03](../SYS2/SYS2-REQUIREMENTS.md#33-unified-selector-contract-syf-sel) and SYS3 §5.2. Canonical vocabulary: **value-blind / value-driven** for decision source (the module layout `value_free`/`value_driven` keeps "value-free" as a historical implementation name — same concept); **row-uniform / per-column** for decision granularity. How a generator combines per-variable selections stays per-family documented (SWR-SEL-03). Additionally, the selector layer has a SECOND contract family: per-row **multiplicities** (integer counts `>= 1`, used as-is, no realization) in `badgers.core.selectors.multiplicities`, consumed by `OversamplingGenerator` (added to §4.4 and SYS3 §5.2). | SYS2 FR-SEL-03; SYS3 §5.2; SWE2 SWC-CORE-SEL row |
| Q9 | Label noise destination semantics: the two label-noise generators flip to a uniformly chosen OTHER class value. Should a full per-class transition matrix (asymmetric confusion, configurable destination distribution) be added as a third generator later? Deferred for now to keep the parameter space small (decision 2026-12-18). | Nice-to-have | Deferred | Recorded in SYS2 §10 (assumptions); candidate for a future release |
| Q10 | Label noise row selection: the symmetric generator reuses the selector contract (default `BernoulliSelector` over the target column); for the class-conditional generator, `ClassSelector`'s semantics (share of TOTAL rows per class, clipped) do not match per-class flip rates. **Resolved (decision 2026-12-18, user):** a new core preset `ClassBernoulliSelector` (per-class i.i.d. Bernoulli rates over the rows of each listed class) realizes the per-class rates in the selector layer, so the class-conditional generator keeps all row selection in the selector contract like every other family. | Important | Resolved | New preset in `badgers.core.selectors` (SYS2 [FR-SEL-01](../SYS2/SYS2-REQUIREMENTS.md#33-unified-selector-contract-syf-sel)); generator consumes it (SWE3 §2.7) |

---

## 10. Research Synthesis

> OPT-RESEARCH is not selected (tailoring.yaml); no literature or market analysis was
> performed. This section consolidates findings from the repository analysis only
> (README, docs/architecture.md, TODO.md, source structure, existing test/benchmark
> infrastructure).

### 10.1 Validated Assumptions

- The library's core value is a uniform one-call API `generate(X, **params) -> Xt` with deficit labels — *validated by README.md and docs/index.md*.
- The architecture already separates generators, selectors, samplers and DGP backends, with import contracts enforced by `lint-imports` — *validated by docs/architecture.md and pyproject.toml `[tool.importlinter]`*.
- The selector contract is being unified across tabular families (noise, drift, imbalance, missingness, outliers) — *validated by TODO.md items 1–5, with items 1, 3, 4 already done*.
- Reproducibility is enforced by requiring an explicit `random_generator` on every generator (no hidden shared RNG) — *validated by TODO.md R13 fix*.
- The whole test suite runs under pytest with a tox matrix (Python 3.11–3.14) and flake8/lint-imports gates — *validated by AGENTS.md, tox.ini, .github/workflows/tests.yml*.

### 10.2 Architecture Implications

| Implication | Source | Target document |
|---|---|---|
| Selector unification is the driving requirement direction: one shared selection contract across families | TODO.md items 1–5 | `SYS2-REQUIREMENTS.md`, `SWE1-SOFTWARE-REQUIREMENTS.md` |
| Uniform deficit-label reporting (affected rows) must be specified once, with the input-/output-row reference defined per family | TODO.md item 6, [Q2](#9-open-questions), [Q4](#9-open-questions) | `SYS2-REQUIREMENTS.md`, `SWE1-SOFTWARE-REQUIREMENTS.md` |
| Core contracts (selector, sampler, DGP) stay in `badgers.core`; generators compose, never reimplement; backend-blindness is enforced | docs/architecture.md (in-repo import contracts and ADR log) | `SYS3-ARCHITECTURE.md`, `SWE2-SOFTWARE-ARCHITECTURE.md` |
| Reproducibility via explicit seeded `random_generator` is a binding requirement on every generator | TODO.md R13 | `SYS2-REQUIREMENTS.md` (NFR), `SWE3-DETAILED-DESIGN.md` |
| Benchmark framework is a consumer, not a dependency of the library | docs/architecture.md | `SYS3-ARCHITECTURE.md` (system context) |

### 10.3 Known Gaps

- No literature/market analysis of competing data-quality-injection tools exists — *Plan: not selected (tailoring decision); revisit only if OPT-RESEARCH is ever enabled*.
- No systematic comparison of badgers generator semantics against textbook definitions (MCAR/MAR/MNAR) beyond the in-repo mapping — *Plan: SYS2 verification criteria for [MOE-QUAL-01](#6-measures-of-effectiveness-moe)*.
- Performance baselines cover selected generators; not every family has a benchmark — *Plan: extend `benchmarks/` as part of SYS5 validation for [MOE-PERF-01](#6-measures-of-effectiveness-moe)*.

### 10.4 Recommended Work Plan

| Phase | Adjustment | Rationale |
|---|---|---|
| SYS2 | Derive the feature register primarily from the existing generator families and the selector-unification refactor items; decide [Q1](#9-open-questions)–[Q6](#9-open-questions) there | Repository is the source of truth; features must reflect shipped and planned generators |
| SYS3 | Treat the enforced import contracts (see the in-repo ADR log under docs/architecture/adr) as the architectural baseline; no new layering decisions without an ADR | Architecture is already specified and enforced in-repo |
| KNW | Not applicable (OPT-MODELS not selected) — keep algorithm specs in generator docstrings and SWE3 | Tailoring decision 2026-12-07 |
| SWE3 | Specify the deficit-label semantics (which rows are modified/dropped/appended, input- vs output-row reference) before implementing the uniform labels function (TODO item 6) | [Q2](#9-open-questions)/[Q4](#9-open-questions) block consistent implementation |
