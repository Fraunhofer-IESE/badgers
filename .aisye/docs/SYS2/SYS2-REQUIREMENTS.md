# SYS2 — System Requirements Analysis

> **Purpose:** Define what the system must do (functional requirements), how well it must
> do it (non-functional requirements) and what is explicitly out of scope. Features are
> described first; requirements are derived from them.
>
> **ASPICE equivalent:** SYS.2 (System Requirements Analysis).
>
> **Prerequisites:** The SYS1 domain model, operational scenarios and MOEs are complete.
> All terms from SYS1 §4.4 are used without redefinition.
>
> **Output used by:** SYS3 (NFRs drive the architecture drivers), SWE1 (derivation of the
> software requirements), SYS5 (verification against FR/NFR; MOEs from SYS1 §6 provide
> the acceptance criteria).

**Document control** (see APPROACH §7.2)

| Status | Version | Authors | Reviewed by | Agreed with | Date |
|---|---|---|---|---|---|
| Draft | 0.1 | `agent:copilot` | `<pending>` | `<pending>` | 2026-12-10 |

---

## 1. Feature Descriptions

> Features describe the capabilities of the system at a high level — the "what", not yet
> the "how". Each feature is described as a narrative to build a shared picture before
> requirements are formalized.

### SYF-TAB — Tabular data quality generators

Badgers provides generators that augment tabular datasets (tabular data with
optional class/target columns, supplied as a pandas DataFrame, numpy array, list or
Series) with the five core data quality deficit families:
outliers, missing values, noise, drift and imbalance. Each generator follows the
one-call API `generate(X, **params) -> Xt` (input container-agnostic, output `np.ndarray`),
is seeded via an explicit `random_generator`, and reports deficit labels (which rows were
modified, dropped or appended, per the family's convention). This is the committed core of
the next minor release: every tabular family must be present, statistically correct as
documented, and verified.

The noise family covers both feature noise and **label noise** (corruption of the
supervised target column, which lives inside `X` as a dedicated column position): the
label-noise generators implement the two canonical noisy-labels models — symmetric label
noise (one global flip rate) and class-conditional label noise (per-class flip rates) —
see [SHN-010](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn) and
FR-TAB-07/08 below. The flipped rows are reported through the noise family's label
convention; a full per-class transition matrix is deferred (SYS1 [Q9](../SYS1/SYS1-DOMAIN.md#9-open-questions)).

### SYF-CAUS — Causal (DGP-based) tabular generators

For tabular data, badgers additionally provides causal generators that work on a causal
graph supplied by the user as an explicit data-generating process (DGP): the defect is
injected into a parent node and propagates to its children — the attributes that depend
on it — along the graph's edges, instead of (or in addition to) perturbing observations
directly. The DGP contract and its backends live in `badgers.core.dgp`;
generators are backend-blind (backends are injected). Causal generators report
affected rows per their family convention. The feature covers the shipped causal
variants (outliers, drift, noise, imbalance, missingness).

### SYF-SEL — Unified selector contract

Every generator family that restricts where a deficit is applied accepts a selector:
the shared observation-side contract `X -> {variable: mask or score}` that decides
WHICH rows/cells receive a deficit (`True`/`1.0` = deficit applied). The selector
presets (Always, Bernoulli, ExactCount, TopQuantile, Class, Proportional) have the
same semantics across all families, and any callable with the same signature is
accepted. This unification ([SHN-002](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn)) is a Must: the tabular and causal features rely
on it, and it is the direction the codebase has already converged on (TODO.md items
1, 3, 4 done).

### SYF-GT — Uniform deficit-label reporting

Every generator provides labels telling what the deficit did to each row (modified /
dropped / appended), so pipeline evaluation does not depend on which family the user
picked ([SHN-003](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn)). Per the decision of 2026-12-10, each family keeps its own label
convention (in particular, whether labels refer to the input rows or the output rows),
but the convention is documented once, uniformly, for all families.
A generic labels accessor is a Should-level goal (uniform accessor); the
Must-level commitment is that every generator's labels exist and are documented.

### SYF-TS — Time series generators

Generators for time series data: outliers, missing values, noise, changepoints,
trends, seasonal patterns, transmission errors. Same API and seeded-reproducibility
contract as the tabular families. Priority: Should — shipped and supported, but not
the committed, fully-verified core of the next minor release.

### SYF-TXT — Text generators

Generators for text data (typo injection). Same API contract. Priority: Should.

### SYF-GRAPH — Graph generators

Generators for graphs (missing values on graph data, networkx-based). Same API
contract. Priority: Should.

### SYF-IMG — Image and geolocated generators

Generators for image and geolocated data. Same API contract. Priority: Could —
present in the package but least exercised; not part of the verified release scope.

---

### Overview: Feature Interactions

The features are layers of one pipeline: the selector contract (SYF-SEL) governs
where deficits land; the tabular (SYF-TAB) and causal (SYF-CAUS) features are the
deficit machinery on top of it; deficit labels (SYF-GT) report what happened; the
other modality features (SYF-TS/TXT/GRAPH/IMG) reuse the same contracts for their
data kind. Benchmarking consumes the library as an external consumer (outside the
SOI per SYS1 §2.2).

```plantuml
@startuml
skinparam defaultFontSize 10
skinparam arrowColor #555555
left to right direction

skinparam rectangle {
  BackgroundColor<<core>>   #D6EAF8
  BorderColor<<core>>       #2E86C1
  BackgroundColor<<ops>>    #D5F5E3
}

rectangle "SYF-SEL\nUnified selector contract" <<core>> as F_SEL
rectangle "SYF-TAB\nTabular generators" <<core>>  as F_TAB
rectangle "SYF-CAUS\nCausal DGP generators" <<core>>  as F_CAUS
rectangle "SYF-GT\nDeficit-label reporting" <<ops>>   as F_GT
rectangle "SYF-TS / TXT / GRAPH / IMG\nOther modalities" <<ops>> as F_MOD

F_SEL --> F_TAB : selects affected rows
F_SEL --> F_CAUS : selects upstream defect site
F_TAB --> F_GT : reports affected rows
F_CAUS --> F_GT : reports affected rows
F_SEL ..> F_MOD : same contract reused
F_MOD --> F_GT : per-family reporting

F_TAB -[hidden]right-> F_CAUS
F_CAUS -[hidden]right-> F_GT

legend right
  |= Color    |= Group                      |
  |<#D6EAF8>  | Core system (Must)          |
  |<#D5F5E3>  | Extended capabilities (Should/Could) |
  | ——>        | Data flow / control         |
  | ..>        | Contract reuse              |
endlegend

@enduml
```

---

## 2. Feature Register

### 2.1 Core System Capabilities

| ID | Feature | Fulfills (SHN) | Priority | Status |
|---|---|---|---|---|
| SYF-TAB | Tabular data quality generators (outliers, missingness, noise, drift, imbalance) | [SHN-001](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [SHN-002](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [SHN-004](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [SHN-007](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn) | Must | Planned |
| SYF-CAUS | Causal (DGP-based) tabular generators | [SHN-001](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [SHN-007](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn) | Must | Planned |
| SYF-SEL | Unified selector contract across families | [SHN-002](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn) | Must | Planned |
| SYF-GT | Uniform, documented deficit-label reporting | [SHN-003](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn) | Must | Planned |

### 2.2 Integration and Operations

| ID | Feature | Fulfills (SHN) | Priority | Status |
|---|---|---|---|---|
| SYF-TS | Time series generators | [SHN-001](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [MOE-FUNC-01](../SYS1/SYS1-DOMAIN.md#61-functional-adequacy-func) | Should | Planned |
| SYF-TXT | Text generators (typos) | [SHN-001](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [MOE-FUNC-01](../SYS1/SYS1-DOMAIN.md#61-functional-adequacy-func) | Should | Planned |
| SYF-GRAPH | Graph generators (missingness) | [SHN-001](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [MOE-FUNC-01](../SYS1/SYS1-DOMAIN.md#61-functional-adequacy-func) | Should | Planned |
| SYF-IMG | Image and geolocated generators | [SHN-001](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn) ([MOE-FUNC-01](../SYS1/SYS1-DOMAIN.md#6-measures-of-effectiveness-moe) deliberately excludes image/geolocated from its coverage target) | Could | Planned |

### 2.3 Facility and Infrastructure

No infrastructure features: the SOI is an offline library; packaging (PyPI), CI and
the benchmark framework are consumers/support around the SOI (SYS1 §2.2) and are
covered by the NFRs in §4, not by features.

---

## 3. Functional Requirements

> Requirements are derived from the features and directly traceable to them.
> Format: `FR-<SYF>-<NR>` — `<SYF>` is the code of the system feature without prefix
> (`SYF-TRK` → `FR-TRK-01`). Priority according to MoSCoW.

### 3.1 Tabular data quality generators (SYF-TAB)

| ID | Requirement | Source (SHN / MOE) | Priority | Verification criterion |
|---|---|---|---|---|
| FR-TAB-01 | The system **shall** provide working generators for each of the five tabular deficit families (outliers, missing values, noise, drift, imbalance), callable via `generate(X, **params) -> Xt`. | [SHN-001](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [MOE-FUNC-01](../SYS1/SYS1-DOMAIN.md#6-measures-of-effectiveness-moe) | Must | For each family, at least one generator is imported and produces a validly transformed DataFrame on a reference dataset. |
| FR-TAB-02 | The system **shall** require an explicit seeded `random_generator` on generator construction and produce identical output for identical input, parameters and seed. | [SHN-004](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [MOE-REPRO-01](../SYS1/SYS1-DOMAIN.md#6-measures-of-effectiveness-moe), [HAZ-EXP-02](../SYS1/SYS1-DOMAIN.md#12-hazards-haz) | Must | Calling `generate()` twice with the same seed yields bit-identical results; construction without `random_generator` raises `TypeError`. |
| FR-TAB-03 | The system **shall** apply each deficit with the statistical semantics documented in its docstring (e.g., MCAR value-blind, exact count exact, class restriction exact). | [SHN-007](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [MOE-QUAL-01](../SYS1/SYS1-DOMAIN.md#6-measures-of-effectiveness-moe), [HAZ-EXP-01](../SYS1/SYS1-DOMAIN.md#12-hazards-haz) | Must | For each generator, at least one test verifies a defining statistical property of its documented semantics. |
| FR-TAB-04 | The system **shall** reject inputs of the wrong modality or invalid parameters with a clear `TypeError`/`ValueError` and produce no partial output. | [SHN-007](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [HAZ-EXP-01](../SYS1/SYS1-DOMAIN.md#12-hazards-haz) | Must | Invalid calls raise before any transformation; no silent degraded output. |
| FR-TAB-05 | The system **should** compose generators (pipeline/decorator helpers) so multiple deficits can be applied sequentially with the same seeded contract. | [SHN-001](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn) | Should | A two-generator composition reproduces the concatenated result of the individual seeded runs. |
| FR-TAB-06 | The system **should** generate deficit-augmented data in time that scales at most linearly with the number of rows for typical tabular dataset sizes. | [SHN-008](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [MOE-PERF-01](../SYS1/SYS1-DOMAIN.md#6-measures-of-effectiveness-moe) | Should | Benchmark scaling run: doubling the row count roughly doubles generation time (no superlinear growth) on tabular generators. |
| FR-TAB-07 | The system **shall** provide a symmetric label-noise generator: given a target column position inside `X`, every target value is independently flipped with rate `flip_rate` to a uniformly chosen other class value; feature columns remain untouched. The row selection reuses the selector contract (default: `BernoulliSelector` over the target column; an explicit selector may restrict the candidate rows). | [SHN-010](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [MOE-FUNC-01](../SYS1/SYS1-DOMAIN.md#6-measures-of-effectiveness-moe), [MOE-FUNC-02](../SYS1/SYS1-DOMAIN.md#6-measures-of-effectiveness-moe) | Must | On a reference labeled dataset, a seeded run flips the target column of statistically the configured share of rows to other class values (never the same class), leaves every feature column unchanged, and respects `flip_rate` in [0, 1]; invalid parameters raise before transformation. |
| FR-TAB-08 | The system **shall** provide a class-conditional label-noise generator: given a target column position inside `X` and a mapping `flip_rates` of class value to flip rate, the target value of each row of class `c` is independently flipped with rate `flip_rates[c]` (classes without an entry are never flipped) to a uniformly chosen other class value; feature columns remain untouched. | [SHN-010](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [MOE-FUNC-01](../SYS1/SYS1-DOMAIN.md#6-measures-of-effectiveness-moe), [MOE-QUAL-01](../SYS1/SYS1-DOMAIN.md#6-measures-of-effectiveness-moe) | Must | On a reference labeled dataset, a seeded run flips per class exactly the configured rate of that class's rows to other class values; unlisted classes stay untouched; a flip rate outside [0, 1] or a class value absent from the target column raises before transformation. |

### 3.2 Causal (DGP-based) tabular generators (SYF-CAUS)

| ID | Requirement | Source (SHN / MOE) | Priority | Verification criterion |
|---|---|---|---|---|
| FR-CAUS-01 | The system **shall** provide causal generators that, given a user-supplied model of how data attributes depend on each other, corrupt a source attribute and recompute the attributes that depend on it, so the corruption consistently affects the whole dependency chain (not just the corrupted column). Causal variants exist for the shipped families (outliers, drift, noise, imbalance, missingness). | [SHN-001](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [SHN-007](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn) | Must | Each causal generator produces output in which downstream attributes of the corrupted source change while the corruption at the source itself matches the configured defect. |
| FR-CAUS-02 | The system **shall** keep generators backend-blind: a causal generator accepts an injected DGP backend and never imports one itself. | [SHN-006](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [MOE-MAINT-02](../SYS1/SYS1-DOMAIN.md#6-measures-of-effectiveness-moe) | Must | Import-hygiene check: importing `badgers.core.dgp` or a causal generator never pulls `pymc`, `pytensor` or `dowhy` into `sys.modules`. |
| FR-CAUS-03 | The system **should** document, per causal generator, whether deficit labels cover only selected rows or also passively recomputed descendants. | [SHN-003](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [MOE-INFO-01](../SYS1/SYS1-DOMAIN.md#6-measures-of-effectiveness-moe) | Should | Docstring states the label semantics; test demonstrates the documented boundary. |

### 3.3 Unified selector contract (SYF-SEL)

| ID | Requirement | Source (SHN / MOE) | Priority | Verification criterion |
|---|---|---|---|---|
| FR-SEL-01 | The system **shall** provide the selector contract `X -> {variable: mask or score}` including at least the presets Always, Bernoulli, ExactCount, TopQuantile, Class, ClassBernoulli and Proportional, with the same semantics in every family that accepts selectors. New selector presets may be added; the contract shall not restrict the set of selectable presets. | [SHN-002](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [MOE-FUNC-02](../SYS1/SYS1-DOMAIN.md#6-measures-of-effectiveness-moe) | Must | Each named preset applied to different families yields the documented selection (e.g., ExactCount selects exactly n rows in noise, drift, missingness); the seven presets are importable and tested. |
| FR-SEL-02 | The system **shall** accept any callable with the selector signature as a selector, and reject selector outputs that violate the contract (wrong shape, out-of-range scores) with a clear error. New selector presets implement the same signature and are usable wherever selectors are accepted. | [SHN-002](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [SHN-007](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn) | Must | Custom callable works across families; malformed selector output raises `ValueError`/`TypeError` before transformation. |
| FR-SEL-03 | The system **shall** determine the selected rows/cells from the original, unmodified input data before applying any deficit, so that selection never depends on evaluation order or on partially applied deficits. When a selector targets several variables, the selector reports per-variable selections; how the consuming generator combines them into its effect is the generator's responsibility, documented per family (selector presets differ along two independent axes — decision source: value-blind vs value-driven; decision granularity: row-uniform vs per-column — see SYS1 §4.4). | [SHN-002](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [SHN-007](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn) | Must | For a value-driven selector, the selected rows/cells are exactly those the selector picks on the original data, regardless of the generator's internal transformation order; test: induce a transformation that would change the selector's input and verify selection is unaffected. |
| FR-SEL-04 | The system **shall** preserve backward compatibility of the `selector=None` path where a generator documents it (None = all rows selected). | [SHN-005](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [MOE-MAINT-01](../SYS1/SYS1-DOMAIN.md#6-measures-of-effectiveness-moe) | Must | Generators documenting `selector=None` reproduce their whole-data behavior; test suite covers this path. |

### 3.4 Uniform, documented deficit-label reporting (SYF-GT)

| ID | Requirement | Source (SHN / MOE) | Priority | Verification criterion |
|---|---|---|---|---|
| FR-GT-01 | The system **shall** provide, for every generator of every committed family, labels telling what the last deficit did to each row — modified / dropped / appended / untouched — after every `generate()` call (per-family getter or recorded attribute). | [SHN-003](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [MOE-INFO-01](../SYS1/SYS1-DOMAIN.md#6-measures-of-effectiveness-moe) | Must | For each committed generator, the labels exist after `generate()`, classify every row as one of modified/dropped/appended/untouched, and are covered by a test. |
| FR-GT-02 | The system **shall** state, in each family's documentation and once in a shared reference table, which rows the labels refer to — the input rows or the output rows — since the two differ whenever rows are appended, dropped or copied. | [SHN-003](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [MOE-INFO-01](../SYS1/SYS1-DOMAIN.md#6-measures-of-effectiveness-moe) | Must | Each family's documentation names its label reference (input or output rows); one reference table lists all families; a review confirms no family is missing from the table. |
| FR-GT-03 | The system **should** expose one uniform labels accessor across all families so that consuming code does not depend on the family's getter name. | [SHN-003](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn) | Should | A uniform getter returns the family-consistent labels for generators of all families. |
| FR-GT-04 | The system **shall** keep labels self-sufficient: from the labels alone it must be possible to tell which input rows were dropped (imbalance) and which output rows are appended or copied rows (noise `n_copies > 1`, appended outliers). | [SHN-003](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [SHN-007](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn) | Must | Tests derive modified/dropped/appended rows solely from the labels for the applicable generators. |
| FR-GT-05 | The system **shall** raise a defined error (not return stale or empty labels) when the labels are requested before the first `generate()` call. | [SHN-003](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn) | Must | Calling the labels getter on a fresh generator raises `RuntimeError`. |

> Create one section 3.N per feature. "Source" names at least one SHN (SYS1 §5.1) or MOE
> (SYS1 §6) — TRR-05. The verification criterion states how fulfillment is demonstrated on
> the integrated system (basis for SYS5 §2).

---

## 4. Non-Functional Requirements

| Category | ID | Requirement | Target | Source (MOE / HAZ / SHN) | Verification |
|---|---|---|---|---|---|
| **Performance** | [NFR-PERF-01](#4-non-functional-requirements) | Generation of deficit-augmented data shall not regress against the stored benchmark baselines. | No regression beyond the threshold defined by the benchmark framework's compare step (`.benchmarks/baselines/`) | [MOE-PERF-01](../SYS1/SYS1-DOMAIN.md#6-measures-of-effectiveness-moe), [SHN-008](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn) | Test (benchmark run + compare) |
| **Performance** | [NFR-PERF-02](#4-non-functional-requirements) | Tabular generators shall scale without accidental quadratic behavior in the number of rows. | O(n) row scaling for typical generator paths | [MOE-PERF-01](../SYS1/SYS1-DOMAIN.md#6-measures-of-effectiveness-moe) | Analysis (benchmark scaling run) |
| **Reliability** | [NFR-REL-01](#4-non-functional-requirements) | A generator call shall either complete its documented transformation or raise a clear error; silent partial results are forbidden. | 100 % of invalid calls raise before transformation | [MOE-QUAL-01](../SYS1/SYS1-DOMAIN.md#6-measures-of-effectiveness-moe), [FR-TAB-04](#31-tabular-data-quality-generators-syf-tab), [HAZ-EXP-01](../SYS1/SYS1-DOMAIN.md#12-hazards-haz) | Test |
| **Reproducibility** | [NFR-REPRO-01](#4-non-functional-requirements) | Identical generator + parameters + seed shall produce bit-identical output, and results shall depend only on inputs, parameters and the seeded RNG. | 100 % identical for repeated same-seed runs across all generators | [MOE-REPRO-01](../SYS1/SYS1-DOMAIN.md#6-measures-of-effectiveness-moe), [SHN-004](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [HAZ-EXP-02](../SYS1/SYS1-DOMAIN.md#12-hazards-haz) | Test (repeat-run suite) |
| **Accuracy** | [NFR-ACC-01](#4-non-functional-requirements) | Each generator's deficit shall match its documented statistical semantics (defining properties verifiable). | 100 % of committed generators with a semantics-verifying test | [MOE-QUAL-01](../SYS1/SYS1-DOMAIN.md#6-measures-of-effectiveness-moe), [SHN-007](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [HAZ-EXP-01](../SYS1/SYS1-DOMAIN.md#12-hazards-haz) | Test / review |
| **Security** | [NFR-SEC-01](#4-non-functional-requirements) | The library shall perform no runtime network access and collect no telemetry. | Zero runtime network calls | [MOE-SEC-01](../SYS1/SYS1-DOMAIN.md#6-measures-of-effectiveness-moe), [SHN-009](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn) | Test (import/runtime hygiene) |
| **Security** | [NFR-SEC-02](#4-non-functional-requirements) | Datasets used in CI, benchmarks and examples shall be synthetic or public; no personal or confidential data in the repository. | Zero sensitive datasets in repo/CI | P8 (APPROACH §4), [SHN-009](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn) | Inspection |
| **Modularity** | [NFR-MOD-01](#4-non-functional-requirements) | The core (`badgers.core`) shall never import concrete generators; generators shall not import DGP backends; dependency direction is one-way. | All import-linter contracts pass; `tests/core/test_import_hygiene.py` green | [MOE-MAINT-02](../SYS1/SYS1-DOMAIN.md#6-measures-of-effectiveness-moe), [SHN-006](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [FR-CAUS-02](#32-causal-dgp-based-tabular-generators-syf-caus) | Test / static analysis |
| **Modularity** | [NFR-MOD-02](#4-non-functional-requirements) | A novel generator shall be implementable using only public core contracts (selectors, samplers, DGPs, decorators) without core changes. | New-generator PRs require no `badgers.core` modifications | [MOE-MAINT-02](../SYS1/SYS1-DOMAIN.md#6-measures-of-effectiveness-moe), [SHN-006](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn) | Review |
| **Interoperability** | [NFR-IOP-01](#4-non-functional-requirements) | The public `generate(X, **params)` API shall remain stable within a minor version under semantic versioning; breaking changes across minor versions are allowed (pre-1.0) but must be documented in the changelog. | Zero undocumented breaking changes between releases | [MOE-MAINT-01](../SYS1/SYS1-DOMAIN.md#6-measures-of-effectiveness-moe), [SHN-005](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn) | Changelog review per release |
| **Portability** | [NFR-PORT-01](#4-non-functional-requirements) | The library shall run on CPython 3.11 and later with identical seeded results within one version; newer Python versions are adopted once available. | Full test matrix green on all supported versions | CI constraints (PM §1), [SHN-004](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn) | Test (tox matrix) |

> Quantitative NFRs reference at least one MOE (TRR-06); NFRs that mitigate a hazard
> reference the HAZ (TRR-04). Mitigations: [NFR-REPRO-01](#4-non-functional-requirements) and [NFR-IOP-01](#4-non-functional-requirements) mitigate
> [HAZ-EXP-02](../SYS1/SYS1-DOMAIN.md#12-hazards-haz) (silent reproduction/baseline corruption); [NFR-ACC-01](#4-non-functional-requirements), [NFR-REL-01](#4-non-functional-requirements) and
> [NFR-SEC-01](#4-non-functional-requirements) mitigate [HAZ-EXP-01](../SYS1/SYS1-DOMAIN.md#12-hazards-haz) (documented semantics trusted by experiments).
>
> **Extend or shorten the NFR categories** according to the project. Possible further
> categories: time reference, infrastructure, physical security, reliability,
> maintainability, portability.

---

## 5. System Context

> Shows the SOI in relation to its external actors and systems. Use domain terms from
> SYS1. Every external system shown here must appear in the deployment environment
> constraints (SYS1 §5.3) or outside the SOI boundary (SYS1 §2.2).

```plantuml
@startuml
!include <C4/C4_Context>

LAYOUT_WITH_LEGEND()

title System Context — Badgers

Person(ds, "Data scientist / researcher", "Builds and evaluates data science pipelines; designs reproducible data quality experiments; wants controlled deficits on own data")
Person(dev, "Library developer / contributor", "Implements novel generators on the core contracts")

System_Boundary(soi, "Badgers") {
  System(gen, "Badgers library", "Generators augmenting data with quality deficits; core contracts (selector, sampler, DGP); deficit-label reporting")
}

System_Ext(data, "User's dataset", "Tabular / time series / text / graph / image / geolocated data owned by the user")
System_Ext(pipeline, "User's analysis pipeline", "Model or processing under evaluation; consumes generated data")
System_Ext(pypi, "PyPI", "Package distribution (development-time, not runtime)")
System_Ext(bench, "Benchmark framework", "In-repo consumer (`benchmarks/`); never a library dependency")
System_Ext(ci, "CI infrastructure", "GitHub Actions: tox matrix, flake8, lint-imports")

Rel(ds, gen, "Calls generate(X, **params) with seeded RNG; runs controlled, citable experiments")
Rel(dev, gen, "Extends via core contracts (no core changes)")
Rel(data, gen, "Input X (in-process, no copy leaves the machine)")
Rel(gen, pipeline, "Returns Xt with per-family deficit labels")
Rel(pypi, ci, "Distributes releases built by CI")
Rel(bench, gen, "Invokes generators for performance baselines")

@enduml
```

---

## 6. User Role Permissions

> The user roles are defined in SYS1 §5.1 — do not redefine them here. Specify only the
> permissions of each role for v1.

| Role (SYS1 §5.1) | Permissions (v1) | Source (SHN / NFR) |
|---|---|---|
| Data scientist / researcher | May call any public generator on own data with any selector/parameters; receives transformed data and deficit labels; may rely on documented semantics and seeded reproducibility for experiments and publications; no write access to the library's internals. | [SHN-001](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [SHN-002](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [SHN-003](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [SHN-004](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [SHN-007](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn) |
| Library developer | May extend `badgers.generators` using public core contracts only; must not modify `badgers.core` to make a generator work; must respect import contracts. | [SHN-006](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [NFR-MOD-01](#4-non-functional-requirements), [NFR-MOD-02](#4-non-functional-requirements) |
| Maintainer | May modify any part of the library, decide releases, update baselines; breaking API changes require changelog documentation. | [SHN-005](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [NFR-IOP-01](#4-non-functional-requirements) |
| Open-source user (external) | Uses the published PyPI package as data scientist; may open issues/PRs; no direct write access. | [SHN-001](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn), [NFR-IOP-01](#4-non-functional-requirements) |

---

## 7. Use Cases

```plantuml
@startuml
left to right direction
skinparam shadowing false
skinparam packageStyle rectangle

actor "Data scientist / researcher" as DS
actor "Library developer" as DEV
actor "Maintainer" as MAI

rectangle "Badgers" as SOI {

  rectangle "Generation" {
    (Generate a deficit on own data) as UC1
    (Restrict deficit via selector) as UC2
    (Chain generators in a pipeline) as UC3
  }

  rectangle "Evaluation" {
    (Report affected rows) as UC4
    (Reproduce a previous run by seed) as UC5
  }

  rectangle "Extension & maintenance" {
    (Implement a novel generator) as UC6
    (Benchmark generator performance) as UC7
  }
}

DS --> UC1
DS --> UC2
DS --> UC4
DS --> UC5
DEV --> UC6
MAI --> UC7
MAI --> UC5

UC1 ..> UC2 : includes
UC1 ..> UC4 : includes
UC6 ..> UC2 : requires
UC7 ..> UC1 : requires

legend right
  |= Symbol |= Meaning |
  | Actor | Human participant |
  | (Oval) | Use case |
  | ——> | Initiates |
  | ..> | Include / extend |
endlegend
@enduml
```

### 7.1 Use Case Descriptions

#### [UC-01](#71-use-case-descriptions) — Generate a deficit-augmented dataset

| | |
|---|---|
| **Actors** | Data scientist / researcher |
| **Functional requirements used** | [FR-TAB-01](#31-tabular-data-quality-generators-syf-tab), [FR-TAB-02](#31-tabular-data-quality-generators-syf-tab), [FR-TAB-03](#31-tabular-data-quality-generators-syf-tab), [FR-TAB-04](#31-tabular-data-quality-generators-syf-tab), [FR-CAUS-01](#32-causal-dgp-based-tabular-generators-syf-caus) |
| **Operational scenario (SYS1 §5.2)** | Scenario 1 (robustness analysis under noise and missing values) |
| **Preconditions** | User holds a dataset in a supported modality; a seeded `random_generator` is available. |
| **Trigger** | User constructs a generator for a deficit family and calls `generate(X, **params)`. |
| **Postconditions** | `Xt` reflects the documented deficit semantics; input `X` is not silently corrupted; the affected-rows report ([UC-04](#71-use-case-descriptions)) is available. |

**Main flow:**
1. User imports a generator for the desired family and modality.
2. User constructs it with an explicit seeded `random_generator`.
3. User calls `generate(X, **params)` with the deficit configuration.
4. The system computes the selection (selector or whole-data default), applies the deficit per its documented statistical semantics, and returns `Xt`.

**Alternative flows:**
- *Invalid input:* wrong modality or parameters raise `TypeError`/`ValueError` before transformation ([FR-TAB-04](#31-tabular-data-quality-generators-syf-tab)).
- *Repetition:* the same call with the same seed yields a bit-identical `Xt` ([FR-TAB-02](#31-tabular-data-quality-generators-syf-tab)).

---

#### [UC-02](#71-use-case-descriptions) — Restrict a deficit to a data-driven subset

| | |
|---|---|
| **Actors** | Data scientist / researcher |
| **Functional requirements used** | [FR-SEL-01](#33-unified-selector-contract-syf-sel), [FR-SEL-02](#33-unified-selector-contract-syf-sel), [FR-SEL-03](#33-unified-selector-contract-syf-sel), [FR-SEL-04](#33-unified-selector-contract-syf-sel) |
| **Operational scenario (SYS1 §5.2)** | Scenario 2 (controlled drift restricted to one class) |
| **Preconditions** | Generator family supports selectors; dataset carries the values the selector needs (e.g., class column). |
| **Trigger** | User passes a selector preset or custom callable to `generate()`. |
| **Postconditions** | Only selected rows carry the deficit; unselected rows are unchanged (bit-identical); selection semantics identical across families. |

**Main flow:**
1. User chooses a selector preset (e.g., `ClassSelector` for one class).
2. User passes it to `generate(X, selector, **params)`.
3. The system computes masks on the un-mutated input, OR-combines across variables, and applies the deficit only to selected rows.

**Alternative flows:**
- *Malformed selector output:* contract violation raises a clear error before transformation ([FR-SEL-02](#33-unified-selector-contract-syf-sel)).
- *`selector=None` on a generator that documents it:* whole-data behavior, backward compatible ([FR-SEL-04](#33-unified-selector-contract-syf-sel)).

---

#### [UC-03](#71-use-case-descriptions) — Evaluate pipeline robustness using deficit labels

| | |
|---|---|
| **Actors** | Data scientist / researcher |
| **Functional requirements used** | [FR-GT-01](#34-uniform-documented-deficit-label-reporting-syf-gt), [FR-GT-02](#34-uniform-documented-deficit-label-reporting-syf-gt), [FR-GT-04](#34-uniform-documented-deficit-label-reporting-syf-gt), [FR-GT-05](#34-uniform-documented-deficit-label-reporting-syf-gt) |
| **Operational scenario (SYS1 §5.2)** | Scenario 1 (robustness analysis) |
| **Preconditions** | A `generate()` call has been made ([FR-GT-05](#34-uniform-documented-deficit-label-reporting-syf-gt)); the family's label reference (input or output rows) is documented ([FR-GT-02](#34-uniform-documented-deficit-label-reporting-syf-gt)). |
| **Trigger** | User requests the deficit labels after generation. |
| **Postconditions** | Labels tell the user what the deficit did to each row (modified/dropped/appended); dropped/appended rows are recoverable from labels alone ([FR-GT-04](#34-uniform-documented-deficit-label-reporting-syf-gt)). |

**Main flow:**
1. After `generate()`, the user requests the per-family affected-rows report.
2. The system returns labels aligned per the family's documented semantics.
3. The user computes the pipeline metric on affected vs. unaffected subsets.

**Alternative flows:**
- *Report requested before any generation:* defined `RuntimeError` ([FR-GT-05](#34-uniform-documented-deficit-label-reporting-syf-gt)).

---

#### [UC-04](#71-use-case-descriptions) — Reproduce a previous experiment

| | |
|---|---|
| **Actors** | Data scientist / researcher, Maintainer |
| **Functional requirements used** | [FR-TAB-02](#31-tabular-data-quality-generators-syf-tab), [NFR-REPRO-01](#4-non-functional-requirements) |
| **Operational scenario (SYS1 §5.2)** | Scenario 2 (published experiment reproduced by a colleague) |
| **Preconditions** | Original seed, parameters and library version are known. |
| **Trigger** | User re-runs the same generator configuration with the same seed. |
| **Postconditions** | Output is bit-identical to the original run within the same library version. |

**Main flow:**
1. User reconstructs the generator with the documented seed.
2. User repeats `generate()` with identical parameters.
3. Results are bit-identical; the experiment is confirmed reproducible.

**Alternative flows:**
- *Library version differs:* pre-1.0 semver applies — behavior may change across minor versions; the changelog documents breaking changes ([NFR-IOP-01](#4-non-functional-requirements)).

---

#### [UC-05](#71-use-case-descriptions) — Implement a novel generator

| | |
|---|---|
| **Actors** | Library developer |
| **Functional requirements used** | [FR-CAUS-02](#32-causal-dgp-based-tabular-generators-syf-caus), [NFR-MOD-01](#4-non-functional-requirements), [NFR-MOD-02](#4-non-functional-requirements) |
| **Operational scenario (SYS1 §5.2)** | Scenario 3 (contributor adds a generator composing core contracts) |
| **Preconditions** | Core contracts (selectors, samplers, DGPs, decorators) are public and documented. |
| **Trigger** | Contributor implements a new generator in `badgers.generators.*`. |
| **Postconditions** | The new generator passes the import contracts without any `badgers.core` change; PR checklist (tox, flake8, lint-imports) is green. |

**Main flow:**
1. Developer composes the generator from core contracts, following the documented structure.
2. Developer adds tests with TC IDs per the process rules.
3. CI verifies import contracts and the full test matrix.

**Alternative flows:**
- *Core change seems needed:* the PR records it; maintainers decide whether the core contracts must be extended (no silent core bypass, [NFR-MOD-02](#4-non-functional-requirements)).

---

#### [UC-06](#71-use-case-descriptions) — Benchmark generator performance

| | |
|---|---|
| **Actors** | Maintainer |
| **Functional requirements used** | [FR-TAB-06](#31-tabular-data-quality-generators-syf-tab), [NFR-PERF-01](#4-non-functional-requirements), [NFR-PERF-02](#4-non-functional-requirements) |
| **Operational scenario (SYS1 §5.2)** | Scenario 3 (benchmarking across releases) |
| **Preconditions** | Benchmark baselines exist in `.benchmarks/baselines/`. |
| **Trigger** | Release candidate or performance-relevant change. |
| **Postconditions** | Regressions vs. baseline are flagged before release; new results may update the baseline with a documented decision. |

**Main flow:**
1. Maintainer runs `python -m benchmarks run --iterations <n>`.
2. The framework compares against stored baselines.
3. Regressions beyond the threshold block the release candidate.

**Alternative flows:**
- *No baseline for a new generator:* one is recorded and becomes the future reference.

---

## 8. Operating Mode Requirements

> The operating modes are described in SYS1 §2.3 — do not redefine them here. Specify how
> the system enters and leaves each mode and which requirements apply in it. Add degraded
> operation if SYS1 does not list it.

| Mode (SYS1 §2.3) | Entry / exit condition | Requirements in this mode |
|---|---|---|
| Normal generation | Entered when the user calls a generator's `generate()`; exits on return. | [FR-TAB-01](#31-tabular-data-quality-generators-syf-tab)…04, [FR-SEL-01](#33-unified-selector-contract-syf-sel)…04, [FR-GT-01](#34-uniform-documented-deficit-label-reporting-syf-gt), [FR-GT-05](#34-uniform-documented-deficit-label-reporting-syf-gt), [NFR-REPRO-01](#4-non-functional-requirements), [NFR-REL-01](#4-non-functional-requirements) |
| Composed generation | Entered when generators are chained (pipeline/decorator helpers); exits when the chain completes. | [FR-TAB-05](#31-tabular-data-quality-generators-syf-tab), [NFR-REPRO-01](#4-non-functional-requirements), [NFR-REL-01](#4-non-functional-requirements); labels of intermediate steps are per-family ([FR-GT-02](#34-uniform-documented-deficit-label-reporting-syf-gt)) |
| Development of new generators | Entered when a contributor works on `badgers.generators.*`; continuous. | [FR-CAUS-02](#32-causal-dgp-based-tabular-generators-syf-caus), [NFR-MOD-01](#4-non-functional-requirements), [NFR-MOD-02](#4-non-functional-requirements), [NFR-PORT-01](#4-non-functional-requirements) |
| Benchmarking | Entered when the benchmark framework invokes generators; exits on framework completion. | [FR-TAB-06](#31-tabular-data-quality-generators-syf-tab), [NFR-PERF-01](#4-non-functional-requirements), [NFR-PERF-02](#4-non-functional-requirements) |
| Degraded operation | Not applicable: the system has no runtime service mode. Failures surface as raised errors ([NFR-REL-01](#4-non-functional-requirements)); no silent degradation exists by design. | — |

---

## 9. System Scope

> Scope revision 2026-12-22 (v0.2.0 iteration, decision by siebert): the four v0.2.0 work
> items move IN scope; the previous blanket deferral of missingness unification is lifted
> for item (2) of §9.2 (missingness-as-selectors, SYS1 [Q6](../SYS1/SYS1-DOMAIN.md#9-open-questions)).

### 9.1 In Scope (v0.2.0 = next minor from v0.1.1)

- SYF-TAB — the five tabular deficit families as committed, verified scope, including the label-noise generators of the noise family (FR-TAB-07, FR-TAB-08) (Must)
- SYF-CAUS — the shipped causal/DGP-based tabular variants (Must)
- SYF-SEL — the unified selector contract across families (Must)
- SYF-GT — uniform, documented deficit-label reporting; each family states whether its labels refer to input or output rows (Must); the uniform accessor as a Should goal
- SYF-TS, SYF-TXT, SYF-GRAPH — the shipped time series, text and graph generators, kept working under the same API contract (Should)
- **NEW — DGP protocol slimming:** the causal backend contract is reduced to the whole-graph verbs `fit` / `sample` / `intervene` ([ADR-008](../SYS3/ADR/ADR-008_whole_graph_dgp_protocol.md)); per-node verbs leave the public protocol (pre-1.0 breaking change, changelog-documented) (Must)
- **NEW — dowhy-gcm backend** (`GcmDGP`) behind the same DGP contract, optional `dowhy` extra, lazy imports (Must; shipped). A previously planned third backend on pgmpy was **dropped** 2026-12-22: benchmark evidence (`benchmarks/generators/tabular_data/_causal_backends.py`) shows pgmpy's per-row do-loop ~555× the algebra with no vectorized path; gcm's single-call `interventional_samples` pattern (and PyMC's vectorized posterior draws) cover the need.
- **NEW — missingness-as-selectors:** MCAR/MAR/MNAR become selector configurations of a unified missingness generator (SYS1 [Q6](../SYS1/SYS1-DOMAIN.md#9-open-questions)); the dummy variants are deprecated or removed (decision in SWE1) (Must)
- **NEW — `*Classes` variant decision** (SYS1 [Q3](../SYS1/SYS1-DOMAIN.md#9-open-questions)): **closed 2026-12-22 — KEEP**: the per-class variants remain separate classes (`GaussianNoiseClassesGenerator`, `RandomShiftClassesGenerator`) with the naming convention `Classes` inserted before `Generator`; revisit when a third per-class variant appears or the deferred selector-layer parameter expressibility work happens (outcome recorded and implemented: no code change) (Must)
- NFRs §4 in full (reproducibility, semantics accuracy, offline operation, import contracts, changelog-documented API changes)

### 9.2 Out of Scope (v0.2.0) — Deferred

- **Drift/imbalance variant unification** (merging Random*/Fixed* drift, base/*Classes imbalance) — stays deferred (decision 2026-12-10) except for the `*Classes` keep/merge decision above; tracked in TODO.md items 4, 5
- **Re-introduction of `CausalEdgePerturbationGenerator`** (relationship-level defects) — backlog item (SYS1 [Q5](../SYS1/SYS1-DOMAIN.md#9-open-questions)); underlying DGP edit is shipped and tested, no release commitment
- **Per-class parameter expressibility in the selector contract** (e.g., per-class noise std) — beyond the keep/merge decision above, per-class *parameters* (not per-class selection) stay out of v0.2.0 (SYS1 [Q3](../SYS1/SYS1-DOMAIN.md#9-open-questions), partially resolved); not part of v0.2.0
- **v1.0 API stabilization** — badgers stays pre-1.0 semver for v0.2; a 1.0 cut with hardened API promises is a later decision
- **OPT-RESEARCH literature/market analysis** — tailoring: not selected
- **Full per-class transition-matrix label-noise generator** (asymmetric confusion, configurable destination distribution) — deferred to keep the v1 parameter space small (SYS1 [Q9](../SYS1/SYS1-DOMAIN.md#9-open-questions)); the two shipped generators cover symmetric and class-conditional flips with uniform destination
- **KNW model register, OPS operations, SYS4 integration, SWE5 component-integration documents** — tailoring: options not selected

---

## 10. Assumptions

- The source of truth for current behavior is the repository (code, docstrings, tests, TODO.md, changelog); the process documents what exists, they do not invent a target system (SYS1 assumption).
- Semantic versioning applies; current version is 0.1.1 (pyproject.toml); the next committed minor release is treated as "v1 scope" in this document and corresponds to the next 0.x minor bump.
- Pre-1.0 semver: breaking changes across minor versions are acceptable if documented in the changelog (basis for [NFR-IOP-01](#4-non-functional-requirements); confirmed by user 2026-12-10).
- The suite of existing tests, benchmarks and import contracts remains the verification infrastructure; no new test framework is introduced.
- Users are responsible for their own data handling; the library performs no I/O beyond in-memory transformation (P8, [SHN-009](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn)).
- The GitHub repository and issue tracker (Fraunhofer-IESE/badgers) are the stakeholder communication channel; TODO.md is the working backlog feeding feature derivation.
- Label noise semantics (decision 2026-12-18): the target column is designated by an integer column position inside `X` (the library's X-only convention); the flip destination is uniformly chosen among the other class values; flipped rows are reported through the noise family's label reporting (`get_noise_labels`); the class-conditional generator realizes per-class rates via the new core preset `ClassBernoulliSelector` (SYS1 [Q10](../SYS1/SYS1-DOMAIN.md#9-open-questions), resolved 2026-12-18); causal label-noise variants are deferred.

---

## 11. Requirements Analysis

> Analyze the specified requirements (ASPICE SYS.2.BP3, BP4): correctness, mutual
> dependencies, technical feasibility, effects on the project estimates (PM §4) and the
> impact on the elements of the system context (§5). Open issues become questions
> (SYS1 §9) or risks (PM §6).

### 11.1 Correctness, Dependencies and Feasibility

| Area | Aspect | Finding | Consequence |
|---|---|---|---|
| Tabular core requirements (see §3.1, §3.3) | Feasibility | High: the library already implements and tests these behaviors (selector unification done for noise/imbalance/drift per TODO.md; explicit RNG required per R13; whole-data `selector=None` paths exist). | No prototype needed; verification via existing + extended test suite. |
| Causal generator requirements (see §3.2) | Feasibility | High: causal generators and the backend-blind DGP contract are shipped and enforced (`tests/core/test_import_hygiene.py`). | Verify, don't build. |
| Deficit-label requirements (see §3.4) | Feasibility | Partial: label reporting exists per family but is inconsistent (outlier labels refer to output rows, imbalance labels to input rows, drift/noise direct generators report nothing — TODO.md item 6). §3.4 FRs 01/02 require closing those gaps; the uniform accessor (§3.4 FR 03) requires the label convention to be implemented. | Work item for SWE3; the input-/output-row reference must be fixed per family in SWE1 before implementation. Risk RSK in PM §6. |
| Deficit-label recoverability requirement (see §3.4) | Correctness | "Recoverable from labels alone" is verifiable but the current noise `n_copies`/imbalance semantics differ per family; needs explicit specification per family in SWE1. | Specification gap recorded (SYS1 [Q2](../SYS1/SYS1-DOMAIN.md#9-open-questions)/[Q4](../SYS1/SYS1-DOMAIN.md#9-open-questions) remain open until SWE1). |
| Selection invariant requirement (see §3.3) | Feasibility | Compute-all-masks-first invariant is already implemented in the unified consumers (noise, drift, imbalance) per TODO.md; missingness/outliers partially. | Remaining consumers align in SWE3; test per family. |
| NFR-PERF-01 | Correctness | Target "no regression beyond the framework's threshold" is relative, not absolute; the benchmark framework's compare step defines it. | Confirmed workable; absolute targets deferred until baselines exist for all families (SYS1 §10.3 gap). |
| NFR-IOP-01 | Feasibility | Confirmed: pre-1.0 semver policy decided by user 2026-12-10. | Add changelog-discipline check to release process (QA §1). |
| Vectorization and baselines (NFR-PERF-02, see §3.1) | Dependency | Vectorization depends on [NFR-PERF-01](#4-non-functional-requirements)/02 baselines covering the relevant generators. | Benchmark coverage extension is part of SYS5 validation ([MOE-PERF-01](../SYS1/SYS1-DOMAIN.md#6-measures-of-effectiveness-moe)). |

### 11.2 Impact on the System Context

| Context element (§5) | Affected requirements | Impact | Agreed with |
|---|---|---|---|
| User's dataset (all modalities) | [FR-TAB-01](#31-tabular-data-quality-generators-syf-tab), [FR-SEL-01](#33-unified-selector-contract-syf-sel), [FR-GT-01](#34-uniform-documented-deficit-label-reporting-syf-gt) | No interface change: in-process call, data never leaves the machine. | Data scientists / researchers ([SH-001](../SYS1/SYS1-DOMAIN.md#3-stakeholders-sh), [SH-002](../SYS1/SYS1-DOMAIN.md#3-stakeholders-sh)) — release notes only |
| User's analysis pipeline | [FR-GT-01](#34-uniform-documented-deficit-label-reporting-syf-gt)…05, [NFR-IOP-01](#4-non-functional-requirements) | Deficit-label getters remain the evaluation interface; uniform accessor ([FR-GT-03](#34-uniform-documented-deficit-label-reporting-syf-gt)) will be additive, non-breaking. | Data scientists / researchers ([SH-001](../SYS1/SYS1-DOMAIN.md#3-stakeholders-sh), [SH-002](../SYS1/SYS1-DOMAIN.md#3-stakeholders-sh)) |
| Benchmark framework | [NFR-PERF-01](#4-non-functional-requirements), [FR-TAB-06](#31-tabular-data-quality-generators-syf-tab) | Baselines must be extended to cover committed families; framework stays a consumer (no library dependency). | Maintainers ([SH-005](../SYS1/SYS1-DOMAIN.md#3-stakeholders-sh)) |
| CI infrastructure | [NFR-MOD-01](#4-non-functional-requirements), [NFR-PORT-01](#4-non-functional-requirements) | No new jobs required; existing tox/flake8/lint-imports gates suffice. | Maintainers ([SH-005](../SYS1/SYS1-DOMAIN.md#3-stakeholders-sh)) |
| PyPI | [NFR-IOP-01](#4-non-functional-requirements) | Release process unchanged; changelog discipline is the only new obligation. | Maintainers ([SH-005](../SYS1/SYS1-DOMAIN.md#3-stakeholders-sh)) |
