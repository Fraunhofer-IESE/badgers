# SWE1 — Software Requirements Analysis

> **Purpose:** Derives complete, consistent and verifiable software requirements from the
> system requirements (SYS2) and the system architecture (SYS3). Specifies what the
> software must do — functionally and non-functionally — before the software
> architecture (SWE2) is designed.
>
> **ASPICE equivalent:** SWE.1 (Software Requirements Analysis).
>
> **Prerequisites:** The system requirements (SYS2 §3–§4) and the system architecture
> with its software-allocated system elements (SYS3 §5, §11.1) define which system
> functions are realized in software. The domain model (SYS1 §4) and the domain
> vocabulary (SYS1 §4.4) are used without redefinition.
>
> **Output used by:** SWE2 (software requirements drive the software architecture), SWE3
> (detailed design per component), KNW (software requirements define the required
> algorithms and models), SWE6 (software requirements with their verification criteria
> are the verification basis).

**Document control** (see APPROACH §7.2)

| Status | Version | Authors | Reviewed by | Agreed with | Date |
|---|---|---|---|---|---|
| Agreed | 0.1 | agent:copilot | siebert | siebert | 2026-12-16 |

---

## 1. Software Features

> Software features describe the capabilities of the software — derived from the system
> features (SYS2 §1) but broken down to software level. Each feature is described as a
> narrative to build a shared picture before requirements are formalized.

---

### SWF-TAB — One-call tabular deficit generators

Five tabular deficit families (outliers, missing values, noise, drift, imbalance)
expose the uniform one-call contract `generate(X, **params) -> Xt` (input
container-agnostic — pandas DataFrame/Series, numpy array, list — output `np.ndarray`).
The feature covers the user-visible call path end to end: input
validation and type conversion, seeded randomization via the injected
`random_generator`, family-specific statistical semantics, and fail-fast error
behavior. The challenge is keeping the semantics of each family statistically
correct and documented while the families share only the contract, not the value
synthesis.

The noise family additionally provides **label-noise generators** (derived from
[SHN-010](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn) via
[FR-TAB-07](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab)…08): they corrupt the supervised target column
(identified by an integer column position inside `X`) instead of the features, under the
same one-call, seeded and label-reporting contract. See SWR-TAB-07/08.

**Derived from:** SYS2 [SYF-TAB](../SYS2/SYS2-REQUIREMENTS.md#1-feature-descriptions), [FR-TAB-01](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab)…08, [NFR-REL-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements), [NFR-ACC-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)

---

### SWF-CAUS — Causal (DGP-based) generators

Causal variants of the tabular families work on a causal graph that the user supplies
as a data-generating process (DGP): a corrupted value is injected into a given node
and the deficit propagates through the graph along the parent→child edges. The software
implements the backend-blind whole-graph DGP contract
(`fit` / `sample` / `intervene`, per ADR-008) with generic Pearl-style surgery
(pinning corrupted values, recomputing descendant nodes via `intervene`); concrete
backends are injected and never imported by the generators.

**Derived from:** SYS2 [SYF-CAUS](../SYS2/SYS2-REQUIREMENTS.md#1-feature-descriptions), [FR-CAUS-01](../SYS2/SYS2-REQUIREMENTS.md#32-causal-dgp-based-tabular-generators-syf-caus)…03, [NFR-MOD-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)

---

### SWF-SEL — Unified selector contract

A shared observation-side contract `X -> {variable: mask or score}` decides which
rows/cells receive a deficit, with six presets (Always, Bernoulli, ExactCount,
TopQuantile, Class, Proportional) that behave identically across all families, plus
acceptance of arbitrary callables with the same signature. Selection is computed on
the original, unmodified input so it never depends on transformation order. The
presets differ along two independent axes — decision source (value-blind vs
value-driven) and decision granularity (row-uniform vs per-column) — and their
combination semantics are documented per family.

**Derived from:** SYS2 [SYF-SEL](../SYS2/SYS2-REQUIREMENTS.md#1-feature-descriptions), [FR-SEL-01](../SYS2/SYS2-REQUIREMENTS.md#33-unified-selector-contract-syf-sel)…04

---

### SWF-GT — Deficit-label reporting

Every generator records labels describing what the last deficit did to each row
(modified / dropped / appended / untouched), exposed through per-family getters
with family-specific row-reference semantics documented in one shared reference
table. Labels are self-sufficient (dropped/appended/copied rows derivable from
labels alone) and raise a defined error before the first `generate()` call. A
uniform accessor is a Should-level, additive extension.

**Derived from:** SYS2 [SYF-GT](../SYS2/SYS2-REQUIREMENTS.md#1-feature-descriptions), [FR-GT-01](../SYS2/SYS2-REQUIREMENTS.md#34-uniform-documented-deficit-label-reporting-syf-gt)…05

---

### Overview: Software Feature Interactions

```plantuml
@startuml
skinparam defaultFontSize 10
skinparam arrowColor #555555
left to right direction

skinparam rectangle {
  BackgroundColor<<core>>   #D6EAF8
  BorderColor<<core>>       #2E86C1
}

rectangle "SWF-SEL\nUnified selector contract" <<core>> as F_SEL
rectangle "SWF-TAB\nTabular generators" <<core>>   as F_TAB
rectangle "SWF-CAUS\nCausal DGP generators" <<core>> as F_CAUS
rectangle "SWF-GT\nDeficit-label reporting" <<core>> as F_GT

F_SEL --> F_TAB : selects affected rows/cells
F_SEL --> F_CAUS : selects upstream defect site
F_TAB --> F_GT : records per-row labels
F_CAUS --> F_GT : records affected rows

F_TAB -[hidden]right-> F_CAUS
F_CAUS -[hidden]right-> F_GT

legend right
  |= Color    |= Group                    |
  |<#D6EAF8>  | Core software (Must)      |
  | ——>        | Data flow / control       |
endlegend

@enduml
```

---

## 2. Software Feature Register

| ID | Software feature | Refines (SYF) | Priority | Status |
|---|---|---|---|---|
| [SWF-TAB](#1-software-features) | One-call tabular deficit generators | [SYF-TAB](../SYS2/SYS2-REQUIREMENTS.md#1-feature-descriptions) | Must | Planned |
| [SWF-CAUS](#1-software-features) | Causal (DGP-based) generators | [SYF-CAUS](../SYS2/SYS2-REQUIREMENTS.md#1-feature-descriptions) | Must | Planned |
| [SWF-SEL](#1-software-features) | Unified selector contract | [SYF-SEL](../SYS2/SYS2-REQUIREMENTS.md#1-feature-descriptions) | Must | Planned |
| [SWF-GT](#1-software-features) | Deficit-label reporting | [SYF-GT](../SYS2/SYS2-REQUIREMENTS.md#1-feature-descriptions) | Must | Planned |

> The other modality features of SYS2 §1 ([SYF-TS](../SYS2/SYS2-REQUIREMENTS.md#1-feature-descriptions),
> [SYF-TXT](../SYS2/SYS2-REQUIREMENTS.md#1-feature-descriptions),
> [SYF-GRAPH](../SYS2/SYS2-REQUIREMENTS.md#1-feature-descriptions),
> [SYF-IMG](../SYS2/SYS2-REQUIREMENTS.md#1-feature-descriptions)) have no functional requirements
> in SYS2 §3; they reuse the contracts of SWF-TAB / SWF-SEL / SWF-GT at their defined
> priority (Should/Could) and are therefore not decomposed into separate features here.
> SYS2 defines no FRs for the benchmark framework (a consumer outside the SOI); its
> software-level requirements are limited to the NFRs in §5.

> Every SWF refines at least one system feature (TRR-13).

---

## 3. Functional Software Requirements

> Software requirements are derived from the system requirements (SYS2). Each requirement
> references its source and has a verification criterion that SWE6 uses as its pass
> criterion. Format: `SWR-<SWF>-<NR>` — `<SWF>` is the code of the software feature
> without prefix (`SWF-TAB` → `SWR-TAB-01`).

### 3.1 One-call tabular deficit generators (SWF-TAB)

| ID | Requirement | Derived from (FR / NFR) | Priority | Verification criterion |
|---|---|---|---|---|
| SWR-TAB-01 | The software **shall** provide working generators for each of the five tabular deficit families (outliers, missing values, noise, drift, imbalance), callable via `generate(X, **params) -> Xt`. | [FR-TAB-01](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab) | Must | For each family, at least one generator is imported and produces a validly transformed DataFrame on a reference dataset. |
| SWR-TAB-02 | The software **shall** require an explicit seeded `random_generator` on generator construction, draw all randomness exclusively from that generator, and produce identical output for identical input, parameters and seed. | [FR-TAB-02](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab), [NFR-REPRO-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) | Must | Calling `generate()` twice with the same seed yields bit-identical results; construction without `random_generator` raises `TypeError`; no hidden global RNG state. |
| SWR-TAB-03 | The software **shall** apply each deficit with the statistical semantics documented in its docstring (e.g., MCAR value-blind, exact count exact, class restriction exact). | [FR-TAB-03](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab), [NFR-ACC-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) | Must | For each generator, at least one test verifies a defining statistical property of its documented semantics. |
| SWR-TAB-04 | The software **shall** reject inputs of the wrong modality or invalid parameters with a clear `TypeError`/`ValueError` before any transformation, and produce no partial output. | [FR-TAB-04](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab), [NFR-REL-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) | Must | Invalid calls raise before any transformation; no silent degraded output. |
| SWR-TAB-05 | The software **should** compose generators (pipeline/decorator helpers) so multiple deficits can be applied sequentially under the same seeded contract. | [FR-TAB-05](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab) | Should | A two-generator composition reproduces the concatenated result of the individual seeded runs. |
| SWR-TAB-06 | The software **should** generate deficit-augmented data with a runtime that scales at most linearly in the number of rows for typical tabular dataset sizes. | [FR-TAB-06](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab), [NFR-PERF-02](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) | Should | Benchmark scaling run: doubling the row count roughly doubles generation time (no superlinear growth) on tabular generators. |
| SWR-TAB-07 | The software **shall** provide `SymmetricLabelNoiseGenerator`: `generate(X, target_column=..., flip_rate=...)` flips every target value independently with rate `flip_rate` to a uniformly chosen other class value, using the selector contract for row selection (default `BernoulliSelector` over the target column; an explicit selector may restrict candidate rows); feature columns remain unchanged. | [FR-TAB-07](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab) | Must | Seeded run on a reference labeled dataset flips the configured share of target values to other class values, never to the same class; feature columns are bit-identical; `flip_rate` outside [0, 1] or a non-int/out-of-range `target_column` raises before transformation. |
| SWR-TAB-08 | The software **shall** provide `ClassConditionalLabelNoiseGenerator`: `generate(X, target_column=..., flip_rates={class_value: rate})` flips the target value of each row of class `c` independently with rate `flip_rates[c]` (realized by the `ClassBernoulliSelector` preset over the target column; classes without an entry are never flipped) to a uniformly chosen other class value; feature columns remain unchanged. | [FR-TAB-08](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab) | Must | Seeded run flips per class the configured rate of that class's rows; unlisted classes stay untouched; rates outside [0, 1] raise, and class values absent from the target column raise (typo protection); both generators report flipped rows via the noise-family label getter. |

### 3.2 Causal (DGP-based) generators (SWF-CAUS)

| ID | Requirement | Derived from (FR / NFR) | Priority | Verification criterion |
|---|---|---|---|---|
| SWR-CAUS-01 | The software **shall** provide causal generators that, given a user-supplied model of how data attributes depend on each other, corrupt a source attribute and recompute the attributes that depend on it, so the corruption consistently affects the whole dependency chain. Causal variants exist for the shipped families (outliers, drift, noise, imbalance, missingness). | [FR-CAUS-01](../SYS2/SYS2-REQUIREMENTS.md#32-causal-dgp-based-tabular-generators-syf-caus) | Must | Each causal generator produces output in which downstream attributes of the corrupted source change while the corruption at the source itself matches the configured defect. |
| SWR-CAUS-02 | The software **shall** keep generators backend-blind: a causal generator accepts an injected DGP backend and never imports one itself. | [FR-CAUS-02](../SYS2/SYS2-REQUIREMENTS.md#32-causal-dgp-based-tabular-generators-syf-caus), [NFR-MOD-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) | Must | Import-hygiene check: importing `badgers.core.dgp` or a causal generator never pulls `pymc`, `pytensor` or `dowhy` into `sys.modules`. |
| SWR-CAUS-03 | The software **should** document, per causal generator, whether deficit labels cover only selected rows or also passively recomputed descendants. | [FR-CAUS-03](../SYS2/SYS2-REQUIREMENTS.md#32-causal-dgp-based-tabular-generators-syf-caus) | Should | Docstring states the label semantics; test demonstrates the documented boundary. |
| SWR-CAUS-04 | The software **shall** expose the whole-graph DGP contract `fit(X) / sample(rng, n) / intervene(rows, nodes, values, rng)` (+ `graph`, `column_mapping`) as the backend interface; the per-node verbs (`fit_node`/`response`/`draw_noise`/`structural`/`pick_parameters`) are no longer part of the protocol (breaking change per [ADR-008](../SYS3/ADR/ADR-008_whole_graph_dgp_protocol.md), changelog-documented). Intervention semantics are unchanged: pin values at the given nodes on the given rows, recompute all descendants with fresh noise drawn from the caller's rng, leave everything else untouched. | [FR-CAUS-01](../SYS2/SYS2-REQUIREMENTS.md#32-causal-dgp-based-tabular-generators-syf-caus), [NFR-MOD-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements), [NFR-REPRO-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) | Must | Conformance tests per backend verify the three verbs' semantics (per-row pinning with distinct values, descendant recomputation, untouched rows bit-identical, reproducible with the same seed); the per-node verbs are absent from `badgers.core.dgp.base`. |
| SWR-CAUS-05 | The software **shall** provide a dowhy-gcm backend (`GcmDGP`) realizing the whole-graph contract on user-built `dowhy.gcm.StructuralCausalModel` objects (additive-noise, empirical-distribution and classifier mechanisms); requires the optional `dowhy` extra, imported lazily. *Re-scoped 2026-12-22: the previously planned pgmpy backend is dropped — benchmark evidence (`benchmarks/generators/tabular_data/_causal_backends.py`) shows pgmpy's do-loop is ~555× the algebra with no vectorized path, while the shipped gcm adapter already realizes this requirement.* | [FR-CAUS-01](../SYS2/SYS2-REQUIREMENTS.md#32-causal-dgp-based-tabular-generators-syf-caus), [FR-CAUS-02](../SYS2/SYS2-REQUIREMENTS.md#32-causal-dgp-based-tabular-generators-syf-caus) | Must | With the extra installed, `fit` delegates mechanism fitting to `gcm.fit`, `sample` and `intervene` realize the whole-graph semantics on the user's mechanisms; import-hygiene test passes without the extra. |
| SWR-CAUS-06 | The software **shall** provide selector-driven missingness mechanisms: MCAR/MAR/MNAR become selector configurations/presets of a unified missingness generator (value-blind / reference-column / self-value coupling), replacing the hard-coded dummy variants. | [FR-TAB-03](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab), [FR-SEL-01](../SYS2/SYS2-REQUIREMENTS.md#33-unified-selector-contract-syf-sel) | Must | Each mechanism is reproducible as a selector configuration with the documented statistical semantics; the unified generator passes the missingness family's label tests; changelog documents the variant deprecation/removal. |
| SWR-CAUS-07 | The software **shall** record and implement the `*Classes` variant decision (keep as-is, merge into selector-driven generators, or thin configurations). **Decision 2026-12-22 (WP-11): KEEP** — the per-class variants stay separate classes; naming convention `Classes` inserted before `Generator`; revisit when a third per-class variant appears or the deferred selector-layer parameter expressibility work happens. | [FR-TAB-03](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab) | Must | Decision recorded (SYS1 Q3); implementation matches the decision; tests cover the resulting generator set. |

### 3.3 Unified selector contract (SWF-SEL)

| ID | Requirement | Derived from (FR / NFR) | Priority | Verification criterion |
|---|---|---|---|---|
| SWR-SEL-01 | The software **shall** provide the selector contract `X -> {variable: mask or score}` including at least the presets Always, Bernoulli, ExactCount, TopQuantile, Class and Proportional, with the same semantics in every family that accepts selectors. New presets may be added; the contract shall not restrict the set of selectable presets. | [FR-SEL-01](../SYS2/SYS2-REQUIREMENTS.md#33-unified-selector-contract-syf-sel) | Must | Each named preset applied to different families yields the documented selection (e.g., ExactCount selects exactly n rows in noise, drift, missingness); the six presets are importable and tested. |
| SWR-SEL-02 | The software **shall** accept any callable with the selector signature as a selector, and reject selector outputs that violate the contract (wrong shape, out-of-range scores) with a clear error before transformation. | [FR-SEL-02](../SYS2/SYS2-REQUIREMENTS.md#33-unified-selector-contract-syf-sel) | Must | Custom callable works across families; malformed selector output raises `ValueError`/`TypeError` before transformation. |
| SWR-SEL-03 | The software **shall** compute the selected rows/cells from the original, unmodified input data before applying any deficit, so selection never depends on evaluation order or partially applied deficits. When a selector targets several variables, the generator combines per-variable selections per its documented family semantics. | [FR-SEL-03](../SYS2/SYS2-REQUIREMENTS.md#33-unified-selector-contract-syf-sel) | Must | For a value-driven selector, the selected rows/cells are exactly those the selector picks on the original data, regardless of the generator's internal transformation order. |
| SWR-SEL-04 | The software **shall** preserve backward compatibility of the `selector=None` path where a generator documents it (None = all rows selected). | [FR-SEL-04](../SYS2/SYS2-REQUIREMENTS.md#33-unified-selector-contract-syf-sel) | Must | Generators documenting `selector=None` reproduce their whole-data behavior; test suite covers this path. |

### 3.4 Deficit-label reporting (SWF-GT)

| ID | Requirement | Derived from (FR / NFR) | Priority | Verification criterion |
|---|---|---|---|---|
| SWR-GT-01 | The software **shall** provide, for every generator of every committed family, labels telling what the last deficit did to each row — modified / dropped / appended / untouched — after every `generate()` call (per-family getter or recorded attribute). | [FR-GT-01](../SYS2/SYS2-REQUIREMENTS.md#34-uniform-documented-deficit-label-reporting-syf-gt) | Must | For each committed generator, the labels exist after `generate()`, classify every row, and are covered by a test. |
| SWR-GT-02 | The software **shall** state, in each family's documentation and once in a shared reference table, which rows the labels refer to — the input rows or the output rows. | [FR-GT-02](../SYS2/SYS2-REQUIREMENTS.md#34-uniform-documented-deficit-label-reporting-syf-gt) | Must | Each family's documentation names its label reference (input or output rows); one reference table lists all families. |
| SWR-GT-03 | The software **should** expose one uniform labels accessor across all families so consuming code does not depend on the family's getter name. | [FR-GT-03](../SYS2/SYS2-REQUIREMENTS.md#34-uniform-documented-deficit-label-reporting-syf-gt) | Should | A uniform getter returns the family-consistent labels for generators of all families. |
| SWR-GT-04 | The software **shall** keep labels self-sufficient: from the labels alone it must be possible to tell which input rows were dropped (imbalance) and which output rows are appended or copied rows (noise `n_copies > 1`, appended outliers). | [FR-GT-04](../SYS2/SYS2-REQUIREMENTS.md#34-uniform-documented-deficit-label-reporting-syf-gt) | Must | Tests derive modified/dropped/appended rows solely from the labels for the applicable generators. |
| SWR-GT-05 | The software **shall** raise a defined error (not return stale or empty labels) when labels are requested before the first `generate()` call. | [FR-GT-05](../SYS2/SYS2-REQUIREMENTS.md#34-uniform-documented-deficit-label-reporting-syf-gt) | Must | Calling the labels getter on a fresh generator raises `RuntimeError`. |

---

## 4. Software Interface Requirements

> Defines the interfaces of the software to other software elements, hardware elements
> and external systems. All interfaces are internal call contracts (ISI, SYS3 §7.1);
> no hardware or external interfaces exist (OPT-HW / OPT-EXT not selected).

| ID | Interface | Type | Description | Derived from |
|---|---|---|---|---|
| SWR-IF-01 | Caller ↔ generator | Internal (ISI) | One-call contract `generate(X, **params) -> Xt`: container-agnostic input (pandas DataFrame/Series, numpy array, list) + kwargs in → `np.ndarray` out (column names, index and dtypes are not preserved). | [ISI-BASE-GEN](../SYS3/SYS3-ARCHITECTURE.md#71-internal-interfaces-call-contracts) |
| SWR-IF-02 | Generator ↔ selector | Internal (ISI) | `selector(X, targets) -> {variable: mask or score}`; column positions → bool masks or float scores in [0, 1]. | [ISI-SEL-GEN](../SYS3/SYS3-ARCHITECTURE.md#71-internal-interfaces-call-contracts) |
| SWR-IF-03 | Generator ↔ OOD sampler | Internal (ISI) | `Sampler.sample(rng, X, columns, n) -> values`; RNG + data + columns → synthetic values. | [ISI-SMP-GEN](../SYS3/SYS3-ARCHITECTURE.md#71-internal-interfaces-call-contracts) |
| SWR-IF-04 | DGP mixin ↔ backend | Internal (ISI) | Whole-graph DGP contract `fit(X) / sample(rng, n) / intervene(rows, nodes, values, rng)` (+ `graph`, `column_mapping`); per-node verbs removed from the protocol ([ADR-008](../SYS3/ADR/ADR-008_whole_graph_dgp_protocol.md)); backend injected, never imported. | [ISI-DGP-BE](../SYS3/SYS3-ARCHITECTURE.md#71-internal-interfaces-call-contracts) |
| SWR-IF-05 | Caller ↔ label getters | Internal (ISI) | Per-family deficit-label getters (`*_labels_` / row-level getters); per-family row-reference semantics documented. | [ISI-BASE-LBL](../SYS3/SYS3-ARCHITECTURE.md#71-internal-interfaces-call-contracts) |
| SWR-IF-06 | Benchmark framework ↔ generators | Internal (ISI) | Auto-registered benchmark modules → timed runs (development-time, outside the released API surface). | [ISI-BENCH-GEN](../SYS3/SYS3-ARCHITECTURE.md#71-internal-interfaces-call-contracts) |

---

## 5. Non-Functional Software Requirements

> Software-specific NFRs that refine the system NFRs (SYS2 §4) at software level.
> Categories with no software-level refinement beyond SYS2 (e.g., Resources) are omitted.

| Category | ID | Requirement | Target | Derived from |
|---|---|---|---|---|
| **Performance** | SWR-NFR-PERF-01 | The software shall not regress generation performance against the stored benchmark baselines; the release gate runs the benchmark compare step. | No regression beyond the benchmark framework's compare thresholds (20 % time, 30 % memory) | [NFR-PERF-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) |
| **Reliability** | SWR-NFR-REL-01 | A generator call shall either complete its documented transformation or raise a clear error; silent partial results are forbidden. | 100 % of invalid calls raise before transformation | [NFR-REL-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) |
| **Security** | SWR-NFR-SEC-01 | The software shall perform no runtime network access and collect no telemetry; a hygiene test verifies the absence of network code paths. | Zero runtime network calls | [NFR-SEC-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) |
| **Security** | SWR-NFR-SEC-02 | Datasets in CI, benchmarks and examples shall be synthetic or public; no personal or confidential data in the repository. | Zero sensitive datasets in repo/CI | [NFR-SEC-02](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) |
| **Modularity** | SWR-NFR-MOD-01 | The core (`badgers.core`) shall never import concrete generators; generators shall not import DGP backends; dependency direction is one-way, enforced by import-linter contracts in CI. | All import-linter contracts pass | [NFR-MOD-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) |
| **Modularity** | SWR-NFR-MOD-02 | A novel generator shall be implementable using only public core contracts (selectors, samplers, DGPs, decorators) without `badgers.core` changes. | New-generator PRs require no core modifications | [NFR-MOD-02](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) |
| **Interoperability** | SWR-NFR-IOP-01 | The public `generate(X, **params)` API shall remain stable within a minor version; breaking changes across minor versions are documented in the changelog. | Zero undocumented breaking changes between releases | [NFR-IOP-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) |
| **Portability** | SWR-NFR-PORT-01 | The software shall run on CPython 3.11 and later with identical seeded results within one version (results may differ across versions only through NumPy/SciPy stream changes, documented if they occur); newer Python versions are adopted once available. | Full tox matrix green on all supported versions | [NFR-PORT-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) |

---

## 6. Software Context

> Shows the software in relation to its interfaces and dependencies. Use terms from SYS1
> and SYS3. The decomposition into software components (SWC) follows in SWE2.

```plantuml
@startuml
!include <C4/C4_Container>

LAYOUT_WITH_LEGEND()

title Software Context — badgers

System_Boundary(soi, "badgers software (one pip package)") {

  Container(core, "badgers.core", "Python package", "Contracts: generator base, selectors, samplers, DGP protocol — imports nothing concrete")
  Container(gen, "badgers.generators", "Python package", "Concrete deficit generators per data modality")
  Container(bench, "benchmarks (dev)", "Python package + CLI", "Auto-registered performance benchmarks, baseline compare")
}

System_Ext(user, "Data scientist / researcher", "Owns the data and the I/O")

Rel(user, core, "import API; generate(X, **params)")
Rel(user, gen, "instantiate generator with seeded random_generator")
Rel(core, gen, "types, helpers, contracts (one-way)")
Rel(gen, core, "composes selectors / samplers / DGP mixin")
Rel(bench, gen, "times generate() calls (development-time)")

@enduml
```

---

## 7. Software Use Cases [option: OPT-SUC]

> Not applicable — OPT-SUC not selected (tailoring.yaml). The software interactions
> (import API, `generate(X, **params)`, selector/sampler/DGP injection) are evident from
> the system use cases (SYS2 §7) and the README examples.

---

## 8. Allocation: System → Software Requirements

> For every system requirement allocated to a system element with realization software
> (SYS3 §11.1), lists the refining software requirements (TRR-15). The allocation of
> SWRs to software components follows in SWE2 §9.

| System requirement (SYS2) | System element (SYS3) | Software requirement (SWE1) | Remark |
|---|---|---|---|
| [FR-TAB-01](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab) | [SYE-GEN-TAB](../SYS3/SYS3-ARCHITECTURE.md#56-tabular-generators), [SYE-CORE-BASE](../SYS3/SYS3-ARCHITECTURE.md#51-generator-foundation) | [SWR-TAB-01](#31-one-call-tabular-deficit-generators-swf-tab) | |
| [FR-TAB-02](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab) | [SYE-GEN-TAB](../SYS3/SYS3-ARCHITECTURE.md#56-tabular-generators), [SYE-CORE-BASE](../SYS3/SYS3-ARCHITECTURE.md#51-generator-foundation) | [SWR-TAB-02](#31-one-call-tabular-deficit-generators-swf-tab) | |
| [FR-TAB-03](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab) | [SYE-GEN-TAB](../SYS3/SYS3-ARCHITECTURE.md#56-tabular-generators), [SYE-CORE-SEL](../SYS3/SYS3-ARCHITECTURE.md#52-selectors) | [SWR-TAB-03](#31-one-call-tabular-deficit-generators-swf-tab) | |
| [FR-TAB-04](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab) | [SYE-GEN-TAB](../SYS3/SYS3-ARCHITECTURE.md#56-tabular-generators) | [SWR-TAB-04](#31-one-call-tabular-deficit-generators-swf-tab) | |
| [FR-TAB-05](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab) | [SYE-CORE-BASE](../SYS3/SYS3-ARCHITECTURE.md#51-generator-foundation) | [SWR-TAB-05](#31-one-call-tabular-deficit-generators-swf-tab) | Should |
| [FR-TAB-06](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab) | [SYE-GEN-TAB](../SYS3/SYS3-ARCHITECTURE.md#56-tabular-generators), [SYE-CORE-SMP](../SYS3/SYS3-ARCHITECTURE.md#53-samplers) | [SWR-TAB-06](#31-one-call-tabular-deficit-generators-swf-tab) | Should; [ADR-004](../SYS3/ADR/ADR-004_vectorized_numpy.md) |
| [FR-TAB-07](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab) | [SYE-GEN-TAB](../SYS3/SYS3-ARCHITECTURE.md#56-tabular-generators), [SYE-CORE-SEL](../SYS3/SYS3-ARCHITECTURE.md#52-selectors) | [SWR-TAB-07](#31-one-call-tabular-deficit-generators-swf-tab) | |
| [FR-TAB-08](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab) | [SYE-GEN-TAB](../SYS3/SYS3-ARCHITECTURE.md#56-tabular-generators), [SYE-CORE-SEL](../SYS3/SYS3-ARCHITECTURE.md#52-selectors) | [SWR-TAB-08](#31-one-call-tabular-deficit-generators-swf-tab) | |
| [FR-CAUS-01](../SYS2/SYS2-REQUIREMENTS.md#32-causal-dgp-based-tabular-generators-syf-caus) | [SYE-GEN-TAB](../SYS3/SYS3-ARCHITECTURE.md#56-tabular-generators), [SYE-CORE-DGP](../SYS3/SYS3-ARCHITECTURE.md#54-dgp-contract) | [SWR-CAUS-01](#32-causal-dgp-based-generators-swf-caus) | |
| [FR-CAUS-02](../SYS2/SYS2-REQUIREMENTS.md#32-causal-dgp-based-tabular-generators-syf-caus) | [SYE-CORE-DGP](../SYS3/SYS3-ARCHITECTURE.md#54-dgp-contract), [SYE-DGP-BE](../SYS3/SYS3-ARCHITECTURE.md#55-dgp-backends) | [SWR-CAUS-02](#32-causal-dgp-based-generators-swf-caus) | |
| [FR-CAUS-03](../SYS2/SYS2-REQUIREMENTS.md#32-causal-dgp-based-tabular-generators-syf-caus) | [SYE-CORE-DGP](../SYS3/SYS3-ARCHITECTURE.md#54-dgp-contract), [SYE-GEN-TAB](../SYS3/SYS3-ARCHITECTURE.md#56-tabular-generators) | [SWR-CAUS-03](#32-causal-dgp-based-generators-swf-caus) | Should |
| [FR-SEL-01](../SYS2/SYS2-REQUIREMENTS.md#33-unified-selector-contract-syf-sel) | [SYE-CORE-SEL](../SYS3/SYS3-ARCHITECTURE.md#52-selectors) | [SWR-SEL-01](#33-unified-selector-contract-swf-sel) | |
| [FR-SEL-02](../SYS2/SYS2-REQUIREMENTS.md#33-unified-selector-contract-syf-sel) | [SYE-CORE-SEL](../SYS3/SYS3-ARCHITECTURE.md#52-selectors) | [SWR-SEL-02](#33-unified-selector-contract-swf-sel) | |
| [FR-SEL-03](../SYS2/SYS2-REQUIREMENTS.md#33-unified-selector-contract-syf-sel) | [SYE-CORE-SEL](../SYS3/SYS3-ARCHITECTURE.md#52-selectors), [SYE-GEN-TAB](../SYS3/SYS3-ARCHITECTURE.md#56-tabular-generators) | [SWR-SEL-03](#33-unified-selector-contract-swf-sel) | |
| [FR-SEL-04](../SYS2/SYS2-REQUIREMENTS.md#33-unified-selector-contract-syf-sel) | [SYE-CORE-SEL](../SYS3/SYS3-ARCHITECTURE.md#52-selectors) | [SWR-SEL-04](#33-unified-selector-contract-swf-sel) | |
| [FR-GT-01](../SYS2/SYS2-REQUIREMENTS.md#34-uniform-documented-deficit-label-reporting-syf-gt) | [SYE-GEN-TAB](../SYS3/SYS3-ARCHITECTURE.md#56-tabular-generators), [SYE-GEN-MOD](../SYS3/SYS3-ARCHITECTURE.md#57-other-modality-generators) | [SWR-GT-01](#34-deficit-label-reporting-swf-gt) | |
| [FR-GT-02](../SYS2/SYS2-REQUIREMENTS.md#34-uniform-documented-deficit-label-reporting-syf-gt) | [SYE-GEN-TAB](../SYS3/SYS3-ARCHITECTURE.md#56-tabular-generators), [SYE-GEN-MOD](../SYS3/SYS3-ARCHITECTURE.md#57-other-modality-generators) | [SWR-GT-02](#34-deficit-label-reporting-swf-gt) | |
| [FR-GT-03](../SYS2/SYS2-REQUIREMENTS.md#34-uniform-documented-deficit-label-reporting-syf-gt) | [SYE-CORE-BASE](../SYS3/SYS3-ARCHITECTURE.md#51-generator-foundation) | [SWR-GT-03](#34-deficit-label-reporting-swf-gt) | Should; additive, planned |
| [FR-GT-04](../SYS2/SYS2-REQUIREMENTS.md#34-uniform-documented-deficit-label-reporting-syf-gt) | [SYE-GEN-TAB](../SYS3/SYS3-ARCHITECTURE.md#56-tabular-generators) | [SWR-GT-04](#34-deficit-label-reporting-swf-gt) | |
| [FR-GT-05](../SYS2/SYS2-REQUIREMENTS.md#34-uniform-documented-deficit-label-reporting-syf-gt) | [SYE-GEN-MOD](../SYS3/SYS3-ARCHITECTURE.md#57-other-modality-generators) | [SWR-GT-05](#34-deficit-label-reporting-swf-gt) | |

> NFR refinements: [NFR-PERF-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) → SWR-NFR-PERF-01,
> [NFR-REPRO-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) → SWR-TAB-02,
> [NFR-ACC-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) → SWR-TAB-03,
> [NFR-REL-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) → SWR-TAB-04 / SWR-NFR-REL-01,
> [NFR-PERF-02](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) → SWR-TAB-06,
> [NFR-MOD-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) → SWR-CAUS-02 / SWR-NFR-MOD-01,
> [NFR-MOD-02](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) → SWR-NFR-MOD-02,
> [NFR-SEC-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) / [02](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) → SWR-NFR-SEC-01 / 02,
> [NFR-IOP-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) → SWR-NFR-IOP-01,
> [NFR-PORT-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) → SWR-NFR-PORT-01.

---

## 9. Resource Budgets [option: OPT-RESOURCES]

> Not applicable — OPT-RESOURCES not selected (tailoring.yaml). No hard CPU/memory
> budgets; performance is a quality goal verified by the benchmark framework
> (SWR-NFR-PERF-01), not a resource constraint.

---

## 10. Assumptions

- The pip package remains one component (`badgers`); no sub-component split is required
  (OPT-MULTI-SWC not selected — tailoring.yaml).
- The `random_generator` constructor injection is the only randomness source; no global
  RNG or environment-derived seeding is introduced.
- Tabular input is container-agnostic (pandas DataFrame/Series, numpy array, list),
  optionally with a class/target column; output is always `np.ndarray` — column names,
  index and dtypes are not preserved (documented contract decision, 2026-12-16; a
  container-preserving variant was considered and rejected for now — no use case).
- The benchmark framework is a development-time consumer of the public API and is not
  part of the released runtime surface; its software requirements are limited to the
  NFR refinements in §5.
- Verification runs inside the project (pytest, benchmarks, import-linter); no
  field validation is planned (OPT-FIELD not selected — tailoring.yaml).

---

## 11. Requirements Analysis and Impact on the Operating Environment

> Analyze the software requirements (ASPICE SWE.1.BP3, BP4): correctness, mutual
> dependencies, technical feasibility, effects on the estimates (PM §4) and the impact on the
> operating environment (target platform, operating system, hardware, other software). Open
> issues become questions or risks (PM §6).

### 11.1 Correctness, Dependencies and Feasibility

| Topic | Refining SWRs | Aspect | Finding | Consequence |
|---|---|---|---|---|
| Tabular families (§3.1) | [SWR-TAB-01](#31-one-call-tabular-deficit-generators-swf-tab)…04 | Feasibility | All five tabular families exist in the codebase with the one-call API and seeded construction; semantics-verifying tests exist per family. | None — refinement of the status quo, not new functionality. |
| Label-noise generators (§3.1) | [SWR-TAB-07](#31-one-call-tabular-deficit-generators-swf-tab), [SWR-TAB-08](#31-one-call-tabular-deficit-generators-swf-tab) | Feasibility | Both generators reuse the proven pieces: `@preprocess_inputs` conversion, `NoiseGenerator` label recording (`get_noise_labels`), selector-contract row selection — symmetric via `BernoulliSelector`, class-conditional via the new core preset `ClassBernoulliSelector` (SYS1 [Q10](../SYS1/SYS1-DOMAIN.md#9-open-questions), resolved 2026-12-18). New code only: target-column validation and the uniform destination-class draw. | Decision recorded in SYS2 §10; the new preset adds one core selector test class. |
| Selector contract (§3.3) | [SWR-SEL-01](#33-unified-selector-contract-swf-sel)…03 | Dependency | Selection on un-mutated input depends on the selector interface computing specs before any transformation; implemented via `get_selected_fields(X, selector, rng)`. | SWE2 must allocate this ordering to the selector component; confirmed in SYS3 §6.2. |
| Causal generators (§3.2) | [SWR-CAUS-01](#32-causal-dgp-based-generators-swf-caus), [SWR-IF-04](#4-software-interface-requirements) | Dependency | Causal propagation requires the injected backend to implement the whole-graph verbs `fit / sample / intervene`; lazy fitting on the original data precedes selection. | Backend plugin stability is part of the public-contract commitment ([ADR-006](../SYS3/ADR/ADR-006_shared_ood_samplers.md), [ADR-007](../SYS3/ADR/ADR-007_import_contracts.md)). |
| Seeded reproducibility (§3.1) | [SWR-TAB-02](#31-one-call-tabular-deficit-generators-swf-tab) | Feasibility | Bit-identity within a Python version is achievable with a single injected NumPy generator; across NumPy versions the stream may change. | Documented in SWR-NFR-PORT-01 wording ("within one version"). |
| Container conversion (§4) | [SWR-IF-01](#4-software-interface-requirements) | Limitation | Input conversion to `np.ndarray` does not preserve column names, index or dtypes; mixed-dtype DataFrames are upcast by `DataFrame.values`. | Documented in SWR-IF-01; users working with heterogeneous columns must handle re-wrapping and dtype selection themselves. |
| Uniform label accessor (§3.4) | [SWR-GT-03](#34-deficit-label-reporting-swf-gt) | Dependency | Uniform accessor is additive; only `get_outliers_labels()` exists today. | Planned additive extension; per-family getters remain the committed contract (v1). |
| Linear scaling (§3.1) | [SWR-TAB-06](#31-one-call-tabular-deficit-generators-swf-tab) | Feasibility | Vectorized NumPy in the common generator paths is the current mechanism ([ADR-004](../SYS3/ADR/ADR-004_vectorized_numpy.md)); the requirement constrains the observable scaling, not the implementation technology, so a future array library swap only revises the ADR. Scaling verified by the benchmark scaling run. | Requires benchmark coverage of the relevant generators (see SYS5 validation). |
| Modularity (§5) | [SWR-NFR-MOD-01](#5-non-functional-software-requirements) | Feasibility | import-linter contracts encode the one-way layering; already a CI gate. | None. |

### 11.2 Impact on the Operating Environment

| Element of the operating environment | Affected SWRs | Impact | Agreed with |
|---|---|---|---|
| CPython 3.11–3.14, NumPy 2.x, pandas | [SWR-TAB-01](#31-one-call-tabular-deficit-generators-swf-tab)…04, [SWR-NFR-PORT-01](#5-non-functional-software-requirements) | Tox matrix ×3 OS in CI; identical seeded results within one version. | Project team (existing CI constraints, PM §1) |
| DGP backends (PyMC/GCM as injected dependencies) | [SWR-CAUS-01](#32-causal-dgp-based-generators-swf-caus)…02, [SWR-IF-04](#4-software-interface-requirements) | Optional extras; the core package must remain installable without them. | Project team ([FR-CAUS-02](../SYS2/SYS2-REQUIREMENTS.md#32-causal-dgp-based-tabular-generators-syf-caus)) |
| CI infrastructure (tox, flake8, lint-imports, benchmarks) | [SWR-NFR-PERF-01](#5-non-functional-software-requirements), [SWR-NFR-MOD-01](#5-non-functional-software-requirements), [SWR-NFR-SEC-01](#5-non-functional-software-requirements) | No new jobs; existing gates suffice. | Maintainers ([SH-005](../SYS1/SYS1-DOMAIN.md#3-stakeholders-sh)) |
| Repository and published artifacts | [SWR-NFR-SEC-02](#5-non-functional-software-requirements) | Data policy: synthetic/public datasets only. | Project team (APPROACH §4, P8) |
