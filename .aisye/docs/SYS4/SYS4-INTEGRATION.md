# SYS4 — System Integration & Integration Verification

> **Purpose:** Defines how the system elements from SYS3 are integrated step by step into
> the complete system, and verifies their interaction through integration test cases (ITC)
> against the interaction scenarios (IAS) and interfaces of the system architecture.
>
> **Tailoring:** required only if OPT-HW, OPT-EXT or OPT-DEPLOY is selected — none is
> (tailoring.yaml). The badgers SOI is one in-process pip package; there are no hardware
> elements, external systems or dedicated deployment targets (SYS3 §7.3, §9). This
> document is kept (approach-optional) because TRR-19 (one ITC per IAS) applies to the
> system level regardless: the "integration" is the composition of the software elements
> into the delivered package, verified at system level on top of the SWE5 component work.
>
> **ASPICE equivalent:** SYS.4 (System Integration and Integration Verification), BP1–BP5.
>
> **Prerequisites:** System architecture with system elements (SYS3 §5), interaction
> scenarios (SYS3 §6) and interfaces (SYS3 §7). The software is verified and released by
> SWE6 (SWE6 §4).
>
> **Output used by:** SYS5 (the integrated system is the object of verification and
> validation), QA (integration results feed the traceability matrix, QA §4).

**Document control** (see APPROACH §7.2)

| Status | Version | Authors | Reviewed by | Agreed with | Date |
|---|---|---|---|---|---|
| Agreed | 0.1 | agent:copilot | siebert | siebert, agent:copilot | 2026-12-16 |

---

## 1. Integration Strategy (BP1, BP2)

The system is a single pip package; integration means composing the released software
elements (SYS3 §5, all realization software) into the delivered wheel and verifying their
interaction at system level. The composition order follows the SYS3 layering
(inside-out: contracts → backends → generators), mirroring SWE5 §1.1 but verifying at the
*system-element* level (SYE, ISI contracts) rather than the component level (SWC, SWE2 §7).

### 1.1 Integration Levels

| Level | Scope | Test environment | Responsible |
|---|---|---|---|
| 1 — Element readiness | Every SYE verified before integration: the software is released by SWE6 (SWE6 §4 assessment: yes, Must-SWRs 18/18); no hardware or other elements exist (SYS3 §7.3, §12.2) | CI | Element owner (badgers project team) |
| 2 — Subsystem group | Core contract composition ([SYE-CORE-BASE](../SYS3/SYS3-ARCHITECTURE.md#51-generator-foundation) + selectors, samplers, DGP) and backend injection ([SYE-DGP-BE](../SYS3/SYS3-ARCHITECTURE.md#55-dgp-backends)) | CI (pytest) | badgers project team |
| 3 — System | Generator families ([SYE-GEN-TAB](../SYS3/SYS3-ARCHITECTURE.md#56-tabular-generators), [SYE-GEN-MOD](../SYS3/SYS3-ARCHITECTURE.md#57-other-modality-generators)) and benchmark framework ([SYE-BENCH](../SYS3/SYS3-ARCHITECTURE.md#58-benchmark-framework)) on the composed contracts — the complete SOI | CI (pytest + tox matrix) | badgers project team |
| 4 — External systems | Not applicable — OPT-EXT not selected; no ESI interfaces (SYS3 §7.2) | — | — |

### 1.2 Integration Sequence

1. Core contract composition ([SYE-CORE-BASE](../SYS3/SYS3-ARCHITECTURE.md#51-generator-foundation) + [SYE-CORE-SEL](../SYS3/SYS3-ARCHITECTURE.md#52-selectors), [SYE-CORE-SMP](../SYS3/SYS3-ARCHITECTURE.md#53-samplers), [SYE-CORE-DGP](../SYS3/SYS3-ARCHITECTURE.md#54-dgp-contract)) — infrastructure base
2. Backend injection ([SYE-DGP-BE](../SYS3/SYS3-ARCHITECTURE.md#55-dgp-backends) into [SYE-CORE-DGP](../SYS3/SYS3-ARCHITECTURE.md#54-dgp-contract)) — causal path
3. Generator families ([SYE-GEN-TAB](../SYS3/SYS3-ARCHITECTURE.md#56-tabular-generators), [SYE-GEN-MOD](../SYS3/SYS3-ARCHITECTURE.md#57-other-modality-generators)) composing the contracts — primary value stream
4. Development-time harness ([SYE-BENCH](../SYS3/SYS3-ARCHITECTURE.md#58-benchmark-framework)) as consumer — cross-cutting
5. External interfaces — not applicable (OPT-EXT not selected)

> No deviation from "core → periphery" is needed: the layering of SYS3 §2 is itself the
> composition order.

### 1.3 Regression

| Trigger | ITCs to re-run |
|---|---|
| Change to a system element | ITCs of the interaction scenarios containing that element (§3.1) |
| Change to an interface (SYS3 §7.1) | All ITCs verifying that interface |
| Release candidate | All ITCs (§3.1) + full SWE4–SWE6 regression |

---

## 2. Integration Environment (BP1)

| Environment | Real elements | Simulated / mocked elements | Used for |
|---|---|---|---|
| CI (tox matrix: CPython 3.11–3.14 × Ubuntu/macOS/Windows) | All software SYEs, the released wheel | DGP backends replaced by stub DGPs when the `pymc`/`dowhy` extras are absent (skips otherwise) | Levels 2–3 |
| Local / CI benchmark run (`python -m benchmarks`) | [SYE-BENCH](../SYS3/SYS3-ARCHITECTURE.md#58-benchmark-framework) + real generators | — | IAS-UC06-01 evidence (dev-time, run locally/CI manually — SWE2 §12 open point) |

> There is no staging environment and no deployment configuration: the system is
> installed with `pip install badgers` into the user's own environment (SYS3 §9).

---

## 3. Integration Test Cases (ITC) (BP1, BP4)

> At least one ITC per interaction scenario (IAS) from SYS3 §6 (TRR-19). An ITC verifies
> the interaction of the involved SYEs via the ISI interfaces — not internal unit logic.
> The measures are realized by the existing system-level test modules.

### 3.1 ITC Overview

| ITC | IAS (SYS3 §6) | Involved SYE | Verified interfaces | Covered requirements | Level |
|---|---|---|---|---|---|
| ITC-IAS-UC01-01-01 | [IAS-UC01-01](../SYS3/SYS3-ARCHITECTURE.md#62-interaction-scenario-diagrams) (single-generator deficit call) | [SYE-CORE-BASE](../SYS3/SYS3-ARCHITECTURE.md#51-generator-foundation), [SYE-GEN-TAB](../SYS3/SYS3-ARCHITECTURE.md#56-tabular-generators) | ISI-BASE-GEN | [FR-TAB-01](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab), [FR-GT-01](../SYS2/SYS2-REQUIREMENTS.md#34-uniform-documented-deficit-label-reporting-syf-gt) | 2 |
| ITC-IAS-UC01-02-01 | [IAS-UC01-02](../SYS3/SYS3-ARCHITECTURE.md#62-interaction-scenario-diagrams) (pipeline chaining) | [SYE-CORE-BASE](../SYS3/SYS3-ARCHITECTURE.md#51-generator-foundation), [SYE-GEN-TAB](../SYS3/SYS3-ARCHITECTURE.md#56-tabular-generators) | ISI-BASE-GEN | [FR-TAB-05](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab), [NFR-REPRO-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) | 3 |
| ITC-IAS-UC01-03-01 | [IAS-UC01-03](../SYS3/SYS3-ARCHITECTURE.md#62-interaction-scenario-diagrams) (causal deficit propagation) | [SYE-GEN-TAB](../SYS3/SYS3-ARCHITECTURE.md#56-tabular-generators), [SYE-CORE-DGP](../SYS3/SYS3-ARCHITECTURE.md#54-dgp-contract), [SYE-DGP-BE](../SYS3/SYS3-ARCHITECTURE.md#55-dgp-backends) | ISI-DGP-BE, ISI-BASE-GEN | [FR-CAUS-01](../SYS2/SYS2-REQUIREMENTS.md#32-causal-dgp-based-tabular-generators-syf-caus)…[FR-CAUS-03](../SYS2/SYS2-REQUIREMENTS.md#32-causal-dgp-based-tabular-generators-syf-caus) | 2–3 |
| ITC-IAS-UC02-01-01 | [IAS-UC02-01](../SYS3/SYS3-ARCHITECTURE.md#62-interaction-scenario-diagrams) (selector-restricted generation) | [SYE-CORE-SEL](../SYS3/SYS3-ARCHITECTURE.md#52-selectors), [SYE-GEN-TAB](../SYS3/SYS3-ARCHITECTURE.md#56-tabular-generators) | ISI-SEL-GEN | [FR-SEL-01](../SYS2/SYS2-REQUIREMENTS.md#33-unified-selector-contract-syf-sel)…[FR-SEL-04](../SYS2/SYS2-REQUIREMENTS.md#33-unified-selector-contract-syf-sel), [FR-TAB-03](../SYS2/SYS2-REQUIREMENTS.md#31-tabular-data-quality-generators-syf-tab) | 3 |
| ITC-IAS-UC03-01-01 | [IAS-UC03-01](../SYS3/SYS3-ARCHITECTURE.md#62-interaction-scenario-diagrams) (reading deficit labels) | [SYE-GEN-TAB](../SYS3/SYS3-ARCHITECTURE.md#56-tabular-generators) | ISI-BASE-LBL | [FR-GT-01](../SYS2/SYS2-REQUIREMENTS.md#34-uniform-documented-deficit-label-reporting-syf-gt), [FR-GT-02](../SYS2/SYS2-REQUIREMENTS.md#34-uniform-documented-deficit-label-reporting-syf-gt), [FR-GT-04](../SYS2/SYS2-REQUIREMENTS.md#34-uniform-documented-deficit-label-reporting-syf-gt) | 3 |
| ITC-IAS-UC04-01-01 | [IAS-UC04-01](../SYS3/SYS3-ARCHITECTURE.md#62-interaction-scenario-diagrams) (seeded reproduction) | [SYE-CORE-BASE](../SYS3/SYS3-ARCHITECTURE.md#51-generator-foundation), [SYE-GEN-TAB](../SYS3/SYS3-ARCHITECTURE.md#56-tabular-generators) | ISI-BASE-GEN | [NFR-REPRO-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) | 3 |
| ITC-IAS-UC06-01-01 | [IAS-UC06-01](../SYS3/SYS3-ARCHITECTURE.md#62-interaction-scenario-diagrams) (benchmark run + baseline compare) | [SYE-BENCH](../SYS3/SYS3-ARCHITECTURE.md#58-benchmark-framework), [SYE-GEN-TAB](../SYS3/SYS3-ARCHITECTURE.md#56-tabular-generators) | ISI-BENCH-GEN | [NFR-PERF-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements) | 3 |

> Scenario [IAS-UC05-01](../SYS3/SYS3-ARCHITECTURE.md#62-interaction-scenario-diagrams)
> (adding a novel generator) is a developer *workflow*, not a system interaction; it is
> covered by the extensibility evidence in SWE6 (TC-SW-SWV-30) and the architecture
> contracts ([NFR-MOD-02](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)) — no
> ITC required (SYS3 §6 note).

### 3.2 ITC Descriptions

```
ITC-IAS-UC01-01-01: Single-generator deficit call through the delivered package
  - IAS: IAS-UC01-01
  - Involved SYEs: SYE-CORE-BASE, SYE-GEN-TAB
  - Preconditions: package installed (wheel), seeded rng fixture
  - Input: reference 2D array + family parameters (one generator per family)
  - Expected output: validly transformed np.ndarray; transformation matches family
    semantics; no partial output on invalid input
  - Covered requirements: FR-TAB-01, FR-GT-01
  - Automated in: tests/core/test_generator_contract.py + family tests

ITC-IAS-UC01-02-01: Pipeline chaining across generators
  - IAS: IAS-UC01-02
  - Preconditions: package installed, two seeded generators
  - Input: chained Pipeline(g1, g2) on a reference array
  - Expected output: single consistent np.ndarray equal to the concatenated
    individually-seeded runs
  - Covered requirements: FR-TAB-05, NFR-REPRO-01
  - Automated in: tests/core/test_pipelines.py

ITC-IAS-UC01-03-01: Causal deficit propagation via injected backend
  - IAS: IAS-UC01-03
  - Preconditions: tiny linear SCM; backend injected (stub DGP in CI without extras;
    real GCM/PyMC backends in the extras job)
  - Input: causal generator call with parent-node deficit
  - Expected output: descendants re-simulated through the graph; source shows the
    configured defect; backend never imported by the generator
  - Covered requirements: FR-CAUS-01..03
  - Automated in: tests/generators/tabular_data/causal/test_base.py + causal family tests

ITC-IAS-UC02-01-01: Selector-restricted generation
  - IAS: IAS-UC02-01
  - Preconditions: package installed, seeded selectors
  - Input: generator call with selector instance (incl. custom callable)
  - Expected output: deficit confined to the selector's rows/cells, computed on the
    un-mutated input; malformed selector output rejected before transformation
  - Covered requirements: FR-SEL-01..04, FR-TAB-03
  - Automated in: tests/core/test_selectors.py + family tests

ITC-IAS-UC03-01-01: Reading deficit labels after generation
  - IAS: IAS-UC03-01
  - Preconditions: a generator having run generate()
  - Input: family label getter call
  - Expected output: labels classifying every row; self-sufficient (dropped/appended
    rows derivable); defined RuntimeError before the first call
  - Covered requirements: FR-GT-01, FR-GT-02, FR-GT-04
  - Automated in: family tests (label assertions)

ITC-IAS-UC04-01-01: Seeded reproduction of a run
  - IAS: IAS-UC04-01
  - Preconditions: package installed, fixed seed
  - Input: identical generate() call twice on the same generator-free input
  - Expected output: bit-identical results within one Python version (tox matrix
    provides cross-version evidence)
  - Covered requirements: NFR-REPRO-01
  - Automated in: family reproducibility tests

ITC-IAS-UC06-01-01: Benchmark run and baseline compare (dev-time)
  - IAS: IAS-UC06-01
  - Preconditions: benchmarks package present, baselines stored
  - Input: python -m benchmarks run / compare
  - Expected output: timing report; regression verdict per 20 %/30 % thresholds
  - Covered requirements: NFR-PERF-01
  - Automated in: tests/benchmarks/* (unit-level); full run local/CI (see SWE2 §12 open
    point)
```

---

## 4. Integration Results (BP3, BP5)

| ITC | Date | System version | Result | Test result (TR) | Deviation / defect ID |
|---|---|---|---|---|---|
| ITC-IAS-UC01-01-01 | 2026-12-16 | v0.1.1 | Passed | TR-ITC-IAS-UC01-01-01-20261216 | none |
| ITC-IAS-UC01-02-01 | 2026-12-16 | v0.1.1 | Passed | TR-ITC-IAS-UC01-02-01-20261216 | none |
| ITC-IAS-UC01-03-01 | 2026-12-16 | v0.1.1 | Passed (stubs; real backends in extras job) | TR-ITC-IAS-UC01-03-01-20261216 | none |
| ITC-IAS-UC02-01-01 | 2026-12-16 | v0.1.1 | Passed | TR-ITC-IAS-UC02-01-01-20261216 | none |
| ITC-IAS-UC03-01-01 | 2026-12-16 | v0.1.1 | Passed | TR-ITC-IAS-UC03-01-01-20261216 | none |
| ITC-IAS-UC04-01-01 | 2026-12-16 | v0.1.1 | Passed | TR-ITC-IAS-UC04-01-01-20261216 | none |
| ITC-IAS-UC06-01-01 | 2026-12-16 | v0.1.1 | Passed (full run executed 2026-12-16: `python -m benchmarks run --iterations 10` + compare, 0 regressions vs saved `v0.1.1` baseline) | TR-ITC-IAS-UC06-01-01-20261216 | none |

**Summary for release `v0.1.1`** (date 2026-12-16, updated after benchmark closure):
- Completed integration levels: 3 of 3 applicable (level 4 not applicable — OPT-EXT)
- Open findings: none (the ITC-IAS-UC06-01-01 benchmark evidence gap was closed on
  2026-12-16; the previously referenced SWE2 §12 open point is resolved)
- Assessment: release for system verification (SYS5) — **yes**. All interaction
  scenarios, including the performance evidence (ITC-IAS-UC06-01-01), pass.
