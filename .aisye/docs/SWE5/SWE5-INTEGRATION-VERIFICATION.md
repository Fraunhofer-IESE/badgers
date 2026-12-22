# SWE5 — Software Component Verification & Integration Verification

> **Purpose:** Verifies that the software components are consistent with the software
> architecture (SWE2), integrates the software elements step by step up to the fully
> integrated software, and verifies that the integrated elements are consistent with the
> architecture and the detailed design.
>
> **Tailoring:** whole document [option: OPT-MULTI-SWC] — not selected (tailoring.yaml):
> the software ships as one pip package. The document is nevertheless kept because
> TRR-22 (component + interface verification) applies regardless of packaging: the "SWCs"
> below are the architectural components of SWE2 §6, integrated in-process.
>
> **ASPICE equivalent:** SWE.5 (Software Component Verification and Integration
> Verification), BP1–BP7.
>
> **Prerequisites:** Software architecture with components (SWE2 §6), flows (SWE2 §4) and
> interfaces (SWE2 §7); the units of the involved components are verified (SWE4 §4).
>
> **Output used by:** SWE6 (the fully integrated software is the object of verification),
> QA (results feed the traceability matrix, QA §4).

**Document control** (see APPROACH §7.2)

| Status | Version | Authors | Reviewed by | Agreed with | Date |
|---|---|---|---|---|---|
| Agreed | 0.1 | agent:copilot | siebert | siebert | 2026-12-16 |

---

## 1. Integration Strategy

### 1.1 Integration Sequence and Preconditions (BP1, BP4)

Integration is bottom-up over the layered architecture (SWE2 §3): contracts first,
backends next, generator families, then the whole package; the benchmark framework
consumes the finished package. Continuous integration is the strategy — every commit runs
the measures below (SWE3 §3); the preconditions are checked per build.

| Step | Integrated components | Precondition | Integration verification |
|---|---|---|---|
| 1 | `SWC-CORE-SEL`, `SWC-CORE-SMP`, `SWC-CORE-DGP` on `SWC-CORE-BASE` (contracts together) | Units verified (SWE4 §4) | TC-CORE-COMP-01, TC-SW-INT-01 |
| 2 | + `SWC-DGP-BE` (backend injection into the DGP mixin) | Step 1 passed | TC-SW-INT-02 |
| 3 | + `SWC-GEN-TAB` (tabular families composing selector, sampler, DGP) | Step 2 passed | TC-GEN-TAB-COMP-01, TC-SW-INT-03 |
| 4 | + `SWC-GEN-MOD` (other modalities on the same contracts) | Step 3 passed | TC-GEN-MOD-COMP-01 |
| 5 | Complete software | Steps 1–4 passed | TC-SW-INT-04, TC-SW-INT-05 |

### 1.2 Selection of Measures and Regression (BP3)

| Trigger | Measures to run |
|---|---|
| Change to a component | Component verification of that component (§3) + integration steps containing it (§4) |
| Change to an interface (SWE2 §7) | All measures verifying that interface (§3, §4) — e.g. a selector-contract change reruns TC-CORE-COMP-01 and TC-SW-INT-03/04 |
| Release candidate | All measures in this document + SWE4 full suite |

---

## 2. Verification Infrastructure and Environment (BP1, BP2)

| Element | Tool / location | Purpose |
|---|---|---|
| Integration environment | pytest in the tox matrix (py3.11–3.14 × 3 OS), every commit | All components run in-process; no containers (SYS3 §9) |
| Simulated neighbors | Fakes/stubs instead of real backends (`DGP` subclass with a stub DGP; `AlwaysSelector` as trivial selector) | Isolation for contract tests without heavy extras |
| Test data | Seeded synthetic data via `tests/conftest.py` fixtures (rng fixture, small 2D arrays, tiny causal graphs) | Reproducible inputs; no real datasets ([SWR-NFR-SEC-02](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements)) |
| Measurement and checking tools | import-linter (`lint-imports`), `tests/core/test_import_hygiene.py` | Architecture compliance ([SWE2-ADR-003](../SWE2/ADR/SWE2-ADR-003_architecture_enforcement.md)); the integration-level replacement for a message-schema validator |
| Benchmark suite | `python -m benchmarks` (dev-time; run locally/CI manually) | Timing evidence for flows ([SWR-NFR-PERF-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements)) |

---

## 3. Component Verification (BP2, BP5)

> Behavior at the interfaces of each SWC against SWE2 — not internal unit logic (SWE4).
> Every SWC has at least one component verification measure (TRR-22).

| TC | TP | Component | Verified behavior / interface | Technique | Pass criterion |
|---|---|---|---|---|---|
| TC-CORE-COMP-01 | TP-CORE-COMP | `SWC-CORE-SEL` | Selector interface at the component boundary: presets + arbitrary callables produce specs consumable by generators ([SWR-IF-02](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements)) | Contract test (protocol class + presets) | Spec keys = declared targets; values in [0, 1]; callable selectors accepted |
| TC-CORE-SMP-COMP-01 | TP-CORE-SMP-COMP | `SWC-CORE-SMP` | Sampler interface: any strategy instance responds to `sample(rng, X, columns, n)` with correctly shaped values ([SWR-IF-03](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements)) | Contract test over all strategy classes | Shape `(n, len(columns))`; values within each strategy's defined envelope |
| TC-CORE-DGP-COMP-01 | TP-CORE-DGP-COMP | `SWC-CORE-DGP` + `SWC-DGP-BE` | DGP interface pair: mixin ↔ backend protocol calls ([SWR-IF-04](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements)) with stub and real backends | Contract test (stub DGP; real backends skipped without extras) | Same node fitting/response behavior through any backend conforming to the protocol |
| TC-GEN-TAB-COMP-01 | TP-GEN-TAB-COMP | `SWC-GEN-TAB` | Tabular generator family behavior at the public boundary: `generate(X, **params) -> Xt` per family semantics ([SWR-IF-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements), [SWR-IF-05](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements)) | Family semantics tests (statistical behavior, labels, shapes) | Output shape/masks per family; label getters consistent with the last call; invalid params raise |
| TC-GEN-MOD-COMP-01 | TP-GEN-MOD-COMP | `SWC-GEN-MOD` | Non-tabular generator behavior at the public boundary (modality-native containers) | Family semantics tests | Same one-call contract on series/graph/text containers |
| TC-BENCH-COMP-01 | TP-BENCH-COMP | `SWC-BENCH` | Benchmark framework consumes the library as a user would ([SWR-IF-06](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements)): run + compare | CLI + registry tests over real generator modules | Registered suite executes; compare produces pass/fail verdicts |

### 4. Integration Verification (BP1, BP4)

> For each integration step (§1.1): data flow, interaction, shared interpretation of the
> interface data. Every interface from SWE2 §7 is covered (TRR-22).

| TC | Step (§1.1) | Involved components | Flow / interface (SWE2) | Aspect | Pass criterion |
|---|---|---|---|---|---|
| TC-SW-INT-01 | 1 | `SWC-CORE-BASE` + the three contract SWCs | Contract composition: base types/registries usable by selectors, samplers, DGP (SWE2 §3 diagram) | Data flow | Contract units compose without circular imports; `utils` helpers reachable from all three |
| TC-SW-INT-02 | 2 | `SWC-CORE-DGP`, `SWC-DGP-BE` | Backend injection: mixin uses the injected backend, never imports it ([SWR-IF-04](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements)) | Shared interface interpretation | Fitting through the injected backend reproduces node semantics; generators stay backend-blind |
| TC-SW-INT-03 | 3 | `SWC-GEN-TAB` + contracts | Flow 1 (SWE2 §4.1): direct tabular generation select → inject → label ([SWR-IF-02](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements), [SWR-IF-03](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements)) | End-to-end data flow across components | Selection on un-mutated input; synthesized values land exactly in the selected cells; labels consistent |
| TC-SW-INT-04 | 5 | `SWC-GEN-TAB`, `SWC-GEN-MOD`, contracts | Flow 2 (SWE2 §4.2): causal generation fit → select parent → inject → propagate | End-to-end causal propagation | Deficit injected at a parent node propagates to descendants; child nodes re-simulated via the backend |
| TC-SW-INT-05 | 5 | Complete software | Pipeline chaining across modalities (SWE2 §4, `Pipeline`) | Whole-software composition | A tabular → time-series chain produces a single consistent `np.ndarray`; label state per family preserved |

### 4.1 Integration Test Pattern

```
TC-SW-INT-03: Direct tabular generation across components
  - Integration step: 3 (generator + selector + sampler + base)
  - Involved components: SWC-GEN-TAB, SWC-CORE-SEL, SWC-CORE-SMP, SWC-CORE-BASE
  - Input: seeded (60, 3) array; CountSelector(count=10); ZScoreSampler()
  - Expected output: (70, 3) array; appended 10 rows carry sampler values in the
    selected cells; get_outliers_labels() marks exactly the appended rows
  - Verified interfaces / requirements: SWR-IF-01, SWR-IF-02, SWR-IF-03, SWR-IF-05
  - Automated in: tests/generators/tabular_data/outliers/test_outliers.py
```

---

## 5. Results and Status (BP4, BP5, BP7)

> Results as of 2026-12-16, software version v0.1.1 (full suite: 685 passed, 82 skipped).
> The component and integration measures are realized by the existing semantics and
> contract tests — no separate test tree was needed; the interface measures ride on the
> same test modules as SWE4 with component-level objective.

| TC | Date | Software version | Result | Test result (TR) | Deviation / defect ID |
|---|---|---|---|---|---|
| TC-CORE-COMP-01 | 2026-12-16 | v0.1.1 | Passed | TR-TC-CORE-COMP-01-20261216 | none |
| TC-CORE-SMP-COMP-01 | 2026-12-16 | v0.1.1 | Passed | TR-TC-CORE-SMP-COMP-01-20261216 | none |
| TC-CORE-DGP-COMP-01 | 2026-12-16 | v0.1.1 | Passed (stubs; real backends skipped without extras) | TR-TC-CORE-DGP-COMP-01-20261216 | none |
| TC-GEN-TAB-COMP-01 | 2026-12-16 | v0.1.1 | Passed | TR-TC-GEN-TAB-COMP-01-20261216 | none |
| TC-GEN-MOD-COMP-01 | 2026-12-16 | v0.1.1 | Passed (image/geolocated stubs excluded) | TR-TC-GEN-MOD-COMP-01-20261216 | none |
| TC-BENCH-COMP-01 | 2026-12-16 | v0.1.1 | Passed | TR-TC-BENCH-COMP-01-20261216 | none |
| TC-SW-INT-01 | 2026-12-16 | v0.1.1 | Passed | TR-TC-SW-INT-01-20261216 | none |
| TC-SW-INT-02 | 2026-12-16 | v0.1.1 | Passed | TR-TC-SW-INT-02-20261216 | none |
| TC-SW-INT-03 | 2026-12-16 | v0.1.1 | Passed | TR-TC-SW-INT-03-20261216 | none |
| TC-SW-INT-04 | 2026-12-16 | v0.1.1 | Passed | TR-TC-SW-INT-04-20261216 | none |
| TC-SW-INT-05 | 2026-12-16 | v0.1.1 | Passed | TR-TC-SW-INT-05-20261216 | none |

**Summary for release `v0.1.1`** (date 2026-12-16):
- Verified components: 8 of 8 (stubs excluded by design; backend pair conditional on extras);
  completed integration steps: 5 of 5
- Open findings: none recorded at component/integration level (QA §6)
- Assessment: release for software verification (SWE6) — **yes**. All component behaviors
  and all six internal call contracts (SWE2 §7) are covered by at least one measure
  (TRR-22); timing evidence for [SWR-TAB-06](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#31-one-call-tabular-deficit-generators-swf-tab)
  comes from the benchmark suite (run locally/CI — see SWE2 §12 open point).
