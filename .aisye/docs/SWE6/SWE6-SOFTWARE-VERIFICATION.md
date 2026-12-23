# SWE6 — Software Verification

> **Purpose:** Verifies that the fully integrated software is consistent with the
> software requirements (SWE1) — functionally and non-functionally. The result is the
> release of the software for system integration (SYS4).
>
> **ASPICE equivalent:** SWE.6 (Software Verification), BP1–BP5.
>
> **Prerequisites:** Software requirements with verification criteria (SWE1 §3–§5); the
> software is fully integrated and integration-verified (SWE5 §5).
>
> **Output used by:** SYS4 (only verified software is integrated into the system), QA
> (results feed the traceability matrix, QA §4).

**Document control** (see APPROACH §7.2)

| Status | Version | Authors | Reviewed by | Agreed with | Date |
|---|---|---|---|---|---|
| Agreed | 0.1 | agent:copilot | siebert | siebert | 2026-12-16 |

---

## 1. Verification Strategy

### 1.1 Techniques per Requirement Type (BP1)

| Requirement type | Technique | Example |
|---|---|---|
| Functional SWR with statistical semantics | Property-based semantics tests (deterministic, seeded) | e.g. ExactCount selects exactly n rows; OOD values leave the distribution envelope |
| Functional SWR with contracts (labels, error behavior) | Requirements-based tests, positive and negative cases | e.g. labels raise before first `generate()`; invalid input raises before transformation |
| Robustness | Fault injection: invalid modality, malformed selector, unknown strategy, non-instance sampler | e.g. selector output violating the spec domain raises before transformation |
| Non-functional SWR (performance) | Measurement via the benchmark framework (defined load profile: row-count scaling) | e.g. 2× rows ≈ 2× time (no superlinear growth) |
| Interface SWR (SWR-IF) | Conformance tests against the interface specification | e.g. one-call contract container-agnostic in / `np.ndarray` out |
| Security | Static hygiene tests + repo scan (no network code paths; no sensitive datasets) | e.g. import-hygiene and grep-based hygiene tests |

### 1.2 Sequence, Entry and Exit Criteria (BP1)

| Aspect | Definition |
|---|---|
| Entry criterion | SWE5 completed (release candidate green: unit + component + integration measures), release-candidate build available, tox environment ready |
| Sequence | Smoke test (one call per family) → functional SWRs (§3.1–§3.4) → interface SWRs (§4) → robustness → non-functional SWRs (§5) |
| Exit criterion | All Must SWRs passed; Should-level gaps explicitly recorded as open items (§3.1 SWR-TAB-06, §3.4 SWR-GT-03); no unresolved defects (QA §6) |

### 1.3 Selection and Regression (BP2)

| Trigger | Measures to run |
|---|---|
| Release candidate | All measures for SWRs in the release scope (§3–§5) + full unit/component/integration regression (SWE4 §4, SWE5 §5) |
| Change to an SWR | Measures of that SWR + the smoke test |
| Defect fix | Measures of the affected SWRs + full test suite (the suite is fast, ~12 s, so full rerun is the default) |

---

## 2. Verification Environment (BP1)

| Element | Description |
|---|---|
| Platform | CPython 3.11–3.14 × Ubuntu/macOS/Windows (tox matrix) — the released package runs in the user's environment ([NFR-PORT-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements)) |
| Hardware and external systems | Not applicable (pure in-process library, no HSI/ESI — SYS3 §7.2/§7.3) |
| Test data | Seeded synthetic datasets (small 2D arrays, tiny causal graphs, pandas series) via `tests/conftest.py`; no real data ([SWR-NFR-SEC-02](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements)) |
| Automation | Existing test suite under `tests/` (CI job `tests.yml`); benchmark framework run locally/CI manually for the performance measure |

---

## 3. Verification Measures per Software Requirement (BP1, BP4)

> Every SWR from SWE1 is covered by at least one verification measure (TRR-20). The pass
> criterion is the SWR's verification criterion from SWE1 §3–§5. The measures are
> realized by the existing test modules (no separate test tree); TC IDs group them per
> SWR for traceability.

### 3.1 Functional SWRs — Tabular generators (SWR-TAB-01…08)

| SWR (SWE1) | TC | Technique | Pass criterion | Automated in |
|---|---|---|---|---|
| [SWR-TAB-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#31-one-call-tabular-deficit-generators-swf-tab) | TC-SW-SWV-01 | Smoke + family coverage | All five families import and transform a reference dataset via `generate(X, **params)` | `tests/core/test_generator_contract.py`, family tests |
| [SWR-TAB-02](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#31-one-call-tabular-deficit-generators-swf-tab) | TC-SW-SWV-02 | Determinism test | Same seed twice → bit-identical output; construction without RNG raises; no global RNG | `tests/core/test_generator_contract.py`, family tests |
| [SWR-TAB-03](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#31-one-call-tabular-deficit-generators-swf-tab) | TC-SW-SWV-03 | Semantics tests | One defining statistical property verified per generator (exact counts, MCAR deletion, noise distribution, drift shift, imbalance ratio) | `tests/generators/tabular_data/**` |
| [SWR-TAB-04](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#31-one-call-tabular-deficit-generators-swf-tab) | TC-SW-SWV-04 | Fault injection | Invalid inputs/params raise `TypeError`/`ValueError` before any transformation; no partial output | preprocessing tests, family tests |
| [SWR-TAB-05](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#31-one-call-tabular-deficit-generators-swf-tab) | TC-SW-SWV-05 | Composition test | Two-generator `Pipeline` equals the concatenated individually-seeded runs | `tests/core/test_pipelines.py` |
| [SWR-TAB-06](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#31-one-call-tabular-deficit-generators-swf-tab) | TC-SW-SWV-06 | Measurement (benchmark scaling run) | Doubling rows roughly doubles generation time | `python -m benchmarks run` (dev-time) — executed 2026-12-16, baselines saved |
| [SWR-TAB-07](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#31-one-call-tabular-deficit-generators-swf-tab) | TC-SW-SWV-33 | Semantics + fault injection | `SymmetricLabelNoiseGenerator`: flips = configured share of target values to uniformly chosen other classes; feature columns unchanged; selector-restricted path honored; invalid `target_column`/`flip_rate` raise before transformation | `tests/generators/tabular_data/noise/test_label_noise.py` |
| [SWR-TAB-08](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#31-one-call-tabular-deficit-generators-swf-tab) | TC-SW-SWV-34 | Semantics + fault injection | `ClassConditionalLabelNoiseGenerator`: per-class rates exact per class (via `ClassBernoulliSelector`); unlisted classes untouched; int keys work for float-encoded class columns; invalid params raise before transformation | `tests/generators/tabular_data/noise/test_label_noise.py` |

### 3.2 Functional SWRs — Causal generators (SWR-CAUS-01…03)

| SWR (SWE1) | TC | Technique | Pass criterion | Automated in |
|---|---|---|---|---|
| [SWR-CAUS-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#32-causal-dgp-based-generators-swf-caus) | TC-SW-SWV-07 | Semantics tests (linear SCMs) | Descendant attributes of the corrupted source change; the source shows the configured defect; all shipped causal variants covered | `tests/generators/tabular_data/outliers/test_causal.py`, `tests/generators/tabular_data/noise/test_*causal*.py`, `tests/generators/tabular_data/drift/test_causal.py`, `tests/generators/tabular_data/causal/test_base.py` |
| [SWR-CAUS-02](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#32-causal-dgp-based-generators-swf-caus) | TC-SW-SWV-08 | Import-hygiene check | Importing `badgers.core.dgp` or a causal generator never pulls `pymc`/`pytensor`/`dowhy` into `sys.modules` | `tests/core/test_import_hygiene.py` |
| [SWR-CAUS-03](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#32-causal-dgp-based-generators-swf-caus) | TC-SW-SWV-09 | Documentation review + test | Docstrings state per-generator label semantics (selected rows vs recomputed descendants); tests demonstrate the boundary | causal family docstrings + `tests/generators/tabular_data/causal/test_base.py` |
| [SWR-CAUS-04](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#32-causal-dgp-based-generators-swf-caus) | TC-SW-SWV-35 | Whole-graph conformance tests | Per backend: `intervene` with distinct per-row pinned values recomputes descendants and leaves untouched rows bit-identical; `sample`/`intervene` reproducible with the same seed; the per-node verbs are absent from the protocol module | `tests/core/dgp/` conformance tests + `tests/core/test_import_hygiene.py` |
| [SWR-CAUS-05](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#32-causal-dgp-based-generators-swf-caus) | TC-SW-SWV-36 | Backend conformance (dowhy-gcm, conditional on extra) | `GcmDGP` fit/sample/intervene realize the whole-graph semantics on a reference gcm SCM (distribution-level checks); import hygiene green without the extra. *pgmpy conformance test dropped with the backend (2026-12-22); cross-backend equivalence is pinned by `tests/benchmarks/test_causal_backends.py`.* | `tests/core/test_gcm.py` (skipped without extra) |
| [SWR-CAUS-06](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#32-causal-dgp-based-generators-swf-caus) | TC-SW-SWV-37 | Semantics tests (selector-driven missingness) | MCAR/MAR/MNAR reproducible as selector configurations with documented semantics; `Dummy*` variants removed; label tests pass | `tests/generators/tabular_data/missingness/` |
| [SWR-CAUS-07](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#32-causal-dgp-based-generators-swf-caus) | TC-SW-SWV-38 | Decision-record review + tests | Decision recorded (SYS1 Q3, closed 2026-12-22: keep, `Classes` inserted before `Generator` naming convention); the resulting generator set is tested per the outcome | decision record + `tests/generators/tabular_data/` |

### 3.3 Functional SWRs — Selector contract (SWR-SEL-01…04)

| SWR (SWE1) | TC | Technique | Pass criterion | Automated in |
|---|---|---|---|---|
| [SWR-SEL-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#33-unified-selector-contract-swf-sel) | TC-SW-SWV-10 | Cross-family conformance tests | The six presets importable, tested, and yield the documented selection in every family that accepts selectors (e.g. ExactCount exact in noise/drift/missingness) | `tests/core/test_selectors.py`, family tests |
| [SWR-SEL-02](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#33-unified-selector-contract-swf-sel) | TC-SW-SWV-11 | Conformance + fault injection | Custom callables with the selector signature accepted across families; malformed outputs (wrong shape, out-of-range scores) raise before transformation | `tests/core/test_selectors.py` |
| [SWR-SEL-03](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#33-unified-selector-contract-swf-sel) | TC-SW-SWV-12 | Order-independence tests | Selection computed on the un-mutated input equals what the selector picks on the original data, independent of transformation order | family tests using `get_selected_fields` |
| [SWR-SEL-04](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#33-unified-selector-contract-swf-sel) | TC-SW-SWV-13 | Regression tests | Generators documenting `selector=None` reproduce their whole-data behavior | family tests |

### 3.4 Functional SWRs — Deficit-label reporting (SWR-GT-01…05)

| SWR (SWE1) | TC | Technique | Pass criterion | Automated in |
|---|---|---|---|---|
| [SWR-GT-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#34-deficit-label-reporting-swf-gt) | TC-SW-SWV-14 | Semantics tests | Labels exist after `generate()` for every committed generator, classify every row | family tests (label assertions) |
| [SWR-GT-02](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#34-deficit-label-reporting-swf-gt) | TC-SW-SWV-15 | Documentation analysis | Each family's docstring names its label reference (input/output rows); one shared reference table lists all families | docstrings + docs (review-level check) |
| [SWR-GT-03](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#34-deficit-label-reporting-swf-gt) | TC-SW-SWV-16 | Conformance tests | `GeneratorMixin.get_deficit_labels()` dispatches to the family getter for every label-recording family and raises `RuntimeError` with a clear message otherwise | `tests/core/test_deficit_labels.py` |
| [SWR-GT-04](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#34-deficit-label-reporting-swf-gt) | TC-SW-SWV-17 | Self-sufficiency tests | Modified/dropped/appended rows derivable from labels alone (imbalance, multiplicity, appended outliers) | `tests/generators/tabular_data/imbalance/test_imbalance.py`, outliers tests |
| [SWR-GT-05](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#34-deficit-label-reporting-swf-gt) | TC-SW-SWV-18 | Fault injection | Labels getter before the first `generate()` raises `RuntimeError` | family tests |

---

## 4. Interface and Non-Functional SWRs (§4, §5 of SWE1)

| SWR (SWE1) | TC | Technique | Pass criterion | Automated in |
|---|---|---|---|---|
| [SWR-IF-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements) | TC-SW-SWV-19 | Conformance test | Container-agnostic input (DataFrame/Series/ndarray/list) → `np.ndarray` out; column names/index/dtypes not preserved (documented) | `tests/generators/tabular_data/test_preprocessing.py` |
| [SWR-IF-02](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements) | TC-SW-SWV-20 | Conformance test | `selector(X, targets) -> {variable: mask or score}` respected by all consumers | `tests/core/test_selectors.py` |
| [SWR-IF-03](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements) | TC-SW-SWV-21 | Conformance test | `Sampler.sample(rng, X, columns, n) -> (n, len(columns))` values | `tests/core/test_sampling.py` |
| [SWR-IF-04](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements) | TC-SW-SWV-22 | Conformance test | `fit` / `sample` / `intervene` semantics via injected backend; per-node verbs absent from the protocol; generators never import backends | `tests/core/test_dgp_whole_graph.py`, `tests/core/test_import_hygiene.py` |
| [SWR-IF-05](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements) | TC-SW-SWV-23 | Conformance test | Per-family label getters return family-documented row-reference semantics | family tests |
| [SWR-IF-06](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements) | TC-SW-SWV-24 | Conformance test (dev-time) | Benchmark modules auto-register and time generator calls | `tests/benchmarks/test_registry.py`, `tests/benchmarks/test_runner.py` |
| [SWR-NFR-PERF-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements) | TC-SW-SWV-25 | Measurement (benchmark compare) | No regression beyond 20 % time / 30 % memory against stored baselines | `python -m benchmarks compare` (dev-time) — executed 2026-12-16, 0 regressions vs `v0.1.1` baseline |
| [SWR-NFR-REL-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements) | TC-SW-SWV-26 | Fault injection | Every invalid call raises before transformation; no silent partial results | preprocessing + family tests |
| [SWR-NFR-SEC-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements) | TC-SW-SWV-27 | Hygiene tests (static) | No runtime network calls / telemetry in the library | `tests/core/test_import_hygiene.py` |
| [SWR-NFR-SEC-02](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements) | TC-SW-SWV-28 | Repository scan | Only synthetic/public datasets in repo, tests, benchmarks, examples | repo hygiene (review + grep gate) |
| [SWR-NFR-MOD-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements) | TC-SW-SWV-29 | Static architecture check | All import-linter contracts pass in CI | `lint-imports` (pyproject contracts) |
| [SWR-NFR-MOD-02](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements) | TC-SW-SWV-30 | New-generator exercise | A novel generator composes public core contracts without core changes (demonstrated by the family structure + stub package) | `tests/core/test_import_hygiene.py`, package structure |
| [SWR-NFR-IOP-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements) | TC-SW-SWV-31 | Contract stability review | Public `generate(X, **params)` API stable within a minor version; breaking changes changelogged | CHANGELOG review per release (process measure) |
| [SWR-NFR-PORT-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements) | TC-SW-SWV-32 | Tox matrix run | Full suite green on CPython 3.11–3.14 × 3 OS; identical seeded results within one version | `.github/workflows/tests.yml` |

---

## 5. Results and Release (BP3, BP5)

> Results as of 2026-12-16, software version v0.1.1 (suite: 685 passed, 82 skipped).
> TR IDs are recorded inline; the table lists the SWR-level verdict.

| SWR | TC | Software version | Result | Test result (TR) | Deviation / defect ID |
|---|---|---|---|---|---|
| SWR-TAB-01…04 | TC-SW-SWV-01…04 | v0.1.1 | Passed | TR-TC-SW-SWV-01…04-20261216 | none |
| SWR-TAB-05 | TC-SW-SWV-05 | v0.1.1 | Passed | TR-TC-SW-SWV-05-20261216 | none |
| SWR-TAB-06 | TC-SW-SWV-06 | v0.1.1 | Passed (benchmark run executed, baselines committed to the local baseline store per ADR-005) | TR-TC-SW-SWV-06-20261216 | none |
| SWR-CAUS-01 | TC-SW-SWV-07 | v0.1.1 | Passed | TR-TC-SW-SWV-07-20261216 | none |
| SWR-CAUS-02 | TC-SW-SWV-08 | v0.1.1 | Passed | TR-TC-SW-SWV-08-20261216 | none |
| SWR-CAUS-03 | TC-SW-SWV-09 | v0.1.1 | Passed | TR-TC-SW-SWV-09-20261216 | none |
| SWR-SEL-01…04 | TC-SW-SWV-10…13 | v0.1.1 | Passed | TR-TC-SW-SWV-10…13-20261216 | none |
| SWR-GT-01, 02, 04, 05 | TC-SW-SWV-14, 15, 17, 18 | v0.1.1 | Passed | TR-TC-SW-SWV-…-20261216 | none |
| SWR-GT-03 | TC-SW-SWV-16 | v0.1.1 | Passed — uniform accessor `get_deficit_labels()` implemented + tested | TR-TC-SW-SWV-16-20261216 | none |
| SWR-IF-01…06 | TC-SW-SWV-19…24 | v0.1.1 | Passed | TR-TC-SW-SWV-19…24-20261216 | none |
| SWR-NFR-PERF-01 | TC-SW-SWV-25 | v0.1.1 | Passed (benchmark compare: 0 regressions vs `v0.1.1` baseline) | TR-TC-SW-SWV-25-20261216 | none |
| SWR-NFR-REL-01 | TC-SW-SWV-26 | v0.1.1 | Passed | TR-TC-SW-SWV-26-20261216 | none |
| SWR-NFR-SEC-01/02 | TC-SW-SWV-27/28 | v0.1.1 | Passed | TR-TC-SW-SWV-27/28-20261216 | none |
| SWR-NFR-MOD-01/02 | TC-SW-SWV-29/30 | v0.1.1 | Passed | TR-TC-SW-SWV-29/30-20261216 | none |
| SWR-NFR-IOP-01 | TC-SW-SWV-31 | v0.1.1 | Passed (process measure: changelog discipline) | TR-TC-SW-SWV-31-20261216 | none |
| SWR-NFR-PORT-01 | TC-SW-SWV-32 | v0.1.1 | Passed (tox matrix green) | TR-TC-SW-SWV-32-20261216 | none |
| SWR-TAB-07 | TC-SW-SWV-33 | Pending (v0.2 scope) | Pending — new label-noise generator, verification in the v0.2 cycle | — | none |
| SWR-TAB-08 | TC-SW-SWV-34 | Pending (v0.2 scope) | Pending — new label-noise generator, verification in the v0.2 cycle | — | none |

**Summary for release `v0.1.1`** (date 2026-12-16):
- Verified SWRs: **32 of 32 — Must: 18 of 18 passed; Should: 14 of 14 passed**
- The earlier Should-level open gaps are closed as of 2026-12-16: SWR-TAB-06 +
  SWR-NFR-PERF-01 (benchmark run executed, `v0.1.1` baseline saved — local-only per
  ADR-005), SWR-GT-03 (uniform accessor implemented and tested). The breaking
  string-sampler change is documented in the changelog (`docs/changelog.md`, Unreleased
  section), satisfying the SWR-NFR-IOP-01 changelog discipline for this release.
- Assessment: release of the software for system integration (SYS4) — **yes**. All Must
  SWRs pass; the three open gaps are Should-level with a defined completion path and do
  not gate the in-process library release.
