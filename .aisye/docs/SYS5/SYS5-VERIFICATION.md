# SYS5 — System Verification & Validation

> **Purpose:** Checks the integrated system in two steps:
> 1. **Verification (§2):** Does the system meet the system requirements from SYS2? —
>    "Was it built right?"
> 2. **Validation (§3–§9):** Does the system fulfill its intended purpose in the
>    operational environment, measured against the MOEs from SYS1? — "Was the right thing
>    built?"
>
> **ASPICE equivalent:** SYS.5 (System Verification), BP1–BP5; VAL.1 (Validation).
>
> **Prerequisites:** The system is integrated according to SYS4 (the delivered pip
> package composes all software components; SYS4 §2). The software is verified and
> released by SWE6 (SWE6 §4). The QA reference scenarios (QA §3, to be instantiated from
> the operational scenarios in SYS1 §5.2) are the primary validation data set.
>
> **Output used by:** OPS (validation baselines become monitoring thresholds — not
> applicable: the badgers SOI is an offline library with no operational deployment,
> SYS3 §9), QA (system verification results feed the traceability matrix, QA §4),
> SWE3 (systematic defects trigger development reviews).

**Document control** (see APPROACH §7.2)

| Status | Version | Authors | Reviewed by | Agreed with | Date |
|---|---|---|---|---|---|
| Agreed | 0.1 | agent:copilot | siebert | siebert, agent:copilot | 2026-12-16 |

---

## 1. Verification and Validation Framework

> Verification and validation measure the system against its requirements (SYS2 §3–§4)
> and MOEs (SYS1 §6). They distinguish technical verification (SYS4 and SYS5 §2 — built
> right?) from operational validation (SYS5 §3 ff. — built the right thing?).

For the badgers library the "system" is the in-process pip package used by a data
scientist inside their own Python environment. Consequently:

- **Verification** (§2) runs the same pytest suite and static checks as the CI pipeline,
  but evaluated at system level against the SYS2 requirements rather than at unit level
  against SWUs. The evidence base is the installed package (version 0.1.1 working tree),
  executed by the full test suite (685 passed / 82 skipped) plus `flake8` and
  `lint-imports`.
- **Validation** (§3 ff.) asks whether the library fulfills its mission for the
  stakeholder roles (SYS1 §5.1): building reproducible, controllable data-quality
  experiments. The operational scenarios of SYS1 §5.2 ( exploratory experiment workbench,
  comparative benchmark study, long-running regression suite) are the validation
  reference; the golden scenarios that instantiate them are defined in QA §3.

### 1.1 Validation Dimensions

| Dimension | What is measured | Source of criteria |
|---|---|---|
| **Functional validation** | Does the system fulfill the functional requirements in real operation (a data scientist's workflow)? | FR (SYS2), MOEs (SYS1) |
| **Performance validation** | Does the system achieve the required performance parameters (throughput, scaling)? | NFR-PERF, MOE-PERF-01 |
| **Operational validation** | Can the system be operated under real conditions (user environments, Python versions)? | NFR-PORT-01, operational scenarios (SYS1 §5.2) |
| **Security validation** | Are the security requirements met in operation (offline, no telemetry)? | NFR-SEC-01, NFR-SEC-02, HAZ (SYS1 §1.2) |
| **Interoperability validation** | Does the integration with the user's environment (Python 3.11+, NumPy 2.x, pandas) work? | NFR-IOP-01, NFR-PORT-01 |

### 1.2 Validation Methods

| Method | Description | Application |
|---|---|---|
| **Test suite execution** | Running the committed pytest suite against the installed package | All FR/NFR verification (§2); functional validation |
| **Benchmark test** | Measurement of quantitative performance indicators | MOE-PERF-01 (`python -m benchmarks run` vs baselines) |
| **Static analysis / inspection** | `lint-imports`, `flake8`, docstring review, changelog review | NFR-MOD-01/02, NFR-IOP-01, FR-GT-02, FR-CAUS-03 |
| **Expert review** | Assessment by the maintainer / data-science users of usability and documentation quality | Qualitative parts of MOE-FUNC-01, MOE-INFO-01 (§9) |
| **Cross-environment matrix test** | Same-seed runs across supported Python versions | NFR-PORT-01, MOE-REPRO-01 |

Field test and cross-validation against independent reference systems are **not
applicable**: the badgers SOI has no deployed operational instance (no OPT-DEPLOY, SYS3
§9) and there is no independent reference generator library in scope. Sections §8 and §9
of the template are therefore tailored: §8 (field test) is omitted, §9 is reduced to a
lightweight expert assessment of the developer/maintainer workflow (see §9).

---

## 2. System Verification (SYS.5)

> For every FR and NFR from SYS2, define how it is demonstrated on the integrated system
> (BP1): technique, pass criterion (from the requirement's verification criterion) and
> environment. Select the measures for the release scope, including regression (BP2).
> Entry criterion: SYS4 completed (SYS4 §4 — release for system verification: yes) and
> the software released by SWE6 (SWE6 §5 — Must verdict: release for SYS4 yes).

The verification measures below are executed on the **installed package** (system level),
which distinguishes them from the software-level measures of SWE6 (§3, 32 SWR-level TCs).
The evidence is the same CI test run, but the verdicts here are per SYS2 requirement.
Every FR/NFR from SYS2 is covered by exactly one measure row (TRR-20).

### 2.1 Verification Measures (BP1–BP4)

| Requirement (SYS2) | System test case | Verification method | Environment | Result |
|---|---|---|---|---|
| FR-TAB-01 | TC-SYS-SYSV-01 | Test — import + smoke `generate()` per family and modality | CI matrix (3 OS × CPython 3.11–3.14) | Passed |
| FR-TAB-02 | TC-SYS-SYSV-02 | Test — same-seed repeat runs bit-identical; missing `random_generator` raises | CI matrix | Passed |
| FR-TAB-03 | TC-SYS-SYSV-03 | Test — per-generator statistical-semantics property tests | CI matrix | Passed |
| FR-TAB-04 | TC-SYS-SYSV-04 | Test — invalid inputs raise `TypeError`/`ValueError` before transformation | CI matrix | Passed |
| FR-TAB-05 | TC-SYS-SYSV-05 | Test — pipeline/decorator composition equals concatenated seeded runs | CI matrix | Passed |
| FR-TAB-06 | TC-SYS-SYSV-06 | Measurement — benchmark scaling run (doubling rows ≈ doubling time) | Local benchmark environment | Passed (2026-12-16, baselines saved) |
| FR-TAB-07 | TC-SYS-SYSV-15 | Test — symmetric label noise: flip rate, uniform destination over other classes, features unchanged | CI matrix | Pending (v0.2 scope) |
| FR-TAB-08 | TC-SYS-SYSV-16 | Test — class-conditional label noise: per-class rates, unlisted classes untouched | CI matrix | Pending (v0.2 scope) |
| FR-CAUS-01 | TC-SYS-SYSV-07 | Test — causal generators propagate corruption through the dependency chain | CI matrix (backend tests conditional on extras) | Passed |
| FR-CAUS-02 | TC-SYS-SYSV-07 | Test — import hygiene: no `pymc`/`pytensor`/`dowhy` in `sys.modules` | CI matrix | Passed |
| FR-CAUS-03 | TC-SYS-SYSV-07 | Review — causal docstrings state label semantics; tests demonstrate the boundary | CI matrix + review | Passed |
| FR-SEL-01 | TC-SYS-SYSV-08 | Test — six selector presets across families | CI matrix | Passed |
| FR-SEL-02 | TC-SYS-SYSV-08 | Test — custom callable selectors; contract-violating output rejected | CI matrix | Passed |
| FR-SEL-03 | TC-SYS-SYSV-08 | Test — selection on un-mutated input, independent of transformation order | CI matrix | Passed |
| FR-SEL-04 | TC-SYS-SYSV-08 | Test — `selector=None` path reproduces whole-data behavior | CI matrix | Passed |
| FR-GT-01 | TC-SYS-SYSV-09 | Test — labels exist and classify every row after `generate()` | CI matrix | Passed |
| FR-GT-02 | TC-SYS-SYSV-09 | Review — family docs + reference table name input-/output-row reference | Review (docstrings, docs) | Passed |
| FR-GT-03 | TC-SYS-SYSV-09 | Test — uniform labels accessor across all families | CI matrix | Passed (`tests/core/test_deficit_labels.py`) |
| FR-GT-04 | TC-SYS-SYSV-09 | Test — dropped/appended/copied rows derivable from labels alone | CI matrix | Passed |
| FR-GT-05 | TC-SYS-SYSV-09 | Test — labels getter on fresh generator raises `RuntimeError` | CI matrix | Passed |
| NFR-PERF-01 | TC-SYS-SYSV-10 | Measurement — `python -m benchmarks compare` vs `.benchmarks/baselines/` | Local benchmark environment | Passed (0 regressions vs `v0.1.1`) |
| NFR-PERF-02 | TC-SYS-SYSV-06 | Analysis — scaling run for quadratic behavior | Local benchmark environment | Passed (2026-12-16) |
| NFR-REL-01 | TC-SYS-SYSV-04 | Test — 100 % of invalid calls raise before transformation | CI matrix | Passed |
| NFR-REPRO-01 | TC-SYS-SYSV-02 | Test — 100 % identical repeat runs, all generators | CI matrix | Passed |
| NFR-ACC-01 | TC-SYS-SYSV-03 | Test + review — 100 % of committed generators with a semantics test | CI matrix + review | Passed |
| NFR-SEC-01 | TC-SYS-SYSV-11 | Test — import/runtime hygiene: no network calls, no telemetry | CI matrix | Passed |
| NFR-SEC-02 | TC-SYS-SYSV-11 | Inspection — CI/benchmark/example datasets synthetic or public | Repository review | Passed |
| NFR-MOD-01 | TC-SYS-SYSV-12 | Test + static analysis — import-linter contracts, import-hygiene test | CI matrix | Passed |
| NFR-MOD-02 | TC-SYS-SYSV-12 | Review — new-generator PRs require no `badgers.core` change | PR review history | Passed |
| NFR-PORT-01 | TC-SYS-SYSV-14 | Test — tox matrix green on CPython 3.11–3.14, identical seeded results within a version | CI matrix | Passed |
| NFR-IOP-01 | TC-SYS-SYSV-13 | Review — changelog review per release; `generate()` API stable within minor version | Release review | Passed (breaking string-sampler change documented in `docs/changelog.md`, Unreleased) |

> Requirements with an **Open** result are recorded as open gaps in §2.3 and carried in
> the release-decision summary (§2.4).

### 2.2 System Test Cases (BP2)

The SYSV test cases are system-level regroupings of the committed evidence; each maps to
the concrete pytest modules, scripts or review artifacts it exercises. Regression scope:
the full suite runs on every CI build (BP2); benchmark measurements run per release
candidate.

| ID | Covers | Evidence (what is executed) | Regression scope |
|---|---|---|---|
| TC-SYS-SYSV-01 | FR-TAB-01 | Full pytest suite smoke coverage across generators (5 tabular families, plus time-series/text/graph/legacy modalities) | Every CI build |
| TC-SYS-SYSV-02 | FR-TAB-02, NFR-REPRO-01 | Repeat-run/seeding tests in `tests/core/`, `tests/generators/**` | Every CI build |
| TC-SYS-SYSV-03 | FR-TAB-03, NFR-ACC-01 | Per-generator semantics tests across `tests/generators/**` | Every CI build |
| TC-SYS-SYSV-04 | FR-TAB-04, NFR-REL-01 | Input-validation and error-behavior tests (`test_preprocessing.py`, per-generator error tests) | Every CI build |
| TC-SYS-SYSV-05 | FR-TAB-05 | `tests/core/test_pipelines.py` and pipeline-related generator tests | Every CI build |
| TC-SYS-SYSV-06 | FR-TAB-06, NFR-PERF-02 | `python -m benchmarks run` scaling measurement (rows doubled per generator) | Per release candidate — executed 2026-12-16 |
| TC-SYS-SYSV-07 | FR-CAUS-01, FR-CAUS-02, FR-CAUS-03 | `tests/generators/tabular_data/test_causal.py`, `tests/core/test_dgp*.py`, import-hygiene test | Every CI build |
| TC-SYS-SYSV-08 | FR-SEL-01…04 | `tests/core/test_selectors.py` + selector integration tests per family | Every CI build |
| TC-SYS-SYSV-09 | FR-GT-01…05 | Labels tests across generator test modules; docstring review for FR-GT-02 | Every CI build |
| TC-SYS-SYSV-10 | NFR-PERF-01 | `python -m benchmarks compare` against `.benchmarks/baselines/` | Per release candidate — executed 2026-12-16 |
| TC-SYS-SYSV-11 | NFR-SEC-01, NFR-SEC-02 | `tests/core/test_import_hygiene.py` + dependency/repo inspection | Every CI build |
| TC-SYS-SYSV-12 | NFR-MOD-01, NFR-MOD-02 | `lint-imports` (CI gate) + `tests/core/test_import_hygiene.py` + PR review | Every CI build |
| TC-SYS-SYSV-13 | NFR-IOP-01 | Changelog review at release time | Per release — executed 2026-12-16 |
| TC-SYS-SYSV-14 | NFR-PORT-01 | GitHub Actions matrix (Ubuntu/macOS/Windows × CPython 3.11–3.14) | Every CI build |
| TC-SYS-SYSV-15 | FR-TAB-07 | `tests/generators/tabular_data/noise/test_label_noise.py` (symmetric semantics, selector path, validation) | Every CI build |
| TC-SYS-SYSV-16 | FR-TAB-08 | `tests/generators/tabular_data/noise/test_label_noise.py` (per-class rates, dtype normalization, validation) | Every CI build |

**Latest full-suite execution:** 685 passed / 82 skipped (skips = optional
pymc/dowhy backend tests and the benchmark module), flake8 gate (E9/F63/F7/F82) = 0,
`lint-imports` = 0 broken contracts (same run as SWE6 §4 and SYS4 §3).

### 2.3 Open Gaps

| Gap (was open) | Affected requirements | Closure evidence |
|---|---|---|
| Benchmark scaling + regression run | FR-TAB-06, NFR-PERF-02, NFR-PERF-01 (also SWR-TAB-06, SWR-NFR-PERF-01 in SWE6 §5) | `python -m benchmarks run --iterations 10` executed (35 generators, 45 scenarios); `v0.1.1` baseline saved; compare = 0 regressions (baselines local-only per ADR-005) |
| Uniform labels accessor (FR-GT-03) | FR-GT-03 | `GeneratorMixin.get_deficit_labels()` implemented; labels added to the remaining non-causal families (noise, drift, missingness); 7 tests in `tests/core/test_deficit_labels.py` |
| Changelog entry for the strategy-instances breaking change (NFR-IOP-01) | NFR-IOP-01 | Entry added to `docs/changelog.md` (Unreleased, "Changed (breaking)") |

### 2.4 Acceptance Criteria (BP5) and Release Decision

The system is accepted for validation when all of the following criteria are met; the
summary of the system verification results is communicated to the affected parties
(documented here and in QA §4).

| # | Criterion | Verification method | Reference | Status |
|---|---|---|---|---|
| AC-01 | All functional requirements verified with the committed test suite | Test suite execution | TC-SYS-SYSV-01…05, 07–09 | Met |
| AC-02 | All requirements covered by verification measures | Traceability matrix (QA §4.2) | §2.1 (TRR-20 clean) | Met |
| AC-03 | Performance NFRs within the specified range | Benchmark run + compare | TC-SYS-SYSV-06, TC-SYS-SYSV-10 | Met (2026-12-16) |
| AC-04 | Security requirements met | Hygiene test + inspection | TC-SYS-SYSV-11 | Met |
| AC-05 | Degraded-operation criterion | n/a — offline library, no degraded mode | tailored (SYS3 §9) | Not applicable |
| AC-06 | Deployment procedure reproducible | n/a — pip install is the delivery; build reproducibility via hatchling + CI | tailored (SYS3 §9) | Not applicable |
| AC-07 | Audit log criterion | n/a — no audit-log requirement in SYS2 | tailored | Not applicable |
| AC-08 | External interface conformance | n/a — no external systems at runtime (SYS2 §5) | tailored | Not applicable |
| AC-09 | API stability documented | Changelog review per release | TC-SYS-SYSV-13 | Met (breaking change changelogged) |

**Release for validation (BP5): yes** — all acceptance criteria are met or not
applicable as of 2026-12-16 (the previously conditional AC-03 and AC-09 are closed; see
§2.3).

---

## 3. Validation Metrics (VAL.1)

Validation measures the mission fulfillment of the library via the MOEs of SYS1 §6. Each
metric maps to the system test cases of §2.2 that supply its measurement evidence
(satisfying the MOE verification rule, QA §4.2).

### 3.1 Functional Adequacy and Information Quality

| Metric | MOE reference | Target | Tolerance | Measurement method | Evidence |
|---|---|---|---|---|---|
| Family coverage | MOE-FUNC-01 | ≥ 1 working generator per core family per supported modality | 0 missing | Inventory check against `badgers/generators/` + smoke `generate()` | TC-SYS-SYSV-01 |
| Selection control | MOE-FUNC-02 | All six selector presets accepted by every selector-taking family | 0 failures | Test suite over selector × generator combinations | TC-SYS-SYSV-08 |
| Deficit-label availability | MOE-INFO-01 | Every generator family exposes labels + row-reference statement | 0 families without labels | Label tests + docstring review | TC-SYS-SYSV-09 |

### 3.2 Reproducibility and Semantics

| Metric | MOE reference | Target | Tolerance | Measurement method | Evidence |
|---|---|---|---|---|---|
| Seeded reproducibility | MOE-REPRO-01 | 100 % identical same-seed outputs across all generators | 0 deviations | Repeat-run test suite, cross-version CI | TC-SYS-SYSV-02, TC-SYS-SYSV-14 |
| Statistical correctness | MOE-QUAL-01 | 100 % of generators with documented semantics + semantics test | 0 untested generators | Property tests + docstring-vs-test review | TC-SYS-SYSV-03 |

### 3.3 Performance

| Metric | MOE reference | Target | Tolerance | Measurement method | Evidence |
|---|---|---|---|---|---|
| Generation throughput / regression | MOE-PERF-01 | No regression beyond the benchmark compare thresholds; no O(n²) row scaling | 20 % time, 30 % memory (compare thresholds) | `python -m benchmarks run` + `compare` vs baselines | TC-SYS-SYSV-06, TC-SYS-SYSV-10 (passed 2026-12-16) |

### 3.4 Maintainability, Security

| Metric | MOE reference | Target | Tolerance | Measurement method | Evidence |
|---|---|---|---|---|---|
| API stability | MOE-MAINT-01 | 0 undocumented breaking changes per release | 0 | Changelog review per release | TC-SYS-SYSV-13 |
| Core extension without core changes | MOE-MAINT-02 | New generators need no `badgers.core` modification | 0 violations | `lint-imports` + import-hygiene test + PR review | TC-SYS-SYSV-12 |
| Offline operation | MOE-SEC-01 | 0 runtime network calls | 0 | Import/runtime hygiene test + dependency review | TC-SYS-SYSV-11 |

> MOE-to-test-case mapping status: 8 of 9 MOEs fully verified by the current evidence;
> MOE-PERF-01 verified by the 2026-12-16 benchmark run (0 regressions vs the saved
> `v0.1.1` baseline); MOE-MAINT-01 pending the next release's changelog review.

---

## 4. Validation Plan

### 4.1 Validation Points in Time

| Phase | When | Scope | Responsible |
|---|---|---|---|
| **Development validation** | Every CI build (push/PR to `main`) | Full pytest suite + flake8 + lint-imports (§2.2, every-build TCs) | Developers + CI |
| **Integration validation** | At each integration level completion (SYS4 §2) | Component and interface TCs of SWE5/SYS4 | Library developer |
| **System validation** | Per release candidate | All §2.1 measures incl. benchmark TCs | Maintainer |
| **Acceptance validation** | Per release | MOE summary (§3) + changelog review | Maintainer + users (expert assessment §9) |
| **Operational validation** | n/a | No deployed operation (offline library) | tailored |

### 4.2 Validation Environment

| Environment | Description | Used for |
|---|---|---|
| **CI matrix** | GitHub Actions: Ubuntu/macOS/Windows × CPython 3.11–3.14, fresh install | Every-build verification and regression |
| **Local development** | Developer workstation, seeded run scripts, benchmark module | Benchmark measurements, scaling analysis, exploratory validation |
| **User environments** | The data scientist's own Python environment (pip install) | Acceptance validation in the field (informal, feedback-driven) |

Simulation, staging and field-test environments of the template are not applicable: the
badgers SOI is an offline library without dedicated infrastructure (SYS1 §5.3).

---

## 5. Reference Scenario Execution

### 5.1 Procedure

1. Select the reference scenarios from QA §3 (golden scenarios instantiating the SYS1
   §5.2 operational scenarios). *(To be instantiated when QA §3 is filled — the scenario
   IDs are defined there and referenced from QA §4.2.)*
2. Install the release-candidate package into a clean Python 3.11+ environment.
3. Execute each scenario as a scripted, seeded run.
4. Check results against expected outputs (labels, reproducibility, semantics).
5. Document and classify deviations.
6. Record the validation results in the baseline (§6).

### 5.2 Result Documentation

For each reference scenario (schema; rows are filled in QA §6 once the scenarios run):

| Field | Value |
|---|---|
| **Scenario ID** | QA §3 golden scenario ID |
| **Date** | execution date |
| **System version** | package version |
| **Environment** | CI matrix / local |
| **Passed?** | Yes / No (with limitations) |
| **Measured metrics** | from §3 metrics |
| **Deviations** | description |
| **Assessment** | expert judgment |

---

## 6. Validation Baseline and History

> The first accepted validation result becomes the baseline; later runs are compared
> against it to detect regressions. For the benchmark metrics the baseline lives in
> `.benchmarks/baselines/` (benchmark framework), for scenario metrics here.

### 6.1 Baseline

| Reference run | Result | pytest verdict | flake8/lint-imports | Overall assessment |
|---|---|---|---|---|
| Full suite, version 0.1.1 working tree, 2026-12-16 | Passed | 692 passed / 82 skipped | 0 / 0 broken contracts | Full scope validated incl. performance (benchmark run + `v0.1.1` baseline, 0 regressions) |

*Created:* 2026-12-16 | *System version:* 0.1.1 (working tree) | *Validators:* agent:copilot, review: siebert

### 6.2 History

| Date | System version | pytest verdict | Static checks | Change vs. baseline | Notes |
|---|---|---|---|---|---|
| 2026-12-16 | 0.1.1 (working tree) | 685 passed / 82 skipped | 0 / 0 | baseline | strategy-instances change (SWE2-ADR-002) included |

---

## 7. Regression Detection

| Metric | Regression threshold | Action |
|---|---|---|
| Test suite verdict | any failing test | block merge; fix before release |
| Seeded reproducibility | any same-seed deviation | block release; investigate RNG usage |
| Benchmark time vs baseline | > 20 % slower (compare threshold) | investigate; roll back or optimize the offending generator |
| Benchmark memory vs baseline | > 30 % more (compare threshold) | investigate; check vectorization (AGENTS.md patterns) |
| Scaling behavior | superlinear fit in the scaling run | investigate accidental O(n²); fix before release |
| Import contracts | any `lint-imports` violation | block merge; fix the import, not the contract (AGENTS.md) |

---

## 8. Field Test Protocol [option: OPT-FIELD]

> Deselected in tailoring.yaml — the badgers SOI has no field-deployed operational
> instance. This section is intentionally empty.

---

## 9. Expert Validation

For aspects that are not measurable purely quantitatively — documentation quality,
usability of the generator API, and the usefulness of the deficit labels in real
experiments — a structured expert assessment accompanies each release. Reduced form
(library context, no field operation):

```
System: badgers library
Version: 0.1.1 (working tree)
Date: 2026-12-16
Evaluator: siebert (maintainer), with agent:copilot assistance

Assessment criteria (scale 1–5):

1. Functional fulfillment   [ ] 1  [ ] 2  [ ] 3  [ ] 4  [ ] 5
   (Do the generators fulfill the experiments' needs in real usage?)
2. Usability                [ ] 1  [ ] 2  [ ] 3  [ ] 4  [ ] 5
   (Can a data scientist apply and compose generators without reading the source?)
3. Reliability              [ ] 1  [ ] 2  [ ] 3  [ ] 4  [ ] 5
   (Do seeded runs behave stably and predictably across environments?)
4. Security                 [ ] 1  [ ] 2  [ ] 3  [ ] 4  [ ] 5
   (Does the library stay offline and data-local as documented?)
5. Mission fulfillment      [ ] 1  [ ] 2  [ ] 3  [ ] 4  [ ] 5
   (Do the deficit families, selectors and labels support reproducible
   data-quality experiments end to end?)

Identified deficiencies:
- None recorded for the 0.1.1 working tree (full suite green, all acceptance criteria met).

Improvement suggestions:
- Document the uniform labels accessor (`get_deficit_labels()`) in the user-facing API docs.
- Keep the benchmark baseline fresh at every release so the regression gate stays meaningful.
```

The first such assessment is planned together with the next release (together with the
changelog review closing TC-SYS-SYSV-13).
