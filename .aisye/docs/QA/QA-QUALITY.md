# QA — Quality Assurance & Test Strategy

> **Purpose:** Defines how quality is assured across all phases: the review strategy, the
> overall verification strategy with its levels and the test plan register, the reference
> scenarios (golden scenarios), the consolidated traceability matrix, regression testing
> and defect management. The verification measures themselves are specified at their
> level (SWE4, SWE5, SWE6, SYS4, SYS5).
>
> **ASPICE relation:** SUP.1 (Quality Assurance); SUP.9 (Problem Resolution Management)
> for defect management (§6).
>
> **Prerequisites:** SYS2 requirements (FR, NFR) and SWE1 software requirements define the
> verification basis. The SYS3 subsystem decomposition and the SWE2 software architecture
> define the test objects.
>
> **Output used by:** SWE4–SWE6, SYS4, SYS5 (verification levels, test plans, review
> checklists), SYS5 (reference scenarios are the verification and validation data set),
> OPS (defect classification — OPS is deselected; §6 remains the record).

**Document control** (see APPROACH §7.2)

| Status | Version | Authors | Reviewed by | Agreed with | Date |
|---|---|---|---|---|---|
| Agreed | 0.1 | agent:copilot | siebert | siebert, agent:copilot | 2026-12-16 |

---

## 1. Review Strategy

### 1.1 Design Review (Before Implementation)

Run before development of each subsystem starts. Goal: detect design defects before they
turn into code. For the badgers library this maps to the architecture documentation chain
(SYS3, SWE2) being reviewed and agreed before implementation work derived from it.

**Checklist — architecture & subsystem design** (applied to SYS3 §5–§7 and SWE2 §6–§7;
status of the actual application in italics):

- [x] The subsystem responsibility is clear and limited to one task — *one SWC per SYE,
      single-responsibility allocation in SWE2 §9*
- [x] Input/output interfaces are fully specified — *six internal call contracts in
      SWE2 §7.1*
- [x] Requirements (FR, NFR) are allocated to the subsystem (TRR-08) — *SYS3 §11.1,
      SWE2 §9*
- [x] Error and edge cases are considered in the design — *fail-fast convention
      (SWE3 §4), error-behavior tests*
- [x] Architecture decisions are documented as ADRs — *SWE2-ADR-001…003, SYS3 ADR*
- [x] Security requirements (NFR-SEC) are addressed in the design — *offline-only
      design, import hygiene (SWE2 §11, SYS5 §2.1)*
- [ ] Independent review by a person not the author — *not applicable: OPT-CRITICAL is
      deselected; reviews are done by the project owner (siebert) with the agent*

Design reviews performed: SYS3 and SWE2 reviewed and Agreed by siebert (2026-12-16).

### 1.2 Code Review (Before Merge)

Code review is the PR review process on the GitHub repository; the agent implements, the
maintainer reviews and merges. The checklist is the review guideline.

**Checklist — code review** (tailored to the project's conventions, SWE3 §4):

- [x] Coding standards followed (SWE3 §4) — *vectorized NumPy, instances-only strategy
      parameters, fail-fast, no global RNG*
- [x] Explicit error handling — no silent swallowing of exceptions — *flake8 gate
      E9/F63/F7/F82 in CI*
- [x] No secrets or hard-coded configuration values — *nothing sensitive in the repo*
- [x] No `print()` debug output in production code — *no logging/print in the library
      core (offline, library-grade)*
- [x] Every new unit has at least one unit verification measure (SWE4 §3) — *SWU↔test
      mapping in SWE4 §3*
- [x] Interface contracts are validated (input validation) — *input conversion and
      validation tests (`test_preprocessing.py`)*
- [x] Resources are released correctly (RAII / context managers) — *no resources to
      hold: the library allocates arrays only; no file handles, connections or locks*
- [x] Logging is structured and contains relevant context information — *tailored: the
      library does not log at runtime; errors raise exceptions with context*

---

## 2. Verification Strategy

### 2.1 Verification Levels

| Level | ASPICE | What is verified | Verification basis | Specified in | Environment | Location |
|---|---|---|---|---|---|---|
| Unit verification | SWE.4 | Individual units: functions, classes, algorithms per SWC | SWE3 §2 (detailed design) | SWE4 | Mock environment (CI) | `tests/core/`, `tests/generators/**`, `tests/benchmarks/` |
| Component verification | SWE.5 | Behavior of each of the 8 SWCs as an integrated whole | SWE2 §6 | SWE5 §3 | CI | same suite, component-level TCs |
| Software integration verification | SWE.5 | Interaction of the integrated components across the six ISI contracts | SWE2 §4, §7 | SWE5 §4 | CI | same suite, interface-level TCs |
| Software verification | SWE.6 | Integrated software against the software requirements | SWE1 (SWR) | SWE6 | CI matrix + dev-time benchmarks | full `pytest` run + `python -m benchmarks` |
| System integration verification | SYS.4 | Composition of the SWCs into the delivered package per interaction scenario (IAS) | SYS3 §6–§7 | SYS4 | CI | same suite, ITC-level TCs |
| System verification | SYS.5 | End-to-end flows against FR/NFR with reference scenarios | SYS2 | SYS5 §2 | CI matrix + dev-time benchmarks | full `pytest` run + benchmarks |
| Validation / acceptance | VAL.1 | MOEs; changelog review; expert assessment | SYS1 §6 (MOEs) | SYS5 §3 ff. | user environments | release process |

> OPT-MULTI-SWC and OPT-HW/EXT/DEPLOY are deselected; the component/integration and
> system-integration levels are nevertheless kept (approach-optional documents, TRR-19/22
> apply) because the package is composed of 8 software components whose interaction must
> be verified (SWE5, SYS4 tailoring notes).

### 2.2 Test Plan Register

Test plans bundle the verification measures for one test object on one verification
level; TC IDs are derived from them. The register lists the TPs actually defined in the
level documents.

| TP | Test object | Level (§2.1) | Verification basis | Location |
|---|---|---|---|---|
| TP-CORE-BASE-UNIT | `SWC-CORE-BASE` | Unit (SWE4 §3.1) | SWE3 §2 | `tests/core/`, `tests/generators/*/test_preprocessing.py` |
| TP-CORE-SEL-UNIT | `SWC-CORE-SEL` | Unit (SWE4 §3.2) | SWE3 §2 | `tests/core/test_selectors.py` |
| TP-CORE-SMP-UNIT | `SWC-CORE-SMP` | Unit (SWE4 §3.3) | SWE3 §2 | `tests/core/test_sampling.py` |
| TP-CORE-DGP-UNIT | `SWC-CORE-DGP` | Unit (SWE4 §3.4) | SWE3 §2 | `tests/core/test_dgp.py`, `test_dgp_edits.py`, `test_causal_graph.py` |
| TP-DGP-BE-UNIT | `SWC-DGP-BE` | Unit (SWE4 §3.5) | SWE3 §2 | `tests/generators/tabular_data/causal/` (pymc/dowhy extras, conditional) |
| TP-GEN-TAB-UNIT | `SWC-GEN-TAB` | Unit (SWE4 §3.6) | SWE3 §2 | `tests/generators/tabular_data/**` |
| TP-GEN-MOD-UNIT | `SWC-GEN-MOD` | Unit (SWE4 §3.7) | SWE3 §2 | `tests/generators/time_series/`, `text/`, `graph/`, `images/`, `geolocated/` |
| TP-BENCH-UNIT | `SWC-BENCH` | Unit (SWE4 §3.8) | SWE3 §2 | `tests/benchmarks/` |
| TP-CORE-COMP etc. (one TP per SWC, named in SWE5 §3) | each SWC | Component (SWE5 §3) | SWE2 §6 | one component-level TC per SWC |
| TP-SW-INT (SWE5 §4) | Software | Software integration (SWE5 §4) | SWE2 §4, §7 | five interface TCs covering the six ISI contracts |
| TP-SW-SWV | Software | Software verification (SWE6) | SWE1 SWRs | full suite + benchmark framework, TC-SW-SWV-01…32 |
| TP-SYS-SYSV | System | System verification (SYS5 §2) | SYS2 FRs/NFRs | TC-SYS-SYSV-01…14 |

---

## 3. Reference Scenarios (Golden Scenarios)

> Reference scenarios are the primary quality gate for system-level verification. Each
> scenario defines a realistic end-to-end interaction with known-good expected results.
>
> For the badgers library a golden scenario is a scripted, seeded usage pattern of the
> library (no deployed system, no runtime services). They are **not stored as separate
> JSON files**; each is realized by the named test cases and benchmark runs listed under
> "Realized by" — the existing committed suite is the scenario execution. This is the
> documented tailoring of the template's `tests/golden/` storage to the single-suite
> test architecture (SWE3 §3).

### 3.1 Reference Scenario Format

The template's JSON format is kept as the specification schema for scenarios that later
move into `tests/golden/`; the scenarios below are specified in table form with the same
content (input, expected results, covered requirements).

### 3.2 Reference Scenario Set

| ID | Scenario type | Description | Realized by | Covered requirements | Status |
|---|---|---|---|---|---|
| GS-01 | Happy path | A data scientist generates a full deficit experiment: loads a reference dataset, applies one generator from each of the five tabular families with seeded RNG, reads the deficit labels, trains a model on the augmented data | TC-SYS-SYSV-01, TC-SYS-SYSV-09 (family smoke + labels), SWE5 §3 component TCs | FR-TAB-01, FR-GT-01, NFR-REPRO-01 | Executed by every CI run — Passed |
| GS-02 | Edge case | Selector-driven experiment: ExactCount/Class/TopQuantile selections on datasets with edge characteristics (constant columns, single class, extreme quantiles, empty selection result) | TC-SYS-SYSV-08, TC-SYS-SYSV-04 | FR-SEL-01…04, FR-TAB-04 | Executed by every CI run — Passed |
| GS-03 | Error case | Misuse handling: wrong modality input, invalid parameter values, selector output violating the contract, labels requested before `generate()` — each rejected with a clear error, no partial output | TC-SYS-SYSV-04, TC-SYS-SYSV-09 | FR-TAB-04, FR-SEL-02, FR-GT-05, NFR-REL-01 | Executed by every CI run — Passed |
| GS-04 | Load / stress | Benchmark loop: repeated generation over row-scaled datasets, timings recorded, compared against stored baselines for regression and for linear row scaling | TC-SYS-SYSV-06, TC-SYS-SYSV-10 (`python -m benchmarks run` / `compare`) | FR-TAB-06, NFR-PERF-01, NFR-PERF-02, MOE-PERF-01 | Executed and passed (2026-12-16): run + compare, 0 regressions vs the saved `v0.1.1` baseline (local-only per ADR-005) |
| GS-05 | Degraded operation | Not applicable as a separate scenario: the library has no degraded mode; degradation behavior equals the error behavior of GS-03 (fail-fast with clear errors, no silent partial results) | covered by TC-SYS-SYSV-04 | NFR-REL-01 | Tailored — covered by GS-03 |

Scenario → operational-scenario mapping (SYS1 §5.2): GS-01/GS-02 map to the exploratory
experiment workbench and the comparative benchmark study; GS-03 maps to robustness of
both; GS-04 maps to the long-running regression suite scenario.

---

## 4. Coverage and Traceability

### 4.1 Requirements Coverage

Consolidates the verification measures from SWE4–SWE6 and SYS5. Every test case
references at least one FR, NFR, SWR, SWU or MOE (TRR-17); every SWR is covered by at
least one software verification measure (SWE6 §3, TRR-20); every FR/NFR by a system
measure (SYS5 §2.1, TRR-20).

Consolidated status per level (details in the level documents):

| Level | TCs | Verified artifacts | Status |
|---|---|---|---|
| Unit (SWE4 §3) | 33 (9 TPs) | 29 SWUs | Passed (80 TCs n/a: stub, backend pair conditional on extras) |
| Component + integration (SWE5) | 6 COMP + 5 INT | 8 SWCs + 6 ISI contracts | Passed |
| Software (SWE6 §3–§4) | 32 SWV | 32 SWRs | 32 Passed (the previously open SWR-TAB-06, SWR-NFR-PERF-01, SWR-GT-03 were closed on 2026-12-16; all Should-level) |
| System integration (SYS4 §3) | 7 ITCs | 6 IAS scenarios (+ UC05-01 via SWE6) | 7 ITCs passed (the UC06 benchmark evidence was produced 2026-12-16, run + compare, 0 regressions vs `v0.1.1`) |
| System (SYS5 §2) | 14 SYSV | 18 FRs + 9 NFRs | 14 Passed (the previously open TC-SYS-SYSV-06/09/10/13 were closed on 2026-12-16: benchmark run + `v0.1.1` baseline, uniform accessor implemented and tested, changelog entry added) |

System-level coverage table (SYS5 measures, consolidated):

| Test case | Test plan | Verified artifact(s) | Level | Status |
|---|---|---|---|---|
| TC-SYS-SYSV-01 | TP-SYS-SYSV | FR-TAB-01 | System verification | Passed |
| TC-SYS-SYSV-02 | TP-SYS-SYSV | FR-TAB-02, NFR-REPRO-01 | System verification | Passed |
| TC-SYS-SYSV-03 | TP-SYS-SYSV | FR-TAB-03, NFR-ACC-01 | System verification | Passed |
| TC-SYS-SYSV-04 | TP-SYS-SYSV | FR-TAB-04, NFR-REL-01 | System verification | Passed |
| TC-SYS-SYSV-05 | TP-SYS-SYSV | FR-TAB-05 | System verification | Passed |
| TC-SYS-SYSV-06 | TP-SYS-SYSV | FR-TAB-06, NFR-PERF-02 | System verification | **Open** (benchmark run) |
| TC-SYS-SYSV-07 | TP-SYS-SYSV | FR-CAUS-01…03 | System verification | Passed |
| TC-SYS-SYSV-08 | TP-SYS-SYSV | FR-SEL-01…04 | System verification | Passed |
| TC-SYS-SYSV-09 | TP-SYS-SYSV | FR-GT-01…05 | System verification | Passed (FR-GT-03 closed 2026-12-16) |
| TC-SYS-SYSV-10 | TP-SYS-SYSV | NFR-PERF-01 | System verification | **Open** (benchmark compare) |
| TC-SYS-SYSV-11 | TP-SYS-SYSV | NFR-SEC-01, NFR-SEC-02 | System verification | Passed |
| TC-SYS-SYSV-12 | TP-SYS-SYSV | NFR-MOD-01, NFR-MOD-02 | System verification | Passed |
| TC-SYS-SYSV-13 | TP-SYS-SYSV | NFR-IOP-01 | System verification | Passed (breaking change changelogged) |
| TC-SYS-SYSV-14 | TP-SYS-SYSV | NFR-PORT-01 | System verification | Passed |

### 4.2 Traceability Matrix

End-to-end chain per MOE (SYS1 §6). The formerly open MOE-PERF-01 was verified by the
2026-12-16 benchmark run; MOE-MAINT-01 closes at each release's changelog review
(next: v0.1.2).

| MOE (SYS1) | FR / NFR (SYS2) | SYE (SYS3) | SWR (SWE1) | SWC (SWE2) | TC | TR |
|---|---|---|---|---|---|---|
| MOE-FUNC-01 | FR-TAB-01, FR-TAB-07, FR-TAB-08 | SYE-GEN-TAB | SWR-TAB-01, SWR-TAB-07, SWR-TAB-08 | SWC-GEN-TAB | TC-SW-SWV-01, TC-SW-SWV-33, TC-SW-SWV-34, TC-SYS-SYSV-01, TC-SYS-SYSV-15, TC-SYS-SYSV-16 | TR-TC-SW-SWV-01-20261216; label-noise TCs pending (v0.2 scope) |
| MOE-FUNC-02 | FR-SEL-01 | SYE-CORE-SEL | SWR-SEL-01 | SWC-CORE-SEL | TC-SW-SWV-10, TC-SYS-SYSV-08 | TR-TC-SW-SWV-10-20261216 |
| MOE-INFO-01 | FR-GT-01, FR-GT-02 | SYE-GEN-TAB | SWR-GT-01, SWR-GT-02 | SWC-GEN-TAB | TC-SW-SWV-14, TC-SW-SWV-15, TC-SYS-SYSV-09 | TR-TC-SW-SWV-14-20261216 |
| MOE-REPRO-01 | FR-TAB-02, NFR-REPRO-01 | SYE-CORE-BASE | SWR-TAB-02 | SWC-CORE-BASE | TC-SW-SWV-02, TC-SYS-SYSV-02 | TR-TC-SW-SWV-02-20261216 |
| MOE-QUAL-01 | FR-TAB-03, NFR-ACC-01 | SYE-GEN-TAB | SWR-TAB-03 | SWC-GEN-TAB | TC-SW-SWV-03, TC-SYS-SYSV-03 | TR-TC-SW-SWV-03-20261216 |
| MOE-PERF-01 | FR-TAB-06, NFR-PERF-01, NFR-PERF-02 | SYE-BENCH | SWR-TAB-06, SWR-NFR-PERF-01 | SWC-BENCH | TC-SW-SWV-06, TC-SW-SWV-25, TC-SYS-SYSV-06, TC-SYS-SYSV-10, GS-04 | TR-TC-SYS-SYSV-06-20261216, TR-TC-SYS-SYSV-10-20261216 |
| MOE-MAINT-01 | NFR-IOP-01 | SYE-CORE-BASE | SWR-NFR-IOP-01 | SWC-CORE-BASE | TC-SW-SWV-31, TC-SYS-SYSV-13 | TR-TC-SW-SWV-31-20261216 (breaking change changelogged in `docs/changelog.md`, Unreleased) |
| MOE-MAINT-02 | NFR-MOD-01, NFR-MOD-02 | SYE-CORE-BASE | SWR-NFR-MOD-01, SWR-NFR-MOD-02 | SWC-CORE-BASE | TC-SW-SWV-29, TC-SW-SWV-30, TC-SYS-SYSV-12 | TR-TC-SW-SWV-29-20261216 |
| MOE-SEC-01 | NFR-SEC-01, NFR-SEC-02 | SYE-CORE-BASE | SWR-NFR-SEC-01, SWR-NFR-SEC-02 | SWC-CORE-BASE | TC-SW-SWV-27, TC-SW-SWV-28, TC-SYS-SYSV-11 | TR-TC-SW-SWV-27-20261216 |

---

## 5. Regression Testing

> Relevant verification measures must be repeated after every code or configuration
> change. Each level document defines its regression selection (SWE4 §1.2, SWE5 §1.2,
> SWE6 §1.3, SYS4 §1); this section gives the overall rules.

### 5.1 Regression Triggers

| Type of change | Scope |
|---|---|
| New generator / family | Unit tests of the new generator + full suite in CI (the suite is fast, ~12 s — full re-run is the default regression) |
| Change to a core contract (selector, sampler, DGP, decorator) | Full suite + `lint-imports` — all generators depend on the contracts |
| Change to a strategy class | That strategy's unit tests + all generators using it (SWE5 COMP/INT TCs) |
| Benchmark framework change | `tests/benchmarks/` + a fresh benchmark run to re-baseline |
| Dependency update | Full tox matrix (all supported Python versions) + import-hygiene tests |
| Release candidate | Complete reference scenario set (GS-01–GS-05) + benchmark compare against baselines |

### 5.2 Automated Regression

```bash
# Run the complete test suite (CI-safe)
pytest -v tests

# Static checks (CI gates)
flake8 badgers tests --count --select=E9,F63,F7,F82 --show-source --statistics
lint-imports

# Benchmark measurements (release candidates, dev-time)
python -m benchmarks run --iterations 10
python -m benchmarks compare
```

CI executes the full pytest suite, flake8 and lint-imports on every push/PR to `main`
(GitHub Actions matrix: Ubuntu/macOS/Windows × CPython 3.11–3.14). Benchmark runs are
executed manually per release candidate (latest: 2026-12-16, `v0.1.1` baseline saved).

---

## 6. Defect Management

### 6.1 Defect Classification

| Severity | Definition | Response |
|---|---|---|
| P1 — Critical | Library unusable for a core family; silent wrong results (violates NFR-REPRO-01/NFR-ACC-01) | Immediate fix; release blocker |
| P2 — High | Core function impaired; workaround available | Fix before next release |
| P3 — Medium | Non-critical function impaired (e.g. a Should-level gap) | Fix in the next release cycle |
| P4 — Low | Cosmetic defect; documentation | Backlog |

### 6.2 Defect Log

No defects have been recorded to date (version 0.1.1 working tree, 2026-12-16): the full
suite passes (692 passed / 82 skipped) and no failing behavior has been observed in the
verification chain. The former open items (benchmark evidence, uniform labels accessor,
changelog entry) were all closed on 2026-12-16 (SWE6 §5, SYS4 §3, SYS5 §2.3) — they were
planned work, not defects.

| DEF | Observed vs. expected | Detected by | Affected requirement | Affected element | Severity | Status |
|---|---|---|---|---|---|---|
| — | none recorded | — | — | — | — | — |

> When a defect is found, record it here with an ID, its detection source and the
> affected requirement and element (TRR-25). If the GitHub issue tracker is used, keep
> this table as a link list to the issues.
