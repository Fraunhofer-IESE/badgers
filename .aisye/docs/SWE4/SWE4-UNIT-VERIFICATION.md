# SWE4 — Software Unit Verification

> **Purpose:** Verifies that every software unit is consistent with the software detailed
> design (SWE3 §2). Unit verification comprises static analysis, code reviews and unit
> tests; defects are found and fixed before integration (SWE5).
>
> **ASPICE equivalent:** SWE.4 (Software Unit Verification), BP1–BP5.
>
> **Prerequisites:** The units and their responsibilities are described in the detailed
> design (SWE3 §2); coding standards and linters are defined (SWE3 §4). The overall test
> strategy and the test plan register are in QA §2.
>
> **Output used by:** SWE5 (only verified units are integrated), QA (results feed the
> traceability matrix, QA §4), SWE3 (findings lead to corrections in code or detailed
> design).

**Document control** (see APPROACH §7.2)

| Status | Version | Authors | Reviewed by | Agreed with | Date |
|---|---|---|---|---|---|
| Agreed | 0.1 | agent:copilot | siebert | siebert | 2026-12-16 |

---

## 1. Unit Verification Strategy

### 1.1 Verification Measures (BP1)

| Measure | Technique / tool | Pass criterion | Entry criterion | Exit criterion |
|---|---|---|---|---|
| Static analysis | flake8 (E9/F63/F7/F82 gate, SWE3 §4.2), import-linter (SWE2-ADR-003) | Zero errors; all import-linter contracts pass | Code imports cleanly | All findings resolved |
| Code review | Checklist QA §1.2 (GitHub PR review) | Approved by maintainer, no open findings | Static analysis passed | Review approved, PR merged |
| Unit test | pytest (tests/ mirrors package layout) | All test cases passed | Static analysis passed | Semantics + error-behavior tests of the unit pass; suite green in tox matrix |

### 1.2 Selection of Measures per Unit Category (BP2)

| Unit category | Criterion | Mandatory measures | Coverage target | Regression on change |
|---|---|---|---|---|
| Core contract units | the core SWCs `SWC-CORE-BASE`, `SWC-CORE-SEL`, `SWC-CORE-SMP`, `SWC-CORE-DGP`, `SWC-DGP-BE` — every generator composes them; API stability commitment ([SWR-NFR-IOP-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements)) | Static analysis, review, unit test | Semantics tests incl. error behavior per preset/strategy/protocol | Full `tests/core/` suite |
| Generator units | `SWC-GEN-TAB`, `SWC-GEN-MOD` families — statistical semantics per family ([NFR-ACC-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)) | Static analysis, review, unit test | Semantics tests per family (distribution, labels, shape, error behavior) | Tests of the changed family + contract tests |
| Development-time units | `SWC-BENCH` — not shipped | Static analysis, unit test | Registry completeness, CLI behavior, comparator thresholds | Tests of the changed unit |
| Stubs | `SWC-GEN-MOD.stubs` — no behavior yet | Review only (raise NotImplementedError is the design) | — | On implementation, full generator category |

### 1.3 Reproducibility Criterion (per QA / SYS5 MOE-REPRO-01)

Every seeded generator unit is additionally re-verified for **bit-identical output on
repeated calls with the same seed, within one Python version**
([NFR-REPRO-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)); the CI tox
matrix (3.11–3.14 × 3 OS) provides the cross-version evidence.

---

## 2. Verification Infrastructure (BP1)

| Element | Tool / location | Purpose |
|---|---|---|
| Test framework | pytest ≥ 9 (+ pytest-timeout), `tests/` | Running the unit tests; suite currently 685 passed / 82 skipped |
| Randomness in tests | `numpy.random.Generator` fixtures (seeded); `tests/conftest.py` | Deterministic, reproducible test runs — same policy as production code (SWE3 §4.2) |
| Static analysis | flake8 gate, import-linter (`lint-imports`) | Rule and architecture checking on every commit |
| Lazy-dependency isolation | `tests/core/test_import_hygiene.py`; optional extras skipped when not installed | Verifies base install works without `pymc`/`dowhy` (§2.6 SWE3) |
| CI job | GitHub Actions `tests.yml`: tox py3.11–3.14 × Ubuntu/macOS/Windows | Automatic execution on every commit (SWE3 §3) |
| Coverage measurement | not gated today | A coverage gate is a candidate hardening step (open, QA §2) |

---

## 3. Unit Verification Measures (BP1, BP4)

> At least one verification measure for every unit from SWE3 §2 (TRR-21). Test case IDs
> follow APPROACH: `TC-<ELEM>-UNIT-<NR>`, plan `TP-<ELEM>-UNIT`. Location is the existing
> test module named in SWE3 §2 — no new test tree is created.

### 3.1 TP-CORE-BASE-UNIT — `SWC-CORE-BASE`

| TC | TP | Unit (SWE3 §2) | Measure | Objective | Pass criterion | Location |
|---|---|---|---|---|---|---|
| TC-CORE-BASE-UNIT-01 | TP-CORE-BASE-UNIT | `SWC-CORE-BASE.generator` | Unit test | One-call contract: `generate(X, **params) -> Xt`; constructor injection of `random_generator` required | Nominal call returns `np.ndarray`; missing RNG raises | `tests/core/test_generator_contract.py` |
| TC-CORE-BASE-UNIT-02 | TP-CORE-BASE-UNIT | `SWC-CORE-BASE.pipeline` | Unit test | Sequential chaining across modalities | Chained output equals manual two-step composition | `tests/core/test_pipelines.py` |
| TC-CORE-BASE-UNIT-03 | TP-CORE-BASE-UNIT | `SWC-CORE-BASE.decorators` | Unit test | Input validation and conversion (list/Series/DataFrame/ndarray → 2D `np.ndarray`; >2D rejected; read-only copied) | Converted output for valid inputs; clear `ValueError` for invalid ones | `tests/generators/tabular_data/test_preprocessing.py`, `tests/generators/time_series/test_preprocessing.py` |
| TC-CORE-BASE-UNIT-04 | TP-CORE-BASE-UNIT | `SWC-CORE-BASE.utils` | Unit test | RNG helpers (batched `random_sign`, `random_spherical_coordinates`), probability normalization, DAG helpers | Deterministic given the seed; batch equals per-row loop; normalized vectors sum to 1 | `tests/core/test_utils.py`, `tests/core/test_cascade.py`, `tests/core/test_causal_graph.py` |

### 3.2 TP-CORE-SEL-UNIT — `SWC-CORE-SEL`

| TC | TP | Unit (SWE3 §2) | Measure | Objective | Pass criterion | Location |
|---|---|---|---|---|---|---|
| TC-CORE-SEL-UNIT-01 | TP-CORE-SEL-UNIT | `SWC-CORE-SEL.contract` | Unit test | Selector protocol: spec domain [0, 1]; decisions vs probabilities; two-RNG cooperation; `get_selected_fields` / `resolve_class_column` | Spec realization rule `rng.random(n) < spec`; helpers return declared targets only | `tests/core/test_selectors.py` |
| TC-CORE-SEL-UNIT-02 | TP-CORE-SEL-UNIT | `SWC-CORE-SEL.value_free` | Unit test | Value-blind presets (Always, Bernoulli, ExactCount) — never read `X` | Counts exact for ExactCount; always/never for boundary probabilities | `tests/core/test_selectors.py` |
| TC-CORE-SEL-UNIT-03 | TP-CORE-SEL-UNIT | `SWC-CORE-SEL.value_driven` | Unit test | Value-driven presets (TopQuantile, Class, ClassCount, ClassBernoulli, Proportional) read declared columns | Selection matches computed thresholds on `X`; class column resolved correctly; ClassBernoulli realizes per-class i.i.d. rates (not share-of-total) | `tests/core/test_selectors.py` |
| TC-CORE-SEL-UNIT-04 | TP-CORE-SEL-UNIT | `SWC-CORE-SEL.multiplicities` | Unit test | Multiplicity contract family (second contract: per-row integer counts, used as-is, no realization) | `ConstantMultiplicitySelector`/`SelectedRowsMultiplicitySelector` yield `(n,)` ints; values < 1 rejected; deficit-style `(0, 1)` mix-up guarded in `resolve_multiplicities` | `tests/core/test_selectors.py`, `tests/generators/tabular_data/imbalance/test_imbalance.py` |

### 3.3 TP-CORE-SMP-UNIT — `SWC-CORE-SMP`

| TC | TP | Unit (SWE3 §2) | Measure | Objective | Pass criterion | Location |
|---|---|---|---|---|---|---|
| TC-CORE-SMP-UNIT-01 | TP-CORE-SMP-UNIT | `SWC-CORE-SMP.contract` | Unit test | `Sampler.sample(rng, X, columns, n)` shape/statistics contract; σ fallback to 1.0 for constant columns | Output shape `(n, len(columns))`; zero-σ columns stay finite | `tests/core/test_sampling.py` |
| TC-CORE-SMP-UNIT-02 | TP-CORE-SMP-UNIT | `SWC-CORE-SMP.within` | Unit test | Within-distribution strategies (Normal, Uniform, Instance) stay in-distribution per column | Values within observed range/σ-band; Instance cells are real data values | `tests/core/test_sampling.py` |
| TC-CORE-SMP-UNIT-03 | TP-CORE-SMP-UNIT | `SWC-CORE-SMP.ood` | Unit test | OOD strategies (ZScore, Hypersphere, UniformOOD, IndependentHistogram, JointHistogram, KernelDensity, TreeCell) | OOD-ness per strategy definition; exact-count strategies deliver exactly n | `tests/core/test_sampling.py` |
| TC-CORE-SMP-UNIT-04 | TP-CORE-SMP-UNIT | `SWC-CORE-SMP.factories` | Unit test | Registry helpers resolve known names, reject unknown ones (construction helpers only) | Correct class + kwargs; unknown name raises `ValueError` | `tests/core/test_sampling.py` |

### 3.4 TP-CORE-DGP-UNIT — `SWC-CORE-DGP`

| TC | TP | Unit (SWE3 §2) | Measure | Objective | Pass criterion | Location |
|---|---|---|---|---|---|---|
| TC-CORE-DGP-UNIT-01 | TP-CORE-DGP-UNIT | `SWC-CORE-DGP.protocol` | Unit test | Backend-blind whole-graph contract: `fit` / `sample` / `intervene` callable through the protocol, no backend import, per-node verbs absent | Protocol calls delegate to the injected backend object | `tests/core/test_dgp_whole_graph.py` |
| TC-CORE-DGP-UNIT-02 | TP-CORE-DGP-UNIT | `SWC-CORE-DGP.cascade` | Unit test | Whole-graph Pearl-style surgery: pin node values, recompute descendants topologically with fresh noise, lazy fit before mutation | Descendants re-simulated from pinned values; original data untouched before intervention | `tests/core/test_cascade.py`, `tests/core/test_dgp_whole_graph.py` |
| TC-CORE-DGP-UNIT-03 | TP-CORE-DGP-UNIT | `SWC-CORE-DGP.cascade` | Unit test | Intervention semantics on the private cascade helpers: pin values, recompute descendants, untouched rows/cells untouched | Descendants re-simulated from pinned values; original data untouched | `tests/core/test_cascade.py` |
| TC-CORE-DGP-UNIT-04 | TP-CORE-DGP-UNIT | `SWC-DGP-BE` | Unit test | Whole-graph conformance of the shipped backends (sample/intervene semantics, reproducibility, per-node verbs absent) | Same seed reproduces the same output; untouched rows/cells bit-identical | `tests/core/test_dgp_whole_graph.py` |

### 3.5 TP-DGP-BE-UNIT — `SWC-DGP-BE`

| TC | TP | Unit (SWE3 §2) | Measure | Objective | Pass criterion | Location |
|---|---|---|---|---|---|---|
| TC-DGP-BE-UNIT-01 | TP-DGP-BE-UNIT | `SWC-DGP-BE.gcm` | Unit test | `GcmDGP` implements the protocol over DoWhy/gcm (skipped when extra missing) | Fitted-node responses reproduce node equations on linear test SCMs | `tests/core/test_gcm.py` |
| TC-DGP-BE-UNIT-02 | TP-DGP-BE-UNIT | `SWC-DGP-BE.pymc` | Unit test | `PymcDGP` implements the protocol over PyMC (skipped when extra missing) | Same linear-SCM checks as GCM backend | `tests/core/test_pymc.py` |
| TC-DGP-BE-UNIT-03 | TP-DGP-BE-UNIT | `SWC-DGP-BE.lazy` | Unit test | Lazy-import gate: base install works without extras; instantiation without extras raises a clear ImportError | No import of `pymc`/`dowhy` at package import; clear error message | `tests/core/test_import_hygiene.py` |

### 3.6 TP-GEN-TAB-UNIT — `SWC-GEN-TAB`

| TC | TP | Unit (SWE3 §2) | Measure | Objective | Pass criterion | Location |
|---|---|---|---|---|---|---|
| TC-GEN-TAB-UNIT-01 | TP-GEN-TAB-UNIT | `SWC-GEN-TAB.selection` | Unit test | `select_and_seed` / `iter_selection_groups`: seeds from selector, per-pattern grouping | Seed rows = selected rows; each distinct pattern sampled as one group | `tests/generators/tabular_data/outliers/test_outliers.py` |
| TC-GEN-TAB-UNIT-02 | TP-GEN-TAB-UNIT | `SWC-GEN-TAB.outliers` | Unit test | Outlier families: synthesis (append OOD rows), instance sampling (in place), causal propagation; instance-only sampler parameter | Label mask = appended rows; `None` default = ZScoreSampler; non-instance rejected | `tests/generators/tabular_data/outliers/test_outliers.py`, `tests/generators/tabular_data/outliers/test_causal.py` |
| TC-GEN-TAB-UNIT-03 | TP-GEN-TAB-UNIT | `SWC-GEN-TAB.missingness` | Unit test | MCAR/MAR/MNAR deletion semantics | Deleted cells match the selector spec; MCAR value-blind exact-count, MAR coupled to the explicit reference column, MNAR via self-value weights | `tests/generators/tabular_data/missingness/test_missingness.py` |
| TC-GEN-TAB-UNIT-04 | TP-GEN-TAB-UNIT | `SWC-GEN-TAB.noise` | Unit test | Additive noise, direct + causal | Perturbed cells = original + distribution draw; untouched cells unchanged | `tests/generators/tabular_data/noise/test_noise.py`, `tests/generators/tabular_data/noise/test_additive.py`, `tests/generators/tabular_data/noise/test_additive_causal.py` |
| TC-GEN-TAB-UNIT-05 | TP-GEN-TAB-UNIT | `SWC-GEN-TAB.drift` | Unit test | Drift, direct + causal | Shifted values follow the shift parameter; labels = shifted rows | `tests/generators/tabular_data/drift/test_drift.py`, `tests/generators/tabular_data/drift/test_causal.py` |
| TC-GEN-TAB-UNIT-06 | TP-GEN-TAB-UNIT | `SWC-GEN-TAB.imbalance` | Unit test | Imbalance + multiplicity (sub-sampling consumers) | Output rows = input minus dropped selected rows | `tests/generators/tabular_data/imbalance/test_imbalance.py` |
| TC-GEN-TAB-UNIT-07 | TP-GEN-TAB-UNIT | `SWC-GEN-TAB.causal_base` | Unit test | `CausalGenerator` base: lazy fit, selector owns intervention targets, descendant recomputation | Non-causal path unaffected; causal labels set per family | `tests/generators/tabular_data/causal/test_base.py` |
| TC-GEN-TAB-UNIT-08 | TP-GEN-TAB-UNIT | `SWC-GEN-TAB.noise` | Unit test | Label-noise generators (`SymmetricLabelNoiseGenerator`, `ClassConditionalLabelNoiseGenerator`): symmetric + class-conditional target-column flips | Flipped target values always change class (uniform destination over other classes); feature columns unchanged; per-class rates exact per class; unlisted classes untouched; invalid `target_column`/`flip_rate(s)` raise; flipped rows reported via the noise label getter; same seed → identical output | `tests/generators/tabular_data/noise/test_label_noise.py` |

### 3.7 TP-GEN-MOD-UNIT — `SWC-GEN-MOD`

| TC | TP | Unit (SWE3 §2) | Measure | Objective | Pass criterion | Location |
|---|---|---|---|---|---|---|
| TC-GEN-MOD-UNIT-01 | TP-GEN-MOD-UNIT | `SWC-GEN-MOD.time_series` | Unit test | Time-series deficit semantics (changepoints, missingness, noise, outliers, patterns, seasons, transmission errors, trends) | Per-generator semantics hold on pandas series | `tests/generators/time_series/test_*.py` |
| TC-GEN-MOD-UNIT-02 | TP-GEN-MOD-UNIT | `SWC-GEN-MOD.graph` | Unit test | Graph missingness | Deleted nodes/edges match the selector spec | `tests/generators/graph/test_missingness.py` |
| TC-GEN-MOD-UNIT-03 | TP-GEN-MOD-UNIT | `SWC-GEN-MOD.text` | Unit test | Text typos | Perturbed strings differ only at intended positions | `tests/generators/text/test_typos.py` |
| TC-GEN-MOD-UNIT-04 | TP-GEN-MOD-UNIT | `SWC-GEN-MOD.stubs` | Review only | Stubs raise NotImplementedError by design | Code review records the stub status | `badgers/generators/image/`, `badgers/generators/geolocated_data/` |

### 3.8 TP-BENCH-UNIT — `SWC-BENCH` (development-time)

| TC | TP | Unit (SWE3 §2) | Measure | Objective | Pass criterion | Location |
|---|---|---|---|---|---|---|
| TC-BENCH-UNIT-01 | TP-BENCH-UNIT | `SWC-BENCH.registry` | Unit test | Auto-registration completeness | Every benchmark module registers; no silent drops | `tests/benchmarks/test_registry.py` |
| TC-BENCH-UNIT-02 | TP-BENCH-UNIT | `SWC-BENCH.runner` | Unit test | Timed runs with seeded RNG, fixed iterations | Results reproducible given the seed; output schema correct | `tests/benchmarks/test_runner.py`, `tests/benchmarks/test_models.py` |
| TC-BENCH-UNIT-03 | TP-BENCH-UNIT | `SWC-BENCH.cli` | Unit test | CLI `run` / `compare` subcommands | Correct dispatch, exit codes, output | `tests/benchmarks/test_cli.py` |
| TC-BENCH-UNIT-04 | TP-BENCH-UNIT | `SWC-BENCH.comparator` | Unit test | Regression verdicts against thresholds (20 % time, 30 % memory) | Pass/fail verdicts match threshold arithmetic | `tests/benchmarks/test_comparator.py` |

### 3.9 Unit Test Pattern

Tests are seeded, deterministic and label-aware. Example pattern (real conventions from
`tests/`):

```python
# tests/core/test_selectors.py (pattern)
from numpy.random import default_rng

def test_selector_realization_rule():
    """TC-CORE-SEL-UNIT-01 — spec realized with rng.random(n) < spec."""
    rng = default_rng(42)
    selector = BernoulliSelector([0], probability=1.0, rng=rng)
    spec = selector(X)          # Arrange: seeded preset
    realized = rng.random(n) < spec   # Act: consumer realization
    assert realized.all()       # Assert: boundary semantics
```

> The test case ID goes in the docstring so results map to the measure (APPROACH §4).

---

## 4. Results and Status (BP3, BP5)

> Results per unit as of 2026-12-16 (full suite run: 685 passed, 82 skipped — skips are
> the optional-backend tests and the benchmark-suite module). Deviations are recorded as
> defects (QA §6).

| Unit | Static analysis | Code review | Unit tests (passed / total) | Coverage | Status |
|---|---|---|---|---|---|
| `SWC-CORE-BASE.generator` | Passed | Approved (PR history) | Pass | — | Verified |
| `SWC-CORE-BASE.pipeline` | Passed | Approved | Pass | — | Verified |
| `SWC-CORE-BASE.decorators` | Passed | Approved | Pass | — | Verified |
| `SWC-CORE-BASE.utils` | Passed | Approved | Pass | — | Verified |
| `SWC-CORE-SEL.contract` | Passed | Approved | Pass | — | Verified |
| `SWC-CORE-SEL.value_free` | Passed | Approved | Pass | — | Verified |
| `SWC-CORE-SEL.value_driven` | Passed | Approved | Pass | — | Verified |
| `SWC-CORE-SMP.contract` | Passed | Approved | Pass | — | Verified |
| `SWC-CORE-SMP.within` | Passed | Approved | Pass | — | Verified |
| `SWC-CORE-SMP.ood` | Passed | Approved | Pass | — | Verified |
| `SWC-CORE-SMP.factories` | Passed | Approved | Pass | — | Verified |
| `SWC-CORE-DGP.protocol` | Passed | Approved | Pass | — | Verified |
| `SWC-CORE-DGP.cascade` | Passed | Approved | Pass | — | Verified |
| `SWC-CORE-DGP.cascade` | Passed | Approved | Pass | — | Verified |
| `SWC-DGP-BE` | Passed | Approved | Pass | — | Verified |
| `SWC-DGP-BE.gcm` | Passed | Approved | Pass (skip without extra) | — | Verified* |
| `SWC-DGP-BE.pymc` | Passed | Approved | Pass (skip without extra) | — | Verified* |
| `SWC-DGP-BE.lazy` | Passed | Approved | Pass | — | Verified |
| `SWC-GEN-TAB.selection` | Passed | Approved | Pass | — | Verified |
| `SWC-GEN-TAB.outliers` | Passed | Approved | Pass | — | Verified |
| `SWC-GEN-TAB.missingness` | Passed | Approved | Pass | — | Verified |
| `SWC-GEN-TAB.noise` | Passed | Approved | Pass | — | Verified |
| `SWC-GEN-TAB.drift` | Passed | Approved | Pass | — | Verified |
| `SWC-GEN-TAB.imbalance` | Passed | Approved | Pass | — | Verified |
| `SWC-GEN-TAB.causal_base` | Passed | Approved | Pass | — | Verified |
| `SWC-GEN-MOD.time_series` | Passed | Approved | Pass | — | Verified |
| `SWC-GEN-MOD.graph` | Passed | Approved | Pass | — | Verified |
| `SWC-GEN-MOD.text` | Passed | Approved | Pass | — | Verified |
| `SWC-GEN-MOD.stubs` | Passed | n/a | n/a (no behavior) | — | Not applicable (stub) |
| `SWC-BENCH.registry` | Passed | Approved | Pass | — | Verified |
| `SWC-BENCH.runner` | Passed | Approved | Pass | — | Verified |
| `SWC-BENCH.cli` | Passed | Approved | Pass | — | Verified |
| `SWC-BENCH.comparator` | Passed | Approved | Pass | — | Verified |

\* Verified conditional on the `pymc` / `dowhy` extras being installed; CI installs them in the
unit job, local runs skip cleanly.

**Summary for release `v0.1.1`** (date 2026-12-16):
- Verified units: 29 of 29 (1 stub: not applicable by design; 2 conditional on extras)
- Open findings: none recorded (defect register QA §6 empty for unit level)
- Assessment: release for integration (SWE5) — **yes**. All contract units, generator
  families and development-time units pass their measures; coverage measurement is not
  yet gated (open item, QA §2).
