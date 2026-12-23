# SWE3 — Software Detailed Design & Unit Construction

> **Purpose:** Defines the detailed design per software component (units, interfaces,
> dependencies), the development environment, the build pipeline and the coding
> standards — the basis for the implementation in `badgers/` and for unit verification
> (SWE4).
>
> **ASPICE equivalent:** SWE.3 (Software Detailed Design and Unit Construction).
>
> **Boundary:** Hardware development is not applicable (SYS3 §7.3, §12.2: no hardware
> elements). Component integration is described in SWE5, integration into the overall
> system in SYS4.
>
> **Prerequisites:** The software requirements (SWE1) and the software architecture
> (SWE2 §6: eight SWCs) define what is developed; the algorithm semantics are specified
> in SYS3 §5.
>
> **Output used by:** SWE4 (units are verified against this detailed design), SWE5
> (integrable software components), OPS (build and release conventions).

**Document control** (see APPROACH §7.2)

| Status | Version | Authors | Reviewed by | Agreed with | Date |
|---|---|---|---|---|---|
| Agreed | 0.1 | agent:copilot | siebert | siebert | 2026-12-16 |

---

## 1. Development Environment

### 1.1 Prerequisites

| Component | Version / specification | Remark |
|---|---|---|
| Python (CPython) | 3.11 and later — currently tested 3.11, 3.12, 3.13, 3.14; newer versions are adopted once released | tox matrix ×3 OS ([SWR-NFR-PORT-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements)) |
| Build system | hatchling (PEP 517/518) | `pyproject.toml` is the single project definition |
| Dependency management | pip (tool.uv not used) | extras: `pymc`, `dowhy` (lazy backends), `dev` |
| Test framework | pytest ≥ 9 (+ pytest-timeout) | see §4.2 |
| Static checks | flake8 (E9/F63/F7/F82 gate), import-linter | architecture compliance per [SWE2-ADR-003](../SWE2/ADR/SWE2-ADR-003_architecture_enforcement.md) |
| CI/CD | GitHub Actions: `tests.yml` (tox matrix), `documentation.yml`, `python-publish.yml` | |
| Documentation | MkDocs (Material) + mkdocstrings + PlantUML | docs-as-code in repo |
| Container runtime | not used | in-process library; single pip package (SYS3 §9) |

### 1.2 Repository Structure

```
badgers/ (repo root)        # existing repository — do not restructure it
├── .aisye/                 # Process documents and tools (APPROACH §2); this doc: docs/SWE3/
├── badgers/                # Released library (one pip package, SWE2 §3)
│   ├── core/               # SWC-CORE-BASE (base, pipeline, decorators, utils, causal_graph)
│   │   ├── selectors/      # SWC-CORE-SEL (base, value_free, value_driven)
│   │   ├── sampling.py     # SWC-CORE-SMP (contract, strategies, factories)
│   │   └── dgp/            # SWC-CORE-DGP (single base class DGP in base.py)
│   │       └── backends/   # SWC-DGP-BE (gcm, pymc — lazy imports)
│   └── generators/         # SWC-GEN-TAB (tabular_data) + SWC-GEN-MOD (time_series, graph, text, stubs)
├── benchmarks/             # SWC-BENCH (registry, runner, cli, comparator, models) — not shipped
├── tests/                  # Mirrors the package layout (QA §2.1; SWE4 column in §2)
├── docs/                   # MkDocs documentation (user-facing)
├── pyproject.toml          # Build, dependencies, flake8, import-linter contracts
└── .github/workflows/      # CI: tests.yml, documentation.yml, python-publish.yml
```

---

## 2. Detailed Design per Software Component

> One section per software component from SWE2 §6. Every unit gets an ID
> `SWC-<NAME>.<unit>` and is verified in SWE4 §3 (TRR-21). The unit verification column
> points to the existing test module (tests/ mirrors the package layout).

### 2.1 SWC-CORE-BASE — Generator foundation

| Aspect | Description |
|---|---|
| **ID** | `SWC-CORE-BASE` (SWE2 §6); realizes [SYE-CORE-BASE](../SYS3/SYS3-ARCHITECTURE.md#51-generator-foundation) |
| **Type** | Software (Python module tree `badgers/core`) |
| **Platform** | CPython 3.11–3.14, in-process |
| **Language / toolchain** | Python; typing-annotated; NumPy 2.x + pandas for conversion |
| **Dependencies** | `badgers.core.utils` (same SWC); NumPy, pandas |
| **Implemented SW requirements** | [SWR-TAB-05](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#31-one-call-tabular-deficit-generators-swf-tab), [SWR-GT-03](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#34-deficit-label-reporting-swf-gt), [SWR-IF-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements), [SWR-NFR-REL-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements), [SWR-NFR-IOP-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements), [SWR-NFR-PORT-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements) (plus cross-cutting MOD/SEC, SWE2 §9) |
| **Responsible** | badgers project team |
| **Status** | Implemented |

**Interfaces (input/output):**
- Input: `X` (pandas DataFrame/Series, numpy array, list) + keyword parameters, from the caller — Python call ([SWR-IF-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements))
- Output: `Xt` as `np.ndarray` to the caller; generator instance state (per-family label getters) after `generate()`

**Internal structure (units):**

| Unit ID | Responsibility | Key logic / algorithm | Unit verification (SWE4) |
|---|---|---|---|
| `SWC-CORE-BASE.generator` | `GeneratorMixin` (`base.py`): the one-call contract; family classes compose it and implement `generate()` | Contract enforcement: `generate(X, **params)` signature, `random_generator` constructor injection (no global RNG) | `tests/core/test_generator_contract.py` |
| `SWC-CORE-BASE.pipeline` | `Pipeline` (`pipeline.py`): sequential chaining of generators across modalities | Output of one generator (ndarray) feeds the next; shared label state per family | `tests/core/test_pipelines.py` |
| `SWC-CORE-BASE.decorators` | `preprocess_inputs` per modality (`decorators/`): input validation and type conversion | Container-agnostic input → 2D `np.ndarray`: list/Series reshape, read-only copy, >2D rejection, family-specific extras (e.g. class column for tabular) — fail-fast before the generator body ([SWR-NFR-REL-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements)) | `tests/generators/tabular_data/test_preprocessing.py`, `tests/generators/time_series/test_preprocessing.py` |
| `SWC-CORE-BASE.utils` | RNG and probability helpers (`utils.py`), DAG helpers (`causal_graph.py`) | `random_sign` (batched), `random_spherical_coordinates` (axis-parameterized batch form), probability normalization | `tests/core/test_utils.py`, `tests/core/test_cascade.py`, `tests/core/test_causal_graph.py` |

### 2.2 SWC-CORE-SEL — Selectors

| Aspect | Description |
|---|---|
| **ID** | `SWC-CORE-SEL` (SWE2 §6); realizes [SYE-CORE-SEL](../SYS3/SYS3-ARCHITECTURE.md#52-selectors) |
| **Type** | Software (Python package `badgers/core/selectors`) |
| **Platform** | CPython 3.11–3.14, in-process |
| **Language / toolchain** | Python; NumPy for masks/scores |
| **Dependencies** | `badgers.core.utils` only (layering [ADR-007](../SYS3/ADR/ADR-007_import_contracts.md)) |
| **Implemented SW requirements** | [SWR-SEL-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#33-unified-selector-contract-swf-sel)…[SWR-SEL-04](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#33-unified-selector-contract-swf-sel), [SWR-IF-02](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements) |
| **Responsible** | badgers project team |
| **Status** | Implemented |

**Interfaces (input/output):**
- Input: `X`, target column positions (bound at construction), selector's own RNG — Python call ([SWR-IF-02](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements))
- Output: `{target column position: per-row boolean mask or float score}` to generators ([SWR-IF-02](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements))

**Internal structure (units):**

| Unit ID | Responsibility | Key logic / algorithm | Unit verification (SWE4) |
|---|---|---|---|
| `SWC-CORE-SEL.contract` | `Selector` protocol + shared validation + consumer helpers (`base.py`): `get_selected_fields`, `resolve_class_column` | Spec domain: values in [0, 1]; {0, 1} = decisions, else probabilities; two-RNG cooperation (preset rng → spec, consumer rng → realization) | `tests/core/test_selectors.py` |
| `SWC-CORE-SEL.value_free` | Value-blind presets (`value_free.py`): Always, Bernoulli, ExactCount (Count), row-uniform — never read `X` | `rng.random(n) < spec`; count presets bind the row count at construction | `tests/core/test_selectors.py` |
| `SWC-CORE-SEL.value_driven` | Value-driven presets (`value_driven.py`): TopQuantile (per-column), Class, ClassCount, Proportional | Read declared column positions of `X`; quantile/class thresholds computed per column | `tests/core/test_selectors.py` |

### 2.3 SWC-CORE-SMP — Samplers

| Aspect | Description |
|---|---|
| **ID** | `SWC-CORE-SMP` (SWE2 §6); realizes [SYE-CORE-SMP](../SYS3/SYS3-ARCHITECTURE.md#53-samplers) |
| **Type** | Software (Python module `badgers/core/sampling.py`) |
| **Platform** | CPython 3.11–3.14, in-process |
| **Language / toolchain** | Python; NumPy, scikit-learn (KDE, StandardScaler) |
| **Dependencies** | `badgers.core.utils` only ([ADR-007](../SYS3/ADR/ADR-007_import_contracts.md)) |
| **Implemented SW requirements** | [SWR-TAB-06](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#31-one-call-tabular-deficit-generators-swf-tab) (value synthesis share), [SWR-IF-03](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements) |
| **Responsible** | badgers project team |
| **Status** | Implemented |

**Interfaces (input/output):**
- Input: RNG, input data, column positions, sample count — Python call ([SWR-IF-03](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements))
- Output: `(n_samples, len(columns))` array of synthetic values to the generator

**Internal structure (units):**

| Unit ID | Responsibility | Key logic / algorithm | Unit verification (SWE4) |
|---|---|---|---|
| `SWC-CORE-SMP.contract` | `Sampler` ABC + `WithinDistributionSampler` / `OutOfDistributionSampler` bases | `sample(rng, X, columns, n)` signature; per-column statistics from `X` (mean/σ fallback to 1.0) | `tests/core/test_sampling.py` |
| `SWC-CORE-SMP.within` | Within-distribution strategies: Normal, Uniform, Instance (bootstrap recombination) | Per-column moments / range; per-cell row-index bootstrap | `tests/core/test_sampling.py` |
| `SWC-CORE-SMP.ood` | OOD strategies: ZScore (±(3+Exp)σ), Hypersphere (radius ≥ 3σ), UniformOOD (range expansion), IndependentHistogram, JointHistogram (≤ 5 columns), KernelDensity (grid-CDF, exact count), TreeCell (kd partition, exact count) | Vectorized NumPy; exact-count strategies construct categorical cell distributions instead of rejection sampling | `tests/core/test_sampling.py` |
| `SWC-CORE-SMP.factories` | `create_within_distribution_sampler` / `create_out_of_distribution_sampler` registry helpers | Name → class mapping + kwargs; unknown name raises ValueError — construction helpers for users, never called by generators ([SWE2-ADR-002](../SWE2/ADR/SWE2-ADR-002_strategy_instances.md)) | `tests/core/test_sampling.py` |

### 2.4 SWC-CORE-DGP — DGP contract

| Aspect | Description |
|---|---|
| **ID** | `SWC-CORE-DGP` (SWE2 §6); realizes [SYE-CORE-DGP](../SYS3/SYS3-ARCHITECTURE.md#54-dgp-contract) |
| **Type** | Software (Python package `badgers/core/dgp`) |
| **Platform** | CPython 3.11–3.14, in-process |
| **Language / toolchain** | Python; NumPy, networkx (graph containers) |
| **Dependencies** | `badgers.core.utils`; delegates node work to the injected backend ([SWC-DGP-BE](#26-swc-dgp-be--dgp-backends)); must not import generators ([ADR-007](../SYS3/ADR/ADR-007_import_contracts.md)) |
| **Implemented SW requirements** | [SWR-CAUS-03](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#32-causal-dgp-based-generators-swf-caus), [SWR-IF-04](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements) (consumer side) |
| **Responsible** | badgers project team |
| **Status** | Implemented |

**Interfaces (input/output):**
- Input: SCM definition (causal graph + node equations), node edits, from the generator; whole-graph `fit`/`sample`/`intervene` delegated to the backend
- Output: simulated / intervened data to the generator

**Internal structure (units):**

| Unit ID | Responsibility | Key logic / algorithm | Unit verification (SWE4) |
|---|---|---|---|
| `SWC-CORE-DGP.protocol` | The backend-blind whole-graph contract: `fit`, `sample`, `intervene` (`base.py`) | Protocol class; backends injected, never imported by generators | `tests/core/test_dgp_whole_graph.py` |
| `SWC-CORE-DGP.cascade` | One base class `DGP` (`base.py`): `sample` / `intervene` implemented as a topological cascade walk over backend hooks, used by `CausalGenerator` | Pearl-style surgery: pin corrupted values at a node, recompute descendant nodes topologically with fresh noise; lazy fitting of the original SCM before any mutation | `tests/core/test_cascade.py`, `tests/core/test_dgp_whole_graph.py` |
| `SWC-CORE-DGP.cascade` | The cascade walk lives inside the base class (`base.py`): sample / intervene shared by every backend | Pearl-style surgery: pin corrupted values at a node, recompute descendants topologically with fresh noise; no structure-edit vocabulary | `tests/core/test_cascade.py` |

### 2.5 SWC-CORE-BASE / SWC-CORE-SEL / SWC-CORE-SMP / SWC-CORE-DGP shared note

All four contract components share one construction rule: **no default RNG** — every
random decision flows from the injected `random_generator` or the strategy's own bound
RNG ([NFR-REPRO-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)).

### 2.6 SWC-DGP-BE — DGP backends

| Aspect | Description |
|---|---|
| **ID** | `SWC-DGP-BE` (SWE2 §6); realizes [SYE-DGP-BE](../SYS3/SYS3-ARCHITECTURE.md#55-dgp-backends) |
| **Type** | Software (Python package `badgers/core/dgp/backends`, optional extras) |
| **Platform** | CPython 3.11–3.14, in-process |
| **Language / toolchain** | Python; DoWhy/gcm (`GcmDGP`), PyMC (`PymcDGP`) — lazy imports |
| **Dependencies** | `badgers.core.dgp` (contract); `dowhy` / `pymc` extras |
| **Implemented SW requirements** | [SWR-CAUS-02](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#32-causal-dgp-based-generators-swf-caus), [SWR-IF-04](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements) (provider side) |
| **Responsible** | badgers project team |
| **Status** | Implemented |

**Interfaces (input/output):**
- Input: DGP protocol calls ([SWR-IF-04](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements)) — node definitions with equations over parent columns
- Output: fitted node responses, noise draws

**Internal structure (units):**

| Unit ID | Responsibility | Key logic / algorithm | Unit verification (SWE4) |
|---|---|---|---|
| `SWC-DGP-BE.gcm` | `GcmDGP` (`gcm.py`): SCM via DoWhy graphical causal models | Fits nodes on the original data; `response(node)` evaluates the fitted equation; interventions on pinned nodes | `tests/core/test_gcm.py` |
| `SWC-DGP-BE.pymc` | `PymcDGP` (`pymc.py`): SCM via PyMC Bayesian modelling | Same contract over PyMC priors/draws | `tests/core/test_pymc.py` |
| `SWC-DGP-BE.lazy` | Lazy-import gate (`backends/__init__.py`): missing extras raise a clear ImportError only when a backend is instantiated | The base install must work without `pymc`/`dowhy` ([ADR-007](../SYS3/ADR/ADR-007_import_contracts.md)) | `tests/core/test_import_hygiene.py` |

### 2.7 SWC-GEN-TAB — Tabular generators

| Aspect | Description |
|---|---|
| **ID** | `SWC-GEN-TAB` (SWE2 §6); realizes [SYE-GEN-TAB](../SYS3/SYS3-ARCHITECTURE.md#56-tabular-generators) |
| **Type** | Software (Python package `badgers/generators/tabular_data`) |
| **Platform** | CPython 3.11–3.14, in-process |
| **Language / toolchain** | Python; NumPy 2.x (vectorized), pandas, scipy (frozen distributions) |
| **Dependencies** | Core contracts only (§2.1–§2.4); backends arrive by injection |
| **Implemented SW requirements** | [SWR-TAB-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#31-one-call-tabular-deficit-generators-swf-tab)…[SWR-TAB-04](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#31-one-call-tabular-deficit-generators-swf-tab), [SWR-TAB-06](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#31-one-call-tabular-deficit-generators-swf-tab)…[SWR-TAB-08](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#31-one-call-tabular-deficit-generators-swf-tab), [SWR-CAUS-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#32-causal-dgp-based-generators-swf-caus), [SWR-GT-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#34-deficit-label-reporting-swf-gt), [SWR-GT-02](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#34-deficit-label-reporting-swf-gt), [SWR-GT-04](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#34-deficit-label-reporting-swf-gt), [SWR-IF-05](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements) |
| **Responsible** | badgers project team |
| **Status** | Implemented |

**Interfaces (input/output):**
- Input: `X` + parameters + seeded RNG, from the caller ([SWR-IF-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements)); selector/sampler instances ([SWE2-ADR-002](../SWE2/ADR/SWE2-ADR-002_strategy_instances.md))
- Output: `Xt` as `np.ndarray` + per-family deficit-label getters ([SWR-IF-05](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements))

**Internal structure (units):**

| Unit ID | Responsibility | Key logic / algorithm | Unit verification (SWE4) |
|---|---|---|---|
| `SWC-GEN-TAB.selection` | Shared outlier machinery (`outliers/_selection.py`): seeds + per-group cell replacement | `select_and_seed` (selector → seed rows/targets), `iter_selection_groups` (distinct selection patterns sampled as one group) | `tests/generators/tabular_data/outliers/test_outliers.py` |
| `SWC-GEN-TAB.outliers` | Outlier families (`outliers/`): synthesis (append OOD rows), instance sampling (perturb in place), causal propagation | Appended rows = copies of selected seed rows with sampler-injected cells; labels = appended rows | `tests/generators/tabular_data/outliers/test_outliers.py`, `tests/generators/tabular_data/outliers/test_causal.py` |
| `SWC-GEN-TAB.missingness` | Missingness (MCAR/MAR/MNAR): deletes selected cells/rows | `SelectorBasedMissingValueGenerator` takes any `selector(X) -> {column: bool-mask}`; presets: `MissingCompletelyAtRandom` (value-blind `ExactCountSelector`, exact-count), `MissingAtRandom` (explicit `reference_columns={target: reference}`), `MissingNotAtRandom` (self-value weights); labels = affected cell mask | `tests/generators/tabular_data/missingness/test_missingness.py` |
| `SWC-GEN-TAB.noise` | Additive noise (direct + causal), and label noise (supervised-target corruption) | Frozen scipy distribution `rvs` added to selected cells; label noise: `SymmetricLabelNoiseGenerator` (row selection via the selector contract, default `BernoulliSelector` over the target column, `flip_rate`) and `ClassConditionalLabelNoiseGenerator` (per-class rates via the `ClassBernoulliSelector` preset over the target column, resolved SYS1 [Q10](../SYS1/SYS1-DOMAIN.md#9-open-questions)), each replacing the target value with a uniformly chosen other class value | `tests/generators/tabular_data/noise/test_noise.py`, `tests/generators/tabular_data/noise/test_additive.py`, `tests/generators/tabular_data/noise/test_label_noise.py` |
| `SWC-GEN-TAB.drift` | Drift (direct + causal): value shift over selected columns | Shift parameter per column; labels = shifted rows | `tests/generators/tabular_data/drift/test_drift.py` |
| `SWC-CORE-SEL.multiplicities` | Per-row multiplicities for oversampling (second selector contract family: integer counts `>= 1`, used as-is, no realization) | `ConstantMultiplicitySelector`, `SelectedRowsMultiplicitySelector`, `resolve_multiplicities` in `badgers.core.selectors`; consumed by `OversamplingGenerator` | `tests/core/test_selectors.py`, `tests/generators/tabular_data/imbalance/test_imbalance.py` |
| `SWC-GEN-TAB.imbalance` | Imbalance + multiplicity (sub-sampling consumers) | Selector selects rows to DROP (output smaller than input) | `tests/generators/tabular_data/imbalance/test_imbalance.py` |
| `SWC-GEN-TAB.causal_base` | `CausalGenerator` shared base (`causal/_base.py`): DGP surgery plumbing for causal family variants | Lazy SCM fit on original data, `selector` owns intervention targets, descendant recomputation | `tests/generators/tabular_data/causal/test_base.py` |

### 2.8 SWC-GEN-MOD — Other-modality generators

| Aspect | Description |
|---|---|
| **ID** | `SWC-GEN-MOD` (SWE2 §6); realizes [SYE-GEN-MOD](../SYS3/SYS3-ARCHITECTURE.md#57-other-modality-generators) |
| **Type** | Software (Python packages `badgers/generators/{time_series,graph,text,image,geolocated_data}`) |
| **Platform** | CPython 3.11–3.14, in-process |
| **Language / toolchain** | Python; pandas (series), networkx (graphs) |
| **Dependencies** | Core contracts only (§2.1–§2.3) |
| **Implemented SW requirements** | [SWR-GT-05](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#34-deficit-label-reporting-swf-gt) |
| **Responsible** | badgers project team |
| **Status** | Implemented (image / geolocated: stubs) |

**Interfaces (input/output):**
- Input/Output: modality-native containers via the [SWC-CORE-BASE](#21-swc-core-base--generator-foundation) preprocessing decorators

**Internal structure (units):**

| Unit ID | Responsibility | Key logic / algorithm | Unit verification (SWE4) |
|---|---|---|---|
| `SWC-GEN-MOD.time_series` | Time-series deficits (`time_series/`): changepoints, missingness, noise, outliers, patterns, seasons, transmission errors, trends | Per-generator semantics on pandas series; reuses the selector contract unchanged | `tests/generators/time_series/test_*.py` |
| `SWC-GEN-MOD.graph` | Graph missingness (`graph/missingness.py`) | Node/edge deletion on networkx containers | `tests/generators/graph/test_missingness.py` |
| `SWC-GEN-MOD.text` | Text typos (`text/typos.py`) | Character-level perturbations | `tests/generators/text/test_typos.py` |
| `SWC-GEN-MOD.stubs` | `image/`, `geolocated_data/` placeholders (Should/Could scope, SYS2 §1) | Raise NotImplementedError | none yet (SWE4 gap, tracked) |

### 2.9 SWC-BENCH — Benchmark framework

| Aspect | Description |
|---|---|
| **ID** | `SWC-BENCH` (SWE2 §6); realizes [SYE-BENCH](../SYS3/SYS3-ARCHITECTURE.md#58-benchmark-framework) |
| **Type** | Software (Python package `benchmarks/`, in-repo only, not shipped) |
| **Platform** | CPython 3.11–3.14, in-process + CLI (`python -m benchmarks`) |
| **Language / toolchain** | Python; no dependency on the library (pure consumer) |
| **Dependencies** | `badgers` as a user would import it; `matplotlib` (dev extra) for reports |
| **Implemented SW requirements** | [SWR-NFR-PERF-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements), [SWR-NFR-SEC-02](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements), [SWR-IF-06](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements) |
| **Responsible** | badgers project team |
| **Status** | Implemented |

**Interfaces (input/output):**
- Input: auto-registered benchmark modules ([SWR-IF-06](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#4-software-interface-requirements)); CLI arguments
- Output: timing results and baseline comparison reports (`.benchmarks/results/`, `.benchmarks/baselines/`)

**Internal structure (units):**

| Unit ID | Responsibility | Key logic / algorithm | Unit verification (SWE4) |
|---|---|---|---|
| `SWC-BENCH.registry` | Auto-registration of generator benchmarks (`registry.py`) | Module discovery; a typo in a filename silently drops a benchmark — mitigated by a registry test ([ADR-003](../SYS3/ADR/ADR-003_benchmark_auto_registration.md)) | `tests/benchmarks/test_registry.py` |
| `SWC-BENCH.runner` | Benchmark execution (`runner.py`, `models.py`) | Timed `generate()` calls with seeded RNG, fixed iterations | `tests/benchmarks/test_runner.py`, `tests/benchmarks/test_models.py` |
| `SWC-BENCH.cli` | CLI entry point (`cli.py`, `__main__.py`): `run`, `compare` subcommands | Argument parsing, output formatting | `tests/benchmarks/test_cli.py` |
| `SWC-BENCH.comparator` | Baseline regression detection (`comparator.py`) | Compare thresholds: 20 % time, 30 % memory ([ADR-005](../SYS3/ADR/ADR-005_baseline_regression_detection.md)) | `tests/benchmarks/test_comparator.py` |

---

## 3. Build and Deployment Pipeline

> The pipeline runs the verification levels automatically: SWE4-level checks on every
> commit, SWE5/SWE6 before a release; there is no staging/production deployment (pip
> package, SYS3 §9).

```plantuml
@startuml
skinparam defaultFontSize 10

|Developer|
start
:Code change (feature branch);
:Commit & push (types per APPROACH §7.1);

|CI (tests.yml)|
:Trigger build (tox: py3.11-3.14 x Ubuntu/macOS/Windows);
fork
  :Unit + semantics tests (pytest) (SWE4);
fork again
  :flake8 (E9/F63/F7/F82);
fork again
  :lint-imports (architecture contracts);
end fork

if (All checks passed?) then (no)
  :Fix defects;
  stop
else (yes)
endif

:Build wheel + sdist (hatchling);
|Release (python-publish.yml)|
:Publish to PyPI (tagged release);
stop

@enduml
```

---

## 4. Coding Standards

### 4.1 General

| Rule | Description |
|---|---|
| **Version control** | Everything in Git; commit types per APPROACH §7.1 (`feat:`, `fix:`, `arch(SYS3):`, `test(SWE4):`, `chore:`) |
| **Documentation in code** | NumPy-style docstrings for every public class/function, incl. parameter types and semantics; the docstring is the contract for [SWR-NFR-IOP-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements) |
| **Error handling** | Fail fast: invalid input or unknown strategy raises a clear `ValueError`/`TypeError` before any transformation ([SWR-NFR-REL-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements)); no silent swallowing |
| **Randomness** | Only the injected `random_generator` (or a strategy's bound RNG); no global RNG, no unseeded `np.random.*` ([NFR-REPRO-01](../SYS2/SYS2-REQUIREMENTS.md#4-non-functional-requirements)) |
| **Strategy parameters** | Instances only ([SWE2-ADR-002](../SWE2/ADR/SWE2-ADR-002_strategy_instances.md)); generators never resolve names or import backends |
| **No network** | No runtime network calls, no telemetry ([SWR-NFR-SEC-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements)) |
| **Secrets** | Never put secrets in code or the repository |

### 4.2 Python-Specific Standards

| Rule | Description |
|---|---|
| **Style** | PEP 8; flake8 gate on E9/F63/F7/F82 in CI (syntax + name errors) |
| **Type checking** | Inline type annotations on public APIs; static typing not yet a CI gate (candidate for future hardening) |
| **Vectorization** | Vectorized NumPy over Python loops in generator paths ([ADR-004](../SYS3/ADR/ADR-004_vectorized_numpy.md)); batched RNG calls over per-row calls |
| **Testing** | pytest; tests mirror the package layout (`tests/core/`, `tests/generators/<modality>/…`, `tests/benchmarks/`); semantics tests verify the statistical contract of every family; property-style tests for selectors and samplers |
| **Import hygiene** | import-linter contracts in CI ([SWE2-ADR-003](../SWE2/ADR/SWE2-ADR-003_architecture_enforcement.md)) + `tests/core/test_import_hygiene.py` for what contracts cannot express (lazy heavy imports) |

---

## 5. Dependency Management

### 5.1 External Libraries

| Library | Version constraint | License | Usage | Approval |
|---|---|---|---|---|
| NumPy | `~=2.4.1` | BSD-3-Clause | Numerical core | existing (project team, pyproject) |
| scikit-learn | `>=1.8,<1.10` | BSD-3-Clause | Samplers (KDE, scalars, trees) | existing |
| pandas | `>=2.3.3,<3.0.0` | BSD-3-Clause | Tabular/series containers | existing |
| scipy | `~=1.17.0` | BSD-3-Clause | Distributions (noise `rvs`) | existing |
| networkx | `~=3.6.1` | BSD-3-Clause | Causal graphs, graph modality | existing |
| PyMC / pytensor (extra `pymc`) | `>=5.0` / `>=2.0` | Apache-2.0 / BSD | DGP backend (lazy) | optional extra |
| DoWhy (extra `dowhy`) | `>=0.13` | MIT | DGP backend (lazy) | optional extra |

> Version constraints are reviewed at release time; NumPy 2.x is a hard floor
> (Python 3.8–3.10 unsupported — AGENTS.md).

### 5.2 Internal Dependencies

```plantuml
@startuml
skinparam defaultFontSize 10
left to right direction

rectangle "SWC-BENCH (dev only)" as BENCH
rectangle "SWC-GEN-TAB" as GT
rectangle "SWC-GEN-MOD" as GM
rectangle "SWC-CORE-BASE" as CB
rectangle "SWC-CORE-SEL" as CS
rectangle "SWC-CORE-SMP" as CSP
rectangle "SWC-CORE-DGP" as CD
rectangle "SWC-DGP-BE" as BE

GT --> CB
GT --> CS
GT --> CSP
GT --> CD
GM --> CB
GM --> CS
CD --> CS
CD --> BE : injected
CB --> CS
CB --> CSP
CB --> CD
BENCH --> GT : timed calls (dev)
BENCH --> GM : timed calls (dev)

legend right
  |= Arrow |= Meaning |
  | ——> | Import / call dependency (downward only) |
endlegend

@enduml
```

---

## 6. Version and Release Management

| Aspect | Convention |
|---|---|
| **Version scheme** | SemVer (`0.1.1` today); breaking API changes bump MAJOR, new features MINOR, fixes PATCH; contract stability within a minor per [SWR-NFR-IOP-01](../SWE1/SWE1-SOFTWARE-REQUIREMENTS.md#5-non-functional-software-requirements) |
| **Release branch** | Trunk-based: feature branches merged to `main` after CI + review; release = tagged commit on `main` |
| **Hotfix branch** | `hotfix/<issue>-<short-description>` from the last tagged release, merged back to `main` |
| **Release notes** | `CHANGELOG.md`, generated from commit types (APPROACH §7.1) |
| **Artifact repository** | PyPI (`python-publish.yml` on tagged release); dev dependency isolation via extras |
