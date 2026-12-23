# PM — Project & Risk Management

> **Purpose:** Plans and monitors the project: scope of work, project life cycle and
> milestones, feasibility, work packages and estimates, roles and skills (including the use
> of AI agents and the points where humans decide), project interfaces, the risk register,
> schedule and progress reporting. Keep it short — it is a working document that is updated
> throughout the project.
>
> **ASPICE equivalent:** MAN.3 (Project Management), BP1–BP10; MAN.5 (Risk Management),
> BP1–BP7.
>
> **Prerequisites:** The assignment (repository, issue tracker, existing documentation), the
> tailoring (`tailoring.yaml`, APPROACH §8).
>
> **Output used by:** all process areas (milestones, work packages, responsibilities);
> SYS2, SWE1, SYS3 and SWE2 report analysis results and feasibility findings back to §3,
> §4 and §6.

**Document control** (see APPROACH §7.2)

| Status | Version | Authors | Reviewed by | Agreed with | Date |
|---|---|---|---|---|---|
| Agreed | 0.2 | agent:copilot | siebert | siebert, agent:copilot | 2026-12-16 |

---

## 1. Scope of Work (BP1)

| Question | Answer |
|---|---|
| Goal of the project | Continue developing and releasing the badgers library (Python, PyPI) — a set of generators that augment existing data with data quality deficits (outliers, missing values, noise, drift, imbalance) for testing and benchmarking data science pipelines. First milestone: documented current feature set (SYF set from SYS2) for the next minor release. |
| Motivation | The library is the tool of Fraunhofer-IESE research on data quality for ML pipelines ([MSN-001](../SYS1/SYS1-DOMAIN.md#11-mission-msn), SYS1 §1.1); it must produce reproducible, statistically sound bad data from a stable `generate(X, **params)` API. |
| In scope | Library code (`badgers/`), tests (`tests/`), docs (mkdocs), benchmarks (`benchmarks/`), CI; process areas per tailoring.yaml (no options selected; approach-optional documents SWE5 and SYS4 kept because the package composes 8 SWCs and TRR-19/22 apply): PM, QA, SYS1–SYS5, SWE1–SWE6. OPS and KNW are not instantiated. |
| Out of scope | Own hardware, deployment design, networked operation, validation with real users in the field, runtime services, knowledge models (KNW); not selected per tailoring.yaml (decided 2026-12-07, re-confirmed 2026-12-16): OPT-HW, OPT-EXT, OPT-DEPLOY, OPT-ZONES, OPT-MULTI-SWC, OPT-RESOURCES, OPT-SUC, OPT-CRITICAL, OPT-MODELS, OPT-RESEARCH, OPT-FIELD, OPT-OPS. |
| Constraints | Early-stage library: API details beyond `generate(X, **params)` may still change (pre-1.0, NFR-IOP-01 allows documented breaking changes). Single small team + AI agents; releases via PyPI per CONTRIBUTING.md; CPython 3.11 and later (newer versions adopted once released, currently tested 3.11–3.14); strategy parameters are instances only (SWE2-ADR-002); code changes must pass tox, flake8 and lint-imports (AGENTS.md checklist). |

---

## 2. Project Life Cycle and Milestones (BP2)

Iterative life cycle: each iteration adds or improves generators for one data type and
runs through specification (SYS2/SWE1 refinement), implementation (SWE3) and
verification (SWE4/SWE6), ending in a PyPI release. No fixed calendar dates —
milestones are gated on the listed exit criteria; dates stay open until the team
commits to a release schedule.

Scope decision (2026-12-22, siebert): the previously planned `v0.1.2` release is **folded
into the v0.2.0 iteration** — the v0.1.2 content (labels accessor, changelog entries,
benchmark baseline) ships as part of v0.2.0. v0.2.0 scope (all four items confirmed):
1. DGP protocol slimming to `fit/sample/intervene` ([ADR-008](../SYS3/ADR/ADR-008_whole_graph_dgp_protocol.md)),
2. dowhy-gcm/PyMC causal backends behind the whole-graph contract (a planned pgmpy third backend **dropped** 2026-12-22 — benchmark evidence: per-row do-loop ~555× the algebra, no vectorized path),
3. missingness-as-selectors unification (SYS1 [Q6](../SYS1/SYS1-DOMAIN.md#9-open-questions)),
4. `*Classes` variant decision (SYS1 [Q3](../SYS1/SYS1-DOMAIN.md#9-open-questions)).

| Milestone | Date | Release scope (SYF) | Exit criteria | Process areas |
|---|---|---|---|---|
| M1 — Problem understood | 2026-12-07 | — | SYS1 agreed; tailoring decided by human | PM, SYS1 |
| M2 — Requirements and architecture agreed | 2026-12-16 | SYF-TAB, SYF-CAUS, SYF-SEL, SYF-GT (current generator families: tabular, time series, graph, text, image, geolocated) | SYS2, SYS3, SWE1, SWE2, SWE3 agreed | SYS2, SYS3, SWE1, SWE2, SWE3 |
| M3 — Verification chain complete, release candidate | 2026-12-16 | SYF set of M2 | SWE4–SWE6, SYS4, SYS5, QA agreed; all Must SWRs/FRs pass; tox + flake8 + lint-imports green | SWE4–SWE6, SYS4, SYS5, QA |
| M4 — v0.2.0 scope agreed | 2026-12-22 | v0.2.0 scope (4 items above) | ADR-008 accepted; SYS2/SWE1/SWE2/SWE3 deltas drafted and agreed; missingness/`*Classes` decisions recorded | SYS2, SYS3, SWE1, SWE2, SWE3, PM || M5 — v0.2.0 implemented and verified | open | v0.2.0 scope | All affected SWRs pass; conformance tests rewritten per whole-graph contract; tox + flake8 + lint-imports green; benchmark compare 0 regressions | SWE3–SWE6, SYS5, QA |
| M6 — Release `v0.2.0` | open | v0.2.0 scope + v0.1.2 content | Release note + changelog review (incl. protocol breaking change); PyPI publish | PM, QA, SYS5 §2.4 |

---

## 3. Feasibility (BP3)

Assessment based on the analysis results of SYS2 §11, SWE1 §11, SYS3 §12, SWE2 §11 and
the verification results of the 2026-12-16 documentation chain.

| Aspect | Assessment | Consequence |
|---|---|---|
| Time | The documentation chain (SYS1–SYS5, SWE1–SWE6, QA) was completed within one working session with AI-agent drafting and single-reviewer agreement; verification is automated (suite ~12 s). Future iterations are bounded by generator development, not process overhead. | Feasible; process cost per iteration is low. No adjustment needed. |
| Technical | All 18 Must SWRs and all Must FRs/NFRs pass (692 passed / 82 skipped; flake8 and lint-imports green). Performance claims are evidenced: benchmark run + `v0.1.1` baseline saved, compare = 0 regressions (2026-12-16). | RSK-01 treated. |
| People and skills | Python/scikit-learn/pandas expertise available (maintainer); ASPICE-style documentation is new to the project but was handled with the AISyE template + AI-agent drafting. | Template know-how is now in-repo; future iterations reuse it. Risk RSK-03 (single maintainer). |

---

## 4. Work Packages, Estimates and Resources (BP4, BP5)

| WP | Work package | Deliverable | Depends on | Estimate | Responsible |
|---|---|---|---|---|---|
| WP-01 | Domain analysis and tailoring | SYS1 agreed, tailoring.yaml | — | 0.5 d | siebert (agent-assisted) |
| WP-02 | Requirements and architecture | SYS2, SYS3, SWE1, SWE2, SWE3 agreed | WP-01 | 1 d | siebert (agent-assisted) |
| WP-03 | Verification chain documentation | SWE4, SWE5, SWE6, SYS4, SYS5, QA agreed | WP-02 | 1 d | siebert (agent-assisted) |
| WP-04 | Close open items | Benchmark run + committed baselines; uniform labels accessor (FR-GT-03) + tests; changelog entry for the string-sampler removal | WP-03 | 0.5–1 d | siebert |
| WP-05 | ~~Release `v0.1.2`~~ — folded into v0.2.0 (decision 2026-12-22) | — (content ships with v0.2.0) | — | — | siebert |
| WP-07 | v0.2.0 scope documentation | ADR-008 accepted; SYS2 §8 scope, SWE1 (protocol SWRs, pgmpy), SWE2 (SWC-DGP-BE, diagrams), SWE3 (new DGP contract, missingness selectors, `*Classes` decision), RSK updates | WP-03 | 1 d | siebert (agent-assisted) |
| WP-08 | DGP protocol slimming implementation | `fit/sample/intervene` contract; gcm/PyMC adapters rewritten; views/edits migrated; conformance tests per verb | WP-07 | 1–2 d | siebert (agent-assisted) |
| WP-09 | dowhy.gcm backend | `GcmDGP` adapter, `badgers[gcm]` extra, hygiene test extension, distribution-level tests — *re-scoped 2026-12-22: pgmpy dropped (per-row do-loop ~555× the algebra, no vectorized path; benchmark `_causal_backends.py` is the evidence record); gcm chosen (single-call `interventional_samples` pattern, 6.5 ms vs 0.7 ms algebra)* | WP-08 | 0.5–1 d | siebert (agent-assisted) |
| WP-10 | Missingness-as-selectors | Selector-driven MCAR/MAR/MNAR (SYS1 Q6), tests, changelog entry — **closed 2026-12-22: Option 1** (`SelectorDrivenMissingnessGenerator` + explicit presets `MissingAtRandom`/`MissingNotAtRandom`, `Dummy*` removed, exact-count MCAR kept) | WP-07 | 0.5–1 d | siebert (agent-assisted) |
| WP-11 | `*Classes` variant decision + cleanup | Decision recorded (SYS1 Q3) — **closed 2026-12-22: KEEP** (separate classes, `Classes` inserted before `Generator` naming convention; revisit trigger documented); no code change needed | WP-07 | 0.5 d | siebert |
| WP-12 | Release `v0.2.0` | Release note, changelog review (protocol breaking change, sampler-instance change from v0.1.2 content), PyPI publish, benchmark compare gate | WP-08–WP-11 | 0.5 d | siebert |
| WP-06 | Next iteration (new generators / modalities per roadmap) | Updated SYS2/SWE1 scope, implementation, release | WP-12 | open | siebert |

| Resource | Purpose | Availability |
|---|---|---|
| AI coding agent (Copilot, VS Code) | Drafts documents, code and tests; runs the local checks | Active session tooling; rules of use per AGENTS.md |
| GitHub Actions CI | Test matrix, flake8, lint-imports on every push/PR | Repository infrastructure |
| Benchmark framework (`python -m benchmarks`) | Performance evidence, baselines, regression compare | Local execution (WP-04) |
| PyPI + hatchling build | Distribution of releases | Per CONTRIBUTING.md |

---

## 5. Roles, Skills and Project Interfaces (BP6, BP7)

### 5.1 Roles and Responsibilities

| Role | Person / agent | Responsibilities | Decides / approves |
|---|---|---|---|
| Project lead & reviewer | siebert | Plan, progress, risks; reviews and agrees every document and code change | Tailoring, stakeholder needs, MOEs, ADR acceptance, milestone gates, release |
| Systems/software engineer & test lead | siebert (with agent support) | SYS1–SWE3 authorship responsibility; SWE4–SYS5, QA verification review | Verification release (SYS5 §2.4) |
| AI agent | agent:copilot | Drafts documents, code and tests; runs check_trace/check_links, pytest, flake8, lint-imports; maintains the decision log | Nothing — proposes only |

Human decision points (APPROACH §7.2, confirmed in practice during the 2026-12-16 chain):
tailoring, stakeholder needs and MOEs, hazard acceptance, the strategy-instances ADR
(SWE2-ADR-002 — human overruled the agent's registry-factory proposal), document
agreement, release.

### 5.2 Skills

| Required skill / knowledge | Available? | Measure |
|---|---|---|
| Python, NumPy/pandas/scikit-learn data science | Yes | — |
| Library engineering (packaging, SemVer, CI, tox) | Yes | — |
| ASPICE-style process documentation | Partly | AISyE template + agent drafting; checker tools guard the rules |
| Causal modeling (DGP, SCM, pymc/dowhy backends) | Yes (maintainer) | — |

### 5.3 Project Interfaces and Commitments

| Party | Interface / commitment | Contact | Escalation |
|---|---|---|---|
| Fraunhofer-IESE (owning institute) | The library serves internal research on data quality for ML pipelines; results feed research publications | siebert | Institute project lead |
| Open-source users (PyPI/GitHub) | Issues and PRs via the GitHub tracker; breaking changes documented in the changelog (NFR-IOP-01) | repository | maintainer |
| AISyE template authors (colleagues) | Feedback on template/tool bugs found during this project: check_trace.py heading-merge bug (ADR files overwriting parent headings), TP definition scope relaxed to verification documents | siebert | template maintainers |

---

## 6. Risk Register (MAN.5)

| ID | Risk (event and consequence) | Source | Probability | Severity | Priority | Treatment | Actions / owner | Status |
|---|---|---|---|---|---|---|---|---|
| RSK-01 | If benchmark baselines are never committed, then performance regressions (NFR-PERF-01, FR-TAB-06) go undetected and slow generators ship silently. | Technical | Medium | Medium | M×M | Mitigate | Run `python -m benchmarks run` and commit baselines (WP-04) — siebert — next release | Treated — run executed, `v0.1.1` baseline saved (local-only per ADR-005), compare gate established 2026-12-16 |
| RSK-02 | If the string-sampler removal (SWE2-ADR-002) ships without a changelog entry, then users' code breaks silently on upgrade and trust in the pre-1.0 API contract erodes (HAZ-EXP-02). | Technical / economic | Medium | Medium | M×M | Mitigate | Changelog entry in the v0.1.2 release notes (WP-04/WP-05) — siebert | Treated — entry added to `docs/changelog.md` (Unreleased) 2026-12-16 |
| RSK-03 | If only one maintainer knows the codebase and process, then absence blocks releases and reviews. | Economic / schedule | Low | High | L×H | Accept (early-stage library) | Document as much as possible (this process chain); onboard contributors via AGENTS.md | Open, accepted |
| RSK-04 | If the uniform labels accessor (FR-GT-03) is deferred long, then consuming code stays coupled to per-family getter names, weakening the SYF-GT feature promise. | Technical | Low | Low | L×L | Mitigate | Implement as additive API when touched next (SWE2 §12) — siebert | Closed — implemented with `get_deficit_labels()` + tests 2026-12-16 |
| RSK-05 | If the process documents drift from the code (API changes without doc updates), then the agreed chain becomes misleading and audits fail. | Technical | Medium | Medium | M×M | Mitigate | Update SYS2/SWE1/SWE2 with every API change; keep checker tools green in CI-like usage — siebert | Open, monitored |
| RSK-06 | If optional backend extras (pymc/dowhy) break silently, then causal generators degrade without notice in CI. | Technical | Low | Medium | L×M | Mitigate | Backend tests run conditionally when extras are installed; keep lazy-import hygiene tests (TC-SW-SWV-08) | Open, monitored |
| RSK-07 | If backend adapters rely on library internals that change across versions (gcm mechanisms, pytensor graph shape, PyMC sampling internals), then generated samples change silently on upgrade and reproducibility (NFR-REPRO-01) degrades. | Technical | Medium | Medium | M×M | Mitigate | Distribution-level (not exact-value) tests per backend; changelog note per backend; conformance tests per verb (ADR-008) — siebert | Open, treated — pgmpy adapter part lapsed 2026-12-22 (backend dropped per ADR-008 amendment; benchmark `_causal_backends.py` keeps a pgmpy strategy as semantics reference only) |
| RSK-08 | If the protocol slimming (ADR-008) breaks downstream users of `response`/`draw_noise`/`pick_parameters` (public-ish surface), then upgrade to v0.2.0 fails for them. | Technical / economic | Medium | Medium | M×M | Mitigate | Breaking change documented in changelog (pre-1.0 contract, NFR-IOP-01); migration note maps per-node verbs to the whole-graph contract — siebert | Open, treated |

---

## 7. Schedule, Progress and Adjustment (BP8–BP10)

| Date | Planned (WP / milestone) | Achieved | Deviation | Adjustment / decision |
|---|---|---|---|---|
| 2026-12-07 | M1 (WP-01): tailoring + SYS1 start | Tailoring decided (no options); SYS1 drafted | — | — |
| 2026-12-16 | M2 + M3 (WP-02, WP-03): full chain SYS1–QA | SYS1–SYS5, SWE1–SWE6, QA drafted and agreed; checkers 0 errors; suite 685 passed / 82 skipped | SWE2-ADR-002 revised per human decision (instances only) — no schedule impact | Strategy parameters are instances only (breaking change recorded in RSK-02); Python support policy: CPython 3.11+ |
| 2026-12-16 (cont.) | WP-04 complete: open items closed | Benchmark run + `v0.1.1` baseline saved (local-only per ADR-005, 0 regressions); `get_deficit_labels()` uniform accessor implemented + 7 tests (suite 692 passed / 82 skipped); breaking-change changelog entry added | None — additive API only | Risks RSK-01/02 Treated, RSK-04 Closed; SYS4/SYS5/SWE6/QA records updated |
| next | ~~M4 / WP-05: release v0.1.2~~ | Decision 2026-12-22: v0.1.2 folded into v0.2.0 | Scope change (human decision) | v0.2.0 iteration started: spikes validated whole-graph protocol feasibility on all three backends (gcm 1 ms / PyMC 0.44 s / pgmpy 2 ms for 10k-row interventions); ADR-008 drafted; M4 = scope agreement, M5–M6 new gates |
