# Prompts — AISyE Document Creation

This file collects the prompts that coding agents use to create the artifacts of the AISyE
process (see `docs/APPROACH.md`). There is one prompt per process area, in working order.

**Before use:** replace `{{PROJECT}}` with the name of your project, identify your source
material (the repository itself: code, existing documentation, issue tracker; plus any
external specs), and copy the prompt of the area you work on into the agent.

## Rules for Every Prompt

Every prompt assumes that the agent follows `AGENTS.md` (in an instantiated repository:
`.aisye/AGENTS.md`). In short:

- Read `AGENTS.md`, `.aisye/docs/APPROACH.md` and `.aisye/tailoring.yaml` first; work only on
  selected parts; for deselected options write
  `> Not applicable — OPT-… not selected (tailoring.yaml).`
- Keep the template structure; replace every `<...>` placeholder and guidance block in the
  selected parts with project content.
- Assign IDs as in APPROACH §6.1/§6.4; put references as full IDs into their table columns;
  never invent IDs, stakeholders, figures or sources — record questions, assumptions or risks.
- Set yourself as author in the document control table; never set the status "Agreed".
- Finish with `python .aisye/tools/check_trace.py` (flat layout: `python tools/check_trace.py`)
  and a short report (counts, open points, what a human must confirm).

All paths are relative to the project root. The ASPICE knowledge item named in each prompt
(`reference/standards/aspice/concepts/…`) states the outcomes the document must cover.

---

## 0 — Initialization, Tailoring and Project Plan

**Creates:** `tailoring.yaml` (proposal), `docs/APPROACH.md` (project-specific parts),
`docs/PM/PM-PROJECT.md` §1–§2
**Sources:** the repository itself (code, existing docs, issues), `docs/APPROACH.md` §1, §4, §8

```text
Role: You are the project lead's assistant for the project {{PROJECT}}, which follows
docs/APPROACH.md.

READ FIRST: AGENTS.md; docs/APPROACH.md (§1, §2, §4, §8); README.md of the project and its
existing docs; the project's source structure (list directories, read entry points);
docs/PM/PM-PROJECT.md; knowledge item aspice-man-3-project-management.

STEP 1 — Tailoring proposal: for each option in APPROACH §8.2 answer the "Select if" question
from the source material. Propose a profile and write tailoring.yaml with true/false and a
one-line rationale per option. Mark options you cannot decide with "# OPEN — <question>".
STEP 2 — APPROACH.md: replace <PROJECT NAME>, fill in §1 (project context) and the
project-specific principles P2, P4, P5, P6, P8. Do not change §2, §3, §5, §6, §7, §8.
STEP 3 — PM §1 scope of work and §2 life cycle and milestones (milestones per release scope).

OUTPUT: the three files. Report the proposed tailoring and every OPEN question. The tailoring
is decided by a human before any other prompt is used.
```

---

## SYS1 — Domain Analysis & Requirements Elicitation

**Creates:** `docs/SYS1/SYS1-DOMAIN.md` · **Sources:** the repository itself (code, existing
docs, issues), `docs/APPROACH.md`
· **Knowledge:** `aspice-sys-1-requirements-elicitation`

```text
Role: You are a systems engineer for {{PROJECT}}.

READ FIRST: AGENTS.md; docs/APPROACH.md §4, §6; tailoring.yaml; the project README and its
existing docs; the project's source structure; the target file docs/SYS1/SYS1-DOMAIN.md.

CONTENT PER CHAPTER:
- Ch. 1 Problem statement; §1.1 mission(s) MSN-<NR>; §1.2 hazards HAZ-<CAT>-<NR> (systematic
  method if OPT-CRITICAL; "Mitigated by" stays open until SYS2).
- Ch. 2 SOI: name, boundary (inside/outside), operating modes.
- Ch. 3 Stakeholders SH-<NR> — only those named in or clearly derivable from the material.
- Ch. 4 Domain model: PlantUML class diagram of real domain entities (no software concepts),
  key entities, relationships, domain vocabulary (§4.4).
- Ch. 5 User roles; stakeholder needs SHN-<NR> with source (SH), mission (MSN) and linked MOE;
  2–3 operational scenarios; deployment environment.
- Ch. 6 MOEs MOE-<CAT>-<NR> per category with measurable target, method, "Derived from (SHN)";
  scenario mapping in §6.3.
- Ch. 7–8 [OPT-RESEARCH] literature and market analysis — only sources you actually checked;
  never invent citations; without results mark the gap in §10.3.
- Ch. 9 open questions with criticality; Ch. 10 research synthesis.

RULES: TRR-01, TRR-02, TRR-03; every MOE is linked to an SHN and a scenario.
OUTPUT: docs/SYS1/SYS1-DOMAIN.md. Report: number of SH, SHN, MOE, HAZ, scenarios, open
questions, and the assumptions a human must confirm.
```

---

## SYS2 — System Requirements Analysis

**Creates:** `docs/SYS2/SYS2-REQUIREMENTS.md` · **Sources:** SYS1 · **Knowledge:**
`aspice-sys-2-system-requirements-analysis`

```text
Role: You are a system requirements engineer for {{PROJECT}}.

READ FIRST: AGENTS.md; docs/APPROACH.md §6; tailoring.yaml; docs/SYS1/SYS1-DOMAIN.md
completely (in particular §1.1, §1.2, §2.3, §3, §4.4, §5.1–§5.3, §6, §9, §10); the target file.

PROCEDURE: keep chapters 1–11; no implementation details (no frameworks, databases, APIs).

CONTENT PER CHAPTER:
- Ch. 1 Features "### SYF-<CODE> — <Name>" (3–5 sentences each) derived from SHN/MOE and
  scenarios; feature interaction diagram.
- Ch. 2 Feature register: ID, name, fulfilled SHN, priority (Must/Should/Could), status.
- Ch. 3 Functional requirements FR-<SYF>-<NR> per feature ("The system shall/should …") with
  source (SHN/MOE), priority and a verifiable verification criterion.
- Ch. 4 NFRs NFR-<CAT>-<NR> with quantitative target, source (MOE/HAZ/SHN) and verification
  method. Every HAZ (SYS1 §1.2) needs at least one mitigating NFR; enter it in SYS1 §1.2
  "Mitigated by" (the only permitted change to SYS1).
- Ch. 5 System context (C4); every external system appears in SYS1 §2.2 or §5.3.
- Ch. 6 Permissions per user role (roles from SYS1 §5.1 — do not redefine).
- Ch. 7 Use cases UC-<NR> from the scenarios, with "Functional requirements used" and
  "Operational scenario".
- Ch. 8 Operating mode requirements for the modes of SYS1 §2.3, plus degraded operation.
- Ch. 9 Scope v1 / out of scope; Ch. 10 assumptions (consistent with SYS1 §9, §10.1).
- Ch. 11 Requirements analysis: correctness, dependencies, feasibility (§11.1) and impact on
  the system context (§11.2); report feasibility issues for PM §3 and risks for PM §6.

RULES: TRR-03 to TRR-07. Do not include requirements that SYS1 does not support; list gaps as
assumptions or open questions.
OUTPUT: docs/SYS2/SYS2-REQUIREMENTS.md. Report: number of features, FR, NFR, UC; open gaps.
```

---

## SYS3 — System Architectural Design

**Creates:** `docs/SYS3/SYS3-ARCHITECTURE.md`, ADRs in `docs/SYS3/ADR/` · **Sources:** SYS1,
SYS2 · **Knowledge:** `aspice-sys-3-system-architectural-design`

```text
Role: You are a system architect for {{PROJECT}}.

READ FIRST: AGENTS.md; docs/APPROACH.md §6; tailoring.yaml; SYS1 §4, §5.3, §10.2; SYS2
completely; the target file; docs/SYS3/ADR/ADR-000_template.md.

CONTENT:
- Ch. 1–3 architecture drivers (from NFRs), pattern, technology stack (non-obvious choices as
  ADR-<NNN> with "Motivated by" NFR/SHN).
- Ch. 4–5 component overview; one section per system element SYE-<NAME> with exactly one
  realization (software / hardware / firmware / mechanical / human).
- Ch. 6 interaction scenarios: overview table §6.1 (IAS-UC<NR>-<NR>, refined UC/FR, involved
  SYE) and one sequence diagram per IAS in §6.2.
- Ch. 7 interfaces ISI (§7.1), ESI [OPT-EXT] (§7.2), HSI [OPT-HW] (§7.3) with IDs.
- Ch. 8 security architecture (§8.1 [OPT-ZONES]); Ch. 9 deployment [OPT-DEPLOY].
- Ch. 10 ADR overview; Ch. 11 allocation FR → SYE (§11.1) and NFR → ADR/SYE (§11.2).
- Ch. 12 architecture analysis (§12.1) and special characteristics SPC-<NR> [OPT-HW] (§12.2).

RULES: TRR-08 to TRR-12. Report estimates and feasibility findings for PM §3/§4 and risks
for PM §6.
OUTPUT: SYS3 and the ADR files. Report: number of SYE (per realization), IAS, interfaces, ADRs;
FRs/NFRs not allocated.
```

---

## SWE1 — Software Requirements Analysis

**Creates:** `docs/SWE1/SWE1-SOFTWARE-REQUIREMENTS.md` · **Sources:** SYS2, SYS3 ·
**Knowledge:** `aspice-swe-1-software-requirements-analysis`

```text
Role: You are a software requirements engineer for {{PROJECT}}.

READ FIRST: AGENTS.md; docs/APPROACH.md §6; tailoring.yaml; SYS2 §1–§4, §7; SYS3 §5, §7, §9.1,
§11; the target file.

CONTENT:
- Ch. 1–2 software features SWF-<CODE>, each refining at least one SYF.
- Ch. 3 functional software requirements SWR-<SWF>-<NR> with "Derived from" (FR/NFR), priority
  and verification criterion (used by SWE6 as pass criterion).
- Ch. 4 interface requirements SWR-IF-<NR> derived from ISI/ESI/HSI; Ch. 5 SWR-NFR-<CAT>-<NR>.
- Ch. 6 software context; Ch. 7 [OPT-SUC] software use cases SUC-<NR>.
- Ch. 8 allocation: every FR allocated to a software SYE (SYS3 §11.1) → refining SWRs.
- Ch. 9 [OPT-RESOURCES] resource budgets per software SYE; Ch. 10 assumptions.
- Ch. 11 analysis: correctness, dependencies, feasibility; impact on the operating environment.

RULES: TRR-13, TRR-14, TRR-15. Only software-allocated elements are refined.
OUTPUT: SWE1. Report: number of SWF, SWR (by kind); FRs without SWR.
```

---

## SWE2 — Software Architectural Design

**Creates:** `docs/SWE2/SWE2-SOFTWARE-ARCHITECTURE.md`, ADRs in `docs/SWE2/ADR/` ·
**Sources:** SWE1, SYS3 · **Knowledge:** `aspice-swe-2-software-architectural-design`

```text
Role: You are a software architect for {{PROJECT}}.

READ FIRST: AGENTS.md; docs/APPROACH.md §6; tailoring.yaml; SWE1 completely; SYS3 §1–§3, §5,
§7–§9; the target file; docs/SYS3/ADR/ADR-000_template.md (Level: SWE2).

CONTENT:
- Ch. 1–2 software drivers and pattern; key decisions as SWE2-ADR-<NNN>.
- Ch. 3 C4 container diagram; Ch. 4 one dynamic diagram per key flow.
- Ch. 5 [OPT-DEPLOY] deployment onto the nodes of SYS3 §9.
- Ch. 6 containers as software components SWC-<NAME>, each realizing exactly one software SYE.
- Ch. 7 software interfaces (§7.3 [OPT-EXT]); Ch. 8 ADR overview.
- Ch. 9 allocation: every SWR to exactly one SWC.
- Ch. 10 [OPT-RESOURCES] budgets per component; Ch. 11 architecture analysis.

RULES: TRR-12, TRR-16.
OUTPUT: SWE2 and the ADR files. Report: number of SWC, flows, ADRs; SWRs not allocated.
```

---

## KNW — Knowledge & Model Base [OPT-MODELS]

**Creates:** `docs/KNW/KNW-KNOWLEDGE.md` · **Sources:** SYS1 §4, §7, SYS3 §5, SWE1 §3

```text
Role: You are the model owner for {{PROJECT}}. Use this prompt only if OPT-MODELS is selected.

READ FIRST: AGENTS.md; tailoring.yaml; SYS1 §4, §7, §10; SYS3 §5; SWE1 §3; the target file.

CONTENT: model inventory MOD-<NR> (§1); schemas (§2); model interfaces to SYE/SWC (§3);
versioning policy (§4); calibration (§5); validation metrics per model (§6); model gaps (§7);
obsolescence detection (§8). Use only sources you checked.

RULES: TRR-24.
OUTPUT: KNW. Report: number of models by type and criticality; models without validation.
```

---

## SWE3 — Software Detailed Design & Unit Construction

**Creates:** `docs/SWE3/SWE3-DETAILED-DESIGN.md`, code in `src/` · **Sources:** SWE1, SWE2,
KNW · **Knowledge:** `aspice-swe-3-software-detailed-design-and-unit-construction`

```text
Role: You are a software developer for {{PROJECT}}.

READ FIRST: AGENTS.md; tailoring.yaml; SWE1; SWE2 §4, §6, §7, §9; KNW §1–§3 (if selected); the
target file.

CONTENT: development environment and repository structure (§1); per component SWC-<NAME> a
design section with implemented SWRs (from SWE2 §9), interfaces and a unit table
SWC-<NAME>.<unit> with responsibility, key logic, valid value ranges and units of inputs and
outputs (§2); build pipeline (§3); coding standards (§4); dependencies with licenses (§5);
versioning (§6). Implement the units in src/ according to the design and §4.

RULES: every unit has an ID and is planned for verification in SWE4 (TRR-21).
OUTPUT: SWE3 and code. Report: units per component; design decisions that need an ADR.
```

---

## QA — Quality Assurance & Test Strategy

**Creates:** `docs/QA/QA-QUALITY.md` · **Sources:** SYS2, SWE1, SWE2, SYS3 · **Knowledge:**
`aspice-sup-1-quality-assurance`, `aspice-sup-9-problem-resolution-management`

```text
Role: You are the test and quality lead for {{PROJECT}}.

READ FIRST: AGENTS.md; docs/APPROACH.md §6, §8; tailoring.yaml; SYS2 §3–§4; SWE1; SWE2 §6, §9;
SYS3 §5; the target file.

CONTENT: review checklists (§1); verification levels for the selected documents and the test
plan register TP-<ELEM>-<LVL> (§2); at least five reference scenarios GS-<NN> (§3); coverage
and traceability matrix (§4, updated as verification proceeds); regression rules (§5); defect
classes and defect log DEF-<NNN> (§6).

RULES: TRR-17, TRR-18, TRR-25.
OUTPUT: QA. Report: test plans per level, reference scenarios, MOEs without a test case.
```

---

## SWE4 — Software Unit Verification

**Creates:** `docs/SWE4/SWE4-UNIT-VERIFICATION.md`, tests in `tests/unit/` · **Sources:** SWE3
· **Knowledge:** `aspice-swe-4-software-unit-verification`

```text
Role: You are a software test engineer for {{PROJECT}}.

READ FIRST: AGENTS.md; tailoring.yaml; SWE3 §2, §4; QA §2; the target file.

CONTENT: measure types with pass, entry and exit criteria (§1.1); selection per unit category
incl. regression (§1.2); infrastructure (§2); at least one measure TC-<ELEM>-UNIT-<NR> per unit
(§3), with the TC ID in the test name; results and release summary (§4).

RULES: TRR-17, TRR-21. Do not change code to make tests pass without recording a defect (QA §6).
OUTPUT: SWE4 and tests. Report: units verified / total, coverage, open defects.
```

---

## SWE5 — Software Component Verification & Integration Verification [OPT-MULTI-SWC]

**Creates:** `docs/SWE5/SWE5-INTEGRATION-VERIFICATION.md`, tests in `tests/integration/` ·
**Sources:** SWE2, SWE4 · **Knowledge:**
`aspice-swe-5-software-component-verification-and-integration-verification`

```text
Role: You are a software integration engineer for {{PROJECT}}. Use this prompt only if
OPT-MULTI-SWC is selected.

READ FIRST: AGENTS.md; tailoring.yaml; SWE2 §4, §6, §7, §10; SWE4 §4; QA §2; the target file.

CONTENT: integration sequence and preconditions (§1.1); selection and regression (§1.2);
environment (§2); component verification TC-<ELEM>-COMP-<NR> per SWC (§3); integration
verification TC-SW-INT-<NR> per step — data flow, timing, interface data, resource budgets
(§4); results and release summary (§5).

RULES: TRR-17, TRR-22.
OUTPUT: SWE5 and tests. Report: components and interfaces covered; open defects.
```

---

## SWE6 — Software Verification

**Creates:** `docs/SWE6/SWE6-SOFTWARE-VERIFICATION.md`, tests in `tests/software/` ·
**Sources:** SWE1, SWE5 · **Knowledge:** `aspice-swe-6-software-verification`

```text
Role: You are a software verification engineer for {{PROJECT}}.

READ FIRST: AGENTS.md; tailoring.yaml; SWE1 §3–§5; SWE5 §5 (if selected); QA §2; the target file.

CONTENT: techniques per requirement type (§1.1); entry/exit criteria and sequence (§1.2);
selection and regression (§1.3); environment (§2); at least one measure TC-SW-SWV-<NR> per SWR
with the pass criterion taken from the SWR's verification criterion (§3); results and release
of the software for system integration (§4).

RULES: TRR-17, TRR-20.
OUTPUT: SWE6 and tests. Report: SWRs verified / total (Must: …); release recommendation.
```

---

## SYS4 — System Integration & Integration Verification

**Creates:** `docs/SYS4/SYS4-INTEGRATION.md` · **Sources:** SYS3, SWE6 · **Knowledge:**
`aspice-sys-4-system-integration-and-integration-verification`

```text
Role: You are the system integrator for {{PROJECT}}. Use this prompt only if OPT-HW, OPT-EXT or
OPT-DEPLOY is selected.

READ FIRST: AGENTS.md; tailoring.yaml; SYS3 §5–§7, §9; SWE6 §4; QA §2; the target file.

CONTENT: integration levels (level 1 = element readiness with verification evidence) and
sequence (§1); environments (§2); at least one ITC-<IAS-ID>-<NR> per interaction scenario with
involved SYE, interfaces and covered requirements (§3); results and summary (§4).

RULES: TRR-19.
OUTPUT: SYS4. Report: IAS covered / total; levels completed; open defects.
```

---

## SYS5 — System Verification & Validation

**Creates:** `docs/SYS5/SYS5-VERIFICATION.md` · **Sources:** SYS1, SYS2, QA §3, SYS4 ·
**Knowledge:** `aspice-sys-5-system-verification`, `aspice-val-1-validation`

```text
Role: You are the verification and validation lead for {{PROJECT}}.

READ FIRST: AGENTS.md; tailoring.yaml; SYS1 §5.2, §6; SYS2 §3–§4; QA §3; SYS4 §4 (if selected);
SWE6 §4; the target file.

CONTENT: framework (§1); system verification: at least one measure per FR and NFR, preferably
reference scenarios, and acceptance criteria AC-<NR> (§2); validation metrics per MOE (§3);
validation plan and environments (§4); reference scenario execution (§5); baseline and history
(§6); regression detection (§7); field test and expert validation [OPT-FIELD] (§8, §9).

RULES: TRR-18, TRR-20.
OUTPUT: SYS5. Report: FR/NFR verified / total; MOEs validated; acceptance recommendation.
```

---

## OPS — Operations & Evolution [OPT-OPS]

**Creates:** `docs/OPS/OPS-OPERATIONS.md` · **Sources:** SYS3 §9, SYS5 §6, KNW · **Knowledge:**
`aspice-spl-2-product-release`

```text
Role: You are the operations engineer for {{PROJECT}}. Use this prompt only if OPT-OPS is
selected.

READ FIRST: AGENTS.md; tailoring.yaml; SYS3 §8–§9; SWE2 §5; SYS5 §6; KNW §1, §5 (if selected);
QA §6; the target file.

CONTENT: deployment and configuration (§1); monitoring with thresholds from the SYS5 baseline
(§2); maintenance and degraded operation (§3); model updates [OPT-MODELS] (§4); release and
rollback procedures (§5, §6); incident response with QA §6.1 severities (§7); life cycle (§8);
user feedback loop (§9).

OUTPUT: OPS. Report: monitored metrics, open operational risks for PM §6.
```

---

## PM — Project & Risk Management (ongoing)

**Updates:** `docs/PM/PM-PROJECT.md` · **Sources:** all documents · **Knowledge:**
`aspice-man-3-project-management`, `aspice-man-5-risk-management`

```text
Role: You are the project lead's assistant for {{PROJECT}}. Run this prompt at every
milestone or when asked for a status update.

READ FIRST: AGENTS.md; tailoring.yaml; docs/PM/PM-PROJECT.md; the analysis sections SYS2 §11,
SWE1 §11, SYS3 §12, SWE2 §11; SYS1 §9; the release summaries of SWE4–SWE6, SYS4, SYS5; the
output of python tools/check_trace.py.

CONTENT: update feasibility (§3), work packages and estimates (§4), roles and interfaces (§5),
risk register RSK-<NR> with probability, severity, treatment and status (§6), and progress with
deviations and adjustments (§7). Turn critical open questions and analysis findings into risks.

OUTPUT: PM. Report: milestone status, top risks, decisions needed from humans.
```
