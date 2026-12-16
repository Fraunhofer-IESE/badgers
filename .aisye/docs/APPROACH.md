# Badgers — Project Approach & Process Overview

This document is the entry point to the project documentation. It describes the
systems engineering process, maps the process areas at system level (SYS1–SYS5),
software level (SWE1–SWE6) and the cross-cutting areas (PM, KNW, QA, OPS) to their
documentation artifacts, sets the engineering principles, and defines the Traceability
Information Model (TIM) for all artifacts.

**Read this document first** (AI agents: read `AGENTS.md` first). Working order:
SYS1 → SYS2 → SYS3 → SWE1 → SWE2 → SWE3 → SWE4 → SWE5 → SWE6 → SYS4 → SYS5 → OPS.
PM starts with the project and runs throughout; QA accompanies all phases from SYS2
onwards; KNW runs in parallel from SYS3 onwards. Which documents and sections apply is
decided once, at project start, in `tailoring.yaml` (§8).
Verification measures (SWE4–SWE6, SYS4, SYS5) are specified as soon as their basis on
the left side of the V-model (§3) exists — not only after implementation.

> **Numbering rule:** A numbered process area (SYS*n*, SWE*n*) corresponds exactly to the
> ASPICE process with the same number (SYS.*n*, SWE.*n*). Project extensions without a
> direct ASPICE counterpart use a letter code (PM, KNW, QA, OPS).

**Document control** (see APPROACH §7.2)

| Status | Version | Authors | Reviewed by | Agreed with | Date |
|---|---|---|---|---|---|
| Draft | 0.1 | `agent:copilot` | `<pending>` | `<pending>` | 2026-12-07 |

---

## 1. Project Context

> Describe in 3–5 sentences what this project is about: What is the system, who is it
> developed for, in which context does it operate, and what is its primary benefit or
> mission?

| Question | Answer |
|---|---|
| What is the system? | Badgers is a Python library for augmenting existing data with data quality deficits (outliers, missing values, noise, drift, imbalance, …) so that data science pipelines can be tested and benchmarked. |
| Who is the customer / primary stakeholder? | Fraunhofer-IESE researchers and external data scientists who use the library via PyPI; contributors via the GitHub repository (Fraunhofer-IESE/badgers). |
| Operational context? | Pure Python library (CPython 3.11–3.14) used offline inside users' notebooks and pipelines; distributed on PyPI; no runtime network services. |
| Development framework? | ASPICE-based AISyE process (this document), adapted to a small open-source library team; pytest/tox CI, flake8, import-linter contracts. |
| Special requirements? | Statistical correctness and reproducibility of generated data (seeded random generators); the generator API `generate(X, **params)` is the stability contract. |

---

## 2. Process Areas

The process areas cover the complete development life cycle — from domain analysis
through system and software development to operation and evolution. They follow the
V-model of Automotive SPICE 4.0 (SYS.1–SYS.5, SWE.1–SWE.6, VAL.1): the system is first
understood as a whole, then the parts allocated to software are refined.

### 2.1 System Level (SYS1–SYS5)

| ID | Process area | ASPICE equivalent | Primary artifact |
|---|---|---|---|
| SYS1 | Domain Analysis & Requirements Elicitation | SYS.1 | `docs/SYS1/SYS1-DOMAIN.md` |
| SYS2 | System Requirements Analysis | SYS.2 | `docs/SYS2/SYS2-REQUIREMENTS.md` |
| SYS3 | System Architectural Design | SYS.3 | `docs/SYS3/SYS3-ARCHITECTURE.md` + `docs/SYS3/ADR/` |
| SYS4 | System Integration & Integration Verification | SYS.4 | `docs/SYS4/SYS4-INTEGRATION.md` |
| SYS5 | System Verification & Validation | SYS.5, VAL.1 | `docs/SYS5/SYS5-VERIFICATION.md` |

> SYS3 decomposes the system into system elements (SYE) and allocates each to hardware,
> software or another realization. Only the parts allocated to software are refined at
> software level (§2.2). Hardware development (ASPICE HWE.1–HWE.4) is out of scope for
> this template; hardware appears as SYE with interfaces.
>
> SYS5 covers verification against the system requirements from SYS2 (SYS.5 — "built
> right?") and validation against the MOEs from SYS1 (VAL.1 — "built the right thing?").

### 2.2 Software Level (SWE1–SWE6)

| ID | Process area | ASPICE equivalent | Primary artifact |
|---|---|---|---|
| SWE1 | Software Requirements Analysis | SWE.1 | `docs/SWE1/SWE1-SOFTWARE-REQUIREMENTS.md` + `docs/SWE1/ADR/` |
| SWE2 | Software Architectural Design | SWE.2 | `docs/SWE2/SWE2-SOFTWARE-ARCHITECTURE.md` + `docs/SWE2/ADR/` |
| SWE3 | Software Detailed Design & Unit Construction | SWE.3 | `docs/SWE3/SWE3-DETAILED-DESIGN.md` |
| SWE4 | Software Unit Verification | SWE.4 | `docs/SWE4/SWE4-UNIT-VERIFICATION.md` |
| SWE5 | Software Component Verification & Integration Verification | SWE.5 | `docs/SWE5/SWE5-INTEGRATION-VERIFICATION.md` |
| SWE6 | Software Verification | SWE.6 | `docs/SWE6/SWE6-SOFTWARE-VERIFICATION.md` |

> SWE1 derives the software-specific requirements from the system requirements (SYS2)
> and the system architecture (SYS3): software features, interfaces, resource budgets
> and software NFRs. The allocation table (SWE1 §8) ensures traceability from system to
> software requirements.
>
> SWE2 defines the software architecture at container level (C4 level 2) and breaks the
> system architecture from SYS3 down to the software implementation.
>
> SWE3 describes the detailed design per software component, the development
> environment, coding standards and build pipeline — the basis for the code in `src/`.
>
> SWE4–SWE6 form the right side of the software V: SWE4 verifies the units against the
> detailed design (SWE3), SWE5 verifies the components and their integration against the
> software architecture (SWE2), SWE6 verifies the integrated software against the
> software requirements (SWE1). Only software released by SWE6 enters system
> integration (SYS4).

### 2.3 Cross-Cutting Areas (Project Extensions)

| ID | Process area | ASPICE relation | Primary artifact |
|---|---|---|---|
| KNW | Knowledge & Model Base | complements SWE.3; for ML models see MLE.1–MLE.4, SUP.11 | `docs/KNW/KNW-KNOWLEDGE.md` |
| QA | Quality Assurance & Test Strategy | SUP.1; overall test strategy | `docs/QA/QA-QUALITY.md` |
| OPS | Operations & Evolution | SPL.2 | `docs/OPS/OPS-OPERATIONS.md` |
| PM | Project & Risk Management | MAN.3, MAN.5 | `docs/PM/PM-PROJECT.md` |

> PM plans and monitors the project: scope, life cycle and milestones, feasibility, work
> packages and estimates, roles (including AI agents and human decision points) and the
> risk register.
>
> KNW documents algorithms, models, reference data and calibration procedures — the
> practice area inherited from the AISE approach. Models are maintained artifacts with
> their own life cycle and are therefore kept separate from the detailed design (SWE3).
>
> QA defines the review strategy, the overview of verification levels with the test plan
> register, the reference scenarios (golden scenarios), the consolidated traceability
> matrix and defect management. It applies across all phases. The verification measures
> themselves are documented at their level (SWE4–SWE6, SYS4, SYS5).
>
> OPS describes deployment, monitoring, maintenance and the feedback of operational
> experience into development.

### 2.4 Project Folders and Files

```
Instantiated repository (recommended for existing repos):

.aisye/
  AGENTS.md       Instructions for AI agents working with this process
  tailoring.yaml  Tailoring of this project: profile and selected options (§8)
  prompts.md      Prompts for coding agents per process area
  docs/           Project documentation — the templates are filled in place
  tools/          check_trace.py — checks tailoring, placeholders, references and traceability rules

Everything else (code, tests, project docs, CI) belongs to the repository and is left as is.
Flat template layout (this master copy): the same files sit at the repository root, plus
reference/ — the read-only ASPICE 4.0 knowledge bundle (OKF), which is not project content.
```
---

## 3. Life Cycle and Document Relationships

The process areas form a V-model: the left side specifies from system to software, the
right side integrates and verifies from software to system. Each level on the right
verifies against the opposite level on the left (`···`).

```
Specification                                  Integration & Verification

SYS1 Domain & Elicitation ···················· SYS5 Validation (VAL.1, against MOEs)
 SYS2 System Requirements ···················· SYS5 System Verification (SYS.5)
  SYS3 System Architecture ··················· SYS4 System Integration & Verification (SYS.4)
   SWE1 SW Requirements ······················ SWE6 Software Verification (SWE.6)
    SWE2 SW Architecture ····················· SWE5 Component & Integration Verification (SWE.5)
     SWE3 Detailed Design & Construction ····· SWE4 Unit Verification (SWE.4)
                         └──── src/ + tests/ ────┘

Cross-cutting:  KNW Knowledge & Model Base (from SYS3)   QA Quality Assurance (all phases)
                OPS Operations & Evolution (after SYS5; feedback into SYS2, SWE3, KNW)
                PM Project & Risk Management (from the start; plans and monitors all areas)
```

```plantuml
@startuml
skinparam defaultFontSize 11
skinparam arrowColor #555555
skinparam rectangleBorderColor #2E86C1
skinparam rectangleBackgroundColor #D6EAF8

skinparam rectangle {
  BackgroundColor<<swe>>    #D5F5E3
  BorderColor<<swe>>        #1E8449
  BackgroundColor<<xcut>>   #FCF3CF
  BorderColor<<xcut>>       #B7950B
}

left to right direction

rectangle "SYS1\n(SYS.1)\nDomain Analysis\n& Elicitation" as S1
rectangle "SYS2\n(SYS.2)\nSystem\nRequirements" as S2
rectangle "SYS3\n(SYS.3)\nSystem\nArchitecture" as S3
rectangle "SYS4\n(SYS.4)\nSystem\nIntegration" as S4
rectangle "SYS5\n(SYS.5, VAL.1)\nVerification\n& Validation" as S5

rectangle "SWE1\n(SWE.1)\nSoftware\nRequirements" <<swe>> as SW1
rectangle "SWE2\n(SWE.2)\nSoftware\nArchitecture" <<swe>> as SW2
rectangle "SWE3\n(SWE.3)\nDetailed Design\n& Construction" <<swe>> as SW3
rectangle "SWE4\n(SWE.4)\nUnit\nVerification" <<swe>> as SW4
rectangle "SWE5\n(SWE.5)\nComponent &\nIntegration Verif." <<swe>> as SW5
rectangle "SWE6\n(SWE.6)\nSoftware\nVerification" <<swe>> as SW6

rectangle "KNW\nKnowledge &\nModel Base" <<xcut>> as KNW
rectangle "QA\nQuality\nAssurance" <<xcut>> as QA
rectangle "OPS\nOperations &\nEvolution" <<xcut>> as OPS
rectangle "PM\nProject & Risk\nManagement" <<xcut>> as PM

rectangle "docs/SYS3/\nADR/" as ADR #FDEBD0
rectangle "src/ + tests/" as CODE #EAEDED
rectangle "Traceability\nMatrix (TIM)" as TIM #E8DAEF

S1 --> S2 : stakeholder needs\n+ domain model\n+ MOEs + vocabulary
S2 --> S3 : system requirements\n+ NFRs
S2 --> SW1 : FR / NFR
S3 --> SW1 : software-allocated\nsystem elements
SW1 --> SW2 : SW requirements\n+ SW interfaces\n+ resource budgets
S3 --> SW2 : system\narchitecture
SW2 --> SW3 : container\nstructure
S3 --> KNW : model\ninterfaces
KNW --> SW3 : algorithms\n& models
SW3 --> CODE : implementation
CODE --> SW4 : units
SW4 --> SW5 : verified\nunits
SW2 --> SW5 : verification\nbasis
SW5 --> SW6 : integrated\nsoftware
SW1 --> SW6 : verification\nbasis
SW6 --> S4 : verified\nsoftware
S3 --> S4 : IAS, ISI / ESI / HSI
S4 --> S5 : integrated\nsystem
S2 --> S5 : verification\nbasis
QA --> SW4 : test strategy
QA --> S5 : reference\nscenarios
S5 --> OPS : validation\nbaseline
OPS --> KNW : model\nupdates
OPS --> SW3 : change\nrequests
PM --> S1 : scope, plan\n& risks
S3 --> ADR : records\ndecisions
ADR --> S3 : informs\narchitecture
S1 --> TIM : MSN, HAZ, SH,\nSHN, MOE
S2 --> TIM : SYF, FR, NFR, UC
S3 --> TIM : ADR, SYE, ISI,\nESI, HSI, IAS
S4 --> TIM : ITC
SW6 --> TIM : TC, TR\n(SWE4–SWE6)
QA --> TIM : TP, GS, DEF
PM --> TIM : RSK

legend right
  |= Color    |= Level                               |
  |<#D6EAF8>  | System process area (SYS)            |
  |<#D5F5E3>  | Software process area (SWE)          |
  |<#FCF3CF>  | Cross-cutting area (PM, KNW, QA, OPS)    |
  |<#FDEBD0>  | Supporting artifact                  |
  |<#EAEDED>  | Implementation artifact              |
  |<#E8DAEF>  | Overarching control artifact         |
endlegend

@enduml
```

### Dependency Overview

| Transition | Produced (source) | Used by |
|---|---|---|
| SYS1 → SYS2 | Stakeholder needs, MOEs, domain model, vocabulary (SYS1) | SYS2 system requirements |
| SYS2 → SYS3 | Functional and non-functional requirements, use cases (SYS2) | SYS3 architecture drivers |
| SYS3 → SWE1 | System elements with software allocation, interfaces (SYS3 + ADRs) | SWE1 software requirements |
| SWE1 → SWE2 | Software requirements, resource budgets (SWE1) | SWE2 software architecture |
| SWE2 → SWE3 | Container/component structure, software interfaces (SWE2) | SWE3 detailed design |
| SYS3 / SWE1 → KNW | Model needs and model interfaces | KNW model inventory |
| KNW → SWE3 / SYS5 | Algorithms, models, reference data (KNW) | SWE3 implementation, SYS5 model validation |
| SWE3 → SWE4 | Units and detailed design (SWE3 §2), code in `src/` | SWE4 unit verification |
| SWE2 → SWE5 | Components, flows, interfaces (SWE2 §4, §6, §7) | SWE5 component & integration verification |
| SWE4 → SWE5 | Verified units | SWE5 integration |
| SWE1 → SWE6 | Software requirements with verification criteria | SWE6 software verification |
| SWE5 → SWE6 | Fully integrated software | SWE6 software verification |
| SWE6 → SYS4 | Verified, released software | SYS4 system integration |
| SYS3 → SYS4 | Interaction scenarios (IAS), interfaces (ISI/ESI/HSI) | SYS4 integration test cases (ITC) |
| SYS4 → SYS5 | Integrated system, ITC results | SYS5 verification & validation |
| QA → SYS5 | Reference scenarios (golden scenarios) | SYS5 verification & validation |
| SYS5 → OPS | Validation baseline | OPS monitoring thresholds |
| OPS → SYS2 / SWE3 / KNW | Operational experience, user feedback | New requirements, changes, model updates |
| PM → all | Scope, life cycle, milestones, work packages, risks (PM) | All process areas |
| SYS2 / SWE1 / SYS3 / SWE2 → PM | Analysis results, feasibility, estimates (SYS2 §11, SWE1 §11, SYS3 §12, SWE2 §11) | PM estimates and risks |

> The complete ASPICE flow: Stakeholder Needs (SYS.1) → System Requirements (SYS.2)
> → System Architecture (SYS.3) → Software Requirements (SWE.1) → Software Architecture
> (SWE.2) → Detailed Design & Unit Construction (SWE.3) → Software Unit Verification
> (SWE.4) → Software Component Verification & Integration Verification (SWE.5) →
> Software Verification (SWE.6) → System Integration & Integration Verification (SYS.4) →
> System Verification (SYS.5) → Validation (VAL.1). Traceability must be complete across
> this entire chain.

---

## 4. Engineering Principles

These principles apply to all process areas. They are binding for all design,
implementation and review decisions.

### P1 — Domain First, Specification Second

The domain knowledge developed in SYS1 is a prerequisite for meaningful requirements.
No requirements document without a completed domain model. Research findings constrain
architecture decisions.

### P3 — Traceability of All Artifacts

Every requirement, every architecture decision and every test case is traceable via the
Traceability Information Model (§6). No test case without a requirement. No
architecture decision without an ADR. No requirement without an MOE or stakeholder
source.

The traceability chain follows the ASPICE bidirectional traceability model:
Stakeholder Requirements (SYS.1) → System Requirements (SYS.2) → System Architecture
(SYS.3) → Software Requirements & Design (SWE.1–SWE.3) → Software Verification
(SWE.4–SWE.6) → System Integration & Verification (SYS.4–SYS.5).

### P4 — Library, Not Decision Maker

Badgers transforms data only under explicit user invocation (`generate(X, **params)`);
it never makes autonomous decisions and never sends user data anywhere. The human in
the loop is the library user, who stays responsible for validating generated test data
before using it in experiments.

### P5 — Reproducibility Is Non-Negotiable

Every generator must be reproducible: results depend only on the input data, the
parameters and the seeded random generator (`random_generator`). No hidden global RNG
state, no wall-clock or environment dependence.

### P6 — Statistical Algorithms Are Versioned in Git

Generators, selectors and data-generating-process backends are maintained as Python
code in Git with seeded reference examples; benchmark baselines in `.benchmarks/` are
the reference data for performance. There is no separately calibrated model life cycle
(KNW is not selected unless tailoring decides otherwise).

### P7 — Distinguish Integration and Production Environments Explicitly

Distinguish explicitly between development, test and production environments. Switching
environments happens through configuration only — never through code changes.

### P8 — No Data Leaves the User's Machine

Badgers runs offline in the user's environment; it collects no telemetry and requires no
network access at runtime. Data used in CI pipelines and benchmarks must stay
non-sensitive (synthetic or public datasets only — no personal or confidential data in
the repository).

### P9 — Fail Early, Fail Safe

Subsystem failures are handled by defined failover and degradation strategies, not by
silent errors. Alerting and logging have higher priority than recovery. Validate
preconditions before initializing expensive resources.

---

## 5. Relationship to ASPICE

The process framework maps the ASPICE 4.0 chains for system engineering (SYS.1–SYS.5),
software engineering (SWE.1–SWE.6) and validation (VAL.1) into an integrated structure
optimized for project practice. Full conformity is not a goal; the numbering rule (see
introduction) does, however, allow a direct mapping to ASPICE processes. Every ASPICE
process named in this section is described as a knowledge item in
`reference/standards/aspice/` (start at `index.md`); the authoritative source is the PAM
4.0 itself, available from https://vda-qmc.de/en/automotive-spice/.

### 5.1 System Level (ASPICE SYS.1–SYS.5, VAL.1)

| ASPICE | Process name | Project process area | Content |
|---|---|---|---|
| **SYS.1** | Requirements Elicitation | **SYS1** — Domain Analysis & Elicitation | Stakeholder identification, needs analysis, operational context, MOEs |
| **SYS.2** | System Requirements Analysis | **SYS2** — System Requirements Analysis | Functional & non-functional requirements, system context, use cases |
| **SYS.3** | System Architectural Design | **SYS3** — System Architectural Design | Decomposition into system elements, HW/SW allocation, interfaces, ADRs |
| **SYS.4** | System Integration and Integration Verification | **SYS4** — System Integration & Integration Verification | Integration strategy, integration sequence, integration test cases (ITC) per IAS |
| **SYS.5** | System Verification | **SYS5** — System Verification (§2) | Verification measures against FR/NFR, acceptance criteria |
| **VAL.1** | Validation | **SYS5** — Validation (§3 ff.) | Validation against MOEs, field test, expert review, baseline |

### 5.2 Software Level (ASPICE SWE.1–SWE.6)

| ASPICE | Process name | Project process area | Content |
|---|---|---|---|
| **SWE.1** | Software Requirements Analysis | **SWE1** — Software Requirements Analysis | Derivation from SYS2/SYS3, software features, SW interfaces, resource budgets, software NFRs, allocation table |
| **SWE.2** | Software Architectural Design | **SWE2** — Software Architecture (C4 L2) | Container diagrams, deployment, runtime model, SWE-specific ADRs |
| **SWE.3** | Software Detailed Design and Unit Construction | **SWE3** — Detailed Design & Construction (+ **KNW**) | SWE3: detailed design per component, coding standards, build pipeline. KNW: algorithm specification, model inventory, calibration procedures |
| **SWE.4** | Software Unit Verification | **SWE4** — Software Unit Verification | Static analysis, code reviews and unit tests per unit against the detailed design (`tests/unit/`) |
| **SWE.5** | Software Component Verification and Integration Verification | **SWE5** — Component & Integration Verification | Component verification against the architecture, integration sequence, integration verification (`tests/integration/`) |
| **SWE.6** | Software Verification | **SWE6** — Software Verification | Verification of the integrated software against the SW requirements (`tests/software/`) |

### 5.3 Supporting and Other Processes

| ASPICE | Process name | Project coverage |
|---|---|---|
| **SUP.1** | Quality Assurance | QA (review strategy, quality gates) |
| **SUP.8** | Configuration Management | APPROACH.md §7 (versioning, review requirements) |
| **SUP.9** | Problem Resolution Management | QA §6 (defect management) + OPS §7 (incident response) |
| **SUP.10** | Change Request Management | APPROACH.md §7.3 (change control, change impact analysis) |
| **SPL.2** | Product Release | OPS (deployment, release management) |
| **MAN.3** | Project Management | PM §1–§5, §7 (scope, life cycle, feasibility, work packages, estimates, roles, schedule, progress) |
| **MAN.5** | Risk Management | PM §6 (risk register) |
| **MLE.1–MLE.4**, **SUP.11** | Machine Learning Engineering, ML Data Management | Partly in KNW — only relevant if ML models are part of the system |
| **HWE.1–HWE.4** | Hardware Engineering | Not covered — hardware appears in SYS3 as a system element with interfaces |

> ASPICE 4.0 no longer contains the former processes SUP.2 (Verification) and SUP.7
> (Documentation). Verification is part of the respective engineering processes
> (SYS.4, SYS.5, SWE.4–SWE.6); documentation is governed by §7 and the folder
> structure (§2.4).

---

## 6. Traceability Information Model (TIM)

> The TIM defines which artifact types the project manages, which unique identifiers
> (IDs) they carry, and which traceability relationships exist between them. The goal is
> complete bidirectional traceability from the mission through system and software
> requirements to test cases and test results.

### 6.1 Artifact Types and ID Scheme

| Code | Artifact type | ID scheme | Source |
|---|---|---|---|
| **MSN** | Mission | `MSN-<NR>` | SYS1-DOMAIN §1.1 |
| **HAZ** | Hazard | `HAZ-<CAT>-<NR>` | SYS1-DOMAIN §1.2 |
| **SH** | Stakeholder | `SH-<NR>` | SYS1-DOMAIN §3 |
| **SHN** | Stakeholder need | `SHN-<NR>` | SYS1-DOMAIN §5.1 |
| **MOE** | Measure of effectiveness | `MOE-<CAT>-<NR>` | SYS1-DOMAIN §6 |
| **SYF** | System feature (release unit) | `SYF-<CODE>` | SYS2-REQUIREMENTS §1–§2 |
| **FR** | Functional requirement | `FR-<SYF>-<NR>` | SYS2-REQUIREMENTS §3 |
| **NFR** | Non-functional requirement | `NFR-<CAT>-<NR>` | SYS2-REQUIREMENTS §4 |
| **UC** | Use case | `UC-<NR>` | SYS2-REQUIREMENTS §7 |
| **ADR** | Architecture decision record | `ADR-<NNN>` (system), `SWE1-ADR-<NNN>`, `SWE2-ADR-<NNN>` (software) | SYS3/ADR/, SWE1/ADR/, SWE2/ADR/ |
| **SYE** | System element | `SYE-<NAME>` | SYS3-ARCHITECTURE §5 |
| **ISI** | Internal system interface | `ISI-<SRC>-<DST>` | SYS3-ARCHITECTURE §7.1 |
| **ESI** | External system interface | `ESI-<SRC>-<DST>` | SYS3-ARCHITECTURE §7.2 |
| **HSI** | Hardware-software interface | `HSI-<HW>-<SW>` | SYS3-ARCHITECTURE §7.3 |
| **SPC** | Special characteristic | `SPC-<NR>` | SYS3-ARCHITECTURE §12.2 |
| **IAS** | Interaction scenario | `IAS-UC<NR>-<NR>` | SYS3-ARCHITECTURE §6.1 |
| **SWF** | Software feature | `SWF-<CODE>` | SWE1-SOFTWARE-REQUIREMENTS §1–§2 |
| **SWR** | Software requirement | `SWR-<SWF>-<NR>` (functional), `SWR-IF-<NR>` (interface), `SWR-NFR-<CAT>-<NR>` (non-functional) | SWE1-SOFTWARE-REQUIREMENTS §3–§5 |
| **SUC** | Software use case | `SUC-<NR>` | SWE1-SOFTWARE-REQUIREMENTS §7 |
| **SWC** | Software component (container) | `SWC-<NAME>` | SWE2-SOFTWARE-ARCHITECTURE §6 |
| **SWU** | Software unit | `SWC-<NAME>.<unit>` | SWE3-DETAILED-DESIGN §2 |
| **MOD** | Model / knowledge asset | `MOD-<NR>` | KNW-KNOWLEDGE §1 |
| **TP** | Test plan (selection of verification measures per test object and level) | `TP-<ELEM>-<LVL>` | QA-QUALITY §2.2 |
| **TC** | Test case / verification measure (test, review, analysis) | `TC-<ELEM>-<LVL>-<NR>` | SWE4 §3, SWE5 §3–§4, SWE6 §3, SYS5 §2.1 |
| **GS** | Reference scenario (golden scenario) | `GS-<NN>` | QA-QUALITY §3 |
| **ITC** | Integration test case (system level) | `ITC-<IAS-ID>-<NR>` | SYS4-INTEGRATION §3 |
| **AC** | Acceptance criterion | `AC-<NR>` | SYS5-VERIFICATION §2.2 |
| **TR** | Test result | `TR-<TC-ID>-<YYYYMMDD>` | SWE4 §4, SWE5 §5, SWE6 §4, SYS4 §4, SYS5 §2.1 |
| **DEF** | Defect | `DEF-<NNN>` | QA-QUALITY §6.2 |
| **RSK** | Project or product risk | `RSK-<NR>` | PM-PROJECT §6 |
| **WP** | Work package | `WP-<NN>` | PM-PROJECT §4 |

**Placeholders in ID schemes:**

| Placeholder | Meaning | Example |
|---|---|---|
| `<NR>`, `<NN>`, `<NNN>` | Sequence number with a fixed number of digits as in §6.4 | `SHN-001`, `FR-TRK-01`, `ADR-003` |
| `<CAT>` | Category code in upper case | `MOE-PERF-01`, `NFR-SEC-02` |
| `<CODE>`, `<NAME>` | Meaningful code in upper case, no spaces | `SYF-TRK`, `SYE-TRACKER` |
| `<SYF>`, `<SWF>` | Code of the owning feature **without prefix** | `SYF-TRK` → `FR-TRK-01`; `SWF-API` → `SWR-API-01` |
| `<SRC>-<DST>`, `<HW>-<SW>` | Names of the connected elements without prefix | `ISI-TRACKER-CATALOG`, `HSI-RADAR-DSP` |
| `<ELEM>` | Name of the test object without prefix: the SWC (unit and component level), `SW` for the whole software (SWE5 §4, SWE6) or the SOI name for the system (SYS5) | `TP-TRACKER-UNIT`, `TC-SW-INT-01`, `TC-PARKSYS-SYSV-01` |
| `<LVL>` | Verification level: `UNIT` (SWE4), `COMP` (SWE5 §3), `INT` (SWE5 §4), `SWV` (SWE6), `SYSV` (SYS5 §2) | `TP-TRACKER-COMP`, `TC-TRACKER-COMP-02` |
| `<unit>` | Module or class name of the unit as in the code (`snake_case`) | `SWC-TRACKER.track_filter` |

> **SYF** is the control unit for release planning. A release is specified as a feature
> configuration (selection of `SYF`), not as a list of components.
>
> **References to artifacts** always use the full ID in a dedicated table column (e.g.
> "Source", "Derived from", "Covered requirements") so that the traceability rules (§6.3)
> can be checked automatically.

### 6.2 Traceability Chain

The following diagram shows the mandatory traceability relationships between artifact
types. Arrows point from the dependent artifact to its source. A gap in this chain is a
defect and must be fixed.

```plantuml
@startuml
skinparam defaultFontSize 10
skinparam rectangleBorderColor #2E86C1
skinparam rectangleBackgroundColor #D6EAF8

top to bottom direction

skinparam rectangle {
  BackgroundColor<<mission>>     #D5D8DC
  BorderColor<<mission>>         #2C3E50
  BackgroundColor<<haz>>         #FDEDEC
  BorderColor<<haz>>             #C0392B
  BackgroundColor<<stakeholder>> #EBF5FB
  BorderColor<<stakeholder>>     #1A5276
  BackgroundColor<<need>>        #D6EAF8
  BorderColor<<need>>            #2E86C1
  BackgroundColor<<moe>>         #D5F5E3
  BorderColor<<moe>>             #1E8449
  BackgroundColor<<req>>         #FDEBD0
  BorderColor<<req>>             #CA6F1E
  BackgroundColor<<arch>>        #E8DAEF
  BorderColor<<arch>>            #7D3C98
  BackgroundColor<<sw>>          #D1F2EB
  BorderColor<<sw>>              #117A65
  BackgroundColor<<test>>        #FADBD8
  BorderColor<<test>>            #CB4335
}

skinparam package {
  BorderColor      #999999
  FontStyle        bold
  FontSize         11
}

package "Domain (SYS1)" #F0F3F4 {
  rectangle "MSN\nMission"                  <<mission>>     as MSN
  rectangle "HAZ\nHazard"                   <<haz>>         as HAZ
  rectangle "SH\nStakeholder"               <<stakeholder>> as SH
  rectangle "SHN\nStakeholder Need"         <<need>>        as SHN
  rectangle "MOE\nMeasure of Effectiveness" <<moe>>         as MOE
}

package "System Requirements (SYS2)" #FEF5E7 {
  rectangle "SYF\nSystem Feature"                <<req>> as SYF
  rectangle "FR\nFunctional Requirement"         <<req>> as FR
  rectangle "NFR\nNon-functional Requirement"    <<req>> as NFR
  rectangle "UC\nUse Case"                       <<req>> as UC
}

package "System Architecture (SYS3)" #F4ECF7 {
  rectangle "ADR\nArchitecture Decision"       <<arch>> as ADR
  rectangle "SYE\nSystem Element"              <<arch>> as SYE
  rectangle "ISI / ESI / HSI\nInterfaces"      <<arch>> as IF
  rectangle "IAS\nInteraction Scenario"        <<arch>> as IAS
}

package "Software (SWE1–SWE3)" #E8F8F5 {
  rectangle "SWF\nSoftware Feature"            <<sw>> as SWF
  rectangle "SWR\nSoftware Requirement"        <<sw>> as SWR
  rectangle "SWC\nSoftware Component"          <<sw>> as SWC
  rectangle "SWU\nSoftware Unit"               <<sw>> as SWU
}

package "Verification (SWE4–SWE6, SYS4, SYS5)" #FEF0EF {
  rectangle "TP\nTest Plan"               <<test>> as TP
  rectangle "TC\nTest Case"               <<test>> as TC
  rectangle "ITC\nIntegration Test Case"  <<test>> as ITC
  rectangle "TR\nTest Result"             <<test>> as TR
}

SHN   --> MSN   : derived from
SHN   --> SH    : source
HAZ   --> MSN   : identified in
MOE   --> SHN   : derived from
SYF   --> SHN   : fulfills
FR    --> SYF   : belongs to
FR    --> SHN   : derived from
FR    --> MOE   : acceptance criterion from
NFR   --> MOE   : target value from
NFR   --> HAZ   : mitigates
UC    --> FR    : uses
ADR   --> NFR   : motivated by
SYE   --> FR    : implements
SYE   --> NFR   : constrained by
SYE   --> ADR   : shaped by
IF    --> SYE   : connects
IAS   --> UC    : refines
SWF   --> SYF   : refines
SWR   --> SWF   : belongs to
SWR   --> FR    : refines
SWR   --> NFR   : refines
SWR   --> IF    : specifies
SWC   --> SYE   : realizes
SWC   --> SWR   : implements
SWU   --> SWC   : belongs to
TP    --> SYE   : verifies
TP    --> SWC   : verifies
TC    --> TP    : belongs to
TC    --> FR    : verifies
TC    --> SWR   : verifies
TC    --> SWU   : verifies
TC    --> MOE   : verifies
ITC   --> IAS   : verifies
TR    --> TC    : produced by
TR    --> ITC   : produced by

MSN   -[hidden]down-> SH
SH    -[hidden]down-> SHN
SHN   -[hidden]down-> MOE
MOE   -[hidden]down-> SYF
SYF   -[hidden]down-> FR
FR    -[hidden]down-> NFR
NFR   -[hidden]down-> ADR
ADR   -[hidden]down-> SYE
SYE   -[hidden]down-> IF
IF    -[hidden]down-> IAS
SYE   -[hidden]down-> SWF
SWF   -[hidden]down-> SWR
SWR   -[hidden]down-> SWC
SWC   -[hidden]down-> SWU
SWU   -[hidden]down-> TP
TP    -[hidden]down-> TC
IAS   -[hidden]down-> ITC
TC    -[hidden]down-> TR

legend right
  |= Package       |= Artifacts                              |
  |<#F0F3F4>       | Domain: MSN, HAZ, SH, SHN, MOE           |
  |<#FEF5E7>       | System requirements: SYF, FR, NFR, UC    |
  |<#F4ECF7>       | System architecture: ADR, SYE, ISI, ESI, HSI, IAS |
  |<#E8F8F5>       | Software: SWF, SWR, SWC, SWU             |
  |<#FEF0EF>       | Verification: TP, TC, ITC, TR            |
endlegend

@enduml
```

### 6.3 Traceability Rules

The following rules are binding for all selected parts of the template (§8). The column
"Checked in" names the table in which the relationship is recorded and checked;
`tools/check_trace.py` checks the rules automatically where the table structure allows it.

| Rule | Description | Checked in |
|---|---|---|
| | **Domain and system requirements** | |
| TRR-01 | Every **MSN** defines the operational mission and is the origin of all downstream artifacts. | SYS1 §1.1 |
| TRR-02 | Every **SHN** must trace to at least one **SH**. | SYS1 §5.1 |
| TRR-03 | Every **SHN** must trace to at least one **MSN**; every **FR** indirectly via its SHN. | SYS1 §5.1 |
| TRR-04 | Every **HAZ** must be mitigated by at least one **NFR**. HAZs without a mitigating requirement are marked as critical open items. | SYS1 §1.2, SYS2 §4 |
| TRR-05 | Every **FR** must trace to at least one **SHN** or **MOE**. | SYS2 §3 |
| TRR-06 | Every **NFR** with a quantitative target must trace to at least one **MOE**. | SYS2 §4 |
| TRR-07 | Every **FR** belongs to exactly one **SYF** (given by the ID scheme `FR-<SYF>-<NR>`). | SYS2 §3 |
| | **System architecture** | |
| TRR-08 | Every **FR** must be allocated to at least one **SYE**. | SYS3 §11.1 |
| TRR-09 | Every **NFR** must reference at least one **ADR** or **SYE** that documents its implementation. | SYS3 §11.2 |
| TRR-10 | Every **ADR** must reference at least one **NFR** or **SHN** that motivates the decision. | ADR header "Motivated by" |
| TRR-11 | Every **IAS** must trace to at least one **UC** or **FR**. | SYS3 §6.1 |
| TRR-12 | Every **SYE** has exactly one realization. Every **SWC** realizes exactly one **SYE** with realization software; every such SYE is realized by at least one SWC. | SYS3 §5, SWE2 §6 |
| | **Software** | |
| TRR-13 | Every **SWF** must trace to at least one **SYF**. | SWE1 §2 |
| TRR-14 | Every **SWR** must trace to at least one **FR**, **NFR** or interface (**ISI**, **ESI**, **HSI**). | SWE1 §3–§5 |
| TRR-15 | Every **FR** allocated to an SYE with realization software must be refined by at least one **SWR**. | SWE1 §8 |
| TRR-16 | Every **SWR** must be allocated to exactly one **SWC**. | SWE2 §9 |
| | **Verification** | |
| TRR-17 | Every **TC** must trace to at least one **FR**, **NFR**, **SWR**, **SWU**, **SWC** (component verification) or **MOE**. | SWE4 §3, SWE5 §3–§4, SWE6 §3, SYS5 §2.1; consolidated in QA §4.1 |
| TRR-18 | Every **MOE** must be verifiable in at least one **TC**. MOEs without a test case are marked as open gaps in QA §4. | QA §4.2 |
| TRR-19 | Every **ITC** must trace to exactly one **IAS**. Every **IAS** must be covered by at least one **ITC**. | SYS4 §3.1 |
| TRR-20 | Every **FR** and **NFR** must be covered by at least one verification measure on the integrated system; every **SWR** by at least one software verification measure. | SYS5 §2.1, SWE6 §3 |
| TRR-21 | Every **SWU** must be covered by at least one unit verification measure. | SWE4 §3 |
| TRR-22 | Every **SWC** must be covered by at least one component verification measure; every software interface (SWE2 §7) by at least one integration verification measure. | SWE5 §3–§4 |
| | **Changes** | |
| TRR-23 | When an **FR**, **NFR** or **SWR** changes, all dependent **SYE**, **SWC**, **SWU**, **TC** and **ADR** must be checked for impact (change impact analysis). | APPROACH §7.3 |
| | **Models and defects** | |
| TRR-24 | Every **MOD** is used by at least one **SYE** or **SWC** and has at least one validation metric. | KNW §3, §6.1 |
| TRR-25 | Every **DEF** names its detection source (TC, ITC, review or operation) and at least one affected requirement or element. | QA §6.2 |

### 6.4 ID Assignment and Conventions

```
[MSN-001](SYS1/SYS1-DOMAIN.md#11-mission-msn)                         → Mission no. 1
HAZ-<CAT>-01                    → Hazard of category <CAT>, no. 1
[SH-001](SYS1/SYS1-DOMAIN.md#3-stakeholders-sh)                          → Stakeholder no. 1
[SHN-001](SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn)                         → Stakeholder need no. 1
MOE-<CAT>-01                    → MOE of category <CAT>, no. 1
SYF-<CODE>                      → System feature <CODE>
FR-<SYF>-01                     → Functional requirement of SYF-<CODE>, no. 1
NFR-<CAT>-01                    → Non-functional requirement of category <CAT>, no. 1
[UC-02](SYS2/SYS2-REQUIREMENTS.md#71-use-case-descriptions)                           → Use case no. 2
ADR-003                         → System architecture decision no. 3
SWE2-ADR-001                    → Software architecture decision no. 1
SYE-<NAME>                      → System element <NAME>
ISI-<SRC>-<DST>                 → Internal interface <SRC> ↔ <DST>
ESI-<SRC>-<DST>                 → External interface <SRC> ↔ <DST>
HSI-<HW>-<SW>                   → Hardware-software interface <HW> ↔ <SW>
IAS-[UC02-01](SYS2/SYS2-REQUIREMENTS.md#71-use-case-descriptions)                     → Interaction scenario for [UC-02](SYS2/SYS2-REQUIREMENTS.md#71-use-case-descriptions), no. 1
SWF-<CODE>                      → Software feature <CODE>
SWR-<SWF>-01                    → Software requirement of SWF-<CODE>, no. 1
SWR-IF-01                       → Software interface requirement no. 1
SWR-NFR-<CAT>-01                → Non-functional software requirement of category <CAT>, no. 1
SUC-01                        → Software use case no. 1
SWC-<NAME>                      → Software component <NAME>
SWC-<NAME>.<unit>               → Software unit <unit> of component SWC-<NAME>
MOD-01                          → Model / knowledge asset no. 1
TP-<ELEM>-<LVL>                 → Test plan for <ELEM> on level <LVL>, e.g. TP-SW-SWV
TC-<ELEM>-<LVL>-01              → Test case no. 1 in TP-<ELEM>-<LVL>
GS-01                           → Reference scenario no. 1
ITC-IAS-[UC02-01](SYS2/SYS2-REQUIREMENTS.md#71-use-case-descriptions)-01              → Integration test case no. 1 for IAS-[UC02-01](SYS2/SYS2-REQUIREMENTS.md#71-use-case-descriptions)
AC-01                           → Acceptance criterion no. 1
TR-TC-<ELEM>-<LVL>-01-<YYYYMMDD> → Result of the test case on <YYYYMMDD>
DEF-001                         → Defect no. 1
SPC-01                          → Special characteristic no. 1
RSK-01                          → Risk no. 1
```

> IDs are stable: an assigned ID is never renumbered or reused. Withdrawn artifacts stay
> in their table with status "Withdrawn".

---

## 7. Configuration Management

### 7.1 Versioning

All artifacts (requirements, architecture documents, ADRs, test cases) are version
controlled in Git. Commit convention:

| Type | Usage |
|---|---|
| `feat(SYS2):` | New or changed requirement (use the process area as scope) |
| `arch(SYS3):` | Architecture decision or ADR |
| `test(SWE4):` | New or changed verification measure (scope: SWE4–SWE6, SYS4, SYS5) |
| `fix:` | Correction of an error in documents or code |
| `chore:` | Administrative changes (renaming, formatting) |

### 7.2 Review Requirements

| Artifact | Required reviews |
|---|---|
| SHN, MOE | Customer + system architect |
| FR, NFR | System architect + responsible subsystem owner |
| ADR | System architect + security officer (if applicable) |
| SWR, SWC | Software architect + responsible developer |
| TC (safety-relevant) | Test lead + independent reviewer |
| `tailoring.yaml` | Project lead + customer / supervisor |

Every document starts with a **document control** table: status (Draft / In review /
Agreed), version, authors, reviewers, the affected parties it is agreed with, and date.
"Agreed" means that the affected parties share a joint understanding of the content —
the intent of the ASPICE base practices "Communicate agreed …". Content produced by AI
agents is marked by naming the agent as author (e.g., `agent:claude`); a document becomes
"Agreed" only after a human review.

### 7.3 Change Control

Changes to an **FR**, **NFR** or **SWR** after baseline release require a change impact
analysis against all dependent artifacts (rule TRR-23). Changes to safety-relevant
**ADRs** additionally require a safety assessment.

---

## 8. Tailoring and Variability

The template covers more than a single project needs. Tailoring decides **once, explicitly
and traceably** which parts apply, instead of section by section. It uses a lightweight
variability model in the style of product line engineering: optional parts of the template
are *options* (features) with a decision question, dependencies and the sections they
enable; *profiles* are preset option selections. The binding time is the project start;
later changes go through change control (§7.3).

### 8.1 Variability Model

Sections that belong to an option carry the marker `[option: OPT-…]` in their heading;
documents that belong to an option say so in their header ("Tailoring"). Everything without
a marker is mandatory.

```plantuml
@startuml
skinparam defaultFontSize 10
skinparam rectangle {
  BackgroundColor<<core>>   #D6EAF8
  BorderColor<<core>>       #2E86C1
  BackgroundColor<<group>>  #F2F3F4
  BorderColor<<group>>      #7F8C8D
  BackgroundColor<<opt>>    #FCF3CF
  BorderColor<<opt>>        #B7950B
}
top to bottom direction

rectangle "AISyE project" <<group>> as ROOT
rectangle "Mandatory core\nSYS1–SYS3, SWE1–SWE4,\nSWE6, SYS5 §1–§7, QA, PM" <<core>> as CORE
rectangle "System scope" <<group>> as G1
rectangle "Software structure" <<group>> as G2
rectangle "Criticality" <<group>> as G3
rectangle "Knowledge" <<group>> as G4
rectangle "Life cycle" <<group>> as G5

rectangle "OPT-HW\nown hardware" <<opt>> as HW
rectangle "OPT-EXT\nexternal systems" <<opt>> as EXT
rectangle "OPT-DEPLOY\nmulti-node deployment" <<opt>> as DEP
rectangle "OPT-ZONES\nnetwork zones" <<opt>> as ZON
rectangle "OPT-MULTI-SWC\nseveral SW components" <<opt>> as MSWC
rectangle "OPT-RESOURCES\nresource limits" <<opt>> as RES
rectangle "OPT-SUC\nsoftware use cases" <<opt>> as SUC
rectangle "OPT-CRITICAL\nsafety/security-critical" <<opt>> as CRIT
rectangle "OPT-MODELS\nmaintained models" <<opt>> as MOD
rectangle "OPT-RESEARCH\nliterature & market" <<opt>> as RSR
rectangle "OPT-FIELD\nfield validation" <<opt>> as FLD
rectangle "OPT-OPS\noperation in scope" <<opt>> as OPS

ROOT --> CORE
ROOT --> G1
ROOT --> G2
ROOT --> G3
ROOT --> G4
ROOT --> G5
G1 --> HW
G1 --> EXT
G1 --> DEP
G1 --> ZON
G2 --> MSWC
G2 --> RES
G2 --> SUC
G3 --> CRIT
G4 --> MOD
G4 --> RSR
G5 --> FLD
G5 --> OPS
ZON ..> DEP : requires

legend right
  |= Element |= Meaning |
  |<#D6EAF8> | Mandatory part (all profiles) |
  |<#F2F3F4> | Group of options |
  |<#FCF3CF> | Option (selected per project) |
  | ..> | Dependency between options |
endlegend
@enduml
```

### 8.2 Options

Select an option if the statement in "Select if" is true for the project.

| Option | Select if | Enables | Lite | Standard | Full |
|---|---|---|---|---|---|
| OPT-HW | The project specifies or integrates its own hardware (sensors, boards, actuators). | SYS3 §7.3, §12.2; HSI rows in SWE1 §4; SYS4 | – | – | ✓ |
| OPT-EXT | The system exchanges data with external systems. | SYS3 §7.2; SWE2 §7.2; SYS4 | – | ✓ | ✓ |
| OPT-DEPLOY | The system runs on more than one node or platform, or its deployment needs its own design. | SYS3 §9; SWE2 §5; SYS4 | – | ✓ | ✓ |
| OPT-ZONES | The system spans network zones with different protection levels (requires OPT-DEPLOY). | SYS3 §8.1 | – | – | ✓ |
| OPT-MULTI-SWC | The software consists of more than one component that must be integrated. | SWE5 | – | ✓ | ✓ |
| OPT-RESOURCES | CPU, memory, storage or bandwidth are critical limits. | SWE1 §9; SWE2 §10 | – | – | ✓ |
| OPT-SUC | Software-level interactions are not evident from the system use cases. | SWE1 §7 | – | ✓ | ✓ |
| OPT-CRITICAL | Failures can harm people, data or the environment, or a regulation applies. | Systematic hazard analysis (SYS1 §1.2); independent reviews (QA §1.1, §7.2) | – | – | ✓ |
| OPT-MODELS | The system relies on physical models, algorithms, ML models or reference data that must be maintained. | KNW; models in SWE3 §2; OPS §4, §6.2 | – | – | ✓ |
| OPT-RESEARCH | A literature and market analysis is part of the assignment. | SYS1 §7, §8 | – | ✓ | ✓ |
| OPT-FIELD | The product can be validated with real users or in the field within the project. | SYS5 §8, §9 | – | – | ✓ |
| OPT-OPS | Operating the system is part of the project. | OPS | – | – | ✓ |

### 8.3 Profiles and Document Scope

| Profile | Typical use |
|---|---|
| **lite** | Course or prototype project: one team, software on one platform, a few weeks |
| **standard** | Software product with external interfaces, several components and its own deployment |
| **full** | System with own hardware, criticality, models and operation |

Documents are selected by the options; the profile only presets the options.

| Document | Required if | Lite | Standard | Full |
|---|---|---|---|---|
| APPROACH, PM, QA, SYS1, SYS2, SYS3, SWE1, SWE2, SWE3, SWE4, SWE6, SYS5 | always | ✓ | ✓ | ✓ |
| SYS4 | OPT-HW, OPT-EXT or OPT-DEPLOY | – | ✓ | ✓ |
| SWE5 | OPT-MULTI-SWC | – | ✓ | ✓ |
| KNW | OPT-MODELS | – | – | ✓ |
| OPS | OPT-OPS | – | – | ✓ |

### 8.4 Applying the Tailoring

1. Choose a profile in `tailoring.yaml`, then confirm or change each option with a one-line
   rationale. Agents may propose the selection; a human decides (§7.2).
2. Respect the dependencies: OPT-ZONES requires OPT-DEPLOY.
3. For a deselected option, keep the heading (section numbers stay stable) and replace the
   content with `> Not applicable — OPT-… not selected (tailoring.yaml).` For a deselected
   document, keep only its title, document control and this note.
4. The traceability rules (§6.3) apply to the selected parts only; `tools/check_trace.py`
   reads `tailoring.yaml` and skips deselected parts.
5. Changing an option later is a change (§7.3): update `tailoring.yaml` with date and
   rationale and fill in or retire the affected sections.
