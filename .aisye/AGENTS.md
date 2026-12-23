# Agent Instructions — AISyE Process

This file configures AI coding agents (Claude Code, GitHub Copilot, Cursor, …) for the
AISyE process in this repository. It is instantiated into a project under `.aisye/`; the
project's own `AGENTS.md` (or `.github/copilot-instructions.md`, `.cursor/rules/…`)
should contain a pointer to this file.

Read this file completely before changing anything.

## 1. Read First

1. This file (`AGENTS.md`)
2. `.aisye/docs/APPROACH.md` — process areas (§2), V-model (§3), principles (§4),
   traceability model (§6), configuration management (§7), tailoring (§8)
3. `.aisye/tailoring.yaml` — which options, documents and sections apply
4. The target document of your task and the documents it names under "Prerequisites"
5. The ASPICE knowledge item of the process you work on:
   `reference/standards/aspice/concepts/aspice-<process>.md` (start at
   `reference/standards/aspice/index.md`)

Use the prompt for the process area in `.aisye/prompts.md` (or the corresponding skill) as
your task description.

## 2. Folders

| Folder / file | Rule |
|---|---|
| `.aisye/docs/` | Project documents. Fill the templates in place; keep their structure. |
| `.aisye/tailoring.yaml` | Only change it when a human has decided a tailoring change. |
| `.aisye/tools/check_trace.py` | Project tool: checks tailoring, placeholders, references, IDs and traceability rules. |
| `AGENTS.md`, `.github/copilot-instructions.md`, … | The project's own agent instructions. Do not replace them; keep the pointer to this file. |
| Project code, tests, docs, CI | Belong to the project. Never restructure them to fit the process — document what exists. |

Anything new outside `.aisye/`: ask first.

## 3. Working Rules

- **Structure:** do not remove, rename or reorder chapters; section numbers are referenced
  across documents. Add subsections (e.g., 3.N) where the template says so.
- **Placeholders:** replace every `<...>` in the selected parts with project content. Replace
  `>` guidance blocks by the content they ask for; do not leave guidance text behind.
- **Tailoring:** for a deselected option keep the heading and write
  `> Not applicable — OPT-… not selected (tailoring.yaml).` Do not fill deselected parts.
- **IDs:** assign IDs exactly as in APPROACH §6.1/§6.4. IDs are stable — never renumber or
  reuse them. Put every reference to another artifact in its table column as a full ID.
- **Clickable cross-references:** in Markdown documents, make every artifact ID
  reference a clickable link to its definition — including references within the
  same document — so a reviewer can navigate between and within specs (VS Code
  markdown preview and GitHub both render these). Format: `[ID](<path>#<anchor>)`
  with a relative path (`../SYS1/SYS1-DOMAIN.md` for another document, or the
  bare `#anchor` for the same document), e.g.
  `[SHN-001](../SYS1/SYS1-DOMAIN.md#51-user-roles-and-stakeholder-needs-shn)` in SYS2 §2,
  `[FR-TAB-01](#31-syf-tab-tabular-generation-func)` in SYS2 §11. The ID itself is
  the link text (bare ID, no backticks) so ID-parsing rules still match. Exceptions:
  the definition row/heading itself and explicit self-references in a document's
  own ID register (IDs in the first column of a definition table stay plain).
  Anchor slugs are GitHub-style: lowercase, spaces → dashes, punctuation stripped.
  **Never link IDs inside PlantUML/mermaid code blocks** — diagram aliases (e.g. the
  `UC1` after `as` in a PlantUML use-case element) are code, not references; linking
  them breaks the diagram syntax.
  Rules:
  - The anchor is the GitHub-style slug of the target heading (lowercase, spaces → `-`,
    punctuation stripped, e.g. `### 4.4 Domain Vocabulary` → `#44-domain-vocabulary`).
  - Link at least the "Fulfills / Source / Derived from / Mitigated by / Refines /
    Verifies / Decision" columns and the first mention of a foreign ID in prose.
  - Do NOT link an ID to its own definition within the same document; keep plain there.
  - Keep the link text exactly the bare ID (e.g. `SHN-001`), so `check_trace.py` still
    finds the reference in the table cell.
- **Checker quirks (check_trace.py):**
  - ADR files must be named `ADR-<3 digits>_<short-name>.md` (e.g. `ADR-007_import_contracts.md`);
    four-digit names (`ADR-0001`) are not recognized as ADR definitions.
  - Do not use wildcard or shorthand IDs in table cells (e.g. `SYE-CORE-*`); spell out every
    element ID, otherwise it parses as an undefined ID and fails the check.
  - Keep FR/NFR IDs out of the first column of analysis/non-requirement tables: any row whose
    first cell contains an FR ID is treated as a requirement definition (TRR-05 source check).
- **No invention:** do not invent stakeholders, requirements, figures, sources or citations.
  Derive what exists from the code, the existing documentation and the issue tracker; if
  information is missing, record an open question (SYS1 §9), an assumption (SYS2 §10) or a
  risk (PM §6) and tell the human.
- **Scope of a change:** change only the files named in your task. If another document must
  change (e.g., "Mitigated by" in SYS1 §1.2 during SYS2), say so explicitly.
- **Language:** English. Use the terms of the domain vocabulary (SYS1 §4.4) without
  redefining them.
- **Provenance:** in the document control table, add yourself as author
  (`agent:<name>`) and leave the status at "Draft" or "In review". Never set "Agreed".

## 4. Human Decision Points

Propose, but do not decide:

| Decision | Recorded in |
|---|---|
| Tailoring (profile and options) | `.aisye/tailoring.yaml` |
| Stakeholder needs, MOEs, hazards | SYS1 §1.2, §5.1, §6 |
| Acceptance of requirements and architecture | Document control of SYS2, SYS3, SWE1, SWE2 |
| Acceptance of ADRs | ADR status |
| Risk treatment | PM §6 |
| Release of software (SWE6 §4) and system (SYS5 §2.2) | Release summaries |

## 5. Checks Before Handing Over

Run and report the result:

```bash
python .aisye/tools/check_trace.py            # tailoring, placeholders, § references, IDs, TRR rules
python .aisye/tools/check_links.py            # markdown link targets and heading anchors
```

Fix every error in the documents you changed. Report remaining warnings and open points
(questions, assumptions, risks) in a short summary: what you changed, what you assumed,
what a human must confirm.

## 6. Diagrams

- Diagrams are PlantUML blocks in the Markdown files; C4 diagrams use the standard library
  (`!include <C4/C4_Container>`), so they render offline.
- Every diagram has a legend (`LAYOUT_WITH_LEGEND()` or `legend … endlegend`).
- Keep diagrams consistent with the tables: every element in a diagram has an ID in a table.

## 7. Code and Verification

- Describe the code as it is (or as agreed in review); implement according to SWE3
  (detailed design, coding standards §4).
- Put the test case ID in the test name or docstring (e.g., `"""TC-TRACKER-UNIT-01 — …"""`)
  so results can be traced (SWE4 §3.1).
- Never put secrets into the repository.
