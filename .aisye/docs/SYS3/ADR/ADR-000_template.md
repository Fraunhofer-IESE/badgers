# <PREFIX>ADR-XXX: <Title of the decision>

<!-- TEMPLATE INSTRUCTIONS (remove this block when filling in):
     One template for all decision levels:
       - System architecture (SYS3):        docs/SYS3/ADR/ADR-<NNN>_<short-name>.md
       - Software requirements (SWE1):      docs/SWE1/ADR/SWE1-ADR-<NNN>_<short-name>.md
       - Software architecture (SWE2):      docs/SWE2/ADR/SWE2-ADR-<NNN>_<short-name>.md
     Fill in all <placeholder> values. Delete the example rows and add your own.
     Change the status from "Proposed" to "Accepted" once the deciders agree.
     Every significant decision requires an ADR; number sequentially per level.
-->

**Date:** `YYYY-MM-DD`
**Level:** System architecture (SYS3) / Software requirements (SWE1) / Software architecture (SWE2)
**Status:** Proposed / Accepted / Rejected / Superseded by `<ADR-…>`
**Motivated by:** `<NFR-…, SHN-… (at least one ID, TRR-10)>`
**Deciders:** `<Names / roles>`

---

## Context

> Describe the decision situation:
> - Which forces act on this decision (NFRs, constraints, stakeholder needs, higher-level
>   ADRs)?
> - Which problem is to be solved?
> - Which alternatives are available?

`<Description — 2–4 sentences.>`

---

## Decision

> State the decision concisely and unambiguously. Use active voice: "We will ..." or
> "The system ...".

| Aspect | Decision |
|---|---|
| `<e.g., technology / allocation / runtime model>` | `<e.g., event-driven pipeline on a message bus>` |
| `<e.g., interface design / resource budget>` | `<e.g., synchronous API between A and B>` |

`<Detailed description of the decision — 2–5 sentences.>`

---

## Rationale

> Give the rationale for each aspect of the decision. Reference NFRs, MOEs, analysis
> results (SYS3 §12, SWE2 §11) or other ADRs.

- **`<Quality attribute, e.g., performance / real-time capability>:`** `<Rationale.>`
- **`<Quality attribute, e.g., maintainability / testability>:`** `<Rationale.>`
- **`<Quality attribute, e.g., cost / complexity>:`** `<Rationale.>`
- **`<Constraint, e.g., resource limit / offline operation>:`** `<Rationale.>`

---

## Consequences

> What follows from this decision? List both positive and negative consequences,
> including follow-up decisions at a lower level.

- **`<Consequence 1>:`** `<Description — e.g., additional hardware required.>`
- **`<Consequence 2>:`** `<Description — e.g., a SWE2 ADR on the runtime model becomes necessary.>`
- **`<Consequence 3>:`** `<Description — e.g., schema changes require compatibility checks.>`

---

## Rejected Alternatives

| Alternative | Reason for rejection |
|---|---|
| `<Alternative 1>` | `<Why was it rejected? — e.g., higher complexity, no benefit for v1, higher cost>` |
| `<Alternative 2>` | `<Reason for rejection>` |
