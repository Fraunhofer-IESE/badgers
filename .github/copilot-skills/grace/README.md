# GRACE Framework

**GRACE — "GRACE Reasons About Causal Evidence"** (recursive acronym)

Evidence-in-the-loop agentic methodology, instantiated per project into a
hidden `.grace/` folder. Terms: [`glossary.md`](glossary.md).

## Map

```
grace/
  README.md                  ← you are here
  glossary.md                ← single source of term definitions
  instrument-agent.md       ← owns measurement infrastructure
  evidence-agent.md      ← owns the evidence loop
  skills/
    hypothesis-graph.md      recording causal hypotheses
    evidence-assessment.md   status transitions from the ledger
    confounder-analysis.md   backdoor paths and adjustment sets
    doe-design.md            experiment proposals
    install.md               brown-field instantiation
  templates/
    config.md                goal, GQM metrics, autonomy, requests
    hypotheses.md            hypothesis register
    evidence-ledger.md       append-only index of pointers + conclusions
    measurement-format.md    gatherer output contract (JSON Lines)
    README.md                what to copy and fill
```

## How it works

Two persistent agents, split by responsibility: 
the **instrument agent** (first engagement: onboarding; afterwards it answers
measurement requests and new goals) and the **evidence agent**
(the loop: hypothesis → evidence → status → design/intervention → act →
re-measure → ledger). Analysis lives in the skills.

State contract: `.grace/config.md`, `.grace/hypotheses.md`,
`.grace/evidence-ledger.md` — structured markdown, YAML frontmatter,
committed to the target repo. The ledger never copies datasets; it points
to them.

Provenance policy in two lines: only `measured` evidence may reach
`verified`/`refuted`; `observed` reaches at most `evidence-collected`;
`attested` alone changes nothing.

## Start here

Run `skills/install.md` in the target repository, which hands off to the
instrument agent's onboarding. Fixed design decisions:
`docs/DESIGN.md` in the framework repo.
