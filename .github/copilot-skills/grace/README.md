# GRACE Framework

**GRACE: "GRACE Reasons About Causal Evidence"** (recursive acronym)

Evidence-in-the-loop agentic methodology, instantiated per project into a
hidden `.grace/` folder. Terms: [`glossary.md`](glossary.md).

## Map

```
grace/
  README.md                  <- you are here
  glossary.md                <- single source of term definitions
  instrument-agent.md        <- owns measurement infrastructure
  evidence-agent.md          <- owns the evidence loop
  skills/
    hypothesis-graph.md      recording causal hypotheses
    evidence-assessment.md   status transitions from the ledger
    confounder-analysis.md   backdoor paths and adjustment sets
    doe-design.md            experiment proposals
    install.md               brown-field instantiation
    ask-grace.md             single entry point: start or resume anytime
  templates/
    config.md                goal, GQM metrics, autonomy, requests
    hypotheses.md            hypothesis register
    evidence-ledger.md       append-only index of pointers + conclusions
    measurement-format.md    gatherer output contract (JSON Lines)
    README.md                what to copy and fill
```

## How it works

The framework contains agent descriptions, skills, and templates. Agent
descriptions are `-agent.md` files at the top level; adding a new agent is
a new file plus a line in this map, nothing else changes.

Currently there are two persistent agents, split by responsibility:

- The **instrument agent** owns measurement infrastructure. Its first
  engagement is interactive onboarding. Afterwards it answers measurement
  requests and takes on new goals.
- The **evidence agent** owns the loop: hypothesis, evidence, status,
  design or intervention, act, re-measure, ledger. Analysis lives in the
  skills.

State contract: `.grace/config.md`, `.grace/hypotheses.md`,
`.grace/evidence-ledger.md`. These are structured markdown with YAML
frontmatter, committed to the target repo. The ledger never copies
datasets; it points to them.

Provenance policy:

- Only `measured` evidence may move a hypothesis to `verified` or `refuted`.
- `observed` evidence reaches at most `evidence-collected`.
- `attested` evidence alone changes nothing.

## Start here

Trigger the `ask-grace` skill ([`skills/ask-grace.md`](skills/ask-grace.md))
any time, in any project state: it detects what is installed and routes to
a fresh install ([`skills/install.md`](skills/install.md) plus onboarding),
resumes unfinished onboarding, or re-establishes context from the state
files after an absence. Fixed design decisions live in `docs/DESIGN.md` in
the framework repo.
