---
hypotheses:
  - id: h-001
    statement: "Log formatting on the hot path dominates CLI runtime"
    variables: [log_formatting_time, runtime_cli_smoke]
    edges:
      - from: log_formatting_time
        to: runtime_cli_smoke
        direction: causes
    status: assumed
    evidence: []
    superseded_by: null
---

# Hypotheses

Per-project hypothesis register. The instrument agent copies it from
`grace/templates/hypotheses.md` during onboarding and fills it there.

## Fields

- `id`: stable identifier, referenced by ledger entries
  (`hypotheses_touched`).
- `statement`: a falsifiable causal claim.
- `variables`: lowercase snake_case variable names, one word per concept.
  Match metric names where the variable is a measured metric.
- `edges`: causal graph as `{from, to, direction}` entries; `direction` is
  `causes`. Confounders appear as explicit variables with edges into both
  cause and effect. The union of all edges must be mirrored in
  `.grace/causal-graph.dot` (DoWhy-readable DOT); see
  `grace/skills/hypothesis-graph.md`.
- `status`: exactly one of `assumed`, `evidence-collected`,
  `inconclusive`, `verified`, `refuted`, `superseded`. Transitions follow
  the provenance policy in `grace/glossary.md` (only `measured` evidence
  may reach `verified` or `refuted`); every transition appends a ledger
  decision entry.
- `evidence`: ledger entry ids supporting or refuting this hypothesis.
- `notes`: optional free text. Record suspected confounders and backdoor
  paths here (see `grace/skills/hypothesis-graph.md`).
- `superseded_by`: hypothesis id, if `status: superseded`.

Terms are defined in `grace/glossary.md`.
