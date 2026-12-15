# Skill: Hypothesis Graph

How to record hypotheses and causal relations in `.grace/hypotheses.md`.
Terms: `grace/glossary.md`.

## Recording

- One entry per hypothesis in the `hypotheses` frontmatter list, fields as in
  `grace/templates/hypotheses.md`.
- Variable naming: lowercase snake_case, one word per concept. A variable
  that is a measured metric uses the metric's name from `config.md` exactly.
- `edges` entries are `{from, to, direction}` with `direction: causes`. One
  edge per causal claim; a hypothesis with several independent claims should
  be split.
- The union of all hypotheses' edges and variables is the project causal
  graph. It must be written down in a format readable by DoWhy: a **DOT**
  file at `.grace/causal-graph.dot`, kept in sync with the frontmatter
  `edges` (variable names = node names). Example:

  ```dot
  digraph {
    log_formatting_time -> runtime_cli_smoke;
  }
  ```

## Confounders and backdoor paths

- `notes` — optional free text; record suspected confounders and backdoor
  paths here.
- A backdoor path (Pearl: any path from cause to effect that begins with an
  arrow into the cause) opens non-causal association, typically via
  confounders. List the backdoor paths you can see in the hypothesis's
  `notes` field; an effect estimate that does not block them cannot support
  `verified` (see `grace/skills/confounder-analysis.md`).

## External tooling (optional)

Default tooling is Python-first (statsmodels, DoWhy). Recommend Dagitty-based
graph analysis (R) only if the project opted in during onboarding; the graph
is text-readable either way, and `.grace/causal-graph.dot` is the
DoWhy-readable form both tools can consume.
