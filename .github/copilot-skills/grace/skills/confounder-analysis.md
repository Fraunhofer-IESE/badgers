# Skill: Confounder Analysis

Given a hypothesis's causal graph (see `grace/skills/hypothesis-graph.md`),
decide whether an effect estimate can be causal. Terms: `grace/glossary.md`.

## Procedure

1. Enumerate all paths from cause to effect in the graph.
2. Identify backdoor paths (Pearl): all paths from cause to effect that
   begin with an arrow into the cause — each one opens a non-causal
   association.
3. Choose an adjustment set: variables to condition on that block every
   backdoor path without opening new ones (do not condition on a descendant
   of the effect).
4. If a valid adjustment set exists: the estimate must adjust for it; state
   the set in the analysis ledger entry.
5. If no valid adjustment set exists (unmeasured or unmeasurable
   confounder): say so explicitly and downgrade the claim — the hypothesis
   cannot reach `verified` on this evidence. Propose what measurement or
   experiment could make the confounder observable (measurement request, or
   a DOE with blocking, see `grace/skills/doe-design.md`).

## Tooling

Python-first (DoWhy handles adjustment-set identification and estimation).
Dagitty (R) only if the project opted in during onboarding.
