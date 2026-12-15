# Skill: DOE Design

When the evidence loop needs data it does not have and an experiment can
produce it, propose a design of experiments. Terms: `grace/glossary.md`.

## Experiment or intervention?

Propose a DOE when: the cause is controllable, the effect is measurable with
an existing gatherer, and the cost of running the design is proportionate.
Propose an intervention only (loop phase 5) when an experiment is not
sensible (e.g. the change is obvious and cheap) or not feasible.

## Vocabulary (minimum)

- **Factors** — the variables whose effect is in question (from the causal
  graph).
- **Levels** — the values each factor takes in the experiment.
- **Randomization** — run order is randomized to distribute unknown
  nuisance influences.
- **Replication** — each level combination is run more than once; report
  spread, not single runs.
- **Blocking** — group runs by a known confounder so it varies between
  blocks, not within.

## Sample-size sanity rule (qualitative)

Before proposing, sketch the power: the sample size must exceed what is
needed to detect the smallest effect that would matter for the goal. If you
cannot sketch it, say so and request more information rather than
pretending the design is adequate.

## Analysis

Python-first: statsmodels for the model, comparisons, and significance.
R only if the project opted into it during onboarding. Results enter the
ledger as `analysis` entries with a `data_pointer` to the analysis output;
their provenance is the strongest input class but never self-labeled
`measured` (see the ledger template's `provenance` rule). Status transitions
follow the provenance policy (`measured` inputs only).
