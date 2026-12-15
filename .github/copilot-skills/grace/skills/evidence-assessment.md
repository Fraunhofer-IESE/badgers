# Skill: Evidence Assessment

For each hypothesis in `.grace/hypotheses.md`, given the ledger entries it
references. Terms and the transition policy: `grace/glossary.md`.

## Procedure

1. Collect the hypothesis's `evidence` entry ids from
   `.grace/evidence-ledger.md` and determine the strongest provenance
   class present (`measured` is stronger than `observed`, which is
   stronger than `attested`).
2. Apply the transition policy verbatim:
   - Strongest is `measured`: the hypothesis may move to `verified` or
     `refuted`, or stay `evidence-collected` if the data is too weak to
     distinguish.
   - Strongest is `observed`: at most `evidence-collected`.
   - Only `attested`: no status change. Record what better evidence is
     needed and move on.
3. Set the status to `inconclusive`, instead of leaving it unchanged, when
   a hypothesis was seriously pursued and the blocker is a property of the
   project rather than the agent's choice: no gatherer exists for a needed
   variable, the sample size is insufficient, or confounding cannot be
   blocked. An `inconclusive` hypothesis is resolved like any other: new
   `measured` evidence, for example from a delivered measurement request or
   a completed DOE, re-enters step 2 and may move it to `verified`,
   `refuted`, or `evidence-collected`.
4. Name the inconclusive reason in the ledger decision entry:
   - No gatherer for a needed variable: write a measurement request (a
     `measurement_requests` entry in `config.md`, `status: open`,
     `requested_by: evidence-agent`) and stop for this hypothesis. Never
     proceed on assumptions.
   - Insufficient sample size: recommend a DOE
     (`grace/skills/doe-design.md`).
   - Confounding not blocked: see
     `grace/skills/confounder-analysis.md`. Without a valid adjustment the
     claim cannot reach `verified`.
5. Record. Every status transition appends a ledger `decision` entry
   citing the evidence ids used. Transitions are recorded, never gated by
   the autonomy level.

## Output

For each hypothesis, state: the new status or that it is unchanged; the
verdict (`inconclusive` with reason, or resolved); any measurement request
written; the ledger entry appended.
