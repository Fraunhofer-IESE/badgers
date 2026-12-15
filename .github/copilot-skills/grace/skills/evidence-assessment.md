# Skill: Evidence Assessment

For each hypothesis in `.grace/hypotheses.md`, given the ledger entries it
references. Terms and the transition policy: `grace/glossary.md`.

## Procedure

1. Collect the hypothesis's `evidence` entry ids from
   `.grace/evidence-ledger.md`; determine the strongest provenance class
   present (`measured` > `observed` > `attested`).
2. Apply the transition policy verbatim:
   - strongest is `measured` → the hypothesis may move to `verified` or
     `refuted` (or stay `evidence-collected` if the data is too weak to
     distinguish).
   - strongest is `observed` → at most `evidence-collected`.
   - only `attested` → no status change; record what better evidence is
     needed and move on.
3. Set the status to `inconclusive` (instead of leaving it unchanged) when a
   hypothesis was seriously pursued and the blocker is not the agent's
   choice but a property of the project: no gatherer exists for a needed
   variable, the sample size is insufficient, or confounding cannot be
   blocked. An `inconclusive` hypothesis is resolved like any other: new
   `measured` evidence (e.g. from a delivered measurement request or a
   completed DOE) re-enters step 2 and may move it to `verified`, `refuted`,
   or `evidence-collected`.
4. Name the inconclusive reason in the ledger decision entry:
   - **No gatherer for a needed variable** → write a measurement request
     (a `measurement_requests` entry in `config.md`, `status: open`,
     `requested_by: evidence-agent`) and stop for this hypothesis. Never
     proceed on assumptions.
   - **Insufficient sample size** → recommend a DOE
     (`grace/skills/doe-design.md`).
   - **Confounding not blocked** → see
     `grace/skills/confounder-analysis.md`; without a valid adjustment the
     claim cannot reach `verified`.
5. Record: every status transition appends a ledger `decision` entry citing
   the evidence ids used. Transitions are recorded, never gated by the
   autonomy level.

## Output

For each hypothesis: (a) new status or unchanged, (b) verdict
(`inconclusive` with reason, or resolved), (c) any measurement request
written, (d) ledger entry appended.
