---
entries:
  - id: e-001
    timestamp: "2026-12-15T10:30:00Z"
    kind: measurement
    description: "bench_runtime: 10 reps of CLI smoke run, median taken"
    data_pointer: "data/bench_runtime/2026-12-15-smoke.jsonl"
    provenance: measured
    hypotheses_touched: [h-001]
    verbatim_quote: null
---

# Evidence Ledger

Per-project append-only index of pointers and conclusions, copied by the
instrument agent during onboarding from `grace/templates/evidence-ledger.md`
and filled there.

**Never copy dataset contents into this file.** Entries point to data.

## Fields

- `id` — stable identifier (`e-` prefix), referenced by hypotheses and later
  entries.
- `kind` — one of `measurement`, `analysis`, `decision`.
- `description` — what was done and what was concluded, in one or two lines.
- `data_pointer` — relative path from the target repo root where the dataset
  lives. Never file content.
- `provenance` — one of `measured`, `observed`, `attested` (see
  `grace/glossary.md` for the policy each class feeds). Only gatherer-run
  `measurement` entries are `measured`; agent-produced `analysis` and
  `decision` entries take the provenance of their strongest input (an
  analysis over `measured` data is `observed`, never self-labeled
  `measured`).
- `hypotheses_touched` — hypothesis ids this entry is evidence for or against.
- `verbatim_quote` — required iff `provenance: attested`; the human's words,
  quoted exactly.
