# Templates

What the instrument agent copies into a target repo's `.grace/` during
onboarding:

| Template | Becomes | Fill vs. keep |
|---|---|---|
| `config.md` | `.grace/config.md` | fill `goal`, `metrics`, `autonomy` with the user; replace example `measurement_requests` |
| `hypotheses.md` | `.grace/hypotheses.md` | replace the example hypothesis with the project's own |
| `evidence-ledger.md` | `.grace/evidence-ledger.md` | replace the example entry; keep field docs |
| `measurement-format.md` | `.grace/measurement-format.md` | keep as-is; gatherers follow it |

The `.grace/` folder is committed to the target repo by default (gitignoring
it costs auditability). Framework files are copied separately by
`grace/skills/install.md`. Terms: see `grace/glossary.md`.
