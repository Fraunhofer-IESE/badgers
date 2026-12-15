# Skill: Install GRACE into a Project

Install the framework into an existing (brown-field) repository. Terms:
`grace/glossary.md`.

## Steps

All copies below happen in the framework checkout (where `grace/` exists);
the framework is self-contained inside the target repo afterwards, and every
`grace/...` reference in the copied files resolves to
`.github/copilot-skills/grace/...`.

1. Copy the framework into the target repo at
   `.github/copilot-skills/grace/` (the Copilot-first skill location):
   `instrument-agent.md`, `evidence-agent.md`, `glossary.md`,
   `README.md`, and the `skills/` and `templates/` directories. Remap rule:
   wherever the copied files say `grace/...`, read
   `.github/copilot-skills/grace/...`.
2. Create `.grace/` in the target repo root with empty subfolder `tools/`.
3. Copy the four templates from the copied
   `.github/copilot-skills/grace/templates/` into `.grace/`
   (see that `templates/README.md` for fill-vs-keep).
4. Do NOT touch project source code. Instrumentation will live only in
   `.grace/tools/`.
5. Confirm `.grace/` is committed to the repo's VCS. If the user prefers to
   gitignore it, record the choice and its cost: losing the audit trail
   (git history of the state files).
6. Hand off: start the instrument agent (`.github/copilot-skills/grace/instrument-agent.md`)
   on engagement `onboarding`.
