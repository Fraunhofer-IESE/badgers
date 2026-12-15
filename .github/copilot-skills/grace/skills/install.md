# Skill: Install GRACE into a Project

Install the framework into an existing (brown-field) repository, starting
from only the framework README (`grace/README.md`). Everything needed to
execute is in this file. Terms: `grace/glossary.md`.

## Steps

All copies happen from the framework checkout, where `grace/` exists. The
framework is self-contained inside the target repo afterwards: every
`grace/...` reference in the copied files resolves to
`.github/copilot-skills/grace/...` (remap rule).

1. Copy the framework into the target repo at
   `.github/copilot-skills/grace/`: `instrument-agent.md`,
   `evidence-agent.md`, `glossary.md`, `README.md`, and the `skills/` and
   `templates/` directories.2. Create `.grace/` in the target repo root with an empty `tools/`
   subfolder.
3. Copy the four templates from
   `.github/copilot-skills/grace/templates/` into `.grace/`. See
   `templates/README.md` there for what to fill versus keep.
4. Do not touch project source code. Instrumentation will live only in
   `.grace/tools/`.
5. Confirm `.grace/` is committed to the repo's VCS. If the user prefers to
   gitignore it, record the choice and its cost: losing the audit trail
   (the git history of the state files).
6. Hand off: start the instrument agent
   (`.github/copilot-skills/grace/instrument-agent.md`) on engagement
   `onboarding`.
