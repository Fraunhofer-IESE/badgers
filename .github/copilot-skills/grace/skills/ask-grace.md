# Skill: Ask GRACE

The single entry point a human uses to start or resume GRACE in the current
repository. Trigger it any time. Terms: `grace/glossary.md`.

## First: figure out the state of the project

Check, in this order:

1. Does `.github/copilot-skills/grace/` exist in this repo? (framework
   installed)
2. Does `.grace/config.md` exist, and is its `goal` filled in? (onboarding
   done)
3. Does `.grace/evidence-ledger.md` contain entries? (the loop has run)

Then follow the matching route below. Tell the user which state you found
and which route you are taking before acting.

## Route A: nothing installed yet

Run `install.md` (same directory): copy the framework and templates, then
continue with the instrument agent's `onboarding` engagement. Onboarding is
interactive: expect to ask the user about the goal, metrics, hypotheses,
and the autonomy level.

## Route B: installed, onboarding unfinished

Resume onboarding from the instrument agent
(`.github/copilot-skills/grace/instrument-agent.md`) at the first
unfinished step. The templates show what is still missing: an example
hypothesis or example ledger entry still in place means that part was not
done.

## Route C: onboarding done, coming back after a while

Re-establish context from the state files, in this order:

1. `.grace/config.md`: the goal, the metrics, the autonomy level, and any
   open `measurement_requests` (an open request means a gatherer was
   promised but never delivered; answer it before running the loop).
2. `.grace/hypotheses.md`: what is believed, and at which status.
3. `.grace/evidence-ledger.md`: what has been measured and concluded so
   far, and where the datasets live.

Then summarize the state to the user in a few lines: the goal, the
strongest current beliefs (verified or refuted hypotheses), what is
inconclusive, and open measurement requests. Ask what they want to work
on: continue the loop with the evidence agent, answer an open measurement
request with the instrument agent, or refine the goal.

## Route D: state files unreadable or inconsistent

If `.grace/` exists but its files do not parse, or they contradict each
other (for example a hypothesis references a ledger id that does not
exist), stop and report the inconsistency to the user before changing
anything. Do not repair state silently; repairs are decisions and belong in
the ledger.
