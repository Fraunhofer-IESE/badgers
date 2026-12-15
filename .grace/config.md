---
goal: "Reduce runtime of the CLI tool by 30% without increasing peak memory"
metrics:
  - name: runtime_cli_smoke
    question: "How long does the CLI smoke scenario take?"
    measure: "wall-clock seconds of one full smoke run"
    method: "bench_runtime gatherer, 10 repetitions, median"
  - name: peak_memory_cli_smoke
    question: "How much memory does the smoke run allocate at peak?"
    measure: "peak resident memory in MiB"
    method: "mem_runtime gatherer, same run as runtime_cli_smoke"
autonomy: propose-approve-apply
measurement_requests:
  - id: mr-001
    variable: energy_cpu_package
    status: open
    requested_by: evidence-agent
    delivered_tool: null
---

# Project Configuration

This is GRACE's per-project configuration. The instrument agent copies it
from `grace/templates/config.md` during onboarding and fills it there.

## Fields

- `goal`: what the user wants optimized or improved, refined with the user
  during onboarding. May change via an instrument-agent `new-goal`
  engagement.
- `metrics`: GQM objects. `name` (snake_case, referenced by gatherer
  output), `question` (the goal question this metric answers), `measure`
  (what is quantified), `method` (which instrument or gatherer, how run).
- `autonomy`: chosen by the user during onboarding; exactly one of
  `propose-only`, `propose-approve-apply`, `autonomous-with-rollback`.
  Gates only act steps.
- `measurement_requests`: open requests from the evidence agent for a
  variable with no gatherer. The instrument agent delivers the gatherer
  and sets `status: delivered` and `delivered_tool: <gatherer name>`.

Terms are defined in `grace/glossary.md`; see also the
[measurement format](measurement-format.md) that gatherers produce.
