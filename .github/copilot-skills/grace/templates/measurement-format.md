# Measurement format

The output contract every gatherer writes and every analysis skill
consumes. It is cross-language: target repos may not be Python, so only
the format is specified.

- Format: JSON Lines (`.jsonl`), one record per line, UTF-8.
- One record per observation, with exactly these fields:

```json
{"timestamp": "2026-12-15T10:30:01Z", "metric": "runtime_cli_smoke", "value": 1.42, "unit": "s", "meta": {"rep": 3, "iterations": 10, "hardware": "laptop-x", "code_rev": "1758e53"}}
```

| Field | Type | Rule |
|---|---|---|
| `timestamp` | string | ISO 8601 with timezone |
| `metric` | string | snake_case; must match a `metrics[].name` in `.grace/config.md` |
| `value` | number | the measured value |
| `unit` | string | SI-style string (`s`, `MiB`, `J`) |
| `meta` | object | free-form context: repetitions, hardware, code revision, parameters |

Gatherers write this file at their `data_pointer` path (relative to the
target repo root) and append a `measurement` ledger entry with
`provenance: measured`. Analysis skills consume only this format.
