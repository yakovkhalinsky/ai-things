# The bench contract

`model-bench` (ordinary LLMs, local hardware) and `decision-bench`
(System One decision models, with LLMs on the same questions) are separate
tools with separate tasks, graders and metrics. This file is what they
promise in common, so an improvement to one is at least considered for the
other, and the same flag never quietly means two things.

**The rule, for humans and agents alike: any bench change checks the other
bench, updates this file if the contract moves, and runs the conformance
suite.**

```
python3 tools/test_benches_conformance.py
```

Stdlib only, mock Ollama on 127.0.0.1, no real models. There is no CI in
this repo, so nothing runs it for you.

## What is shared in code

`tools/_bench_common.py`, plumbing only: the Ollama HTTP client, auth and
URL redaction, median/CV, console and markdown tables, host and environment
provenance, name parsing, and validation of the common flags. Real
differences are parameters: decision-bench sends `OLLAMA_API_KEY` as a
bearer key and uses 10 s best-effort metadata timeouts (cloud);
model-bench sends no key and allows tags/show 30/60 s, because a local
daemon may be busy loading a model.

Hard boundary: no tasks, graders, metrics, composite or Pareto adapters,
report sections, CLI framework or callbacks in the common module. CLI
shape, filtering, output directories, report sections, composite/Pareto
and the speed-loop shape therefore stay duplicated, as does the two-line
`selected()` in each `tasks.py` (the data modules stay import-free).
`install.sh` copies the whole repo and its wrappers exec into it, so the
shared module works installed; copying one tool directory out of the repo
by hand no longer works.

## Common flags

| Flag | Default | Notes |
| --- | --- | --- |
| `-m`, `--models` | — | Repeatable, comma/space separated. Decision models in decision-bench |
| `--suggest` | off | Suggested models (formatting differs, below) |
| `--suite` | `quick` | `quick` or `full` |
| `-c`, `--category`, `--task` | — | Repeatable filters; filtering selects from the full suite |
| `--speed-only`, `--quality-only` | off | Mutually exclusive |
| `--speed-cases` | `short,medium,long` | decision-bench adds `many` and defaults to all four |
| `--repeats` | 3 | Positive |
| `--timeout` | 300 s | Positive, finite; per model call. A task's `timeout_s` overrides it: the two 16k-context tasks use 900 s, because CPU prefill of a 16k prompt can exceed 300 s (900 s itself is not yet rerun-proven), and a timeout should mean "too slow to use", not silently eat a retrieval measurement |
| `--no-warmup` | off | Otherwise one discarded warmup |
| `--w-quality`, `--w-speed` | 0.6, 0.4 | Finite, non-negative, not both zero |
| `--out`, `--label` | `results/` by `bench.py`, none | Output root and directory suffix |
| `--self-test`, `--list-tasks` | off | Offline |

Tool-specific flags stay tool-specific: model-bench has `--installed`,
`--pull`, `--list-installed`, `--browser`, `--num-predict`, `--num-ctx`,
`--temperature`, `--seed` and `--no-think`; decision-bench has `--llm`,
`--llm-confidence`, `--llm-max-tokens`, `--host`, `--cloud` and
`--no-consistency`. Numeric ones are validated up front too (positive
counts and budgets, finite non-negative temperature).

## Exit codes and failure behaviour

- **0** — a run that wrote a report, including one where individual models
  failed; also `--self-test` passing, `--list-tasks` and `--suggest`.
- **1** — `--self-test` failed, or no model completed at all (for example
  an interrupt before the first result).
- **2** — nothing was benched: bad or contradictory flags, no models, no
  tasks matching a filter, missing models or unavailable browser checks
  (model-bench), and an unreachable or refusing endpoint. No report is
  written for an unreachable server: a bench that never reached it has no
  results, and scripts should see the failure.

Preflight is `GET /api/version` before any model work. A network failure
exits 2 in both. model-bench is strict — any HTTP error exits 2, as befits
a local daemon. decision-bench exits 2 on HTTP 401/403, but treats any
other HTTP response as reachable, notably 404, because `/api/version` may
not exist on Ollama Cloud; the model endpoints then judge themselves.

On a reachable server, one model failing is an ERROR row with the error in
the report, never a crash and never a silent omission. Errored models
score 0 and are excluded from speed normalisation and Pareto, however
fast they were before failing.

## Scoring semantics

- `--quality-only`: composite is quality alone. Latency is still reported
  where a tool has it; it is not blended in.
- `--speed-only`: composite is normalised speed alone.
- Otherwise: `w_quality * quality + w_speed * normalised speed`, speed
  normalised to the fastest **successful** model in the same run, so scores
  are only meaningful within a run. Quality is a weighted task score in
  model-bench and per-question accuracy in decision-bench; speed is decode
  throughput in one and median call latency in the other. Same shape,
  deliberately not the same code.
- Both need a comparison: at least two **eligible** models -- successful,
  with the metric(s) the mode scores (quality for `--quality-only`, speed
  for `--speed-only`, both otherwise). Errored models keep 0 and never
  count; a lone or metric-missing model gets `composite: null`, n/a in the
  tables, blank in CSV, and a `composite_note` saying why. Raw metrics are
  unchanged. Normalisation is over eligible models only.
- `pareto` marks eligible models nothing else beats on both quality and
  speed/latency, and is likewise null below two: a lone model is trivially
  non-dominated, which would dress up no comparison as a win. Ties
  dominate nobody, so equal models both stay on the frontier.

## Output layout and results.json

Both write `results/<UTC timestamp>[-label]/` containing `report.md`,
`results.json`, `report.csv` and `responses/` with the raw material per
model (exact naming differs: decision-bench records exact request and
response JSON per call, model-bench the raw text per task). The console
summary goes to stdout, progress and warnings to stderr. Markdown tables
escape pipes and newlines in cell text.

`results.json` is `{"run": {...}, "results": [...]}`. Common `run` fields:
`utc`, `host`, `python`, `platform`, `server_version`, `endpoint`,
`ollama_env`, `argv`, `suite`, `categories`, `tasks` (the filters),
`task_ids` (what actually ran), `suite_version`, `speed_cases`, `repeats`,
`timeout`,
`weights`, `warnings`. Every result has at least `model`, `error`,
`composite`, `pareto`, `composite_eligible` and `composite_note`.
Everything else is each tool's own, and the conformance suite asserts only
the common set. CSV missing values are blank in both, never `-`; both CSVs
end with `composite_note` and `error`, and `pareto` is `yes`/`no`/blank.

Each tool's `tasks.py` owns an integer `SUITE_VERSION`, recorded as
`run.suite_version` in `results.json`, named in `report.md`, and carried as
a `suite_version` CSV column (blank on an error row, like the other run
fields there). Bump it whenever cases, tasks, questions, prompts, graders
or answers change in a way that makes scores not directly comparable with
an earlier run; a documentation-only change does not. The versions are per
tool, not shared: decision-bench is 2 (version 1 was 28 cases and 63
questions, version 2 is 46 and 114 with the quick suite unchanged), and
model-bench is 2 (version 1 was 15 tasks, version 2 is 30 with the quick
suite unchanged and the version 1 tasks hash-pinned in its self-test). Results
written before the field existed have no version recorded, so nothing may
assume one for them; the conformance suite checks the field in all three
outputs for both tools. A future `--compare` must refuse or flag a
`suite_version` mismatch.

Key names were unified in December 2026: model-bench's `ollama`/`url`/
`labels` and decision-bench's `cases` are gone, with no compatibility
shims. Anything parsing older results files needs the new names.

## Redaction

Endpoint userinfo is stripped from the wire URL and sent as Basic auth,
unless decision-bench's bearer key already claimed the Authorization
header. The password appears in no console line, report, JSON, CSV or raw
response — including server errors that echo it back, provenance
environment, and the reproduce block, which keeps the redacted host rather
than dropping it. `OLLAMA_API_KEY` is read from the environment at request
time, never written anywhere, and provenance is an allowlist that excludes
it.

## Known remaining differences

Deliberate, or at least owned:

- Endpoints, tasks, graders, metrics, speed numbers, report sections and
  CSV columns are different because the models are different.
- Only decision-bench has `--host`/`--cloud`/bearer auth and the tolerant
  preflight; only model-bench knows installed models, pulls, cold load,
  VRAM and browser checks.
- Metadata timeouts and fields differ (above); model-bench keeps licence
  and `context_length`.
- Token counts: decision-bench reports unknown rather than zero when usage
  is missing; model-bench speed counters default missing Ollama counts to
  0, because a local daemon reports them.

TODO if they ever start to matter, not current promises:

- `--suggest` strips comments in model-bench and prints `models.txt` whole
  in decision-bench.
- `--self-test` output shape differs (task table plus harness checks
  against a check list), though the exit code means the same thing.

## New shared ideas are designed here first

A feature both benches might want gets a short design in this file before
either tool grows it: the flag name and default, exit codes, what lands in
`results.json`, what the report shows, and the conformance check. Then each
tool implements its own version, and shared code is extracted only if it is
plumbing under the boundary above. Known candidates:

- **`--compare` across runs** — settle which results.json fields are
  comparable, how suite/flag mismatches are refused, and whether scores
  are recomputed or shown as recorded.
- **Cost** — prices are not guessed. Settle where a price table comes from,
  the currency, and unknown-versus-zero for missing usage.
- **Quality repeats and uncertainty** — settle repeat count, aggregation,
  and how spread is reported without turning a triage harness into a
  statistics package.

Until one of those is designed here, neither bench invents its own version
of it.
