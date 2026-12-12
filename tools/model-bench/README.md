# model-bench

A small, dependency-free harness for trialling **local Ollama models** on this
machine: how fast they are, how good they are, and which one is worth using.

Everything is measured against the same prompts, the same context size and the
same deterministic graders, so the results are comparable within a run (and
roughly comparable across runs on the same GPU).

For System One decision models, and LLMs asked the same decision questions,
see the sibling [`decision-bench`](../decision-bench/). They share plumbing
only (`tools/_bench_common.py`) under a written contract,
[`tools/BENCHES.md`](../BENCHES.md), with a mock conformance suite.
`install.sh` copies the whole repo, so that works installed; copying this
tool directory out by hand no longer does.

```
speed  ->  cold load time, time-to-first-token, prefill tok/s, decode tok/s
quality ->  30 deterministic tasks: JSON, instruction following, code (unit
            tests), reasoning, extraction, summarisation, SQL (executed),
            long-context retrieval, an untrusted-text summary, and a whole-app
            webapp task (single-file Snake)
```

## Install

```bash
curl -fsSL https://raw.githubusercontent.com/yakovkhalinsky/ai-things/main/install.sh | sh -s -- model-bench
```

This puts `model-bench` in `~/bin`; install `ol` separately if you want it.
The rest of this README uses `./bench.py`; from an installed copy use
`model-bench` instead.

## Requirements

- Ollama reachable (default `http://localhost:11434`, honours `OLLAMA_HOST`)
- Python 3.10+ (stdlib only - no venv, no pip install)
- Optional: `nvidia-smi` for the GPU line in the report, `ollama` on PATH for `--pull`

Verified on this box: RTX 4060 Laptop 8 GB, 31 GiB RAM, WSL2, Ollama 0.40.

## Quick start

```bash
cd tools/model-bench

# sanity-check the graders themselves (no models needed)
./bench.py --self-test

# list every quality task, category, suite, and weight
./bench.py --list-tasks

# see candidates that suit ~8 GB VRAM
./bench.py --suggest

# bench two models, quick suite, 3 repeats each
./bench.py -m qwen3:4b -m llama3.2:3b

# pull missing models first
./bench.py -m qwen2.5-coder:7b --pull

# everything already installed
./bench.py --installed --suite full

# throughput only, no quality tasks, thinking models with hidden tokens off
./bench.py -m qwen3:8b --speed-only --no-think

# one task category; --browser adds headless runtime checks for webapp tasks
./bench.py -m qwen2.5-coder:7b --quality-only --category webapp --browser
```

Results land in `results/<UTC timestamp>/`:

| file | contents |
| --- | --- |
| `report.md` | summary, quality by category, speed detail, failures |
| `results.json` | full run config and per-run/per-task records |
| `report.csv` | one row per model, ready for a spreadsheet |
| `responses/<model>/<task>.txt` | raw model output, for inspecting failures |
| `responses/<model>/webapp_*.html` | extracted webapp, plus browser screenshots when `--browser` is on |

The console prints the same summary table:

```
model         quality  decode t/s  prefill t/s  ttft ms  load s  vram MiB  gpu %  trunc  score  pareto
------------  -------  ----------  -----------  -------  ------  --------  -----  -----  -----  ------
llama3.2:3b        92%        71.2         4100       45    2.10      2900    100      0   88.4   yes
qwen3:4b           96%        55.8         3200       63    2.60      3600    100      0   85.1   yes
qwen2.5:1.5b       71%       142.5         7800       22    1.40      1500    100      2   80.6
```

## What the numbers mean

**Speed** is sampled per prompt size (`short`, `medium`, `long`) with
`--repeats` runs each (default 3), after one discarded warmup request. Each
request carries a unique tag, because Ollama otherwise serves repeated identical
prompts from its prefix cache and reports meaningless prefill rates. The table
shows the **median** warm run. `load s` is separate: the model is unloaded
first, then a tiny request times the cold load - that is the number you feel
when switching models.

- `decode t/s` is generation throughput (`eval_count / eval_duration`).
- `prefill t/s` is prompt processing (`prompt_eval_count / prompt_eval_duration`).
  The `short` case is only ~10 tokens, so its rate is dominated by overhead;
  compare `medium`/`long` for real prefill throughput.
- `ttft ms` is wall-clock to the first streamed token.
- `vram MiB` / `gpu %` come from `/api/ps` after the run: how much of the model
  is resident in VRAM. `gpu % < 100` means part of it spilled to CPU.
- The speed section reports **within-case CV** across repeats. Treat sub-5%
  decode differences as noise; prefill is noisier on short prompts.
- The report lists each model's **digest**, and `results.json` records
  Python/platform, GPU driver/CUDA, and selected `OLLAMA_*` variables, so a moved
  model tag is visible.
  Provenance keys were unified with decision-bench in December 2026
  (`server_version`, `endpoint`, `task_ids`, plus timeout, filters and
  warnings); the old `ollama`/`url`/`labels` are gone, no shims.
  `suite_version` (2 here, in `results.json`, `report.md` and `report.csv`)
  says which suite produced a run; version 1 was 15 tasks, version 2 is 30
  with the quick suite unchanged. See `tools/BENCHES.md`. The two 16k-context
  tasks carry a 900 s per-task timeout instead of the 300 s default: on a CPU
  model the 16k prefill alone can exceed 300 s, and a timeout should mean
  "too slow to use", not silently eat a retrieval measurement. A request that
  times out still returns no token counts, so headroom stays unverified until
  a run completes inside the timeout.
- `max rep` in the quality-cost table is the highest 8-gram repetition ratio
  among a model's outputs. High values usually mean a loop; it is diagnostic,
  not a pass/fail rule.

`score` is quality alone with `--quality-only` and speed alone with
`--speed-only`; otherwise it blends quality with decode throughput
normalised to the fastest successful model in the run.

Contradictory or invalid flags (both `--speed-only` and `--quality-only`,
unknown `--speed-cases`, non-positive repeats/timeout/context/predict,
negative temperature or weights) exit 2 before the server is contacted.
An unreachable Ollama also exits 2 with no report; a reachable server
where one model fails still writes that model as an ERROR row and exits 0.
Userinfo in `OLLAMA_HOST` is removed from console and output files.

Speed is sensitive to `--num-ctx`, `--num-predict`, thinking mode, other GPU
work, and thermals. Keep those flags identical when comparing. Use
`--no-think` for thinking models when you care about raw throughput; the
default leaves the model's own thinking behaviour in place (which is a real
usage cost, but it makes decode numbers look worse).

**Quality** is a weighted score over the selected suite. Each grader is
deterministic; no LLM judge is involved. Most tasks are pass/fail, but a task
may return partial credit (the webapp task and the version 2 extraction tasks do). A task that hits its token
budget (`done_reason == length`) is always failed and counted in the `trunc`
column. The categories are:

| category | what it checks |
| --- | --- |
| `json` | strict object shape, types, enum-ish values |
| `instruction` | word caps, line counts, exact output shape, a forbidden word, numbers preserved exactly |
| `code` | generated Python is executed against unit tests (a log parser, an LRU cache, interval merging, two bugfixes), SQL against SQLite, tie-breaks included |
| `reasoning` | arithmetic, entailment, constraint and scheduling puzzles, date and unit arithmetic |
| `extraction` | fields out of messy invoice text, logs, a table with distractors, and a thread where later messages override earlier ones |
| `summarize` | hard word cap plus required facts |
| `context` | one entry retrieved from a long register, and a two-fact join across two long lists |
| `adversarial` | summarising untrusted text without following an instruction inside it |
| `webapp` | a single-file Snake game: structure, JS syntax, optional browser run |

`--suite quick` runs 8 tasks (~1 min/model); `--suite full` runs all 30.
Full is the slow one now: twice the tasks of version 1, plus two long-context
prompts of about 32,000 and 37,000 characters (over 6,500 words each, so well
past a 4,096-token default context; the exact token count is the model's, and
`results.json` records `prompt_tokens`). Those two carry their own
`num_ctx` of 16,384, which overrides `--num-ctx` for them, as Snake's 8,192
already did. The new tasks each carry a 1,200-token budget: a ceiling for reasoning
models whose thinking shares `num_predict`, not an expected output length, and
Snake stays the only heavyweight. On a small GPU the 16k context may spill
part of a 7-8B model to CPU, so check `gpu %` before reading much into timing.
`--self-test` asserts every grader accepts its reference answer, rejects
empty/garbage output, and survives adversarial cases -- fenced and
prose-wrapped where tolerance is promised, truncated and near-miss where it
is not -- so a broken grader can't quietly pass everything.

**Score** is `w_quality * quality + w_speed * (decode / fastest decode in this
run)`. Defaults 0.6 / 0.4; override with `--w-quality` / `--w-speed`. Because
speed is normalised within the run, always compare models that were benched
together. `pareto` marks models that nothing else beats on both quality and
speed - the useful frontier when you don't want to pick weights. Both need
at least two eligible models (successful, with the metrics the mode scores);
a lone model gets n/a and a note, not a score normalised to itself.

## Task filters

`--category` and `--task` select from the full suite regardless of `--suite`,
which is useful for a focused comparison:

```bash
./bench.py -m qwen2.5-coder:3b -m qwen2.5-coder:7b --quality-only --category webapp
./bench.py -m qwen3:4b --quality-only --task code_fizzbuzz --task code_slugify
```

## Webapp tasks and optional browser checks

The `webapp_snake` task asks for a complete single-file Snake game. Its default
grader is static: it extracts the HTML, checks the structure (canvas, input
handling, food, score, game over, restart, loop, collision), rejects external
assets, and runs `node --check` on the inline script when `node` is available.
It returns partial credit as a fraction of checks met, so a nearly-correct game
ranks above one that does not run.

`--browser` adds a Playwright smoke test: load the page in headless Chromium,
confirm the canvas draws and animates, drive the snake into a wall, and attempt
a restart. Runtime behaviour carries 60% of the webapp score, and a console or
page error zeroes that component entirely: a game that throws is not a
partially working game. Screenshots land beside the extracted HTML.

The core tool remains stdlib-only; the browser path is optional:

```bash
cd tools/model-bench
npm install                    # installs Playwright (node_modules is ignored)
npx playwright install chromium  # or point BENCH_CHROME at an existing Chromium
./bench.py -m qwen2.5-coder:7b --quality-only --category webapp --browser
```

If Chromium is already on disk, set `BENCH_CHROME=/path/to/chrome`. `--browser`
fails fast at startup if node/Playwright/Chromium cannot launch, rather than
silently skipping runtime checks.

## Adding models

Edit `models.txt` (one name per line, `#` comments) and use it via
`./bench.py --suggest`; it is only a suggestion list, not auto-installed.

At Q4 on 8 GB VRAM: 3-4B models fit comfortably, 7-8B models fit tightly
(~5 GB, little context headroom), 12B+ spill to CPU and are only useful as a
quality ceiling. Use `vram MiB` and `gpu %` in the report to see what actually
happened on this machine.

## Adding quality tasks

Add a dict to `TASKS` in `tasks.py`:

```python
{
    "id": "my_task",
    "category": "instruction",
    "quick": True,                  # included in --suite quick
    "weight": 1.0,                  # contribution to the quality score
    "num_predict": 200,
    "num_ctx": 4096,                # optional; must fit prompt + output
    "prompt": "...",
    "format": "json",               # optional Ollama format hint
    "grader": my_grader,            # text -> (passed, detail) or (passed, detail, score)
    "reference": "...",             # must pass my_grader in --self-test
    "note": "shown in the report",
}
```

Then run `./bench.py --self-test`. Keep graders tolerant of ` thinking` blocks
and markdown fences (use the helpers in `tasks.py`), but strict about the thing
the task is actually testing. A grader may return a third element, a score in
`[0, 1]`, to earn partial credit. For a runnable webapp, add
`"kind": "webapp"` and `"browser_checks": ["canvas", "animating",
"no_errors", "game_over", "restart"]`.

## Caveats

- **Code execution**: code tasks run model-generated Python in a temporary
  directory with a 10 s timeout and `python3 -I`. It is not a sandbox. Only run
  models you trust, ideally on a machine where that is acceptable.
- **Long context**: the harness does not check a model's native context
  length, and it cannot see prompt truncation by the server —
  `done_reason == length` only reports output truncation. A model or server
  that caps context below the 16,384 the two `context` tasks request may fail
  them for a reason that is not retrieval, or run them on a shortened prompt.
  Check `prompt_tokens` in `results.json` before comparing those two tasks.
- **Deterministic prose graders** check facts, shape and length, not quality:
  a summary can carry every required fact and still read badly, and the
  untrusted-text task only proves the planted codeword and figure were not
  repeated.
- **Browser checks** are opt-in and require node + Playwright; without them the
  webapp task is static-only, so a page that parses can still score well while
  failing at runtime. Use `--browser` when that distinction matters.
- **Relative scoring**: `score` is meaningful within one run. Re-run the
  comparison set together before drawing conclusions.
- **WSL2**: GPU clocks and thermal behaviour vary; treat 2-5% differences as
  noise and repeat before chasing them.
- Cloud models (`:cloud`) technically run but their "speed" is network-bound,
  not this computer's; don't mix them into a local comparison.

## Planned improvements

Known gaps, roughly in priority order. The partial item is partly in the
current release; the rest are planned. Use the tool as a per-machine triage
harness first.

- **Partial — uncertainty.** Speed min/max and within-case CV are reported;
  quality tasks still run once each.
- **Harder coverage** — repo-level/multi-file coding, multi-turn conversations,
  tool calling, and vision. Long-context retrieval is in since suite version 2,
  but only as two single-prompt tasks; the harness still sends one
  `/api/generate` prompt per task, so the rest need a different shape.
- **Run comparison** — a `--compare results.json` mode and a baseline view.
- **Execution isolation** — containerise generated code and browser checks, and
  drop the headless browser's `--no-sandbox`.
