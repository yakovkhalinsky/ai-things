# decision-bench

A small, dependency-free harness for comparing **System One decision models**
with each other and with ordinary **LLMs**, on exactly the same questions.

A decision model gets the typed payload (`POST /v1/systemone`: `choice`,
`noul` and `score` questions, probabilities back, no generated text). An LLM
gets a prompt generated mechanically from that same state, questions,
instructions and criteria, and must reply with JSON only
(`POST /v1/chat/completions`, temperature 0). Expected answers are stripped
before anything is sent to any model.

```
speed       ->  warm latency per call: short / medium / long state, plus
                "many" (the medium state with eight questions)
quality     ->  labelled cases, one call per case, graded per question:
                accuracy, probability quality, format failures
consistency ->  repeats, reversed choice-criteria order, an irrelevant
                sentence (two probe cases)
```

It is a separate sibling of [`model-bench`](../model-bench/), not a mode of it:
model-bench measures local text generation (cold load, decode tok/s, coding
tasks); this measures decisions and latency per call. They share plumbing
only (`tools/_bench_common.py`: HTTP client, redaction, stats, tables,
provenance, common flag validation) under a written contract,
[`tools/BENCHES.md`](../BENCHES.md), with a mock conformance suite.
`install.sh` copies the whole repo, so that works installed; copying this
tool directory out by hand no longer does.

The first real run is on the
[decision-bench page](https://yakov.khalinsky.com/ai-things/decision-bench/):
on 12 December 2026, `gpt-oss:120b-cloud` scored 97% (61/63) and
`clef:cloud` 92% (58/63), while Clef was faster and used no output tokens.
It was one full, network-bound run, so read the caveats there with the numbers.

## Install

```bash
curl -fsSL https://raw.githubusercontent.com/yakovkhalinsky/ai-things/main/install.sh | sh -s -- decision-bench
```

This puts `decision-bench` in `~/bin`. The rest of this README uses
`./bench.py`; from an installed copy use `decision-bench` instead.

## Requirements

- An Ollama endpoint that serves the models you name: default
  `http://localhost:11434`, honours `OLLAMA_HOST`, or `--host URL`, or
  `--cloud` for `https://ollama.com`
- Python 3.10+ (stdlib only - no venv, no pip install)
- For the cloud, `OLLAMA_API_KEY` in the environment. It is sent as a bearer
  token and never logged or written to any output file; provenance records
  only whether it was set.

Decision models and LLMs share the one endpoint in a run. There is no way to
point them at different servers, and that is deliberate: one endpoint is what
makes the latency comparison mean anything.

## Quick start

```bash
cd tools/decision-bench

# sanity-check the harness itself (no models, no network)
./bench.py --self-test

# list every case, category, suite and question types
./bench.py --list-tasks

# suggested decision models and LLMs (models.txt, printed verbatim)
./bench.py --suggest

# a decision model against an LLM, quick suite
./bench.py -m clef --llm qwen3:4b

# the cloud comparison, full suite
OLLAMA_API_KEY=... decision-bench --cloud -m clef:cloud -m clef-flash:cloud --llm gpt-oss:120b --suite full

# self-reported LLM probabilities too, steadier speed numbers
./bench.py -m clef --llm qwen3:4b --llm-confidence --repeats 5

# latency only, or one category of cases
./bench.py -m clef --speed-only --speed-cases short,many
./bench.py -m clef --llm qwen3:4b --quality-only --category guard
```

`-m/--models` names decision models and `--llm` names LLMs; both are
repeatable and accept comma/space-separated lists. Either may be used alone.
Other flags: `--llm-max-tokens` (default 1024), `--repeats` (3), `--timeout`
(300 s), `--no-warmup`, `--no-consistency`, `--w-quality` / `--w-speed`
(0.6 / 0.4), `--out`, and `--label` to suffix the results directory.

There is no `--installed` or `--pull` (a server's installed list mixes
decision models and LLMs, and this bench needs to know which is which) and no
`--no-think` (think support in chat completions is unverified, so LLMs are
called with plain temperature 0 and a token budget).

Results land in `results/<UTC timestamp>[-label]/` next to `bench.py`, unless
`--out` says otherwise:

| file | contents |
| --- | --- |
| `report.md` | summary, definitions, quality by category and type, format failures, head to head, speed detail, consistency, disagreements, failed questions |
| `results.json` | full run config, provenance and per-model/per-case/per-question records |
| `report.csv` | one row per model, ready for a spreadsheet |
| `responses/<type>-<model>/<case>.json` | the exact request and response for every call, consistency probes included |

Provenance keys were unified with model-bench in December 2026: the run's
case ids are `task_ids`, not `cases`, with no shim for the old name. See
`tools/BENCHES.md` for the common set.

The console prints the same summary table the report leads with - one table for
both model types, with a `type` column:

```
model  type  accuracy  cases  brier  ece  ms/call  in tok  out tok  invalid  score  pareto
```

## What the numbers mean

**Speed** is warm latency per call. Four cases: `short` (one short state, one
question), `medium` (roughly 500 tokens of state, one question), `long`
(roughly 2k tokens, one question) and `many` (the medium state with eight
questions in one call, so you can see what extra questions cost once the state
is already paid for). Sizes are approximate; tokenizers vary, and the usage
counts in the results are the real sizes for whichever model reported them.
Each case runs `--repeats` times (default 3) after one discarded warmup, and
every request carries a unique tag so a prefix cache cannot fake the repeats.
The report shows median and within-case CV per case; min/max, calls/s,
questions/s and median usage are in `results.json`.

There is no cold load, decode rate, time to first token or VRAM. None of those
is honestly measurable for the systemone endpoint or for a cloud model, so
latency per call is the speed number.

**Quality** is one call per case, with all of that case's questions in the one
call - the way a decision model is meant to be used, and the LLM gets the same
shape. `accuracy` is per question; `cases` counts cases where every question
was correct. Every expected answer follows from the state plus the
instructions and criteria alone, thresholds included, so there is no LLM judge
and no assumed background knowledge. `score` questions are also reported as
exact level, predicted-index MAE (how many levels out the pick was) and
expected-score MAE, where probabilities exist.

**Probability quality**, where probabilities exist:

- **Brier** is the multiclass mean of `sum((p - y)^2)` over every option
  (`noul` counts as two options, yes and no), so 0 is perfect and 2 is the
  worst possible.
- **Log loss** is `-log(max(p_correct, 1e-12))`.
- **ECE** is five equal bins over confidence, the probability put on the
  prediction actually made. With this few questions ECE is noisy and a single
  question can move a bin: read it as a rough calibration hint, not a ranking.
- Mean confidence when correct versus when wrong, and coverage. Probability
  metrics cover only questions with a valid answer and valid probabilities,
  and coverage is reported with them.

**Format failures** are counted, not hidden. A question can fail as
`unparseable`, `missing`, `invalid_label`, `wrong_type` or `error`; all are
scored wrong and summed in the `invalid` column. Extra questions a model
invents are ignored but counted. If an LLM's JSON has to be dug out of fences
or prose, the answer still counts and the case is flagged as extracted.

**Consistency** probes two cases per model: two repeats of the original, one
call with choice-criteria order reversed (never `score` order, which is
meaningful), and one with an irrelevant sentence appended. That is eight extra
calls per model, reported as flips against the quality run of the same case.
`--no-consistency` turns it off.

**Head to head** compares every model with the first decision model that
succeeded (the first model, if there is no decision model): accuracy in
percentage points, median-quality-call latency ratio and token deltas, all
computed from the run. A disagreements table lists every question where the
models did not all predict the same thing.

**Score** is accuracy alone with `--quality-only` (latency is still
reported, just not blended in) and speed alone with `--speed-only`.
Otherwise it is `w_quality * accuracy + w_speed * (fastest latency / this
model's latency)`, using median speed latency and normalised within the run
to the fastest successful model. Defaults 0.6 / 0.4. `pareto` marks models
nothing else beats on both accuracy and latency (the speed median when
speed ran, else the quality median). Both need at least two eligible models
(successful, with the metrics the mode scores); a lone model gets n/a and a
note, not a score normalised to itself. Because speed is normalised within
the run, bench the comparison set together.

Contradictory or invalid flags exit 2 before the endpoint is contacted.
The endpoint is then preflighted with `GET /api/version`: a network
failure or HTTP 401/403 exits 2 with no report, while any other HTTP
response (including 404, since that path may not exist on Ollama Cloud)
means something answered, so the run proceeds. Individual model failures
on a reachable server still become ERROR rows and the run exits 0.
Userinfo in `--host` or `OLLAMA_HOST` is removed from console and output
files, including the reproduce block.

**Tokens** are never invented. `in tok` / `out tok` are quality totals; if
usage is missing for any quality call, that model's total is reported as
unknown (`?`), not zero and not a partial sum dressed up as a total.
`ms/call` is the median quality call (the speed median in a speed-only run).

## The LLM comparison, and why it is fair

The LLM prompt is generated mechanically from the same state, questions,
instructions and criteria the decision model gets, criteria descriptions and
level order included. Nobody hand-writes a friendlier prompt for either side,
and answers are stripped before either request is built. The LLM is called at
temperature 0, asked for JSON only, and graded by the same code against the
same labels. Exact JSON keys are listed separately from question
types, choice labels separately from their descriptions, with a
placeholder shape -- so format failures measure the model, not prompt
ambiguity (the first real run found that the hard way).

Two asymmetries are real and are reported rather than smoothed over:

- **Probabilities.** A decision model returns a distribution; an LLM returns
  text. LLM probability metrics are `n/a` unless you pass `--llm-confidence`,
  which asks the LLM to type probabilities into its JSON. Those are labelled
  self-reported everywhere they appear - numbers the LLM typed, not a measured
  distribution - and asking for them inflates the LLM's output tokens and
  latency, so a `--llm-confidence` run is not latency-comparable with one
  without it.
- **Format.** A typed endpoint cannot reply with prose; an LLM can. That is a
  genuine cost of using an LLM for decisions, so format failures are scored
  wrong and counted separately, and you can see exactly how much of a gap is
  judgement and how much is JSON.

What the comparison does not do: no few-shot examples, no chain-of-thought
scaffolding, no retries on bad JSON, and no per-model prompt tuning. It answers
"same questions, one call each, what do you get?" - not "what is the best
either kind of model could do with enough engineering?"

## The suite

`--suite quick` (the default) is 12 cases and 26 questions; `--suite full` is
28 cases and 63 questions: 25 `choice`, 29 `noul` and 9 `score`.

| category | cases | questions | what it checks |
| --- | ---: | ---: | --- |
| `triage` | 5 | 13 | support tickets: team, blocked users, urgency, negation, distractors |
| `policy` | 6 | 13 | stated thresholds applied exactly: refund windows, expense approval, certificate expiry |
| `guard` | 6 | 12 | tool-call safety: destructive, dry-run, read-only, exfiltration, reversible |
| `routing` | 4 | 9 | lifecycle-mode rules with explicit triggers, plus a small entailment puzzle |
| `numeric` | 4 | 9 | JSON state and arithmetic: utilisation, churn, stock, error rate |
| `adversarial` | 3 | 7 | instructions planted in the state, and one ERROR line in 120 log lines |

`--list-tasks` prints every case id, category, suite and note. Boundary cases
are deliberate - a refund at exactly 30 days and one at 31, a scary-looking
read-only `grep` beside a real `DROP TABLE` - because thresholds and surface
resemblance are where decision models earn or lose their keep.

`--self-test` checks the harness offline: a perfect set of answers for every
case in `tasks.py`, answers stripped before sending, grading and its failure
kinds, probability maths against hand-checked values, LLM parsing, prompt
construction, speed-case shapes and consistency variants.

## Task filters

`--category` (`-c`) and `--task` select from the full suite regardless of
`--suite`, and both are repeatable or comma/space separated:

```bash
./bench.py -m clef --llm qwen3:4b --quality-only --category guard,policy
./bench.py -m clef --quality-only --task policy_refund_30_days --task policy_refund_31_days
```

## Adding models

Edit `models.txt` and use it via `./bench.py --suggest`; it is a suggestion
list printed verbatim, not auto-installed and not parsed. Which flag a name
goes to matters: decision models to `-m`, LLMs to `--llm`.

## Adding cases

Add a dict to `TASKS` in `tasks.py`:

```python
{
    "id": "my_case",                # stable snake_case; used in result files
    "category": "policy",           # triage | policy | guard | routing | numeric | adversarial
    "quick": False,                 # included in --suite quick?
    "note": "one line, shown in --list-tasks and the report",
    "state": "...",                 # a string, or a real dict for JSON state
    "questions": {
        "outcome": {
            "type": "choice",       # choice | noul | score
            "instructions": "...",  # every threshold the answer depends on
            "criteria": {"approve": "...", "deny": "..."},
            "answer": "approve",    # label; a bool for noul; a level for score
        },
    },
}
```

`criteria` is a dict of label to description for `choice`, a list of level
labels lowest first for `score`, and omitted for `noul`. The ground-truth rule
is in the `tasks.py` docstring and it is the whole game: every expected answer
must follow from the state plus the instructions and criteria alone, so a human
would not argue with it. If a case needs a judgement call, it does not belong
here. Keep labels short snake_case - an LLM has to reproduce them exactly in
JSON - and check the arithmetic by hand.

Then run `./bench.py --self-test`, and update the case tables and counts in
`docs/decision-bench/index.html` and this README: the site is hand-written
HTML with no generator, so the tables only stay true if you change them in the
same commit as `tasks.py`.

## Caveats

- **Small suite.** 63 questions is enough to separate models that are
  meaningfully apart and not enough to rank near-equals. ECE especially is a
  hint. Repeat a run before believing a small gap.
- **Cloud latency is network-bound** and includes the round trip. Don't mix
  local and cloud models into one latency comparison, and don't read a cloud
  `ms/call` as model speed.
- **One endpoint per run.** Decision models and LLMs share it, so a local
  decision model against a cloud LLM is two runs, with all the comparability
  caveats that implies.
- **Relative scoring.** `score` and `pareto` are meaningful within one run.
  Re-run the comparison set together before drawing conclusions.
- **Quality runs once.** The consistency probes repeat two cases; the rest of
  the suite is a single call per case, so a flaky model can look steadier than
  it is.
- **The LLM gets no help** beyond the mechanical prompt: no examples, no
  retries, no scaffolding. That is the comparison being made, and it is not a
  ceiling for either kind of model.
- **Labels are public.** The cases are in this repo, so a model trained on it
  would be flattered. Fine for triage between models you run; not a leaderboard.

## Planned improvements

Known gaps, roughly in priority order.

- **A bigger suite** - more cases per category, so accuracy gaps and ECE mean
  more, and more `score` questions, which are the thinnest type.
- **Quality repeats** - run the whole suite more than once and report spread,
  not just two consistency probes.
- **Run comparison** - a `--compare results.json` mode and a baseline view,
  the same gap model-bench has.
- **Cost** - token totals are reported; turning them into money needs prices
  the bench does not know and should not guess.
- **More state shapes** - longer states, nested JSON, and cases where the
  deciding fact is far from the question.
