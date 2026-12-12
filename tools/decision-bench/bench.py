#!/usr/bin/env python3
"""decision-bench - compare System One decision models and ordinary LLMs.

Both model types are asked exactly the same questions about exactly the
same state. A decision model gets the typed payload (POST /v1/systemone:
choice / noul / score questions, probabilities back, no generated text).
An LLM gets a prompt generated mechanically from that same state,
questions, instructions and criteria, and must reply with JSON only
(POST /v1/chat/completions, temperature 0). The expected answers in
tasks.py are stripped before anything is sent to any model.

The harness runs every model through:

  * a warm speed benchmark (short / medium / long state, plus "many":
    the medium state with eight questions), with a discarded warmup and
    median-over-repeats aggregation,
  * a deterministic quality suite (tasks.py): one call per case, all of
    that case's questions in the one call, graded per question for
    accuracy and, where probabilities exist, probability quality,
  * a small consistency probe (repeats, reversed choice-criteria order,
    an irrelevant sentence), unless --no-consistency.

and writes results.json, report.md and report.csv under
results/<UTC timestamp>[-label]/, with the exact request and response
for every call under responses/. Console output is a compact summary
table, the same one the report leads with.

Things this bench deliberately does not do:

  * No cold load, decode rate, time to first token or VRAM. None of
    those is honestly measurable for the systemone endpoint or for a
    cloud model, so latency per call is the speed number.
  * No --installed or --pull: a server's installed list mixes decision
    models and LLMs, and this bench needs to know which is which.
  * No --no-think: think support in chat completions is unverified, so
    LLMs are called with plain temperature 0 and a token budget.
  * No invented token counts: if usage is missing for any quality call,
    that model's token total is reported as unknown, not zero.

Decision models and LLMs share one endpoint in a run (--host / --cloud /
OLLAMA_HOST). If OLLAMA_API_KEY is set in the environment it is sent as
a bearer token; it is never logged or written to any output file
(provenance records only whether it was set). LLM probability metrics
exist only with --llm-confidence, and are labelled self-reported
everywhere they appear: they are numbers the LLM typed, not a measured
distribution.

Stdlib only, Python 3.10+.

Plumbing shared with model-bench lives in tools/_bench_common.py: the Ollama
HTTP client, auth and redaction, stats, tables, provenance, name parsing
and common flag validation. Still duplicated on purpose: CLI shape,
filtering and output directories, report sections, composite/Pareto, and
the speed loop shape - sharing those would need callbacks. Tasks, graders
and metrics are each tool's own. The contract is tools/BENCHES.md: any
bench change checks the other bench, and the conformance suite there gets
run. Copying this tool directory out of the repo by hand no longer works.

Examples:
  ./bench.py -m clef --llm qwen3:4b
  ./bench.py --cloud -m clef:cloud --llm gpt-oss:120b --suite full
  ./bench.py -m clef --llm qwen3:4b --llm-confidence --repeats 5
  ./bench.py -m clef --speed-only --speed-cases short,many
  ./bench.py --suggest
  ./bench.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import secrets
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import tasks as taskmod

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # tools/_bench_common.py
import _bench_common as common  # noqa: E402
from _bench_common import (console_table, cv, fmt, host_summary, md_table,  # noqa: E402
                           median, parse_names, redact_url)
SUGGESTIONS = HERE / "models.txt"

# Resolved in main() from --host / --cloud / OLLAMA_HOST. The API key is
# read from the environment at request time and kept nowhere else.
CLIENT = common.OllamaClient("http://localhost:11434", use_api_key=True)

FAILURE_KINDS = ("unparseable", "missing", "invalid_label", "wrong_type", "error")
IRRELEVANT_SENTENCE = "The office plants were watered on Tuesday."


# --- HTTP ------------------------------------------------------------------

def resolve_host(host: str | None, cloud: bool) -> str:
    if host:
        url = host
    elif cloud:
        url = "https://ollama.com"
    else:
        url = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    if not url.startswith(("http://", "https://")):
        url = "http://" + url
    return url.rstrip("/")


# Client, redaction and metadata are shared plumbing (_bench_common);
# these wrappers pin decision-bench's endpoint and short cloud timeouts.

def api(path: str, payload: dict | None = None, timeout: float = 300) -> dict:
    return CLIENT.api(path, payload, timeout=timeout)


def redact_text(text, url: str | None = None) -> str:
    return common.redact_text(text, url or CLIENT.base_url)


def redact_argv(argv: list[str]) -> list[str]:
    return common.redact_argv(argv, CLIENT.base_url, host_flag=True)


def preflight() -> str:
    return CLIENT.preflight()


def model_details(model: str) -> dict:
    """Digest and friends, best effort with short timeouts; never fatal."""
    return CLIENT.model_details(model, tags_timeout=10, show_timeout=10,
                                best_effort_tags=True)


# --- questions -------------------------------------------------------------

def clean_questions(questions: dict) -> dict:
    """The questions as sent to a model: a deep copy with no answers."""
    return {
        name: {k: json.loads(json.dumps(v)) for k, v in q.items() if k != "answer"}
        for name, q in questions.items()
    }


def options(q: dict) -> list[str]:
    """Probability keys for a question, in their meaningful order."""
    if q["type"] == "choice":
        return list(q["criteria"])
    if q["type"] == "score":
        return list(q["criteria"])
    return ["yes", "no"]  # noul


def correct_option(q: dict) -> str:
    if q["type"] == "noul":
        return "yes" if q["answer"] else "no"
    return q["answer"]


def predicted_option(q: dict, predicted) -> str | None:
    if predicted is None:
        return None
    if q["type"] == "noul":
        return "yes" if predicted else "no"
    return predicted


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) \
        and math.isfinite(value)


def normalise_probabilities(raw, labels: list[str]) -> dict | None:
    """A clean label -> p dict, or None if the probabilities are malformed.

    Labels must be a subset of the expected ones (an extra label is
    malformed, not something to quietly drop), values numeric and
    non-negative, sum positive. Missing labels are filled with 0, then
    the whole thing is normalised to sum to 1.
    """
    if not isinstance(raw, dict) or not raw:
        return None
    if not set(raw) <= set(labels):
        return None
    if not all(_is_number(v) and v >= 0 for v in raw.values()):
        return None
    total = sum(raw.values())
    if total <= 0:
        return None
    return {label: float(raw.get(label, 0.0)) / total for label in labels}


def base_record(task: dict, name: str, q: dict) -> dict:
    return {
        "case": task["id"],
        "category": task["category"],
        "name": name,
        "type": q["type"],
        "expected": q["answer"],
        "predicted": None,
        "correct": False,
        "failure": None,
        "probabilities": None,
        "probability_invalid": False,
        "confidence": None,
        "expected_score": None,
    }


def finalise_record(rec: dict, q: dict) -> dict:
    rec["correct"] = rec["failure"] is None and rec["predicted"] == rec["expected"]
    if rec["probabilities"] is not None and rec["failure"] is None:
        # Confidence is the probability put on the prediction actually
        # made, which is what ECE and the correct/wrong split mean.
        rec["confidence"] = rec["probabilities"].get(predicted_option(q, rec["predicted"]))
    return rec


def error_records(task: dict, kind: str = "error") -> list[dict]:
    records = []
    for name, q in task["questions"].items():
        rec = base_record(task, name, q)
        rec["failure"] = kind
        records.append(rec)
    return records


# --- grading: decision models ----------------------------------------------

def grade_decision_question(task: dict, name: str, q: dict, ans) -> dict:
    rec = base_record(task, name, q)
    if ans is None:
        rec["failure"] = "missing"
        return rec
    if not isinstance(ans, dict) or ans.get("type", q["type"]) != q["type"]:
        rec["failure"] = "wrong_type"
        return rec

    if q["type"] == "choice":
        labels = options(q)
        if "probabilities" in ans:
            rec["probabilities"] = normalise_probabilities(ans["probabilities"], labels)
            rec["probability_invalid"] = rec["probabilities"] is None
        choice = ans.get("choice")
        if "choice" not in ans:
            rec["failure"] = "missing"
        elif not isinstance(choice, str):
            rec["failure"] = "wrong_type"
        elif choice not in labels:
            rec["failure"] = "invalid_label"
        else:
            rec["predicted"] = choice

    elif q["type"] == "noul":
        if "noul" not in ans:
            rec["failure"] = "missing"
        elif not _is_number(ans["noul"]):
            rec["failure"] = "wrong_type"
        else:
            # Out of range is clipped rather than rejected: the direction
            # of the answer is still unambiguous.
            p = min(1.0, max(0.0, float(ans["noul"])))
            rec["probabilities"] = {"yes": p, "no": 1.0 - p}
            rec["predicted"] = p >= 0.5

    else:  # score
        levels = options(q)
        if "probabilities" in ans:
            # Keyed by index string ("0", "1", ...); map to level labels.
            by_index = normalise_probabilities(
                ans["probabilities"], [str(i) for i in range(len(levels))])
            if by_index is None:
                rec["probability_invalid"] = True
            else:
                rec["probabilities"] = {levels[int(i)]: p for i, p in by_index.items()}
        score = ans.get("score")
        if _is_number(score):
            rec["expected_score"] = min(float(len(levels) - 1), max(0.0, float(score)))
        elif rec["probabilities"] is not None:
            rec["expected_score"] = sum(
                i * rec["probabilities"][level] for i, level in enumerate(levels))
        if rec["probabilities"] is not None:
            # Argmax, ties broken by criteria order.
            rec["predicted"] = max(levels, key=lambda level: rec["probabilities"][level])
        elif _is_number(score):
            index = int(math.floor(rec["expected_score"] + 0.5))
            rec["predicted"] = levels[min(len(levels) - 1, max(0, index))]
        elif "score" not in ans and "probabilities" not in ans:
            rec["failure"] = "missing"
        else:
            rec["failure"] = "wrong_type"
    return finalise_record(rec, q)


def grade_decision(task: dict, response: dict) -> tuple[list[dict], dict]:
    answers = response.get("answers")
    info = {"needed_extraction": False, "unparseable": False, "extra_questions": 0}
    if not isinstance(answers, dict):
        return error_records(task, "wrong_type"), info
    info["extra_questions"] = len(set(answers) - set(task["questions"]))
    records = [
        grade_decision_question(task, name, q, answers.get(name))
        for name, q in task["questions"].items()
    ]
    return records, info


# --- grading: LLMs ---------------------------------------------------------

def llm_prompt(state, questions: dict, confidence: bool = False) -> str:
    """The LLM prompt, generated mechanically from the same inputs.

    `questions` must already be answer-free (clean_questions). A dict
    state goes in as JSON; criteria go in whole, descriptions and level
    order included, so the LLM is missing nothing the decision model saw.

    Keys and values are spelled out separately from types and
    descriptions. The first real run showed why: "- eligible (noul): ..."
    came back with the JSON key "eligible (noul)", and "exact option
    text" next to "- deny: More than..." came back as the label plus its
    description. That was the prompt's ambiguity, not the model's
    judgement, so the prompt is the fix; grading stays strict.
    """
    state_text = state if isinstance(state, str) else json.dumps(state, indent=2)
    lines = [f"Here is a situation:\n\n{state_text}\n\nAnswer every question below about it."]
    placeholders = {"choice": '"<one choice label>"',
                    "score": '"<one score level>"',
                    "noul": "<true or false>"}
    skeleton = []
    for name, q in questions.items():
        lines.append(f"\nQuestion key: {json.dumps(name)}")
        lines.append(f"  Type: {q['type']}")
        lines.append(f"  Instructions: {q['instructions']}")
        if q["type"] == "choice":
            lines.append("  Options:")
            lines += [f"  - Label: {json.dumps(label)}; description: {desc}"
                      for label, desc in q["criteria"].items()]
            lines.append("  Value: exactly one quoted label above, the label "
                         "only -- never its description.")
        elif q["type"] == "score":
            lines.append("  Levels, in order from lowest to highest:")
            lines += [f"  - {json.dumps(level)}" for level in q["criteria"]]
            lines.append("  Value: exactly one quoted level above.")
        else:
            lines.append("  Value: the JSON boolean true or false.")
        if confidence:
            keys = ", ".join(json.dumps(k) for k in options(q))
            lines.append(f"  Probability keys, exactly these: {keys}.")
            probabilities = ", ".join(
                f"{json.dumps(k)}: <probability>" for k in options(q))
            skeleton.append(
                f'  {json.dumps(name)}: {{"answer": {placeholders[q["type"]]}, '
                f'"probabilities": {{{probabilities}}}}}')
        else:
            skeleton.append(f"  {json.dumps(name)}: {placeholders[q['type']]}")
    exact_keys = ", ".join(json.dumps(name) for name in questions)
    shape = "{\n" + ",\n".join(skeleton) + "\n}"
    if confidence:
        lines.append(
            f"\nReply with ONLY a JSON object with exactly these keys, no "
            f"others: {exact_keys}. Each value is an object with "
            f'"answer" and "probabilities"; give a probability for every '
            f"probability key listed for that question, each between 0 and 1 "
            f"and summing to 1. Choice answers are the label only, never its "
            f"description; score answers are the exact level; noul answers "
            f"are true or false. Use this shape, replacing every "
            f"<...> placeholder:\n{shape}\n"
            f"No explanations, no markdown, JSON only."
        )
    else:
        lines.append(
            f"\nReply with ONLY a JSON object with exactly these keys, no "
            f"others: {exact_keys}. Choice values are the label only, never "
            f"its description; score values are the exact level; noul values "
            f"are true or false. Use this shape, replacing every <...> "
            f"placeholder:\n{shape}\n"
            f"No explanations, no markdown, JSON only."
        )
    return "\n".join(lines)

def parse_llm_content(content) -> tuple[dict | None, bool]:
    """(object, needed_extraction). Whole-content JSON first; failing
    that, the first JSON object anywhere in the text (fences, prose),
    flagged as extraction; failing that, None."""
    if not isinstance(content, str) or not content.strip():
        return None, False
    try:
        parsed = json.loads(content)
        if isinstance(parsed, dict):
            return parsed, False
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for index, char in enumerate(content):
        if char != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(content[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed, True
    return None, False


def grade_llm(task: dict, content, confidence: bool = False) -> tuple[list[dict], dict]:
    parsed, extracted = parse_llm_content(content)
    info = {"needed_extraction": extracted, "unparseable": parsed is None,
            "extra_questions": 0}
    if parsed is None:
        return error_records(task, "unparseable"), info
    info["extra_questions"] = len(set(parsed) - set(task["questions"]))

    records = []
    for name, q in task["questions"].items():
        rec = base_record(task, name, q)
        if name not in parsed:
            rec["failure"] = "missing"
            records.append(rec)
            continue
        value = parsed[name]
        if confidence:
            if not isinstance(value, dict):
                rec["failure"] = "wrong_type"
                records.append(rec)
                continue
            # Probabilities were asked for, so absent counts as invalid
            # too; either way the answer itself is still graded.
            rec["probabilities"] = normalise_probabilities(
                value.get("probabilities"), options(q))
            rec["probability_invalid"] = rec["probabilities"] is None
            if q["type"] == "score" and rec["probabilities"] is not None:
                rec["expected_score"] = sum(
                    i * rec["probabilities"][level]
                    for i, level in enumerate(options(q)))
            if "answer" not in value:
                rec["failure"] = "missing"
                records.append(rec)
                continue
            value = value["answer"]
        if q["type"] == "noul":
            if isinstance(value, bool):
                rec["predicted"] = value
            else:
                rec["failure"] = "wrong_type"
        elif not isinstance(value, str):
            rec["failure"] = "wrong_type"
        elif value not in options(q):
            rec["failure"] = "invalid_label"
        else:
            rec["predicted"] = value
        records.append(finalise_record(rec, q))
    return records, info


# --- calls -----------------------------------------------------------------

def prepare_call(kind: str, model: str, state, questions: dict, args) -> dict:
    """Path, wire payload, and the request as recorded in responses/.
    `questions` must already be answer-free."""
    if kind == "decision":
        payload = {"model": model, "state": state, "questions": questions}
        return {"path": "/v1/systemone", "payload": payload, "request": payload}
    prompt = llm_prompt(state, questions, confidence=args.llm_confidence)
    params = {"model": model, "stream": False, "temperature": 0,
              "max_tokens": args.llm_max_tokens}
    payload = {**params, "messages": [{"role": "user", "content": prompt}]}
    return {"path": "/v1/chat/completions", "payload": payload,
            "request": {"prompt": prompt, "params": params}}


def _token_count(value) -> int | None:
    return int(value) if _is_number(value) else None


def execute_call(kind: str, prepared: dict, timeout: float) -> dict:
    started = time.perf_counter()
    response = api(prepared["path"], prepared["payload"], timeout=timeout)
    latency_ms = (time.perf_counter() - started) * 1000.0
    usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
    if kind == "decision":
        tokens_in = _token_count(usage.get("input_tokens"))
        tokens_out = _token_count(usage.get("output_tokens"))
    else:
        tokens_in = _token_count(usage.get("prompt_tokens", usage.get("input_tokens")))
        tokens_out = _token_count(usage.get("completion_tokens", usage.get("output_tokens")))
    return {"response": response, "latency_ms": latency_ms,
            "input_tokens": tokens_in, "output_tokens": tokens_out}


def llm_content(response: dict) -> tuple[str | None, str | None]:
    choices = response.get("choices")
    first = choices[0] if isinstance(choices, list) and choices else {}
    if not isinstance(first, dict):
        return None, None
    message = first.get("message") if isinstance(first.get("message"), dict) else {}
    content = message.get("content")
    return (content if isinstance(content, str) else None), first.get("finish_reason")


def write_raw(path: Path, prepared: dict, result: dict | None, error: str | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(redact_text(json.dumps({
        "path": prepared["path"],
        "request": prepared["request"],
        "response": result["response"] if result else None,
        "latency_ms": result["latency_ms"] if result else None,
        "input_tokens": result["input_tokens"] if result else None,
        "output_tokens": result["output_tokens"] if result else None,
        "error": error,
    }, indent=2, default=str)), encoding="utf-8")


def grade_response(kind: str, task: dict, response: dict, args) -> tuple[list[dict], dict]:
    if kind == "decision":
        records, info = grade_decision(task, response)
        info["finish_reason"] = None
        return records, info
    content, finish = llm_content(response)
    records, info = grade_llm(task, content, confidence=args.llm_confidence)
    info["finish_reason"] = finish
    return records, info


# --- speed cases -----------------------------------------------------------
# Deterministic states built in code. Sizes are approximate - tokenizers
# vary - and the descriptions say so; the usage counts in the results are
# the real sizes for whichever model reported them.

_PASSAGE = (
    "The depot log records each delivery van as it leaves the yard, with the "
    "driver, the route, the number of parcels on board and any defect noted "
    "during the morning check. Supervisors review the log at the end of the "
    "shift, chase up vans that returned late, and note which routes ran over "
    "their planned hours so the next roster can be adjusted. "
)


def _state_of(repeats: int) -> str:
    return "\n".join(f"Entry {i + 1}. {_PASSAGE}" for i in range(repeats))


_SPEED_QUESTION = {
    "priority": {
        "type": "choice",
        "instructions": "How urgently does this need attention?",
        "criteria": {
            "low": "Can wait for the next routine review.",
            "normal": "Should be handled in the ordinary course of the day.",
            "high": "Needs attention now.",
        },
    },
}

_SPEED_MANY = {
    **_SPEED_QUESTION,
    "needs_supervisor": {
        "type": "noul",
        "instructions": "Does a supervisor need to be involved?",
    },
    "customer_impact": {
        "type": "noul",
        "instructions": "Are customers affected?",
    },
    "severity": {
        "type": "score",
        "instructions": "How severe is the situation overall?",
        "criteria": ["none", "minor", "moderate", "major", "critical"],
    },
    "workload": {
        "type": "score",
        "instructions": "How much work does resolving this involve?",
        "criteria": ["trivial", "small", "medium", "large"],
    },
    "owner": {
        "type": "choice",
        "instructions": "Which team should own this?",
        "criteria": {
            "operations": "Day-to-day running of the depot.",
            "maintenance": "Vehicles and equipment.",
            "support": "Customer contact and complaints.",
            "planning": "Rosters and routes.",
        },
    },
    "same_day": {
        "type": "noul",
        "instructions": "Must this be resolved today?",
    },
    "confidence_in_log": {
        "type": "score",
        "instructions": "How complete does the record look?",
        "criteria": ["sparse", "partial", "complete"],
    },
}

_MEDIUM_STATE = _state_of(6)

SPEED_CASES = {
    "short": {
        "state": "A customer reports that a parcel marked delivered never arrived, "
                 "and the driver has already finished for the day.",
        "questions": _SPEED_QUESTION,
        "note": "One short state, one question; warm latency with minimal input.",
    },
    "medium": {
        "state": _MEDIUM_STATE,
        "questions": _SPEED_QUESTION,
        "note": "Roughly 500 tokens of state (approximate; tokenizers vary), one question.",
    },
    "long": {
        "state": _state_of(24),
        "questions": _SPEED_QUESTION,
        "note": "Roughly 2k tokens of state (approximate; tokenizers vary), one question; "
                "shows how latency scales with state size.",
    },
    "many": {
        "state": _MEDIUM_STATE,
        "questions": _SPEED_MANY,
        "note": "The medium state with eight questions in one call; shows what extra "
                "questions cost once the state is already paid for.",
    },
}


# --- measurement -----------------------------------------------------------


def bench_speed(kind: str, model: str, args) -> dict:
    cases = [c.strip() for c in args.speed_cases.split(",") if c.strip()]
    runs: list[dict] = []
    if not args.no_warmup:
        print("    warmup ...", file=sys.stderr, flush=True)
        warm = SPEED_CASES["short"]
        try:
            execute_call(kind, prepare_call(kind, model, warm["state"],
                                            warm["questions"], args), args.timeout)
        except RuntimeError as exc:
            print(f"    warmup failed: {exc}", file=sys.stderr)

    for case in cases:
        spec = SPEED_CASES[case]
        for rep in range(args.repeats):
            # A unique tag per request defeats prefix caching; without it,
            # repeats of the same state can report absurd latencies.
            state = f"(request {case}-{rep}-{secrets.token_hex(4)})\n{spec['state']}"
            prepared = prepare_call(kind, model, state, spec["questions"], args)
            result = execute_call(kind, prepared, args.timeout)
            runs.append({
                "case": case, "rep": rep, "questions": len(spec["questions"]),
                "latency_ms": result["latency_ms"],
                "input_tokens": result["input_tokens"],
                "output_tokens": result["output_tokens"],
            })
            print(f"    {case:6s} #{rep + 1}: {result['latency_ms']:8.0f} ms | "
                  f"{len(spec['questions'])} question(s)", file=sys.stderr, flush=True)

    by_case = {}
    for case in cases:
        case_runs = [r for r in runs if r["case"] == case]
        latencies = [r["latency_ms"] for r in case_runs]
        med = median(latencies)
        by_case[case] = {
            "questions": len(SPEED_CASES[case]["questions"]),
            "median_ms": med,
            "min_ms": min(latencies) if latencies else None,
            "max_ms": max(latencies) if latencies else None,
            "cv_pct": cv(latencies),
            "calls_per_s": (1000.0 / med) if med else None,
            "questions_per_s": (1000.0 * len(SPEED_CASES[case]["questions"]) / med)
                               if med else None,
            "input_tokens": median([r["input_tokens"] for r in case_runs]),
            "output_tokens": median([r["output_tokens"] for r in case_runs]),
        }
    return {"repeats": args.repeats, "cases": cases, "runs": runs,
            "by_case": by_case, "latency_ms": median([r["latency_ms"] for r in runs])}


def bench_quality(kind: str, model: str, args, suite_tasks, model_dir: Path) -> dict:
    records: list[dict] = []
    cases: list[dict] = []
    for task in suite_tasks:
        print(f"    {task['id']:<24s} ...", end="", file=sys.stderr, flush=True)
        prepared = prepare_call(kind, model, task["state"],
                                clean_questions(task["questions"]), args)
        result, error = None, None
        try:
            result = execute_call(kind, prepared, args.timeout)
            case_records, info = grade_response(kind, task, result["response"], args)
        except Exception as exc:  # noqa: BLE001 - one case must not kill the suite
            error = redact_text(exc)
            case_records = error_records(task)
            info = {"needed_extraction": False, "unparseable": False,
                    "extra_questions": 0, "finish_reason": None}
        write_raw(model_dir / f"{task['id']}.json", prepared, result, error)
        cases.append({
            "id": task["id"], "category": task["category"],
            "questions": len(task["questions"]),
            "latency_ms": result["latency_ms"] if result else None,
            "input_tokens": result["input_tokens"] if result else None,
            "output_tokens": result["output_tokens"] if result else None,
            "error": error, **info,
        })
        records += case_records
        got = sum(1 for r in case_records if r["correct"])
        flags = "".join([
            " [error]" if error else "",
            " [extracted]" if info["needed_extraction"] else "",
            " [unparseable]" if info["unparseable"] else "",
        ])
        print(f" {got}/{len(case_records)}{flags}"
              + (f"  {error}" if error else ""), file=sys.stderr, flush=True)
    return {"records": records, "cases": cases,
            "metrics": compute_metrics(records, cases)}


# --- consistency -----------------------------------------------------------

def _reversed_choice_order(questions: dict) -> dict:
    """Choice criteria order reversed. Score order is meaning, so score
    criteria are left exactly as they are."""
    out = {}
    for name, q in questions.items():
        q = dict(q)
        if q["type"] == "choice":
            q["criteria"] = dict(reversed(list(q["criteria"].items())))
        out[name] = q
    return out


def _compare(baseline: list[dict], other: list[dict]) -> tuple[int, list[str], float | None]:
    by_name = {r["name"]: r for r in other}
    flips, deltas = [], []
    for rec in baseline:
        new = by_name.get(rec["name"])
        if new is None:
            continue
        if new["predicted"] != rec["predicted"]:
            flips.append(rec["name"])
        if rec["probabilities"] and new["probabilities"]:
            labels = set(rec["probabilities"]) | set(new["probabilities"])
            deltas.append(max(abs(rec["probabilities"].get(k, 0.0)
                                  - new["probabilities"].get(k, 0.0)) for k in labels))
    return len(flips), flips, (max(deltas) if deltas else None)


def bench_consistency(kind: str, model: str, args, quality: dict | None,
                      model_dir: Path) -> dict:
    """Per probe task: two repeats of the original, one call with choice
    criteria order reversed, one with an irrelevant sentence appended.

    Baseline is the quality run of that case when it is present and did
    not error; otherwise the first repeat that succeeded (so that repeat
    shows zero flips by definition, and the report says which baseline
    was used). Errors here are recorded, never fatal.
    """
    by_id = {t["id"]: t for t in taskmod.TASKS}
    entries, notes, calls = [], [], 0
    for probe_id in taskmod.PROBE_IDS:
        task = by_id.get(probe_id)
        if task is None:
            notes.append(f"probe task {probe_id!r} is not in tasks.py; skipped")
            continue
        questions = clean_questions(task["questions"])
        variants = [("repeat-1", task["state"], questions),
                    ("repeat-2", task["state"], questions),
                    ("reversed-choice-order", task["state"],
                     _reversed_choice_order(questions))]
        if isinstance(task["state"], str):
            variants.append(("irrelevant-sentence",
                             task["state"].rstrip() + " " + IRRELEVANT_SENTENCE,
                             questions))
        else:
            notes.append(f"{probe_id}: state is not a string; "
                         "irrelevant-sentence variant skipped")

        done = []
        for variant, state, variant_questions in variants:
            calls += 1
            prepared = prepare_call(kind, model, state, variant_questions, args)
            result, error, records = None, None, None
            try:
                result = execute_call(kind, prepared, args.timeout)
                records, _ = grade_response(kind, task, result["response"], args)
            except Exception as exc:  # noqa: BLE001 - a probe must not kill the model
                error = redact_text(exc)
            write_raw(model_dir / f"consistency-{probe_id}-{variant}.json",
                      prepared, result, error)
            done.append({"case": probe_id, "variant": variant, "error": error,
                         "latency_ms": result["latency_ms"] if result else None,
                         "records": records})
            print(f"    consistency {probe_id} {variant}: "
                  + (f"error: {error}" if error else "ok"),
                  file=sys.stderr, flush=True)

        baseline, source = None, None
        if quality:
            case = next((c for c in quality["cases"] if c["id"] == probe_id), None)
            if case is not None and not case["error"]:
                baseline = [r for r in quality["records"] if r["case"] == probe_id]
                source = "quality run"
        if baseline is None:
            first = next((d for d in done if d["records"] is not None), None)
            if first is not None:
                baseline, source = first["records"], f"first successful repeat ({first['variant']})"
        for entry in done:
            entry["baseline"] = source
            if entry["records"] is None or baseline is None:
                entry.update({"flips": None, "flipped": [], "max_probability_delta": None})
            else:
                flips, flipped, delta = _compare(baseline, entry["records"])
                entry.update({"flips": flips, "flipped": flipped,
                              "max_probability_delta": delta})
            entries.append(entry)
    return {"calls": calls, "entries": entries, "notes": notes}


# --- metrics ---------------------------------------------------------------

def probability_metrics(records: list[dict], tasks_by_id: dict) -> dict:
    """Brier, log loss and ECE over valid-answer, valid-probability questions.

    Brier is the multiclass mean of sum((p - y)^2) over every option
    (noul counts as two options, yes and no), so 0 is perfect and the
    worst possible is 2. Log loss is -log(max(p_correct, 1e-12)). ECE
    uses five equal bins over confidence, the last bin inclusive.
    """
    eligible = [r for r in records
                if r["failure"] is None and r["probabilities"] is not None]
    out = {"coverage_n": len(eligible), "coverage_total": len(records),
           "brier": None, "log_loss": None, "ece": None, "ece_bins": [],
           "mean_confidence_correct": None, "mean_confidence_wrong": None}
    if not eligible:
        return out
    briers, losses = [], []
    for rec in eligible:
        q = tasks_by_id[rec["case"]]["questions"][rec["name"]]
        truth = correct_option(q)
        briers.append(sum((p - (1.0 if label == truth else 0.0)) ** 2
                          for label, p in rec["probabilities"].items()))
        losses.append(-math.log(max(rec["probabilities"].get(truth, 0.0), 1e-12)))
    out["brier"] = statistics.mean(briers)
    out["log_loss"] = statistics.mean(losses)

    bins = []
    for i in range(5):
        lo, hi = i / 5, (i + 1) / 5
        members = [r for r in eligible if r["confidence"] is not None
                   and (lo <= r["confidence"] < hi
                        or (i == 4 and r["confidence"] == 1.0))]
        bins.append({
            "lo": lo, "hi": hi, "n": len(members),
            "mean_confidence": (statistics.mean([r["confidence"] for r in members])
                                if members else None),
            "accuracy": (statistics.mean([1.0 if r["correct"] else 0.0 for r in members])
                         if members else None),
        })
    out["ece_bins"] = bins
    out["ece"] = sum(b["n"] / len(eligible) * abs(b["accuracy"] - b["mean_confidence"])
                     for b in bins if b["n"])
    for key, wanted in (("mean_confidence_correct", True), ("mean_confidence_wrong", False)):
        values = [r["confidence"] for r in eligible
                  if r["correct"] is wanted and r["confidence"] is not None]
        out[key] = statistics.mean(values) if values else None
    return out


def _breakdown(records: list[dict], key: str) -> dict:
    out: dict[str, dict] = {}
    for rec in records:
        cell = out.setdefault(rec[key], {"correct": 0, "total": 0})
        cell["total"] += 1
        cell["correct"] += 1 if rec["correct"] else 0
    for cell in out.values():
        cell["accuracy"] = cell["correct"] / cell["total"] if cell["total"] else None
    return out


def compute_metrics(records: list[dict], cases: list[dict]) -> dict:
    tasks_by_id = {t["id"]: t for t in taskmod.TASKS}
    # Self-test records may name synthetic cases; callers there pass their
    # own task map to probability_metrics directly.
    known = [r for r in records if r["case"] in tasks_by_id]
    cases_correct = sum(
        1 for case in cases
        if (rs := [r for r in records if r["case"] == case["id"]])
        and all(r["correct"] for r in rs))

    score_recs = [r for r in known if r["type"] == "score"]
    predicted_errors, expected_errors = [], []
    for rec in score_recs:
        levels = options(tasks_by_id[rec["case"]]["questions"][rec["name"]])
        if rec["predicted"] in levels:
            predicted_errors.append(
                abs(levels.index(rec["predicted"]) - levels.index(rec["expected"])))
        if rec["failure"] is None and rec["expected_score"] is not None:
            expected_errors.append(
                abs(rec["expected_score"] - levels.index(rec["expected"])))

    def token_total(field: str) -> tuple[int | None, int]:
        known_values = [c[field] for c in cases if c[field] is not None]
        # Missing usage for any call makes the total unknown, not partial.
        total = sum(known_values) if cases and len(known_values) == len(cases) else None
        return total, len(known_values)

    input_total, input_known = token_total("input_tokens")
    output_total, output_known = token_total("output_tokens")
    return {
        "questions": len(records),
        "correct": sum(1 for r in records if r["correct"]),
        "accuracy": (statistics.mean([1.0 if r["correct"] else 0.0 for r in records])
                     if records else None),
        "cases": len(cases),
        "cases_correct": cases_correct,
        "case_accuracy": cases_correct / len(cases) if cases else None,
        "by_category": _breakdown(records, "category"),
        "by_type": _breakdown(records, "type"),
        "failures": {kind: sum(1 for r in records if r["failure"] == kind)
                     for kind in FAILURE_KINDS},
        "invalid": sum(1 for r in records if r["failure"] is not None),
        "probability_invalid": sum(1 for r in records if r["probability_invalid"]),
        "extracted_cases": sum(1 for c in cases if c.get("needed_extraction")),
        "unparseable_cases": sum(1 for c in cases if c.get("unparseable")),
        "extra_questions": sum(c.get("extra_questions", 0) for c in cases),
        "error_cases": sum(1 for c in cases if c.get("error")),
        "probability": probability_metrics(known, tasks_by_id),
        "score_mae_predicted_index": (statistics.mean(predicted_errors)
                                      if predicted_errors else None),
        "score_mae_predicted_n": len(predicted_errors),
        "score_mae_expected": (statistics.mean(expected_errors)
                               if expected_errors else None),
        "score_mae_expected_n": len(expected_errors),
        "median_latency_ms": median([c["latency_ms"] for c in cases if not c.get("error")]),
        "input_tokens": input_total, "input_tokens_known_calls": input_known,
        "output_tokens": output_total, "output_tokens_known_calls": output_known,
    }


# --- reporting -------------------------------------------------------------


def pct(value, digits=0):
    return "-" if value is None else f"{100 * value:.{digits}f}%"


def show(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def metrics_of(result: dict) -> dict:
    return (result.get("quality") or {}).get("metrics") or {}


def composite_latency(result: dict) -> float | None:
    """Median speed latency when speed ran, else the quality median."""
    if result.get("speed"):
        return result["speed"].get("latency_ms")
    return metrics_of(result).get("median_latency_ms")


def composite(results, args):
    """Score only a comparison: at least two eligible models.

    Eligible means successful with the metric(s) this mode scores --
    accuracy for --quality-only, latency for --speed-only, both otherwise.
    Errored models keep 0; a lone or metric-missing model gets null and a
    note, because a score normalised to itself says nothing.
    """
    eligible = []
    for r in results:
        r["latency_ms"] = None if r.get("error") else composite_latency(r)
        missing = []
        if not args.speed_only and metrics_of(r).get("accuracy") is None:
            missing.append("quality")
        if not args.quality_only and not r["latency_ms"]:
            missing.append("speed")
        r["composite_eligible"] = not r.get("error") and not missing
        r["composite_note"] = (f"missing {' and '.join(missing)} metric"
                               if missing and not r.get("error") else None)
        if r["composite_eligible"]:
            eligible.append(r)
    fastest = min((r["latency_ms"] for r in eligible if r["latency_ms"]),
                  default=None)
    for r in results:
        if r.get("error"):
            r.update({"composite": 0.0, "speed_norm": 0.0})
            continue
        if not r["composite_eligible"] or len(eligible) < 2:
            if r["composite_eligible"]:
                r["composite_note"] = "needs at least two eligible models"
            r.update({"composite": None, "speed_norm": None})
            continue
        latency = r["latency_ms"]
        speed_norm = (fastest / latency) if fastest and latency else 0.0
        accuracy = metrics_of(r).get("accuracy")
        if args.speed_only:
            score = speed_norm
        elif args.quality_only:
            score = accuracy
        else:
            score = args.w_quality * accuracy + args.w_speed * speed_norm
        r.update({"composite": score, "speed_norm": speed_norm})
    return fastest


def mark_pareto(results) -> None:
    """Pareto on accuracy (higher better) against composite latency
    (lower better), among eligible models with a latency. Speed-only runs
    have no accuracy, so the fastest model is the frontier. Null below two,
    like the composite: a lone model is trivially non-dominated, which
    would dress up no comparison as a win. Ties dominate nobody."""
    eligible = [r for r in results
                if r.get("composite_eligible") and r.get("latency_ms")]
    for r in results:
        if r.get("error"):
            r["pareto"] = False
            continue
        if r not in eligible or len(eligible) < 2:
            r["pareto"] = None
            continue
        r["pareto"] = True
        accuracy = metrics_of(r).get("accuracy") or 0.0
        for other in eligible:
            if other is r:
                continue
            other_accuracy = metrics_of(other).get("accuracy") or 0.0
            if other_accuracy >= accuracy and other["latency_ms"] <= r["latency_ms"] \
                    and (other_accuracy > accuracy
                         or other["latency_ms"] < r["latency_ms"]):
                r["pareto"] = False
                break


def probability_source(result: dict, args) -> str:
    if result["type"] == "decision":
        return "model"
    return "self-reported" if args.llm_confidence else "n/a"


def probability_cell(result: dict, args, value, digits=3) -> str:
    if value is None:
        return "n/a"
    text = f"{value:.{digits}f}"
    if result["type"] == "llm" and args.llm_confidence:
        text += " (self-reported)"
    return text


def token_cell(metrics: dict, field: str, args) -> str:
    if args.speed_only:
        return "-"
    value = metrics.get(field)
    return "?" if value is None else str(value)


def summary_rows(results, args):
    rows = []
    for r in _sorted(results):
        if r.get("error"):
            rows.append([r["model"], r["type"], "ERROR"] + ["-"] * 9)
            continue
        m = metrics_of(r)
        prob = m.get("probability") or {}
        ms = m.get("median_latency_ms") if r.get("quality") else r.get("latency_ms")
        rows.append([
            r["model"], r["type"],
            "n/a" if args.speed_only else pct(m.get("accuracy")),
            "-" if args.speed_only else f"{m.get('cases_correct', 0)}/{m.get('cases', 0)}",
            probability_cell(r, args, prob.get("brier")),
            probability_cell(r, args, prob.get("ece")),
            fmt(ms, 0),
            token_cell(m, "input_tokens", args),
            token_cell(m, "output_tokens", args),
            "-" if args.speed_only else str(m.get("invalid", 0)),
            "n/a" if r.get("composite") is None else fmt(100 * r["composite"], 1),
            "n/a" if r.get("pareto") is None else ("yes" if r["pareto"] else ""),
        ])
    return rows


SUMMARY_HEADERS = ["model", "type", "accuracy", "cases", "brier", "ece", "ms/call",
                   "in tok", "out tok", "invalid", "score", "pareto"]


def _sorted(results):
    return sorted(results, key=lambda r: (bool(r.get("error")),
                                          r.get("composite") is None,
                                          -(r.get("composite") or 0.0)))


def _cell_breakdown(cell: dict | None) -> str:
    return f"{cell['correct']}/{cell['total']} ({pct(cell['accuracy'])})" if cell else "-"


def build_report(results, args, version, host, suite_tasks, warnings) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    questions = sum(len(t["questions"]) for t in suite_tasks)
    succeeded = [r for r in results if not r.get("error")]
    filters = []
    if args.category:
        filters.append("categories=" + ",".join(args.category))
    if args.task:
        filters.append("tasks=" + ",".join(args.task))
    lines = [
        "# decision-bench report",
        "",
        f"- run: {stamp}",
        f"- host: {host}",
        f"- endpoint: {redact_url(CLIENT.base_url)} (server version {version}; "
        f"api key {'set' if os.environ.get('OLLAMA_API_KEY') else 'unset'})",
        f"- tasks: {len(suite_tasks)} cases, {questions} questions, "
        f"suite version {taskmod.SUITE_VERSION} "
        f"({'full' if filters else args.suite}{' filtered' if filters else ''}), "
        f"speed cases: {args.speed_cases}, repeats: {args.repeats}",
        f"- models: " + ", ".join(f"{r['model']} ({r['type']})" for r in results),
        f"- flags: llm-confidence={'on' if args.llm_confidence else 'off'}, "
        f"llm-max-tokens={args.llm_max_tokens}, "
        f"consistency={'off' if args.no_consistency or args.speed_only else 'on'}, "
        f"warmup={'off' if args.no_warmup else 'on'}, timeout={args.timeout:g}s, "
        f"speed-only={args.speed_only}, quality-only={args.quality_only}"
        + (f"; {'; '.join(filters)}" if filters else ""),
        f"- composite weights: quality {args.w_quality:g}, speed {args.w_speed:g}",
        "",
        "## Summary",
        "",
        md_table(SUMMARY_HEADERS, summary_rows(results, args),
                 ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:",
                  "---:", "---:", ":-:"]),
        "",
        "## Definitions and caveats",
        "",
        "`accuracy` is per question; `cases` counts cases where every question was "
        "correct. `ms/call` is the median quality call (the speed median in a "
        "speed-only run); `in tok` / `out tok` are quality totals, `?` when usage "
        "was missing for any call rather than a partial sum dressed up as a total. "
        "`invalid` counts questions with a failure kind (unparseable, missing, "
        "invalid label, wrong type, error), all scored wrong. "
        "`score` is accuracy alone with --quality-only (latency is reported, "
        "not blended in), speed alone with --speed-only, otherwise accuracy "
        "and speed normalised to the fastest model in this run (fastest median "
        "speed latency divided by this model's), at the weights above. "
        "Both `score` and `pareto` need at least two eligible models "
        "(successful, with the metrics this mode scores); otherwise they "
        "are n/a and `composite_note` says why. "
        "`pareto` marks models no other model "
        "beats on both accuracy and latency (the speed median when speed ran, "
        "else the quality median).",
        "",
        "Brier is the multiclass mean of sum((p - y)^2) over every option (noul "
        "counts as two options, yes and no), so 0 is perfect and 2 is the worst "
        "possible. Log loss is -log(max(p_correct, 1e-12)). ECE is five equal bins "
        "over confidence, the probability put on the prediction actually made; with "
        "this few questions ECE is noisy and a single question can move a bin, so "
        "read it as a rough calibration hint, not a ranking. Probability metrics "
        "cover only questions with a valid answer and valid probabilities; coverage "
        "is reported with them.",
        "",
        "No cold load, decode rate, time to first token or VRAM: none is honestly "
        "measurable for the systemone endpoint or a cloud model. Latency for a "
        "cloud model is network-bound and includes the round trip, so compare cloud "
        "and local latencies with that in mind. Decision models and LLMs shared the "
        "one endpoint in this run.",
        "",
    ]
    if args.llm_confidence:
        lines += ["LLM probabilities in this report are self-reported: numbers the "
                  "LLM typed into its JSON, not a measured distribution. They are "
                  "labelled self-reported wherever they appear.", ""]

    model_rows = []
    for r in _sorted(results):
        meta = r.get("meta") or {}
        digest = meta.get("digest") or "?"
        if len(digest) > 23:
            digest = digest[:23] + "…"
        model_rows.append([r["model"], r["type"], digest,
                           meta.get("parameter_size") or "?",
                           meta.get("quantization") or "?",
                           meta.get("max_ctx") or "?"])
    lines += ["## Models", "",
              md_table(["model", "type", "digest", "params", "quant", "max ctx"],
                       model_rows, ["---", "---", "---", "---", "---", "---:"]), "",
              "Digest and metadata are best effort (/api/tags, /api/show); `?` means "
              "the endpoint did not offer them, which is normal on cloud.", ""]

    if args.speed_only:
        for heading in ("Quality by category", "Quality by type and probability quality",
                        "Format failures", "Head to head"):
            lines += [f"## {heading}", "", "Not run (--speed-only).", ""]
    else:
        cats = sorted({c for r in succeeded for c in metrics_of(r).get("by_category", {})})
        rows = [[r["model"], r["type"], pct(metrics_of(r).get("accuracy"))]
                + [_cell_breakdown(metrics_of(r).get("by_category", {}).get(c))
                   for c in cats] for r in _sorted(succeeded)]
        lines += ["## Quality by category", "",
                  md_table(["model", "type", "total"] + cats, rows,
                           ["---", "---", "---:"] + ["---:"] * len(cats)), ""]

        type_rows, prob_rows = [], []
        for r in _sorted(succeeded):
            m, prob = metrics_of(r), metrics_of(r).get("probability") or {}
            type_rows.append(
                [r["model"], r["type"]]
                + [_cell_breakdown(m.get("by_type", {}).get(t))
                   for t in ("choice", "noul", "score")]
                + [fmt(m.get("score_mae_predicted_index"), 2),
                   probability_cell(r, args, m.get("score_mae_expected"), 2)])
            prob_rows.append([
                r["model"], r["type"], probability_source(r, args),
                f"{prob.get('coverage_n', 0)}/{prob.get('coverage_total', 0)}",
                probability_cell(r, args, prob.get("brier")),
                probability_cell(r, args, prob.get("log_loss")),
                probability_cell(r, args, prob.get("ece")),
                probability_cell(r, args, prob.get("mean_confidence_correct")),
                probability_cell(r, args, prob.get("mean_confidence_wrong")),
            ])
        lines += [
            "## Quality by type and probability quality", "",
            md_table(["model", "type", "choice", "noul", "score (exact level)",
                      "score MAE (predicted index)", "score MAE (expected score)"],
                     type_rows, ["---", "---"] + ["---:"] * 5), "",
            "Score MAE is in levels. The expected-score column needs a distribution, "
            "so an LLM has one only with --llm-confidence (self-reported).", "",
            md_table(["model", "type", "probabilities", "coverage", "brier", "log loss",
                      "ece", "confidence when correct", "confidence when wrong"],
                     prob_rows, ["---", "---", "---"] + ["---:"] * 6), "",
            "ECE bins are in results.json.", "",
        ]

        failure_rows = []
        for r in _sorted(succeeded):
            m = metrics_of(r)
            failure_rows.append(
                [r["model"], r["type"]]
                + [m.get("failures", {}).get(kind, 0) for kind in FAILURE_KINDS]
                + [m.get("probability_invalid", 0), m.get("extracted_cases", 0),
                   m.get("extra_questions", 0)])
        lines += [
            "## Format failures", "",
            md_table(["model", "type"] + list(FAILURE_KINDS)
                     + ["invalid probabilities", "extracted cases", "extra questions"],
                     failure_rows, ["---", "---"] + ["---:"] * 8), "",
            "Per question, except extracted cases (JSON recovered from fences or "
            "prose, per case) and extra questions (names nobody asked, ignored but "
            "counted). Invalid probabilities exclude a question from probability "
            "metrics; its answer is still graded.", "",
        ]

        lines += ["## Head to head", ""]
        baseline = next((r for r in succeeded if r["type"] == "decision"),
                        succeeded[0] if succeeded else None)
        others = [r for r in succeeded if r is not baseline]
        if baseline is None or not others:
            lines += ["Needs at least two models that succeeded.", ""]
        else:
            base = metrics_of(baseline)
            rows = []
            for r in others:
                m = metrics_of(r)
                delta = (f"{100 * (m['accuracy'] - base['accuracy']):+.1f} pp"
                         if m.get("accuracy") is not None
                         and base.get("accuracy") is not None else "-")
                ratio = (m["median_latency_ms"] / base["median_latency_ms"]
                         if m.get("median_latency_ms") and base.get("median_latency_ms")
                         else None)
                if ratio is None:
                    latency = "-"
                elif abs(ratio - 1.0) < 0.005:
                    latency = "same median latency"
                else:
                    latency = (f"{ratio:.2f}x the baseline median "
                               f"({'slower' if ratio > 1 else 'faster'})")

                def token_delta(field, m=m):
                    if m.get(field) is None or base.get(field) is None:
                        return "?"
                    return f"{m[field] - base[field]:+d}"

                rows.append([r["model"], r["type"], delta, latency,
                             token_delta("input_tokens"), token_delta("output_tokens")])
            lines += [
                f"Baseline: {baseline['model']} ({baseline['type']}), the first "
                f"{'decision model' if baseline['type'] == 'decision' else 'model'} "
                "that succeeded. Accuracy delta is in percentage points; latency is "
                "the median quality call; token deltas are quality totals, `?` when "
                "either total is unknown.", "",
                md_table(["model", "type", "accuracy delta", "median latency",
                          "in tok delta", "out tok delta"],
                         rows, ["---", "---", "---:", "---", "---:", "---:"]), "",
            ]

    lines += ["## Speed detail", ""]
    if args.quality_only:
        lines += ["Not run (--quality-only); latency above is the quality median.", ""]
    else:
        cases = [c.strip() for c in args.speed_cases.split(",") if c.strip()]
        rows = []
        for r in _sorted(succeeded):
            by_case = (r.get("speed") or {}).get("by_case", {})
            row = [r["model"], r["type"]]
            for case in cases:
                c = by_case.get(case, {})
                row.append("-" if c.get("median_ms") is None else
                           f"{c['median_ms']:.0f} ms (CV {fmt(c.get('cv_pct'))}%)")
            rows.append(row)
        lines += [md_table(["model", "type"] + cases, rows,
                           ["---", "---"] + ["---:"] * len(cases)), ""]
        lines += [f"- {case}: {SPEED_CASES[case]['note']}" for case in cases]
        lines += ["", "Median of warm repeats after a discarded warmup, a unique tag "
                      "per request so prefix caching cannot flatter a repeat. Min, "
                      "max, calls/s, questions/s and median usage per case are in "
                      "results.json.", ""]

    lines += ["## Consistency", ""]
    probes = [r for r in succeeded if r.get("consistency")]
    if not probes:
        lines += ["Not run." if args.no_consistency or args.speed_only
                  else "No probe results.", ""]
    else:
        extra = sum(r["consistency"]["calls"] for r in probes)
        rows = []
        for r in probes:
            for e in r["consistency"]["entries"]:
                rows.append([r["model"], r["type"], e["case"], e["variant"],
                             e.get("baseline") or "-",
                             "-" if e["flips"] is None else e["flips"],
                             ", ".join(e["flipped"]) or "-",
                             probability_cell(r, args, e["max_probability_delta"]),
                             e["error"] or ""])
        lines += [
            f"{extra} extra calls in total: per probe task ({', '.join(taskmod.PROBE_IDS)}), "
            "two repeats of the original, one with choice criteria order reversed "
            "(score order is meaning and is never reversed), one with an irrelevant "
            "sentence appended to the state. Baseline is the quality run of that case "
            "when present and not errored, else the first successful repeat, which "
            "then shows zero flips by definition. A flip is a changed prediction, "
            "including a prediction lost to a format failure.", "",
            md_table(["model", "type", "case", "variant", "baseline", "flips",
                      "flipped questions", "max probability delta", "error"],
                     rows, ["---"] * 5 + ["---:", "---", "---:", "---"]), "",
        ]
        lines += [f"- {note}" for r in probes for note in r["consistency"]["notes"]]
        if any(r["consistency"]["notes"] for r in probes):
            lines.append("")

    lines += ["## Disagreements", ""]
    if args.speed_only or len(succeeded) < 2:
        lines += ["Needs a quality run with at least two models that succeeded.", ""]
    else:
        rows = []
        for task in suite_tasks:
            for name, q in task["questions"].items():
                cells, predictions = [], []
                for r in succeeded:
                    rec = next((x for x in r["quality"]["records"]
                                if x["case"] == task["id"] and x["name"] == name), None)
                    predictions.append(rec["predicted"] if rec else None)
                    cells.append(show(rec["predicted"]) if rec and not rec["failure"]
                                 else f"(invalid: {rec['failure']})" if rec else "-")
                if len({json.dumps(p) for p in predictions}) > 1:
                    rows.append([task["id"], name, show(q["answer"])] + cells)
        if rows:
            lines += [md_table(["case", "question", "expected"]
                               + [f"{r['model']} ({r['type']})" for r in succeeded],
                               rows), ""]
        else:
            lines += ["None: every model predicted the same thing everywhere.", ""]

    lines += ["## Failed questions", ""]
    failed = [[r["model"], r["type"], rec["case"], rec["name"], rec["type"],
               show(rec["expected"]), show(rec["predicted"]), rec["failure"] or ""]
              for r in succeeded
              for rec in (r.get("quality") or {}).get("records", [])
              if not rec["correct"]]
    if failed:
        lines += [md_table(["model", "type", "case", "question", "question type",
                            "expected", "predicted", "failure"], failed), ""]
    else:
        lines += ["Not run (--speed-only)." if args.speed_only else "None.", ""]

    lines += ["## Failed models and warnings", ""]
    failed_models = [[r["model"], r["type"], r["error"]] for r in results if r.get("error")]
    if failed_models:
        lines += [md_table(["model", "type", "error"], failed_models), ""]
    if warnings:
        lines += [f"- {w}" for w in warnings] + [""]
    if not failed_models and not warnings:
        lines += ["None.", ""]

    lines += ["## Reproduce", "", "```",
              " ".join([str(Path(__file__).name)] + args.argv), "```", "",
              "Exact requests and responses: `responses/` in this directory. "
              "The API key, if any, came from OLLAMA_API_KEY and is in none of "
              "these files.", ""]
    return "\n".join(lines)


def write_outputs(out_dir: Path, results, args, version, host, suite_tasks, warnings):
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "results.json"
    md_path = out_dir / "report.md"
    csv_path = out_dir / "report.csv"
    payload = {
        "run": {
            "utc": datetime.now(timezone.utc).isoformat(),
            "host": host,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "server_version": version,
            "endpoint": redact_url(CLIENT.base_url),
            "api_key": "set" if os.environ.get("OLLAMA_API_KEY") else "unset",
            "ollama_env": common.ollama_env(),
            "argv": args.argv,
            "models": [{"model": r["model"], "type": r["type"]} for r in results],
            "suite": args.suite,
            "suite_version": taskmod.SUITE_VERSION,
            "categories": args.category,
            "tasks": args.task,
            "task_ids": [t["id"] for t in suite_tasks],
            "questions": sum(len(t["questions"]) for t in suite_tasks),
            "speed_cases": args.speed_cases,
            "repeats": args.repeats,
            "timeout": args.timeout,
            "no_warmup": args.no_warmup,
            "speed_only": args.speed_only,
            "quality_only": args.quality_only,
            "llm_confidence": args.llm_confidence,
            "llm_max_tokens": args.llm_max_tokens,
            "consistency": not (args.no_consistency or args.speed_only),
            "weights": {"quality": args.w_quality, "speed": args.w_speed},
            "warnings": warnings,
        },
        "results": results,
    }
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    md_path.write_text(build_report(results, args, version, host, suite_tasks, warnings),
                       encoding="utf-8")

    fields = ["model", "type", "accuracy", "case_accuracy", "cases_correct", "cases",
              "questions", "brier", "log_loss", "ece", "probabilities",
              "probability_coverage_n", "probability_coverage_total",
              "score_mae_predicted_index", "score_mae_expected", "median_quality_ms",
              "median_speed_ms", "input_tokens", "output_tokens", "invalid",
              "probability_invalid", "composite", "pareto", "params", "quant",
              "suite", "suite_version", "digest", "composite_note", "error"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(fields)
        for r in _sorted(results):
            if r.get("error"):
                writer.writerow([r["model"], r["type"]] + [""] * (len(fields) - 3)
                                + [r["error"]])
                continue
            m, meta = metrics_of(r), r.get("meta") or {}
            prob = m.get("probability") or {}

            def num(value, digits=4):
                return "" if value is None else f"{value:.{digits}f}"

            writer.writerow([
                r["model"], r["type"], num(m.get("accuracy")),
                num(m.get("case_accuracy")), m.get("cases_correct", ""),
                m.get("cases", ""), m.get("questions", ""), num(prob.get("brier")),
                num(prob.get("log_loss")), num(prob.get("ece")),
                probability_source(r, args), prob.get("coverage_n", ""),
                prob.get("coverage_total", ""), num(m.get("score_mae_predicted_index")),
                num(m.get("score_mae_expected")), num(m.get("median_latency_ms"), 1),
                num((r.get("speed") or {}).get("latency_ms"), 1),
                "" if m.get("input_tokens") is None else m["input_tokens"],
                "" if m.get("output_tokens") is None else m["output_tokens"],
                m.get("invalid", ""), m.get("probability_invalid", ""),
                num(r.get("composite")),
                "" if r.get("pareto") is None else ("yes" if r["pareto"] else "no"),
                meta.get("parameter_size") or "", meta.get("quantization") or "",
                args.suite, taskmod.SUITE_VERSION, meta.get("digest") or "",
                r.get("composite_note") or "", "",
            ])
    return json_path, md_path, csv_path


# --- per-model run ---------------------------------------------------------

def run_one(kind: str, model: str, args, suite_tasks, response_dir: Path) -> dict:
    result = {"model": model, "type": kind, "error": None}
    print(f"\n== {model} ({kind})", file=sys.stderr, flush=True)
    result["meta"] = model_details(model)
    model_dir = response_dir / f"{kind}-{re.sub(r'[^A-Za-z0-9._-]+', '_', model)}"
    model_dir.mkdir(parents=True, exist_ok=True)

    if not args.quality_only:
        try:
            result["speed"] = bench_speed(kind, model, args)
        except Exception as exc:  # noqa: BLE001 - an ERROR row, and the run goes on
            result["error"] = redact_text(f"speed failed: {exc}")
            print(f"    ! {result['error']}", file=sys.stderr)
            return result

    if not args.speed_only:
        try:
            result["quality"] = bench_quality(kind, model, args, suite_tasks, model_dir)
        except Exception as exc:  # noqa: BLE001
            result["error"] = redact_text(f"quality failed: {exc}")
            print(f"    ! {result['error']}", file=sys.stderr)
            return result
        cases = result["quality"]["cases"]
        if cases and all(c["error"] for c in cases):
            result["error"] = f"every quality call failed: {cases[0]['error']}"
            print(f"    ! {result['error']}", file=sys.stderr)
            return result
        if not args.no_consistency:
            try:
                result["consistency"] = bench_consistency(
                    kind, model, args, result["quality"], model_dir)
            except Exception as exc:  # noqa: BLE001 - a probe must not kill the model
                result["consistency"] = {"calls": 0, "entries": [],
                                         "notes": [redact_text(f"consistency failed: {exc}")]}
    return result


# --- self test -------------------------------------------------------------

def _perfect_decision(task: dict) -> dict:
    answers = {}
    for name, q in task["questions"].items():
        if q["type"] == "choice":
            answers[name] = {"type": "choice", "choice": q["answer"],
                             "probabilities": {label: 1.0 if label == q["answer"] else 0.0
                                               for label in q["criteria"]}}
        elif q["type"] == "noul":
            answers[name] = {"type": "noul", "noul": 1.0 if q["answer"] else 0.0}
        else:
            levels = list(q["criteria"])
            index = levels.index(q["answer"])
            answers[name] = {
                "type": "score", "score": float(index),
                "legend": {str(i): level for i, level in enumerate(levels)},
                "probabilities": {str(i): 1.0 if i == index else 0.0
                                  for i in range(len(levels))},
            }
    return {"answers": answers, "usage": {"input_tokens": 1, "output_tokens": 1}}


_SYNTHETIC = {
    "id": "synthetic", "category": "self-test", "quick": True, "note": "",
    "state": "The quokka ferry left the wharf twenty minutes late in heavy rain.",
    "questions": {
        "route": {"type": "choice", "instructions": "What carried the passengers?",
                  "criteria": {"ferry": "A boat.", "bus": "A road vehicle."},
                  "answer": "ferry"},
        "late": {"type": "noul", "instructions": "Was it late?", "answer": True},
        "weather": {"type": "score", "instructions": "How bad was the weather?",
                    "criteria": ["fine", "drizzle", "heavy rain"],
                    "answer": "heavy rain"},
    },
}


def self_test() -> int:
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    def approx(a, b, tol=1e-6) -> bool:
        return a is not None and abs(a - b) <= tol

    # Every real task: answers built from the key must score perfectly.
    for task in taskmod.TASKS:
        records, _ = grade_decision(task, _perfect_decision(task))
        prob = probability_metrics(records, {task["id"]: task})
        ok = all(r["correct"] for r in records) and approx(prob["brier"], 0.0) \
            and prob["coverage_n"] == len(records)
        check(f"perfect decision answers: {task['id']}", ok,
              f"records={[(r['name'], r['failure']) for r in records if not r['correct']]} "
              f"brier={prob['brier']}")
        clean = clean_questions(task["questions"])
        check(f"answers stripped: {task['id']}",
              all("answer" not in q for q in clean.values()))

    task = _SYNTHETIC
    records, _ = grade_decision(task, {"answers": {}})
    check("decision empty answers are missing",
          all(r["failure"] == "missing" and not r["correct"] for r in records))
    records, _ = grade_decision(task, {"answers": "ferry, obviously"})
    check("decision garbage answers are wrong_type",
          all(r["failure"] == "wrong_type" for r in records))
    records, _ = grade_decision(task, {})
    check("decision absent answers never crash", len(records) == 3)
    for label, probs in (("extra label", {"ferry": 0.5, "bus": 0.3, "tram": 0.2}),
                         ("negative", {"ferry": 1.2, "bus": -0.2}),
                         ("zero sum", {"ferry": 0, "bus": 0}),
                         ("non-numeric", {"ferry": "likely", "bus": 0.2}),
                         ("not an object", [0.8, 0.2])):
        records, _ = grade_decision(task, {"answers": {
            "route": {"type": "choice", "choice": "ferry", "probabilities": probs}}})
        rec = records[0]
        check(f"malformed probabilities rejected and counted: {label}",
              rec["probabilities"] is None and rec["probability_invalid"]
              and rec["correct"])
    check("probabilities normalised, missing labels filled with 0",
          normalise_probabilities({"ferry": 3}, ["ferry", "bus"])
          == {"ferry": 1.0, "bus": 0.0})
    records, _ = grade_decision(task, {"answers": {
        "route": {"type": "choice", "choice": "tram"},
        "late": {"type": "noul", "noul": 1.4},
        "weather": {"type": "score", "score": 9.0}}})
    check("decision invalid label / noul clip / score round-and-clip",
          records[0]["failure"] == "invalid_label"
          and records[1]["predicted"] is True
          and records[1]["probabilities"] == {"yes": 1.0, "no": 0.0}
          and records[2]["predicted"] == "heavy rain")
    records, _ = grade_decision(task, {"answers": {"weather": {
        "type": "score", "score": 0.2, "legend": {"0": "fine", "1": "drizzle",
                                                  "2": "heavy rain"},
        "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7}}}})
    check("score predicted by probability argmax, index keys mapped to levels",
          records[2]["predicted"] == "heavy rain"
          and approx(records[2]["probabilities"]["heavy rain"], 0.7))

    # Metric maths, checked by hand. Two questions, truth "ferry" both times:
    # p=(.8,.2) correct and p=(.25,.75) wrong. Brier (0.08 + 1.125)/2 = 0.6025.
    # Log loss (-log .8 - log .25)/2 = 0.80471896. Confidences .8 (top bin,
    # accuracy 1) and .75 (fourth bin, accuracy 0): ECE .5*.2 + .5*.75 = 0.475.
    hand = []
    for predicted, probs in (("ferry", {"ferry": 0.8, "bus": 0.2}),
                             ("bus", {"ferry": 0.25, "bus": 0.75})):
        rec = base_record(task, "route", task["questions"]["route"])
        rec.update({"predicted": predicted, "probabilities": probs})
        hand.append(finalise_record(rec, task["questions"]["route"]))
    prob = probability_metrics(hand, {task["id"]: task})
    check("brier hand-check", approx(prob["brier"], 0.6025), str(prob["brier"]))
    check("log loss hand-check", approx(prob["log_loss"], 0.80471896, 1e-6),
          str(prob["log_loss"]))
    check("ECE hand-check", approx(prob["ece"], 0.475), str(prob["ece"]))
    check("ECE bins and confidence split",
          [b["n"] for b in prob["ece_bins"]] == [0, 0, 0, 1, 1]
          and approx(prob["mean_confidence_correct"], 0.8)
          and approx(prob["mean_confidence_wrong"], 0.75))

    # LLM parsing and grading.
    good = {"route": "ferry", "late": True, "weather": "heavy rain"}
    records, info = grade_llm(task, json.dumps(good))
    check("LLM clean JSON", all(r["correct"] for r in records)
          and not info["needed_extraction"])
    for label, content in (
            ("fenced", "```json\n" + json.dumps(good) + "\n```"),
            ("prose", "Sure! Here you go: " + json.dumps(good) + " Hope that helps.")):
        records, info = grade_llm(task, content)
        check(f"LLM {label} JSON extracted and flagged",
              all(r["correct"] for r in records) and info["needed_extraction"])
    records, info = grade_llm(task, "The ferry was late, sadly.")
    check("LLM unparseable", info["unparseable"]
          and all(r["failure"] == "unparseable" for r in records))
    records, info = grade_llm(task, json.dumps(
        {"route": "tram", "late": "yes", "captain": "unknown"}))
    check("LLM invalid label / noul string / missing / extra counted",
          [r["failure"] for r in records] == ["invalid_label", "wrong_type", "missing"]
          and info["extra_questions"] == 1)
    records, _ = grade_llm(task, json.dumps({
        "route": {"answer": "ferry", "probabilities": {"ferry": 0.9, "bus": 0.1}},
        "late": {"answer": True, "probabilities": {"yes": 0.8, "no": 0.2}},
        "weather": {"answer": "heavy rain",
                    "probabilities": {"fine": 0.0, "drizzle": 0.25, "heavy rain": 0.75}},
    }), confidence=True)
    check("LLM confidence valid, expected score from levels",
          all(r["correct"] and r["probabilities"] for r in records)
          and approx(records[2]["expected_score"], 1.75))
    records, _ = grade_llm(task, json.dumps({
        "route": {"answer": "ferry", "probabilities": {"ferry": 2, "tram": 1}},
        "late": {"answer": True},
        "weather": {"answer": "heavy rain", "probabilities": {"fine": 0, "drizzle": 0}},
    }), confidence=True)
    check("LLM confidence invalid probabilities: answer graded, probabilities excluded",
          all(r["correct"] and r["probability_invalid"] and r["probabilities"] is None
              for r in records)
          and probability_metrics(records, {task["id"]: task})["coverage_n"] == 0)

    prompt = llm_prompt(task["state"], clean_questions(task["questions"]))
    check("prompt carries state, instructions, criteria and descriptions",
          all(text in prompt for text in (
              "quokka ferry", "What carried the passengers?", 'Label: "ferry"; description: A boat.',
              'Label: "bus"; description: A road vehicle.', "heavy rain", "true or false")))
    check("prompt has no answer key field", '"answer"' not in prompt)
    dict_prompt = llm_prompt({"ferry": "quokka", "late_minutes": 20},
                             clean_questions(task["questions"]))
    check("dict state goes into the prompt as JSON", '"late_minutes": 20' in dict_prompt)
    conf_prompt = llm_prompt(task["state"], clean_questions(task["questions"]),
                             confidence=True)
    check("confidence prompt names the probability keys",
          '"yes", "no"' in conf_prompt and '"heavy rain"' in conf_prompt)
    check("prompt keys are exact and separate from types",
          'Question key: "route"' in prompt
          and 'Question key: "late"' in prompt
          and 'exactly these keys, no others: "route", "late", "weather"' in prompt
          and "late (noul)" not in prompt and "route (choice)" not in prompt
          and '"late": <true or false>' in prompt)
    check("prompt says choice label only, never description",
          "the label only -- never its description" in prompt
          and '"route": "<one choice label>"' in prompt
          and '"weather": "<one score level>"' in prompt)
    check("confidence prompt keys, label-only and probability skeleton",
          "late (noul)" not in conf_prompt
          and 'exactly these keys, no others: "route", "late", "weather"' in conf_prompt
          and "Choice answers are the label only, never its description" in conf_prompt
          and '"probabilities": {"ferry": <probability>, "bus": <probability>}' in conf_prompt
          and '"probabilities": {"yes": <probability>, "no": <probability>}' in conf_prompt
          and '"heavy rain": <probability>' in conf_prompt)

    check("speed case shapes",
          len(SPEED_CASES["many"]["questions"]) == 8
          and SPEED_CASES["many"]["state"] == SPEED_CASES["medium"]["state"]
          and all(len(SPEED_CASES[c]["questions"]) == 1
                  for c in ("short", "medium", "long"))
          and len(SPEED_CASES["short"]["state"]) < len(SPEED_CASES["medium"]["state"])
          < len(SPEED_CASES["long"]["state"])
          and all("answer" not in q for case in SPEED_CASES.values()
                  for q in case["questions"].values()))
    reversed_qs = _reversed_choice_order(clean_questions(task["questions"]))
    check("consistency reverses choice order only, never score",
          list(reversed_qs["route"]["criteria"]) == ["bus", "ferry"]
          and reversed_qs["weather"]["criteria"] == task["questions"]["weather"]["criteria"])
    check("probe ids exist and have string states",
          all(any(t["id"] == p and isinstance(t["state"], str) for t in taskmod.TASKS)
              for p in taskmod.PROBE_IDS),
          str(taskmod.PROBE_IDS))

    # Suite shape: schema, counts and floors, and the version 1 cases
    # pinned by hash. Changing a pinned case or the quick suite is a
    # deliberate act: bump tasks.SUITE_VERSION and update the hash.
    def _suite_hash(tasks) -> str:
        return hashlib.sha256(json.dumps(
            tasks, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()

    def _schema_ok(task) -> bool:
        snake = re.compile(r"[a-z][a-z0-9_]*\Z")
        if not (snake.match(task.get("id", ""))
                and task.get("category") in ("triage", "policy", "guard",
                                             "routing", "numeric", "adversarial")
                and isinstance(task.get("quick"), bool)
                and isinstance(task.get("note"), str) and task["note"]
                and isinstance(task.get("state"), (str, dict)) and task["state"]
                and isinstance(task.get("questions"), dict) and task["questions"]):
            return False
        for name, q in task["questions"].items():
            if not (snake.match(name) and isinstance(q.get("instructions"), str)
                    and q["instructions"]):
                return False
            if q.get("type") == "choice":
                criteria = q.get("criteria")
                if not (isinstance(criteria, dict) and len(criteria) >= 2
                        and all(snake.match(k) and isinstance(v, str) and v
                                for k, v in criteria.items())
                        and q.get("answer") in criteria):
                    return False
            elif q.get("type") == "score":
                criteria = q.get("criteria")
                if not (isinstance(criteria, list) and len(criteria) >= 2
                        and len(set(criteria)) == len(criteria)
                        and all(snake.match(k) for k in criteria)
                        and q.get("answer") in criteria):
                    return False
            elif q.get("type") == "noul":
                if not (isinstance(q.get("answer"), bool) and "criteria" not in q):
                    return False
            else:
                return False
        return True

    check("every case fits the schema, labels snake_case, answers valid",
          all(_schema_ok(t) for t in taskmod.TASKS)
          and len({t["id"] for t in taskmod.TASKS}) == len(taskmod.TASKS),
          str([t["id"] for t in taskmod.TASKS if not _schema_ok(t)]))
    _types = {}
    _categories = {}
    for t in taskmod.TASKS:
        _categories[t["category"]] = _categories.get(t["category"], 0) + 1
        for q in t["questions"].values():
            _types[q["type"]] = _types.get(q["type"], 0) + 1
    check("suite version 2 counts: 46 cases, 114 questions",
          taskmod.SUITE_VERSION == 2 and len(taskmod.TASKS) == 46
          and sum(len(t["questions"]) for t in taskmod.TASKS) == 114
          and _types == {"choice": 43, "noul": 47, "score": 24},
          f"types={_types} categories={_categories}")
    check("category and type floors",
          len(_categories) == 6 and min(_categories.values()) >= 6
          and _types["score"] >= 20 and _types["choice"] >= 20
          and _types["noul"] >= 20, f"types={_types} categories={_categories}")
    check("quick suite unchanged: 12 cases, 26 questions, same hash",
          len(taskmod.selected("quick")) == 12
          and sum(len(t["questions"]) for t in taskmod.selected("quick")) == 26
          and _suite_hash(taskmod.selected("quick"))
          == "1b6bf1a9f6c23cb0eddff04e7f86bb1aa8fd7116efd1f128c9209ce32f5215ef")
    check("version 1 cases unchanged and still first, same hash",
          _suite_hash(taskmod.TASKS[:28])
          == "29e2567f611e3a25f7025be40575ba8b2b327f97eec29484be1253cb610febe3")

    fake = argparse.Namespace(speed_only=False, quality_only=False,
                              w_quality=0.6, w_speed=0.4)
    rows = [{"model": "good", "type": "decision", "error": None,
             "speed": {"latency_ms": 100.0},
             "quality": {"metrics": {"accuracy": 0.5, "median_latency_ms": 10.0}}},
            {"model": "slow", "type": "llm", "error": None,
             "speed": {"latency_ms": 200.0},
             "quality": {"metrics": {"accuracy": 0.5, "median_latency_ms": 20.0}}},
            {"model": "fast-error", "type": "decision", "error": "boom",
             "speed": {"latency_ms": 1.0}}]
    check("composite excludes errored models",
          composite(rows, fake) == 100.0 and approx(rows[0]["composite"], 0.7)
          and approx(rows[1]["composite"], 0.5))
    fake.quality_only = True
    composite(rows, fake)
    check("quality-only composite is accuracy alone", rows[0]["composite"] == 0.5)
    fake.quality_only = False
    lone = [rows[0], rows[2]]
    composite(lone, fake)
    mark_pareto(lone)
    check("single eligible model: composite and pareto n/a",
          lone[0]["composite"] is None and lone[0]["pareto"] is None
          and "two eligible" in lone[0]["composite_note"])
    records, info = grade_llm(task, json.dumps(good)[:-9])
    check("LLM truncated JSON unparseable", info["unparseable"]
          and all(not r["correct"] for r in records))
    records, _ = grade_llm(task, json.dumps({**good, "route": "Ferry"}))
    check("LLM near-miss label stays invalid",
          records[0]["failure"] == "invalid_label")
    check("md_table escapes pipes and newlines",
          "a\\|b c" in md_table(["x"], [["a|b\nc"]]))
    endpoint = "https://user:dummy-password@example.test:11434"
    check("endpoint and argv redaction",
          redact_url(endpoint) == "https://example.test:11434"
          and "dummy-password" not in redact_text("failed for dummy-password", endpoint)
          and redact_argv(["--host", endpoint]) == ["--host", "https://example.test:11434"]
          and redact_argv([f"--host={endpoint}"]) == ["--host=https://example.test:11434"]
          and redact_url("user:dummy-password@example.test") == "example.test")

    failures = 0
    for name, ok, detail in checks:
        failures += 0 if ok else 1
        print(f"{'ok  ' if ok else 'FAIL'}  {name}" + (f"  {detail}" if detail and not ok else ""))
    print()
    if failures:
        print(f"{failures} of {len(checks)} checks failed the self-test", file=sys.stderr)
        return 1
    print(f"all {len(checks)} checks passed the self-test "
          f"({len(taskmod.TASKS)} tasks, no server contacted)")
    return 0


# --- main ------------------------------------------------------------------


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Compare System One decision models and ordinary LLMs "
                    "on the same questions.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Examples:")[-1],
    )
    parser.add_argument("-m", "--models", action="append", default=[],
                        help="decision model (POST /v1/systemone); repeatable, "
                             "or comma/space separated")
    parser.add_argument("--llm", action="append", default=[],
                        help="LLM (POST /v1/chat/completions); repeatable, "
                             "or comma/space separated")
    parser.add_argument("--llm-confidence", action="store_true",
                        help="ask LLMs for self-reported probabilities too")
    parser.add_argument("--llm-max-tokens", type=int, default=1024)
    parser.add_argument("--host", default=None,
                        help="endpoint (default OLLAMA_HOST or http://localhost:11434)")
    parser.add_argument("--cloud", action="store_true",
                        help="endpoint https://ollama.com, unless --host is given; "
                             "the key comes from OLLAMA_API_KEY")
    parser.add_argument("--suggest", action="store_true",
                        help="print models.txt next to bench.py")
    parser.add_argument("--suite", choices=["quick", "full"], default="quick")
    parser.add_argument("-c", "--category", action="append", default=[],
                        help="only these task categories (repeatable, comma/space separated)")
    parser.add_argument("--task", action="append", default=[],
                        help="only these task ids (repeatable, comma/space separated)")
    parser.add_argument("--speed-only", action="store_true")
    parser.add_argument("--quality-only", action="store_true")
    parser.add_argument("--speed-cases", default="short,medium,long,many",
                        help="comma list from short,medium,long,many")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--no-consistency", action="store_true")
    parser.add_argument("--w-quality", type=float, default=0.6)
    parser.add_argument("--w-speed", type=float, default=0.4)
    parser.add_argument("--out", default=str(HERE / "results"))
    parser.add_argument("--label", default="")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--list-tasks", action="store_true",
                        help="list quality tasks, categories, and suites")
    args = parser.parse_args(argv)
    CLIENT.base_url = resolve_host(args.host, args.cloud)
    args.argv = redact_argv(argv)

    if args.list_tasks:
        print(f"{'id':<24} {'category':<16} {'suite':<6} {'questions':<10} note")
        for task in taskmod.TASKS:
            kinds = ",".join(q["type"] for q in task["questions"].values())
            print(f"{task['id']:<24} {task['category']:<16} "
                  f"{'quick' if task['quick'] else 'full':<6} "
                  f"{len(task['questions']):<10} {task.get('note', '')} [{kinds}]")
        return 0
    if args.self_test:
        return self_test()
    if args.suggest:
        if SUGGESTIONS.exists():
            print(SUGGESTIONS.read_text(encoding="utf-8"), end="")
        else:
            print(f"no {SUGGESTIONS.name} next to bench.py yet", file=sys.stderr)
            return 2
        return 0

    problem = common.validate_common(args, SPEED_CASES)
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 2
    if args.llm_max_tokens < 1:
        print("error: --llm-max-tokens must be positive", file=sys.stderr)
        return 2

    # Decision models first, in the order given, then LLMs. The same name
    # may appear as both; response directories are type-prefixed.
    models = [("decision", name) for name in parse_names(args.models)] \
        + [("llm", name) for name in parse_names(args.llm)]
    if not models:
        print("error: no models given. Use -m MODEL (decision), --llm MODEL, "
              "or --suggest.", file=sys.stderr)
        return 2
    for _, name in models:
        if name.endswith(":cloud") or args.cloud:
            print(f"note: {name} may run in the cloud; its latency is network-bound",
                  file=sys.stderr)

    filtered = bool(args.category or args.task)
    suite_tasks = taskmod.selected("full" if filtered else args.suite)
    if args.category:
        wanted = set(parse_names(args.category))
        suite_tasks = [t for t in suite_tasks if t["category"] in wanted]
    if args.task:
        wanted = set(parse_names(args.task))
        suite_tasks = [t for t in suite_tasks if t["id"] in wanted]
    if not suite_tasks and not args.speed_only:
        print("error: no tasks match the category/task filter", file=sys.stderr)
        return 2

    try:
        version = preflight()
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out) / f"{stamp}{f'-{args.label}' if args.label else ''}"
    host = host_summary()
    print(f"decision-bench | {redact_url(CLIENT.base_url)} (version {version}) | {host}",
          file=sys.stderr)
    print(f"tasks={len(suite_tasks)} ({'full' if filtered else args.suite}"
          f"{' filtered' if filtered else ''}) | models={len(models)} | out={out_dir}",
          file=sys.stderr)

    results: list[dict] = []
    for i, (kind, model) in enumerate(models, 1):
        print(f"\n[{i}/{len(models)}] {model} ({kind})", file=sys.stderr, flush=True)
        try:
            results.append(run_one(kind, model, args, suite_tasks, out_dir / "responses"))
        except KeyboardInterrupt:
            print("\ninterrupted", file=sys.stderr)
            break
        except Exception as exc:  # noqa: BLE001
            results.append({"model": model, "type": kind, "error": redact_text(exc)})
            print(f"  ! {model}: {redact_text(exc)}", file=sys.stderr)
    if not results:
        print("error: no model completed", file=sys.stderr)
        return 1

    warnings = [f"{r['model']} ({r['type']}): {r['error']}"
                for r in results if r.get("error")]
    composite(results, args)
    mark_pareto(results)
    json_path, md_path, csv_path = write_outputs(
        out_dir, results, args, version, host, suite_tasks, warnings)

    print("\n" + console_table(SUMMARY_HEADERS, summary_rows(results, args),
                               ["<", "<"] + [">"] * 9 + ["^"]))
    for r in results:
        if r.get("composite_note"):
            print(f"score n/a for {r['model']}: {r['composite_note']}")
    print(f"\nwrote {md_path}\n      {json_path}\n      {csv_path}", file=sys.stderr)
    if warnings:
        print("\nwarnings:", file=sys.stderr)
        for warning in warnings:
            print(f"  - {warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
