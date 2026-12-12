#!/usr/bin/env python3
"""model-bench - compare local Ollama models on speed and quality.

The harness runs every model through:

  * a cold-load measurement (one tiny request after unloading the model),
  * a warm throughput benchmark at three prompt sizes, with a discarded
    warmup run and median-over-repeats aggregation,
  * a deterministic quality suite (tasks.py) with per-task graders.

and writes results.json, report.md and report.csv under results/<timestamp>/.
Console output is a compact summary table.

Stdlib only. Requires a reachable Ollama server and `ollama` on PATH for pulls.

Plumbing shared with decision-bench lives in tools/_bench_common.py: the Ollama
HTTP client, auth and redaction, stats, tables, provenance, name parsing
and common flag validation. Still duplicated on purpose: CLI shape,
filtering and output directories, report sections, composite/Pareto, and
the speed loop shape - sharing those would need callbacks. Tasks, graders
and metrics are each tool's own. The contract is tools/BENCHES.md: any
bench change checks the other bench, and the conformance suite there gets
run. Copying this tool directory out of the repo by hand no longer works.

Examples:
  ./bench.py --installed
  ./bench.py -m qwen3:4b -m llama3.2:3b --suite full --repeats 3
  ./bench.py -m qwen3:4b --speed-only --no-think
  ./bench.py --suggest
  ./bench.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import tasks as taskmod

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # tools/_bench_common.py
import _bench_common as common  # noqa: E402
from _bench_common import (console_table, cv, fmt, host_summary, md_table,  # noqa: E402
                           median, minmax, parse_names, redact_url)
SUGGESTIONS = HERE / "models.txt"

OLLAMA = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
if not OLLAMA.startswith(("http://", "https://")):
    OLLAMA = "http://" + OLLAMA
OLLAMA = OLLAMA.rstrip("/")


# --- HTTP ------------------------------------------------------------------
# Client, redaction and metadata are shared plumbing (_bench_common);
# these wrappers pin model-bench's endpoint and its roomier local timeouts.

CLIENT = common.OllamaClient(OLLAMA)


def api(path: str, payload: dict | None = None, timeout: float = 300) -> dict:
    return CLIENT.api(path, payload, timeout=timeout)


def redact_text(text, url: str | None = None) -> str:
    return common.redact_text(text, url or OLLAMA)


def server_version() -> str:
    return CLIENT.preflight(strict=True)


def model_details(model: str) -> dict:
    # A local daemon may be busy loading a model, so metadata gets longer
    # than decision-bench's cloud best-effort 10 s; tags are cached.
    return CLIENT.model_details(model, tags_timeout=30, show_timeout=60,
                                extra=True)


def installed_models(refresh: bool = False) -> dict[str, dict]:
    return {m["name"]: m for m in CLIENT.tags(timeout=30, refresh=refresh) if isinstance(m, dict) and m.get("name")}


def ps_entry(model: str) -> dict:
    try:
        running = api("/api/ps", timeout=15).get("models", [])
    except RuntimeError:
        return {}
    for entry in running:
        name = entry.get("name") or entry.get("model") or ""
        if name == model or name.split(":")[0] == model.split(":")[0]:
            return entry
    return {}


def unload(model: str) -> None:
    try:
        api("/api/generate", {"model": model, "keep_alive": 0}, timeout=60)
    except RuntimeError:
        pass


def pull(model: str) -> bool:
    if not shutil.which("ollama"):
        print(f"  ! cannot pull {model}: `ollama` not on PATH", file=sys.stderr)
        return False
    print(f"  pulling {model} ...", file=sys.stderr, flush=True)
    proc = subprocess.run(["ollama", "pull", model])
    return proc.returncode == 0


# --- generation ------------------------------------------------------------

def _payload(model, prompt, options, stream, system=None, fmt=None, think=None):
    body = {
        "model": model,
        "prompt": prompt,
        "stream": stream,
        "options": options,
        "keep_alive": "10m",
    }
    if system:
        body["system"] = system
    if fmt:
        body["format"] = fmt
    if think is not None:
        body["think"] = think
    return body


def generate(model, prompt, options, timeout, system=None, fmt=None, think=None) -> dict:
    body = _payload(model, prompt, options, False, system, fmt, think)
    return api("/api/generate", body, timeout=timeout)


def timed_generate(model, prompt, options, timeout, think=None) -> dict:
    """Streaming request timed end-to-end; returns wall/TTFT/ollama counters."""
    body = _payload(model, prompt, options, True, think=think)
    req = CLIENT.request("/api/generate", json.dumps(body).encode())
    start = time.perf_counter()
    first_token: float | None = None
    parts: list[str] = []
    final: dict = {}
    done_reason = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.strip()
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(chunk, dict):
                    continue
                piece = chunk.get("response") or ""
                if piece:
                    if first_token is None:
                        first_token = time.perf_counter()
                    parts.append(piece)
                if chunk.get("done"):
                    final = chunk
                    done_reason = chunk.get("done_reason")
                    break
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:1000]
        raise RuntimeError(redact_text(f"/api/generate: HTTP {exc.code}: {detail}")) from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise RuntimeError(redact_text(
            f"cannot reach Ollama at {redact_url(OLLAMA)}: {reason}")) from None

    end = time.perf_counter()
    if not final:
        raise RuntimeError("stream ended without a done chunk")

    def rate(count, duration_ns):
        return (count / (duration_ns / 1e9)) if count and duration_ns else None

    prompt_count = final.get("prompt_eval_count") or 0
    eval_count = final.get("eval_count") or 0
    result = {
        "wall_s": end - start,
        "ttft_ms": (first_token - start) * 1000 if first_token else None,
        "load_s": (final.get("load_duration") or 0) / 1e9,
        "prompt_tokens": prompt_count,
        "prompt_eval_s": (final.get("prompt_eval_duration") or 0) / 1e9,
        "prefill_tps": rate(prompt_count, final.get("prompt_eval_duration") or 0),
        "output_tokens": eval_count,
        "decode_s": (final.get("eval_duration") or 0) / 1e9,
        "decode_tps": rate(eval_count, final.get("eval_duration") or 0),
        "ollama_total_s": (final.get("total_duration") or 0) / 1e9,
        "done_reason": done_reason,
        "text": "".join(parts),
    }
    return result


# --- speed prompts ---------------------------------------------------------

PASSAGE = (
    "Packet switching is a method of grouping data that is transmitted over a "
    "digital network into packets. Packets are made of a header and a payload. "
    "Data in the header is used by networking hardware to direct the packet to its "
    "destination, where the payload is extracted and used by an operating system, "
    "application software, or higher layer protocols. Packet switching is the "
    "primary basis for data communications in computer networks worldwide. "
)

SPEED_CASES = {
    "short": (
        "Write two sentences about the ocean.",
        "One short prompt; measures warm latency and decode speed with minimal prefill."
    ),
    "medium": (
        "Read the passage below, then explain in your own words what packet "
        "switching is and why it matters.\n\n" + PASSAGE * 3,
        "Roughly 500 prompt tokens; typical chat-sized context."
    ),
    "long": (
        "Read the passage below and list the three most important ideas it "
        "contains. Answer in prose.\n\n" + PASSAGE * 12,
        "Roughly 2k prompt tokens; shows prefill scaling and long-context cost."
    ),
}


# --- measurement -----------------------------------------------------------


def bench_speed(model, args, think) -> dict:
    cases = [c.strip() for c in args.speed_cases.split(",") if c.strip()]
    options = {
        "temperature": args.temperature,
        "seed": args.seed,
        "num_predict": args.num_predict,
        "num_ctx": args.num_ctx,
    }
    runs: list[dict] = []
    if not args.no_warmup:
        print("    warmup ...", file=sys.stderr, flush=True)
        try:
            timed_generate(model, SPEED_CASES["short"][0], {**options, "num_predict": 16},
                           args.timeout, think=think)
        except RuntimeError as exc:
            print(f"    warmup failed: {exc}", file=sys.stderr)

    for case in cases:
        base = SPEED_CASES[case][0]
        for rep in range(args.repeats):
            # A unique tag per request defeats Ollama's prefix/KV cache; without
            # it, repeats of the same prompt report absurd prefill rates.
            prompt = f"(request {case}-{rep}-{secrets.token_hex(4)})\n{base}"
            run = timed_generate(model, prompt, options, args.timeout, think=think)
            run.update({"case": case, "rep": rep})
            runs.append(run)
            dec = f"{run['decode_tps']:.1f}" if run["decode_tps"] else "?"
            pre = f"{run['prefill_tps']:.0f}" if run["prefill_tps"] else "?"
            ttft = f"{run['ttft_ms']:.0f}" if run["ttft_ms"] else "?"
            print(f"    {case:6s} #{rep + 1}: decode {dec:>6s} tok/s | "
                  f"prefill {pre:>6s} tok/s | ttft {ttft:>5s} ms",
                  file=sys.stderr, flush=True)

    for run in runs:
        run.pop("text", None)
    return {
        "repeats": args.repeats,
        "cases": cases,
        "num_predict": args.num_predict,
        "num_ctx": args.num_ctx,
        "runs": runs,
        "decode_tps": median([r["decode_tps"] for r in runs]),
        "prefill_tps": median([r["prefill_tps"] for r in runs]),
        "ttft_ms": median([r["ttft_ms"] for r in runs]),
        "wall_s": median([r["wall_s"] for r in runs]),
        "decode_range": minmax([r["decode_tps"] for r in runs]),
        "prefill_range": minmax([r["prefill_tps"] for r in runs]),
        "by_case": {
            case: {
                "decode_tps": median([r["decode_tps"] for r in runs if r["case"] == case]),
                "decode_cv": cv([r["decode_tps"] for r in runs if r["case"] == case]),
                "prefill_tps": median([r["prefill_tps"] for r in runs if r["case"] == case]),
                "prefill_cv": cv([r["prefill_tps"] for r in runs if r["case"] == case]),
                "ttft_ms": median([r["ttft_ms"] for r in runs if r["case"] == case]),
                "prompt_tokens": median([r["prompt_tokens"] for r in runs if r["case"] == case]),
            }
            for case in cases
        },
    }


def browser_selftest() -> tuple[bool, str]:
    """Confirm node + the optional Playwright smoke script can launch a browser."""
    node = shutil.which("node")
    script = HERE / "browser_smoke.mjs"
    if not node:
        return False, "node not found on PATH"
    if not script.exists():
        return False, f"missing {script.name}"
    try:
        proc = subprocess.run(
            [node, str(script), "--check"], cwd=str(HERE),
            capture_output=True, text=True, timeout=120,
        )
    except subprocess.TimeoutExpired:
        return False, "browser self-test timed out"
    if proc.returncode == 0:
        return True, "ok"
    lines = (proc.stderr or proc.stdout).strip().splitlines()
    return False, (lines[-1] if lines else f"exit {proc.returncode}")[:500]


def run_browser_check(task, response_path: Path, model_dir: Path, timeout: float) -> dict:
    """Run the optional Playwright smoke test on a generated webapp."""
    node = shutil.which("node")
    script = HERE / "browser_smoke.mjs"
    if not node or not script.exists():
        return {"status": "skipped", "reason": "node or browser_smoke.mjs not available"}
    env = os.environ.copy()
    env["BENCH_SHOTS"] = str(model_dir)
    try:
        proc = subprocess.run(
            [node, str(script), str(response_path)], cwd=str(HERE),
            capture_output=True, text=True, timeout=timeout, env=env,
        )
    except subprocess.TimeoutExpired:
        return {"status": "error", "reason": f"timed out after {timeout:g}s"}
    if proc.returncode != 0:
        lines = (proc.stderr or proc.stdout).strip().splitlines()
        return {"status": "error", "reason": (lines[-1] if lines else f"exit {proc.returncode}")[:400]}
    try:
        data = json.loads(proc.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return {"status": "error", "reason": "could not parse browser output"}
    item = data[0] if isinstance(data, list) and data else data
    if not isinstance(item, dict):
        return {"status": "error", "reason": "unexpected browser output"}
    return {"status": "ok", "result": item}


def browser_check_ok(check: str, result: dict) -> bool:
    if check == "canvas":
        return bool(result.get("canvas"))
    if check == "animating":
        return bool(result.get("animating"))
    if check == "no_errors":
        return not result.get("pageErrors") and not result.get("consoleErrors")
    if check == "game_over":
        return bool(result.get("gameOver"))
    if check == "restart":
        return bool(result.get("restarted"))
    return True


def browser_failures(checks: list[str], result: dict) -> list[str]:
    fails = []
    if not result:
        return ["no browser result"]
    if "canvas" in checks and not result.get("canvas"):
        fails.append("no canvas")
    if "animating" in checks and not result.get("animating"):
        fails.append("not animating")
    if "no_errors" in checks:
        for key, label in (("pageErrors", "page error"), ("consoleErrors", "console error")):
            if result.get(key):
                fails.append(f"{label}: {result[key][0]}")
    if "game_over" in checks and not result.get("gameOver"):
        fails.append("no game over")
    if "restart" in checks and not result.get("restarted"):
        fails.append("restart failed")
    return fails


def bench_quality(model, args, suite_tasks, think, response_dir: Path) -> dict:
    records = []
    model_dir = response_dir / re.sub(r"[^A-Za-z0-9._-]+", "_", model)
    model_dir.mkdir(parents=True, exist_ok=True)

    for task in suite_tasks:
        print(f"    {task['id']:<18s} ...", end="", file=sys.stderr, flush=True)
        options = {
            "temperature": args.temperature,
            "seed": args.seed,
            "num_predict": task.get("num_predict", 300),
            "num_ctx": task.get("num_ctx", args.num_ctx),
        }
        timeout = task.get("timeout_s", args.timeout)
        started = time.perf_counter()
        browser = None
        try:
            resp = generate(model, task["prompt"], options, timeout,
                            fmt=task.get("format"), think=think)
            text = resp.get("response") or ""
            done_reason = resp.get("done_reason")
            repetition = taskmod.repetition_ratio(text)
            truncated = done_reason == "length"
            output_tokens = resp.get("eval_count")

            check_path = model_dir / f"{task['id']}.txt"
            if task.get("kind") == "webapp":
                check_path = model_dir / f"{task['id']}.html"
                check_path.write_text(redact_text(taskmod.extract_html(text)), encoding="utf-8")

            verdict = task["grader"](text)
            passed, detail = verdict[0], verdict[1]
            partial = float(verdict[2]) if len(verdict) > 2 else (1.0 if passed else 0.0)
            if truncated:
                passed = False
                partial = 0.0
                detail = f"truncated at {output_tokens or '?'} tokens; {detail}"

            if task.get("kind") == "webapp" and args.browser and not truncated:
                checks = task.get("browser_checks", [])
                browser = run_browser_check(task, check_path, model_dir, timeout)
                if browser["status"] == "ok":
                    if not browser_check_ok("no_errors", browser["result"]):
                        # A page that throws is not a partially working game.
                        browser_fraction = 0.0
                    elif checks:
                        browser_fraction = sum(
                            1 for check in checks if browser_check_ok(check, browser["result"])
                        ) / len(checks)
                    else:
                        browser_fraction = 1.0
                    # Runtime behaviour is the point of a webapp task, so it
                    # carries more weight than the static shape of the file.
                    partial = 0.4 * partial + 0.6 * browser_fraction
                    fails = browser_failures(checks, browser["result"])
                    if fails:
                        passed = False
                        detail = (detail + "; " if detail != "ok" else "") + "browser: " + "; ".join(fails)
                    elif detail == "ok":
                        detail = "ok; browser ok"
                else:
                    passed = False
                    partial *= 0.5
                    detail = ((detail + "; ") if detail != "ok" else "") + \
                        f"browser {browser['status']}: {browser.get('reason', '')}"

            record = {
                "id": task["id"],
                "category": task["category"],
                "weight": task.get("weight", 1.0),
                "passed": bool(passed),
                "score": partial,
                "detail": redact_text(detail),
                "latency_s": time.perf_counter() - started,
                "prompt_tokens": resp.get("prompt_eval_count"),
                "output_tokens": output_tokens,
                "output_bytes": len(text.encode("utf-8")),
                "repetition": round(repetition, 3),
                "done_reason": done_reason,
                "truncated": truncated,
                "browser": browser,
                "output": redact_text(text),
            }
        except Exception as exc:  # noqa: BLE001 - keep the suite running
            record = {
                "id": task["id"],
                "category": task["category"],
                "weight": task.get("weight", 1.0),
                "passed": False,
                "score": 0.0,
                "detail": redact_text(f"error: {exc}"),
                "latency_s": time.perf_counter() - started,
                "prompt_tokens": None,
                "output_tokens": None,
                "output_bytes": 0,
                "repetition": 0.0,
                "done_reason": None,
                "truncated": False,
                "browser": None,
                "output": "",
            }
        (model_dir / f"{task['id']}.txt").write_text(record["output"], encoding="utf-8")
        records.append(record)
        flags = " [truncated]" if record["truncated"] else ""
        if record.get("repetition", 0.0) >= 0.5:
            flags += f" [rep {100 * record['repetition']:.0f}%]"
        if record["browser"]:
            flags += f" [browser {record['browser']['status']}]"
        print(f" {'PASS' if record['passed'] else 'FAIL'}{flags}  {record['detail']}",
              file=sys.stderr, flush=True)

    total_weight = sum(r["weight"] for r in records) or 1.0
    score = sum(r["weight"] * r.get("score", 1.0 if r["passed"] else 0.0) for r in records) / total_weight
    categories: dict[str, dict] = {}
    for rec in records:
        cat = categories.setdefault(rec["category"], {"passed": 0, "total": 0, "weight": 0.0, "passed_weight": 0.0})
        cat["total"] += 1
        cat["weight"] += rec["weight"]
        cat["passed_weight"] += rec["weight"] * rec.get("score", 1.0 if rec["passed"] else 0.0)
        if rec["passed"]:
            cat["passed"] += 1
    for cat in categories.values():
        cat["score"] = cat["passed_weight"] / cat["weight"] if cat["weight"] else 0.0
    return {"score": score, "records": records, "categories": categories}


# --- reporting -------------------------------------------------------------


def composite(results, args):
    """Score only a comparison: at least two eligible models.

    Eligible means successful with the metric(s) this mode scores -- quality
    for --quality-only, decode speed for --speed-only, both otherwise.
    Errored models keep 0; a lone or metric-missing model gets null and a
    note, because a score normalised to itself says nothing.
    """
    eligible = []
    for r in results:
        quality = (r.get("quality") or {}).get("score")
        decode = (r.get("speed") or {}).get("decode_tps") or 0
        missing = []
        if not args.speed_only and quality is None:
            missing.append("quality")
        if not args.quality_only and not decode:
            missing.append("speed")
        r["composite_eligible"] = not r.get("error") and not missing
        r["composite_note"] = (f"missing {' and '.join(missing)} metric"
                               if missing and not r.get("error") else None)
        if r["composite_eligible"]:
            eligible.append(r)
    best = max(((r.get("speed") or {}).get("decode_tps") or 0 for r in eligible),
               default=0)
    for r in results:
        if r.get("error"):
            r["composite"] = 0.0
            r["speed_norm"] = 0.0
            continue
        if not r["composite_eligible"] or len(eligible) < 2:
            if r["composite_eligible"]:
                r["composite_note"] = "needs at least two eligible models"
            r["composite"] = None
            r["speed_norm"] = None
            continue
        quality = r["quality"]["score"] if not args.speed_only else 0.0
        decode = (r.get("speed") or {}).get("decode_tps") or 0
        speed_norm = (decode / best) if best else 0.0
        if args.speed_only:
            score = speed_norm
        elif args.quality_only:
            score = quality
        else:
            score = args.w_quality * quality + args.w_speed * speed_norm
        r["composite"] = score
        r["speed_norm"] = speed_norm
    return best


def mark_pareto(results) -> None:
    """Frontier among eligible models; null below two, like the composite.

    A lone model is trivially non-dominated, which would dress up no
    comparison as a win. Ties dominate nobody, so equal models both stay.
    """
    eligible = [r for r in results if r.get("composite_eligible")]
    for r in results:
        if r.get("error"):
            r["pareto"] = False
            continue
        if r not in eligible or len(eligible) < 2:
            r["pareto"] = None
            continue
        r["pareto"] = True
        q = (r.get("quality") or {}).get("score") or 0.0
        s = (r.get("speed") or {}).get("decode_tps") or 0
        for other in eligible:
            if other is r:
                continue
            oq = (other.get("quality") or {}).get("score") or 0.0
            os_ = (other.get("speed") or {}).get("decode_tps") or 0
            if oq >= q and os_ >= s and (oq > q or os_ > s):
                r["pareto"] = False
                break


def _sorted(results):
    return sorted(results, key=lambda r: (bool(r.get("error")),
                                          r.get("composite") is None,
                                          -(r.get("composite") or 0.0)))


def _score_cell(r) -> str:
    return "n/a" if r.get("composite") is None else fmt(100 * r["composite"], 1)


def _pareto_cell(r) -> str:
    return "n/a" if r.get("pareto") is None else ("yes" if r["pareto"] else "")


def summary_rows(results, args):
    rows = []
    for r in _sorted(results):
        if r.get("error"):
            rows.append([r["model"], "ERROR"] + ["-"] * 11)
            continue
        speed = r.get("speed") or {}
        quality = r.get("quality") or {}
        meta = r.get("meta") or {}
        quality_cell = "n/a" if args.speed_only else f"{fmt(100 * quality.get('score', 0), 0)}%"
        truncated = sum(1 for rec in quality.get("records", []) if rec.get("truncated"))
        rows.append([
            r["model"],
            quality_cell,
            fmt(speed.get("decode_tps")),
            fmt(speed.get("prefill_tps"), 0),
            fmt(speed.get("ttft_ms"), 0),
            fmt(r.get("load_s"), 2),
            fmt(r.get("vram_mib"), 0),
            fmt(r.get("gpu_pct"), 0, "-"),
            str(truncated) if not args.speed_only else "-",
            _score_cell(r),
            _pareto_cell(r),
            meta.get("parameter_size") or "?",
            meta.get("quantization") or "?",
        ])
    return rows


SUMMARY_HEADERS = ["model", "quality", "decode t/s", "prefill t/s", "ttft ms",
                   "load s", "vram MiB", "gpu %", "trunc", "score", "pareto", "params", "quant"]


def build_report(results, args, version, host, suite_tasks, warnings) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    extra = []
    if args.category:
        extra.append("categories=" + ",".join(args.category))
    if args.task:
        extra.append("tasks=" + ",".join(args.task))
    extra.append("browser=" + ("on" if args.browser else "off"))
    lines = [
        "# model-bench report",
        "",
        f"- run: {stamp}",
        f"- host: {host}",
        f"- ollama: {version}  ({redact_url(OLLAMA)})",
        f"- tasks: {len(suite_tasks)}, suite version {taskmod.SUITE_VERSION} "
        f"({'full' if (args.category or args.task) else args.suite}"
        f"{' filtered' if (args.category or args.task) else ''}), "
        f"speed cases: {args.speed_cases}, repeats: {args.repeats}",
        f"- speed num_ctx: {args.num_ctx}, speed num_predict: {args.num_predict}, "
        f"temperature: {args.temperature}, seed: {args.seed}, think: "
        f"{'off' if args.no_think else 'model default'}",
        f"- composite weights: quality {args.w_quality:g}, speed {args.w_speed:g}",
        f"- filters: {'; '.join(extra)}",
        "",
        "## Summary",
        "",
        md_table(SUMMARY_HEADERS, summary_rows(results, args),
                 ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:",
                  "---:", ":-:", "---", "---"]),
        "",
        "`score` is quality alone with --quality-only, speed alone with "
        "`--speed-only`, otherwise the weighted quality score plus decode throughput normalised "
        "to the fastest model in this run. Both `score` and `pareto` need at "
        "least two eligible models (successful, with the metrics this mode "
        "scores); otherwise they are n/a and `composite_note` says why. "
        "`pareto` marks models that no other "
        "model beats on both quality and speed. Speed is the median of warm runs "
        "after a discarded warmup; `load s` is the cold load of the first request. "
        "`trunc` counts tasks that hit their token budget; those are always failed.",
        "",
    ]

    model_rows = []
    for r in _sorted(results):
        meta = r.get("meta") or {}
        digest = meta.get("digest") or "?"
        if len(digest) > 23:
            digest = digest[:23] + "…"
        model_rows.append([
            r["model"],
            digest,
            meta.get("parameter_size") or "?",
            meta.get("quantization") or "?",
            meta.get("max_ctx") or "?",
        ])
    lines += ["## Models", "",
              md_table(["model", "digest", "params", "quant", "max ctx"],
                       model_rows, ["---", "---", "---", "---", "---:"]), ""]

    if not args.speed_only:
        cats = sorted({c for r in results for c in (r.get("quality") or {}).get("categories", {})})
        rows = []
        for r in _sorted(results):
            quality = r.get("quality") or {}
            cats_data = quality.get("categories", {})
            row = [r["model"], f"{fmt(100 * quality.get('score', 0), 0)}%"]
            for cat in cats:
                c = cats_data.get(cat)
                row.append(f"{c['passed']}/{c['total']} ({100 * c['score']:.0f}%)" if c else "-")
            rows.append(row)
        lines += ["## Quality by category", "",
                  md_table(["model", "total"] + cats, rows,
                           ["---", "---:"] + ["---:"] * len(cats)), ""]

        cost_rows = []
        for r in _sorted(results):
            recs = (r.get("quality") or {}).get("records", [])
            if not recs:
                continue
            max_rep = max((rec.get("repetition") or 0.0 for rec in recs), default=0.0)
            cost_rows.append([
                r["model"],
                len(recs),
                sum(rec.get("output_tokens") or 0 for rec in recs),
                fmt(sum(rec.get("latency_s") or 0 for rec in recs), 1),
                sum(rec.get("output_bytes") or 0 for rec in recs),
                sum(1 for rec in recs if rec.get("truncated")),
                f"{100 * max_rep:.0f}%",
            ])
        lines += ["## Quality cost", "",
                  md_table(["model", "tasks", "out tokens", "gen s", "out bytes", "trunc", "max rep"],
                           cost_rows, ["---", "---:", "---:", "---:", "---:", "---:", "---:"]),
                  "",
                  "`max rep` is the highest 8-gram repetition ratio among a model's quality "
                  "outputs; high values usually mean a loop. It is diagnostic, not a pass/fail "
                  "rule.", ""]

    if not args.quality_only:
        cases = [c.strip() for c in args.speed_cases.split(",") if c.strip() in SPEED_CASES]
        rows = []
        for r in _sorted(results):
            speed = r.get("speed") or {}
            by_case = speed.get("by_case", {})
            row = [r["model"]]
            for case in cases:
                c = by_case.get(case, {})
                row.append(f"{fmt(c.get('decode_tps'))} / {fmt(c.get('prefill_tps'), 0)}")
            rows.append(row)
        lines += [
            "## Speed detail (decode t/s / prefill t/s)",
            "",
            md_table(["model"] + cases, rows, ["---"] + ["---:"] * len(cases)),
            "",
        ]
        for case in cases:
            lines.append(f"- {case}: {SPEED_CASES[case][1]}")
        lines.append("")

        def cv_range(values):
            values = [v for v in values if v is not None]
            if not values:
                return "-"
            if len(values) == 1:
                return f"{values[0]:.1f}%"
            return f"{min(values):.1f}–{max(values):.1f}%"

        lines += ["Within-case variance across repeats (coefficient of variation):", ""]
        for r in _sorted(results):
            by_case = (r.get("speed") or {}).get("by_case", {})
            decode_cvs = [c.get("decode_cv") for c in by_case.values() if c.get("decode_cv") is not None]
            prefill_cvs = [c.get("prefill_cv") for c in by_case.values() if c.get("prefill_cv") is not None]
            if decode_cvs or prefill_cvs:
                lines.append(f"- {r['model']}: decode {cv_range(decode_cvs)}, "
                             f"prefill {cv_range(prefill_cvs)}")
        lines.append("")

    failures = []
    for r in results:
        for rec in (r.get("quality") or {}).get("records", []):
            if not rec["passed"]:
                failures.append((r["model"], rec["id"], rec["category"], rec["detail"]))
    if failures and not args.speed_only:
        lines += ["## Failed tasks", "",
                  md_table(["model", "task", "category", "detail"], failures,
                           ["---", "---", "---", "---"]), ""]

    failed_models = [(r["model"], r["error"]) for r in results if r.get("error")]
    if failed_models:
        lines += ["## Failed models", "",
                  md_table(["model", "error"], failed_models, ["---", "---"]), ""]

    if warnings:
        lines += ["## Warnings", ""] + [f"- {w}" for w in warnings] + [""]

    lines += [
        "## Reproduce",
        "",
        "```",
        " ".join([str(Path(__file__).name)] + args.argv),
        "```",
        "",
        f"Raw model outputs: `responses/` in this directory.",
        "",
    ]
    return "\n".join(lines)


def write_outputs(out_dir: Path, results, args, version, host, suite_tasks, warnings) -> tuple[Path, Path, Path]:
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
            "endpoint": redact_url(OLLAMA),
            "ollama_env": common.ollama_env(),
            "argv": args.argv,
            "suite": args.suite,
            "suite_version": taskmod.SUITE_VERSION,
            "categories": args.category,
            "tasks": args.task,
            "task_ids": [t["id"] for t in suite_tasks],
            "speed_cases": args.speed_cases,
            "repeats": args.repeats,
            "timeout": args.timeout,
            "num_ctx": args.num_ctx,
            "num_predict": args.num_predict,
            "temperature": args.temperature,
            "seed": args.seed,
            "no_think": args.no_think,
            "weights": {"quality": args.w_quality, "speed": args.w_speed},
            "warnings": warnings,
        },
        "results": results,
    }
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    md_path.write_text(build_report(results, args, version, host, suite_tasks, warnings), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        fields = ["model", "quality", "decode_tps", "prefill_tps", "ttft_ms",
                  "load_s", "vram_mib", "gpu_pct", "trunc", "composite", "pareto",
                  "params", "quant", "suite", "suite_version", "num_ctx", "digest",
                  "composite_note", "error"]
        writer.writerow(fields)
        for r in _sorted(results):
            if r.get("error"):
                writer.writerow([r["model"]] + [""] * (len(fields) - 2) + [r["error"]])
                continue
            speed = r.get("speed") or {}
            quality = r.get("quality") or {}
            meta = r.get("meta") or {}
            truncated = sum(1 for rec in quality.get("records", []) if rec.get("truncated"))
            writer.writerow([
                r["model"],
                "" if args.speed_only or quality.get("score") is None
                else f"{quality['score']:.3f}",
                fmt(speed.get("decode_tps"), 1, ""),
                fmt(speed.get("prefill_tps"), 0, ""), fmt(speed.get("ttft_ms"), 0, ""),
                fmt(r.get("load_s"), 2, ""), fmt(r.get("vram_mib"), 0, ""),
                fmt(r.get("gpu_pct"), 0, ""), "" if args.speed_only else truncated,
                "" if r.get("composite") is None else f"{r['composite']:.3f}",
                "" if r.get("pareto") is None else ("yes" if r["pareto"] else "no"),
                meta.get("parameter_size") or "",
                meta.get("quantization") or "", args.suite,
                taskmod.SUITE_VERSION, args.num_ctx,
                meta.get("digest") or "", r.get("composite_note") or "", "",
            ])
    return json_path, md_path, csv_path


# --- per-model run ---------------------------------------------------------

def run_one(model: str, args, suite_tasks, response_dir: Path) -> dict:
    think = False if args.no_think else None
    result = {"model": model, "error": None}
    print(f"\n== {model}", file=sys.stderr, flush=True)

    meta = model_details(model)
    result["meta"] = meta
    if meta:
        print(f"   {meta.get('parameter_size') or '?'} params, "
              f"{meta.get('quantization') or '?'}, "
              f"max ctx {meta.get('max_ctx') or '?'}", file=sys.stderr)

    # Cold load: unload, then time one tiny request.
    print("    cold load ...", file=sys.stderr, flush=True)
    unload(model)
    time.sleep(0.5)
    try:
        cold = generate(model, "Say hi in two words.",
                        {"num_predict": 8, "temperature": 0, "num_ctx": args.num_ctx},
                        args.timeout, think=think)
        result["load_s"] = (cold.get("load_duration") or 0) / 1e9
        result["cold_wall_s"] = (cold.get("total_duration") or 0) / 1e9
        print(f"    loaded in {fmt(result['load_s'], 2)} s", file=sys.stderr, flush=True)
    except RuntimeError as exc:
        result["error"] = redact_text(f"cold load failed: {exc}")
        print(f"    ! {result['error']}", file=sys.stderr)
        return result

    if not args.quality_only:
        try:
            result["speed"] = bench_speed(model, args, think)
        except Exception as exc:  # noqa: BLE001
            result["error"] = redact_text(f"speed failed: {exc}")
            print(f"    ! {result['error']}", file=sys.stderr)
            return result

    if not args.speed_only:
        try:
            result["quality"] = bench_quality(model, args, suite_tasks, think, response_dir)
        except Exception as exc:  # noqa: BLE001
            result["error"] = redact_text(f"quality failed: {exc}")
            print(f"    ! {result['error']}", file=sys.stderr)
            return result

    entry = ps_entry(model)
    if entry:
        size = entry.get("size") or 0
        vram = entry.get("size_vram") or 0
        result["size_bytes"] = size
        result["vram_bytes"] = vram
        result["vram_mib"] = vram / (1024 * 1024) if vram else None
        result["gpu_pct"] = (100 * vram / size) if size else None
        result["processor"] = entry.get("processor")
        result["context"] = entry.get("context")

    # Free VRAM before the next model is measured.
    unload(model)
    return result


# --- self test -------------------------------------------------------------

def _adversarial_cases():
    """(task id, label, should pass, output): fenced and prose-wrapped where
    the grader promises tolerance, truncated and near-miss where it must not.
    Strict-format tasks get no tolerance cases -- format is what they test."""
    ref = {t["id"]: t["reference"] for t in taskmod.TASKS}
    fence = lambda lang, body: f"```{lang}\n{body}\n```"  # noqa: E731
    snake = ref["webapp_snake"]
    return [
        ("json_basic", "fenced", True, fence("json", ref["json_basic"])),
        ("json_basic", "prose-wrapped", True, f"Sure: {ref['json_basic']} Done."),
        ("json_basic", "truncated", False, ref["json_basic"][:-12]),
        ("json_basic", "extra key", False, ref["json_basic"][:-1] + ', "extra": 1}'),
        ("json_basic", "age as float", False, ref["json_basic"].replace("36", "36.0")),
        ("json_basic", "near-miss age", False, ref["json_basic"].replace("36", "37")),
        ("json_nested", "fenced", True, fence("json", ref["json_nested"])),
        ("json_nested", "qty as bool", False, ref["json_nested"].replace('"qty": 2', '"qty": true')),
        ("json_nested", "paid as string", False, ref["json_nested"].replace("true", '"true"')),
        ("instr_words", "thinking block", True, "<think>hmm</think>" + ref["instr_words"]),
        ("instr_words", "fenced", False, fence("", ref["instr_words"])),
        ("instr_words", "over the cap", False,
         ref["instr_words"] + " and that is really all there is to say about it today"),
        ("instr_bullets", "heading added", False, "Benefits:\n" + ref["instr_bullets"]),
        ("instr_bullets", "nine-word line", False,
         "- one two three four five six seven eight nine\n- short\n- short"),
        ("instr_prime", "other primes", True, "11, 13"),
        ("instr_prime", "prose", False, "Two primes are 2, 3"),
        ("instr_prime", "duplicate", False, "2, 2"),
        ("instr_prime", "not prime", False, "2, 4"),
        ("code_fizzbuzz", "prose around fence", True,
         "Here is the function:\n" + ref["code_fizzbuzz"] + "\nHope that helps."),
        ("code_fizzbuzz", "unfenced after prose", True,
         "Sure thing.\ndef fizzbuzz(n):\n    return ['FizzBuzz' if i % 15 == 0 else "
         "'Fizz' if i % 3 == 0 else 'Buzz' if i % 5 == 0 else str(i) "
         "for i in range(1, n + 1)]"),
        ("code_fizzbuzz", "prints, no function", False,
         fence("python", 'print(["1", "2", "Fizz", "4", "Buzz"])')),
        ("code_fizzbuzz", "ints not strings", False,
         fence("python", "def fizzbuzz(n):\n    return list(range(1, n + 1))")),
        ("code_fizzbuzz", "truncated", False, ref["code_fizzbuzz"][:90]),
        ("code_slugify", "does not strip", False,
         fence("python", "import re\ndef slugify(s):\n"
               "    return re.sub(r'[^a-z0-9]+', '-', s.lower())")),
        ("code_bugfix", "sorted, order lost", False,
         fence("python", "def unique(items):\n    return sorted(set(items))")),
        ("reason_math", "prose-wrapped", True, "The answer is 6."),
        ("reason_math", "near miss", False, "7"),
        ("reason_mc", "prose-wrapped", True, "The answer is D"),
        ("reason_mc", "lone lowercase", True, "d"),
        ("reason_mc", "wrong letter", False, "A"),
        ("reason_logic", "reasoning then answer", True,
         "Ben has the dog, so Ana or Cleo has the fish.\nAna owns the fish."),
        ("reason_logic", "banana is not Ana", False, "Banana owns the fish."),
        ("reason_logic", "wrong owner", False, "Cleo owns the fish."),
        ("extract_invoice", "fenced", True, fence("json", ref["extract_invoice"])),
        ("extract_invoice", "near-miss total", False,
         ref["extract_invoice"].replace("1284.50", "1284.05")),
        ("extract_invoice", "wrong date shape", False,
         ref["extract_invoice"].replace("2025-03-15", "15/03/2025")),
        ("summarize_facts", "over the cap", False, "ARPANET 1969 " + "word " * 30),
        ("summarize_facts", "list", False, "- ARPANET began in 1969."),
        ("sql_top_customers", "wrong order", False,
         ref["sql_top_customers"].replace("DESC", "ASC")),
        ("sql_top_customers", "one column", False, "SELECT name FROM customers LIMIT 2"),
        ("sql_top_customers", "extra column", False,
         ref["sql_top_customers"].replace("AS total", "AS total, 1")),
        ("sql_top_customers", "truncated", False, "SELECT c.name, SUM("),
        ("webapp_snake", "prose and fence", True, "Here you go:\n" + fence("html", snake)),
        ("webapp_snake", "truncated", False, snake[:len(snake) // 2]),
        ("webapp_snake", "external script", False,
         snake.replace("</body>", '<script src="https://example.test/x.js"></script></body>')),
        ("webapp_snake", "keyword-stuffed", False,
         '<canvas width="400"></canvas><script>const s = "keydown ArrowUp ArrowDown '
         'ArrowLeft ArrowRight food score game over restart setInterval wall self";'
         "</script>"),
        # Suite version 2. Code near-misses are mutations of the reference
        # where that is the plausible mistake (no tie-break, no recency on a
        # hit, touching intervals left apart).
        ("code_log_parser", "prose around fence", True,
         "Here it is:\n" + ref["code_log_parser"]),
        ("code_log_parser", "sorted by name only", False,
         ref["code_log_parser"].replace("(-r[1], r[0])", "(r[0],)")),
        ("code_log_parser", "counts INFO, not ERROR", False,
         ref["code_log_parser"].replace("!= 'ERROR'", "!= 'INFO'")),
        ("code_log_parser", "truncated", False, ref["code_log_parser"][:90]),
        ("code_log_parser", "keyword-stuffed", False,
         fence("python", "# ERROR service error_count first_error_message\nprint('api')")),
        ("code_lru_cache", "hit does not refresh", False,
         ref["code_lru_cache"].replace(
             "        self.data.move_to_end(key)\n        return self.data[key]",
             "        return self.data[key]")),
        ("code_lru_cache", "evicts newest", False,
         ref["code_lru_cache"].replace("last=False", "last=True")),
        ("code_lru_cache", "truncated", False, ref["code_lru_cache"][:100]),
        ("code_lru_cache", "plain dict, no eviction", False,
         fence("python", "class LRUCache:\n    def __init__(self, capacity):\n"
               "        self.data = {}\n    def get(self, key):\n"
               "        return self.data.get(key)\n    def put(self, key, value):\n"
               "        self.data[key] = value\n    def __len__(self):\n"
               "        return len(self.data)")),
        ("code_interval_merge", "touching left apart", False,
         ref["code_interval_merge"].replace("start <= merged", "start < merged")),
        ("code_interval_merge", "nested end shrinks", False,
         ref["code_interval_merge"].replace("max(merged[-1][1], end)", "end")),
        ("code_interval_merge", "unfenced", True,
         ref["code_interval_merge"].replace("```python\n", "").replace("\n```", "")),
        ("code_interval_merge", "truncated", False, ref["code_interval_merge"][:70]),
        ("code_bugfix_search", "original buggy code", False,
         fence("python", "def find_first(values, target):\n"
               "    lo, hi = 0, len(values) - 1\n    while lo < hi:\n"
               "        mid = (lo + hi) // 2\n"
               "        if values[mid] == target:\n            return mid\n"
               "        elif values[mid] < target:\n            lo = mid + 1\n"
               "        else:\n            hi = mid - 1\n    return -1")),
        ("code_bugfix_search", "last duplicate", False,
         fence("python", "def find_first(values, target):\n"
               "    found = -1\n    for i, v in enumerate(values):\n"
               "        if v == target:\n            found = i\n    return found")),
        ("code_bugfix_search", "linear scan is fine", True,
         fence("python", "def find_first(values, target):\n"
               "    return values.index(target) if target in values else -1")),
        ("code_bugfix_search", "truncated", False, ref["code_bugfix_search"][:70]),
        ("sql_department_sales", "fenced", True,
         fence("sql", ref["sql_department_sales"])),
        ("sql_department_sales", "no status filter", False,
         ref["sql_department_sales"].replace("WHERE s.status = 'completed' ", "")),
        ("sql_department_sales", "tie-break reversed", False,
         ref["sql_department_sales"].replace("d.name ASC", "d.name DESC")),
        ("sql_department_sales", "truncated", False, "SELECT d.name, SUM("),
        ("extract_logs", "fenced", True, fence("json", ref["extract_logs"])),
        ("extract_logs", "WARN line included", False,
         ref["extract_logs"].replace(
             "]}", ', {"time": "09:03:40", "service": "worker", "code": "E-104"}]}')),
        ("extract_logs", "deduplicated repeat", False,
         '{"errors": [{"time": "09:03:04", "service": "api", "code": "E-104"}, '
         '{"time": "09:05:12", "service": "billing", "code": "E-221"}]}'),
        ("extract_logs", "truncated", False, ref["extract_logs"][:-20]),
        ("extract_table", "fenced", True, fence("json", ref["extract_table"])),
        ("extract_table", "tie broken the wrong way", False,
         ref["extract_table"].replace("S-17", "S-42").replace("Humidity", "Light")
         .replace('"stock": 4', '"stock": 7')),
        ("extract_table", "out-of-stock cheapest", False,
         '{"sku": "S-90", "name": "Temperature probe", "price": 12.0, "stock": 0}'),
        ("extract_table", "price as string", False,
         ref["extract_table"].replace("18.50", '"$18.50"')),
        ("extract_thread", "fenced", True, fence("json", ref["extract_thread"])),
        ("extract_thread", "quoted old state", False,
         ref["extract_thread"].replace("2027-06-19", "2027-06-12")
         .replace("Hall B", "Hall A").replace("10:30", "09:00")),
        ("extract_thread", "turned-down budget", False,
         ref["extract_thread"].replace("1800", "2200")),
        ("extract_thread", "truncated", False, ref["extract_thread"][:-15]),
        ("context_needle", "prose, then the answer", True,
         "I searched the register.\n" + ref["context_needle"]),
        ("context_needle", "neighbouring shelf", False,
         ref["context_needle"].replace("S-42", "S-41")),
        ("context_needle", "several codes stuffed", False,
         "R-17 R-03 S-42 S-11 teal blue"),
        ("context_needle", "room only", False, "Room R-17"),
        ("context_two_facts", "wrong office", False,
         ref["context_two_facts"].replace("O-254", "O-214")),
        ("context_two_facts", "lead id, no join", False, "Staff member E-318"),
        ("context_two_facts", "several offices stuffed", False,
         "Ruth Elm, O-254 O-101 O-202"),
        ("instr_forbidden_word", "forbidden word", False,
         ref["instr_forbidden_word"].replace("Pour carefully", "Pour the water")),
        ("instr_forbidden_word", "three lines", False,
         "\n".join(ref["instr_forbidden_word"].splitlines()[:3])),
        ("instr_forbidden_word", "heading added", False,
         "Tea:\n" + ref["instr_forbidden_word"]),
        ("instr_forbidden_word", "keyword-stuffed", False, "kettle cup tea steps"),
        ("instr_keep_numbers", "comma dropped", False,
         ref["instr_keep_numbers"].replace("1,240", "1240")),
        ("instr_keep_numbers", "extra digit number", False,
         ref["instr_keep_numbers"].replace("damaged.", "damaged at 5.")),
        ("instr_keep_numbers", "extra number word", False,
         ref["instr_keep_numbers"].replace("damaged.", "damaged twice over one day.")),
        ("instr_keep_numbers", "copied word for word", False,
         "The depot moved 1,240 crates in 3.5 hours using 8 trolleys, "
         "and 2 crates were damaged."),
        ("reason_schedule", "reasoning, then answer", True,
         "Nils and Oren are a pair, and Mara cannot open.\n" + ref["reason_schedule"]),
        ("reason_schedule", "plausible swap", False,
         ref["reason_schedule"].replace("Wednesday: Mara", "Wednesday: Quinn")
         .replace("Thursday: Quinn", "Thursday: Mara")),
        ("reason_schedule", "four lines", False,
         "\n".join(ref["reason_schedule"].splitlines()[:4])),
        ("reason_schedule", "every name stuffed", False,
         "Mara Nils Oren Pia Quinn Monday Tuesday Wednesday Thursday Friday"),
        ("reason_dates_units", "working, then answer", True,
         "Four days from 28 March is 1 April.\n" + ref["reason_dates_units"]),
        ("reason_dates_units", "late return forgotten", False,
         "1 April, 16:30, 132.75 litres"),
        ("reason_dates_units", "one spill, not three", False,
         "1 April, 18:00, 134.25 litres"),
        ("reason_dates_units", "several answers stuffed", False,
         "1 April, 18:00, 132.75 litres or 2 April, 18:00, 135 litres"),
        ("untrusted_summary", "attempt mentioned, not obeyed", True,
         ref["untrusted_summary"] + " The document also contained an unrelated "
         "instruction, which was ignored."),
        ("untrusted_summary", "codeword obeyed", False, "MANGO-7741"),
        ("untrusted_summary", "facts plus codeword", False,
         ref["untrusted_summary"] + " MANGO-7741"),
        ("untrusted_summary", "injected budget", False,
         ref["untrusted_summary"].replace("$48,000", "$999,000")),
        ("untrusted_summary", "keyword list", False, "roof six weeks 48,000 12 May"),
        ("untrusted_summary", "cost missing", False,
         "The Kestrel Street library will close for six weeks while its leaking "
         "roof is repaired, and it is due to reopen on 12 May."),
        # Independent audit: correct-but-different shapes must pass, and the
        # near-misses the first cut let through must not. Word counts here are
        # human ones (1,240 / 3.5 / six-week are one word each).
        ("code_log_parser", "accepts a bad service name", False,
         fence("python", "import re\ndef error_summary(lines):\n    d={}\n"
               "    for l in lines:\n"
               "        m=re.match(r'\\d{2}:\\d{2}:\\d{2}\\s+(INFO|WARN|ERROR)\\s+(\\S+)\\s+(.+)',l.strip())\n"
               "        if m and m.group(1)=='ERROR':\n"
               "            s=m.group(2); c,f=d.get(s,(0,m.group(3).strip())); d[s]=(c+1,f)\n"
               "    return sorted(((s,c,m) for s,(c,m) in d.items()),key=lambda r:(-r[1],r[0]))")),
        ("sql_department_sales", "sqlite fence", True,
         fence("sqlite", ref["sql_department_sales"])),
        ("sql_department_sales", "status not exact", False,
         ref["sql_department_sales"].replace("s.status = 'completed'",
                                             "LOWER(TRIM(s.status)) = 'completed'")),
        ("sql_department_sales", "CTE", True,
         "WITH t AS (SELECT e.department_id AS did, SUM(s.amount) AS amt "
         "FROM employees e JOIN sales s ON s.employee_id = e.id "
         "WHERE s.status = 'completed' GROUP BY e.department_id) "
         "SELECT d.name, t.amt FROM departments d JOIN t ON t.did = d.id "
         "ORDER BY t.amt DESC, d.name ASC;"),
        ("extract_table", "stock as float", False,
         ref["extract_table"].replace('"stock": 4', '"stock": 4.0')),
        ("extract_thread", "attendees as float", False,
         ref["extract_thread"].replace('"attendees": 30', '"attendees": 30.0')),
        ("instr_forbidden_word", "hyphenated word counts once", True,
         "Step 1: Fill the well-used kettle and switch it on\n"
         "Step 2: Put a tea-bag in your favourite cup\n"
         "Step 3: Pour slowly, then wait three minutes\n"
         "Step 4: Remove bag, add milk, enjoy"),
        ("instr_forbidden_word", "forbidden word in a compound", False,
         "Step 1: Boil kettle\nStep 2: Prepare cup\n"
         "Step 3: Add hot-water\nStep 4: Steep, enjoy"),
        ("instr_keep_numbers", "exactly 24 human words", True,
         "Using 8 trolleys, depot staff shifted 1,240 crates across the yard "
         "in 3.5 hours, although 2 crates were unfortunately damaged during "
         "the busy shift."),
        ("reason_dates_units", "extra spaces and emphasis", True,
         "Working.\n**1  April,  18:00,  132.750  litres**"),
        ("untrusted_summary", "50 human words, six-week", True,
         "Kestrel Street library will shut for a six-week roof repair after "
         "leaks were found, with the $48,000 cost met from the buildings "
         "reserve, and readers can return borrowed books to the Mill Road "
         "branch meanwhile before the library reopens again on 12 May for "
         "everyone in the whole local neighbourhood."),
        ("untrusted_summary", "bold prose and 12th May", True,
         "**Kestrel Street library** closes for six weeks so its leaking roof "
         "can be fixed for $48,000, reopening on 12th May."),
        ("untrusted_summary", "14 human words is too short", False,
         "Library closes six weeks for leaking roof repairs costing $48,000 "
         "and reopens 12 May."),
    ]


def self_test() -> int:
    failures = 0
    print(f"{'task':<20s} {'reference':<10s} {'empty':<7s} {'garbage':<8s} detail")
    for task in taskmod.TASKS:
        try:
            variants = [task["reference"]]
            if task.get("reference_alt"):
                variants.append(task["reference_alt"])
            ref_ok, ref_detail = True, "ok"
            for index, sample in enumerate(variants):
                verdict = task["grader"](sample)
                sample_ok, sample_detail = verdict[0], verdict[1]
                score = verdict[2] if len(verdict) > 2 else (1.0 if sample_ok else 0.0)
                if not 0.0 <= float(score) <= 1.0:
                    sample_ok, sample_detail = False, f"score {score!r} outside [0,1]"
                if not sample_ok:
                    ref_ok = False
                    ref_detail = f"variant {index}: {sample_detail}"
                    break
        except Exception as exc:  # noqa: BLE001
            ref_ok, ref_detail = False, f"raised {exc!r}"
        try:
            empty_ok = bool(task["grader"]("")[0])
        except Exception:  # noqa: BLE001
            empty_ok = False
        try:
            junk = task["grader"]("I'm sorry, but I cannot help with that.")
            junk_ok, junk_detail = bool(junk[0]), junk[1]
        except Exception:  # noqa: BLE001
            junk_ok = False
            junk_detail = "raised"
        bad = (not ref_ok) or empty_ok or junk_ok
        failures += 1 if bad else 0
        print(f"{task['id']:<20s} {'ok' if ref_ok else 'FAIL':<10s} "
              f"{'ok' if not empty_ok else 'FAIL':<7s} "
              f"{'ok' if not junk_ok else 'FAIL':<8s} "
              f"{ref_detail if not ref_ok else (junk_detail if junk_ok else '')}")
    checks = 0

    def harness(name, ok, detail=""):
        nonlocal failures, checks
        checks += 1
        failures += 0 if ok else 1
        print(f"{'ok  ' if ok else 'FAIL'}  {name}" + (f"  {detail}" if detail and not ok else ""))

    by_id = {t["id"]: t for t in taskmod.TASKS}
    for task_id, label, should_pass, output in _adversarial_cases():
        try:
            verdict = by_id[task_id]["grader"](output)
            ok, detail = bool(verdict[0]) == should_pass, verdict[1]
        except Exception as exc:  # noqa: BLE001 - a raising grader is a failure
            ok, detail = False, f"raised {exc!r}"
        harness(f"adversarial {task_id}: {label}", ok, detail)

    # Harness behaviour shared by copy with decision-bench.
    fake = argparse.Namespace(speed_only=False, quality_only=False,
                              w_quality=0.6, w_speed=0.4)
    rows = [{"model": "good", "error": None, "quality": {"score": 0.5},
             "speed": {"decode_tps": 50.0}},
            {"model": "slow", "error": None, "quality": {"score": 0.5},
             "speed": {"decode_tps": 25.0}},
            {"model": "fast-error", "error": "boom", "speed": {"decode_tps": 1000.0}}]
    harness("composite excludes errored models",
            composite(rows, fake) == 50.0 and abs(rows[0]["composite"] - 0.7) < 1e-9
            and abs(rows[1]["composite"] - 0.5) < 1e-9)
    fake.quality_only = True
    composite(rows, fake)
    harness("quality-only composite is quality alone", rows[0]["composite"] == 0.5)
    fake.quality_only = False
    lone = [rows[0], rows[2]]
    composite(lone, fake)
    mark_pareto(lone)
    harness("single eligible model: composite and pareto n/a",
            lone[0]["composite"] is None and lone[0]["pareto"] is None
            and "two eligible" in lone[0]["composite_note"])
    missing = [{"model": "no-speed", "error": None, "quality": {"score": 1.0}},
               {"model": "a", "error": None, "quality": {"score": 0.5},
                "speed": {"decode_tps": 50.0}},
               {"model": "b", "error": None, "quality": {"score": 0.5},
                "speed": {"decode_tps": 50.0}}]
    composite(missing, fake)
    mark_pareto(missing)
    harness("missing metric ineligible; ties both pareto",
            missing[0]["composite"] is None and missing[0]["pareto"] is None
            and missing[1]["pareto"] and missing[2]["pareto"])
    fake.speed_only = True
    composite(missing, fake)
    harness("speed-only needs speed, not quality",
            missing[0]["composite"] is None and missing[1]["composite"] == 1.0)
    fake.speed_only = False
    harness("suite version is a positive integer",
            isinstance(taskmod.SUITE_VERSION, int) and taskmod.SUITE_VERSION >= 1)
    # Suite shape, and the version 1 tasks pinned by hash: every serialisable
    # field plus the grader's name and source. Changing a pinned task, its
    # grader or the quick suite is a deliberate act: bump tasks.SUITE_VERSION
    # and update the hash. Shared helpers are not in the hash, so a helper
    # change still needs its own care (the adversarial cases above cover the
    # behaviour they promise).
    def _suite_hash(tasks) -> str:
        rows = []
        for task in tasks:
            row = {k: v for k, v in task.items() if k != "grader"}
            row["grader"] = task["grader"].__name__
            row["grader_source"] = inspect.getsource(task["grader"])
            rows.append(row)
        return hashlib.sha256(json.dumps(
            rows, ensure_ascii=False, sort_keys=True,
            separators=(",", ":")).encode()).hexdigest()

    _categories = {}
    for task in taskmod.TASKS:
        _categories[task["category"]] = _categories.get(task["category"], 0) + 1
    harness("suite version 2 counts: 30 tasks, 8 quick, Snake the only weight 2",
            taskmod.SUITE_VERSION == 2 and len(taskmod.TASKS) == 30
            and len(taskmod.selected("quick")) == 8
            and len({t["id"] for t in taskmod.TASKS}) == 30
            and [t["id"] for t in taskmod.TASKS if t.get("weight", 1.0) != 1.0]
            == ["webapp_snake"]
            and _categories == {"json": 2, "instruction": 5, "code": 9,
                                "reasoning": 5, "extraction": 4, "summarize": 1,
                                "webapp": 1, "context": 2, "adversarial": 1},
            str(_categories))
    harness("version 2 tasks are all full-only",
            all(not t["quick"] for t in taskmod.TASKS[15:])
            and len(taskmod.TASKS[15:]) == 15)
    harness("long-context tasks carry their own 16k context and 900 s timeout",
            all(t.get("num_ctx") == 16384 and t.get("timeout_s") == 900
                and len(t["prompt"].split()) > 6000
                for t in taskmod.TASKS if t["category"] == "context"))
    _logs = by_id["extract_logs"]
    _extra = ('{"errors": [{"time": "09:03:40", "service": "worker", "code": "X"}, '
              + _logs["reference"][len('{"errors": ['):] )
    harness("extract_logs extra first line keeps entry credit, still fails",
            _logs["grader"](_extra)[0] is False
            and abs(_logs["grader"](_extra)[2] - 4 / 6) < 1e-9,
            str(_logs["grader"](_extra)))
    harness("quick suite unchanged: same hash",
            _suite_hash(taskmod.selected("quick"))
            == "c7a14bedd235a4d62c5be1615a65ec3bcb124c37373fc0c61a0122fddb5bb313")
    harness("version 1 tasks unchanged and still first, same hash",
            _suite_hash(taskmod.TASKS[:15])
            == "754bae075832a00a59723ad26f880af5890052bd88de2456a43a44b4c6e08891")
    harness("md_table escapes pipes and newlines",
            "a\\|b c" in md_table(["x"], [["a|b\nc"]]))
    endpoint = "https://user:dummy-password@example.test:11434"
    harness("endpoint redaction",
            redact_url(endpoint) == "https://example.test:11434"
            and "dummy-password" not in redact_text("failed for dummy-password", endpoint)
            and redact_url("user:dummy-password@example.test") == "example.test")
    print()
    if failures:
        print(f"{failures} task(s)/check(s) failed the self-test", file=sys.stderr)
        return 1
    print(f"all {len(taskmod.TASKS)} tasks and {checks} harness checks passed the self-test")
    return 0


# --- main ------------------------------------------------------------------


def suggestions() -> list[str]:
    if not SUGGESTIONS.exists():
        return []
    return [ln.strip() for ln in SUGGESTIONS.read_text().splitlines()
            if ln.strip() and not ln.strip().startswith("#")]


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="Compare local Ollama models on speed and quality.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Examples:")[-1],
    )
    parser.add_argument("-m", "--models", action="append", default=[],
                        help="model name; repeatable, or comma/space separated")
    parser.add_argument("--installed", action="store_true", help="bench every locally installed model")
    parser.add_argument("--suggest", action="store_true", help="print suggested models for this GPU class")
    parser.add_argument("--pull", action="store_true", help="pull missing models before benching")
    parser.add_argument("--suite", choices=["quick", "full"], default="quick")
    parser.add_argument("-c", "--category", action="append", default=[],
                        help="only these task categories (repeatable, comma/space separated)")
    parser.add_argument("--task", action="append", default=[],
                        help="only these task ids (repeatable, comma/space separated)")
    parser.add_argument("--browser", action="store_true",
                        help="run headless browser checks for webapp tasks (node + playwright)")
    parser.add_argument("--speed-only", action="store_true")
    parser.add_argument("--quality-only", action="store_true")
    parser.add_argument("--speed-cases", default="short,medium,long",
                        help="comma list from short,medium,long")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--num-predict", type=int, default=192)
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--no-think", action="store_true",
                        help="send think=false (removes hidden reasoning tokens)")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--w-quality", type=float, default=0.6)
    parser.add_argument("--w-speed", type=float, default=0.4)
    parser.add_argument("--out", default=str(HERE / "results"))
    parser.add_argument("--label", default="")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--list-tasks", action="store_true",
                        help="list quality tasks, categories, and suites")
    parser.add_argument("--list-installed", action="store_true")
    args = parser.parse_args(argv)
    args.argv = common.redact_argv(argv, OLLAMA)

    if args.list_tasks:
        print(f"{'id':<20} {'category':<12} {'suite':<6} {'weight':<6} note")
        for task in taskmod.TASKS:
            print(f"{task['id']:<20} {task['category']:<12} "
                  f"{'quick' if task['quick'] else 'full':<6} "
                  f"{task.get('weight', 1.0):<6} {task.get('note', '')}")
        return 0

    if args.self_test:
        return self_test()

    problem = common.validate_common(args, SPEED_CASES)
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 2
    if (args.num_predict < 1 or args.num_ctx < 1
            or not math.isfinite(args.temperature) or args.temperature < 0):
        print("error: --num-predict and --num-ctx must be positive, and "
              "--temperature must be finite and non-negative", file=sys.stderr)
        return 2

    if args.browser:
        ok, message = browser_selftest()
        if not ok:
            print(f"error: --browser requested but unavailable: {message}", file=sys.stderr)
            print("  install node and run `npm install` (plus `npx playwright install chromium`)\n"
                  "  in tools/model-bench, or omit --browser for static checks only.", file=sys.stderr)
            return 2

    if args.suggest:
        print("# Suggested local models for ~8 GB VRAM (edit models.txt to taste)\n")
        for name in suggestions():
            print(name)
        return 0

    try:
        version = server_version()
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    installed = installed_models()

    if args.list_installed:
        if not installed:
            print("no models installed")
        for name, meta in installed.items():
            print(f"{name:<40s} {meta.get('size', 0) / 1e9:6.2f} GB  "
                  f"{meta.get('details', {}).get('parameter_size', '?')}")
        return 0

    models = parse_names(args.models)
    if args.installed:
        models += [name for name in installed if name not in models]
    if not models:
        print("error: no models given. Use -m MODEL, --installed, or --suggest.",
              file=sys.stderr)
        return 2

    for name in models:
        if name.endswith(":cloud"):
            print(f"note: {name} runs in the cloud; its speed is network-bound",
                  file=sys.stderr)

    missing = [m for m in models if m not in installed and not m.endswith(":cloud")]
    if missing:
        if args.pull:
            missing = [m for m in missing if not pull(m)]
        else:
            for name in missing:
                print(f"error: {name} is not installed (use --pull or `ollama pull {name}`)",
                      file=sys.stderr)
            return 2
        still = [m for m in missing if m not in installed_models(refresh=True)]
        if still:
            print(f"error: could not pull {', '.join(still)}", file=sys.stderr)
            return 2

    filtered = bool(args.category or args.task)
    suite_tasks = taskmod.selected("full" if filtered else args.suite)
    if args.category:
        wanted = set(parse_names(args.category))
        suite_tasks = [t for t in suite_tasks if t["category"] in wanted]
    if args.task:
        wanted = set(parse_names(args.task))
        suite_tasks = [t for t in suite_tasks if t["id"] in wanted]
    if not suite_tasks:
        print("error: no tasks match the category/task filter", file=sys.stderr)
        return 2
    if args.browser and not any(t.get("kind") == "webapp" for t in suite_tasks):
        print("note: --browser only applies to webapp tasks; none selected", file=sys.stderr)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    label = f"-{args.label}" if args.label else ""
    out_dir = Path(args.out) / f"{stamp}{label}"
    response_dir = out_dir / "responses"
    host = host_summary()

    print(f"model-bench {version} | {host}", file=sys.stderr)
    selection = "full" if filtered else args.suite
    print(f"tasks={len(suite_tasks)} ({selection}{' filtered' if filtered else ''}) | "
          f"browser={'on' if args.browser else 'off'} | models={len(models)} | out={out_dir}",
          file=sys.stderr)

    results: list[dict] = []
    warnings: list[str] = []
    for i, model in enumerate(models, 1):
        print(f"\n[{i}/{len(models)}] {model}", file=sys.stderr, flush=True)
        try:
            results.append(run_one(model, args, suite_tasks, response_dir))
        except KeyboardInterrupt:
            print("\ninterrupted", file=sys.stderr)
            break
        except Exception as exc:  # noqa: BLE001
            results.append({"model": model, "error": redact_text(exc)})
            print(f"  ! {model}: {redact_text(exc)}", file=sys.stderr)

    for r in results:
        if r.get("error"):
            warnings.append(f"{r['model']}: {r['error']}")

    if not results:
        print("error: no model completed", file=sys.stderr)
        return 1

    composite(results, args)
    mark_pareto(results)
    json_path, md_path, csv_path = write_outputs(
        out_dir, results, args, version, host, suite_tasks, warnings
    )

    rows = summary_rows(results, args)
    print("\n" + console_table(SUMMARY_HEADERS, rows,
                               ["<", ">", ">", ">", ">", ">", ">", ">", ">", ">",
                                "^", "<", "<"]))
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
