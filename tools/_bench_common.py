"""Plumbing shared by model-bench and decision-bench. Nothing else.

In scope: the Ollama HTTP client, auth and URL redaction, median/CV,
console and markdown tables, host/environment provenance, name parsing,
and validation of the flags both tools have. See tools/BENCHES.md for the
contract.

Hard boundary: no tasks, graders, metrics, composite or Pareto logic,
report sections, CLI framework, or callbacks. If sharing something needs
callbacks or accessors, it stays duplicated in the tools on purpose.

Stdlib only, Python 3.10+. install.sh copies the whole repo, so both
benches can import this from a checkout or an installed wrapper; copying
one tool directory out of the repo by hand no longer works.
"""

from __future__ import annotations

import base64
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import urllib.error
import urllib.parse
import urllib.request


# --- redaction -------------------------------------------------------------

def redact_url(url: str) -> str:
    """An endpoint as it may appear in reports: never with userinfo."""
    has_scheme = "://" in url
    parts = urllib.parse.urlsplit(url if has_scheme else "//" + url)
    if not parts.username:
        return url
    host = parts.hostname or ""
    if ":" in host:  # IPv6
        host = f"[{host}]"
    netloc = host + (f":{parts.port}" if parts.port else "")
    redacted = urllib.parse.urlunsplit(parts._replace(netloc=netloc))
    return redacted if has_scheme else redacted.removeprefix("//")


def redact_text(text, url: str) -> str:
    """Scrub an endpoint password from text headed for a console or file,
    including a server error that echoes it back."""
    text = str(text)
    parts = urllib.parse.urlsplit(url)
    secrets = {parts.password, urllib.parse.unquote(parts.password or "")}
    if "@" in parts.netloc:
        secrets.add(parts.netloc.rsplit("@", 1)[0])
    for secret in sorted((x for x in secrets if x), key=len, reverse=True):
        text = text.replace(secret, "***")
    return text


def redact_argv(argv: list[str], url: str, host_flag: bool = False) -> list[str]:
    """Argv for provenance/reproduce: a --host is kept, its userinfo removed."""
    out, host_next = [], False
    for arg in argv:
        if host_next:
            out.append(redact_url(arg))
            host_next = False
        elif host_flag and arg == "--host":
            out.append(arg)
            host_next = True
        elif host_flag and arg.startswith("--host="):
            out.append("--host=" + redact_url(arg.removeprefix("--host=")))
        else:
            out.append(redact_text(arg, url))
    return out


# --- HTTP ------------------------------------------------------------------

class OllamaClient:
    """One endpoint, its tags cache, and its redaction rules.

    Real differences stay parameters, not forks: decision-bench sends
    OLLAMA_API_KEY as a bearer key and uses short best-effort metadata
    timeouts (cloud); model-bench sends no key and allows a local daemon
    that may be busy loading a model much longer.
    """

    def __init__(self, base_url: str, use_api_key: bool = False):
        self.base_url = base_url
        self.use_api_key = use_api_key
        self._tags: list[dict] | None = None

    def redact_text(self, text) -> str:
        return redact_text(text, self.base_url)

    def _headers(self) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.use_api_key:
            key = os.environ.get("OLLAMA_API_KEY")
            if key:
                headers["Authorization"] = f"Bearer {key}"
        return headers

    def request(self, path: str, data: bytes | None = None) -> urllib.request.Request:
        """A request to this endpoint. urllib cannot use URL userinfo
        itself, so strip it from the wire URL and send it as Basic auth,
        unless a bearer key already claimed the Authorization header."""
        url, headers = self.base_url + path, self._headers()
        parts = urllib.parse.urlsplit(url)
        if parts.username:
            url = redact_url(url)
            if "Authorization" not in headers:
                user = urllib.parse.unquote(parts.username)
                password = urllib.parse.unquote(parts.password or "")
                token = base64.b64encode(f"{user}:{password}".encode()).decode()
                headers["Authorization"] = f"Basic {token}"
        return urllib.request.Request(url, data=data, headers=headers)

    def _cannot_reach(self, exc) -> RuntimeError:
        reason = getattr(exc, "reason", exc)
        return RuntimeError(self.redact_text(
            f"cannot reach {redact_url(self.base_url)}: {reason}"))

    def api(self, path: str, payload: dict | None = None,
            timeout: float = 300) -> dict:
        data = json.dumps(payload).encode() if payload is not None else None
        try:
            with urllib.request.urlopen(self.request(path, data),
                                        timeout=timeout) as resp:
                body = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:1500]
            raise RuntimeError(self.redact_text(
                f"{path}: HTTP {exc.code}: {detail}")) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise self._cannot_reach(exc) from None
        try:
            parsed = json.loads(body or "{}")
        except json.JSONDecodeError:
            raise RuntimeError(self.redact_text(
                f"{path}: non-JSON response: {body[:300]!r}")) from None
        if not isinstance(parsed, dict):
            raise RuntimeError(f"{path}: response is not a JSON object")
        return parsed

    def preflight(self, strict: bool = False) -> str:
        """Check the endpoint is there before doing anything; return its
        version, or "?".

        GET /api/version. A network failure is fatal either way (callers
        exit 2, no report). strict=True (model-bench, a local daemon) makes
        any HTTP error fatal too. Otherwise (decision-bench) HTTP 401/403
        is fatal up front, but any other HTTP response means something
        answered - notably 404, since /api/version may not exist on Ollama
        Cloud - so the run proceeds and the model endpoints judge
        themselves; individual model failures still become ERROR rows.
        """
        if strict:
            return self.api("/api/version", timeout=10).get("version", "?")
        try:
            with urllib.request.urlopen(self.request("/api/version"),
                                        timeout=10) as resp:
                body = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise RuntimeError(
                    f"authentication failed at {redact_url(self.base_url)}: "
                    f"HTTP {exc.code} (check OLLAMA_API_KEY)") from None
            return "?"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise self._cannot_reach(exc) from None
        try:
            parsed = json.loads(body or "{}")
        except json.JSONDecodeError:
            return "?"
        return parsed.get("version") or "?" if isinstance(parsed, dict) else "?"

    def tags(self, timeout: float = 30, refresh: bool = False,
             best_effort: bool = False) -> list[dict]:
        if self._tags is None or refresh:
            try:
                self._tags = self.api("/api/tags", timeout=timeout).get("models", []) or []
            except RuntimeError:
                if not best_effort:
                    raise
                self._tags = []
        return self._tags

    def model_details(self, model: str, tags_timeout: float = 30,
                      show_timeout: float = 60, best_effort_tags: bool = False,
                      extra: bool = False) -> dict:
        """Digest and friends; the digest is kept even if /api/show fails.
        extra adds model-bench's licence and context_length fields."""
        meta: dict = {}
        wanted = {model, model + ":latest"}
        try:
            for entry in self.tags(timeout=tags_timeout,
                                   best_effort=best_effort_tags):
                if isinstance(entry, dict) and entry.get("name") in wanted:
                    meta["digest"] = entry.get("digest")
                    break
        except RuntimeError:
            pass
        try:
            info = self.api("/api/show", {"model": model}, timeout=show_timeout)
        except RuntimeError:
            return {k: v for k, v in meta.items() if v}
        details = info.get("details") or {}
        mi = info.get("model_info") or {}
        ctx = [v for k, v in mi.items()
               if k.endswith(".context_length") and isinstance(v, (int, float))]
        meta.setdefault("digest", None)
        meta.update({
            "family": details.get("family"),
            "parameter_size": details.get("parameter_size"),
            "quantization": details.get("quantization_level"),
            "format": details.get("format"),
            "max_ctx": int(max(ctx)) if ctx else None,
            "capabilities": info.get("capabilities") or [],
        })
        if extra:
            arch = mi.get("general.architecture", "")
            meta["context_length"] = mi.get(f"{arch}.context_length")
            meta["license"] = ((info.get("license") or "").splitlines()[0][:40]
                               if info.get("license") else None)
        return meta


# --- stats and tables --------------------------------------------------------

def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def cv(values):
    """Coefficient of variation in percent, or None with fewer than two values."""
    values = [v for v in values if v is not None]
    if len(values) < 2:
        return None
    mean = statistics.mean(values)
    return (statistics.stdev(values) / mean * 100.0) if mean else None


def minmax(values):
    values = [v for v in values if v is not None]
    return {"min": min(values) if values else None,
            "max": max(values) if values else None}


def fmt(value, digits=1, dash="-"):
    return dash if value is None else f"{value:.{digits}f}"


def console_table(headers, rows, aligns=None):
    aligns = aligns or ["<"] * len(headers)
    widths = [len(str(h)) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))
    line = "  ".join(f"{str(h):{aligns[i]}{widths[i]}}" for i, h in enumerate(headers))
    out = [line, "  ".join("-" * w for w in widths)]
    for row in rows:
        out.append("  ".join(f"{str(c):{aligns[i]}{widths[i]}}"
                              for i, c in enumerate(row)))
    return "\n".join(out)


def md_table(headers, rows, aligns=None):
    aligns = aligns or ["---"] * len(headers)

    def cell(value) -> str:
        return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")

    out = ["| " + " | ".join(cell(h) for h in headers) + " |",
           "| " + " | ".join(aligns) + " |"]
    for row in rows:
        out.append("| " + " | ".join(cell(c) for c in row) + " |")
    return "\n".join(out)


# --- provenance --------------------------------------------------------------

def host_summary() -> str:
    parts = [platform.node() or "?"]
    try:
        mem = None
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    mem = int(line.split()[1]) / (1024 * 1024)
                    break
        parts.append(f"{os.cpu_count()} vCPU")
        if mem:
            parts.append(f"{mem:.0f} GiB RAM")
    except OSError:
        pass
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                 "--format=csv,noheader"],
                capture_output=True, text=True, timeout=5,
            ).stdout.strip().splitlines()[0]
            parts.append(out)
            header = subprocess.run(
                ["nvidia-smi"], capture_output=True, text=True, timeout=5).stdout
            match = re.search(r"CUDA(?: UMD)? Version:\s*([0-9.]+)", header)
            if match:
                parts.append(f"CUDA {match.group(1)}")
        except (OSError, IndexError, subprocess.SubprocessError):
            pass
    return " | ".join(parts)


def ollama_env() -> dict:
    """Provenance environment, by allowlist: OLLAMA_API_KEY is never in it,
    and OLLAMA_HOST loses any userinfo."""
    return {key: (redact_url(os.environ[key]) if key == "OLLAMA_HOST"
                  else os.environ[key])
            for key in ("OLLAMA_HOST", "OLLAMA_NUM_PARALLEL",
                        "OLLAMA_MAX_LOADED_MODELS", "OLLAMA_FLASH_ATTENTION",
                        "OLLAMA_KV_CACHE_TYPE", "OLLAMA_GPU_OVERHEAD",
                        "OLLAMA_KEEP_ALIVE")
            if key in os.environ}


# --- names and common flags --------------------------------------------------

def parse_names(values: list[str]) -> list[str]:
    names: list[str] = []
    for value in values:
        for name in re.split(r"[,\s]+", value):
            if name and name not in names:
                names.append(name)
    return names


def validate_common(args, speed_cases) -> str | None:
    """The flags both benches have. Returns an error message, or None.
    Tool-specific numeric flags are checked by the tool, next to this."""
    if args.speed_only and args.quality_only:
        return "--speed-only and --quality-only contradict each other"
    cases = [c.strip() for c in args.speed_cases.split(",") if c.strip()]
    if not cases or any(c not in speed_cases for c in cases):
        return f"--speed-cases must be a subset of {','.join(speed_cases)}"
    if args.repeats < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        return "--repeats and --timeout must be positive"
    if (not math.isfinite(args.w_quality) or not math.isfinite(args.w_speed)
            or args.w_quality < 0 or args.w_speed < 0
            or args.w_quality + args.w_speed <= 0):
        return ("--w-quality and --w-speed must be finite, non-negative, "
                "and not both zero")
    return None
