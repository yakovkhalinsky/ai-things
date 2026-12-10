#!/usr/bin/env python3
"""patch-chat-template.py — make a Qwen-style GGUF accept Claude Code's messages.

Claude Code sends its environment block as a system message *after* the first
user turn. Qwen3.5's chat template raises on that shape:

    Jinja Exception: System message must be at the beginning.

The template lives in the GGUF metadata, and Ollama's llamacpp runner renders it
directly; a TEMPLATE layer from `ollama create` is ignored. So the fix is a copy
of the GGUF with one branch rewritten, imported as a derived tag. This script
makes that copy in place without rewriting the tensors: the replacement is
padded/trimmed with Jinja-inert whitespace so the template string keeps its exact
byte length, and only that string is written back.

    ./patch-chat-template.py <source.gguf|model> <dest.gguf> [tag]

SOURCE may be a GGUF path or an Ollama model name. A model name is resolved via
`ollama show --modelfile`, which points at the blob Ollama already holds, so the
source GGUF does not need to still be on disk. With a model name the script also
writes <dest.gguf>.Modelfile (same SYSTEM and PARAMETER lines, FROM repointed),
so the next step is just `ollama create <tag> -f <dest.gguf>.Modelfile`.

Exit: 0 patched or already compatible, 1 error, 2 usage.
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import sys

# GGUF metadata is near the front, but follows the tokenizer arrays.
SCAN_WINDOW = 64 << 20
TEMPLATE_KEY = b"tokenizer.chat_template"
GUARD = "System message must be at the beginning"
# Qwen renders turns with these markers; refuse to guess for other families.
QWEN_MARKER = "<|im_start|>"


class PatchError(Exception):
    pass


def die(msg: str, code: int = 1):
    print(f"error: {msg}", file=sys.stderr)
    raise SystemExit(code)


def resolve_source(source: str) -> tuple[str, str | None]:
    """Return (gguf path, source model name or None)."""
    if os.path.isfile(source):
        return os.path.abspath(source), None

    if shutil.which("ollama") is None:
        die(f"{source} is not a file and ollama is not on PATH", 2)
    try:
        out = subprocess.run(
            ["ollama", "show", "--modelfile", source],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except subprocess.CalledProcessError as exc:
        die(f"ollama show --modelfile {source} failed: {exc.stderr.strip()}")

    froms = [
        line[len("FROM ") :].strip().strip('"')
        for line in out.splitlines()
        if line.startswith("FROM ")
    ]
    if not froms:
        die(f"{source}: no FROM line in `ollama show --modelfile`")
    path = froms[0]
    if not os.path.isfile(path):
        die(f"{source}: FROM points at {path}, which does not exist")
    return os.path.abspath(path), source


def find_template(fh) -> tuple[int, int, str]:
    """Return (value offset, byte length, text) for tokenizer.chat_template."""
    head = fh.read(SCAN_WINDOW)
    if head[:4] != b"GGUF":
        raise PatchError("not a GGUF file")
    version = struct.unpack_from("<I", head, 4)[0]
    if version < 2:
        raise PatchError(f"GGUF v{version} uses 32-bit string lengths; not supported")

    start = 0
    while True:
        key_at = head.find(TEMPLATE_KEY, start)
        if key_at < 0:
            raise PatchError(
                "no tokenizer.chat_template in the first "
                f"{SCAN_WINDOW >> 20} MiB of the metadata"
            )
        value_at = key_at + len(TEMPLATE_KEY)
        if value_at + 12 > len(head):
            raise PatchError("tokenizer.chat_template is at the scan-window edge")
        vtype = struct.unpack_from("<I", head, value_at)[0]
        if vtype == 8:  # string
            (length,) = struct.unpack_from("<Q", head, value_at + 4)
            text_at = value_at + 12
            if 0 < length < (8 << 20) and text_at + length <= len(head):
                raw = head[text_at : text_at + length]
                return text_at, length, raw.decode("utf-8")
        start = key_at + 1


def replace_guard(template: str) -> tuple[str, int]:
    """Rewrite the guard branch; return (patched, insertion offset)."""
    if GUARD not in template:
        raise PatchError("no guard found")  # caller reports it as compatible
    if QWEN_MARKER not in template:
        raise PatchError(
            "the template has the guard but no <|im_start|> markers; this script "
            "only knows Qwen-style templates"
        )

    lines = template.splitlines(keepends=True)
    for idx, line in enumerate(lines):
        if GUARD in line and "raise_exception" in line:
            indent = line[: len(line) - len(line.lstrip(" \t"))]
            eol = "\r\n" if line.endswith("\r\n") else "\n"
            # The enclosing `{%- if not loop.first %}` stays; only the raise is
            # replaced. A mid-conversation system message becomes a user turn.
            lines[idx] = (
                indent
                + "{{- '<|im_start|>user\\n' + content + '<|im_end|>' + '\\n' }}"
                + eol
            )
            insert_at = len("".join(lines[: idx + 1]))
            return "".join(lines), insert_at
    raise PatchError("guard text appears, but not on a raise_exception line")


def fit_length(patched: str, target: int, insert_at: int) -> str:
    """Make the encoded length exactly target using only bytes Jinja ignores.

    The GGUF length prefix counts UTF-8 bytes, so compare bytes, not characters;
    templates can contain non-ASCII text even when the branch being replaced is
    plain ASCII.
    """
    excess = len(patched.encode("utf-8")) - target
    if excess > 0:
        # A space directly before a trim marker is discarded by Jinja, so
        # removing one changes the source length but not the rendered prompt.
        for marker in (" {%-", " {{-"):
            if excess <= 0:
                break
            take = min(excess, patched.count(marker))
            if take:
                patched = patched.replace(marker, marker[1:], take)
                excess -= take
        if excess:
            raise PatchError(
                f"replacement is {excess} bytes too long and the template has no "
                "inert whitespace left to trim"
            )
    elif excess < 0:
        need = -excess
        if need >= 4:
            pad = "{#" + "p" * (need - 4) + "#}"
        else:
            pad = " " * need
        # Inserted between the emit and the enclosing `{%- endif %}`: a Jinja
        # comment (and trivia trimmed by the endif) never reaches the model.
        patched = patched[:insert_at] + pad + patched[insert_at:]
    got = len(patched.encode("utf-8"))
    if got != target:
        raise PatchError(f"could not preserve template length ({got} != {target})")
    return patched


def modelfile_for(source_model: str, dest: str) -> str | None:
    out = subprocess.run(
        ["ollama", "show", "--modelfile", source_model],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    lines = out.splitlines()
    result = []
    replaced = False
    skipping_template = False
    for line in lines:
        # The GGUF template is authoritative for this runner; carrying the
        # placeholder TEMPLATE line into a new build only muddies the record.
        if skipping_template:
            if '"""' in line:
                skipping_template = False
            continue
        if line.startswith("TEMPLATE "):
            if '"""' in line and line.count('"""') == 1:
                skipping_template = True
            continue
        if line.startswith("FROM ") and not replaced:
            result.append(f"FROM {dest}")
            replaced = True
            continue
        result.append(line)
    if not replaced:
        return None
    # Drop `ollama show`'s generated header; FROM is already repointed and the
    # old "# FROM <source>" line would be misleading.
    while result and (result[0].startswith("#") or result[0].strip() == ""):
        result.pop(0)
    header = [
        f"# Patched copy of {source_model}: a mid-conversation system message is",
        "# rendered as a user turn so Claude Code can drive the model.",
        "# Generated by patch-chat-template.py.",
        "",
    ]
    return "\n".join(header + result).rstrip() + "\n"


def main(argv: list[str]) -> int:
    if len(argv) not in (3, 4):
        print(f"usage: {argv[0]} <source.gguf|model> <dest.gguf> [tag]", file=sys.stderr)
        return 2
    source, dest = argv[1], argv[2]
    src_path, src_model = resolve_source(source)
    dest = os.path.abspath(dest)
    if os.path.exists(dest):
        die(f"refusing to overwrite {dest}")
    if dest == src_path:
        die("source and destination are the same file")

    with open(src_path, "rb") as fh:
        offset, length, template = find_template(fh)

    if GUARD not in template:
        print(f"compatible: {src_path}")
        print("  The template has no system-position guard; nothing to patch.")
        return 0

    try:
        patched, insert_at = replace_guard(template)
        patched = fit_length(patched, length, insert_at)
    except PatchError as exc:
        die(str(exc))
    if GUARD in patched:
        die("internal: guard still present after patching")

    try:
        shutil.copyfile(src_path, dest)
    except OSError as exc:
        die(f"cannot copy to {dest}: {exc.strerror or exc}")
    try:
        with open(dest, "r+b") as fh:
            fh.seek(offset)
            fh.write(patched.encode("utf-8"))
        with open(dest, "rb") as fh:
            fh.seek(offset)
            if fh.read(length) != patched.encode("utf-8"):
                raise PatchError("read-back of the patched template does not match")
    except OSError as exc:
        os.unlink(dest)
        die(f"cannot write {dest}: {exc.strerror or exc}")
    except PatchError as exc:
        os.unlink(dest)
        die(str(exc))

    print(f"patched: {dest}")
    print(f"  template {length} bytes, length unchanged; {os.path.getsize(dest)} bytes total")

    if src_model is None:
        print("  next: write a Modelfile with the original SYSTEM/PARAMETER lines:")
        print(f"    FROM {dest}")
        print("    PARAMETER num_ctx <same as the source model>")
        print("    ollama create <tag> -f Modelfile")
        return 0

    tag = argv[3] if len(argv) == 4 else ""
    if not tag:
        base = os.path.basename(src_model)
        name, _, ver = base.partition(":")
        tag = f"{name}-agent:{ver}" if ver else f"{name}-agent"

    try:
        modelfile = modelfile_for(src_model, dest)
    except subprocess.CalledProcessError as exc:
        modelfile = None
        print(f"warning: could not read the source Modelfile: {exc}", file=sys.stderr)

    if modelfile is None:
        print("  next: write a Modelfile with the original SYSTEM/PARAMETER lines:")
        print(f"    FROM {dest}")
        print(f"    ollama create {tag} -f Modelfile")
        return 0

    mf_path = dest + ".Modelfile"
    with open(mf_path, "w", encoding="utf-8") as fh:
        fh.write(modelfile)
    print(f"wrote: {mf_path} (FROM repointed, SYSTEM and PARAMETER lines kept)")

    num_ctx = None
    for line in modelfile.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == "PARAMETER" and parts[1] == "num_ctx":
            try:
                num_ctx = int(parts[2])
            except ValueError:
                pass
    if num_ctx is not None and num_ctx < 32768:
        print(
            f"warning: num_ctx is {num_ctx}; Claude Code's system prompt is roughly "
            "12-15k tokens."
        )
        print("         Raise it (32768 is a reasonable floor) if the model and RAM allow,"
              " or the first turn will be truncated.")

    print("  next:")
    print(f"    ollama create {tag} -f {mf_path}")
    print(f"    scripts/check-agent-compat.sh {tag}")
    print(f"    ol claude {tag}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
