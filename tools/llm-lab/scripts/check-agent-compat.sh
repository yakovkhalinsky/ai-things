#!/bin/sh
# check-agent-compat.sh — can this Ollama model drive Claude Code?
#
#   ./check-agent-compat.sh <model> [--probe]
#
# Claude Code sends its environment block as a system message *after* the first
# user turn. A GGUF chat template that only allows system first — the Qwen3.5
# family does — answers `ollama run` normally but returns HTTP 500 on every
# Claude Code turn:
#
#   Jinja Exception: System message must be at the beginning.
#
# Static check (default): read the template from /api/show. Instant, no model
# load, no tokens. This is what new-model.sh runs after a build.
#
# --probe: send the real two-message request to the Anthropic-compatible
# endpoint. This proves the runner's behaviour rather than the template text,
# but it loads the model, so a 20 GB file can take a minute or more. Set
# PROBE_TIMEOUT (seconds, default 600) for a slower machine.
#
# Exit: 0 no known incompatibility, 1 incompatible, 2 usage/prerequisite error.

set -eu

usage() {
    printf '%s\n' "usage: $0 <model> [--probe]" >&2
    exit 2
}

MODEL="${1:-}"
[ -n "${MODEL}" ] || usage
PROBE=0
case "${2:-}" in
    "") ;;
    --probe) PROBE=1 ;;
    *) usage ;;
esac
[ "$#" -le 2 ] || usage

# A suggested derived tag: keep any :tag suffix, insert -agent before it.
case "${MODEL##*/}" in
    *:*) TAG="${MODEL%%:*}-agent:${MODEL##*:}" ;;
    *)   TAG="${MODEL}-agent" ;;
esac
# ...and a suggested filename, with namespace and tag stripped.
FILE="${MODEL##*/}"
FILE="${FILE%%:*}-agent.gguf"

BASE="${OLLAMA_HOST:-http://localhost:11434}"
case "${BASE}" in
    http://*|https://*) ;;
    *) BASE="http://${BASE}" ;;
esac
BASE="${BASE%/}"

command -v curl >/dev/null 2>&1 || {
    printf '%s\n' "error: curl is required" >&2
    exit 2
}

info="$(curl -sS --max-time 10 "${BASE}/api/show" \
    --data "$(printf '{"model":"%s"}' "${MODEL}")" 2>/dev/null)" || {
    printf '%s\n' "error: cannot reach ${BASE}/api/show" >&2
    exit 2
}
case "${info}" in
    *'"error":'*)
        printf 'error: %s\n' "${info}" >&2
        exit 2
        ;;
esac

incompatible() {
    cat >&2 <<EOF
incompatible: ${MODEL}
  The chat template rejects a system message after the first user turn, which is
  the shape Claude Code sends. Every turn will fail with HTTP 500:

    Jinja Exception: System message must be at the beginning.

  \`ollama run\` still answers, which is what makes this confusing.

  Fix: patch a copy of the GGUF and launch the derived tag. Ollama's llamacpp
  runner renders the GGUF's own template and ignores TEMPLATE layers from
  \`ollama create\`, so a Modelfile override does not work.

    scripts/patch-chat-template.py <source.gguf|model> ~/models/${FILE}
    # write a Modelfile that FROMs the patched file, with the same num_ctx
    ollama create ${TAG} -f Modelfile
    $0 ${TAG}

  Then launch ${TAG} instead of ${MODEL}.
EOF
    exit 1
}

case "${info}" in
    *"System message must be at the beginning"*) incompatible ;;
esac

# The guard phrase is absent. Distinguish "template checked" from "this model
# reports no template at all" (cloud models do not). Whitespace is stripped from
# a copy so this does not depend on whether the server minified its JSON.
compact="$(printf '%s' "${info}" | tr -d '[:space:]')"
case "${compact}" in
    *'"template":""'*|*'"template":null'*)
        printf '%s\n' "unknown: ${MODEL} reports no template; cannot check statically" >&2
        ;;
    *'"template":'*)
        [ "${PROBE}" = 1 ] || printf '%s\n' "compatible: ${MODEL} (template)"
        ;;
    *)
        printf '%s\n' "unknown: ${MODEL} returned no template field; cannot check statically" >&2
        ;;
esac

if [ "${PROBE}" = 1 ]; then
    payload="$(printf '{"model":"%s","system":"Be terse.","messages":[{"role":"user","content":"Say OK."},{"role":"system","content":"Environment: compatibility probe."}],"max_tokens":1,"stream":false}' "${MODEL}")"
    resp="$(curl -sS --max-time "${PROBE_TIMEOUT:-600}" "${BASE}/v1/messages" \
        -H 'Content-Type: application/json' \
        -H 'anthropic-version: 2023-06-01' \
        --data "${payload}" 2>/dev/null)" || {
        printf '%s\n' "error: probe request to ${BASE}/v1/messages failed" >&2
        exit 2
    }
    case "${resp}" in
        *"System message must be at the beginning"*) incompatible ;;
        *'"error":'*)
            printf 'error: probe returned: %s\n' "${resp}" >&2
            exit 2
            ;;
    esac
    printf '%s\n' "compatible: ${MODEL} (probe)"
fi

exit 0
