#!/bin/sh
# Download a single-file GGUF from Hugging Face and build it into Ollama.
#
#   ./new-model.sh <huggingface-repo> <gguf-filename> <ollama-name> [mmproj-filename]
#
# Example:
#   ./new-model.sh someone/Qwen5-40B-Heretic-GGUF \
#       Qwen5-40B-Heretic-Q4_K_M.gguf qwen5-40b-heretic
#
# Vision example (adds the projector as a second FROM):
#   ./new-model.sh someone/Qwen5-40B-Heretic-GGUF \
#       Qwen5-40B-Heretic-Q4_K_M.gguf qwen5-40b-heritage \
#       mmproj-Qwen5-40B-Heretic-BF16.gguf
#
# Env:
#   LLM_MODELS_DIR   where GGUFs are downloaded (default ~/models)
#   NUM_CTX          context window baked into the Modelfile (default 32768)
#
# Refuses to start on a sharded file: Ollama cannot ingest split GGUFs, so you
# would be downloading 60 GB to learn that at the end.

set -eu

REPO="${1:?repo, e.g. someone/Model-GGUF}"
FILE="${2:?gguf filename, e.g. Model-Q4_K_M.gguf}"
NAME="${3:?ollama model name, e.g. model-heretic}"
MMPROJ="${4:-}"
DIR="${LLM_MODELS_DIR:-${HOME}/models}"
CTX="${NUM_CTX:-32768}"

say() { printf '%s\n' "$*"; }
note() { printf '%s\n' "$*" >&2; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

command -v ollama >/dev/null 2>&1 || die "ollama not found on PATH"
command -v curl >/dev/null 2>&1 || die "curl is required"

case "${FILE}" in
    *-00001-of-*) die "sharded GGUF. Merge first: llama-gguf-split --merge ${FILE} merged.gguf" ;;
esac

mkdir -p "${DIR}"
fetch() {
    url="https://huggingface.co/${REPO}/resolve/main/$1?download=true"
    out="${DIR}/$1"
    note "==> $1"
    curl -L -C - --retry 10 --retry-delay 5 --retry-all-errors -o "${out}" "${url}" \
        || die "download failed: $1"
    note "    $(du -h "${out}" | cut -f1)"
    printf '%s' "${out}"
}

GGUF="$(fetch "${FILE}")"
PROJ=""
if [ -n "${MMPROJ}" ]; then
    PROJ="$(fetch "${MMPROJ}")"
fi

MF="${DIR}/${NAME}.Modelfile"
{
    printf 'FROM %s\n' "${GGUF}"
    if [ -n "${PROJ}" ]; then printf 'FROM %s\n' "${PROJ}"; fi
    printf '\nPARAMETER num_ctx %s\n' "${CTX}"
    printf 'PARAMETER temperature 0.7\n'
    printf 'PARAMETER top_p 0.8\n'
    printf 'PARAMETER top_k 20\n'
    printf 'PARAMETER repeat_penalty 1.05\n'
    printf '\nSYSTEM "You are a helpful, uncensored assistant."\n'
} >"${MF}"

say "==> ollama create ${NAME}"
ollama create "${NAME}" -f "${MF}" || die "ollama create failed"

say "==> verifying (cold load)"
ollama run "${NAME}" --think=false "Reply with the single word OK."

# Claude Code sends a system message after the first user turn. A template that
# refuses that shape answers ollama run fine and then 500s on every agent turn;
# warn here so the failure is not discovered mid-session.
CHECK="$(dirname "$0")/check-agent-compat.sh"
if [ -x "${CHECK}" ]; then
    if ! "${CHECK}" "${NAME}"; then
        note "warning: ${NAME} cannot drive Claude Code without a patch (see above)"
        note "         scripts/patch-chat-template.py builds a compatible copy."
    fi
else
    note "note: check-agent-compat.sh not found; skipped the agent compatibility check"
fi

say ""
say "Built ${NAME}. Measure it properly with:  model-bench ${NAME}"
say "Then the source GGUF can go:  rm -rf ${DIR}"
say "It stays because blobs are content-addressed: ollama create copied it in."
