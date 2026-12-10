# llm-lab

A runbook for **choosing, installing, and (if you must) abliterating** local models that
actually fit your machine — plus the two recipes that took the longest to get right.

`model-bench` answers *"is this model any good?"*. This answers the question before it:
*"which model should I be running at all, and how do I get it installed?"*

## Why a runbook instead of a model list

Model names rot in weeks. The rules that decide whether a release is usable on your
hardware do not. The whole method is one number and one checklist:

**The number.** A model is pleasant to run when the quantised file is **≤ ~40 GB** on a
64 GB machine. Above that it stops fitting beside the OS and starts paging from disk,
which costs roughly an order of magnitude in throughput.

Measured on a laptop (RTX 4060 8 GB, 64 GB DDR5, i7-12650H):

| Model | Params (total / active) | Quant | Decode | Verdict |
|---|---|---|---|---|
| Qwen4-35B-A3B | 56.8B / 3B | 36 GB | 22–26 tok/s | comfortable |
| Qwen3.8-Flash-Next (REAP-pruned) | 176.9B / 6B | 52.7 GB | 6.7 tok/s | page-thrashing |
| Qwen3.8-Flash-Next (stock) | 176.9B / 6B | 70 GB+ | — | does not fit |
| DeepSeek-V4.1-Flash | 763B | 129 GB (IQ2) | — | not local, ever |

**MoE beats dense at equal file size.** A 35B model with 3B active reads ~1.9 GB per
token, so it decodes near 8B-dense speed while knowing far more. Prefer MoE with 3–6B
active over a dense model of the same size.

## Checklist before downloading 30 GB

1. **Is there an unofficial build?** `https://huggingface.co/api/models?search=<name>&filter=gguf`
   — look for `abliterated`, `uncensored`, `heretic`, `reap`, `pruned`.
2. **Size:** `GET /api/models/<repo>` → `safetensors.total`, `config.architectures`.
3. **Smallest quant ≤ ~40 GB?** `GET /api/models/<repo>?blobs=true` → sum the `.gguf` files.
4. **Single file or sharded?** Ollama returns HTTP 400 for sharded repos
   (*"does not yet support pulling sharded GGUF"*). Sharded → merge with
   `llama-gguf-split --merge`, then `ollama create`.
5. **Architecture supported?** Check `https://ollama.com/library?q=<name>`. If the only
   tag is `-mlx`, GGUF support may not exist yet. Compare your Ollama version against
   llama.cpp's merge date for that arch.
6. **Licence.** Apache-2.0 / MIT → free to keep and share. Community licences → read
   before republishing.

## Install

```bash
curl -fsSL https://raw.githubusercontent.com/yakovkhalinsky/ai-things/main/install.sh | sh -s -- llm-lab
```

That links the skill into `~/.claude/skills/llm-lab` so Claude Code can apply the runbook,
and leaves the recipes and scripts in `~/.local/share/ai-things/tools/llm-lab`. Restart
Claude Code afterwards. `llm-lab` is also included in `all`.

## Recipes

`recipes/Modelfile` and `recipes/Modelfile.vision` are the two shapes that work. Copy,
replace the path, build:

```bash
ollama create my-model -f recipes/Modelfile
ollama run my-model --think=false
```

Two things in there are load-bearing:

- **Vision is a second `FROM` line** pointing at the `mmproj` projector. The weights layer
  is shared with the text-only model, so vision costs only the projector (~0.84 GB), even
  though `ollama list` shows the same total size twice.
- **`num_ctx` is set explicitly.** Defaults are conservative and a too-small window shows
  up as the model "forgetting" mid-task.

If the model will drive Claude Code, also run the agent check below before trusting it.

## Agent harnesses

An agent harness is a stricter consumer than `ollama run`: Claude Code sends its
environment block as a `system` message *after* the first user turn. Some GGUF chat
templates only allow system first — Qwen3.5's raises
`System message must be at the beginning` — so the model answers `ollama run` normally and
then returns HTTP 500 on every Claude Code turn.

Check before wiring one up:

```bash
scripts/check-agent-compat.sh my-model          # instant: inspect the template
scripts/check-agent-compat.sh my-model --probe  # real request; loads the model
```

If it fails, patch a copy and build a derived tag. The patch keeps the template's byte
length unchanged, so it edits the metadata string in place instead of rewriting 20 GB of
tensors:

```bash
scripts/patch-chat-template.py my-model ~/models/my-model-agent.gguf
# writes ~/models/my-model-agent.gguf.Modelfile: FROM repointed, SYSTEM and
# PARAMETER lines kept
ollama create my-model-agent -f ~/models/my-model-agent.gguf.Modelfile
scripts/check-agent-compat.sh my-model-agent
ol claude my-model-agent
```

Two things that are easy to miss:

- **Ollama's `llamacpp` runner ignores `TEMPLATE` layers.** A Modelfile with a corrected
  template does nothing; the runner renders the template stored in the GGUF metadata. That
  is why the fix is a patched GGUF imported as a derived tag, not a Modelfile.
- **`num_ctx` has to be large enough.** Claude Code's system prompt is 12–15k tokens; use
  at least 32768 or the first turn is truncated. `ol` exports the smaller of the
  architecture maximum and `num_ctx` as the Claude Code window.

The patched GGUF can be deleted after `ollama create` copies it into the blob store, the
same as any other source GGUF.

## Gotchas worth not rediscovering

- **A model can answer `ollama run` and still be unusable from Claude Code.** Agent
  harnesses send a system message after the first user turn; some templates reject that
  shape with HTTP 500. Run `scripts/check-agent-compat.sh <model>`, and see
  [Agent harnesses](#agent-harnesses) for the byte-preserving GGUF fix.
- **Thinking models leak their scratchpad** when imported from a GGUF. Custom imports do
  not declare thinking capability, so reasoning prints inline instead of in a separate
  field. Always pass `--think=false` (CLI) or `"think": false` (API). The scratchpad is
  genuine reasoning — it just isn't separated.
- **`ollama create` copies, not links.** The blob store is authoritative and
  content-addressed, so delete the source GGUF afterwards. Verify with
  `ollama show <model> --modelfile`.
- **Deduplication is real.** A vision variant of an installed model adds only the
  projector; a second `FROM` of the same weights adds nothing.
- **Cold load is expensive** (33 GB ≈ 20–30 s from an NVMe). Set `OLLAMA_KEEP_ALIVE=30m`
  so you are not paying it every prompt.
- **Windows binds `::`** even when `OLLAMA_HOST=127.0.0.1` is set — check with
  `Get-NetTCPConnection -LocalPort 11434` if LAN exposure matters.
- **WSL can steal `localhost:11434`.** With Ollama installed inside WSL as a systemd
  service, WSL's port relay (`wslrelay.exe`) binds `127.0.0.1:11434` on the Windows side
  and shadows the Windows server, which only listens on `::`. The symptom looks exactly
  like data loss: `ollama list` returns the *Linux* models, and your models appear to have
  vanished. Check `(Invoke-RestMethod http://127.0.0.1:11434/api/version).version` — the
  WSL build is usually a different version — and `Get-NetTCPConnection -LocalPort 11434`,
  which shows two listeners (`::` and `127.0.0.1`). Remedies, cheapest first:
  `Stop-Process -Name wslrelay` (frees the port until WSL starts a service again); give the
  Linux server its own port (`Environment="OLLAMA_HOST=127.0.0.1:11435"` in a systemd
  drop-in); `sudo systemctl disable --now ollama`; or set `localhostForwarding=false` in
  `.wslconfig` and `wsl --shutdown`. The Windows server is always reachable at the WSL
  host IP (`$(ip route | awk '/default/{print $3}')`) and at `127.0.0.2`, because its
  dual-stack socket accepts any local IPv4 address. Two servers, one GPU: never load a big
  model in both at once.

## Abliteration (when nobody has published an uncensored build)

Refusal behaviour in instruction-tuned models concentrates along a single direction in the
residual stream. Measure it with contrasting prompts, then subtract it from the weights
that write into the stream:

```
r = mean(harmful) - mean(harmless)          # per layer, normalised
W ← W − λ · r (rᵀ W)                        # o_proj, down_proj
E ← E − λ · (E r) rᵀ                        # token embeddings
```

`scripts/abliterate.py` is that, in ~60 lines. It is a teaching implementation.

For anything you intend to keep, use **Heretic** (`pip install heretic-llm`), which
searches per-layer ablation strengths against a refusal-rate and KL-divergence objective
and produces a measurably better model. The repository was archived in November 2026 but
2.1.0 installs and works. On ≤8 GB VRAM set `quantization = "bnb_4bit"` and `max_memory`
in its `config.toml`.

**The constraint that decides everything:** abliteration needs the weights in memory. If
the model cannot *run* on the machine, it cannot be abliterated there either. Apply the
40 GB rule first.

## Layout

```
tools/llm-lab/
├── SKILL.md              # the runbook as Claude Code applies it
├── recipes/
│   ├── Modelfile         # text build
│   └── Modelfile.vision  # weights + mmproj projector
└── scripts/
    ├── new-model.sh           # download a single-file GGUF, build, verify
    ├── check-agent-compat.sh  # can a model drive Claude Code?
    ├── patch-chat-template.py # byte-preserving GGUF template patch
    └── abliterate.py          # from-scratch refusal-direction ablation
```

## Provenance

- Method: Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction*
  (2024); Heretic by Philipp Emanuel Weidmann; projected and norm-preserving variants by
  Jim Lai (grimjim).
- Measured numbers: one laptop, one Ollama version, 2026-12. Treat them as orders of
  magnitude, not benchmarks — and re-measure with `model-bench`.
- The models named above are third-party: Qwen4-35B-A3B is Apache-2.0 (Alibaba);
  the Heretic ablation and REAP pruning are community work, credited in each model card.
