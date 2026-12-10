---
name: llm-lab
title: Local LLM lab
description: Decide which local model to run on a given machine, install it into Ollama correctly, and abliterate it when no uncensored build exists. Use when picking a local model, when a model is too slow or does not fit in RAM, when importing a GGUF from Hugging Face, or when the user asks about abliteration, uncensored local models, or quantisation tradeoffs.
version: 1.1.0
tags: [ollama, local-llm, quantization, moe, abliteration, gguf]
harness: claude-code
tools:
  discoverable: true
  list:
    - Bash
    - Read
    - Write
    - WebFetch
---

# Local LLM lab

Use this skill when the question is *"which local model should I run, and how do I install
it without wasting an evening?"* — not *"which model scores higher on a benchmark"* (that
is `model-bench`).

## Step 1 — establish the envelope

Measure the machine before recommending anything:

```bash
# GPU + VRAM
nvidia-smi --query-gpu=name,memory.total --format=csv
# RAM (bytes)
grep MemTotal /proc/meminfo        # Linux/WSL
systeminfo | grep -i "Total Physical Memory"   # Windows
# Is Ollama present, and can it pull?
ollama --version && ollama list
```

Then apply the rule that decides almost every outcome:

- **≤ 40 GB quantised file** — comfortable on a 64 GB machine, fully or mostly resident.
- **40–55 GB** — fit is marginal; expect 5–8 tok/s and RAM pressure.
- **> 55 GB** — does not fit. It will page from disk at 1–2 tok/s, or refuse to load.
- **Scale down proportionally** for 32 GB / 16 GB machines; the file size, not the
  parameter count, is what you are budgeting.

Also check the **active** parameter count. A MoE model with 3B active reads a small
fraction of its file per token and decodes near 8B-dense speed. At equal file size,
prefer MoE with 3–6B active over dense.

Do not recommend a model you have not sized. "It's only 35B" is not a size.

## Step 2 — vet the candidate before downloading

Four API calls, no auth needed:

```bash
# is there an unofficial/abliterated build?
curl -s "https://huggingface.co/api/models?search=<name>&filter=gguf"
# params and architecture
curl -s "https://huggingface.co/api/models/<repo>" | jq '{arch: .config.architectures, params: .safetensors.total}'
# actual file sizes (sum the .gguf siblings)
curl -s "https://huggingface.co/api/models/<repo>?blobs=true" | jq '[.siblings[] | select(.rfilename|endswith(".gguf")) | {f: .rfilename, gb: (.size/1e9|floor)}]'
# does Ollama support the architecture?
curl -s "https://ollama.com/library?q=<name>" | grep -o '<h2[^>]*>[^<]*</h2>'
```

Report back: total size of the smallest usable quant, whether it is **single-file or
sharded**, and whether the architecture is supported by the installed Ollama.

**Sharded GGUF cannot be pulled by Ollama.** `ollama pull hf.co/...` fails with HTTP 400
(*"does not yet support pulling sharded GGUF"*). Either pick a single-file repo, or merge:
`llama-gguf-split --merge <first-shard> merged.gguf`, then `ollama create`.

If the only Ollama tag for that family ends in `-mlx`, GGUF support may not exist yet.
Compare the installed Ollama version against llama.cpp's merge date for that architecture.

## Step 3 — install

```bash
curl -L -C - --retry 10 --retry-all-errors \
  -o "$HOME/models/model-Q4_K_M.gguf" \
  "https://huggingface.co/<repo>/resolve/main/model-Q4_K_M.gguf?download=true"
```

Then a Modelfile (see `recipes/`) and `ollama create`. Always set `num_ctx` explicitly —
defaults are conservative and a small window shows up as the model "forgetting" mid-task.
For an agent harness such as Claude Code, 32768 is a practical floor: its system prompt is
already 12–15k tokens.

After creating, **delete the source GGUF**: `ollama create` copies into the
content-addressed blob store, which is then authoritative. Confirm with
`ollama show <model> --modelfile`.

## Step 4 — verify, don't assume

1. Does it load and answer? `ollama run <model> --think=false "Reply with OK"`
2. Throughput: `ollama run <model> --think=false --verbose "Write 100 words about X"`
3. Coherence: ask for a small function and check it is valid code.
4. If it will drive an agent harness (Claude Code via `ol`), check the message shape that
   harness sends: `scripts/check-agent-compat.sh <model>`. Passing `ollama run` proves
   nothing here — see the pitfall below. Add `--probe` to test the runner rather than just
   the template text.
5. Prefer `model-bench` for a comparable speed-vs-quality read against other local models.

Report load time, decode tok/s, and the CPU/GPU split (`ollama ps`). For an agent harness
also report **prompt-eval** tok/s: Claude Code sends a 12–15k-token system prompt, so a
model that decodes at 10 tok/s can still spend 15–20 minutes on its first reply when
prompt-eval runs at 13 tok/s. If decode is under ~5 tok/s, or prompt-eval makes the first
turn unworkable, the model is too big for the machine — say so and recommend the next size
down rather than tuning flags.

## Pitfalls that look like model problems but are not

- **Answers in `ollama run`, 500s under Claude Code.** Claude Code sends its environment
  block as a `system` message *after* the first user turn, and some GGUF templates (the
  Qwen3.5 family among them) only allow system first:
  `Jinja Exception: System message must be at the beginning.` Ollama's `llamacpp` runner
  renders the GGUF's own template and ignores `TEMPLATE` layers from `ollama create`, so a
  Modelfile override does not fix it. Check with `scripts/check-agent-compat.sh <model>`;
  then `scripts/patch-chat-template.py <source.gguf|model> <dest.gguf>` and launch the
  derived tag. See "Agent harnesses" in the README.
- **Scratchpad leaking into answers.** Custom GGUF imports do not declare thinking
  capability, so reasoning prints inline. Pass `--think=false` / `"think": false`. The text
  is real reasoning, not corruption.
- **Vision missing.** Needs a second `FROM` line with the `mmproj` projector. The weights
  layer is shared, so vision costs only the projector.
- **Slow first prompt, fast afterwards.** That is cold load from disk (30 GB ≈ 20–30 s).
  Suggest `OLLAMA_KEEP_ALIVE=30m`.
- **"It fits but swaps."** File size + OS overhead + context KV cache is the real budget.
  Reduce `num_ctx` before blaming the model.
- **"My model disappeared" is usually a routing bug, not data loss.** If Ollama also runs
  inside WSL, `wslrelay.exe` binds `127.0.0.1:11434` on the Windows side and shadows the
  Windows server (which listens on `::`). The CLI then queries the Linux server and lists
  *its* models. Diagnose before rebuilding anything: compare
  `(Invoke-RestMethod http://127.0.0.1:11434/api/version).version` with
  `ollama --version`, and check for two listeners with
  `Get-NetTCPConnection -LocalPort 11434`. The Windows server is still reachable at the WSL
  host IP and at `127.0.0.2`; freeing the port is `Stop-Process -Name wslrelay`, or give
  the Linux server `OLLAMA_HOST=127.0.0.1:11435` in a systemd drop-in. Always confirm the
  model exists on the right server before suggesting a re-download.

## Abliteration

When no uncensored build exists and the user wants one, be explicit about the order of
operations, because the memory requirement dominates:

1. **Can the model run here?** If no, it cannot be abliterated here either. Stop and say so.
2. **Use Heretic** for anything worth keeping — it optimises per-layer ablation strengths
   against refusal rate and KL divergence. `pip install heretic-llm`; set
   `quantization = "bnb_4bit"` and `max_memory` on small GPUs. Budget hours: a 27B dense
   model is 6–12 h on a laptop; a 180B MoE needs ~95 GB and a rented accelerator.
3. **The DIY version** (`scripts/abliterate.py`) is for understanding: difference of mean
   activations between harmful and harmless prompts gives a refusal direction per layer;
   subtract its component from `o_proj`, `down_proj`, and the embedding matrix.
4. **Verify the result**: refusal rate on a held-out prompt set, plus a general capability
   check — ablation that removes refusals but breaks reasoning is not a success.

Never present abliteration as making a model safe or unsafe; it removes a refusal
direction, and the model still has whatever other behaviour it was trained with.

## Attribution

Carry provenance into anything you publish: base model and licence, the ablation tool, and
the author of the quantisation. If you re-host someone's abliterated weights, credit them —
that is what makes the ecosystem work.
