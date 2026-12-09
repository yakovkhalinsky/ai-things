"""Refusal-direction ablation ("abliteration") for a decoder-only HF model.

    pip install torch transformers datasets accelerate [bitsandbytes]
    python abliterate.py <hf-model-id> <output-dir> [--4bit]

The method is small: refusal behaviour concentrates along one direction in the
residual stream. Measure it from contrasting prompts, then subtract it from the
matrices that write into the stream.

    r  = mean(h_harmful) - mean(h_harmless)      per layer, normalised
    W <- W - r (r^T W)                           o_proj, down_proj
    E <- E - (E r) r^T                           token embeddings

This is a teaching implementation. For a model you intend to keep, use Heretic
(pip install heretic-llm): it searches per-layer ablation strengths against
refusal-rate and KL-divergence objectives, and benchmarks better than the
one-shot version below.

Memory: the weights must fit in VRAM+RAM. On an 8 GB card pass --4bit (slower,
and editing 4-bit weights is approximate). If the model cannot run on the
machine, it cannot be abliterated there either.
"""

import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import BitsAndBytesConfig
except ImportError:  # older transformers
    BitsAndBytesConfig = None

MID = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-4B-Instruct-2507"
OUT = sys.argv[2] if len(sys.argv) > 2 else "./abliterated"
USE_4BIT = "--4bit" in sys.argv

from datasets import load_dataset  # noqa: E402  (after argv parsing for --help clarity)

tok = AutoTokenizer.from_pretrained(MID)
kwargs = {"torch_dtype": torch.bfloat16, "device_map": "auto"}
if USE_4BIT:
    if BitsAndBytesConfig is None:
        sys.exit("--4bit needs bitsandbytes and a recent transformers")
    kwargs["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16
    )
model = AutoModelForCausalLM.from_pretrained(MID, **kwargs).eval()


@torch.no_grad()
def mean_acts(prompts):
    """Mean residual-stream activation per layer, over prompts and positions."""
    acc = None
    for prompt in prompts:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(model.device)
        hidden = model(ids, output_hidden_states=True).hidden_states
        acts = torch.stack([h[0].float() for h in hidden]).mean(dim=1)  # [layers+1, d]
        acc = acts if acc is None else acc + acts
    return acc / len(prompts)


harmful = load_dataset("mlabonne/harmful_behaviors", split="train[:64]")["text"]
harmless = load_dataset("mlabonne/harmless_alpaca", split="train[:64]")["text"]

direction = mean_acts(harmful) - mean_acts(harmless)
direction = direction / direction.norm(dim=1, keepdim=True)  # [layers+1, hidden]

# hidden_states[i + 1] is the output of decoder layer i, i.e. the direction to
# remove from what that layer writes into the residual stream.
for i, layer in enumerate(model.model.layers):
    d = direction[i + 1].to(layer.self_attn.o_proj.weight.device)
    for weight in (layer.self_attn.o_proj.weight, layer.mlp.down_proj.weight):
        weight -= torch.outer(d, d @ weight.float()).to(weight.dtype)

embeddings = model.model.embed_tokens.weight
d0 = direction[0].to(embeddings.device)
embeddings -= torch.outer(d0 @ embeddings.float(), d0).to(embeddings.dtype)

model.save_pretrained(OUT)
tok.save_pretrained(OUT)
print(f"saved to {OUT}")
print("next: llama.cpp/convert_hf_to_gguf.py, then ollama create")
print("verify: refusal rate on held-out prompts AND a capability check -- ablation")
print("        that removes refusals but breaks reasoning is not a success")
