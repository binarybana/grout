# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch",
#   "transformers @ git+https://github.com/huggingface/transformers@main",
#   "safetensors",
#   "numpy",
# ]
# ///
"""Reference dumps for grout's Inkling-2-Mini engine, produced by Hugging Face
transformers' own `Inkling2LoopForCausalLM` implementation.

Transformers dequantizes the NVFP4/MXFP8 experts to bf16 at load time (~50 GB),
which does not fit a 32 GB GPU. This script keeps everything else stock (the
weight renaming/conversion pipeline, the model forward, the loop schedule and
the cache) and only swaps the expert storage: the expert dequantize converters
are removed from the conversion mapping, the raw quantized expert tensors are
read from the checkpoint onto the GPU, and the expert forward dequantizes just
the experts each step hits, with the same arithmetic as
`Inkling2LoopDequantizeExperts` (but the exact fp32 per-expert `amax`).

Usage:
    uv run scripts/inkling_reference.py --model ../hf_models/inkling_2_mini \
        --prompt "Explain in one sentence why the sky is usually blue." \
        --out /tmp/inkling_ref.safetensors --steps 32

The output safetensors file holds `input_ids`, the greedy continuation
`greedy_ids`, last-position logits for the prompt (`prefill_logits`) and for
each greedy step (`step_logits`), and the hidden state after every applied
decoder layer during prefill (`hidden_states`, [num_applied + 1, T, H]).
"""

from __future__ import annotations

import argparse
import re

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from transformers import AutoConfig, AutoTokenizer
from transformers import conversion_mapping
from transformers.models.inkling2_loop import modeling_inkling2_loop as m

E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)

# (layer index, "gate_up" | "down") -> dict of raw tensors
STASH: dict[tuple[int, str], dict[str, torch.Tensor | None]] = {}
CHECKPOINT = None  # safe_open handle on the GPU
CHECKPOINT_KEYS: set[str] = set()


def _stash_experts(num_layers: int) -> None:
    """Read each layer's raw expert tensors straight from the checkpoint onto the GPU."""
    for layer in range(num_layers):
        for kind, name in (("gate_up", "w13"), ("down", "w2")):
            prefix = f"model.llm.layers.{layer}.mlp.experts.{name}_weight"
            raw = {"weight": CHECKPOINT.get_tensor(prefix), "scale": CHECKPOINT.get_tensor(prefix + "_scale")}
            is_nvfp4 = (prefix + "_amax") in CHECKPOINT_KEYS
            raw["amax"] = CHECKPOINT.get_tensor(prefix + "_amax").float() if is_nvfp4 else None
            raw["denominator"] = (
                CHECKPOINT.get_tensor(prefix + "_outer_scale_denominator").float() if is_nvfp4 else None
            )
            STASH[(layer, kind)] = raw


def _skip_expert_conversion() -> None:
    """Drop the expert dequantization converters from transformers' mapping.

    Without a quantizer the loader would cast every expert source to bf16 in
    host memory (and round the fp32 per-expert `amax`) before dequantizing to
    ~50 GB. With the converters gone the raw expert keys are simply unexpected
    and skipped; `_stash_experts` reads them instead.
    """
    mapping = conversion_mapping.get_checkpoint_conversion_mapping("inkling2_loop_text")
    kept = [
        t for t in mapping if not any("experts" in p for p in getattr(t, "_original_source_patterns", []))
    ]
    conversion_mapping.register_checkpoint_conversion_mapping("inkling2_loop_text", kept, overwrite=True)


DTYPE = torch.bfloat16


def _dequant_one(raw: dict, expert: int) -> torch.Tensor:
    """Dequantize one expert exactly like Inkling2LoopDequantizeExperts (fp32 math, model-dtype result)."""
    weight, scale = raw["weight"][expert], raw["scale"][expert].float()
    if raw["amax"] is None:  # MXFP8: power-of-two scale per 32 values
        values = weight.float().view(*scale.shape, 32) * torch.exp2(scale - 127)[..., None]
    else:  # NVFP4: two E2M1 codes per byte, low nibble first; fp8 scale per 16; per-expert factor
        lut = torch.tensor(E2M1_VALUES, device=weight.device)
        codes = weight.to(torch.uint8).long()
        values = torch.stack((lut[codes & 0xF], lut[codes >> 4]), dim=-1).view(*scale.shape, 16)
        values = values * scale[..., None] * (raw["amax"][expert] / raw["denominator"])
    return values.reshape(weight.shape[0], -1).to(DTYPE)


def _experts_init(self, config):
    torch.nn.Module.__init__(self)
    self.num_experts = config.n_routed_experts
    self.hidden_dim = config.hidden_size
    self.intermediate_dim = config.moe_intermediate_size
    self.gate_up_proj = torch.nn.Parameter(torch.empty(self.num_experts, 2, 1))
    self.down_proj = torch.nn.Parameter(torch.empty(self.num_experts, 2, 1))
    self.act_fn = m.Inkling2LoopSoftcappedSwiGLU(config)
    self.layer_idx = None


def _experts_forward(self, hidden_states, top_k_index, top_k_weights):
    final = torch.zeros_like(hidden_states, dtype=torch.float32)
    gate_up_raw, down_raw = STASH[(self.layer_idx, "gate_up")], STASH[(self.layer_idx, "down")]
    for expert in torch.unique(top_k_index).tolist():
        top_k_pos, token_idx = torch.where((top_k_index == expert).T)
        w13 = _dequant_one(gate_up_raw, expert)  # interleaved rows: gate_i, up_i
        gate_up = torch.cat([w13[0::2], w13[1::2]], dim=0)  # == transformers' Interleave(dim=1)
        w2 = _dequant_one(down_raw, expert)
        x = hidden_states[token_idx]
        h = self.act_fn(*F.linear(x, gate_up).chunk(2, dim=-1))
        h = F.linear(h, w2) * top_k_weights[token_idx, top_k_pos, None]
        final.index_add_(0, token_idx, h.to(final.dtype))
    return final.to(hidden_states.dtype)


def load_model(model_dir: str):
    global CHECKPOINT, CHECKPOINT_KEYS
    CHECKPOINT = safe_open(f"{model_dir}/model-00001-of-00001.safetensors", framework="pt", device="cuda")
    CHECKPOINT_KEYS = set(CHECKPOINT.keys())
    m.Inkling2LoopExperts.__init__ = _experts_init
    m.Inkling2LoopExperts.forward = _experts_forward
    _skip_expert_conversion()

    config = AutoConfig.from_pretrained(model_dir)
    text_config = config.get_text_config()
    if hasattr(config, "quantization_config"):
        delattr(config, "quantization_config")
    text_config.quantization_config = None
    # Load the ~4 GB of non-expert weights on the CPU, then move them to the GPU.
    model = m.Inkling2LoopForCausalLM.from_pretrained(model_dir, config=text_config, dtype=DTYPE)
    model.to("cuda")
    _stash_experts(len(model.model.layers))
    for idx, layer in enumerate(model.model.layers):
        layer.mlp.experts.layer_idx = idx
    missing = [k for k in ((i, kind) for i in range(len(model.model.layers)) for kind in ("gate_up", "down")) if k not in STASH]
    if missing:
        raise RuntimeError(f"expert tensors were not stashed for {missing}")
    model.eval()
    return model


def build_prompt(tokenizer, prompt: str, raw: bool) -> list[int]:
    if raw:
        return tokenizer(prompt, add_special_tokens=False)["input_ids"]
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True)[
        "input_ids"
    ]


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prompt")
    group.add_argument("--prompt-file", help="read the prompt from a UTF-8 file (for long-context checks)")
    parser.add_argument("--raw-prompt", action="store_true")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--dtype",
        choices=["bfloat16", "float32"],
        default="bfloat16",
        help="model dtype; float32 gives a tighter reference for checking grout's f32 activations",
    )
    args = parser.parse_args()
    global DTYPE
    DTYPE = getattr(torch, args.dtype)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = load_model(args.model)
    prompt = args.prompt if args.prompt is not None else open(args.prompt_file, encoding="utf-8").read()
    ids = build_prompt(tokenizer, prompt, args.raw_prompt)
    print(f"prompt tokens ({len(ids)}): {ids if len(ids) <= 64 else str(ids[:32]) + ' ...'}")

    input_ids = torch.tensor([ids], device="cuda")
    out = model(input_ids=input_ids, use_cache=True, output_hidden_states=True)
    cache = out.cache if hasattr(out, "cache") else out.past_key_values
    hidden = torch.stack([h[0].float() for h in out.hidden_states]).cpu()
    prefill_logits = out.logits[0, -1].float().cpu()

    greedy, step_logits = [], []
    next_id = int(prefill_logits.argmax())
    for _ in range(args.steps):
        greedy.append(next_id)
        out = model(input_ids=torch.tensor([[next_id]], device="cuda"), cache=cache, use_cache=True)
        cache = out.cache if hasattr(out, "cache") else out.past_key_values
        logits = out.logits[0, -1].float().cpu()
        step_logits.append(logits)
        next_id = int(logits.argmax())

    print("greedy:", greedy)
    print("text:", repr(tokenizer.decode(greedy)))
    save_file(
        {
            "input_ids": torch.tensor(ids, dtype=torch.int64),
            "greedy_ids": torch.tensor(greedy, dtype=torch.int64),
            "prefill_logits": prefill_logits.contiguous(),
            "step_logits": torch.stack(step_logits).contiguous(),
            "hidden_states": hidden.contiguous(),
        },
        args.out,
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
