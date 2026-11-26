# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch",
#   "safetensors",
#   "numpy",
# ]
# ///
"""Plain-torch reference for Inkling-2-Mini's DSpark draft head (`mtp.safetensors`),
checked against a grout dump from `examples/inkling_mtp_dump.rs`.

transformers has no DSpark implementation; this follows vLLM's
`vllm/models/inkling2/nvidia/dspark.py` (+ `ops/dspark.py`, `speculator.py`) in
fp32 math. It is fed grout's own target taps, so it checks only the draft:
the context K/V, the block forward (`hN`), the base logits and the 7 sequential
Markov-head drafts.

Usage:
    cargo run --release --example inkling_mtp_dump -- ../hf_models/inkling_2_mini /tmp/mtp_dump.safetensors
    uv run scripts/inkling_dspark_reference.py --model ../hf_models/inkling_2_mini \
        --dump /tmp/mtp_dump.safetensors
"""

from __future__ import annotations

import argparse
import json
import math

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file


def rms(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y * w if w is not None else y


def rope(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    """neox RoPE on `[T, heads, D]` at positions `pos` `[T]` (fp64 angles)."""
    d = x.shape[-1]
    inv = theta ** (-torch.arange(0, d, 2, dtype=torch.float64, device=x.device) / d)
    ang = pos.to(torch.float64)[:, None] * inv[None, :]
    cos = ang.cos().to(x.dtype)[:, None, :]
    sin = ang.sin().to(x.dtype)[:, None, :]
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = args.device
    f32 = torch.float32

    cfg = json.load(open(f"{args.model}/config.json"))
    mc, tc = cfg["mtp_config"], cfg["text_config"]
    eps, theta = mc["rms_norm_eps"], mc["rope_theta"]
    H, nh, nkv, hd = mc["hidden_size"], mc["num_attention_heads"], mc["num_key_value_heads"], mc["head_dim"]
    window, rank = mc["sliding_window_size"], mc["markov_rank"]
    vocab = tc["unpadded_vocab_size"]
    cap = tc["final_logit_softcapping"]

    w = {k: v.to(dev, f32) for k, v in load_file(f"{args.model}/mtp.safetensors").items()}
    with safe_open(f"{args.model}/model-00001-of-00001.safetensors", "pt") as f:
        embed = f.get_tensor("model.llm.embed.weight").to(dev, f32)
        embed_norm = f.get_tensor("model.llm.embed_norm.weight").to(dev, f32)
        unembed = f.get_tensor("model.llm.unembed.weight")[:vocab].to(dev, f32)

    d = load_file(args.dump)
    taps = d["taps"].to(dev, f32)  # [4, n, H]
    n = taps.shape[1]
    anchor = int(d["anchor"][0])
    p = n
    alpha = torch.softmax(w["fuse_weight"], dim=-1)

    def mix(r: int, rows: torch.Tensor, norm_w: torch.Tensor) -> torch.Tensor:
        m = torch.einsum("j,jnh->nh", alpha[r], rows)
        return rms(m, norm_w, eps)

    # Context K/V for positions 0..n.
    ctx_pos = torch.arange(n, device=dev)
    ctx_kv = []
    for i in range(mc["num_hidden_layers"]):
        a = f"layers.{i}.self_attn"
        c = mix(i, taps, w[f"layers.{i}.dflare_norm.weight"])
        k = (c @ w[f"{a}.k_proj_ctx.weight"].T).view(n, nkv, hd)
        k = rope(rms(k, w[f"{a}.k_norm_ctx.weight"], eps), ctx_pos, theta)
        v = (c @ w[f"{a}.v_proj_ctx.weight"].T).view(n, nkv, hd)
        ctx_kv.append((k, v))

    # Block forward.
    blk = 8
    pos = torch.arange(p, p + blk, device=dev)
    x = w["mask_embed"].expand(blk, H).clone()
    x[0] = rms(embed[anchor], embed_norm, tc["rms_norm_eps"])
    for i in range(mc["num_hidden_layers"]):
        lp, a = f"layers.{i}", f"layers.{i}.self_attn"
        y = rms(x, w[f"{lp}.input_layernorm.weight"], eps)
        q = rope(rms((y @ w[f"{a}.q_proj.weight"].T).view(blk, nh, hd), w[f"{a}.q_norm.weight"], eps), pos, theta)
        k = rope(rms((y @ w[f"{a}.k_proj.weight"].T).view(blk, nkv, hd), w[f"{a}.k_norm.weight"], eps), pos, theta)
        v = (y @ w[f"{a}.v_proj.weight"].T).view(blk, nkv, hd)
        ck, cv = ctx_kv[i]
        start = max(0, p - window) if i in mc["local_layer_ids"] else 0
        keys = torch.cat([ck[start:p], k])  # [S, nkv, hd]
        vals = torch.cat([cv[start:p], v])
        g = nh // nkv
        keys = keys.repeat_interleave(g, dim=1)
        vals = vals.repeat_interleave(g, dim=1)
        s = torch.einsum("thd,shd->hts", q, keys) / math.sqrt(hd)
        o = torch.einsum("hts,shd->thd", s.softmax(-1), vals).reshape(blk, nh * hd)
        x = x + o @ w[f"{a}.o_proj.weight"].T
        z = rms(x, w[f"{lp}.post_attention_layernorm.weight"], eps)
        m = F.silu(z @ w[f"{lp}.mlp.gate_proj.weight"].T) * (z @ w[f"{lp}.mlp.up_proj.weight"].T)
        x = x + m @ w[f"{lp}.mlp.down_proj.weight"].T
    hn = rms(x, w["norm.weight"], eps)
    base = hn[1:] @ unembed.T

    # Markov head.
    mh = "markov_head"
    f_rnn = mix(3, taps[:, n - 1 : n], w[f"{mh}.dflare_norm.weight"])[0]
    wr, br = w[f"{mh}.rnn_proj.weight"], w[f"{mh}.rnn_proj.bias"]
    ctxr = br + torch.cat([hn[1:], f_rnn.expand(blk - 1, H)], dim=-1) @ wr[:, 2 * rank :].T
    w1 = w[f"{mh}.markov_w1.weight"]
    who, bho = w[f"{mh}.hidden_out.weight"], w[f"{mh}.hidden_out.bias"]

    def markov(forced: list[int] | None) -> tuple[list[int], list[float]]:
        state = torch.zeros(rank, device=dev)
        prev, out, margins = anchor, [], []
        for i in range(blk - 1):
            raw = ctxr[i] + wr[:, : 2 * rank] @ torch.cat([state, w1[prev]])
            gt, cand, o = raw.split(rank)
            gt = torch.sigmoid(gt)
            state = gt * state + (1 - gt) * torch.tanh(cand)
            lat = torch.tanh(o)
            logits = base[i] + unembed @ (who @ lat + bho)
            logits = cap * torch.tanh(logits / cap)
            top = logits.topk(2)
            margins.append((top.values[0] - top.values[1]).item())
            tok = int(top.indices[0])
            out.append(tok)
            prev = forced[i] if forced is not None else tok
        return out, margins

    ref, margins = markov(None)
    grout_drafts = d["drafts"].tolist()
    forced, fmargins = markov(grout_drafts)
    target = d["target"].tolist()

    g_hn = d["hn"].to(dev, f32)
    g_base = d["base_logits"].to(dev, f32)
    print(f"prompt tokens {n}, anchor {anchor}")
    print(f"hN rel err          {rel(g_hn, hn):.3e}")
    print(f"base logits rel err {rel(g_base, base):.3e}  (max abs {(g_base - base).abs().max().item():.3e})")
    print(f"base argmax agree   {(g_base.argmax(-1) == base.argmax(-1)).sum().item()}/{blk - 1}")
    print(f"reference drafts    {ref}")
    print(f"grout drafts        {grout_drafts}")
    print(f"forced-ref drafts   {forced}  (reference steps fed grout's previous tokens)")
    print(f"top-2 margins       {[round(m, 3) for m in fmargins]}")
    print(f"target greedy       {target}")
    acc = lambda dr: next((i for i, (a, b) in enumerate(zip(dr, target)) if a != b), len(target))
    print(f"accepted: reference {acc(ref)}, grout {acc(grout_drafts)}")
    agree = sum(a == b for a, b in zip(forced, grout_drafts))
    print(f"grout vs forced reference: {agree}/{blk - 1} drafts agree")


if __name__ == "__main__":
    main()
