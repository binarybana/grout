# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch",
#   "transformers==5.26.0",
#   "safetensors",
#   "numpy",
#   "tokenizers",
# ]
# ///
"""Intrinsic numerical sensitivity of Qwen4-35B-A3B, measured in the fp32 reference (src/qwen4/NUMERICS.md).

Runs the per-layer streaming fp32 reference of `qwen4_reference.py` (workstream F, imported from
`--ref-scripts`) on the GPU, layer-major, with several *variants* of the residual stream in lockstep through
each layer (one layer load serves all variants):

  base       the emulated fp32 reference (TF32 off, deterministic MoE combine)
  base2      base again (determinism check: must be bit-identical to base)
  p6 / p4    base + Gaussian noise of relative size 1e-6 / 1e-4 (per token, rel-L2) on X after layer --pert-layer
  m16        f16 rounding of every block input m (attn and MoE halves), i.e. grout's activation format
  m16p6      m16 + the p6 perturbation (compared to m16: the grout-vs-grout analogue)
  *_fr       same, but MoE top-8 ids forced to base's (or m16's for m16p6_fr) per layer; QSA selection forced too
  bf16       bf16 rounding of every block input m
  m16rt      m16, and every half's router logits computed from the f32 m (routing never sees the rounding)

Per layer and half it records, for each variant vs its comparison run: per-token rel-L2 of X (median, mean,
p90), the number of tokens whose MoE top-8 set differs, QSA selection differences, and base's ranges.
At the end: KL(compare || variant) over the full vocab for every position, top-1 agreement; optionally the
base run as a KL reference file (`--save-ref`) and scored against an existing CPU reference (`--score-against`,
first T positions: the CPU-vs-GPU fp32 floor).

    gpu-run -m "qwen4 numerics" -M 10 -- uv run scripts/qwen4_sensitivity.py --tokens 2048 \
        --out ../hf_models/qwen4_ref/numerics/sens_wt2_2k.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn.functional as F
from torch import nn

DEV = torch.device("cuda")


def gpu_experts(ckpt, R, l: int, n_experts: int):
    """All 256 experts of layer l dequantized on the GPU: (gate_up [E,1024,2048], down [E,2048,512]) f32."""
    p = f"{R.PREFIX}layers.{l}.mlp.experts."
    if (p + "gate_up_proj") in ckpt:  # bf16 checkpoint
        return ckpt.f32(p + "gate_up_proj").to(DEV), ckpt.f32(p + "down_proj").to(DEV)
    e2m1 = R.E2M1.to(DEV)
    outs = []
    for proj in ("gate_proj", "up_proj", "down_proj"):
        w = torch.stack([ckpt.raw(f"{p}{e}.{proj}.weight") for e in range(n_experts)]).to(DEV)
        s = torch.stack([ckpt.raw(f"{p}{e}.{proj}.weight_scale") for e in range(n_experts)]).to(DEV).float()
        s2 = torch.stack([ckpt.raw(f"{p}{e}.{proj}.weight_scale_2").reshape(()) for e in range(n_experts)]).to(DEV).float()
        codes = w.long()
        vals = torch.stack((e2m1[codes & 0xF], e2m1[codes >> 4]), dim=-1).reshape(w.shape[0], w.shape[1], -1)
        vals = vals.reshape(w.shape[0], w.shape[1], -1, 16) * s[..., None] * s2[:, None, None, None]
        outs.append(vals.reshape(w.shape[0], w.shape[1], -1))
        del w, s, codes, vals
    return torch.cat(outs[:2], dim=1), outs[2]


def moe_forward(mlp, gu, dn, x, force_idx=None, router_x=None):
    """Stock SparseMoeBlock math (softmax over 256, top-8 by prob, renorm, shared expert with sigmoid gate), with
    a deterministic combine (per-slot buffer summed in slot order). Returns (y, top-8 ids)."""
    T, D = x.shape
    shared = mlp.shared_expert(x)
    logits = F.linear(x if router_x is None else router_x, mlp.gate.weight)
    probs = F.softmax(logits, dim=-1, dtype=torch.float)
    if force_idx is None:
        val, idx = torch.topk(probs, 8, dim=-1)
    else:
        idx = force_idx
        val = probs.gather(1, idx)
    val = val / val.sum(-1, keepdim=True)
    slots = torch.zeros(T, 8, D, device=x.device)
    order = idx.flatten().argsort(stable=True)
    flat_e = idx.flatten()[order]
    bounds = torch.searchsorted(flat_e, torch.arange(gu.shape[0] + 1, device=x.device)).tolist()
    for e in range(gu.shape[0]):
        a, b = bounds[e], bounds[e + 1]
        if a == b:
            continue
        sel = order[a:b]
        tok, pos = sel // 8, sel % 8
        g, u = F.linear(x[tok], gu[e]).chunk(2, dim=-1)
        h = F.linear(F.silu(g) * u, dn[e]) * val[tok, pos, None]
        slots[tok, pos] = h
    y = slots.sum(1) + torch.sigmoid(mlp.shared_expert_gate(x)) * shared
    return y, idx


def qsa_forward(m, R, attn, x, pe, force_groups=None, qchunk: int = 512):
    """`qwen4_reference.qsa_chunked` (stock QSA math, query-chunked), with optional forced top-k groups.
    x [T,2048]; returns (y [T,2048], groups [T,512] as picked, -1 = unavailable)."""
    hs = x[None]
    B, T, _ = hs.shape
    hd = attn.head_dim
    cos, sin = pe
    q, gate = torch.chunk(attn.q_proj(hs).view(B, T, -1, hd * 2), 2, dim=-1)
    gate = gate.reshape(B, T, -1)
    q = attn.q_norm(q.reshape(B, T, -1, hd)).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(hs).view(B, T, -1, hd)).transpose(1, 2)
    v = attn.v_proj(hs).view(B, T, -1, hd).transpose(1, 2)
    q, k = m.apply_rotary_pos_emb(q, k, cos, sin)
    ix = attn.indexer
    gs, budget = ix.compress_ratio, ix.token_budget
    qk = ix.index_qk_proj(hs)
    iq, ik = torch.split(qk, [ix.index_n_heads * ix.index_head_dim, ix.index_kv_heads * ix.index_head_dim], dim=-1)
    iq = ix.q_layernorm(iq.reshape(B, T, -1, ix.index_head_dim))
    iq = m.apply_rotary_pos_emb(iq, cos=cos, sin=sin, unsqueeze_dim=2)
    ik = ik.reshape(B, T, -1, ix.index_head_dim).squeeze(2)
    n_cand = (T + gs - 1) // gs
    G = T // gs
    pk = ix.k_layernorm(ik[:, : G * gs].reshape(B, G, gs, -1).float().mean(dim=2).to(ik.dtype))
    pk = m.apply_rotary_pos_emb(pk.unsqueeze(2), cos=cos[:, 0 : G * gs : gs], sin=sin[:, 0 : G * gs : gs], unsqueeze_dim=2).squeeze(2)
    kT = pk.transpose(-1, -2).float().unsqueeze(1)
    kr, vr = m.repeat_kv(k, attn.num_key_value_groups), m.repeat_kv(v, attn.num_key_value_groups)
    out = torch.empty(B, T, q.shape[1], hd, dtype=q.dtype, device=x.device)
    kk = budget // gs
    groups_all = torch.full((T, kk), -1, dtype=torch.long, device=x.device)
    offsets = torch.arange(gs, device=x.device)
    for t0 in range(0, T, qchunk):
        t1 = min(T, t0 + qchunk)
        counts = torch.arange(t0 + 1, t1 + 1, device=x.device)[None, :, None]
        complete = counts // gs
        if force_groups is None:
            s = torch.matmul(iq[:, t0:t1].float(), kT).relu().sum(dim=-2) / math.sqrt(ix.index_head_dim)
            if n_cand > G:
                s = F.pad(s, (0, n_cand - G), value=float("-inf"))
            s = s.masked_fill(torch.arange(n_cand, device=x.device) >= complete, float("-inf"))
            groups = m.select_topk_indices(s, kk)
        else:
            groups = force_groups[None, t0:t1]
        gw = groups.shape[-1]
        groups_all[t0:t1, :gw] = groups[0].long()
        tok = (groups[..., None] * gs + offsets).flatten(-2).clamp_min(-1)
        tail = complete * gs + offsets[:-1]
        idx = torch.cat((tok, tail.masked_fill(tail >= counts, -1)), dim=-1)
        mask = build_selection_mask(idx, T).unsqueeze(1)
        add = torch.where(mask, 0.0, torch.finfo(q.dtype).min)
        w = torch.matmul(q[:, :, t0:t1], kr.transpose(2, 3)) * attn.scaling + add
        w = F.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
        out[:, t0:t1] = torch.matmul(w, vr).transpose(1, 2)
    o = out.reshape(B, T, -1) * torch.sigmoid(gate)
    return attn.o_proj(o)[0], groups_all


def set_diff(a: torch.Tensor, b: torch.Tensor) -> tuple[int, int]:
    """Rows of two id sets [T,k] (any order, -1 padding allowed) that differ: (#rows, #ids in a not in b)."""
    sa, sb = a.sort(-1).values, b.sort(-1).values
    rows = (sa != sb).any(-1)
    # per-row count of ids of a missing in b
    miss = (~(a[:, :, None] == b[:, None, :]).any(-1) & (a >= 0)).sum(-1)
    return int(rows.sum()), int(miss.sum())


def rel_rows(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-30)


def stats(r: torch.Tensor) -> dict:
    q = torch.quantile(r.double().cpu(), torch.tensor([0.5, 0.9, 0.99], dtype=torch.float64)).tolist()
    return {"median": q[0], "p90": q[1], "p99": q[2], "mean": r.double().mean().item(), "max": r.max().item()}


VARIANTS = {
    # name: (compare_to, pert eps, m rounding, force routing from, router from f32 m)
    "base": (None, 0.0, None, None, False),
    "base2": ("base", 0.0, None, None, False),
    "p6": ("base", 1e-6, None, None, False),
    "p4": ("base", 1e-4, None, None, False),
    "p6_fr": ("base", 1e-6, None, "base", False),
    "p4_fr": ("base", 1e-4, None, "base", False),
    "m16": ("base", 0.0, "f16", None, False),
    "m16_fr": ("base", 0.0, "f16", "base", False),
    "m16p6": ("m16", 1e-6, "f16", None, False),
    "m16p6_fr": ("m16", 1e-6, "f16", "m16", False),
    "bf16": ("base", 0.0, "bf16", None, False),
    "m16rt": ("base", 0.0, "f16", None, True),
    "p5": ("base", 1e-5, None, None, False),
    "p3": ("base", 1e-3, None, None, False),
    "p2": ("base", 1e-2, None, None, False),
    "p4L20": ("base", 1e-4, None, None, False),  # perturbation after layer 20 instead of --pert-layer
    "p4L39": ("base", 1e-4, None, None, False),  # after the last layer (lm_head + final mixer only)
}
PERT_LAYER = {"p4L20": 20, "p4L39": 39}


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ref-scripts", type=Path, default=Path(__file__).resolve().parent.parent.parent / "grout-q4-ref" / "scripts")
    p.add_argument("--weights", choices=["bf16", "radixark"], default="radixark")
    p.add_argument("--emulate", default="q8,f16")
    p.add_argument("--text-file", default=None)
    p.add_argument("--tokens", type=int, default=2048)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--variants", default=",".join(VARIANTS))
    p.add_argument("--pert-layer", type=int, default=0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--layers", type=int, default=40, help="run only the first N layers (debug)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--save-ref", type=Path, help="write base's top-256 KL reference (inkling_kld format)")
    p.add_argument("--save-ref-variant", default="base")
    p.add_argument("--save-trace", type=Path, help="base's MoE top-8 ids per layer (routes.{l} [T,8] i32) and X after "
                   "each half at positions 0, 8, 16, ... (x.{l}.attn / x.{l}.mlp [P,8192]) for examples/qwen4_numerics.rs")
    p.add_argument("--score-against", type=Path, help="score base against a CPU KL reference (first T rows)")
    args = p.parse_args()

    sys.path.insert(0, str(args.ref_scripts))
    import qwen4_reference as R
    from transformers.models.qwen4_moe import modeling_qwen4_moe as m
    global build_selection_mask
    from transformers.masking_utils import build_selection_mask

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.deterministic = True

    names = [v for v in args.variants.split(",") if v]
    for v in names:
        c, _, _, fr, _ = VARIANTS[v]
        for dep in (c, fr):
            assert dep is None or dep in names, f"{v} needs {dep}"
    # dependency order: compare/force sources first (list order in VARIANTS already satisfies this)
    names = [v for v in VARIANTS if v in names]

    ref = R.Reference(args.weights, None, args.emulate, 8, "chunked", log=print)
    text_file = args.text_file or str(R.HF / "corpora" / "wikitext2_test.txt")
    ids = R.tokenizer_for(ref.dir).encode(open(text_file, encoding="utf-8").read(), add_special_tokens=False).ids
    ids = ids[args.offset : args.offset + args.tokens]
    T = len(ids)
    cfg = ref.config
    print(f"{T} tokens, variants {names}, weights {args.weights}, emulate {ref.emu}", flush=True)
    ids_t = torch.tensor(ids, dtype=torch.long)
    cos, sin = R.rope(cfg, T)
    pe = (cos.to(DEV), sin.to(DEV))
    X0 = ref.embed(ids_t).to(DEV).repeat(1, cfg.hc_count)  # [T, 8192]
    X = {v: X0.clone() for v in names}
    gen = torch.Generator(device=DEV).manual_seed(args.seed)
    noise = None
    rnd = {"f16": lambda t: t.half().float(), "bf16": lambda t: t.bfloat16().float(), None: lambda t: t}
    per_layer = []
    trace = {"positions": torch.arange(0, T, 8, dtype=torch.int64)}
    t_start = time.time()
    for l in range(min(args.layers, cfg.num_hidden_layers)):
        t0 = time.time()
        layer = R.build_layer(cfg, ref.ckpt, l, ref.emu, ref.ngram if l == 1 else None)
        layer.mlp.experts = None
        layer = layer.to(DEV)
        gu, dn = gpu_experts(ref.ckpt, R, l, cfg.num_experts)
        t_load = time.time() - t0
        is_qsa = layer.layer_type != "linear_attention"
        rec = {"layer": l, "kind": "qsa" if is_qsa else "gdn", "variants": {}, "base": {}}
        routes, sels = {}, {}
        halves = {}
        for v in names:
            c, eps, mr, fr, rt = VARIANTS[v]
            x = X[v][None]
            if layer.ple is not None:
                x = x + layer.ple(x, ids_t[None].to(DEV), None)
            hv = {}
            # attention half
            mixed, hyper, inj = layer.attn_hyper_connection(x)
            mi = rnd[mr](mixed[0])
            hv["attn_m"] = mi
            if is_qsa:
                y, sel = qsa_forward(m, R, layer.self_attn, mi, pe, sels.get(fr) if fr else None)
                sels[v] = sel
            else:
                y = layer.linear_attn(mi[None], cache=None, attention_mask=None)[0]
            hv["attn_y"] = y
            x = hyper + (y[None].unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
            hv["X_mid"] = x[0]
            # MoE half
            mixed, hyper, inj = layer.mlp_hyper_connection(x)
            mi = rnd[mr](mixed[0])
            hv["mlp_m"] = mi
            y, idx = moe_forward(layer.mlp, gu, dn, mi, routes.get(fr) if fr else None, mixed[0] if rt else None)
            routes[v] = idx
            hv["mlp_y"] = y
            x = hyper + (y[None].unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
            xo = x[0]
            if l == PERT_LAYER.get(v, args.pert_layer) and eps > 0:
                if noise is None:
                    noise = torch.randn(xo.shape, generator=gen, device=DEV)
                xo = xo + eps * noise * (xo.norm(dim=-1, keepdim=True) / noise.norm(dim=-1, keepdim=True))
            hv["X_out"] = xo
            X[v] = xo
            halves[v] = hv
            if v == "base":
                if args.save_trace:
                    trace[f"routes.{l}"] = idx.int().cpu()
                    trace[f"x.{l}.attn"] = hv["X_mid"][::8].cpu()
                    trace[f"x.{l}.mlp"] = hv["X_out"][::8].cpu()
                b = rec["base"]
                for k in ("attn_m", "mlp_m", "attn_y", "mlp_y", "X_mid", "X_out"):
                    t = hv[k]
                    b[k + "_absmax"] = t.abs().max().item()
                    b[k + "_rms"] = t.pow(2).mean().sqrt().item()
                for k in ("attn_m", "mlp_m"):
                    t = hv[k]
                    b[k + "_f16_sub"] = ((t.abs() < 6.104e-5) & (t != 0)).float().mean().item()
                    b[k + "_f16_relerr"] = rel_rows(t.half().float(), t).median().item()
                xs = hv["X_out"].view(T, cfg.hc_count, -1)
                b["X_stream_rms"] = xs.pow(2).mean(dim=(0, 2)).sqrt().tolist()
                b["X_stream_absmax"] = xs.abs().amax(dim=(0, 2)).tolist()
                b["X_row_absmax_top"] = xs.abs().amax(dim=(1, 2)).topk(4).values.tolist()
                # router margin: logit gap between the 8th and 9th expert (near ties flip)
                lg = F.linear(hv["mlp_m"], layer.mlp.gate.weight)
                top = lg.topk(9, dim=-1).values
                gap = top[:, 7] - top[:, 8]
                b["router_gap_median"] = gap.median().item()
                b["router_gap_lt_1e-3"] = (gap < 1e-3).float().mean().item()
                b["router_gap_lt_1e-2"] = (gap < 1e-2).float().mean().item()
        for v in names:
            c, eps, mr, fr, rt = VARIANTS[v]
            if c is None:
                continue
            hv, hc = halves[v], halves[c]
            r = {}
            for k in ("attn_m", "attn_y", "X_mid", "mlp_m", "mlp_y", "X_out"):
                r[k] = stats(rel_rows(hv[k], hc[k]))
            r["moe_rows_diff"], r["moe_ids_diff"] = set_diff(routes[v], routes[c])
            if is_qsa:
                r["qsa_rows_diff"], r["qsa_ids_diff"] = set_diff(sels[v], sels[c])
            rec["variants"][v] = r
        per_layer.append(rec)
        del layer, gu, dn, halves
        torch.cuda.empty_cache()
        line = " ".join(f"{v}={rec['variants'][v]['X_out']['median']:.2e}/{rec['variants'][v]['moe_rows_diff']}"
                        for v in rec["variants"])
        print(f"layer {l:2d} load {t_load:.1f}s total {time.time() - t0:.1f}s [{time.time() - t_start:.0f}s] {line}", flush=True)

    # final mixer + logits
    mixer = ref.mixer().to(DEV)
    fm = {v: mixer(X[v][None])[0] for v in names}
    del X
    W = ref.head().to(DEV)
    ref.free_globals()
    kl = {v: [] for v in names if VARIANTS[v][0] is not None}
    agree = {v: [] for v in kl}
    k = 256
    save = args.save_ref is not None
    if save:
        topk_ids = torch.empty((T, k), dtype=torch.int32)
        topk_lp = torch.empty((T, k), dtype=torch.float32)
        tail = torch.empty(T, dtype=torch.float32)
        next_lp = torch.empty(max(T - 1, 0), dtype=torch.float32)
    against = None
    if args.score_against:
        from safetensors.torch import load_file
        against = {a: b.to(DEV) for a, b in load_file(str(args.score_against)).items()}
        assert against["input_ids"][:T].tolist() == ids, "score-against made from different tokens"
    sc_kl, sc_ag = [], []
    for s in range(0, T, 256):
        e = min(T, s + 256)
        lps = {v: F.log_softmax(F.linear(fm[v][s:e], W), dim=-1) for v in names}
        for v in kl:
            c = VARIANTS[v][0]
            lp_c, lp_v = lps[c], lps[v]
            kl[v].append((lp_c.exp() * (lp_c - lp_v)).sum(-1).clamp_min(0))
            agree[v].append(lp_c.argmax(-1) == lp_v.argmax(-1))
        if save:
            lp = lps[args.save_ref_variant]
            vv, ii = lp.topk(k, dim=-1)
            topk_ids[s:e], topk_lp[s:e] = ii.int().cpu(), vv.cpu()
            tail[s:e] = (1.0 - vv.exp().sum(-1)).clamp_min(0.0).cpu()
            nxt = ids_t[s + 1 : min(e + 1, T)]
            next_lp[s : s + nxt.numel()] = lp[torch.arange(nxt.numel()), nxt.to(DEV)].cpu()
        if against is not None:
            lp = lps["base"]
            aid, alp = against["topk_ids"][s:e].long(), against["topk_logprobs"][s:e]
            lq = lp.gather(1, aid)
            pp = alp.exp()
            kk_ = (pp * (alp - lq)).sum(-1)
            pr = against["tail_mass"][s:e]
            qr = (1.0 - lq.exp().sum(-1)).clamp_min(1e-30)
            kk_ = kk_ + torch.where(pr > 1e-12, pr * (pr.clamp_min(1e-30).log() - qr.log()), 0.0)
            sc_kl.append(kk_.clamp_min(0))
            sc_ag.append(lp.argmax(-1) == aid[:, 0])
    summary = {}
    for v in kl:
        kv = torch.cat(kl[v]).double().cpu()
        av = torch.cat(agree[v]).double().cpu()
        q = torch.quantile(kv, torch.tensor([0.5, 0.99], dtype=torch.float64)).tolist()
        summary[v] = {"vs": VARIANTS[v][0], "kl_mean": kv.mean().item(), "kl_median": q[0], "kl_p99": q[1],
                      "kl_max": kv.max().item(), "top1": av.mean().item(),
                      "final_m_rel_median": rel_rows(fm[v], fm[VARIANTS[v][0]]).median().item()}
        print(f"{v:>9} vs {VARIANTS[v][0]:>5}: KL mean {summary[v]['kl_mean']:.3e} median {q[0]:.3e} p99 {q[1]:.3e} "
              f"top-1 {100 * av.mean():.2f}%", flush=True)
    if against is not None:
        kv = torch.cat(sc_kl).double().cpu()
        av = torch.cat(sc_ag).double().cpu()
        summary["base_vs_cpu_ref"] = {"kl_mean": kv.mean().item(), "kl_median": kv.median().item(), "top1": av.mean().item(),
                                      "ref": str(args.score_against)}
        print(f"base (GPU) vs CPU ref {args.score_against.name}: KL mean {kv.mean():.3e} median {kv.median():.3e} "
              f"top-1 {100 * av.mean():.2f}%", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"T": T, "settings": vars(args) | {"ref_scripts": str(args.ref_scripts), "out": str(args.out),
                                                 "save_ref": str(args.save_ref), "score_against": str(args.score_against)},
               "summary": summary, "layers": per_layer}, open(args.out, "w"), indent=1, default=str)
    print(f"wrote {args.out}")
    if args.save_trace:
        from safetensors.torch import save_file
        save_file({k: v.contiguous() for k, v in trace.items()}, str(args.save_trace))
        print(f"wrote {args.save_trace}")
    if save:
        from safetensors.torch import save_file
        args.save_ref.parent.mkdir(parents=True, exist_ok=True)
        save_file({"input_ids": ids_t, "topk_ids": topk_ids, "topk_logprobs": topk_lp, "tail_mass": tail,
                   "next_logprob": next_lp}, str(args.save_ref),
                  metadata={"weights": args.weights, "emulate": str(ref.emu), "tokens": str(T), "topk": str(k),
                            "generator": f"scripts/qwen4_sensitivity.py ({args.save_ref_variant}, GPU fp32)"})
        print(f"wrote {args.save_ref}")


if __name__ == "__main__":
    main()
