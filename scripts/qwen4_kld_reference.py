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
"""Teacher-forced reference distributions for grout's Qwen4 KL harness (`examples/qwen4_kld.rs`, a clone of
`examples/inkling_kld.rs`), from the per-layer streaming fp32 reference in `qwen4_reference.py`.

The corpus is tokenized raw (no chat template, tokenizer-compat/tokenizer.json, which matches tiktoken on the
wikitext and code corpora) and run as ONE no-cache sequence (layer-major, so there is no chunking noise). For
every position the top-k log-probs, the tail mass and the log-prob of the actual next token are stored, in the
`inkling_kld` format:
    input_ids [T] i64, topk_ids [T,k] i32, topk_logprobs [T,k] f32, tail_mass [T] f32, next_logprob [T-1] f32
KL(P_ref || Q) = sum_{j in top-k} p_j (log p_j - log q_j) + p_rest (log p_rest - log q_rest)  (tail merged).

`--emulate q8,f16 --weights radixark` is the correctness reference (G4); `--weights bf16` the quality reference
(G5). `--score-against REF` scores this run against an earlier dump in Python (attribution of each rounding).
`--dump-x FILE` also writes the layerwise residuals X.{l} at 64 sampled + the last 64 positions (G3).
`--kv nvfp4[:own]` / `--gdn-state bf16|f32-recurrent` emulate the planned NVFP4 K/V cache and bf16 GDN state (see
qwen4_reference.py); the references are `kld/qwen4_*_emu_{kvnvfp4,kvnvfp4own,gdnbf16}_k256.safetensors`.

    systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 -- flock /tmp/ram.lock \
      uv run scripts/qwen4_kld_reference.py --weights radixark --emulate q8,f16 \
        --text-file ../hf_models/corpora/wikitext2_test.txt --tokens 4096 \
        --out ../hf_models/kld/qwen4_wt2_4k_emu_k256.safetensors
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

import qwen4_reference as ref_mod


def score(lp: torch.Tensor, against: dict, s: int, e: int):
    """KL(P_against || this run) per position, as examples/inkling_kld.rs computes it."""
    ids, plp = against["topk_ids"][s:e].long(), against["topk_logprobs"][s:e]
    lq = lp.gather(1, ids)
    p = plp.exp()
    kl = (p * (plp - lq)).sum(-1)
    p_rest = against["tail_mass"][s:e]
    q_rest = (1.0 - lq.exp().sum(-1)).clamp_min(1e-30)
    kl = kl + torch.where(p_rest > 1e-12, p_rest * (p_rest.clamp_min(1e-30).log() - q_rest.log()), 0.0)
    return kl.clamp_min(0), lp.argmax(-1) == ids[:, 0]


def report(kl: torch.Tensor, agree: torch.Tensor, ours: torch.Tensor, theirs: torch.Tensor) -> None:
    kl, agree, ours, theirs = kl.double(), agree.double(), ours.double(), theirs.double()
    n = kl.numel()
    buckets = [(0, n)] + [(lo, min(hi, n)) for lo, hi in [(0, 1024), (1024, 2048), (2048, 8192), (8192, n)]]
    for i, (lo, hi) in enumerate(buckets):
        if lo >= hi or (i > 0 and hi - lo == n):
            continue
        k = kl[lo:hi]
        q = torch.quantile(k, torch.tensor([0.5, 0.99], dtype=torch.float64))
        o, t = ours[lo : min(hi, ours.numel())], theirs[lo : min(hi, theirs.numel())]
        label = "all" if i == 0 else f"{lo}-{hi}"
        print(f"vs reference {label:>11}: KL mean {k.mean():.3e} median {q[0]:.3e} p99 {q[1]:.3e} max {k.max():.3e}, "
              f"top-1 {100 * agree[lo:hi].mean():.3f}%, ppl ref {torch.exp(-t.mean()):.3f} this {torch.exp(-o.mean()):.3f}")
    top = torch.topk(kl, min(6, n))
    print("largest KL: " + ", ".join(f"{i}: {v:.2f}" for v, i in zip(top.values.tolist(), top.indices.tolist())))


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", choices=["bf16", "radixark"], default="radixark")
    p.add_argument("--model", type=Path)
    p.add_argument("--emulate", default="", help="q8[:gdn,qsa,hc,shared,head,mtp],f16 (see qwen4_reference.py)")
    p.add_argument("--text-file", required=True)
    p.add_argument("--tokens", type=int, default=4096)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--topk", type=int, default=256)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--qsa-impl", choices=["auto", "hf", "chunked"], default="auto")
    p.add_argument("--kv", default="f16", help="QSA K/V format: f16 | nvfp4 (earlier chunks) | nvfp4:own (all)")
    p.add_argument("--kv-chunk", type=int, default=2048, help="prefill chunk for --kv nvfp4")
    p.add_argument("--gdn-state", default="f32", help="GDN state: f32 (chunked) | f32-recurrent | bf16")
    p.add_argument("--out", type=Path)
    p.add_argument("--score-against", type=Path)
    p.add_argument("--dump-x", type=Path)
    args = p.parse_args()
    if not args.out and not args.score_against:
        p.error("give --out and/or --score-against")

    ref = ref_mod.Reference(args.weights, args.model, args.emulate, args.threads, args.qsa_impl,
                           kv=args.kv, kv_chunk=args.kv_chunk, gdn_state=args.gdn_state)
    ids = ref_mod.tokenizer_for(ref.dir).encode(open(args.text_file, encoding="utf-8").read(), add_special_tokens=False).ids
    ids = ids[args.offset : args.offset + args.tokens]
    T = len(ids)
    print(f"{T} tokens, top-{args.topk}, weights {args.weights}, emulate {ref.emu}, kv {ref.kv}, gdn state {ref.gdn_state}",
          flush=True)
    against = None
    if args.score_against:
        against = load_file(str(args.score_against))
        n = min(T, against["input_ids"].numel())
        if against["input_ids"][:n].tolist() != ids[:n]:
            raise SystemExit(f"{args.score_against} was made from different tokens")

    positions = ref_mod.sample_positions(T)
    xs = {}
    t0 = time.time()
    final_m, _ = ref.forward(ids, on_layer=(lambda l, X: xs.__setitem__(f"X.{l}", X[positions].clone())) if args.dump_x else None)
    print(f"forward {time.time() - t0:.0f}s", flush=True)

    k = args.topk
    topk_ids = torch.empty((T, k), dtype=torch.int32)
    topk_lp = torch.empty((T, k), dtype=torch.float32)
    tail = torch.empty(T, dtype=torch.float32)
    next_lp = torch.empty(max(T - 1, 0), dtype=torch.float32)
    ids_t = torch.tensor(ids)
    kls, agrees = [], []
    for s, logits in ref.logits(final_m):
        e = s + logits.shape[0]
        lp = torch.log_softmax(logits.float(), dim=-1)
        v, i = lp.topk(k, dim=-1)
        topk_ids[s:e], topk_lp[s:e] = i.int(), v
        tail[s:e] = (1.0 - v.exp().sum(-1)).clamp_min(0.0)
        nxt = ids_t[s + 1 : min(e + 1, T)]
        next_lp[s : s + nxt.numel()] = lp[torch.arange(nxt.numel()), nxt]
        if against is not None and s < against["input_ids"].numel():
            e2 = min(e, against["input_ids"].numel())
            kl, ag = score(lp[: e2 - s], against, s, e2)
            kls.append(kl)
            agrees.append(ag)
    print(f"logits {time.time() - t0:.0f}s", flush=True)

    if against is not None:
        n = torch.cat(kls).numel()
        report(torch.cat(kls), torch.cat(agrees), next_lp[: max(n - 1, 0)], against["next_logprob"][: max(n - 1, 0)])
    meta = {"weights": args.weights, "emulate": str(ref.emu), "text_file": str(args.text_file), "offset": str(args.offset),
            "tokens": str(T), "topk": str(k), "generator": "scripts/qwen4_kld_reference.py",
            "kv": str(ref.kv), "gdn_state": ref.gdn_state,
            "range_stats": json.dumps(ref.stats)}
    qsa = {l: v for l, v in ref.stats.items() if "v_absmax" in v}
    print("QSA K/V absmax per layer: " + ", ".join(f"{l}: {v['k_absmax']:.1f}/{v['v_absmax']:.1f}" for l, v in qsa.items()))
    print(f"max |m| {max(max(v['attn_m_absmax'], v['mlp_m_absmax']) for v in ref.stats.values()):.1f}, "
          f"max |X| {max(v['X_absmax'] for v in ref.stats.values()):.1f}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        save_file({"input_ids": ids_t.to(torch.int64), "topk_ids": topk_ids, "topk_logprobs": topk_lp, "tail_mass": tail,
                   "next_logprob": next_lp}, str(args.out), metadata=meta)
        ppl = torch.exp(-next_lp.double().mean()).item() if T > 1 else float("nan")
        print(f"reference ppl {ppl:.3f}, mean tail mass {tail.double().mean().item():.2e}; wrote {args.out}")
    if args.dump_x:
        xs.update({"positions": torch.tensor(positions, dtype=torch.int64), "final.m": final_m[positions].contiguous(),
                   "input_ids": ids_t.to(torch.int64)})
        args.dump_x.parent.mkdir(parents=True, exist_ok=True)
        save_file(xs, str(args.dump_x), metadata=meta)
        print(f"wrote {args.dump_x}")


if __name__ == "__main__":
    main()
