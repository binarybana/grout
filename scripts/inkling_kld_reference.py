# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch",
#   "transformers @ git+https://github.com/huggingface/transformers@main",
#   "safetensors",
#   "numpy",
# ]
# ///
"""Teacher-forced reference distributions for grout's Inkling numerics study
(KL divergence and top-1 agreement, like llama.cpp's `--kl-divergence`).

Runs transformers' `Inkling2LoopForCausalLM` (loaded as in `inkling_reference.py`)
over a text corpus and stores, for every position, the reference's top-k
log-probabilities. `examples/inkling_kld.rs` feeds the same ids through grout and
scores its full distributions against them. KL(P_ref || Q) is computed as
    sum_{j in top-k} p_j (log p_j - log q_j) + p_rest (log p_rest - log q_rest),
which merges the tail into one bucket: a lower bound on the exact KL that is
tight when the top-k holds nearly all of the reference mass (`tail_mass` is
saved so the harness can report how much it does not).

Usage (fp32, inside the memory cap; see inkling-validation notes):
    systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 \
      flock /tmp/gpu.lock uv run scripts/inkling_kld_reference.py \
        --model ../hf_models/inkling_2_mini --text-file corpus.txt \
        --tokens 4096 --dtype float32 --out /tmp/kld_ref.safetensors

Output tensors: `input_ids` [T] (int64), `topk_ids` [T, k] (int32),
`topk_logprobs` [T, k] (f32), `tail_mass` [T] (f32), `next_logprob` [T-1] (f32,
the reference log-prob of the corpus' actual next token).
"""

from __future__ import annotations

import argparse
import time

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

import inkling_reference as ref


def q8_0(w: torch.Tensor) -> torch.Tensor:
    """grout's Q8_0 rounding (`weights::quantize_q8_0`): blocks of 32 along K, f16 scale."""
    b = w.float().reshape(*w.shape[:-1], -1, 32)
    d = (b.abs().amax(-1, keepdim=True) / 127.0).half().float()
    inv = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))
    return ((b * inv).round().clamp(-127, 127) * d).reshape(w.shape).to(w.dtype)


def apply_emulation(model, emulate: set[str]) -> None:
    """Round the reference's weights the way grout stores them (experts are untouched:
    both sides read the checkpoint's NVFP4 / MXFP8 bits)."""
    q8_names = set()
    for name, mod in model.named_modules():
        is_attn = type(mod).__name__ in ("Inkling2LoopSlidingAttention", "Inkling2LoopFullAttention")
        if is_attn or name == "lm_head":
            for sub, lin in ([("", mod)] if name == "lm_head" else mod.named_modules()):
                if isinstance(lin, torch.nn.Linear):
                    q8_names.add(f"{name}.{sub}.weight" if sub else f"{name}.weight")
    # Parameters grout uploads as f32 (`weights.rs`): attention-residual
    # queries, message-gate up-projections and the short convolutions (the
    # router bias is a buffer, so it is never touched).
    f32_kept = set()
    for name, mod in model.named_modules():
        if type(mod).__name__ in ("Inkling2LoopShortConvolution", "Inkling2LoopDynamicShortConvolution"):
            for sub, p in mod.named_parameters():
                if not sub.startswith("weight_proj"):  # the dynamic conv's projection is Q8_0
                    f32_kept.add(f"{name}.{sub}")
    for name, _ in model.named_parameters():
        if name.endswith(".query") or "forget_gate_proj" in name or "message_gate_proj" in name:
            f32_kept.add(name)
    counts = {"q8": 0, "f16w": 0}
    for name, p in model.named_parameters():
        if "experts" in name or name in f32_kept:
            continue
        if name in q8_names:
            part = "q8head" if name == "lm_head.weight" else "q8attn"
            if "q8" in emulate or part in emulate:
                p.data.copy_(q8_0(p.data))
                counts["q8"] += 1
        elif "f16w" in emulate:
            p.data.copy_(p.data.half().to(p.dtype))
            counts["f16w"] += 1
    if emulate:
        print(f"emulated grout weight formats: {counts} tensors ({len(q8_names)} Q8_0 candidates)")


def quant_kv(x: torch.Tensor, fmt: str) -> torch.Tensor:
    """Round K or V states ([..., head_dim]) the way a KV cache format would store them."""
    if fmt == "f16":
        return x.half().to(x.dtype)
    if fmt == "fp8":  # E4M3 with a unit scale (keys are L2-clipped, values RMS-normed)
        return x.to(torch.float8_e4m3fn).to(x.dtype)
    kind, group = fmt.split("g")
    group = int(group)
    b = x.float().reshape(*x.shape[:-1], -1, group)
    amax = b.abs().amax(-1, keepdim=True)
    if kind == "fp8":
        d = (amax / 448.0).half().float()
        inv = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))
        q = (b * inv).to(torch.float8_e4m3fn).float() * d
    else:
        qmax = {"int8": 127.0, "int6": 31.0, "int4": 7.0}[kind]
        d = (amax / qmax).half().float()
        inv = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))
        q = torch.round(b * inv).clamp(-qmax, qmax) * d  # round half to even, like basalt
    return q.reshape(x.shape).to(x.dtype)


def apply_kv_format(model, fmt: str, scope: str, v_fmt: str = "") -> None:
    """Round every key / value right after its projection: grout writes a chunk's keys before
    attending, so every read, the chunk's own included, sees the stored format. `v_fmt`
    overrides the values' format."""
    v_fmt = v_fmt or fmt
    if not fmt:
        return
    quant_kv(torch.zeros(1, 128), fmt)  # validate the names early
    quant_kv(torch.zeros(1, 128), v_fmt)
    n = 0
    for mod in model.modules():
        name = type(mod).__name__
        is_global = name == "Inkling2LoopFullAttention" and not mod.is_sliding
        if is_global or (scope == "all" and name in ("Inkling2LoopSlidingAttention", "Inkling2LoopFullAttention")):
            for proj, f in ((mod.k_proj, fmt), (mod.v_proj, v_fmt)):
                proj.register_forward_hook(lambda _m, _i, out, f=f: quant_kv(out, f))
                n += 1
    print(f"KV format K {fmt} / V {v_fmt} on {n} projections ({scope})")


def load_dump(path: str, ids: list[int]) -> dict:
    from safetensors.torch import load_file

    d = load_file(path, device="cuda")
    n = min(len(ids), d["input_ids"].numel())
    if d["input_ids"][:n].tolist() != ids[:n]:
        raise SystemExit(f"{path} was made from different tokens")
    return d


def score_chunk(lp, top1, against, s, e, next_lq):
    """KL(P_against || this run) per position, as `examples/inkling_kld.rs` computes it."""
    ids, plp = against["topk_ids"][s:e].long(), against["topk_logprobs"][s:e]
    lq = lp.gather(1, ids)
    p = plp.exp()
    kl = (p * (plp - lq)).sum(-1)
    p_rest = against["tail_mass"][s:e]
    q_rest = (1.0 - lq.exp().sum(-1)).clamp_min(1e-30)
    kl = kl + torch.where(p_rest > 1e-12, p_rest * (p_rest.clamp_min(1e-30).log() - q_rest.log()), 0.0)
    agree = top1 == ids[:, 0]
    n = next_lq.numel()
    return (kl.clamp_min(0).cpu(), agree.cpu(), next_lq, against["next_logprob"][s : s + n].cpu())


def report(stats) -> None:
    kl = torch.cat([x[0] for x in stats]).double()
    agree = torch.cat([x[1] for x in stats]).double()
    ours = torch.cat([x[2] for x in stats]).double()
    theirs = torch.cat([x[3] for x in stats]).double()
    n = kl.numel()
    buckets = [(0, n)] + [(lo, min(hi, n)) for lo, hi in [(0, 1024), (1024, 8192), (8192, 32768), (32768, n)]]
    for i, (lo, hi) in enumerate(buckets):
        if lo >= hi or (i > 0 and hi - lo == n):  # empty, or the same as "all"
            continue
        k, a = kl[lo:hi], agree[lo:hi]
        o, t = ours[lo : min(hi, ours.numel())], theirs[lo : min(hi, theirs.numel())]
        q = torch.quantile(k, torch.tensor([0.5, 0.99], dtype=torch.float64))
        label = "all" if i == 0 else f"{lo}-{hi}"
        print(
            f"vs reference {label:>11}: KL mean {k.mean():.3e} median {q[0]:.3e} p99 {q[1]:.3e} max {k.max():.3e}, "
            f"top-1 {100 * a.mean():.3f}%, ppl ref {torch.exp(-t.mean()):.3f} this {torch.exp(-o.mean()):.3f}"
        )
    top = torch.topk(kl, min(6, n))
    print("largest KL: " + ", ".join(f"{i}: {v:.2f}" for v, i in zip(top.values.tolist(), top.indices.tolist())))


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--text-file", required=True, help="UTF-8 corpus, tokenized raw (no chat template)")
    parser.add_argument("--tokens", type=int, default=4096, help="truncate the corpus to this many tokens")
    parser.add_argument("--offset", type=int, default=0, help="skip this many corpus tokens first")
    parser.add_argument("--chunk", type=int, default=1024, help="tokens per reference forward (KV cache between chunks)")
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="float32")
    parser.add_argument("--out", help="write the top-k reference here")
    parser.add_argument(
        "--emulate",
        default="",
        help="comma list of grout weight formats to apply to the reference model: "
        "q8 (Q8_0 attention projections and output head; q8attn / q8head for one of them), f16w (every other non-expert weight rounded to f16)",
    )
    parser.add_argument(
        "--kv",
        default="",
        help="KV cache format to emulate: f16, fp8 (unit scale), or <int8|int6|int4|fp8>g<group> with an f16 scale per group",
    )
    parser.add_argument("--kv-v", default="", help="values' format, if different from --kv")
    parser.add_argument("--kv-scope", choices=["global", "all"], default="global", help="global layers only, or sliding too")
    parser.add_argument(
        "--score-against",
        help="score this run against an earlier reference dump instead of (or as well as) writing one",
    )
    args = parser.parse_args()
    if not args.out and not args.score_against:
        parser.error("give --out and/or --score-against")
    ref.DTYPE = getattr(torch, args.dtype)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    text = open(args.text_file, encoding="utf-8").read()
    ids = tokenizer(text, add_special_tokens=False)["input_ids"][args.offset : args.offset + args.tokens]
    if len(ids) < args.tokens:
        print(f"warning: corpus has only {len(ids)} tokens after the offset")
    t = len(ids)
    print(f"{t} tokens, chunk {args.chunk}, top-{args.topk}, {args.dtype}")

    model = ref.load_model(args.model)
    emulate = {e for e in args.emulate.split(",") if e}
    known = {"q8", "q8attn", "q8head", "f16w"}
    if emulate - known:
        parser.error(f"unknown --emulate {emulate - known}")
    apply_emulation(model, emulate)
    apply_kv_format(model, args.kv, args.kv_scope, args.kv_v)
    against = load_dump(args.score_against, ids) if args.score_against else None
    stats = []  # (pos, kl, top1, lq_next, lp_next)
    input_ids = torch.tensor([ids], device="cuda")
    topk_ids = torch.empty((t, args.topk), dtype=torch.int32)
    topk_lp = torch.empty((t, args.topk), dtype=torch.float32)
    tail = torch.empty(t, dtype=torch.float32)
    next_lp = torch.empty(max(t - 1, 0), dtype=torch.float32)
    cache = None
    start = time.time()
    for s in range(0, t, args.chunk):
        e = min(s + args.chunk, t)
        out = model(input_ids=input_ids[:, s:e], cache=cache, use_cache=True)
        cache = out.cache if hasattr(out, "cache") else out.past_key_values
        lp = torch.log_softmax(out.logits[0].float(), dim=-1)  # [n, vocab]
        del out
        v, i = lp.topk(args.topk, dim=-1)
        topk_ids[s:e] = i.int().cpu()
        topk_lp[s:e] = v.cpu()
        tail[s:e] = (1.0 - v.exp().sum(-1)).clamp_min(0.0).cpu()
        # log-prob of the actual next token, for positions s..e-1 with a successor
        nxt = input_ids[0, s + 1 : min(e + 1, t)]
        rows = torch.arange(nxt.numel(), device="cuda")
        next_lp[s : s + nxt.numel()] = lp[rows, nxt].cpu()
        if against is not None:
            stats.append(score_chunk(lp, i[:, 0], against, s, e, next_lp[s : s + nxt.numel()]))
        del lp
        print(f"  {e}/{t} tokens, {time.time() - start:.0f}s", flush=True)

    if against is not None:
        report(stats)
    if not args.out:
        return
    save_file(
        {
            "input_ids": torch.tensor(ids, dtype=torch.int64),
            "topk_ids": topk_ids.contiguous(),
            "topk_logprobs": topk_lp.contiguous(),
            "tail_mass": tail.contiguous(),
            "next_logprob": next_lp.contiguous(),
        },
        args.out,
    )
    ppl = torch.exp(-next_lp.double().mean()).item() if t > 1 else float("nan")
    print(f"reference ppl {ppl:.3f}, mean tail mass {tail.double().mean().item():.2e}; wrote {args.out}")


if __name__ == "__main__":
    main()
