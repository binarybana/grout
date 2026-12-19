# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#   "torch==2.15.0",
#   "transformers==5.27.1",
#   "safetensors==0.8.0",
#   "numpy",
#   "jinja2",
# ]
# ///
"""Text oracle for Muse-Glimmer-1.5-30B-NVFP4: upstream transformers decoder layers over the dequantized checkpoint
(W4A16, f32 arithmetic, weights rounded once to f16). See src/glimmer/REFERENCE.md §7 for the dump format.

    gpu-run -m "glimmer ref" -M 8 -- uv run scripts/glimmer_reference.py dump
  subcommands:
    selftest    tiny random config: this assembly (masks, KV cache, chunking, NoPE) vs the stock upstream model
    norm-check  teacher-forced loss with the final norm read as w * rms(x) vs (1 + w) * rms(x)
    generate    greedy chat completions (sanity check that the oracle produces sensible text)
    dump        safetensors dumps for the fixed prompts (short, 600, 2600, 5000, 9000) into <hf_models>/muse_glimmer_ref
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

import glimmer_ref_lib as lib
from glimmer_ref_lib import DEV, LayerCache

CORPORA = lib.HF / "corpora"
DATE = "2026-12-18"


def chat_ids(tok, messages, **kw) -> list[int]:
    """Template ids with the clock pinned (the template calls strftime_now)."""
    import transformers.utils.chat_template_utils as ctu

    class FixedDate(ctu.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 18, 12, 0, 0)

    old, ctu.datetime = ctu.datetime, FixedDate
    try:
        out = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, **kw)
    finally:
        ctu.datetime = old
    ids = out["input_ids"]
    return list(ids[0] if isinstance(ids[0], list) else ids)


def prompts(tok) -> dict[str, list[int]]:
    """Fixed prompts. `short` is raw text with BOS; the others are chat prompts padded with corpus text to length."""
    wiki = (CORPORA / "wikitext2_test.txt").read_text()
    code = (CORPORA / "grout_code.txt").read_text()
    out = {"short": [200000] + tok.encode(
        "The capital of France is Paris, and the capital of Japan is Tokyo. The three largest cities in Italy are",
        add_special_tokens=False)}

    def fill(text, n, q):
        body = tok.encode(text[: n * 8], add_special_tokens=False)
        lo, hi = 0, len(body)
        while lo < hi:  # largest body that keeps the rendered prompt at or under n tokens
            mid = (lo + hi + 1) // 2
            ids = chat_ids(tok, [{"role": "user", "content": tok.decode(body[:mid]) + "\n\n" + q}])
            lo, hi = (mid, hi) if len(ids) <= n else (lo, mid - 1)
        return chat_ids(tok, [{"role": "user", "content": tok.decode(body[:lo]) + "\n\n" + q}])

    out["p600"] = fill(wiki[2000:], 600, "Summarize the text above in two sentences.")
    out["p2600"] = fill(code, 2600, "What does the code above do? Answer briefly.")
    out["p5000"] = fill(wiki[40000:], 5000, "List the main topics of the text above.")
    out["p9000"] = fill(code[30000:], 9000, "Name three functions defined in the code above and what they do.")
    return out


def sample_rows(n: int) -> list[int]:
    rows = set(range(min(4, n))) | set(range(max(0, n - 8), n))
    for b in (2048, 4096, 6144, 8192):
        rows |= {r for r in range(b - 3, b + 3) if r < n}
    rows |= {int(i * (n - 1) / 23) for i in range(24)}
    return sorted(r for r in rows if 0 <= r < n)


TAPS: dict[str, torch.Tensor] = {}
P16: list = []  # non-empty while a --cast f16p dump runs
Q_CAST: list = []  # an F16Casts while a --cast f16 dump runs


def softmax_f16_attention(q, k, v, mask, scale, block: int = 256):
    """Attention with the weights rounded to f16 as the engine's kernel does: p = f16(exp(s - row max)), normalised by the sum
    of the unrounded exponentials. (The engine uses the running maximum of the key tiles so far, not the final one.)"""
    n = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(n, 1), v.repeat_interleave(n, 1)
    out = []
    for a in range(0, q.shape[2], block):
        s = (q[:, :, a:a + block] @ k.transpose(2, 3) * scale).masked_fill(~mask[:, :, a:a + block], float("-inf"))
        p = torch.exp(s - s.amax(-1, keepdim=True))
        out.append(p.half().float() @ v / p.sum(-1, keepdim=True))
    return torch.cat(out, 2).transpose(1, 2).contiguous()


def install_tap_attention():
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    def tap(module, q, k, v, mask, **kw):
        if Q_CAST:
            q = Q_CAST[0](q / 3.87) * 3.87
        if P16:
            out = (softmax_f16_attention(q, k, v, mask, module.scaling), None)
        else:
            out = sdpa_attention_forward(module, q, k, v, mask, **kw)
        TAPS["q_attn"] = q[0].transpose(0, 1).flatten(1)  # [T, 4096], after qk_norm, *3.87 and rope
        TAPS["attn"] = out[0][0].flatten(1)  # [T, 4096], before the output gate
        return out

    ALL_ATTENTION_FUNCTIONS["glimmer_tap"] = tap


def op_hooks(mod, rows, sink, prefix):
    """Record sampled rows of every op output (and the down_proj / o_proj inputs) of one upstream layer."""
    hs = []

    def rec(name):
        def f(m, a, o):
            sink[f"{prefix}.{name}"] = (o[0] if isinstance(o, tuple) else o)[0][rows].cpu().contiguous()
        return f

    def rec_in(name):
        def f(m, a):
            sink[f"{prefix}.{name}"] = a[0][0][rows].cpu().contiguous()
        return f

    short = {"self_attn.q_proj": "q", "self_attn.k_proj": "k", "self_attn.v_proj": "v", "self_attn.gate_proj": "gate",
             "self_attn.o_proj": "o", "mlp.gate_proj": "mlp_gate", "mlp.up_proj": "mlp_up", "mlp.down_proj": "down",
             "input_layernorm": "input_norm", "post_attention_layernorm": "post_attn_norm",
             "pre_feedforward_layernorm": "pre_ff_norm", "post_feedforward_layernorm": "post_ff_norm"}
    for k, v in short.items():
        hs.append(mod.get_submodule(k).register_forward_hook(rec(v)))
    for k, v in {"self_attn.o_proj": "attn_gated", "mlp.down_proj": "down_in",
                 "pre_feedforward_layernorm": "resid_mid"}.items():
        hs.append(mod.get_submodule(k).register_forward_pre_hook(rec_in(v)))
    return hs


@torch.inference_mode()
def dump(args):
    install_tap_attention()
    tok = lib.tokenizer()
    o = lib.TextOracle(attn="glimmer_tap")
    cast = lib.F16Casts(args.seed) if args.cast else None
    sub = "text" if cast is None else f"text_{args.cast}_s{args.seed}"
    out_dir = args.out or lib.REF_DIR / sub
    if cast is not None:
        Q_CAST[:] = [cast]
        P16[:] = [True] if args.cast == "f16p" else []
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {}
    for name, ids in prompts(tok).items():
        if args.only and name not in args.only:
            continue
        t0 = time.time()
        rows = torch.tensor(sample_rows(len(ids)))
        r = rows.to(DEV)
        d = {"input_ids": torch.tensor(ids), "rows": rows}
        h = o.embed_ids(torch.tensor(ids))
        d["embed_norm"] = h[r].cpu()
        pos = torch.arange(len(ids), device=DEV)
        caches = [LayerCache() if cast is None else lib.F16Cache(cast) for _ in range(o.cfg.num_hidden_layers)]
        for i in range(o.cfg.num_hidden_layers):
            mod = o.layer(i)
            hooks = cast.install(mod) if cast is not None else []
            hooks += op_hooks(mod, r, d, f"L{i}") if i in (0, 3) else []
            h = o.run_layer(mod, i, h, pos, caches[i])
            for x in hooks:
                x.remove()
            if i in (0, 3):
                d[f"L{i}.q_attn"], d[f"L{i}.attn"] = TAPS["q_attn"][r].cpu(), TAPS["attn"][r].cpu()
                k, v = caches[i].last
                d[f"L{i}.k_cache"] = k[0].transpose(0, 1).flatten(1)[r].cpu()  # [R, 256], what the KV cache stores
                d[f"L{i}.v_cache"] = v[0].transpose(0, 1).flatten(1)[r].cpu()
            d[f"hidden.{i}"] = h[r].cpu()
            TAPS.clear()
            o.release(i)
        hn = o.final(h) if cast is None else cast(o.final(h))
        d["final_norm"] = hn[r].cpu()
        d["logits"] = o.logits(hn[r]).cpu()
        # every position: argmax, top-2 gap, log-prob of the next input token
        am, gap, nlp = [], [], []
        for a in range(0, len(ids), 256):
            lg = o.logits(hn[a:a + 256])
            t = lg.topk(2)
            am.append(t.indices[:, 0].cpu())
            gap.append((t.values[:, 0] - t.values[:, 1]).cpu())
            nx = torch.tensor(ids[a + 1:a + 257], device=DEV)
            nlp.append(lg[: len(nx)].log_softmax(-1).gather(1, nx[:, None])[:, 0].cpu())
        d["argmax"], d["top2_gap"], d["next_logprob"] = torch.cat(am), torch.cat(gap), torch.cat(nlp)
        # greedy continuation, one token at a time through the same caches
        gen, gen_logits = [], []
        lg = o.logits(hn[-1:])
        for step in range(args.gen if cast is None else 0):  # no continuation in cast mode
            gen.append(int(lg[0].argmax()))
            gen_logits.append(lg.cpu())
            if step + 1 == args.gen:
                break
            h1 = o.forward(o.embed_ids(torch.tensor(gen[-1:])), torch.tensor([len(ids) + step], device=DEV), caches)
            lg = o.logits(o.final(h1))
        if gen:
            d["gen_tokens"], d["gen_logits"] = torch.tensor(gen), torch.cat(gen_logits)
        d = {k: v.contiguous().clone() for k, v in d.items()}
        save_file(d, out_dir / f"{name}.safetensors", metadata={"rev": "10be8b0abc62", "transformers": "5.27.1"})
        ppl = float(-d["next_logprob"].mean())
        meta[name] = {"tokens": len(ids), "rows": len(rows), "mean_nll": ppl, "gen_text": tok.decode(gen),
                      "min_gen_gap": None if not gen else float(min((x.topk(2).values[0, 0] - x.topk(2).values[0, 1]) for x in gen_logits))}
        print(name, json.dumps(meta[name]), f"{time.time() - t0:.1f}s", flush=True)
        del caches, h, hn
        torch.cuda.empty_cache()
    mf = out_dir / "manifest.json"
    old = json.loads(mf.read_text()) if mf.exists() else {}
    mf.write_text(json.dumps(old | meta, indent=1))


@torch.inference_mode()
def compare(args):
    """Relative L2 per layer and sampled row, and logits KL, of one or more dump directories against `text/`."""
    from safetensors import safe_open

    for name in args.only or ["p2600", "p5000", "p9000"]:
        with safe_open(str(lib.REF_DIR / "text" / f"{name}.safetensors"), "pt") as a:
            rows = a.get_tensor("rows").tolist()
            base = {k: a.get_tensor(k) for k in a.keys() if k.startswith("hidden.") or k == "logits"}
        for d in args.dirs:
            with safe_open(str(lib.REF_DIR / d / f"{name}.safetensors"), "pt") as b:
                assert b.get_tensor("rows").tolist() == rows
                e = torch.stack([(b.get_tensor(f"hidden.{i}") - base[f"hidden.{i}"]).norm(dim=-1)
                                 / base[f"hidden.{i}"].norm(dim=-1) for i in range(52)])  # [52, R]
                lb = b.get_tensor("logits")
            p, q = base["logits"].log_softmax(-1).double(), lb.log_softmax(-1).double()
            kl = (p.exp() * (p - q)).sum(-1)
            print(f"\n{name} {d}: mean over layers+rows {e.mean():.3e}; KL mean {kl.mean():.2e} max {kl.max():.2e} "
                  f"(row {rows[int(kl.argmax())]}); top-1 equal {(p.argmax(-1) == q.argmax(-1)).sum()}/{len(rows)}")
            worst = e.amax(0)
            print("  rows with the largest error: " + ", ".join(
                f"{rows[j]} {worst[j]:.2e} (layer {int(e[:, j].argmax())})" for j in worst.argsort(descending=True)[:6]))
            print("  layer: mean / max over rows: " + "  ".join(
                f"{i}: {e[i].mean():.1e}/{e[i].max():.1e}" for i in (0, 10, 20, 28, 35, 44, 51)))


@torch.inference_mode()
def kld_cast(args):
    """Per-row KL(w4a16 || w4a16 with f16 casts) at the stored rows of one KL token set, for several rounding samples.
    Seed -1 repeats the f32 run and must reproduce the stored logits. Writes kld/{set}.f16casts.safetensors."""
    from safetensors.torch import load_file

    ref = load_file(lib.REF_DIR / "kld" / f"{args.set}.w4a16.safetensors")
    install_tap_attention()
    ids, rows = ref["input_ids"], ref["rows"]
    o = lib.TextOracle(attn="glimmer_tap")
    tok = lib.tokenizer()
    kls, seeds = [], [-1, 0, 1, 2]
    for seed in seeds:
        cast = lib.F16Casts(seed) if seed >= 0 else None
        Q_CAST[:] = [cast] if cast else []
        h, pos = o.embed_ids(ids), torch.arange(len(ids), device=DEV)
        for i in range(o.cfg.num_hidden_layers):
            mod = o.layer(i)
            hooks = cast.install(mod) if cast else []
            h = o.run_layer(mod, i, h, pos, lib.F16Cache(cast) if cast else LayerCache(keep=False))
            for x in hooks:
                x.remove()
            TAPS.clear()
            o.release(i)
        hn = o.final(h[rows.to(DEV)])
        hn = cast(hn) if cast else hn
        kl = []
        for a in range(0, len(rows), 64):
            p = ref["logits"][a:a + 64].to(DEV).log_softmax(-1)
            kl.append((p.exp() * (p - o.logits(hn[a:a + 64]).log_softmax(-1))).sum(-1).cpu())
        kls.append(torch.cat(kl))
        print(f"{args.set} seed {seed:2d}: mean KL {kls[-1].mean():.3e} median {kls[-1].median():.3e} max {kls[-1].max():.3e}",
              flush=True)
    k = torch.stack(kls)
    save_file({"rows": rows, "seeds": torch.tensor(seeds), "kl": k}, lib.REF_DIR / "kld" / f"{args.set}.f16casts.safetensors")
    worst = k[1:].amax(0)
    print("largest over the cast samples (position: KL s0 s1 s2, oracle top-2 gap, token -> next)")
    for j in worst.argsort(descending=True)[:20].tolist():
        r, t = int(rows[j]), ref["logits"][j].topk(2).values
        print(f"  {r:5d}: " + " ".join(f"{float(x):.2e}" for x in k[1:, j]) + f"  gap {float(t[0] - t[1]):.2f}  "
              f"{tok.decode(ids[r:r + 1])!r} -> {tok.decode(ids[r + 1:r + 2])!r}")


@torch.inference_mode()
def norm_check(args):
    tok = lib.tokenizer()
    o = lib.TextOracle()
    for name, text in (("wikitext", (CORPORA / "wikitext2_test.txt").read_text()[5000:12000]),
                       ("code", (CORPORA / "grout_code.txt").read_text()[5000:12000])):
        ids = ([200000] + tok.encode(text, add_special_tokens=False))[:1500]
        caches = [LayerCache(keep=False) for _ in range(52)]
        h = o.forward(o.embed_ids(torch.tensor(ids)), torch.arange(len(ids), device=DEV), caches)
        base = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-5)
        nx = torch.tensor(ids[1:], device=DEV)
        for label, w in (("w * rms(x)", o.norm.weight), ("(1 + w) * rms(x)", 1 + o.norm.weight)):
            nll, hit = 0.0, 0
            for a in range(0, len(nx), 256):
                lp = o.logits((base * w)[a:a + 256][: len(nx) - a]).log_softmax(-1)
                t = nx[a:a + 256]
                nll -= float(lp.gather(1, t[:, None]).sum())
                hit += int((lp.argmax(-1) == t).sum())
            print(f"{name:9s} {label:18s} nll {nll / len(nx):.4f}  top-1 {hit / len(nx):.3f}  ({len(nx)} positions)",
                  flush=True)
    if (lib.BF16_DIR / "model.safetensors.index.json").exists():
        try:
            w = lib.Ckpt(lib.BF16_DIR).get(lib.TEXT + "norm.weight").float()
            same = bool((w == o.norm.weight.cpu()).all())
            print(f"BF16 checkpoint norm.weight: mean {float(w.mean()):.4f} min {float(w.min())} max {float(w.max())} "
                  f"mean|w| {float(w.abs().mean()):.3f}; identical to the NVFP4 checkpoint: {same}")
        except FileNotFoundError as e:
            print("BF16 checkpoint shard not there yet:", e)


@torch.inference_mode()
def generate(args):
    tok = lib.tokenizer()
    o = lib.TextOracle()
    for q in args.prompt or ["What is the capital of Australia, and why is it not Sydney? Two sentences.",
                             "Write a Rust function that returns the n-th Fibonacci number iteratively."]:
        ids = chat_ids(tok, [{"role": "user", "content": q}], reasoning_effort="low")
        t0 = time.time()
        out, _ = o.generate(ids, args.n, act_mode=args.act, kv=args.kv)
        print(f"--- {q!r} ({len(ids)} prompt tokens, {len(out)} new, {time.time() - t0:.0f}s)\n{tok.decode(out)}", flush=True)


@torch.inference_mode()
def selftest(args):
    from transformers.models.muse_glimmer import modeling_muse_glimmer as mg
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig

    torch.manual_seed(0)
    cfg = MuseGlimmerTextConfig(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=8,
                                num_attention_heads=4, num_key_value_heads=2, head_dim=32, sliding_window=8,
                                pad_token_id=0, rope_parameters={"rope_type": "default", "rope_theta": 500000.0})
    cfg._attn_implementation = "sdpa"
    model = mg.MuseGlimmerTextModel(cfg).eval()
    for p in model.parameters():
        p.data.normal_(0, 0.5)
    ids = torch.randint(0, 512, (1, 60))
    want = model(input_ids=ids, use_cache=False).last_hidden_state[0]
    o = lib.TextOracle.__new__(lib.TextOracle)
    o.cfg, o.rotary = cfg, model.rotary_emb
    worst = 0.0
    for chunk in (60, 7, 8, 1):
        caches = [LayerCache() for _ in range(8)]
        hs = []
        for a in range(0, 60, chunk):
            h = model.embed_tokens(ids[:, a:a + chunk])[0]
            pos = torch.arange(a, a + h.shape[0])
            for i, layer in enumerate(model.layers):
                h = o.run_layer(layer, i, h, pos, caches[i])
            hs.append(model.norm(h))
        err = float((torch.cat(hs) - want).abs().max() / want.abs().max())
        worst = max(worst, err)
        print(f"chunk {chunk:2d}: max rel err vs upstream model {err:.2e}")
    # quantizer spot checks
    grid = torch.tensor([0.25, 0.75, 1.25, 2.5, 3.5, 5.0, 7.0, -0.25, -5.0])
    assert lib.e2m1_rne(grid).tolist() == [0.0, 1.0, 1.0, 2.0, 4.0, 4.0, 6.0, -0.0, -4.0], lib.e2m1_rne(grid)
    assert worst < 2e-5, worst
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("selftest")
    sp.add_parser("norm-check")
    g = sp.add_parser("generate")
    g.add_argument("--prompt", action="append")
    g.add_argument("-n", type=int, default=160)
    g.add_argument("--act", default="a16", choices=["a16", "static", "dynamic"])
    g.add_argument("--kv", default="full", choices=["full", "nvfp4", "nvfp4_own"])
    d = sp.add_parser("dump")
    d.add_argument("--out", type=Path)
    d.add_argument("--only", nargs="*")
    d.add_argument("--gen", type=int, default=16)
    d.add_argument("--cast", choices=["f16", "f16p"],
                   help="round to f16 where the engine does (f16p: softmax weights too); writes text_<cast>_s<seed>/")
    d.add_argument("--seed", type=int, default=0, help="> 0: jittered rounding, an independent noise sample")
    k = sp.add_parser("kld-cast")
    k.add_argument("--set", default="tools")
    c = sp.add_parser("compare")
    c.add_argument("dirs", nargs="+", help="dump directories under muse_glimmer_ref/, e.g. text_f16_s0")
    c.add_argument("--only", nargs="*")
    args = ap.parse_args()
    {"selftest": selftest, "norm-check": norm_check, "generate": generate, "dump": dump,
     "compare": compare, "kld-cast": kld_cast}[args.cmd](args)


if __name__ == "__main__":
    main()
