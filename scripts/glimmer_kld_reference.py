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
"""Full-vocabulary KL of quantization policies against the BF16 Muse-Glimmer-1.5 model, teacher-forced (gate G2), plus
the activation range audit and the reference files for the Rust engine (gate G1).

Layer-major: each layer of either checkpoint is loaded once and every variant runs through it, so neither model has
to fit in memory. KL is computed on the GPU over all 202048 logits at every position; only aggregates are printed.

    gpu-run -m "glimmer kld" -M 10 -- uv run scripts/glimmer_kld_reference.py run
  subcommands:
    tokens   build the fixed token sets (<hf_models>/muse_glimmer_ref/kld/tokens.safetensors); done once, by `run` too
    run      all variants, G2 table, reference files {set}.{w4a16,bf16}.safetensors
    audit    max-abs / f16 overflow / underflow / quantizer saturation per op (W4A16 forward)

Variants (weights / MLP activations / K,V of the 13 global layers):
    bf16        BF16 checkpoint, f32 arithmetic: the reference P in KL(P || Q)
    w4a16       NVFP4 weights, nothing else quantized
    static      + MLP inputs through NVFP4 with the checkpoint's input_scale
    dynamic     + MLP inputs through NVFP4 with a per-token scale (the QAT recipe)
    kv          w4a16 + NVFP4 K/V, a chunk sees its own quantized K/V (no chunk dependence)
    kvown       w4a16 + NVFP4 K/V, chunks of 2048 see their own K/V unquantized
    static_kv / dynamic_kv   both
    f16 / b16   w4a16 with every linear input and Q, K, V rounded to f16 / bf16 (residual stay f32)
"""

from __future__ import annotations

import argparse
import json
import math
import time

import torch
from safetensors.torch import load_file, save_file

import glimmer_ref_lib as lib
from glimmer_ref_lib import DEV, LayerCache
from glimmer_reference import CORPORA, chat_ids, install_tap_attention

OUT = lib.REF_DIR / "kld"
VARIANTS = {  # act mode, kv mode, rounding dtype of linear inputs and Q/K/V
    "w4a16": ("a16", "full", None), "static": ("static", "full", None), "dynamic": ("dynamic", "full", None),
    "kv": ("a16", "nvfp4", None), "kvown": ("a16", "nvfp4_own", None), "static_kv": ("static", "nvfp4", None),
    "dynamic_kv": ("dynamic", "nvfp4", None), "f16": ("a16", "full", torch.float16),
    "b16": ("a16", "full", torch.bfloat16),
}
CHUNK = 2048


def tool_chat(code: str) -> tuple[list[dict], list[dict]]:
    def fn(name, desc, **props):
        return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
            "type": "object", "properties": {k: {"type": v[0], "description": v[1]} for k, v in props.items()},
            "required": list(props)}}}

    tools = [
        fn("read_file", "Read a text file and return its lines.", path=("string", "File path"),
           offset=("integer", "First line"), limit=("integer", "Number of lines")),
        fn("grep", "Search files with a regular expression.", pattern=("string", "Regex"), path=("string", "Directory")),
        fn("edit_file", "Replace text in a file.", path=("string", "File path"), old=("string", "Text to replace"),
           new=("string", "Replacement")),
        fn("bash", "Run a shell command and return its output.", command=("string", "Command line")),
    ]
    lines = code.splitlines()
    part = ["\n".join(lines[a:a + 60]) for a in (400, 900, 1500, 2200)]
    n = iter(range(100))

    def call(name, **a):
        return {"id": f"call_{next(n)}", "type": "function", "function": {"name": name, "arguments": a}}

    msgs: list[dict] = [{"role": "system", "content": "You are a careful coding agent working in a Rust repository."},
                        {"role": "user", "content": "The build prints a warning about an unused variable in the kernels. "
                                                    "Find it, fix it, and make sure the tests still pass."}]
    steps = [
        ("Let me look for the warning first.", call("bash", command="cargo build 2>&1 | grep -A6 warning"),
         "warning: unused variable: `stride`\n  --> src/kernels.rs:431:9\n   |\n431 |     let stride = shape[1];\n"
         "   |         ^^^^^^ help: if this is intentional, prefix it with an underscore: `_stride`"),
        ("The warning points at src/kernels.rs line 431. I should read the surrounding code.",
         call("read_file", path="src/kernels.rs", offset=400, limit=60), part[0]),
        ("I want to see whether `stride` is used anywhere else before removing it.",
         call("grep", pattern="stride", path="src"), part[1]),
        ("It is not used in this function. Remove the binding.",
         call("edit_file", path="src/kernels.rs", old="    let stride = shape[1];\n", new=""), "ok: 1 replacement"),
        ("Now check that everything still builds and the tests pass.",
         call("bash", command="cargo test --lib 2>&1 | tail -5"),
         "test kernels::tests::rms_norm ... ok\ntest result: ok. 214 passed; 0 failed; 3 ignored; finished in 4.81s"),
    ]
    for think, tc, result in steps:
        msgs += [{"role": "assistant", "reasoning_content": think, "content": None, "tool_calls": [tc]},
                 {"role": "tool", "tool_call_id": tc["id"], "content": result}]
    msgs += [{"role": "assistant", "content": "I removed the unused `stride` binding in `src/kernels.rs`. The crate "
                                              "builds without warnings and all 214 library tests pass."},
             {"role": "user", "content": "Thanks. Now explain what this part of the code does:\n\n" + part[2]},
             {"role": "assistant", "reasoning_content": "The user wants an explanation of the pasted code.",
              "content": None, "tool_calls": [call("read_file", path="src/engine.rs", offset=2200, limit=60)]}]
    msgs += [{"role": "tool", "tool_call_id": msgs[-1]["tool_calls"][0]["id"], "content": part[3]}]
    return msgs, tools


def build_tokens() -> dict[str, torch.Tensor]:
    path = OUT / "tokens.safetensors"
    if path.exists():
        return load_file(path)
    tok = lib.tokenizer()
    bos = [200000]
    code, wiki = (CORPORA / "grout_code.txt").read_text(), (CORPORA / "wikitext2_test.txt").read_text()
    multi, rust = (CORPORA / "wiki_multilingual.txt").read_text(), (CORPORA / "rust_long.txt").read_text()

    def enc(s, n):
        return (bos + tok.encode(s, add_special_tokens=False))[:n]

    msgs, tools = tool_chat(code)
    para = wiki[300000:303000]
    sets = {"code": enc(code[60000:], 4096), "tools": chat_ids(tok, msgs, tools=tools),
            "prose": enc(wiki[150000:], 4096), "multilingual": enc(multi, 6000),
            "repeat": enc("\n\n".join([para] * 4), 2600), "long": enc(rust[100000:], 12288)}
    out = {k: torch.tensor(v, dtype=torch.int64) for k, v in sets.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    save_file(out, path)
    return out


def round_hooks(mod, dt):
    """Round the inputs of all linears to `dt` (what the engine's GEMM operands are)."""
    return [mod.get_submodule(n).register_forward_pre_hook(lambda m, a: (a[0].to(dt).float(),)) for n in lib.LINEARS]


class RoundCache(LayerCache):
    def __init__(self, dt, **kw):
        super().__init__(**kw)
        self.dt = dt

    def update(self, k, v, layer_idx, kwargs=None, **_):
        return super().update(k.to(self.dt).float(), v.to(self.dt).float(), layer_idx)


def step(o, mod, i, h, variant, stats=None):
    act, kv, dt = variant
    if o.cfg.layer_types[i] != "full_attention":
        kv = "full"
    chunk = CHUNK if kv == "nvfp4_own" else h.shape[0]
    cache = LayerCache(kv, keep=chunk < h.shape[0]) if dt is None else RoundCache(dt, kv=kv, keep=False)
    hooks = round_hooks(mod, dt) if dt is not None else []
    if dt is not None:
        hooks.append(mod.self_attn.qk_norm.register_forward_hook(lambda m, a, out: out.to(dt).float()))
    outs = [o.run_layer(mod, i, h[a:a + chunk], torch.arange(a, min(a + chunk, h.shape[0]), device=DEV), cache, act,
                        stats) for a in range(0, h.shape[0], chunk)]
    for x in hooks:
        x.remove()
    return torch.cat(outs)


def dense_f16(p, block=25256):
    """The whole head, dequantized in blocks (the f32 form would need 5 GiB at once)."""
    return torch.cat([p.dense(slice(a, a + block)).half() for a in range(0, p.w.shape[0], block)])


class Agg:
    def __init__(self):
        self.kl, self.agree, self.nll, self.gap = [], [], [], []

    def row(self, base=None):
        kl, ag = torch.cat(self.kl).double(), torch.cat(self.agree).double()
        nll = torch.cat(self.nll).double()
        d = {"kl_mean": float(kl.mean()), "kl_p99": float(kl.quantile(0.99)) if kl.numel() < 1 << 24 else math.nan,
             "kl_max": float(kl.max()), "top1_disagree": 1 - float(ag.mean()), "nll": float(nll.mean())}
        if base is not None:
            x = nll - torch.cat(base.nll).double()
            d["dloss"], d["dloss_se"] = float(x.mean()), float(x.std() / math.sqrt(x.numel()))
        return d


@torch.inference_mode()
def run(args):
    toks = build_tokens()
    if args.sets:
        toks = {k: v for k, v in toks.items() if k in args.sets}
    names = [v for v in VARIANTS if not args.variants or v in args.variants or v == "w4a16"]
    q, f = lib.TextOracle(resident=False), lib.TextOracle(lib.BF16_DIR, resident=False, round_f16=False)
    hid = {v: {s: q.embed_ids(t) for s, t in toks.items()} for v in names}
    hid["bf16"] = {s: f.embed_ids(t) for s, t in toks.items()}
    stats: dict[str, dict] = {}
    t0 = time.time()
    for i in range(args.max_layers or q.cfg.num_hidden_layers):
        mod = f.layer(i)
        for s in toks:
            hid["bf16"][s] = step(f, mod, i, hid["bf16"][s], ("a16", "full", None))
        f.release(i)
        mod = q.layer(i)
        for v in names:
            st = stats.setdefault(v, {}) if v in ("static", "dynamic") else None
            for s in toks:
                hid[v][s] = step(q, mod, i, hid[v][s], VARIANTS[v], st)
        q.release(i)
        torch.cuda.empty_cache()
        if i % 8 == 0:
            print(f"layer {i} {time.time() - t0:.0f}s", flush=True)
    heads = {"q": dense_f16(q.head), "f": f.head.w}
    q._head = f._head = None
    agg = {v: {s: Agg() for s in toks} for v in [*hid, "plus1norm"]}
    for s, ids in toks.items():
        n = len(ids)
        stride = 8
        keep = {"w4a16": [], "bf16": []}
        topk = {"w4a16": [], "bf16": []}
        hn = {v: (f if v == "bf16" else q).final(hid[v][s]) for v in hid}
        hw = hid["w4a16"][s]
        hn["plus1norm"] = hn["w4a16"] + hw * torch.rsqrt(hw.pow(2).mean(-1, keepdim=True) + 1e-5)
        for a in range(0, n, 256):
            lps = {}
            for v in hn:
                w = heads["f" if v == "bf16" else "q"]
                x = hn[v][a:a + 256]
                lg = torch.cat([x @ w[b:b + 25256].float().T for b in range(0, w.shape[0], 25256)], -1)
                lg = lib.TextOracle.softcap(lg)
                lps[v] = lg.log_softmax(-1)
                if v in keep:
                    keep[v].append(lg[(-a) % stride::stride].cpu())
                    t = lps[v].topk(256)
                    tail = -torch.expm1(t.values.logsumexp(-1))
                    topk[v].append((t.indices.int().cpu(), t.values.cpu(), tail.clamp_min(0).cpu()))
            p = lps["bf16"]
            nx = ids[a + 1:a + 257].to(DEV)
            for v, lq in lps.items():
                g = agg[v][s]
                g.kl.append((p.exp() * (p - lq)).sum(-1).cpu())
                g.agree.append((lq.argmax(-1) == p.argmax(-1)).cpu())
                g.nll.append(-lq[: len(nx)].gather(1, nx[:, None])[:, 0].cpu())
        if not args.no_save:
            for v in keep:
                ix, vals, tail = (torch.cat(z) for z in zip(*topk[v]))
                d = {"input_ids": ids, "rows": torch.arange(0, n, stride), "logits": torch.cat(keep[v]),
                     "topk_ids": ix, "topk_logprobs": vals, "tail_mass": tail,
                     "next_logprob": -torch.cat(agg[v][s].nll)}
                save_file({k: x.contiguous() for k, x in d.items()}, OUT / f"{s}.{v}.safetensors")
    res = {}
    print(f"\n{'variant':11s} {'set':13s} {'n':>6s} {'KL mean':>9s} {'KL p99':>8s} {'KL max':>7s} {'top1 dis':>8s} "
          f"{'NLL':>7s} {'dNLL vs bf16':>19s} {'dNLL vs w4a16':>20s}")
    for v in agg:
        rows = dict(agg[v])
        tot = Agg()
        base, bw = Agg(), Agg()
        for s in toks:
            for src, dst in ((agg[v][s], tot), (agg["bf16"][s], base), (agg["w4a16"][s], bw)):
                for k in ("kl", "agree", "nll"):
                    getattr(dst, k).extend(getattr(src, k))
        for s, g in [*rows.items(), ("ALL", tot)]:
            b = base if s == "ALL" else agg["bf16"][s]
            w = bw if s == "ALL" else agg["w4a16"][s]
            r, rw = g.row(b), g.row(w)
            r["dloss_w4a16"], r["dloss_w4a16_se"] = rw["dloss"], rw["dloss_se"]
            r["n"] = sum(x.numel() for x in g.kl)
            res[f"{v}/{s}"] = r
            print(f"{v:11s} {s:13s} {r['n']:6d} {r['kl_mean']:9.5f} {r['kl_p99']:8.4f} {r['kl_max']:7.3f} "
                  f"{r['top1_disagree']:8.4f} {r['nll']:7.4f} {r['dloss']:+9.5f} ±{r['dloss_se']:.5f}  "
                  f"{r['dloss_w4a16']:+9.5f} ±{r['dloss_w4a16_se']:.5f}", flush=True)
    print("\nMLP activation quantizer totals (all layers and sets)")
    for v, st in stats.items():
        for m, x in st.items():
            print(f"{v:8s} {m:14s} saturated blocks {x['saturated_blocks'] / x['blocks']:.3e}  blocks below 2^-10 "
                  f"{x['floor_blocks'] / x['blocks']:.3e}  relative rms error {math.sqrt(x['sq_err'] / x['sq']):.4f}")
    OUT.mkdir(parents=True, exist_ok=True)
    tag = args.tag or "results"
    (OUT / f"{tag}.json").write_text(json.dumps({"table": res, "quantizer": stats}, indent=1))
    print(f"total {time.time() - t0:.0f}s")


@torch.inference_mode()
def audit(args):
    """Per-op range statistics over all token sets, W4A16 forward."""
    from glimmer_reference import TAPS

    install_tap_attention()
    toks = build_tokens()
    o = lib.TextOracle(resident=False, attn="glimmer_tap")
    acc: dict[str, dict] = {}

    def add(op, layer, x):
        x = x.float()
        ax = x.abs()
        h16 = x.half().float()
        b16 = x.bfloat16().float()
        nz = ax > 0
        d = acc.setdefault(op, {"max": 0.0, "layer": -1, "n": 0, "over": 0, "zero": 0, "sub": 0, "sq": 0.0, "e16": 0.0,
                                "eb16": 0.0, "nonfinite": 0})
        m = float(ax.max())
        if m > d["max"]:
            d["max"], d["layer"] = m, layer
        d["n"] += x.numel()
        d["nonfinite"] += int((~torch.isfinite(x)).sum())
        d["over"] += int(torch.isinf(h16).sum())
        d["zero"] += int(((h16 == 0) & nz).sum())
        d["sub"] += int(((ax < 2.0 ** -14) & nz).sum())
        d["sq"] += float((x.double() ** 2).sum())
        fin = torch.isfinite(h16)
        d["e16"] += float(((h16 - x)[fin].double() ** 2).sum())
        d["eb16"] += float(((b16 - x).double() ** 2).sum())

    names = {"self_attn.q_proj": "q", "self_attn.k_proj": "k", "self_attn.v_proj": "v", "self_attn.gate_proj": "gate",
             "self_attn.o_proj": "o", "mlp.gate_proj": "mlp_gate", "mlp.up_proj": "mlp_up", "mlp.down_proj": "down",
             "input_layernorm": "input_norm", "post_attention_layernorm": "post_attn_norm",
             "pre_feedforward_layernorm": "pre_ff_norm", "post_feedforward_layernorm": "post_ff_norm"}
    hid = {s: o.embed_ids(t) for s, t in toks.items()}
    for s in toks:
        add("embed_norm", -1, hid[s])
    for i in range(o.cfg.num_hidden_layers):
        mod = o.layer(i)
        hs = [mod.get_submodule(m).register_forward_hook(lambda _m, a, out, op=op, i=i: add(op, i, out))
              for m, op in names.items()]
        hs.append(mod.mlp.down_proj.register_forward_pre_hook(lambda _m, a, i=i: add("down_in (silu*up)", i, a[0])))
        hs.append(mod.self_attn.o_proj.register_forward_pre_hook(lambda _m, a, i=i: add("attn_gated", i, a[0])))
        for s in toks:
            hid[s] = step(o, mod, i, hid[s], ("a16", "full", None))
            add("q_attn (norm*3.87, rope)", i, TAPS["q_attn"])
            add("attn", i, TAPS["attn"])
            add("residual", i, hid[s])
        for x in hs:
            x.remove()
        o.release(i)
        print(f"layer {i}", flush=True) if i % 8 == 0 else None
    for s in toks:
        hn = o.final(hid[s])
        add("final_norm", 52, hn)
        for a in range(0, len(hn), 1024):
            add("lm_head raw", 52, o.raw_logits(hn[a:a + 128]))
    print(f"{'op':26s} {'max abs':>10s} {'layer':>5s} {'rms':>9s} {'f16 inf':>8s} {'->0':>9s} {'subnormal':>9s} "
          f"{'f16 relerr':>10s} {'bf16 relerr':>11s} nonfinite")
    for op, d in acc.items():
        sq = math.sqrt(d["sq"])
        print(f"{op:26s} {d['max']:10.2f} {d['layer']:5d} {sq / math.sqrt(d['n']):9.4f} {d['over']:8d} "
              f"{d['zero'] / d['n']:9.2e} {d['sub'] / d['n']:9.2e} {math.sqrt(d['e16']) / sq:10.2e} "
              f"{math.sqrt(d['eb16']) / sq:11.2e} {d['nonfinite']}")
    (OUT / "audit.json").write_text(json.dumps(acc, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("tokens")
    sp.add_parser("audit")
    r = sp.add_parser("run")
    r.add_argument("--variants", nargs="*")
    r.add_argument("--sets", nargs="*")
    r.add_argument("--no-save", action="store_true")
    r.add_argument("--tag")
    r.add_argument("--max-layers", type=int, help="debug: stop early, numbers are meaningless")
    args = ap.parse_args()
    if args.cmd == "tokens":
        for k, v in build_tokens().items():
            print(k, len(v))
    else:
        {"run": run, "audit": audit}[args.cmd](args)


if __name__ == "__main__":
    main()
