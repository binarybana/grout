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
    check    the emulated quantizers and the MXFP8 attention on small tensors
    report   G2 table from the results of one or more tags
    audit    max-abs / f16 overflow / underflow / quantizer saturation per op (W4A16 forward)
    long     BF16 references of the long sets code, tools, prose (131,072 tokens) in <hf_models>/muse_glimmer_ref/kld_long,
             logits at sampled rows around 8K, 32K, 64K, 96K and the end, and densely where decode mode reads them

Variants (weights / MLP activations / K,V of the 13 global layers):
    bf16        BF16 checkpoint, f32 arithmetic: the reference P in KL(P || Q)
    w4a16       NVFP4 weights, nothing else quantized
    static      + MLP inputs through NVFP4 with the checkpoint's input_scale
    dynamic     + MLP inputs through NVFP4 with a per-token scale (the QAT recipe)
    kv          w4a16 + NVFP4 K/V, a chunk sees its own quantized K/V (no chunk dependence)
    kvown       w4a16 + NVFP4 K/V, chunks of 2048 see their own K/V unquantized
    static_kv / dynamic_kv   both
    <gemm>, <gemm>+kvown, <gemm>+att8, <gemm>+att8rot   phase 0 of the prefill work, only when named in --variants:
        <gemm> = mx8_all | mx8_mlp   weights re-blocked to MXFP8, inputs dynamic MXFP8 (all linears / MLP only)
                 a8_all | a8_mlp     exact weights, inputs dynamic MXFP8
                 w8_all | w8_mlp     MXFP8 weights, exact inputs
                 mx8_mlp_fp4x2_attn      mx8 on the MLP, fp4x2 on q, k, v, gate, o
                 fp4x2_all | fp4x2_mlp   exact weights, inputs as a sum of two dynamic NVFP4 terms
                 fp4x2s_all          fp4x2_all with one global scale per token for both terms (as moe_pack_fp4)
                 w4a16 | dynamic
        +att8 / +att8rot = kvown with MXFP8 attention on the global layers, without / with Hadamard rotation of Q and K
    f16 / b16   w4a16 with every linear input and Q, K, V rounded to f16 / bf16 (residual stay f32)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import NamedTuple

import torch
from safetensors.torch import load_file, save_file

import glimmer_ref_lib as lib
from glimmer_ref_lib import DEV, LayerCache
from glimmer_reference import CORPORA, chat_ids, install_tap_attention

OUT = lib.REF_DIR / "kld"


class V(NamedTuple):
    act: str = "a16"                  # MLP inputs: a16, static, dynamic (NVFP4)
    kv: str = "full"
    dt: torch.dtype | None = None     # rounding of linear inputs and Q/K/V
    weights: str = ""                 # linears with MXFP8 weights: "", mlp, attn, all
    inputs: tuple = ()                # (mx8 | fp4x2, linears) pairs
    mx8_rot: bool | None = None       # MXFP8 attention on the global layers; True = Hadamard rotation


G2_VARIANTS = {
    "w4a16": V(), "static": V("static"), "dynamic": V("dynamic"), "kv": V(kv="nvfp4"), "kvown": V(kv="nvfp4_own"),
    "static_kv": V("static", "nvfp4"), "dynamic_kv": V("dynamic", "nvfp4"), "f16": V(dt=torch.float16),
    "b16": V(dt=torch.bfloat16),
}
GEMMS = {"w4a16": V(), "dynamic": V("dynamic")}
for _s in ("all", "mlp"):
    GEMMS |= {f"mx8_{_s}": V(weights=_s, inputs=(("mx8", _s),)), f"a8_{_s}": V(inputs=(("mx8", _s),)),
              f"w8_{_s}": V(weights=_s), f"fp4x2_{_s}": V(inputs=(("fp4x2", _s),))}
GEMMS["fp4x2s_all"] = V(inputs=(("fp4x2s", "all"),))
GEMMS["mx8_mlp_fp4x2_attn"] = V(weights="mlp", inputs=(("mx8", "mlp"), ("fp4x2", "attn")))
VARIANTS = G2_VARIANTS | {k: v for k, v in GEMMS.items() if k not in G2_VARIANTS}
for _n, _v in GEMMS.items():
    VARIANTS |= {f"{_n}+kvown": _v._replace(kv="nvfp4_own"), f"{_n}+att8": _v._replace(kv="nvfp4_own", mx8_rot=False),
                 f"{_n}+att8rot": _v._replace(kv="nvfp4_own", mx8_rot=True)}
del VARIANTS["w4a16+kvown"]  # = kvown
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


def in_scope(scope: str) -> list[str]:
    return [n for n in lib.LINEARS if scope == "all" or (scope and n.startswith({"mlp": "mlp", "attn": "self"}[scope]))]


def input_hooks(mod, quant, scope, stats):
    """Quantize the inputs of the linears in scope, once per tensor (q, k, v, gate share one; so do mlp gate and up)."""
    memo = {}

    def pre(name):
        def f(m, a):
            if memo.get("x") is not a[0]:
                st = stats.setdefault(name, {}) if stats is not None else None
                memo.update(x=a[0], y=quant(a[0], stats=st))
            return (memo["y"],)
        return f

    return [mod.get_submodule(n).register_forward_pre_hook(pre(n)) for n in in_scope(scope)]


def step(o, mod, i, h, variant: V, stats=None, w8=None):
    act, kv, dt = variant[:3]
    glob = o.cfg.layer_types[i] == "full_attention"
    if not glob:
        kv = "full"
    chunk = CHUNK if kv == "nvfp4_own" or h.shape[0] > 16384 else h.shape[0]
    cache = LayerCache(kv, keep=chunk < h.shape[0]) if dt is None else RoundCache(dt, kv=kv, keep=False)
    hooks = round_hooks(mod, dt) if dt is not None else []
    if dt is not None:
        hooks.append(mod.self_attn.qk_norm.register_forward_hook(lambda m, a, out: out.to(dt).float()))
    for fmt, scope in variant.inputs:
        hooks += input_hooks(mod, {"mx8": lib.mx8_fake_quant, "fp4x2": lib.fp4x2_fake_quant,
                                   "fp4x2s": lib.fp4x2_shared_fake_quant}[fmt], scope, stats)
    swapped = {n: mod.get_submodule(n)._parameters["weight"] for n in in_scope(variant.weights)}
    for n in swapped:
        mod.get_submodule(n)._parameters["weight"] = w8[n]
    mod.self_attn.mx8_rot = variant.mx8_rot if glob else None

    def sample(a):  # on long texts, attention statistics only from every fourth chunk (they cost more than the forward)
        mod.self_attn.mx8_stats = stats if h.shape[0] <= 16384 or a // chunk % 4 == 3 else None
        return stats

    outs = [o.run_layer(mod, i, h[a:a + chunk], torch.arange(a, min(a + chunk, h.shape[0]), device=DEV), cache, act,
                        sample(a)) for a in range(0, h.shape[0], chunk)]
    mod.self_attn.mx8_rot = mod.self_attn.mx8_stats = None
    for n, w in swapped.items():
        mod.get_submodule(n)._parameters["weight"] = w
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
            x = kl - torch.cat(base.kl).double()
            d["dkl"], d["dkl_se"] = float(x.mean()), float(x.std() / math.sqrt(x.numel()))
        return d


@torch.inference_mode()
def run(args):
    toks = build_tokens()
    if args.sets:
        toks = {k: v for k, v in toks.items() if k in args.sets}
    if args.long:
        assert args.no_save and args.tag
        ids = lib.tokenizer().encode((CORPORA / "rust_long.txt").read_text(), add_special_tokens=False)
        toks = {f"rust{args.long}": torch.tensor([200000] + ids)[:args.long]}
    if bad := set(args.variants or []) - set(VARIANTS):
        raise SystemExit(f"unknown variants {bad}")
    names = [v for v in VARIANTS if v == "w4a16" or v in (args.variants or G2_VARIANTS)]
    lib.install_mx8_attention()
    q, f = lib.TextOracle(resident=False, attn="glimmer_mx8"), lib.TextOracle(lib.BF16_DIR, resident=False, round_f16=False)
    hid = {v: {s: q.embed_ids(t) for s, t in toks.items()} for v in names}
    hid["bf16"] = {s: f.embed_ids(t) for s, t in toks.items()}
    stats: dict[str, dict] = {}
    t0 = time.time()
    for i in range(args.max_layers or q.cfg.num_hidden_layers):
        mod = f.layer(i)
        for s in toks:
            hid["bf16"][s] = step(f, mod, i, hid["bf16"][s], V())
        f.release(i)
        mod = q.layer(i)
        w8 = {}
        if any(VARIANTS[v].weights for v in names):
            st = stats.setdefault("mx8 weights", {})
            w8 = {n: mod._packed[n].dense_mx8(st.setdefault(n, {})) for n in lib.LINEARS}
        for v in names:
            plain = VARIANTS[v]._replace(kv="full") == V() or v in ("kv", "f16", "b16")
            st = None if plain else stats.setdefault(v, {})
            for s in toks:
                hid[v][s] = step(q, mod, i, hid[v][s], VARIANTS[v], st, w8)
        del w8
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
                if v in keep and not args.no_save:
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
    print(f"\n{'variant':18s} {'set':13s} {'n':>6s} {'KL mean':>9s} {'KL p99':>8s} {'KL max':>7s} {'top1 dis':>8s} "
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
            r["dkl_w4a16"], r["dkl_w4a16_se"] = rw["dkl"], rw["dkl_se"]
            r["n"] = sum(x.numel() for x in g.kl)
            res[f"{v}/{s}"] = r
            print(f"{v:18s} {s:13s} {r['n']:6d} {r['kl_mean']:9.5f} {r['kl_p99']:8.4f} {r['kl_max']:7.3f} "
                  f"{r['top1_disagree']:8.4f} {r['nll']:7.4f} {r['dloss']:+9.5f} ±{r['dloss_se']:.5f}  "
                  f"{r['dloss_w4a16']:+9.5f} ±{r['dloss_w4a16_se']:.5f}", flush=True)
    print("\nquantizer totals (all layers and sets)")
    for v, st in stats.items():
        for m, x in st.items():
            extra = ""
            if "lost" in x:
                extra = f"  probability mass rounded to 0: mean {x['lost'] / x['mass']:.2e}, worst row {x['lost_max']:.2e}"
            if "blocks" in x:
                extra = (f"  saturated blocks {x['saturated_blocks'] / x['blocks']:.3e}  blocks below 2^-10 "
                         f"{x['floor_blocks'] / x['blocks']:.3e}")
            print(f"{v:18s} {m:17s} relative rms error {math.sqrt(x['sq_err'] / x['sq']):.5f}{extra}")
    OUT.mkdir(parents=True, exist_ok=True)
    tag = args.tag or "results"
    (OUT / f"{tag}.json").write_text(json.dumps({"table": res, "quantizer": stats}, indent=1))
    report([tag])
    for s in (s for s, t in toks.items() if len(t) > 16384):
        print(f"\n{s}: KL mean (ratio to w4a16), dNLL vs w4a16 ± s.e. per 8192 positions")
        for v in names:
            g, b = agg[v][s], agg["w4a16"][s]
            kl, kb, d = torch.cat(g.kl).double(), torch.cat(b.kl).double(), (torch.cat(g.nll) - torch.cat(b.nll)).double()
            print(f"{v:18s}", "  ".join(f"{float(k.mean()):.4f} ({float(k.mean() / c.mean()):.2f}) {float(x.mean()):+.4f}"
                  f"±{float(x.std() / len(x) ** .5):.4f}" for k, c, x in zip(*(z.split(8192) for z in (kl, kb, d)))))
    print(f"total {time.time() - t0:.0f}s")


# ---- long references ---------------------------------------------------------------------------------------------

LONG = lib.REF_DIR / "kld_long"
LONG_N = 131072
# The tool conversation is made of public crate sources from the local cargo registry (nothing of it is committed).
LONG_CRATES = ("tokio-1.54.2", "regex-automata-0.4.19", "hyper-1.13.1", "syn-2.0.119")


def long_tool_chat(chars: int, seed: int = 7) -> tuple[list[dict], list[dict]]:
    """A synthetic coding-agent session of about `chars` characters over real source files."""
    import random
    from pathlib import Path

    rng = random.Random(seed)
    files = []
    for c in LONG_CRATES:
        root = next((Path.home() / ".cargo/registry/src").glob(f"*/{c}"))
        files += [(f"{c}/{p.relative_to(root)}", p.read_text().splitlines()) for p in sorted((root / "src").rglob("*.rs"))]
    files = [f for f in files if len(f[1]) > 80]
    rng.shuffle(files)
    _, tools = tool_chat("\n" * 3000)
    msgs: list[dict] = [{"role": "system", "content": "You are a careful coding agent working in a Rust repository."},
                        {"role": "user", "content": "Audit the vendored crates for places that could panic on bad input, "
                                                    "and fix the ones that are clearly wrong."}]
    size, n = 0, 0

    def call(think, name, result, **a):
        nonlocal size, n
        n += 1
        msgs.append({"role": "assistant", "reasoning_content": think, "content": None, "tool_calls": [
            {"id": f"call_{n}", "type": "function", "function": {"name": name, "arguments": a}}]})
        msgs.append({"role": "tool", "tool_call_id": f"call_{n}", "content": result})
        size += len(think) + len(result) + sum(len(str(x)) for x in a.values()) + 60

    def numbered(lines, a, k):
        return "\n".join(f"{i + 1:5d}\t{x}" for i, x in enumerate(lines[a:a + k], a))

    words = ["unwrap()", "expect(", "panic!", "unsafe", "as usize", "debug_assert", "unreachable!", "[..", "checked_"]
    k = 0
    while size < chars:
        path, lines = files[k % len(files)]
        k += 1
        word = rng.choice(words)
        hits = [f"{path}:{i + 1}:{x.strip()}" for i, x in enumerate(lines) if word in x]
        if rng.random() < 0.7:
            call(f"Next file is {path}. I will first look for `{word}` in it.", "grep",
                 "\n".join(hits[:25]) or "no matches", pattern=word, path=path)
        at = int(hits[0].split(":")[1]) - 1 if hits else rng.randrange(len(lines))
        for _ in range(rng.choice((1, 1, 2, 3))):
            a, m = max(0, at - rng.randrange(10, 40)), rng.choice((60, 80, 120, 200))
            call(rng.choice((f"Reading {path} around line {at + 1} to see the context.",
                             f"I need the surrounding code before I can judge line {at + 1}.",
                             "The callers matter here, so I will read a larger block.")),
                 "read_file", numbered(lines, a, m), path=path, offset=a + 1, limit=m)
            at = min(len(lines) - 1, a + m + 20)
        r = rng.random()
        cand = [x for x in lines if ".unwrap()" in x]
        if r < 0.2 and cand:
            old = rng.choice(cand)
            call("This one can fail on bad input. Propagate a message instead of a bare unwrap.", "edit_file",
                 "ok: 1 replacement", path=path, old=old, new=old.replace(".unwrap()", '.expect("checked above")', 1))
            call("Check that the crate still builds and the tests pass.", "bash",
                 f"   Compiling {path.split('/')[0]}\n    Finished `test` profile in {rng.uniform(2, 40):.2f}s\n"
                 f"test result: ok. {rng.randrange(20, 900)} passed; 0 failed; {rng.randrange(9)} ignored",
                 command=f"cargo test -p {path.split('-')[0]} 2>&1 | tail -3")
        if rng.random() < 0.15:
            note = (f"I have looked at {k} files so far. In `{path}` the {len(hits)} uses of `{word}` are guarded by the "
                    "checks above them, apart from what I already changed. Should I continue with the next module?")
            msgs.append({"role": "assistant", "content": note})
            msgs.append({"role": "user", "content": rng.choice((
                "Yes, continue. Keep the changes small.", "Go on, and tell me if anything looks unsound.",
                "Continue, but do not touch public signatures."))})
            size += len(note) + 80
    return msgs, tools


# Appended where a corpus ends, past 131,072 tokens: more public text. The first 131,072 tokens stay as they were.
CODE_CRATES = ("clap_builder-4.6.10", "hashbrown-0.17.2", "serde_json-1.0.157", "indexmap-2.15.0")


def long_text(name: str, at: int) -> str:
    """The corpus from `at`, followed by public text for lengths beyond it."""
    from pathlib import Path

    reg = next((Path.home() / ".cargo/registry/src").glob("index.crates.io-*"))
    text = (CORPORA / name).read_text()
    if name == "rust_long.txt":
        more = [p.read_text() for c in CODE_CRATES for p in sorted((reg / c / "src").rglob("*.rs"))]
    else:
        more = [text[:at], (reg / "tokio-1.54.2/CHANGELOG.md").read_text()]
    return "\n".join([text[at:], *more])


def long_tokens(n: int, sets) -> dict[str, list[int]]:
    """`code` starts as the set `long` and `prose` as the set `prose`, so their heads can be checked against short runs."""
    tok = lib.tokenizer()
    out = {}
    for s in sets:
        if s == "tools":
            msgs, tools = long_tool_chat(int(n * 4.6))
            ids = chat_ids(tok, msgs, tools=tools)
        else:
            name, at = {"code": ("rust_long.txt", 100000), "prose": ("wikitext2_test.txt", 150000)}[s]
            ids = [200000] + tok.encode(long_text(name, at), add_special_tokens=False)
        assert len(ids) >= n, (s, len(ids))
        out[s] = ids[:n]
    return out


def long_rows(n: int) -> torch.Tensor:
    rows = set()
    for c in (8192, 32768, 65536, 98304, n - 1200):
        rows |= set(range(c - 1200, c + 1200, 8))
    for a in (32768, 65536, 122880):
        rows |= set(range(a, a + 1024, 2))
    return torch.tensor(sorted(r for r in rows if 0 <= r < n))


def install_long_attention(block: int = 256):
    """`glimmer_long`: softmax attention in blocks of query rows, against only the keys each block can see (the whole
    prefix on global layers, the window on local ones), so that 131K keys need no mask or score matrix of that size."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    def attn(module, q, k, v, mask, scaling=None, sliding_window=None, **kw):
        q, k, v = q[0], k[0], v[0]
        nq, nk, per = q.shape[1], k.shape[1], q.shape[0] // k.shape[0]
        out = torch.empty_like(q)
        for a in range(0, nq, block):
            b = min(a + block, nq)
            pos = torch.arange(nk - nq + a, nk - nq + b, device=q.device)
            lo = max(0, int(pos[0]) - sliding_window + 1) if sliding_window else 0
            hi = int(pos[-1]) + 1
            d = pos[:, None] - torch.arange(lo, hi, device=q.device)[None]
            hide = d < 0
            if sliding_window:
                hide |= d >= sliding_window
            del d
            for g in range(k.shape[0]):
                h = slice(g * per, (g + 1) * per)
                s = (q[h, a:b] @ k[g, lo:hi].T).mul_(scaling).masked_fill_(hide, -torch.inf)
                s = s.sub_(s.amax(-1, keepdim=True)).exp_()
                out[h, a:b] = (s @ v[g, lo:hi]) / s.sum(-1, keepdim=True)
        return out.transpose(0, 1)[None], None

    ALL_ATTENTION_FUNCTIONS["glimmer_long"] = attn


@torch.inference_mode()
def long_refs(args):
    n = args.length
    toks = long_tokens(n, args.sets or ["code", "tools", "prose"])
    install_long_attention()
    f = lib.TextOracle(lib.BF16_DIR, resident=False, round_f16=False, attn="glimmer_long")
    LONG.mkdir(parents=True, exist_ok=True)
    rows = torch.tensor([r for a in args.windows for r in range(a, min(a + args.span, n))]) if args.windows else long_rows(n)
    out_dir = Path(args.out) if args.out else LONG
    out_dir.mkdir(parents=True, exist_ok=True)
    for s, ids in toks.items():
        t0 = time.time()
        ids = torch.tensor(ids, dtype=torch.int64)
        h = f.embed_ids(ids)
        for i in range(f.cfg.num_hidden_layers):
            mod = f.layer(i)
            cache = LayerCache()
            for a in range(0, n, CHUNK):  # in place: a chunk reads its own rows and the cache only
                h[a:a + CHUNK] = f.run_layer(mod, i, h[a:a + CHUNK], torch.arange(a, min(a + CHUNK, n), device=DEV), cache)
            f.release(i)
            del cache
            if i % 13 in (0, 1):
                print(f"{s} layer {i} {time.time() - t0:.0f}s, GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} "
                      f"GiB", flush=True)
        head = f.head.w
        logits = torch.empty(len(rows), head.shape[0], dtype=torch.float16 if args.f16 else torch.float32)
        nlp = torch.empty(n - 1)
        for a in range(0, n, 256):
            x = f.final(h[a:a + 256])
            lg = lib.TextOracle.softcap(torch.cat([x @ head[b:b + 25256].float().T for b in range(0, head.shape[0], 25256)], -1))
            nx = ids[a + 1:a + 257].to(DEV)
            nlp[a:a + len(nx)] = lg[:len(nx)].log_softmax(-1).gather(1, nx[:, None])[:, 0].cpu()
            at = torch.nonzero((rows >= a) & (rows < a + 256))[:, 0]
            if len(at):
                logits[at] = lg[(rows[at] - a).to(DEV)].to(logits.dtype).cpu()
        f._head = None
        del head, h
        torch.cuda.empty_cache()
        name = f"{s}.bf16.safetensors" if n == LONG_N or args.out else f"{s}{n}.bf16.safetensors"
        save_file({"input_ids": ids, "rows": rows.contiguous(), "logits": logits, "next_logprob": nlp}, out_dir / name)
        del logits
        import resource
        print(f"{s}: {n} tokens, {len(rows)} rows, loss {-float(nlp.mean()):.4f}, {time.time() - t0:.0f}s, GPU peak "
              f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, host peak "
              f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GiB", flush=True)


def report(tags):
    """G2 per variant. Every ratio is against the w4a16 (and kvown) of the variant's own run or, for kvown, any run."""
    runs = [json.loads((OUT / f"{t}.json").read_text())["table"] for t in tags]
    print(f"\n{'variant':25s} {'KL':>7s} {'ratio':>6s} {'±':>5s} {'/kvown':>6s} {'no tool':>7s} {'/kvown':>6s} {'p99':>6s} "
          f"{'top1':>6s} {'dNLL vs w4a16':>17s} {'G2':>4s}  per set")
    for t in runs:
        own_any = next((x for x in [t, *runs] if "kvown/ALL" in x and x["w4a16/ALL"]["n"] == t["w4a16/ALL"]["n"]), None)
        sets = [k.split("/")[1] for k in t if k.startswith("w4a16/") and k != "w4a16/ALL"]

        def kl(tab, v, drop=()):
            s = [x for x in sets if x not in drop]
            return sum(tab[f"{v}/{x}"]["kl_mean"] * tab[f"{v}/{x}"]["n"] for x in s) / sum(tab[f"{v}/{x}"]["n"] for x in s)

        for v in dict.fromkeys(k.split("/")[0] for k in t):
            if v in ("bf16", "plus1norm"):
                continue
            r, nt = t[f"{v}/ALL"], ("tools",) if len(sets) > 1 else ()
            k, kn, b, bn = kl(t, v), kl(t, v, nt), kl(t, "w4a16"), kl(t, "w4a16", nt)
            vo, von = (k / kl(own_any, "kvown"), kn / kl(own_any, "kvown", nt)) if own_any else (math.nan, math.nan)
            ok = k <= 1.15 * b and r["dloss_w4a16"] <= 0.005
            print(f"{v:25s} {k:7.4f} {k / b:6.3f} {r.get('dkl_w4a16_se', math.nan) / b:5.3f} {vo:6.3f} {kn / bn:7.3f} "
                  f"{von:6.3f} {r['kl_p99']:6.2f} {r['top1_disagree'] * 100:5.2f}% {r['dloss_w4a16']:+8.4f} "
                  f"±{r['dloss_w4a16_se']:.4f} {'pass' if ok else 'FAIL'}  "
                  + " / ".join(f"{x} {t[f'{v}/{x}']['kl_mean'] / t[f'w4a16/{x}']['kl_mean']:.2f}" for x in sets))


@torch.inference_mode()
def check():
    """The emulated formats on small tensors; every line must hold."""
    g = torch.Generator(DEV).manual_seed(1)

    def rnd(*shape):  # wide dynamic range
        return torch.randn(shape, generator=g, device=DEV) * torch.exp2(torch.randn(shape, generator=g, device=DEV) * 4)

    def ok(name, cond):
        print(f"{'ok  ' if bool(cond) else 'FAIL'} {name}", flush=True)
        assert bool(cond), name

    def t(*x):
        return torch.tensor(x, dtype=torch.float32, device=DEV)

    def blk(*x):
        return torch.nn.functional.pad(t(*x), (0, 32 - len(x)))[None]

    # e4m3 against the enumerated grid: every midpoint goes to the even mantissa, every neighbour of it to its own side
    grid = sorted({(m / 8 * 2.0 ** -6) if e == 0 else (1 + m / 8) * 2.0 ** (e - 7) for e in range(16) for m in range(8)
                   if (e, m) != (15, 7)})
    lo, hi = t(*grid[:-1]), t(*grid[1:])
    mid = (lo + hi) / 2
    even = torch.where(torch.arange(len(grid) - 1, device=DEV) % 2 == 0, lo, hi)  # code order = value order
    ok("e4m3: 127 finite values, all fixed points", len(grid) == 127 and (lib.e4m3_rne(t(*grid)) == t(*grid)).all())
    ok("e4m3: ties to even, else nearest", (lib.e4m3_rne(mid) == even).all()
       and (lib.e4m3_rne(mid * (1 + 2 ** -20)) == hi).all() and (lib.e4m3_rne(mid * (1 - 2 ** -20)) == lo).all())
    p2 = torch.exp2(torch.arange(-90, 90, device=DEV).float())
    up = torch.nextafter(p2, torch.full_like(p2, math.inf))
    ok("e8m0: powers of two exact, next float up doubles", (lib.e8m0_ceil(p2) == p2).all()
       and (lib.e8m0_ceil(up) == 2 * p2).all() and (lib.e8m0_ceil(448 * p2[40:140] * t(0.002232142857)) == p2[40:140]).all())
    mx = lib.mx8_fake_quant
    ok("mx8: amax 448 uses scale 1 (code 448), 449 scale 2", (mx(blk(448., 17., 1.)) == blk(448., 16., 1.)).all()
       and (mx(blk(449., 17., 19., 34.)) == blk(448., 16., 20., 32.)).all())
    ok("mx8: subnormal codes (scale 1: 2^-9 steps, half a step to 0)",
       (mx(blk(448., 2. ** -9, 2. ** -10, 1.5 * 2. ** -9)) == blk(448., 2. ** -9, 0., 2. ** -8)).all())
    ok("mx8: powers of two within 2^14 of the maximum exact", (mx(blk(*[(-1) ** j * 2. ** -j for j in range(15)]))
                                                              == blk(*[(-1) ** j * 2. ** -j for j in range(15)])).all())
    z = torch.zeros(2, 64, device=DEV)
    ok("zero blocks stay zero (mx8, fp4x2, nvfp4)", all((f(z) == 0).all() for f in (
        mx, lib.fp4x2_fake_quant, lambda x: lib.nvfp4_fake_quant(x, 1.0))))
    x = rnd(512, 256)
    y = mx(x)
    ok("mx8: idempotent, sign symmetric, scale covariant (2^k)",
       (mx(y) == y).all() and (mx(-x) == -y).all() and (mx(x * 2 ** -7) == y * 2 ** -7).all())
    am = x.unflatten(-1, (-1, 32)).abs().amax(-1, keepdim=True).expand(-1, -1, 32).flatten(-2)
    big = x.abs() > am * 2 ** -13
    ok("mx8: relative error <= 2^-4 for values above amax * 2^-13", (((y - x) / x).abs()[big] <= 2 ** -4).all())
    v = rnd(2, 70, 8)
    ok("mx8 along tokens = blocks at absolute rows 0, 32, 64 (tail zero-padded)", (mx(v, 1) == torch.cat(
        [mx(torch.nn.functional.pad(v[:, a:a + 32], (0, 0, 0, 32 - len(v[0, a:a + 32]))).mT).mT[:, :70 - a]
         for a in (0, 32, 64)], 1)).all())
    # NVFP4 blocks in an MXFP8 container: only codes 1.5, 3, 6 may change, by at most 1/2 e4m3 ulp
    s = lib.e4m3_rne(torch.exp2(torch.rand(64, 2, 1, generator=g, device=DEV) * 10 - 4))
    c = lib.E2M1.to(DEV)[torch.randint(0, 16, (64, 2, 16), generator=g, device=DEV)]
    w = (c * s).flatten(1)
    same, odd = mx(w) == w, torch.isin(c.abs(), t(1.5, 3., 6.)).flatten(1)
    ok("NVFP4 -> MXFP8: codes 0, .5, 1, 2, 4 exact, others within 1/16", same[~odd].all() and not same[odd].all()
       and ((mx(w) - w).abs() <= w.abs() / 16).all())
    ck = lib.Ckpt(lib.NVFP4_DIR)
    pl = lib.PackedLinear(ck, lib.TEXT + "layers.3.self_attn.o_proj", round_f16=False)
    a, b = pl.dense(), mx(pl.dense())
    print(f"     real o_proj of layer 3: relative rms error {float((pl.dense_mx8() - a).norm() / a.norm()):.5f} with "
          f"weight_scale_2 outside, {float((b - a).norm() / a.norm()):.5f} with it folded into the codes")
    x = torch.randn(64, 6656, generator=g, device=DEV)
    e = {n: float((f(x) - x).norm() / x.norm()) for n, f in (("mx8", mx), ("fp4x2", lib.fp4x2_fake_quant),
         ("nvfp4 dynamic", lambda x: lib.act_quant(x, "dynamic", None)))}
    print("     gaussian rows, relative rms error:", {k: round(v, 5) for k, v in e.items()})
    ok("fp4x2: error = product of two nvfp4-like errors, below 2%", e["fp4x2"] < 0.02 < e["nvfp4 dynamic"])
    shared = lib.fp4x2_shared_fake_quant
    y = rnd(64, 256)
    g1 = y.abs().amax(-1, keepdim=True) / 2688
    a1 = lib.nvfp4_fake_quant(y, g1, floor=False)
    two = a1 + lib.nvfp4_fake_quant(y - a1, g1, floor=False)
    ok("fp4x2 shared: equals two nvfp4 passes under one global scale", (shared(y) - two).norm() < 1e-4 * y.norm())
    ok("fp4x2 shared: 0 stays 0, exact on sums of two codes, scale covariant", (shared(z) == 0).all()
       and (shared(6 * 448 * t(*([1.] * 16 + [0.] * 16))[None]) == 2688 * t(*([1.] * 16 + [0.] * 16))[None]).all()
       and (shared(y * 2 ** -5) == shared(y) * 2 ** -5).all())
    print(f"     gaussian rows, relative rms error, fp4x2 shared: {float((shared(x) - x).norm() / x.norm()):.5f}")
    h = lib.hadamard(128)
    ok("hadamard: H H^T = 128 I", (h @ h.T == 128 * torch.eye(128, device=DEV)).all())
    # MXFP8 attention: against a literal transcription of the kernel loop, and unquantized against softmax
    torch.manual_seed(2)
    q, k, v = (torch.randn(n, r, 128, device=DEV) for n, r in ((32, 150, ), (2, 350), (2, 350)))
    q = (q + 1.5 * k[:, 200:].repeat_interleave(16, 0)) / 1.8
    sc = 3.87 / 128 ** .5
    mask = lib.make_mask(torch.arange(200, 350, device=DEV), torch.arange(350, device=DEV), None)[0, 0]
    ref = torch.softmax((q @ k.repeat_interleave(16, 0).mT * sc).masked_fill(~mask, -torch.inf), -1) \
        @ v.repeat_interleave(16, 0)
    for rot in (False, True):
        exact = lib.mx8_attention(q, k, v, mask, sc, rot, quant=False)
        ok(f"attention rot={rot}: without quantizers equals softmax", (exact - ref).norm() < 2e-6 * ref.norm())
        got = lib.mx8_attention(q, k, v, mask, sc, rot)
        qq, kq = (mx(z @ h if rot else z) for z in (q, k))
        vq, hd, f = mx(v, 1), 21, sc / (128 if rot else 1)
        m, l = torch.full((150, 1), -1e30, device=DEV), torch.zeros(150, 1, device=DEV)
        acc = torch.zeros(150, 128, device=DEV)
        for a in range(0, 350, 64):
            s = (qq[hd] @ kq[1, a:a + 64].T + torch.where(mask[:, a:a + 64], 0., -1e30)) * f
            mj = torch.maximum(m, s.amax(1, keepdim=True))
            p, al = torch.exp(s - mj), torch.exp(m - mj)
            l = l * al + p.sum(1, keepdim=True)
            acc = acc * al + lib.e4m3_rne(p * 256) / 256 @ vq[1, a:a + 64]
            m = mj
        ok(f"attention rot={rot}: equals the kernel's loop", (acc / l - got[hd]).norm() < 2e-6 * got[hd].norm())
        print(f"     relative error against exact attention {float((got - ref).norm() / ref.norm()):.4f}")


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
            hid[s] = step(o, mod, i, hid[s], V())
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
    sp.add_parser("check")
    sp.add_parser("report").add_argument("tags", nargs="+")
    lp = sp.add_parser("long")
    lp.add_argument("--sets", nargs="*", choices=["code", "tools", "prose"])
    lp.add_argument("--length", type=int, default=LONG_N)
    lp.add_argument("--out", help="directory instead of kld_long")
    lp.add_argument("--windows", type=int, nargs="*", help="store logits at every row of [a, a + span) instead")
    lp.add_argument("--span", type=int, default=4096)
    lp.add_argument("--f16", action="store_true", help="store the logits in f16 (ulp 0.016 at the softcap)")
    r = sp.add_parser("run")
    r.add_argument("--variants", nargs="*")
    r.add_argument("--sets", nargs="*")
    r.add_argument("--long", type=int, help="one long Rust text of this many tokens instead of the sets")
    r.add_argument("--no-save", action="store_true")
    r.add_argument("--tag")
    r.add_argument("--max-layers", type=int, help="debug: stop early, numbers are meaningless")
    args = ap.parse_args()
    if args.cmd == "tokens":
        for k, v in build_tokens().items():
            print(k, len(v))
    elif args.cmd == "report":
        report(args.tags)
    elif args.cmd == "check":
        check()
    elif args.cmd == "long":
        long_refs(args)
    else:
        {"run": run, "audit": audit}[args.cmd](args)


if __name__ == "__main__":
    main()
