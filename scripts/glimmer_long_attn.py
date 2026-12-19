"""Exact against MXFP8 attention at long context, on real Q / K / V of the global layers (no CLI dependencies beyond
those of glimmer_kld_reference.py).

    dump    W4A16 forward of 294,912 tokens (alternating 8192-token blocks of WikiText and Rust), chunks of 2048, exact KV, f16
            attention. Writes K, V (f16, all rows) of LAYERS and Q of 256 rows (every 8th) of the last chunk before each
            position of ENDS. Stops after --seconds with a checkpoint; run it again until it prints "dump complete".
    probe   attention arithmetic on those tensors; the own chunk is 2048 rows, older rows are cached.

    gpu-run -m "glimmer long attn" -M 10 -- <python> scripts/glimmer_long_attn.py --dir <scratch dir> dump
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

import glimmer_ref_lib as lib
from glimmer_ref_lib import DEV
from glimmer_reference import CORPORA

BLOCK, BLOCKS, CHUNK = 8192, 36, 2048
N = BLOCK * BLOCKS
ENDS = [b * BLOCK for b in (1, 2, 3, 4, 15, 16, 35, 36)]  # odd: WikiText, even: Rust
LAYERS = (3, 15, 27, 39, 51)
CAPTURE: dict | None = None


def tokens() -> torch.Tensor:
    tok = lib.tokenizer()
    ids = [torch.tensor(tok.encode((CORPORA / f).read_text(), add_special_tokens=False))
           for f in ("wikitext2_test.txt", "rust_long.txt")]
    t = torch.cat([ids[b % 2][b // 2 * BLOCK:(b // 2 + 1) * BLOCK] for b in range(BLOCKS)])
    t[0] = 200000
    assert len(t) == N
    return t


class KV:
    """K / V of one layer as f16 on the GPU; a local layer keeps the last 2048 rows."""

    def __init__(self, local: bool):
        self.local, self.n = local, 0
        self.kv = None if local else torch.empty(2, 1, 2, N, 128, dtype=torch.float16, device=DEV)

    def update(self, k, v, layer_idx, kwargs=None, **_):
        x = torch.stack((k, v)).half()
        t = x.shape[3]
        if self.local:
            x = x if self.kv is None else torch.cat((self.kv, x), 3)
            self.kv, self.n = x[:, :, :, -CHUNK:], min(x.shape[3], CHUNK)
            return x[0], x[1]
        self.kv[:, :, :, self.n:self.n + t] = x
        self.n += t
        return self.kv[0, :, :, :self.n], self.kv[1, :, :, :self.n]


def install():
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    def attn(module, q, k, v, mask, **kw):
        if CAPTURE is not None:
            CAPTURE["q"] = (q[0, :, ::8] / module.qk_scale_factor).half().cpu()
        return sdpa_attention_forward(module, q.half(), k, v, mask, **kw)[0].float(), None

    ALL_ATTENTION_FUNCTIONS["glimmer_long"] = attn


@torch.inference_mode()
def dump(args):
    global CAPTURE
    t0, d = time.time(), args.dir
    d.mkdir(parents=True, exist_ok=True)
    install()
    o = lib.TextOracle(resident=False, attn="glimmer_long")
    state = d / "state.json"
    first = json.loads(state.read_text())["next"] if state.exists() else 0
    if first >= 52:
        return print("dump complete")
    if first == 0:
        h = torch.cat([o.embed_ids(x) for x in tokens().split(4096)])
    else:
        h = torch.empty(N, 6656, device=DEV)
        with open(d / "hidden.bin", "rb", buffering=0) as f:
            for a in range(0, N, 8192):
                b = bytearray(8192 * 6656 * 4)
                assert f.readinto(b) == len(b)
                h[a:a + 8192] = torch.frombuffer(b, dtype=torch.float32).view(-1, 6656).to(DEV)
    for i in range(first, o.cfg.num_hidden_layers):
        mod, local = o.layer(i), o.cfg.layer_types[i] == "sliding_attention"
        cache, qs = KV(local), {}
        for a in range(0, N, CHUNK):
            pos = torch.arange(a, a + CHUNK, device=DEV, dtype=torch.int32)
            kp = torch.arange(a - cache.n, a + CHUNK, device=DEV, dtype=torch.int32)
            mask = pos[:, None] >= kp[None]
            if local:
                mask &= kp[None] > pos[:, None] - o.cfg.sliding_window
            CAPTURE = {} if i in LAYERS and a + CHUNK in ENDS else None
            x = h[a:a + CHUNK][None]
            pe = o.rotary(x, pos[None]) if o.cfg.layer_rope_theta[i] else None
            h[a:a + CHUNK] = mod(x, position_embeddings=pe, attention_mask=mask[None, None], cache=cache)[0]
            if CAPTURE is not None:
                qs[f"q{a + CHUNK}"] = CAPTURE["q"].contiguous()
        if i in LAYERS:
            save_file({"k": cache.kv[0, 0].cpu().contiguous(), "v": cache.kv[1, 0].cpu().contiguous(), **qs},
                      d / f"L{i}.safetensors")
        assert torch.isfinite(h[-1]).all()
        o.release(i)
        del cache
        print(f"layer {i} {time.time() - t0:.0f}s", flush=True)
        if time.time() - t0 > args.seconds or i == 51:
            if i < 51:
                with open(d / "hidden.bin", "wb", buffering=0) as f:
                    for a in range(0, N, 8192):
                        f.write(memoryview(h[a:a + 8192].cpu().numpy()).cast("B"))
            else:
                ids = tokens().to(DEV)
                for e in ENDS:  # sanity: the model still predicts the text at these depths
                    lg = torch.cat([o.logits(o.final(h[b:b + 256])) for b in range(e - CHUNK, e, 256)])[:-1]
                    print(f"NLL of the 2048 tokens before {e}: "
                          f"{float(torch.nn.functional.cross_entropy(lg, ids[e - CHUNK + 1:e])):.3f}")
                (d / "hidden.bin").unlink(missing_ok=True)
            state.write_text(json.dumps({"next": i + 1}))
            return print("dump complete" if i == 51 else f"checkpoint: run again for layer {i + 1}")


MODES = {  # name: (cached K/V through NVFP4, quantize Q/K/V, P mode, normalise by rounded P); None = exact
    "NVFP4 KV, exact attn": (True, False, None, False),
    "exact KV, mx8 const": (False, True, "const", False),
    "KV4, mx8 exact P": (True, True, None, False),
    "KV4, mx8 const": (True, True, "const", False),
    "KV4, mx8 const, norm": (True, True, "const", True),
    "KV4, mx8 tile": (True, True, "tile", False),
    "KV4, mx8 tile, norm": (True, True, "tile", True),
    "KV4, mx8 block": (True, True, "block", False),
    "KV4, mx8 block, norm": (True, True, "block", True),
    "KV4, mx8 const, rot": (True, "rot", "const", False),
    "P only, const": (False, False, "const", False),
    "P only, const, norm": (False, False, "const", True),
    "P only, tile": (False, False, "tile", False),
    "P only, tile, norm": (False, False, "tile", True),
    "P only, block": (False, False, "block", False),
    "P only, block, norm": (False, False, "block", True),
}


def attend(q, k, v, scale, mask, p_mode, norm):
    """One KV head: q [16, Q, D], k, v [T, D]. Returns output, exact-P zeroed mass, net mass change, entropy of P."""
    outs = []
    pad = -k.shape[0] % 64
    for x in q.split(2 if k.shape[0] > 1 << 17 else 8):
        s = (x @ k.T * scale).masked_fill_(~mask, -1e30)
        s = torch.nn.functional.pad(s, (0, pad), value=-1e30).unflatten(-1, (-1, 64))
        tm = s.amax(-1, keepdim=True)
        m = tm.cummax(2).values
        p = s.sub_(m).exp_()
        alpha = (m - m[:, :, -1:]).exp()
        pq = p if p_mode is None else lib.p_fake_quant(p, m, tm, p_mode)
        w = pq * alpha
        f = p.mul_(alpha)
        l = f.flatten(-2).sum(-1)
        lq = w.flatten(-2).sum(-1)
        lost = torch.where(w == 0, f, 0.0).flatten(-2).sum(-1) / l
        f = f.flatten(-2) / l[..., None]
        ent = -torch.where(f > 0, f * f.clamp_min(1e-38).log(), 0.0).sum(-1)
        out = (w.flatten(-2)[..., :k.shape[0]] @ v) / (lq if norm else l)[..., None]
        outs.append((out, lost, lq / l - 1, ent))
    return [torch.cat(z) for z in zip(*outs)]


@torch.inference_mode()
def probe(args):
    t0, scale = time.time(), 3.87 / math.sqrt(128)
    rows = []
    acc: dict = {}  # (end, mode) -> sums
    kept: dict = {}
    masks: dict = {}
    diff: dict = {}  # (end, mode, bin) -> sums
    for layer in args.layers:
        d = load_file(args.dir / f"L{layer}.safetensors")
        K, V = d["k"].to(DEV).float(), d["v"].to(DEV).float()
        for end in ENDS:
            q = d[f"q{end}"].to(DEV).float()
            k, v, c = K[:, :end], V[:, :end], end - CHUNK
            mask = torch.arange(c, end, 8, device=DEV)[:, None] >= torch.arange(end, device=DEV)[None]

            def nv(x):
                return torch.cat((lib.nvfp4_fake_quant(x[:, :c], 1.0), x[:, c:]), 1)

            kv4 = (nv(k), nv(v))
            mx = lib.mx8_fake_quant
            h = lib.hadamard(128) / math.sqrt(128)
            qs = {False: q, True: mx(q), "rot": mx(q @ h)}
            kvs = {(False, False): (k, v), (True, False): kv4, (False, True): (mx(k), mx(v, 1)),
                   (True, True): (mx(kv4[0]), mx(kv4[1], 1)), (True, "rot"): (mx(kv4[0] @ h), mx(kv4[1], 1))}
            for j in range(2):
                ref, _, _, ent = attend(q[16 * j:16 * j + 16], k[j], v[j], scale, mask, None, False)
                sq = ref.double().pow(2).sum(-1)  # [16, Q]
                eff = ent.exp()
                for name, (four, mx8, pm, norm) in MODES.items():
                    kk, vv = kvs[four, mx8]
                    out, lost, net, _ = attend(qs[mx8][16 * j:16 * j + 16], kk[j], vv[j], scale, mask, pm, norm)
                    e = (out - ref).double().pow(2).sum(-1)
                    a = acc.setdefault((layer, end, name), {"e": 0.0, "sq": 0.0, "rel": [], "lost": [], "net": []})
                    a["e"] += float(e.sum())
                    a["sq"] += float(sq.sum())
                    for key, x in (("rel", (e / sq).sqrt()), ("lost", lost), ("net", net)):
                        a[key].append(x.flatten().float().cpu())
                    if name == "KV4, mx8 const":
                        bad = lost > 0.01
                    if name.startswith("KV4"):  # the same rows in every mode, selected by "const"
                        kept.setdefault((end, name), []).append((e.cpu(), sq.cpu()))
                        if name == "KV4, mx8 const":
                            masks.setdefault(end, []).append(bad.cpu())
                    for b, (lo, hi) in enumerate(((0, 10), (10, 100), (100, 1000), (1000, 1e9))):
                        s = (eff >= lo) & (eff < hi)
                        z = diff.setdefault((end, name, b), [0, 0.0, 0.0, 0.0, 0.0])
                        for n, x in enumerate((s, lost * s, net.abs() * s, e * s, sq * s)):
                            z[n] += float(x.sum())
        print(f"layer {layer} {time.time() - t0:.0f}s", flush=True)
    print("\npooled over layers: relative L2 error of the output | median, p99 over (row, head) | mass rounded to 0: mean, p99, "
          "max | net mass change: mean, max abs")
    for end in ENDS:
        print(f"-- {end} keys ({'WikiText' if end // BLOCK % 2 else 'Rust'})")
        for name in MODES:
            a = [acc[layer, end, name] for layer in args.layers]
            rel, lost, net = (torch.cat([y for x in a for y in x[key]]) for key in ("rel", "lost", "net"))
            r = math.sqrt(sum(x["e"] for x in a) / sum(x["sq"] for x in a))
            per = [math.sqrt(x["e"] / x["sq"]) for x in a]
            rows.append({"end": end, "mode": name, "rel": r, "layers": per, "lost": float(lost.mean()),
                         "lost_max": float(lost.max()), "net": float(net.mean()), "net_max": float(net.abs().max())})
            print(f"{name:22s} {r:.4f} | {float(rel.median()):.4f} {float(rel.quantile(.99)):.4f} | {float(lost.mean()):.1e} "
                  f"{float(lost.quantile(.99)):.1e} {float(lost.max()):.1e} | {float(net.mean()):+.1e} "
                  f"{float(net.abs().max()):.1e} | by layer " + " ".join(f"{x:.3f}" for x in per))
    print("\n(row, head) pairs where the constant P scale loses over 1% of the mass: count, share, rel. error of these rows")
    for end in ENDS:
        bad = torch.cat(masks[end])
        err = {n: [torch.cat(z)[bad].sum() for z in zip(*kept[end, n])] for n in MODES if n.startswith("KV4")}
        print(f"{end:7d} {int(bad.sum())} ({float(bad.double().mean()):.1e})  " + "  ".join(
            f"{n[5:]}: {math.sqrt(e / s) if s else 0:.4f}" for n, (e, s) in err.items()))
    print("\nby effective number of keys exp(entropy): share of (row, head) | mean mass rounded to 0 | mean |net| | rel. error")
    for end in ENDS:
        for name in ("NVFP4 KV, exact attn", "KV4, mx8 exact P", "KV4, mx8 const", "P only, const"):
            z = [diff[end, name, b] for b in range(4)]
            t = sum(x[0] for x in z)
            print(f"{end:7d} {name:22s} " + "   ".join(
                f"{lab}: {x[0] / t:.2f} | {x[1] / max(x[0], 1):.1e} | {x[2] / max(x[0], 1):.1e} | "
                f"{math.sqrt(x[3] / x[4]) if x[4] else 0:.3f}" for lab, x in zip(("<10", "<100", "<1000", ">=1000"), z)))
    (args.dir / "probe.json").write_text(json.dumps(rows, indent=1))
    print(f"total {time.time() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("dump").add_argument("--seconds", type=float, default=230)
    sp.add_parser("probe").add_argument("--layers", type=int, nargs="+", default=list(LAYERS))
    args = ap.parse_args()
    {"dump": dump, "probe": probe}[args.cmd](args)


if __name__ == "__main__":
    main()
