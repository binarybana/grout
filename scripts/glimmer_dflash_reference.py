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
"""DFlash-2 drafter reference (Muse-Glimmer-1.5 NVFP4 assistant): dumps and acceptance measured with the text oracle.

Attention, MLP and norms are upstream `transformers` modules (muse_glimmer_assistant, the DFlash-1 drafter); the block
convolution and the candidate selector, which released transformers does not have, are written here and compared in
`selftest` with the vendor's `dflash2.py` when GLIMMER_VENDOR_DFLASH2 points at a copy.

    gpu-run -m "glimmer dflash" -M 10 -- uv run scripts/glimmer_dflash_reference.py run
  subcommands:
    selftest   CPU, random weights
    run        greedy speculative generation with the W4A16 target, dumps for the first, a middle and the last round of
               each prompt, then ablations of the drafter inputs on the generated text
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

import glimmer_ref_lib as lib
from glimmer_ref_lib import DEV, DRAFT_DIR, LayerCache, PackedLinear
from glimmer_reference import CORPORA, chat_ids

OUT = lib.REF_DIR / "dflash"
CTX = 2047  # keys a block can still see: q - k < 2048 with q >= anchor position
LIN = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj",
       "mlp.down_proj", "attention_conv.kernel_projection", "mlp_conv.kernel_projection"]
PLAIN = ["input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_norm.weight",
         "self_attn.k_norm.weight", "attention_conv.base_kernel", "mlp_conv.base_kernel"]


def convolve(x, base, delta, group: int = 16):
    """x [T, C], base [taps, C], delta [T, taps, C/group]; block-local causal taps."""
    coef = base[None] + delta.repeat_interleave(group, -1)
    out = coef[:, 0] * x
    for t in range(1, base.shape[0]):
        out = out + coef[:, t] * F.pad(x, (0, 0, t, 0))[: x.shape[0]]
    return out


def pair_scores(unary, cand, hproj, anchor, pred_cb, succ_cb):
    """unary [L, K] values of candidates cand [L, K]; hproj [L, r]. Returns [L, P, K]."""
    prev = torch.cat((torch.full_like(cand[:1], anchor), cand[:-1]))
    return unary[:, None] + torch.einsum("lpr,lr,lcr->lpc", pred_cb(prev), hproj, succ_cb(cand))


def walk(score, cand):
    p, out = 0, []
    for i in range(score.shape[0]):
        p = int(score[i, p].argmax())
        out.append(int(cand[i, p]))
    return out


def assistant_config(d: dict):
    from transformers.models.muse_glimmer_assistant.configuration_muse_glimmer_assistant import (
        MuseGlimmerAssistantConfig)

    keys = ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
            "head_dim", "rms_norm_eps", "rope_parameters", "vocab_size", "max_position_embeddings", "hidden_act",
            "sliding_window", "layer_types")
    cfg = MuseGlimmerAssistantConfig(**{k: d[k] for k in keys})
    for k in keys:
        if k != "rope_parameters":
            assert getattr(cfg, k) == d[k], (k, getattr(cfg, k), d[k])
    cfg._attn_implementation = "sdpa"
    return cfg


class Drafter:
    def __init__(self, target: lib.TextOracle):
        from transformers.models.muse_glimmer_assistant import modeling_muse_glimmer_assistant as ma

        self.ck, self.t = lib.Ckpt(DRAFT_DIR), target
        d = json.loads((DRAFT_DIR / "config.json").read_text())
        self.df, self.cfg = d["dflash_config"], assistant_config(d)
        self.rotary = ma.MuseGlimmerAssistantRotaryEmbedding(self.cfg).to(DEV)
        n = self.cfg.num_hidden_layers
        with torch.device("meta"):
            self.shell = [ma.MuseGlimmerAssistantDecoderLayer(self.cfg, i) for i in range(n)]
        self.lin = [{k: PackedLinear(self.ck, f"layers.{i}.{k}") for k in LIN} for i in range(n)]
        self.plain = [{k: self.ck.get(f"layers.{i}.{k}", DEV).float() for k in PLAIN} for i in range(n)]
        self.fc = PackedLinear(self.ck, "fc")

        def norm(name):
            m = ma.MuseGlimmerAssistantRMSNorm(self.cfg.hidden_size, eps=self.cfg.rms_norm_eps).to(DEV)
            m.weight.data = self.ck.get(name + ".weight", DEV).float()
            return m

        self.hidden_norm, self.norm = norm("hidden_norm"), norm("norm")
        s = "candidate_selector."
        self.hp = self.ck.get(s + "hidden_projection.weight", DEV).float()
        a, b = self.ck.get(s + "predecessor_codebook"), self.ck.get(s + "successor_codebook")
        self.pred = lambda ids: a[ids.cpu()].float().to(DEV)
        self.succ = lambda ids: b[ids.cpu()].float().to(DEV)

    def context(self, taps):
        w = self.fc.dense()
        return self.hidden_norm(taps @ w.T)

    def draft(self, ctx, n: int, anchor: int, embed_norm=False, scale=1.0, softcap=False, rec=None):
        """ctx: projected context rows for positions n - len(ctx) .. n-1; the anchor is at position n."""
        bs = self.df["block_size"]
        ctx = ctx[-CTX:]
        ids = torch.tensor([anchor] + [self.df["mask_token_id"]] * (bs - 1))
        x = self.t.embed_ids(ids, normed=embed_norm)
        pos = torch.arange(n - len(ctx), n + bs, device=DEV)
        pe = self.rotary(x, pos[None])
        mask = ((pos[-bs:, None] - pos[None]) < self.cfg.sliding_window)[None, None]
        rec = {} if rec is None else rec
        rec["block_embed"] = x
        for i, mod in enumerate(self.shell):
            sd = {k + ".weight": self.lin[i][k].dense() for k in LIN if "conv" not in k}
            sd |= {k: v for k, v in self.plain[i].items() if "conv" not in k}
            mod.load_state_dict(sd, strict=True, assign=True)
            mod.eval()

            def sub(name, h, f):
                delta = (h @ self.lin[i][name + ".kernel_projection"].dense().T).view(bs, 2, 2, -1)
                base = self.plain[i][name + ".base_kernel"]
                a = convolve(h, base[0], delta[:, 0])
                b = f(a)
                c = convolve(b, base[1], delta[:, 1])
                rec.update({f"L{i}.{name}.{k}": v for k, v in
                            (("in", h), ("delta", delta), ("prepared", a), ("sublayer", b), ("finished", c))})
                return c

            x = x + sub("attention_conv", mod.input_layernorm(x), lambda h: mod.self_attn(
                h[None], context_hidden_states=ctx[None], position_embeddings=pe, attention_mask=mask)[0][0])
            x = x + sub("mlp_conv", mod.post_attention_layernorm(x), mod.mlp)
            rec[f"hidden.{i}"] = x
            mod.to("meta")
        x = self.norm(x)
        lg = self.t.raw_logits(x[1:]) * scale
        if softcap:
            lg = torch.tanh(lg / lib.SOFTCAP) * lib.SOFTCAP
        un, cand = lg.topk(self.df["selector_top_k"])
        hproj = x[1:] @ self.hp.T
        sc = pair_scores(un, cand, hproj, anchor, self.pred, self.succ)
        toks = walk(sc, cand)
        rec.update(final=x, unary=un, cand=cand, hproj=hproj, score=sc, draft=torch.tensor(toks))
        return toks, lg


def crop(c: LayerCache, n: int):
    c.k, c.v = c.k[:, :, :n], c.v[:, :, :n]


def prompts(tok):
    code = (CORPORA / "grout_code.txt").read_text()
    wiki = (CORPORA / "wikitext2_test.txt").read_text()

    def user(s):
        return chat_ids(tok, [{"role": "user", "content": s}], reasoning_effort="low")

    return {
        "code": user("Write a Rust function that parses a comma separated list of integers and returns their sum, with "
                     "error handling and two unit tests."),
        "prose": user("Explain in about 150 words why the sky is blue and sunsets are red."),
        "longctx": user(code[:14000] + "\n\nCopy the first function above verbatim, then explain it."),
        "wiki": user(wiki[60000:72000] + "\n\nWrite a structured summary of the text above."),
    }


@torch.inference_mode()
def run(args):
    tok = lib.tokenizer()
    t = lib.TextOracle()
    d = Drafter(t)
    taps_ids = d.df["target_layer_ids"]
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    nl = t.cfg.num_hidden_layers
    for name, ids in prompts(tok).items():
        t0 = time.time()
        caches = [LayerCache() for _ in range(nl)]
        # `near` holds the inputs and outputs of the tapped layers, so the ablation can shift the taps by one
        near = {i: [] for x in taps_ids for i in (x - 1, x)}

        def target(tokens, a):
            got = {}
            h = t.forward(t.embed_ids(torch.tensor(tokens)), torch.arange(a, a + len(tokens), device=DEV), caches,
                          on_layer=lambda i, x: got.__setitem__(i, x) if i in near else None)
            return h, got

        h, got = target(ids, 0)
        for i in near:
            near[i].append(got[i].half())
        seq = list(ids) + [int(t.logits(t.final(h[-1:]))[0].argmax())]
        acc, recs, stop, mn = [], [], False, 1e9
        while len(seq) - len(ids) < args.tokens and not stop:
            n = len(seq) - 1  # committed positions; seq[n] is the anchor
            taps = torch.cat([torch.cat(near[i])[-CTX:] for i in taps_ids], -1).float()
            rec = {}
            ctx = d.context(taps)
            toks, _ = d.draft(ctx, n, seq[-1], rec=rec)
            h, got = target([seq[-1]] + toks, n)
            lg = t.logits(t.final(h))
            top = lg.topk(2)
            want = top.indices[:, 0].tolist()
            k = 0
            while k < len(toks) and toks[k] == want[k]:
                k += 1
            mn = min(mn, float((top.values[: k + 1, 0] - top.values[: k + 1, 1]).min()))
            rec.update(ctx=ctx, n=torch.tensor(n), anchor=torch.tensor(seq[-1]), target_argmax=torch.tensor(want),
                       accepted=torch.tensor(k), ctx_rows=torch.arange(n - len(ctx), n)[-32:], taps=taps[-32:])
            if len(acc) in (0, 5):
                recs.append(rec)
            last = rec
            new = want[: k + 1]
            for s in (200001, 200008):
                if s in new:
                    new, stop = new[: new.index(s) + 1], True
            acc.append(k)
            keep = n + len(new)
            for c in caches:
                crop(c, keep)
            for i in near:
                near[i].append(got[i][: len(new)].half())
            seq += new
        picks = {"first": recs[0], "mid": recs[-1], "last": last}
        for p, r in picks.items():
            save_file({a: b.contiguous().cpu() for a, b in r.items()}, OUT / f"{name}.{p}.safetensors")
        save_file({"seq": torch.tensor(seq), "prompt_len": torch.tensor(len(ids)), "accepted": torch.tensor(acc)},
                  OUT / f"{name}.seq.safetensors")
        print(f"\n{name}: prompt {len(ids)}, generated {len(seq) - len(ids)}, rounds {len(acc)}, mean accepted "
              f"{sum(acc) / len(acc):.2f} of 15, min top-2 gap {mn:.4f}, {time.time() - t0:.0f}s", flush=True)
        print(repr(tok.decode(seq[len(ids):])[:400]))
        # ablations: fixed anchors along the greedy text
        full = {i: torch.cat(v) for i, v in near.items()}
        anchors = list(range(len(ids), len(seq) - 2, args.stride))
        res = {}
        for ab in ("as specified", "taps = layer inputs", "embed_norm on", "unary x output_multiplier",
                   "unary softcapped", "no selector"):
            ls = [i - 1 for i in taps_ids] if ab.startswith("taps") else taps_ids
            hit = []
            for n in anchors:
                ctx = d.context(torch.cat([full[i][max(0, n - CTX):n] for i in ls], -1).float())
                toks, lg = d.draft(ctx, n, seq[n], embed_norm=ab.startswith("embed"), softcap=ab.endswith("softcapped"),
                                   scale=lib.OUT_MULT if "output_mult" in ab or "softcap" in ab else 1.0)
                if ab == "no selector":
                    toks = lg.argmax(-1).tolist()
                k = 0
                while k < 15 and n + 1 + k < len(seq) and toks[k] == seq[n + 1 + k]:
                    k += 1
                hit.append(k)
            res[ab] = sum(hit) / len(hit)
            print(f"  {ab:28s} mean accepted {res[ab]:.2f}  ({len(anchors)} anchors)", flush=True)
        summary[name] = {"prompt": len(ids), "new": len(seq) - len(ids), "accepted": acc, "ablation": res}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))


def selftest(args):
    path = os.environ.get("GLIMMER_VENDOR_DFLASH2")
    if not path:
        print("SKIP: set GLIMMER_VENDOR_DFLASH2 to the vendor's model/dflash2.py")
        return
    spec = importlib.util.spec_from_file_location("vendor_dflash2", path)
    v = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    torch.manual_seed(0)
    c = v.DFlashGroupedConv(64, 2, 16)
    torch.nn.init.normal_(c.base_kernel)
    x, y = torch.randn(16, 64), torch.randn(16, 64)
    a, co = c.prepare(x[None])
    b = c.finish(y[None], co)
    delta = (x @ c.kernel_projection.weight.T).view(16, 2, 2, 4)
    e1 = (a[0] - convolve(x, c.base_kernel[0], delta[:, 0])).abs().max()
    e2 = (b[0] - convolve(y, c.base_kernel[1], delta[:, 1])).abs().max()
    s = v.CandidateSelector(64, 100, 8, 5)
    lg = torch.randn(15, 100)
    un, cand = lg.topk(5)
    h = torch.randn(15, 64)
    ref = s(cand[None], un[None], h[None], torch.tensor([7]))[0]
    e3 = (ref - pair_scores(un, cand, h @ s.hidden_projection.weight.T, 7, s.predecessor_codebook,
                            s.successor_codebook)).abs().max()
    print(f"max abs difference: prepare {e1:.1e}, finish {e2:.1e}, selector {e3:.1e}")
    assert max(e1, e2, e3) < 1e-5


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("selftest")
    r = sp.add_parser("run")
    r.add_argument("--tokens", type=int, default=160)
    r.add_argument("--stride", type=int, default=8)
    a = ap.parse_args()
    {"selftest": selftest, "run": run}[a.cmd](a)


if __name__ == "__main__":
    main()
