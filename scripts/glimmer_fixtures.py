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
"""Write testdata/glimmer/fixtures.safetensors: small golden vectors for unit tests that must run without checkpoints.

    uv run scripts/glimmer_fixtures.py      # CPU; needs the checkpoints and ../hf_models/muse_glimmer_ref/text

Tensors (f16 values are stored as F16, so compare bits):
  dequant.{name}.codes U8 [2, K/2], .scale F8_E4M3 [2, K/16] (stored as U8 bits), .ws2 F32 [1], .value F16 [2, K]
        f16(f32(code * scale) * weight_scale_2), low nibble first. K = 256 (the first columns of two rows).
  mxfp8.w U8 (e4m3 bits) [2, 256], .scale_inv U8 [2, 8], .value F16 [2, 256]
  act.x F32 [R, 256], act.input_scale F32 [1]; act.{static,dynamic}.{codes U8 [R,128], scale U8 [R,16], value F32}
        block scale = e4m3_rne(clamp(amax / (6 s), 2^-9, 448)), s = input_scale or row amax / 2688;
        code = e2m1_rne(x / (scale * s)), saturating at 6. Rows 0-3 real activations, then edge rows (see EDGE).
        The sign of a zero code is free.
  kv.x / kv.codes / kv.scale / kv.value: same with s = 1 (NVFP4 KV)
  norm.x F32 [4, 6656] -> norm.weight [6656], norm.centered ((1 + w) * x * rms), norm.plain (w * x * rms)  (first 512
        output columns only)
  rope.pos I64, rope.x F32 [P, 128], rope.y F32 [P, 128]: theta 5e5, half-split pairs (i, i + 64)
  mask.q I64 [Q], mask.kv I64 [N], mask.local / mask.global / mask.draft U8 [Q, N] (draft: |.| non-causal, q - k < 2048)
  softcap.raw / softcap.out F32: 20 * tanh(raw * 0.19611613513818404 / 20)
  conv.{x [16,64], base [2,2,64], delta [16,2,2,4], prepare, finish}: DFlash-2 block convolution, finish(x) for brevity
  sel.{unary [15,16], cand [15,16], hproj [15,8], pred [100,8], succ [100,8], anchor, score [15,16,16], tokens [15]}
"""

from __future__ import annotations

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import glimmer_ref_lib as lib
from glimmer_dflash_reference import convolve, pair_scores, walk

OUT = lib.ROOT / "testdata" / "glimmer" / "fixtures.safetensors"
bits = lambda t: t.view(torch.uint8)  # noqa: E731


def codes_of(x, s, floor=True):
    """(packed codes, e4m3 scale bits, value) with the arithmetic of lib.nvfp4_fake_quant, checked against it."""
    r, k = x.shape
    b = x.view(r, k // 16, 16)
    s = s.view(-1, 1, 1) if isinstance(s, torch.Tensor) else torch.tensor(s)
    sc8 = (b.abs().amax(-1, keepdim=True) / (6.0 * s)).clamp(2.0 ** -9 if floor else 0.0, 448.0).to(torch.float8_e4m3fn)
    step = sc8.float() * s
    q = lib.e2m1_rne(torch.where(step > 0, b / step, 0.0))
    mag = torch.searchsorted(lib.E2M1[:8].contiguous(), q.abs().contiguous())
    c = (mag + 8 * torch.signbit(q)).view(r, k).to(torch.uint8)
    val = (q * step).view(r, k)
    assert torch.equal(lib.unpack_nvfp4(c[:, ::2] | (c[:, 1::2] << 4)), q.view(r, k))
    return c[:, ::2] | (c[:, 1::2] << 4), bits(sc8[..., 0].contiguous()), val


def main():
    from transformers.models.muse_glimmer import modeling_muse_glimmer as mg

    torch.manual_seed(0)
    o = {}
    ck, dk = lib.Ckpt(lib.NVFP4_DIR), lib.Ckpt(lib.DRAFT_DIR)
    p = lib.TEXT + "layers."
    for tag, c, n in (("l0_q", ck, p + "0.self_attn.q_proj"), ("l3_gate", ck, p + "3.mlp.gate_proj"),
                      ("l51_down", ck, p + "51.mlp.down_proj"), ("lm_head", ck, "lm_head"),
                      ("draft_fc", dk, "fc")):
        w, s, g = (c.get(n + x) for x in (".weight", ".weight_scale", ".weight_scale_2"))
        rows = torch.tensor([0, w.shape[0] - 1])
        w, s = w[rows][:, :128].clone(), s[rows][:, :16].clone()
        o |= {f"dequant.{tag}.codes": w, f"dequant.{tag}.scale": bits(s), f"dequant.{tag}.ws2": g.view(1),
              f"dequant.{tag}.value": lib.dequant_nvfp4(w, s, g).half()}
    n = next(k for k in ck.map if k.endswith("weight_scale_inv"))[: -len(".weight_scale_inv")]
    w, s = ck.get(n + ".weight")[:2, :256].clone(), ck.get(n + ".weight_scale_inv")[:2, :8].clone()
    o |= {"mxfp8.w": bits(w), "mxfp8.scale_inv": s, "mxfp8.value": lib.dequant_mxfp8(w, s).half()}

    with safe_open(str(lib.REF_DIR / "text" / "p600.safetensors"), "pt") as f:
        real = torch.cat([f.get_tensor("L0.pre_ff_norm")[[0, 20], :256], f.get_tensor("L3.pre_ff_norm")[[0, 20], :256]])
        kv = f.get_tensor("L3.k_cache")[[3, 20]].float()
        hid = f.get_tensor("hidden.0")[[0, 5, 10, 20]].float()
    iscale = float(ck.get(p + "0.mlp.gate_proj.input_scale"))
    # EDGE: zeros; block maxima spanning floor .. saturation; exact ties between code points; one huge outlier
    ramp = torch.randn(256) * torch.exp2(torch.arange(16) - 12.0).repeat_interleave(16)
    tie = torch.tensor([6, .25, .75, 1.25, 1.75, 2.5, 3.5, 5, -.25, -.75, -1.25, -1.75, -2.5, -3.5, -5, 0.]).repeat(16)
    out = torch.randn(256) * .05
    out[37] = 300.0
    x = torch.cat([real.float(), torch.zeros(1, 256), ramp[None], (tie * iscale * 8)[None], tie[None], out[None]])
    o |= {"act.x": x, "act.input_scale": torch.tensor([iscale])}
    dyn = x.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 2688.0
    for tag, data, s, mode in (("act.static", x, iscale, "static"), ("act.dynamic", x, dyn, "dynamic"),
                               ("kv", kv, 1.0, None)):
        c, sc, v = codes_of(data, s)
        ref = lib.act_quant(data, mode, iscale) if mode else lib.nvfp4_fake_quant(data, 1.0)
        assert torch.equal(ref, v), tag
        o |= {f"{tag}.codes": c, f"{tag}.scale": sc, f"{tag}.value": v}
    o["kv.x"] = kv

    w = ck.get(p + "1.input_layernorm.weight").float()
    rms = hid * torch.rsqrt(hid.pow(2).mean(-1, keepdim=True) + 1e-5)
    layer_norm = mg.MuseGlimmerTextDecoderLayer(tiny_cfg(), 0).input_layernorm
    layer_norm.weight.data = w
    a = layer_norm(hid)
    assert torch.allclose(a, (1 + w) * rms, rtol=1e-6)
    o |= {"norm.x": hid, "norm.weight": w, "norm.centered": a[:, :512], "norm.plain": (w * rms)[:, :512]}

    cfg = lib.text_config()
    pos = torch.tensor([0, 1, 7, 2047, 2048, 65535, 262143])
    q = torch.randn(len(pos), 128)
    cos, sin = mg.MuseGlimmerTextRotaryEmbedding(cfg)(q[None], pos[None])
    y = q * cos[0] + mg.rotate_half(q) * sin[0]
    o |= {"rope.pos": pos, "rope.x": q, "rope.y": y}

    qp, kp = torch.tensor([0, 1, 2046, 2047, 2048, 2049, 4095, 4096]), torch.cat([torch.arange(0, 4), torch.arange(2044, 2054),
                                                                                  torch.arange(4090, 4100)])
    d = qp[:, None] - kp[None]
    o |= {"mask.q": qp, "mask.kv": kp, "mask.local": ((d >= 0) & (d < 2048)).to(torch.uint8),
          "mask.global": (d >= 0).to(torch.uint8), "mask.draft": (d < 2048).to(torch.uint8)}
    assert torch.equal(lib.make_mask(qp, kp, 2048)[0, 0].to(torch.uint8), o["mask.local"])
    raw = torch.cat([torch.linspace(-400, 400, 33), torch.tensor([0.1, 1e-3, 1000.0])])
    o |= {"softcap.raw": raw, "softcap.out": lib.TextOracle.softcap(raw)}

    x, base, delta = torch.randn(16, 64), torch.randn(2, 2, 64), torch.randn(16, 2, 2, 4) * .3
    o |= {"conv.x": x, "conv.base": base, "conv.delta": delta, "conv.prepare": convolve(x, base[0], delta[:, 0]),
          "conv.finish": convolve(x, base[1], delta[:, 1])}
    un, cand = torch.randn(15, 100).topk(16)
    h, pr, su = torch.randn(15, 8), torch.randn(100, 8), torch.randn(100, 8)
    sc = pair_scores(un, cand, h, 7, lambda i: pr[i], lambda i: su[i])
    o |= {"sel.unary": un, "sel.cand": cand, "sel.hproj": h, "sel.pred": pr, "sel.succ": su,
          "sel.anchor": torch.tensor([7]), "sel.score": sc, "sel.tokens": torch.tensor(walk(sc, cand))}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous().clone() for k, v in sorted(o.items())}, OUT)
    print(OUT.relative_to(lib.ROOT), OUT.stat().st_size, "bytes,", len(o), "tensors")


def tiny_cfg():
    c = lib.text_config()
    c.intermediate_size = 16  # only the norm of this layer is used
    return c


if __name__ == "__main__":
    main()
