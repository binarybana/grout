# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch==2.15.0",
#   "transformers==5.26.0",
#   "safetensors==0.8.0",
#   "numpy",
# ]
# ///
"""Independent quant-matched oracle for Nemotron-3.5-Decision-8B-NVFP4 (PLAN_NEMOTRON_DECISION.md P0.6/P0.7).

White-box PyTorch: the upstream remote-code architecture (`NemotronForDecision` over transformers 5.26
`ministral3`), built on the meta device, with every quantized nn.Linear replaced by `QLinear` holding weights
decoded from the NVFP4 checkpoint with the ModelOpt 0.48 formulas in `nemotron_decision_quant.py`.
No grout code is used. The arithmetic mirrors grout's engine contract (src/nemotron_decision/REFERENCE_QUANT.md):

  residual stream f32 (embeddings: BF16 rows widened), RMSNorm in f32 (w * x_hat, weights BF16 widened),
  every projection input rounded to f16 (RNE), [emulated: quantize -> dequantize per module input_scale,
  result rounded to f16], weights f16 = f16((code * e4m3) * ws2) / f16(e4m3 * ws), GEMM f16 x f16 with f32
  accumulate + f32 output (torch.mm(out_dtype=f32) = cuBLAS COMPUTE_32F), RoPE / q-scale in f32 then q/k/v
  rounded to f16, attention f16 SDPA (flash; f32 softmax), output f16, SiLU*up in f32, readout f32 dot with
  the BF16 lm_head rows.

Modes: `dequant_f16` (W4A16 / W8A16) and `emulated` (W4A4 / W8A8 fake-quant activations).
Variants (noise control for tolerance calibration): `main` (above) and `alt` (GEMM as f32 x f32 on the
f16-valued operands -- a different f32 summation order --, SDPA efficient backend, 3000-row GEMM chunks).

Reuses agent R's hooks/dump machinery (`nemotron_decision_reference.py`: RowCapture, run_read, default_sample_rows,
prepared-file helpers), imported from this directory or from R's workspace.

CLI (GPU; one model load per process, ~15 GiB VRAM + activations; host RAM ~6 GB):
  flock /tmp/ram.lock gpu-run -m "nemo Q oracle" -M 12 -- $PY scripts/nemotron_decision_quant_oracle.py dump \
      --modes dequant_f16 emulated [--variant alt] [--prepared-dir DIR...] [--names ...]
  ... detail      quant_detail/: weight rows, activation codes/scales, projection outputs (layers 0 and 20)
  ... vectors     (CPU) synthetic activation-quantizer vectors -> testdata/nemotron_decision/quant_vectors.json
  ... compare     (CPU) main-vs-alt noise floor, same-mode tolerances, drift vs bf16 -> quant_report.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nemotron_decision_quant as nq  # noqa: E402

try:
    import nemotron_decision_reference as ndr  # noqa: E402
except ImportError:  # before the P0 merge, R's script lives in its own workspace
    sys.path.insert(0, "/home/jason/src/grout-nemo-ref/scripts")
    import nemotron_decision_reference as ndr  # noqa: E402

BF16_DIR = ndr.BF16_DIR
NVFP4_DIR = ndr.NVFP4_DIR
REF_DIR = ndr.REF_DIR
REPO = HERE.parent
DETAIL_LAYERS = (0, 20)  # module captures: 0 all FP8, 20 all NVFP4
# teacher-forced single-layer steps: 0 all FP8; 3 FP8 (down input_scale 3.9); 20 all NVFP4; 22 FP8 attention +
# NVFP4 MLP; 33 NVFP4 attention + FP8 MLP (down input_scale 21)
STEP_LAYERS = (0, 3, 20, 22, 33)
FULL_LAYERS = tuple(sorted({l for l in STEP_LAYERS} | {l - 1 for l in STEP_LAYERS if l > 0}))

TOL_MULT = 4.0  # tolerance = TOL_MULT x the max main-vs-alt floor (REFERENCE_QUANT.md section 5)

VARIANTS = {
    "main": dict(gemm="mm_out_f32", attn="flash", chunk=8192),
    "alt": dict(gemm="upcast_f32", attn="efficient", chunk=3000),
}

# ---------------------------------------------------------------------------------------------------------------
# quantized linear


class QStats:
    """Per-read activation statistics (overflow / clipping / underflow), aggregated per module."""

    def __init__(self):
        self.mod = {}

    def add(self, name, **kv):
        d = self.mod.setdefault(name, {})
        for k, v in kv.items():
            if k.startswith("max_"):
                d[k] = max(d.get(k, 0.0), float(v))
            else:
                d[k] = d.get(k, 0) + int(v)

    def summary(self):
        tot = {}
        for d in self.mod.values():
            for k, v in d.items():
                tot[k] = max(tot.get(k, 0.0), v) if k.startswith("max_") else tot.get(k, 0) + v
        worst = {}
        for key in ("n_fp8_clipped", "n_nvfp4_scale_saturated_blocks", "n_nvfp4_zero_scale_nonzero_blocks",
                    "n_f16_overflow"):
            items = sorted(((d.get(key, 0), n) for n, d in self.mod.items()), reverse=True)[:5]
            worst[key] = [[n, c] for c, n in items if c]
        return dict(totals=tot, worst=worst)


class QLinear(nn.Module):
    def __init__(self, name, fmt, w16, input_scale, weight_global, state):
        super().__init__()
        self.name, self.fmt = name, fmt
        self.register_buffer("w16", w16, persistent=False)
        self.out_features, self.in_features = w16.shape
        self.input_scale = float(input_scale)
        self.weight_global = float(weight_global)
        self.state = state  # shared dict: mode, variant, stats, capture

    @property
    def weight(self):  # for code that inspects .weight (device / dtype only)
        return self.w16

    def qdq(self, x16):
        """Emulated-mode activation fake quant: f16 in -> f16 out (+ codes, scales for capture)."""
        if self.fmt == "NVFP4":
            codes, s8, xhat = nq.nvfp4_act_quant(x16, self.input_scale)
            return xhat.to(torch.float16), codes, s8
        q, xhat = nq.fp8_act_quant(x16, self.input_scale)
        return xhat.to(torch.float16), q, None

    def forward(self, x):
        st = self.state
        var = VARIANTS[st["variant"]]
        shp = x.shape
        x2 = x.reshape(-1, shp[-1])
        rows = x2.shape[0]
        out = torch.empty((rows, self.out_features), dtype=torch.float32, device=x.device)
        cap = st.get("capture")
        want = cap is not None and self.name in cap["modules"]
        stats = st["stats"]
        for c0 in range(0, rows, var["chunk"]):
            xc = x2[c0:c0 + var["chunk"]]
            xf = xc.float()
            ax = xf.abs()
            n_over = int((ax > 65504.0).sum()) if xc.dtype != torch.float16 else 0
            x16 = xc.to(torch.float16)
            kv = dict(max_abs_in=float(ax.max()), n_f16_overflow=n_over)
            if st["mode"] == "emulated":
                xq, codes, s8 = self.qdq(x16)
                if self.fmt == "FP8":
                    kv["n_fp8_clipped"] = int((x16.float().abs() / self.input_scale > 448.0).sum())
                else:
                    bam = x16.float().abs().reshape(x16.shape[0], -1, 16).amax(-1)
                    sc = bam / (6.0 * self.input_scale)
                    kv["n_nvfp4_scale_saturated_blocks"] = int((sc > 448.0).sum())
                    kv["n_nvfp4_zero_scale_nonzero_blocks"] = int(((s8.float() == 0) & (bam > 0)).sum())
                    kv["n_blocks"] = int(bam.numel())
                kv["n_elems"] = int(x16.numel())
            else:
                xq, codes, s8 = x16, None, None
            stats.add(self.name, **kv)
            if var["gemm"] == "mm_out_f32":
                y = torch.mm(xq, self.w16.t(), out_dtype=torch.float32)
            else:
                y = torch.mm(xq.float(), self.w16.float().t())
            out[c0:c0 + y.shape[0]] = y
            if want:
                d = cap["data"]
                d.setdefault(f"{self.name}.x16", []).append(x16.float().cpu())
                d.setdefault(f"{self.name}.y", []).append(y.cpu())
                if codes is not None:
                    d.setdefault(f"{self.name}.xq16", []).append(xq.float().cpu())
                    if self.fmt == "NVFP4":
                        d.setdefault(f"{self.name}.act_codes", []).append(codes.cpu())
                        d.setdefault(f"{self.name}.act_block_scale_e4m3_bits", []).append(s8.view(torch.uint8).cpu())
                    else:
                        d.setdefault(f"{self.name}.act_codes_e4m3_bits", []).append(codes.view(torch.uint8).cpu())
        return out.reshape(*shp[:-1], self.out_features)


class EmbedF32(nn.Module):
    def __init__(self, w_bf16):
        super().__init__()
        self.weight = nn.Parameter(w_bf16, requires_grad=False)

    def forward(self, ids):
        return F.embedding(ids, self.weight).float()


class LmHeadF32(nn.Module):
    """lm_head over f32 rows: BF16 weight rows widened to f32, f32 dot (grout's host readout)."""

    def __init__(self, w_bf16):
        super().__init__()
        self.weight = nn.Parameter(w_bf16, requires_grad=False)

    def forward(self, x):
        x = x.float()
        outs = []
        for i in range(0, self.weight.shape[0], 16384):
            outs.append(x @ self.weight[i:i + 16384].float().t())
        return torch.cat(outs, -1)


# ---------------------------------------------------------------------------------------------------------------
# model


def decode_weight(st, name, fmt, device):
    if fmt == "NVFP4":
        packed = st.get_tensor(name + ".weight").to(device)
        s = st.get_tensor(name + ".weight_scale").to(device)
        ws2 = st.get_tensor(name + ".weight_scale_2").float()
        w = nq.dequant_nvfp4_f32(packed, s, ws2.to(device), order="frozen").to(torch.float16)
        return w, float(ws2)
    w8 = st.get_tensor(name + ".weight").to(device)
    ws = st.get_tensor(name + ".weight_scale").float()
    return nq.dequant_fp8_f32(w8, ws.to(device)).to(torch.float16), float(ws)


def build_model(device="cuda"):
    """NemotronForDecision skeleton from the remote code, quantized linears from the NVFP4 checkpoint."""
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from transformers.models.ministral3 import modeling_ministral3 as mm

    cls = get_class_from_dynamic_module("modeling_nemotron_decision.NemotronForDecision", str(BF16_DIR))
    du = sys.modules[cls.__module__.rsplit(".", 1)[0] + ".decision_utils"]
    config = AutoConfig.from_pretrained(str(BF16_DIR), trust_remote_code=True)
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = cls(config)
    model.decision_config = du.DecisionConfig.from_pretrained(str(BF16_DIR))
    model._du = du
    fmts = nq.module_formats(NVFP4_DIR)
    state = dict(mode="dequant_f16", variant="main", stats=QStats(), capture=None)
    st = safe_open(str(NVFP4_DIR / "model.safetensors"), "pt")
    inner = model.model
    for l, layer in enumerate(inner.layers):
        for blk, names in (("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
                           ("mlp", ("gate_proj", "up_proj", "down_proj"))):
            parent = getattr(layer, blk)
            for p in names:
                full = f"model.layers.{l}.{blk}.{p}"
                fmt = fmts[full]
                w16, wg = decode_weight(st, full, fmt, device)
                isc = float(st.get_tensor(full + ".input_scale"))
                setattr(parent, p, QLinear(full, fmt, w16, isc, wg, state))
        for nname in ("input_layernorm", "post_attention_layernorm"):
            norm = getattr(layer, nname)
            w = st.get_tensor(f"model.layers.{l}.{nname}.weight").to(device=device, dtype=torch.float32)
            norm.weight = nn.Parameter(w, requires_grad=False)
    inner.norm.weight = nn.Parameter(st.get_tensor("model.norm.weight").to(device=device, dtype=torch.float32),
                                     requires_grad=False)
    inner.embed_tokens = EmbedF32(st.get_tensor("model.embed_tokens.weight").to(device))
    model.lm_head = LmHeadF32(st.get_tensor("lm_head.weight").to(device))
    inner.rotary_emb = mm.Ministral3RotaryEmbedding(config).to(device)
    for n, t in list(model.named_parameters()) + list(model.named_buffers()):
        assert t.device.type != "meta", f"{n} still on meta"
    model.eval()
    model._qstate = state
    return model


class F16Attention:
    """Replace the 'sdpa' attention function: q/k/v rounded to f16, non-causal SDPA (flash or efficient), f16
    output (grout's fmha contract). GQA via repeat_interleave."""

    def __init__(self, backend):
        self.backend = backend

    def __enter__(self):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        from torch.nn.attention import SDPBackend

        self._saved = ALL_ATTENTION_FUNCTIONS["sdpa"]
        be = self.backend

        def f16_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
            q = query.to(torch.float16)
            rep = q.shape[1] // key.shape[1]
            k = key.to(torch.float16).repeat_interleave(rep, dim=1)
            v = value.to(torch.float16).repeat_interleave(rep, dim=1)
            mask = attention_mask
            if mask is not None and mask.dtype != torch.bool:
                mask = mask.to(q.dtype)
            backends = [SDPBackend.FLASH_ATTENTION] if (be == "flash" and mask is None) else \
                [SDPBackend.EFFICIENT_ATTENTION]
            with torch.nn.attention.sdpa_kernel(backends):
                o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scaling, is_causal=False)
            return o.transpose(1, 2).contiguous(), None

        ALL_ATTENTION_FUNCTIONS["sdpa"] = f16_attention
        return self

    def __exit__(self, *exc):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        ALL_ATTENTION_FUNCTIONS["sdpa"] = self._saved


# ---------------------------------------------------------------------------------------------------------------
# dumps


def run_mode(model, read, rows, mode, variant, detail_layers=(), full_layers=()):
    st = model._qstate
    st["mode"], st["variant"], st["stats"] = mode, variant, QStats()
    with F16Attention(VARIANTS[variant]["attn"]):
        # R's run_read wraps sdpa_kernel(default backends) around the call; our function sets its own.
        out, answers, meta = ndr.run_read(model, read, rows, detail_layers=detail_layers, full_layers=full_layers)
    meta["quant_stats"] = st["stats"].summary()
    return out, answers, meta


def dump_cases(model, files, modes, variant, out_root: Path, skip_existing=False, max_tokens=32768):
    for f in files:
        prep = ndr.load_prepared(f)
        name = prep["name"]
        for mode in modes:
            sub = mode if variant == "main" else f"{mode}_alt"
            out_dir = out_root / sub
            side = out_dir / f"{name}.json"
            if skip_existing and side.exists():
                print(f"{name} {sub}: exists, skipped")
                continue
            reads_meta, all_answers = [], []
            for ri, read in enumerate(prep["reads"]):
                n = len(read["ids"])
                if n > max_tokens:
                    reads_meta.append(dict(read=ri, tokens=n, skipped=f"> {max_tokens} tokens"))
                    print(f"{name} r{ri}: {n} tokens, skipped")
                    continue
                rows = ndr.default_sample_rows(n, read["readout_rows"])
                out, answers, meta = run_mode(model, read, rows, mode, variant)
                fname = f"{name}.safetensors" if len(prep["reads"]) == 1 else f"{name}__r{ri}.safetensors"
                ndr.save_dump(out_dir / fname, out)
                probs = [out[f"option_probs_{q}"].tolist() for q in range(len(read["questions"]))]
                probs32 = [out[f"option_probs_f32_{q}"].tolist() for q in range(len(read["questions"]))]
                reads_meta.append(dict(read=ri, file=fname, **meta, n_sample_rows=len(rows), probs=probs,
                                       probs_f32=probs32))
                all_answers.extend(answers)
                qs = meta["quant_stats"]["totals"]
                print(f"{name} {sub} r{ri}: T={n} {meta['seconds']:.2f}s peak+{meta['peak_extra_bytes'] / 2**30:.2f}"
                      f" GiB probs={[[round(p, 4) for p in pp][:6] for pp in probs]} "
                      f"clip={ {k: v for k, v in qs.items() if k.startswith('n_') and 'elems' not in k and 'blocks' != k} }",
                      flush=True)
            ndr.write_json(side, dict(name=name, layout=prep.get("layout"), mode=mode, variant=variant,
                                      reads=reads_meta, answers=all_answers))


DETAIL_WEIGHT_MODULES = ["model.layers.0.self_attn.q_proj", "model.layers.0.mlp.down_proj",
                         "model.layers.20.self_attn.q_proj", "model.layers.20.self_attn.k_proj",
                         "model.layers.20.mlp.down_proj", "model.layers.33.mlp.down_proj"]


def weight_detail(device="cuda"):
    """Raw checkpoint bytes + decoded rows (f32 exact, f16 frozen) for a few rows of a few modules."""
    from safetensors import safe_open

    st = safe_open(str(NVFP4_DIR / "model.safetensors"), "pt")
    fmts = nq.module_formats(NVFP4_DIR)
    out, meta = {}, {}
    for m in DETAIL_WEIGHT_MODULES:
        fmt = fmts[m]
        w = st.get_tensor(m + ".weight")
        n = w.shape[0]
        rows = sorted({0, 1, 2, n // 2, n - 2, n - 1})
        idx = torch.tensor(rows)
        k = m.replace("model.layers.", "l").replace(".self_attn", "").replace(".mlp", "")
        out[f"{k}.rows"] = idx
        if fmt == "NVFP4":
            packed = w.index_select(0, idx)
            s = st.get_tensor(m + ".weight_scale").index_select(0, idx)
            ws2 = st.get_tensor(m + ".weight_scale_2").float()
            w32 = nq.dequant_nvfp4_f32(packed, s, ws2, order="frozen")
            w32m = nq.dequant_nvfp4_f32(packed, s, ws2, order="modelopt")
            out[f"{k}.packed_u8"] = packed
            out[f"{k}.weight_scale_e4m3_bits"] = s.view(torch.uint8)
            out[f"{k}.weight_scale_2"] = ws2.reshape(1)
            meta[k] = dict(fmt=fmt, shape=list(w.shape), rows=rows, weight_scale_2=float(ws2),
                           order_f16_diffs=int((w32.half() != w32m.half()).sum()))
        else:
            w8 = w.index_select(0, idx)
            ws = st.get_tensor(m + ".weight_scale").float()
            w32 = nq.dequant_fp8_f32(w8, ws)
            out[f"{k}.weight_e4m3_bits"] = w8.view(torch.uint8)
            out[f"{k}.weight_scale"] = ws.reshape(1)
            meta[k] = dict(fmt=fmt, shape=list(w.shape), rows=rows, weight_scale=float(ws))
        meta[k]["input_scale"] = float(st.get_tensor(m + ".input_scale"))
        out[f"{k}.input_scale"] = st.get_tensor(m + ".input_scale").float().reshape(1)
        out[f"{k}.deq_f32"] = w32
        out[f"{k}.deq_f16"] = w32.half()
    return out, meta


def detail(model, prep_file, out_dir: Path):
    prep = ndr.load_prepared(prep_file)
    read = prep["reads"][0]
    n = len(read["ids"])
    wd, wmeta = weight_detail()
    ndr.save_dump(out_dir / "weights.safetensors", wd)
    summary = dict(case=prep["name"], tokens=n, weights=wmeta, modes={})
    mods = [f"model.layers.{l}.{b}.{p}" for l in DETAIL_LAYERS for b, ps in
            (("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")), ("mlp", ("gate_proj", "up_proj", "down_proj")))
            for p in ps]
    for mode in ("dequant_f16", "emulated"):
        model._qstate["capture"] = dict(modules=set(mods), data={})
        out, answers, meta = run_mode(model, read, list(range(n)), mode, "main", full_layers=FULL_LAYERS)
        data = model._qstate["capture"]["data"]
        model._qstate["capture"] = None
        tens = {k: torch.cat(v, 0) for k, v in data.items()}
        for k in [k for k in out if k.startswith("layer_") and ("_hidden_full" in k)]:
            tens[k] = out[k]
        tens["embed_full"] = out["embed"]  # rows = all rows here
        for k in ("ids", "positions", "final_norm", "readout_rows"):
            tens[k] = out[k]
        for k in out:
            if k.startswith("option_"):
                tens[k] = out[k]
        # per-module scalars
        for m in mods:
            q = model.get_submodule(m)
            tens[f"{m}.input_scale"] = torch.tensor([q.input_scale])
        ndr.save_dump(out_dir / f"{prep['name']}_{mode}.safetensors", tens)
        summary["modes"][mode] = dict(answers=answers, quant_stats=meta["quant_stats"])
        print(f"detail {mode}: {len(tens)} tensors")
        # noise control at module level: same capture under the alt variant (different GEMM summation order and
        # attention kernel upstream of each module input); how many activation codes / outputs move.
        model._qstate["capture"] = dict(modules=set(mods), data={})
        run_mode(model, read, list(range(n)), mode, "alt")
        alt = {k: torch.cat(v, 0) for k, v in model._qstate["capture"]["data"].items()}
        model._qstate["capture"] = None
        cmp = {}
        for m in mods:
            c = dict(x16_rel_l2=_rel(tens[f"{m}.x16"], alt[f"{m}.x16"]),
                     x16_frac_diff=float((tens[f"{m}.x16"] != alt[f"{m}.x16"]).float().mean()),
                     y_rel_l2=_rel(tens[f"{m}.y"], alt[f"{m}.y"]),
                     y_max_abs=float((tens[f"{m}.y"] - alt[f"{m}.y"]).abs().max()))
            for key in ("act_codes", "act_codes_e4m3_bits", "act_block_scale_e4m3_bits"):
                if f"{m}.{key}" in tens:
                    c[f"{key}_frac_diff"] = float((tens[f"{m}.{key}"] != alt[f"{m}.{key}"]).float().mean())
            cmp[m] = c
        summary["modes"][mode]["main_vs_alt_module_noise"] = cmp
        if mode == "emulated":
            summary["quantizer_form_diffs"] = quantizer_form_diffs(model, tens, mods)
        summary["modes"][mode]["gemm_noise"] = gemm_noise(model, tens, mods, mode)
        summary["modes"][mode]["single_layer_noise"] = single_layer_noise(model, tens, read, mode)
        print(json.dumps({m.replace("model.layers.", "l"): {k: round(v, 8) for k, v in c.items()}
                          for m, c in cmp.items()}, indent=0))
    ndr.write_json(out_dir / "detail_summary.json", summary)


def quantizer_form_diffs(model, tens, mods):
    """On real captured f16 activations: how often alternative (equally plausible) quantizer arithmetic disagrees
    with the frozen form. NVFP4: vLLM-style reciprocal multiplies; FP8: ModelOpt's 448/amax form."""
    res = {}
    for m in mods:
        q = model.get_submodule(m)
        x16 = tens[f"{m}.x16"].to(torch.float16)
        if q.fmt == "NVFP4":
            c0, s0, _ = nq.nvfp4_act_quant(x16, q.input_scale)
            c1, s1 = nq.nvfp4_act_quant_reciprocal(x16, q.input_scale)
            res[m] = dict(code_diffs=int((c0 != c1).sum()), scale_diffs=int((s0.view(torch.uint8) !=
                                                                             s1.view(torch.uint8)).sum()),
                          n=int(c0.numel()), n_blocks=int(s0.numel()))
        else:
            c0, _ = nq.fp8_act_quant(x16, q.input_scale)
            c1, _ = nq.fp8_act_quant_modelopt(x16, q.input_scale)
            res[m] = dict(code_diffs=int((c0.view(torch.uint8) != c1.view(torch.uint8)).sum()), n=int(c0.numel()))
    print("quantizer form diffs:", json.dumps(res))
    return res


@torch.inference_mode()
def gemm_noise(model, tens, mods, mode):
    """Projection-output floor on identical operands: cuBLAS f16 x f16 -> f32 (torch.mm out_dtype) vs an f32 GEMM
    of the same f16-valued operands (different summation order), and both vs an f64 GEMM."""
    res = {}
    for m in mods:
        q = model.get_submodule(m)
        x = tens[f"{m}.xq16" if mode == "emulated" else f"{m}.x16"].to(q.w16.device).to(torch.float16)
        y = torch.mm(x, q.w16.t(), out_dtype=torch.float32)
        assert torch.equal(y.cpu(), tens[f"{m}.y"]), m
        y2 = torch.mm(x.float(), q.w16.float().t())
        y64 = torch.mm(x.double(), q.w16.double().t())
        rowmax = y64.abs().amax(-1, keepdim=True).clamp_min(1e-30)
        res[m] = dict(alt_rel_l2=_rel(y.double(), y2.double()), f64_rel_l2=_rel(y64, y.double()),
                      alt_max_abs_over_rowmax=float(((y - y2).abs().double() / rowmax).max()),
                      f64_max_abs_over_rowmax=float(((y.double() - y64).abs() / rowmax).max()),
                      y_absmax=float(y64.abs().max()))
    print(f"gemm noise {mode}: max alt_rel_l2 {max(r['alt_rel_l2'] for r in res.values()):.2e} "
          f"max f64_rel_l2 {max(r['f64_rel_l2'] for r in res.values()):.2e} "
          f"max f64_max_abs_over_rowmax {max(r['f64_max_abs_over_rowmax'] for r in res.values()):.2e}", flush=True)
    return res


@torch.inference_mode()
def single_layer_noise(model, tens, read, mode):
    """Teacher-forced single decoder layers: the main run's full input hidden state through layer l under the
    main and alt variants. Floor for grout's single-layer parity tests (same input, same mode)."""
    inner = model.model
    dev = model.lm_head.weight.device
    pos = torch.tensor([read["positions"]], device=dev)
    res = {}
    st = model._qstate
    for l in STEP_LAYERS:
        h_in = (tens["embed_full"] if l == 0 else tens[f"layer_{l - 1}_hidden_full"]).to(dev)[None]
        ref = tens[f"layer_{l}_hidden_full"]
        cos_sin = inner.rotary_emb(h_in, pos)
        outs = {}
        for var in ("main", "alt"):
            st["mode"], st["variant"], st["stats"] = mode, var, QStats()
            with F16Attention(VARIANTS[var]["attn"]):
                o = inner.layers[l](h_in, attention_mask=None, position_ids=pos, position_embeddings=cos_sin)
            outs[var] = (o[0] if isinstance(o, tuple) else o)[0].float().cpu()
        a, b = outs["main"], outs["alt"]
        prow = (a - b).norm(dim=-1) / a.norm(dim=-1)
        res[l] = dict(main_equals_full_run=bool(torch.equal(a, ref)), main_vs_full_rel_l2=_rel(ref, a),
                      alt_rel_l2=_rel(a, b), alt_row_rel_max=float(prow.max()), alt_row_rel_median=float(prow.median()),
                      alt_max_abs=float((a - b).abs().max()))
        print(f"single layer {l} {mode}: {res[l]}", flush=True)
    return res


# ---------------------------------------------------------------------------------------------------------------
# synthetic quantizer vectors (CPU)


def f16_bits(t):
    return t.to(torch.float16).view(torch.int16).to(torch.int32).bitwise_and(0xFFFF).tolist()


def vectors(out_path: Path):
    """Edge-case vectors for the activation quantizers (f16 inputs, expected codes / scales / f16 outputs)."""
    g = torch.Generator().manual_seed(1234)
    cases = []
    isc = 0.0123  # arbitrary static input scale (f32)

    def nv_case(name, x, input_scale=isc):
        x16 = x.to(torch.float16).reshape(1, -1)
        codes, s8, xhat = nq.nvfp4_act_quant(x16, input_scale)
        cases.append(dict(name=name, fmt="NVFP4", input_scale=input_scale,
                          input_scale_bits=int(torch.tensor([input_scale], dtype=torch.float32).view(torch.int32)[0]),
                          x_f16_bits=f16_bits(x16[0]), codes=codes[0].tolist(),
                          block_scale_e4m3_bits=s8.view(torch.uint8)[0].tolist(),
                          xq_f16_bits=f16_bits(xhat[0])))

    def fp8_case(name, x, input_scale=isc):
        x16 = x.to(torch.float16).reshape(1, -1)
        q, xhat = nq.fp8_act_quant(x16, input_scale)
        qm, _ = nq.fp8_act_quant_modelopt(x16, input_scale)
        cases.append(dict(name=name, fmt="FP8", input_scale=input_scale,
                          input_scale_bits=int(torch.tensor([input_scale], dtype=torch.float32).view(torch.int32)[0]),
                          x_f16_bits=f16_bits(x16[0]), codes_e4m3_bits=q.view(torch.uint8)[0].tolist(),
                          xq_f16_bits=f16_bits(xhat[0]),
                          modelopt_form_code_diffs=int((q.view(torch.uint8) != qm.view(torch.uint8)).sum())))

    # NVFP4: ties on every e2m1 boundary. Block amax fixed at 6*s so scale = s exactly representable:
    # choose block scale e4m3 = 1.0 -> scale = input_scale; set amax = 6 * input_scale.
    s = isc
    ties = torch.tensor([6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0,
                         0.0])
    # f16 rounding of ties*s would break exact ties, so use input_scale = 2^-6 (power of two keeps them exact)
    nv_case("nvfp4_ties_pow2_scale", ties * 2.0**-6, input_scale=2.0**-6)
    nv_case("nvfp4_ties_offgrid_scale", ties * s, input_scale=s)
    nv_case("nvfp4_zero_block", torch.zeros(16))
    nv_case("nvfp4_neg_zero_block", -torch.zeros(16))
    nv_case("nvfp4_tiny_block_underflows_scale", torch.full((16,), 1e-7) * torch.linspace(-1, 1, 16))
    nv_case("nvfp4_tiny_block_min_subnormal_scale", torch.linspace(-1, 1, 16) * (6 * s * 2.0**-9))
    nv_case("nvfp4_saturated_scale", torch.linspace(-1, 1, 16) * (6 * s * 448 * 4))  # amax 4x over range
    nv_case("nvfp4_saturated_exact_edge", torch.linspace(-1, 1, 16) * (6 * s * 448))
    nv_case("nvfp4_random_normal", torch.randn(256, generator=g))
    nv_case("nvfp4_random_wide", torch.randn(256, generator=g) * torch.exp(torch.randn(256, generator=g) * 3))
    nv_case("nvfp4_random_large_scale", torch.randn(64, generator=g) * 3000.0, input_scale=21.0)
    # FP8: ties between e4m3 neighbours, saturation, subnormals, zero
    e = torch.tensor([1.0625, 1.1875, 448.0, 464.0, 480.0, 500.0, -1000.0, 2.0**-9, 2.0**-10, 1.5 * 2.0**-10,
                      3 * 2.0**-11, 0.0, -0.0, 240.0, 248.0, 256.0])
    fp8_case("fp8_edges_pow2_scale", e * 2.0**-4, input_scale=2.0**-4)
    fp8_case("fp8_random_normal", torch.randn(256, generator=g) * 0.5, input_scale=0.02985)
    fp8_case("fp8_random_clipping", torch.randn(256, generator=g) * 20, input_scale=0.02)
    fp8_case("fp8_large_scale", torch.randn(64, generator=g) * 3000, input_scale=21.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        f.write('{"note": "generated by scripts/nemotron_decision_quant_oracle.py vectors; formulas in '
                'src/nemotron_decision/REFERENCE_QUANT.md; x/xq as f16 bit patterns, input_scale as f32 (bits '
                'given)",\n "cases": [\n')
        f.write(",\n".join("  " + json.dumps(c, separators=(",", ":")) for c in cases))
        f.write("\n ]}\n")
    print(f"wrote {len(cases)} cases to {out_path}")


# ---------------------------------------------------------------------------------------------------------------
# compare (CPU): noise floor, tolerances, drift vs BF16


def _load(path):
    from safetensors.torch import load_file

    return load_file(str(path)) if path.exists() else None


def _kl(p, q):
    p = p.double().clamp_min(1e-30)
    q = q.double().clamp_min(1e-30)
    return float((p * (p.log() - q.log())).sum())


def _rel(a, b):
    return float((a - b).norm() / a.norm().clamp_min(1e-30))


def compare_pair(a, b):
    """Metrics between two dumps of one read (same rows)."""
    m = dict(layer_rel_l2=[], layer_max_abs=[], layer_max_abs_rel=[])
    for l in range(34):
        x, y = a[f"layer_{l}_hidden"], b[f"layer_{l}_hidden"]
        m["layer_rel_l2"].append(_rel(x, y))
        d = (x - y).abs()
        m["layer_max_abs"].append(float(d.max()))
        # max abs diff relative to the row's rms (robust to massive-activation channels)
        rms = x.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-30)
        m["layer_max_abs_rel"].append(float((d / rms).max()))
    m["final_norm_rel_l2"] = _rel(a["final_norm"], b["final_norm"])
    m["tokens"] = int(a["ids"].numel())
    q = 0
    kls, pmax, lmax, top1 = [], [], [], []
    while f"option_probs_f32_{q}" in a:
        pa, pb = a[f"option_probs_f32_{q}"], b[f"option_probs_f32_{q}"]
        kls.append(_kl(pa, pb))
        pmax.append(float((pa - pb).abs().max()))
        lmax.append(float((a[f"option_logits_f32_{q}"] - b[f"option_logits_f32_{q}"]).abs().max()))
        top1.append(int(pa.argmax() == pb.argmax()))
        q += 1
    m.update(kl=kls, prob_max_abs=pmax, logit_max_abs=lmax, top1=top1)
    return m


def compare(args):
    root = args.ref
    report = dict(noise={}, drift={})
    modes = ("dequant_f16", "emulated")
    # noise floor: main vs alt (same mode)
    for mode in modes:
        rows = {}
        for p in sorted((root / f"{mode}_alt").glob("*.safetensors")):
            a, b = _load(root / mode / p.name), _load(p)
            if a is None:
                continue
            rows[p.stem] = compare_pair(a, b)
        report["noise"][mode] = rows
    # drift vs bf16 (R's dumps): upstream probs (bf16 logits) and f32 readout of bf16 final_norm
    for mode in modes:
        rows = {}
        for p in sorted((root / "bf16").glob("*.safetensors")):
            b = _load(root / mode / p.name)
            if b is None:
                continue
            a = _load(p)
            rows[p.stem] = compare_pair(a, b)
        report["drift"][mode] = rows
    # dequant vs emulated (the arithmetic-mode gap)
    rows = {}
    for p in sorted((root / "dequant_f16").glob("*.safetensors")):
        b = _load(root / "emulated" / p.name)
        if b is not None:
            rows[p.stem] = compare_pair(_load(p), b)
    report["dequant_vs_emulated"] = rows

    def agg(rows):
        if not rows:
            return None
        kl = [k for r in rows.values() for k in r["kl"]]
        t1 = [k for r in rows.values() for k in r["top1"]]
        pm = [k for r in rows.values() for k in r["prob_max_abs"]]
        lm = [k for r in rows.values() for k in r["logit_max_abs"]]
        lay = [max(r["layer_rel_l2"]) for r in rows.values()]
        lay33 = [r["layer_rel_l2"][33] for r in rows.values()]
        lmr = [max(r["layer_max_abs_rel"]) for r in rows.values()]
        fn = [r["final_norm_rel_l2"] for r in rows.values()]
        return dict(n_reads=len(rows), n_questions=len(kl), kl_mean=sum(kl) / len(kl), kl_max=max(kl),
                    top1=sum(t1) / len(t1), top1_disagree=len(t1) - sum(t1), prob_max_abs=max(pm),
                    logit_max_abs=max(lm), layer_rel_l2_max=max(lay), layer33_rel_l2_max=max(lay33),
                    layer_max_abs_over_rms_max=max(lmr), final_norm_rel_l2_max=max(fn))

    def bucket(rows, lo, hi):
        return {k: v for k, v in rows.items() if lo < v["tokens"] <= hi}

    buckets = {"short_le_1024": (0, 1024), "long_gt_1024": (1024, 1 << 30), "beyond_16k": (16384, 1 << 30)}
    report["summary"] = dict(
        noise={m: agg(report["noise"][m]) for m in modes},
        drift={m: agg(report["drift"][m]) for m in modes},
        dequant_vs_emulated=agg(report["dequant_vs_emulated"]),
        noise_by_length={m: {b: agg(bucket(report["noise"][m], *r)) for b, r in buckets.items()} for m in modes},
        drift_by_length={m: {b: agg(bucket(report["drift"][m], *r)) for b, r in buckets.items()} for m in modes},
    )
    # per-layer floors (max / median over reads) and the derived same-mode tolerances (TOL_MULT x max floor)
    import statistics

    floors = {}
    for m in modes:
        rows = report["noise"][m]
        if not rows:
            continue
        floors[m] = dict(
            layer_rel_l2_max=[max(r["layer_rel_l2"][l] for r in rows.values()) for l in range(34)],
            layer_rel_l2_median=[statistics.median(r["layer_rel_l2"][l] for r in rows.values()) for l in range(34)],
        )
        floors[m]["layer_rel_l2_tolerance"] = [TOL_MULT * x for x in floors[m]["layer_rel_l2_max"]]
    report["layer_floors"] = floors
    ndr.write_json(args.out, report)
    print(json.dumps(report["summary"], indent=1))


# ---------------------------------------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("dump")
    p.add_argument("--modes", nargs="+", default=["dequant_f16", "emulated"])
    p.add_argument("--variant", default="main", choices=list(VARIANTS))
    p.add_argument("--prepared-dir", type=Path, nargs="+", default=[REF_DIR / "prepared_r"])
    p.add_argument("--names", nargs="*")
    p.add_argument("--out", type=Path, default=REF_DIR)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--max-tokens", type=int, default=32768)
    p = sub.add_parser("detail")
    p.add_argument("--prepared", type=Path, default=Path("/home/jason/src/grout-nemo-prompt/testdata/nemotron_decision/prepared/card_pipeline.json"))
    p.add_argument("--out", type=Path, default=REF_DIR / "quant_detail")
    p = sub.add_parser("vectors")
    p.add_argument("--out", type=Path, default=REPO / "testdata/nemotron_decision/quant_vectors.json")
    p = sub.add_parser("compare")
    p.add_argument("--ref", type=Path, default=REF_DIR)
    p.add_argument("--out", type=Path, default=REF_DIR / "quant_report.json")
    args = ap.parse_args()

    if args.cmd == "vectors":
        vectors(args.out)
        return
    if args.cmd == "compare":
        compare(args)
        return
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.perf_counter()
    with torch.inference_mode():
        model = build_model()
    print(f"built in {time.perf_counter() - t0:.1f}s, GPU alloc {torch.cuda.memory_allocated() / 2**30:.2f} GiB",
          flush=True)
    if args.cmd == "dump":
        files = ndr.prepared_files(args.prepared_dir, args.names)
        dump_cases(model, files, args.modes, args.variant, args.out, args.skip_existing, args.max_tokens)
    elif args.cmd == "detail":
        args.out.mkdir(parents=True, exist_ok=True)
        detail(model, args.prepared, args.out)


if __name__ == "__main__":
    main()
