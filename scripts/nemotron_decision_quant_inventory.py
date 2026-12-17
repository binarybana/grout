# /// script
# requires-python = ">=3.11"
# dependencies = ["torch==2.15.0", "safetensors==0.8.0"]
# ///
"""Inventory the NVFP4 checkpoint's quantization metadata and measure dequant-f16 rounding.

Usage (CPU only, ~4 GB RAM):
  systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 -- \
    $PY scripts/nemotron_decision_quant_inventory.py \
      --ckpt /home/jason/src/hf_models/nemotron_decision_8b_nvfp4 \
      --out testdata/nemotron_decision/quant_inventory.json [--weights-stats]
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nemotron_decision_quant as nq  # noqa: E402

PROJ = [("self_attn", "q_proj"), ("self_attn", "k_proj"), ("self_attn", "v_proj"), ("self_attn", "o_proj"),
        ("mlp", "gate_proj"), ("mlp", "up_proj"), ("mlp", "down_proj")]
SHORT = {"q_proj": "q", "k_proj": "k", "v_proj": "v", "o_proj": "o", "gate_proj": "gate", "up_proj": "up",
         "down_proj": "down"}


def f32(t):
    return float(t.to(torch.float32).item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights-stats", action="store_true", help="decode every linear and measure f16 rounding")
    a = ap.parse_args()
    ckpt = Path(a.ckpt)
    cfg = json.loads((ckpt / "config.json").read_text())
    qc = cfg["quantization_config"]
    fmts = nq.module_formats(ckpt)
    hdr = nq.read_header(ckpt / "model.safetensors")
    # config_groups cross-check
    groups = {}
    for gname, g in qc["config_groups"].items():
        for t in g["targets"]:
            groups[t] = (gname, g["weights"], g["input_activations"])
    st = safe_open(str(ckpt / "model.safetensors"), "pt")
    layers = []
    issues = []
    stats_tot = {}
    nlayers = cfg["num_hidden_layers"]
    for l in range(nlayers):
        row = {"layer": l}
        for blk, p in PROJ:
            m = f"model.layers.{l}.{blk}.{p}"
            fmt = fmts.get(m)
            g = groups.get(m)
            if fmt is None:
                issues.append(f"{m}: not in quantized_layers")
            w = hdr[m + ".weight"]
            ent = {"fmt": fmt, "w": [w["dtype"], w["shape"]]}
            ent["input_scale"] = f32(st.get_tensor(m + ".input_scale"))
            if fmt == "NVFP4":
                ws = hdr[m + ".weight_scale"]
                assert w["dtype"] == "U8" and ws["dtype"] == "F8_E4M3", m
                assert ws["shape"] == [w["shape"][0], w["shape"][1] * 2 // 16], m
                ent["weight_scale"] = [ws["dtype"], ws["shape"]]
                ent["weight_scale_2"] = f32(st.get_tensor(m + ".weight_scale_2"))
                gw = g[1] if g else None
                if g and not (gw.get("num_bits") == 4 and gw.get("group_size") == 16):
                    issues.append(f"{m}: config_group weights {gw}")
            elif fmt == "FP8":
                assert w["dtype"] == "F8_E4M3", m
                assert hdr[m + ".weight_scale"]["shape"] == [], m
                ent["weight_scale"] = f32(st.get_tensor(m + ".weight_scale"))
                assert (m + ".weight_scale_2") not in hdr, m
            if g is None:
                issues.append(f"{m}: in no config_group")
            ent["group"] = g[0] if g else None
            if a.weights_stats:
                ent["stats"] = weight_stats(st, m, fmt)
                for kk, vv in ent["stats"].items():
                    if isinstance(vv, (int, float)) and kk.startswith("n_"):
                        stats_tot.setdefault(fmt, {}).setdefault(kk, 0)
                        stats_tot[fmt][kk] += vv
                print(m, fmt, ent["stats"], flush=True)
            row[SHORT[p]] = ent
        # fusion legality
        def same(keys, field):
            vals = [row[k].get(field) for k in keys]
            return all(v == vals[0] for v in vals)
        fq = {k: row[k]["fmt"] for k in ("q", "k", "v")}
        fg = {k: row[k]["fmt"] for k in ("gate", "up")}
        row["qkv_same_fmt"] = len(set(fq.values())) == 1
        row["gate_up_same_fmt"] = len(set(fg.values())) == 1
        row["qkv_same_input_scale"] = same(("q", "k", "v"), "input_scale")
        row["gate_up_same_input_scale"] = same(("gate", "up"), "input_scale")
        f = row["q"]["fmt"]
        wkey = "weight_scale_2" if f == "NVFP4" else "weight_scale"
        row["qkv_same_weight_global_scale"] = row["qkv_same_fmt"] and same(("q", "k", "v"), wkey)
        f = row["gate"]["fmt"]
        wkey = "weight_scale_2" if f == "NVFP4" else "weight_scale"
        row["gate_up_same_weight_global_scale"] = row["gate_up_same_fmt"] and same(("gate", "up"), wkey)
        layers.append(row)
    fp8_attn = [r["layer"] for r in layers if r["q"]["fmt"] == "FP8"]
    fp8_mlp = [r["layer"] for r in layers if r["gate"]["fmt"] == "FP8"]
    counts = {}
    for r in layers:
        for k in SHORT.values():
            counts[r[k]["fmt"]] = counts.get(r[k]["fmt"], 0) + 1
    # per-layer uniformity of format within attention / mlp
    mixed = [r["layer"] for r in layers
             if len({r[k]["fmt"] for k in ("q", "k", "v", "o")}) > 1 or len({r[k]["fmt"] for k in ("gate", "up", "down")}) > 1]
    summary = {
        "checkpoint": str(ckpt.name),
        "producer": qc.get("producer"),
        "quant_algo": qc.get("quant_algo"),
        "quant_method": qc.get("quant_method"),
        "kv_cache_quant_algo": qc.get("kv_cache_quant_algo"),
        "ignore": qc.get("ignore"),
        "config_groups": {k: {kk: vv for kk, vv in v.items() if kk != "targets"} | {"n_targets": len(v["targets"])}
                          for k, v in qc["config_groups"].items()},
        "linear_counts": counts,
        "fp8_attention_layers": fp8_attn,
        "fp8_mlp_layers": fp8_mlp,
        "layers_with_mixed_formats_within_block": mixed,
        "plan_1_2_fp8_attention_expected": list(range(19)) + [22, 25],
        "plan_1_2_fp8_mlp_expected": [0, 1, 2, 3, 33],
        "qkv_input_scale_unequal_layers": [r["layer"] for r in layers if not r["qkv_same_input_scale"]],
        "gate_up_input_scale_unequal_layers": [r["layer"] for r in layers if not r["gate_up_same_input_scale"]],
        "qkv_weight_global_scale_unequal_layers": [r["layer"] for r in layers if not r["qkv_same_weight_global_scale"]],
        "gate_up_weight_global_scale_unequal_layers": [r["layer"] for r in layers
                                                       if not r["gate_up_same_weight_global_scale"]],
        "bf16_tensors": sorted(k for k, v in hdr.items() if v["dtype"] == "BF16" and ".layers." not in k)
        + ["model.layers.N.input_layernorm.weight", "model.layers.N.post_attention_layernorm.weight"],
        "issues": issues,
    }
    summary["plan_1_2_matches"] = (summary["fp8_attention_layers"] == summary["plan_1_2_fp8_attention_expected"]
                                   and summary["fp8_mlp_layers"] == summary["plan_1_2_fp8_mlp_expected"])
    if stats_tot:
        summary["weight_stats_totals"] = stats_tot
    out = {"summary": summary, "layers": layers}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    # compact: one layer per line
    with open(a.out, "w") as f:
        f.write('{"summary": ' + json.dumps(summary, indent=1) + ',\n "layers": [\n')
        f.write(",\n".join("  " + json.dumps(r, separators=(",", ":")) for r in layers))
        f.write("\n ]}\n")
    print(json.dumps(summary, indent=1))


def weight_stats(st, m, fmt):
    """Dequant in f32 (frozen order), round to f16, measure subnormals/underflow/order effects."""
    if fmt == "NVFP4":
        packed = st.get_tensor(m + ".weight")
        s = st.get_tensor(m + ".weight_scale")
        ws2 = st.get_tensor(m + ".weight_scale_2").float()
        w32 = nq.dequant_nvfp4_f32(packed, s, ws2, order="frozen")
        w32m = nq.dequant_nvfp4_f32(packed, s, ws2, order="modelopt")
        s32 = s.float()
        extra = {
            "e4m3_scale_min_nonzero": float(s32[s32 > 0].min()) if (s32 > 0).any() else None,
            "e4m3_scale_max": float(s32.max()),
            "n_zero_block_scales": int((s32 == 0).sum()),
            "n_nan_block_scales": int(torch.isnan(s32).sum()),
            "n_order_f32_diff": int((w32 != w32m).sum()),
            "n_order_f16_diff": int((w32.half() != w32m.half()).sum()),
        }
        del w32m
    else:
        w8 = st.get_tensor(m + ".weight")
        ws = st.get_tensor(m + ".weight_scale").float()
        w32 = nq.dequant_fp8_f32(w8, ws)
        extra = {"n_nan_codes": int(torch.isnan(w8.float()).sum())}
    w16 = w32.half()
    nz = w32 != 0
    a = w32.abs()
    sub = nz & (a < nq.F16_MIN_NORMAL)
    under = nz & (w16 == 0)
    rel = ((w16.float() - w32).abs() / a.clamp_min(1e-30))[nz]
    out = {
        "n": w32.numel(),
        "n_zero": int((~nz).sum()),
        "n_f16_subnormal": int(sub.sum()),
        "n_f16_underflow_to_zero": int(under.sum()),
        "n_f16_inexact": int((w16.float() != w32).sum()),
        "absmax": float(a.max()),
        "min_nonzero_abs": float(a[nz].min()) if nz.any() else None,
        "max_rel_err_f16": float(rel.max()),
        "max_rel_err_f16_normal": float(rel[(a[nz] >= nq.F16_MIN_NORMAL)].max()),
    }
    out.update(extra)
    return out


if __name__ == "__main__":
    main()
