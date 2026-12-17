"""ModelOpt 0.48 NVFP4 / FP8 numerics for Nemotron-3.5-Decision-8B-NVFP4 (independent of grout code).

This module is the single source of the quantization formulas used by the P0 oracle
(`scripts/nemotron_decision_quant_oracle.py`). It is written from the ModelOpt 0.48.0 source
(nvidia_modelopt-0.48.0-py3-none-any.whl, sha256 bfcfd425...225c):
  - weight dequant:  modelopt/torch/quantization/qtensor/nvfp4_tensor.py  (NVFP4QTensor.dequantize, _unpack)
  - NVFP4 act. QDQ:  modelopt/torch/kernels/quantization/gemm/fp4_kernel_hopper.py (fp4_fake_quant_kernel)
                     modelopt/torch/kernels/quantization/common/nvfp4_quant.py (fp8_quantize_scale,
                     nvfp4_scalar_quant, fp4_round_magnitude)
  - FP8 act. QDQ:    modelopt/torch/quantization/tensor_quant.py (_fp8_eager / cuda fake_e4m3fy)
See src/nemotron_decision/REFERENCE_QUANT.md for the frozen contract.
"""

import json
import struct
from pathlib import Path

import torch

E2M1_MAX = 6.0
E4M3_MAX = 448.0
# code -> value, low 3 bits magnitude index, bit 3 sign (ModelOpt e2m1_values)
E2M1_VALUES = torch.tensor(
    [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32
)
F16_MIN_NORMAL = 2.0**-14


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h


def quant_config(ckpt):
    cfg = json.loads((Path(ckpt) / "config.json").read_text())
    return cfg["quantization_config"]


def module_formats(ckpt):
    """{module_name: 'NVFP4'|'FP8'} from quantization_config.quantized_layers."""
    qc = quant_config(ckpt)
    return {k: v["quant_algo"] for k, v in qc["quantized_layers"].items()}


# ---------------------------------------------------------------- weights


def unpack_fp4_codes(packed_u8):
    """[N, K/2] u8 -> [N, K] u8 codes. Element 2j = low nibble, element 2j+1 = high nibble."""
    n, kh = packed_u8.shape
    out = torch.empty((n, kh * 2), dtype=torch.uint8, device=packed_u8.device)
    out[:, 0::2] = packed_u8 & 0x0F
    out[:, 1::2] = packed_u8 >> 4
    return out


def fp4_code_values(codes):
    return E2M1_VALUES.to(codes.device)[codes.long()]


def dequant_nvfp4_f32(packed_u8, weight_scale_e4m3, weight_scale_2, order="frozen"):
    """f32 dequant. order='frozen': (code * e4m3) * ws2  (code*e4m3 is exact in f32; one rounding).
    order='modelopt': code * (e4m3 * ws2)  (ModelOpt NVFP4QTensor.dequantize; two f32 roundings)."""
    vals = fp4_code_values(unpack_fp4_codes(packed_u8))  # [N, K] f32
    n, k = vals.shape
    s = weight_scale_e4m3.to(torch.float32)  # [N, K/16]
    ws2 = torch.as_tensor(weight_scale_2, dtype=torch.float32, device=vals.device)
    v = vals.view(n, k // 16, 16)
    if order == "frozen":
        return ((v * s.unsqueeze(-1)) * ws2).view(n, k)
    return (v * (s * ws2).unsqueeze(-1)).view(n, k)


def dequant_fp8_f32(w_e4m3, weight_scale):
    return w_e4m3.to(torch.float32) * torch.as_tensor(weight_scale, dtype=torch.float32, device=w_e4m3.device)


# ---------------------------------------------------------------- activations


def e2m1_round_magnitude(a):
    """|x|/scale -> nearest e2m1 magnitude, ties to even mantissa (ModelOpt fp4_round_magnitude).
    Saturates to 6 above 5.0 (no inf/nan possible for finite input)."""
    return torch.where(
        a <= 0.25, 0.0,
        torch.where(a < 0.75, 0.5,
        torch.where(a <= 1.25, 1.0,
        torch.where(a < 1.75, 1.5,
        torch.where(a <= 2.5, 2.0,
        torch.where(a < 3.5, 3.0,
        torch.where(a <= 5.0, 4.0, 6.0))))))).to(torch.float32)


_MAG_TO_CODE = {0.0: 0, 0.5: 1, 1.0: 2, 1.5: 3, 2.0: 4, 3.0: 5, 4.0: 6, 6.0: 7}


def nvfp4_act_quant(x, input_scale):
    """NVFP4 activation quantization with a static global scale (ModelOpt fp4_fake_quant_block,
    global_amax = input_scale * 6 * 448, so global_scale == input_scale).

    x: [..., K] (any float dtype; converted to f32 exactly). K % 16 == 0.
    Returns (codes u8 [..., K] (sign<<3 | mag index), block_scale_e4m3 [..., K/16] float8_e4m3fn,
             xhat f32 [..., K]) with xhat = sign * mag * (f32(block_scale) * input_scale).
    """
    xf = x.to(torch.float32)
    shp = xf.shape
    xb = xf.reshape(*shp[:-1], shp[-1] // 16, 16)
    gs = torch.tensor(float(input_scale), dtype=torch.float32, device=x.device)
    amax = xb.abs().amax(dim=-1, keepdim=True)
    s = amax / (6.0 * gs)  # 6.0*gs is one f32 rounding, then a division (f32, RN)
    s = torch.clamp(s, max=E4M3_MAX)  # saturate; NaN never arises for finite x
    s8 = s.to(torch.float8_e4m3fn)  # RNE; below 2^-10 -> 0 (no lower clamp)
    scale = s8.to(torch.float32) * gs  # f32 product
    zero = scale == 0.0
    safe = torch.where(zero, torch.ones_like(scale), scale)
    a = xb.abs() / safe  # f32 division
    mag = e2m1_round_magnitude(a)
    mag = torch.where(zero.expand_as(mag), torch.zeros_like(mag), mag)
    zb = zero.expand_as(mag)
    xhat = torch.where(xb >= 0, mag * scale, -(mag * scale))
    xhat = torch.where(zb, torch.zeros_like(xhat), xhat)  # zero block scale -> +0.0 (ModelOpt)
    # codes: sign bit = (x < 0) (a negative x that rounds to 0 gives code 8 = -0.0); zero-scale blocks -> 0
    idx = torch.bucketize(mag, torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=x.device))
    codes = (idx.to(torch.uint8) | (((xb < 0) & ~zb).to(torch.uint8) << 3))
    return codes.reshape(shp), s8.squeeze(-1), xhat.reshape(shp)


def fp8_act_quant(x, input_scale):
    """FP8 per-tensor static activation quantization (canonical deployed form):
    q = e4m3fn_RNE(clamp(f32(x) / input_scale, -448, 448)); xhat = f32(q) * input_scale.
    ModelOpt's training form multiplies by (448/amax) and 1/(448/amax) (amax = input_scale*448);
    the difference is <= 1 f32 ulp of the scaled value (see REFERENCE_QUANT.md)."""
    xf = x.to(torch.float32)
    sc = torch.tensor(float(input_scale), dtype=torch.float32, device=x.device)
    q = torch.clamp(xf / sc, -E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return q, q.to(torch.float32) * sc


def fp8_act_quant_modelopt(x, input_scale):
    """ModelOpt _fp8_eager form with amax = input_scale * 448 (for the measurement of the
    division-vs-reciprocal difference)."""
    xf = x.to(torch.float32)
    amax = torch.tensor(float(input_scale), dtype=torch.float32, device=x.device) * 448.0
    scale = 448.0 / amax
    q = torch.clamp(xf * scale, -448.0, 448.0).to(torch.float8_e4m3fn)
    return q, q.to(torch.float32) * (1 / scale)


def nvfp4_act_quant_reciprocal(x, input_scale):
    """vLLM-style arithmetic (csrc/quantization/fp4/nvfp4_utils.cuh), with exact f32 reciprocals in place of
    rcp.approx: SF = e4m3((1/is) * (amax * (1/6))); out_scale = 1 / (f32(SF) * is); code = e2m1_rne(|x| *
    out_scale). Used only to measure how often a reciprocal-multiply implementation disagrees with the frozen
    division form on real activations (see REFERENCE_QUANT.md tolerances)."""
    xf = x.to(torch.float32)
    shp = xf.shape
    xb = xf.reshape(*shp[:-1], shp[-1] // 16, 16)
    gs_inv = torch.tensor(1.0, dtype=torch.float32, device=x.device) / torch.tensor(
        float(input_scale), dtype=torch.float32, device=x.device)
    amax = xb.abs().amax(dim=-1, keepdim=True)
    sixth = torch.tensor(1.0, dtype=torch.float32) / torch.tensor(6.0, dtype=torch.float32)
    s = gs_inv * (amax * sixth.to(x.device))
    s8 = torch.clamp(s, max=E4M3_MAX).to(torch.float8_e4m3fn)
    sf = s8.to(torch.float32)
    is_t = torch.tensor(float(input_scale), dtype=torch.float32, device=x.device)
    out_scale = torch.where(sf == 0, torch.zeros_like(sf), 1.0 / (sf * (1.0 / gs_inv)))
    a = xb.abs() * out_scale
    mag = e2m1_round_magnitude(a)
    idx = torch.bucketize(mag, torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=x.device))
    zb = (sf == 0).expand_as(mag)
    codes = (idx.to(torch.uint8) | (((xb < 0) & ~zb).to(torch.uint8) << 3))
    del is_t
    return codes.reshape(shp), s8.squeeze(-1)
