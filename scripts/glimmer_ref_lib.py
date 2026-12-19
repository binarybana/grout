"""Shared pieces of the Muse-Glimmer-1.5 reference scripts (no CLI; see glimmer_reference.py, glimmer_kld_reference.py).

The forward is upstream `transformers` code (`MuseGlimmerTextDecoderLayer`, 5.27.1). This file only adds checkpoint
reading, NVFP4 / MXFP8 dequantization, activation and KV fake-quantization through hooks and the `cache` argument,
explicit masks, and layer streaming. `glimmer_reference.py selftest` checks the assembly (masks, KV cache, chunking)
against the stock `MuseGlimmerTextModel.forward` on a tiny random config.

Numerics: every op runs in f32. "W4A16" weights are rounded once to f16, `f16(f32(code * scale) * weight_scale_2)`, the
order of grout's `nemotron_decision::dequant::nvfp4_to_f16`.
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
HF = Path(os.environ.get("GROUT_HF_MODELS", ROOT.parent / "hf_models"))
NVFP4_DIR = HF / "muse_glimmer_1_5_nvfp4"
DRAFT_DIR = HF / "muse_glimmer_1_5_nvfp4_assistant"
BF16_DIR = HF / "muse_glimmer_1_5_bf16"
REF_DIR = HF / "muse_glimmer_ref"
DEV = "cuda"
TEXT = "model.language_model."
OUT_MULT = 0.19611613513818404
SOFTCAP = 20.0

_DT = {
    "F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16, "U8": torch.uint8,
    "F8_E4M3": torch.float8_e4m3fn, "I64": torch.int64, "I32": torch.int32,
}


class Ckpt:
    """Sharded safetensors reader using plain reads (no mmap, so the memory cgroup stays small)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        index = self.path / "model.safetensors.index.json"
        self.map = json.loads(index.read_text())["weight_map"] if index.exists() else None
        self.files: dict[str, tuple] = {}
        if self.map is None:
            h, _, _ = self._open("model.safetensors")
            self.map = {k: "model.safetensors" for k in h if k != "__metadata__"}

    def _open(self, f: str):
        if f not in self.files:
            fh = open(self.path / f, "rb", buffering=0)
            n = struct.unpack("<Q", fh.read(8))[0]
            self.files[f] = (json.loads(fh.read(n)), 8 + n, fh)
        return self.files[f]

    def __contains__(self, name: str) -> bool:
        return name in self.map

    def get(self, name: str, device: str = "cpu") -> torch.Tensor:
        h, off, fh = self._open(self.map[name])
        m = h[name]
        a, b = m["data_offsets"]
        buf = bytearray(b - a)
        view, done = memoryview(buf), 0
        while done < b - a:
            done += os.preadv(fh.fileno(), [view[done:done + (1 << 30)]], off + a + done)
        return torch.frombuffer(buf, dtype=_DT[m["dtype"]]).reshape(m["shape"]).to(device)


E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)


def unpack_nvfp4(codes: torch.Tensor) -> torch.Tensor:
    """U8 [N, K/2] -> f32 E2M1 values [N, K]; low nibble first."""
    lut = E2M1.to(codes.device)
    c = torch.stack((codes & 15, codes >> 4), dim=-1).reshape(codes.shape[0], -1)
    return lut[c.int()]


def dequant_nvfp4(codes, scale, ws2, round_f16: bool = True) -> torch.Tensor:
    w = unpack_nvfp4(codes)
    n, k = w.shape
    w = (w.view(n, k // 16, 16) * scale.float()[..., None]).view(n, k) * ws2.float().reshape(())
    return w.half().float() if round_f16 else w


def dequant_mxfp8(w, scale_inv, round_f16: bool = True) -> torch.Tensor:
    """F8_E4M3 [N, K] with one E8M0 exponent byte per 32 columns: value = w * 2^(byte - 127)."""
    n, k = w.shape
    s = torch.exp2(scale_inv.float() - 127.0)
    out = (w.float().view(n, k // 32, 32) * s[..., None]).view(n, k)
    return out.half().float() if round_f16 else out


class PackedLinear:
    """One checkpoint linear kept in its stored format on the GPU; `dense()` gives the f32 weight."""

    def __init__(self, ck: Ckpt, name: str, device=DEV, round_f16=True):
        self.round_f16 = round_f16
        self.w = ck.get(name + ".weight", device)
        self.kind = "plain"
        if name + ".weight_scale_2" in ck:
            self.kind = "nvfp4"
            self.s, self.g = ck.get(name + ".weight_scale", device), ck.get(name + ".weight_scale_2", device)
        elif name + ".weight_scale_inv" in ck:
            self.kind = "mxfp8"
            self.s = ck.get(name + ".weight_scale_inv", device)
        self.input_scale = float(ck.get(name + ".input_scale")) if name + ".input_scale" in ck else None

    def dense(self, rows: slice | torch.Tensor = slice(None)) -> torch.Tensor:
        if self.kind == "nvfp4":
            return dequant_nvfp4(self.w[rows], self.s[rows], self.g, self.round_f16)
        if self.kind == "mxfp8":
            return dequant_mxfp8(self.w[rows], self.s[rows], self.round_f16)
        return self.w[rows].float()

    def dense_mx8(self, stats: dict | None = None) -> torch.Tensor:
        """NVFP4 weight re-blocked to MXFP8 along K. code * block scale is encoded; weight_scale_2 stays outside (it is a
        per-tensor factor of the GEMM), so codes 0, .5, 1, 2, 4 stay exact and only 1.5, 3, 6 round."""
        w = dequant_nvfp4(self.w, self.s, torch.ones((), device=self.w.device), False)
        return mx8_fake_quant(w, stats=stats) * self.g.float().reshape(())


# ---- fake quantization -------------------------------------------------------------------------------------------


def e2m1_rne(x: torch.Tensor) -> torch.Tensor:
    """Round to the E2M1 grid, ties to even mantissa, saturating at 6."""
    a = x.abs()
    step = torch.where(a < 2, 0.5, torch.where(a < 4, 1.0, 2.0))
    return torch.copysign((torch.round(a / step) * step).clamp_max(6.0), x)


def e4m3_rne(x: torch.Tensor) -> torch.Tensor:
    """Round non-negative x (<= 448) to e4m3, ties to even (2^-9 is the smallest subnormal)."""
    return x.to(torch.float8_e4m3fn).float()


def nvfp4_fake_quant(x: torch.Tensor, s, floor: bool = True, stats: dict | None = None) -> torch.Tensor:
    """Quantize-dequantize x over blocks of 16 along the last axis. `s` = global scale as a multiplier (float, or a
    tensor broadcastable to x[..., :1]). `floor`: clamp the block scale at 2^-9 (QAT spec) instead of letting it be 0."""
    shape = x.shape
    b = x.reshape(*shape[:-1], shape[-1] // 16, 16)
    s = s[..., None] if isinstance(s, torch.Tensor) else torch.tensor(s, dtype=torch.float32, device=x.device)
    raw = b.abs().amax(-1, keepdim=True) / (6.0 * s)
    sc = e4m3_rne(raw.clamp(2.0 ** -9 if floor else 0.0, 448.0))
    step = sc * s
    q = torch.where(step > 0, e2m1_rne(b / torch.where(step > 0, step, 1.0)), 0.0)
    if stats is not None:
        stats["blocks"] = stats.get("blocks", 0) + raw.numel()
        stats["saturated_blocks"] = stats.get("saturated_blocks", 0) + int((raw > 448).sum())
        stats["floor_blocks"] = stats.get("floor_blocks", 0) + int(((raw < 2.0 ** -10) & (raw > 0)).sum())
        stats["zeroed"] = stats.get("zeroed", 0) + int(((q == 0) & (b != 0)).sum())
        stats["sq_err"] = stats.get("sq_err", 0.0) + float(((q * step - b).double() ** 2).sum())
        stats["sq"] = stats.get("sq", 0.0) + float((b.double() ** 2).sum())
    return (q * step).reshape(shape)


def add_stats(stats: dict | None, x: torch.Tensor, xq: torch.Tensor) -> None:
    if stats is not None:
        stats["sq_err"] = stats.get("sq_err", 0.0) + float((xq - x).double().pow(2).sum())
        stats["sq"] = stats.get("sq", 0.0) + float(x.double().pow(2).sum())


def e8m0_ceil(x: torch.Tensor) -> torch.Tensor:
    """Smallest power of two >= x (x > 0), the f32 -> e8m0 conversion with rounding towards +inf."""
    m, e = torch.frexp(x)
    return torch.ldexp(torch.ones_like(x), e - (m == 0.5).to(e.dtype))


def mx8_fake_quant(x: torch.Tensor, dim: int = -1, stats: dict | None = None) -> torch.Tensor:
    """MXFP8 quantize-dequantize as `mx8_rows` (src/nemotron_decision/fmha_fp8.rs): per block of 32 along `dim`
    (zero-padded at the end), scale = amax / 448 rounded UP to a power of two, codes = e4m3 nearest even."""
    y = x.movedim(dim, -1)
    n = y.shape[-1]
    b = F.pad(y, (0, -n % 32)).unflatten(-1, (-1, 32))
    s = e8m0_ceil(b.abs().amax(-1, keepdim=True).clamp_min(1e-30) * 0.002232142857)
    q = (b * (1 / s)).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s
    q = q.flatten(-2)[..., :n].movedim(-1, dim)
    add_stats(stats, x, q)
    return q


def fp4x2_fake_quant(x: torch.Tensor, stats: dict | None = None) -> torch.Tensor:
    """Two-term FP4: a1 = NVFP4(x), a2 = NVFP4(x - a1), each with its own dynamic per-token global scale."""
    a1 = act_quant(x, "dynamic", None)
    q = a1 + act_quant(x - a1, "dynamic", None)
    add_stats(stats, x, q)
    return q


def fp4x2_shared_fake_quant(x: torch.Tensor, stats: dict | None = None) -> torch.Tensor:
    """Two-term FP4 with one per-token global scale, the arithmetic of `moe_pack_fp4` / `fp4_term`
    (src/qwen4/moe_kernels.rs): g = amax_row / 2688 (1 if the row is 0), v = x * (1 / g); per 16: S = e4m3(amax / 6) with
    no floor, code = e2m1(clamp(v * (1 / S), +-6)), 0 if S = 0; the second term does the same to v - code * S."""
    g = x.abs().amax(-1, keepdim=True) / 2688.0
    g = torch.where(g == 0, 1.0, g)
    v = (x * (1 / g)).unflatten(-1, (-1, 16))

    def term(v):
        s = e4m3_rne((v.abs().amax(-1, keepdim=True) * 0.16666667).clamp_max(448.0))
        return e2m1_rne(v * torch.where(s > 0, 1 / s, 0.0)) * s

    a1 = term(v)
    q = (a1 + term(v - a1)).flatten(-2) * g
    add_stats(stats, x, q)
    return q


def hadamard(n: int, device=DEV) -> torch.Tensor:
    h = torch.ones(1, 1, device=device)
    while h.shape[0] < n:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
    return h


def p_fake_quant(p: torch.Tensor, m: torch.Tensor, tile_max: torch.Tensor, mode: str) -> torch.Tensor:
    """Attention weights p [.., key tiles, 64] (relative to the running maximum m) through e4m3. `const`: scale 2^-8, as
    `nemo_fmha_fp8`. `block`: a power-of-two scale per (row, 32 keys) from their maximum. `tile`: one per (row, 64 keys),
    2^(ceil(log2 of the tile's largest p) - 8), from the score maximum the kernel has anyway."""
    if mode == "const":
        return (p * 256).to(torch.float8_e4m3fn).float() / 256
    if mode == "block":
        return mx8_fake_quant(p)
    s = torch.exp2(torch.ceil((tile_max - m) * 1.4426950408889634).clamp_min(-110.0))  # log2(e)
    return (p / s * 256).to(torch.float8_e4m3fn).float() / 256 * s


def mx8_attention(q, k, v, mask, scale: float, rot: bool, stats: dict | None = None, quant: bool = True, tile: int = 64,
                  p_mode: str = "const", norm_q: bool = False):
    """MXFP8 attention as `nemo_fmha_fp8`, causal. q [Hq, Q, D] (before the 3.87), k, v [Hkv, T, D] with row = absolute
    position, mask [Q, T]. K and Q scales per (token, 32 channels), V per (32 tokens, channel), P = e4m3(p * 256) / 256 with
    p relative to the running maximum over key tiles of 64 (online softmax), the row sum from the f32 p, or from the rounded
    p with `norm_q`. `p_mode`: see `p_fake_quant`."""
    st = (lambda n: stats.setdefault(n, {})) if stats is not None else (lambda n: None)
    mx = mx8_fake_quant if quant else (lambda x, dim=-1, stats=None: x)
    if rot:
        h = hadamard(q.shape[-1], q.device)
        q, k, scale = q @ h, k @ h, scale / q.shape[-1]
    q, k, v = mx(q, stats=st("attn_q")), mx(k, stats=st("attn_k")), mx(v, 1, st("attn_v"))
    pad, g = -k.shape[1] % tile, q.shape[0] // k.shape[0]
    out, hs = [], 4 if k.shape[1] <= 16384 else 1
    for a in range(0, q.shape[0], hs):  # hs query heads at a time, all of one KV head
        s = (q[a:a + hs] @ k[a // g].T * scale).masked_fill_(~mask, -1e30)
        s = F.pad(s, (0, pad), value=-1e30).unflatten(-1, (-1, tile))
        tm = s.amax(-1, keepdim=True)
        m = tm.cummax(2).values
        p = s.sub_(m).exp_()
        alpha = (m - m[:, :, -1:]).exp()
        pq = p_fake_quant(p, m, tm, p_mode) if quant else p
        if stats is not None:  # probability mass, and the part of it whose e4m3 code is 0 (p < 2^-18 of the running max)
            d, f = st("attn_p"), p * alpha
            add_stats(d, f, pq * alpha)
            d["mass"] = d.get("mass", 0.0) + f.shape[0] * f.shape[1]
            w = torch.where(pq == 0, f, 0.0).flatten(-2).sum(-1) / f.flatten(-2).sum(-1)
            d["lost"], d["lost_max"] = d.get("lost", 0.0) + float(w.sum()), max(d.get("lost_max", 0.0), float(w.max()))
            del f, w
        l = ((pq if norm_q else p).sum(-1, keepdim=True) * alpha).sum(2)
        out.append(((pq * alpha).flatten(-2)[..., :k.shape[1]] @ v[a // g]) / l)
    return torch.cat(out)


def install_mx8_attention():
    """Registers `glimmer_mx8`: MXFP8 attention where `module.mx8_rot` is set (False / True), else upstream's sdpa."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    def attn(module, q, k, v, mask, **kw):
        rot = getattr(module, "mx8_rot", None)
        if rot is None:
            return sdpa_attention_forward(module, q, k, v, mask, **kw)
        f, st = module.qk_scale_factor, module.mx8_stats
        out = mx8_attention(q[0] / f, k[0], v[0], mask[0, 0], module.scaling * f, rot, st,
                            **getattr(module, "mx8_p", {})).transpose(0, 1)[None]
        if st is not None:
            add_stats(st.setdefault("attn_out", {}), sdpa_attention_forward(module, q, k, v, mask, **kw)[0], out)
        return out, None

    ALL_ATTENTION_FUNCTIONS["glimmer_mx8"] = attn


def act_quant(x: torch.Tensor, mode: str, input_scale: float | None, stats=None) -> torch.Tensor:
    if mode == "a16":
        return x
    if mode == "static":
        return nvfp4_fake_quant(x, input_scale, stats=stats)
    if mode == "dynamic":
        return nvfp4_fake_quant(x, x.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 2688.0, stats=stats)
    raise ValueError(mode)


# ---- model -------------------------------------------------------------------------------------------------------


def text_config(path: Path = NVFP4_DIR, attn: str = "sdpa"):
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig

    d = json.loads((Path(path) / "config.json").read_text())["text_config"]
    d.pop("model_type", None)
    cfg = MuseGlimmerTextConfig(**d)
    cfg._attn_implementation = attn
    return cfg


def make_mask(q_pos: torch.Tensor, kv_pos: torch.Tensor, window: int | None) -> torch.Tensor:
    """Boolean [1, 1, Q, KV], True = visible. Local layers see q - kv < window."""
    d = q_pos[:, None] - kv_pos[None, :]
    m = d >= 0
    if window is not None:
        m &= d < window
    return m[None, None]


class LayerCache:
    """Passed as `cache` to one decoder layer. `kv` in {"full", "nvfp4", "nvfp4_own"}: "nvfp4" lets the current chunk
    see its own quantized K/V (independent of chunking); "nvfp4_own" keeps the current chunk unquantized."""

    def __init__(self, kv: str = "full", keep: bool = True):
        self.kv, self.keep, self.k, self.v, self.last = kv, keep, None, None, None

    def update(self, k, v, layer_idx, kwargs=None, **_):
        self.last = (k, v)
        sk, sv = (k, v) if self.kv == "full" else (nvfp4_fake_quant(k, 1.0), nvfp4_fake_quant(v, 1.0))
        uk, uv = (k, v) if self.kv == "nvfp4_own" else (sk, sv)
        out = (uk, uv) if self.k is None else (torch.cat((self.k, uk), 2), torch.cat((self.v, uv), 2))
        if self.keep:
            self.k = sk if self.k is None else torch.cat((self.k, sk), 2)
            self.v = sv if self.v is None else torch.cat((self.v, sv), 2)
        return out

    @property
    def length(self) -> int:
        return 0 if self.k is None else self.k.shape[2]


class F16Casts:
    """Rounds to f16 where the engine stores f16: the input of every projection (which includes the gated attention output
    and silu(gate) * up), Q at unit RMS (before the 3.87), and the K/V cache. The residual stream, projection outputs,
    norms and softmax stay f32, as in the engine; the engine also rounds the softmax weights to f16, which is NOT modelled.
    `seed` > 0 first jitters each value by up to half an f16 ulp (relative 2^-11), for independent roundings."""

    def __init__(self, seed: int = 0):
        self.g = torch.Generator(DEV).manual_seed(seed) if seed else None

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.g is not None:
            x = x * (1 + (torch.rand(x.shape, generator=self.g, device=x.device) * 2 - 1) * 2.0 ** -11)
        return x.half().float()

    def install(self, mod) -> list:
        memo = {}

        def shared(m, a):  # q, k, v, gate (and mlp gate, up) read the same rounded tensor
            if memo.get("x") is not a[0]:
                memo.update(x=a[0], y=self(a[0]))
            return (memo["y"],)

        return [mod.get_submodule(n).register_forward_pre_hook(shared) for n in LINEARS]


class F16Cache(LayerCache):
    def __init__(self, cast: F16Casts):
        super().__init__()
        self.cast = cast

    def update(self, k, v, layer_idx, kwargs=None, **_):
        return super().update(self.cast(k), self.cast(v), layer_idx)


LINEARS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj", "self_attn.o_proj",
           "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
NORMS = ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"]


class TextOracle:
    """Upstream decoder layers over a checkpoint. `resident=True` keeps the packed weights on the GPU (NVFP4:
    ~15 GiB); otherwise each layer is read from disk when it is needed."""

    def __init__(self, path: Path = NVFP4_DIR, resident: bool = True, round_f16: bool = True, attn: str = "sdpa"):
        from transformers.models.muse_glimmer import modeling_muse_glimmer as mg

        self.mg, self.ck = mg, Ckpt(path)
        self.cfg = text_config(path, attn)
        self.round_f16, self.resident = round_f16, resident
        self.layers: dict[int, dict] = {}
        self.act_mode = "a16"
        self.act_stats: dict | None = None
        with torch.device("meta"):
            self.shell = [mg.MuseGlimmerTextDecoderLayer(self.cfg, i) for i in range(self.cfg.num_hidden_layers)]
        self.rotary = mg.MuseGlimmerTextRotaryEmbedding(self.cfg).to(DEV)
        self.embed = PackedLinear(self.ck, TEXT + "embed_tokens", "cpu", round_f16)
        self.norm = mg.MuseGlimmerRMSNorm(self.cfg.hidden_size, eps=self.cfg.rms_norm_eps).to(DEV)
        self.norm.weight.data = self.ck.get(TEXT + "norm.weight", DEV).float()
        self.embed_norm = mg.MuseGlimmerRMSNorm(eps=self.cfg.rms_norm_eps, with_scale=False)
        self._head = None
        if resident:
            for i in range(self.cfg.num_hidden_layers):
                self.layers[i] = self._read(i)

    @property
    def head(self) -> PackedLinear:
        if self._head is None:
            self._head = PackedLinear(self.ck, "lm_head", DEV, self.round_f16)
        return self._head

    def _read(self, i: int) -> dict:
        p = f"{TEXT}layers.{i}."
        out = {n: PackedLinear(self.ck, p + n, DEV, self.round_f16) for n in LINEARS}
        out |= {n: self.ck.get(p + n + ".weight", DEV).float() for n in NORMS}
        return out

    def layer(self, i: int):
        """The upstream layer with its f32 weights on the GPU. Call `release(i)` when done."""
        src = self.layers.get(i) or self._read(i)
        sd = {n + ".weight": (src[n].dense() if n in LINEARS else src[n]) for n in LINEARS + NORMS}
        mod = self.shell[i]
        mod.load_state_dict(sd, strict=True, assign=True)
        mod.eval()
        mod._packed = {n: src[n] for n in LINEARS}
        mod._input_scales = {n: src[n].input_scale for n in LINEARS if n.startswith("mlp")}
        return mod

    def release(self, i: int) -> None:
        self.shell[i].to("meta")
        self.shell[i]._packed = None

    def run_layer(self, mod, i: int, h, pos, cache: LayerCache, act_mode: str = "a16", stats: dict | None = None):
        """h [T, H] at absolute positions pos [T]. Returns the new h."""
        local = self.cfg.layer_types[i] == "sliding_attention"
        kv_pos = torch.arange(cache.length + h.shape[0], device=h.device)
        mask = make_mask(pos, kv_pos, self.cfg.sliding_window if local else None)
        pe = self.rotary(h, pos[None]) if self.cfg.layer_rope_theta[i] else None
        hooks = []
        if act_mode != "a16":
            # gate_proj and up_proj share the input and input_scale, so quantize once
            memo = {}

            def pre(name):
                def f(m, args):
                    x = args[0]
                    if name == "mlp.up_proj" and memo.get("x") is x:
                        return (memo["q"],)
                    st = stats.setdefault(name, {}) if stats is not None else None
                    q = act_quant(x, act_mode, mod._input_scales[name], st)
                    if name == "mlp.gate_proj":
                        memo.update(x=x, q=q)
                    return (q,)
                return f

            for n in ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                hooks.append(mod.get_submodule(n).register_forward_pre_hook(pre(n)))
        try:
            return mod(h[None], position_embeddings=pe, attention_mask=mask, cache=cache)[0]
        finally:
            for x in hooks:
                x.remove()

    def embed_ids(self, ids: torch.Tensor, normed: bool = True) -> torch.Tensor:
        ids = ids.cpu().long()
        u, inv = torch.unique(ids, return_inverse=True)
        e = self.embed.dense(u)[inv].to(DEV)
        return self.embed_norm(e) if normed else e

    def final(self, h: torch.Tensor) -> torch.Tensor:
        return self.norm(h)

    def raw_logits(self, hn: torch.Tensor, block: int = 25256) -> torch.Tensor:
        v = self.cfg.vocab_size
        return torch.cat([hn @ self.head.dense(slice(a, min(a + block, v))).T for a in range(0, v, block)], -1)

    @staticmethod
    def softcap(x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x * OUT_MULT / SOFTCAP) * SOFTCAP

    def logits(self, hn: torch.Tensor) -> torch.Tensor:
        return self.softcap(self.raw_logits(hn))

    def forward(self, h, pos, caches: list[LayerCache], act_mode="a16", on_layer=None):
        for i in range(self.cfg.num_hidden_layers):
            mod = self.layer(i)
            h = self.run_layer(mod, i, h, pos, caches[i], act_mode)
            if on_layer:
                on_layer(i, h)
            self.release(i)
        return h

    def generate(self, ids: list[int], n: int, act_mode="a16", kv="full", embeds=None, stop=(200001, 200008)):
        """Greedy continuation; returns (tokens, top-2 logit gaps)."""
        caches = [LayerCache(kv if t == "full_attention" else "full") for t in self.cfg.layer_types]
        h = self.embed_ids(torch.tensor(ids)) if embeds is None else embeds
        pos = torch.arange(len(ids), device=DEV)
        out, gaps = [], []
        for _ in range(n):
            h = self.forward(h, pos, caches, act_mode)
            t = self.logits(self.final(h[-1:]))[0].topk(2)
            out.append(int(t.indices[0]))
            gaps.append(float(t.values[0] - t.values[1]))
            if out[-1] in stop:
                break
            pos = pos[-1:] + 1
            h = self.embed_ids(torch.tensor(out[-1:]))
        return out, gaps


def tokenizer(path: Path = NVFP4_DIR):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path)
