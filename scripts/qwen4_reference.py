# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch",
#   "transformers==5.26.0",
#   "safetensors",
#   "numpy",
#   "tokenizers",
# ]
# ///
"""Per-layer streaming fp32 CPU reference for grout's Qwen4-35B-A3B port.

A full transformers load needs ~230 GB (fp32) or 114 GB (bf16) of host RAM; this host has 31 GB. This script
runs transformers' own `qwen4_moe` modules (transformers 5.26.0, the first release with `models/qwen4_moe`) but
builds ONE decoder layer at a time from safetensors slices (meta init + `load_state_dict(assign=True)`), drives
the whole sequence through it (layer-major: all T tokens through layer 0, then layer 1, ...), and frees it:
    embed -> X = repeat(e, 4) -> 40 x DecoderLayer -> final hyper-connection mixer -> lm_head (row chunks)
Peak RAM is ~one layer of fp32 weights + activations + the fp32 lm_head (2 GB); run it under
`systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0`.

Only three things are swapped out of the stock modules:
- routed experts (`Qwen4MoeTextExperts`): replaced by `StreamExperts`, which reads each hit expert from the
  checkpoint mmap (BF16 3D tensors, or RadixArk per-expert NVFP4 dequantized e2m1 x e4m3 x weight_scale_2) and runs
  exactly the stock expert loop (ascending expert id, fused gate|up matmul, index_add);
- the n-gram table (`ngram_embedding`, 160M x 128): replaced by `MmapNgramTable`, which gathers the 16 rows per
  token from the 128 safetensors shards (row r = shard r // 1250028, local row r % 1250028; RadixArk FP8 rows are
  dequantized as fp8 * weight_scale). The 41 GB / 20.5 GB table is never materialized;
- QSA attention for long prompts (`--qsa-impl auto`: T > 4096) uses `qsa_chunked`, a query-chunked copy of
  `Qwen4MoeTextAttention.forward` + indexer + `select_compression_indices` (the stock eager path materializes
  [16, T, T]). `--selftest-qsa` checks it against the stock forward.

`--validate-hf N` retires PLAN risk #1: it builds the whole `Qwen4MoeForCausalLM` on the meta device with
per-layer lazy weights (pre/post forward hooks), runs a stock no-cache forward and stock `model.generate` (greedy,
DynamicCache: recurrent GDN, conv/PLE/indexer caches) and compares with this script's layer-major driver.

Weights (`--weights`):
  bf16      Qwen/Qwen4-35B-A3B (../hf_models/qwen4_35b_a3b_bf16): true BF16 reference (quality, G5).
  radixark  RadixArk/Qwen4-35B-A3B-NVFP4 (../hf_models/qwen4_35b_a3b_nvfp4): NVFP4 experts + FP8 table, everything
            else the original BF16. With `--emulate q8,f16` this is the "emulated" correctness reference (G2-G4).
`--emulate` rounds weights the way grout stores them (applied at load, fp32 math afterwards):
  q8[:parts]  Q8_0 (blocks of 32 along K, f16 scale, round-half-away like Rust's f32::round; bit-exact with
              `inkling::weights::quantize_q8_0`) for parts gdn (in_proj_qkv/z/b/a, out_proj), qsa (q/k/v/o_proj),
              hc (mixer down/up/inject incl. final mixer), shared (shared expert gate/up/down), head (lm_head).
              `q8` alone = all parts; e.g. `--emulate q8:gdn,qsa,f16`.
  f16         f16 rounding of router, shared_expert_gate, indexer index_qk_proj, PLE key/value proj, embed_tokens.
  Norms, convs, A_log, dt_bias stay exact (grout keeps them f32). Activations are never rounded (fp32 throughout).

Op dumps (`--dump-ops DIR`): one safetensors file per dumped layer plus `index.json`, all little-endian:
  DIR/meta.safetensors   input_ids [T] i64, logits_last [V] f32 (lm_head row of position T-1),
                         final.m [T,2048] f32 (final mixer output = lm_head input)
  DIR/L{l}.safetensors   for l in --layers (default 0,1,2,3,4,7,38,39):
    X_in      [T,8192] f32  residual entering layer l (before PLE at l=1); stream s = cols [s*2048,(s+1)*2048)
    attn.m    [T,2048] f32  attn hyper-connection mixer output = GDN/QSA block input (grout feeds it as f16)
    attn.inj  [T,4]    f32  2*sigmoid(W_inject(xn)/4), per-stream injection weight
    attn.y    [T,2048] f32  GDN (after out_proj) or QSA (after o_proj) block output
    attn.y_m16[T,2048] f32  same block applied to f16-rounded attn.m (G2 input without the f16 confounder)
    mlp.m / mlp.inj / mlp.y / mlp.y_m16   same for the MoE block (mlp.y = routed + sigmoid-gated shared)
    X_out     [T,8192] f32  residual leaving layer l = X_mid + mlp.inj (x) mlp.y, X_mid = X_attn_in + attn.inj (x) attn.y
    QSA layers only: sel [T,512] i32: top-k group ids chosen for each query, ascending, -1 padded. Group g = tokens
      4g..4g+3. The <=3-token tail of the query's own incomplete group is always attended and is NOT in sel.
    l == 1 only: ple.rows [T,16] i64 global table rows (heads 0-7 bigram, 8-15 trigram, row incl. head offset);
      ple.emb [T,2048] f32 gathered rows (dequantized fp8*scale for radixark) = concat of 16 x 128;
      ple.out [T,8192] f32 PLE output; X after PLE (attn mixer input) = X_in + ple.out.
  `index.json` lists every tensor (file, shape, dtype) and the run's settings.
Layerwise dumps (`--dump-x FILE`): X.{l} [P,8192] f32 = X_out of layer l (l=0..39) at `positions` [P] i64
  (64 evenly spaced positions in [0, T-64) plus the last 64), `final.m` [P,2048], `input_ids` [T].

Usage:
    systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 -- uv run scripts/qwen4_reference.py \
        --weights radixark --emulate q8,f16 --text-file ../hf_models/corpora/wikitext2_test.txt --tokens 1536 \
        --dump-ops ../hf_models/qwen4_ref/ops_wt_1536
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import resource
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn

from transformers.masking_utils import build_selection_mask, create_compression_mask
from transformers.models.qwen4_moe import modeling_qwen4_moe as m
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

HF = Path(__file__).resolve().parent.parent.parent / "hf_models"
DEFAULT_DIRS = {"bf16": HF / "qwen4_35b_a3b_bf16", "radixark": HF / "qwen4_35b_a3b_nvfp4"}
PREFIX = "model.language_model."
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
DUMP_LAYERS = (0, 1, 2, 3, 4, 7, 38, 39)
EOS = 248044


# ----------------------------------------------------------------------------------------------- checkpoint


class Checkpoint:
    """Index of every tensor in a sharded safetensors checkpoint, read through np.memmap (no full loads)."""

    NP = {"BF16": np.int16, "F16": np.float16, "F32": np.float32, "I64": np.int64, "U8": np.uint8, "F8_E4M3": np.uint8}
    TORCH_VIEW = {"BF16": torch.bfloat16, "F8_E4M3": torch.float8_e4m3fn}

    def __init__(self, model_dir: Path):
        self.dir = Path(model_dir)
        weight_map = json.load(open(self.dir / "model.safetensors.index.json"))["weight_map"]
        self.meta: dict[str, tuple[str, str, list[int], int, int]] = {}
        for fname in sorted(set(weight_map.values())):
            path = self.dir / fname
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(n))
            base = 8 + n
            for name, info in header.items():
                if name == "__metadata__":
                    continue
                s, e = info["data_offsets"]
                self.meta[name] = (str(path), info["dtype"], info["shape"], base + s, e - s)
        self._maps: dict[str, np.memmap] = {}

    def __contains__(self, name: str) -> bool:
        return name in self.meta

    def _array(self, name: str) -> np.ndarray:
        path, dt, shape, off, nbytes = self.meta[name]
        mm = self._maps.get(path)
        if mm is None:
            mm = self._maps[path] = np.memmap(path, dtype=np.uint8, mode="r")
        return mm[off : off + nbytes].view(self.NP[dt]).reshape(shape)

    def _to_torch(self, arr: np.ndarray, dt: str) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(arr).copy() if not arr.flags.writeable else arr)
        return t.view(self.TORCH_VIEW[dt]) if dt in self.TORCH_VIEW else t

    def raw(self, name: str, index=None) -> torch.Tensor:
        """The stored tensor (or `index` of it, e.g. one expert or a row list), in its stored dtype."""
        arr = self._array(name)
        if index is not None:
            arr = arr[index]
        return self._to_torch(arr, self.meta[name][1])

    def f32(self, name: str, index=None) -> torch.Tensor:
        return self.raw(name, index).float()

    def f32_rows(self, name: str, fn=None, rows_per_chunk: int = 8192) -> torch.Tensor:
        """Whole tensor as f32, converted (and passed through the row-local `fn`, e.g. emulation) in row chunks,
        so a 248320 x 2048 head never needs more than one f32 copy."""
        arr = self._array(name)
        if arr.ndim < 2 or arr.shape[0] <= rows_per_chunk:
            t = self.f32(name)
            return fn(t) if fn else t
        out = torch.empty(list(arr.shape), dtype=torch.float32)
        for s in range(0, arr.shape[0], rows_per_chunk):
            t = self._to_torch(arr[s : s + rows_per_chunk], self.meta[name][1]).float()
            out[s : s + t.shape[0]] = fn(t) if fn else t
        return out

    def shape(self, name: str) -> list[int]:
        return self.meta[name][2]

    def dtype(self, name: str) -> str:
        return self.meta[name][1]


# ------------------------------------------------------------------------------------------------ emulation


def round_half_away(v: torch.Tensor) -> torch.Tensor:
    """Rust's f32::round (ties away from zero); torch.round is ties-to-even."""
    r = torch.round(v)
    a = v.abs()
    tie = (a - a.floor()) == 0.5
    return torch.where(tie, torch.sign(v) * (a.floor() + 1.0), r)


def q8_0(w: torch.Tensor) -> torch.Tensor:
    """grout's Q8_0 (`inkling::weights::quantize_q8_0`): blocks of 32 along the last (K) axis, f16 scale
    d = f16(amax/127), q = clamp(round(x * (1/d)), -127, 127); returns q * d in f32."""
    b = w.float().reshape(*w.shape[:-1], -1, 32)
    d = (b.abs().amax(-1, keepdim=True) / 127.0).half().float()
    inv = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))
    q = round_half_away(b * inv).clamp(-127, 127)
    return (q * d).reshape(w.shape)


Q8_PARTS = {
    "gdn": re.compile(r"linear_attn\.(in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)\.weight$"),
    "qsa": re.compile(r"self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight$"),
    "hc": re.compile(r"(hyper_connection|hyper_connection_mixer)\.(input_mix_weight_down|input_mix_weight_up|block_inject_weight)\.weight$"),
    "shared": re.compile(r"mlp\.shared_expert\.(gate_proj|up_proj|down_proj)\.weight$"),
    "head": re.compile(r"^lm_head\.weight$"),
}
F16_NAMES = re.compile(
    r"(mlp\.gate\.weight|mlp\.shared_expert_gate\.weight|indexer\.index_qk_proj\.weight|ple\.key_proj\.weight"
    r"|ple\.value_proj\.weight|embed_tokens\.weight)$"
)


class Emulation:
    def __init__(self, spec: str):
        self.q8: set[str] = set()
        self.f16 = False
        group = None
        for tok in [t.strip() for t in spec.split(",") if t.strip()]:
            if tok == "f16":
                self.f16, group = True, None
            elif tok == "q8":
                self.q8, group = set(Q8_PARTS), "q8"
            elif tok.startswith("q8:"):
                self.q8, group = {tok[3:]}, "q8"
            elif group == "q8" and tok in Q8_PARTS:
                self.q8.add(tok)
            else:
                raise SystemExit(f"--emulate: unknown token {tok!r} (q8[:{','.join(Q8_PARTS)}], f16)")
        if self.q8 - set(Q8_PARTS):
            raise SystemExit(f"--emulate: unknown q8 part {self.q8 - set(Q8_PARTS)}")

    def __str__(self) -> str:
        parts = []
        if self.q8:
            parts.append("q8:" + ",".join(sorted(self.q8)))
        if self.f16:
            parts.append("f16")
        return ",".join(parts) or "none"

    def apply(self, name: str, w: torch.Tensor) -> torch.Tensor:
        """`name` is the full checkpoint name; `w` is f32."""
        for part in self.q8:
            if Q8_PARTS[part].search(name):
                return q8_0(w)
        if self.f16 and F16_NAMES.search(name):
            return w.half().float()
        return w


# ---------------------------------------------------------------------------------------- streamed modules


def nvfp4_dequant(w: torch.Tensor, s: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """ModelOpt NVFP4: two E2M1 codes per byte (low nibble = even column), e4m3 scale per 16, f32 global."""
    codes = w.long()
    vals = torch.stack((E2M1[codes & 0xF], E2M1[codes >> 4]), dim=-1).reshape(w.shape[0], -1)
    vals = vals.reshape(w.shape[0], -1, 16) * s.float()[..., None] * s2.float()
    return vals.reshape(w.shape[0], -1)


class ExpertSource:
    def __init__(self, ckpt: Checkpoint, layer: int):
        self.ckpt, self.p = ckpt, f"{PREFIX}layers.{layer}.mlp.experts."
        self.bf16 = (self.p + "gate_up_proj") in ckpt

    def get(self, e: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(gate_up [1024, 2048] rows 0..511 gate / 512..1023 up, down [2048, 512]) in f32."""
        if self.bf16:
            return self.ckpt.f32(self.p + "gate_up_proj", e), self.ckpt.f32(self.p + "down_proj", e)
        out = []
        for proj in ("gate_proj", "up_proj", "down_proj"):
            q = f"{self.p}{e}.{proj}."
            out.append(nvfp4_dequant(self.ckpt.raw(q + "weight"), self.ckpt.raw(q + "weight_scale"), self.ckpt.raw(q + "weight_scale_2")))
        return torch.cat(out[:2], dim=0), out[2]


class StreamExperts(nn.Module):
    """Drop-in for Qwen4MoeTextExperts: identical loop, weights read per hit expert."""

    def __init__(self, src: ExpertSource, num_experts: int):
        super().__init__()
        self.src, self.num_experts = src, num_experts

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            e = int(expert_idx[0])
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            gate_up, down = self.src.get(e)
            gate, up = F.linear(hidden_states[token_idx], gate_up).chunk(2, dim=-1)
            h = F.linear(F.silu(gate) * up, down) * top_k_weights[token_idx, top_k_pos, None]
            final.index_add_(0, token_idx, h.to(final.dtype))
        return final


class MmapNgramTable(nn.Module):
    """Drop-in for the 160M x 128 `ngram_embedding` nn.Embedding: gathers rows from the shards' mmap."""

    def __init__(self, ckpt: Checkpoint, emulate_f16: bool = False):
        super().__init__()
        p = f"{PREFIX}layers.1.ple.ple_embedding.ngram_embedding."
        self.ckpt = ckpt
        self.shards = [f"{p}shard_{i}.weight" for i in range(10_000) if f"{p}shard_{i}.weight" in ckpt]
        self.rows_per_shard = ckpt.shape(self.shards[0])[0]
        assert all(ckpt.shape(s)[0] == self.rows_per_shard for s in self.shards)
        self.scale = ckpt.f32(p + "weight_scale").reshape(()) if (p + "weight_scale") in ckpt else None
        self.weight = torch.zeros(1)  # device probe for the stock forward
        self.last_rows: torch.Tensor | None = None
        self.last_emb: torch.Tensor | None = None

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).long()
        out = torch.empty(flat.numel(), 128)
        shard, local = flat // self.rows_per_shard, flat % self.rows_per_shard
        for s in torch.unique(shard).tolist():
            sel = (shard == s).nonzero().squeeze(1)
            rows = self.ckpt.f32(self.shards[s], local[sel].numpy())
            out[sel] = rows * self.scale if self.scale is not None else rows
        out = out.reshape(*ids.shape, 128)
        self.last_rows, self.last_emb = ids.detach().clone(), out
        return out


# -------------------------------------------------------------------------------------------- model pieces


def load_config(model_dir: Path) -> Qwen4MoeTextConfig:
    cfg = json.load(open(Path(model_dir) / "config.json"))
    text = dict(cfg.get("text_config", cfg))
    text.pop("quantization_config", None)
    config = Qwen4MoeTextConfig(**text)
    config._attn_implementation = "eager"
    return config


def load_module(module: nn.Module, ckpt: Checkpoint, prefix: str, emu: Emulation, skip=()) -> None:
    """Materialize `module`'s parameters and buffers from `ckpt` (`prefix` + local name) as f32."""
    sd = {}
    for name, t in list(module.state_dict(keep_vars=True).items()):
        if any(name.startswith(s) for s in skip):
            continue
        full = prefix + name
        if full not in ckpt:
            if isinstance(t, torch.Tensor) and t.device.type != "meta":
                continue  # computed buffer
            raise KeyError(f"{full} missing from checkpoint")
        if ckpt.dtype(full) == "I64":
            sd[name] = ckpt.raw(full).clone()
        else:
            sd[name] = ckpt.f32_rows(full, lambda w, full=full: emu.apply(full, w))
        if list(sd[name].shape) != list(t.shape):
            raise ValueError(f"{full}: checkpoint {list(sd[name].shape)} vs module {list(t.shape)}")
    module.load_state_dict(sd, strict=False, assign=True)


def build_layer(config, ckpt: Checkpoint, l: int, emu: Emulation, ngram: MmapNgramTable | None) -> nn.Module:
    with torch.device("meta"):
        layer = m.Qwen4MoeTextDecoderLayer(config, l)
    layer.mlp.experts = StreamExperts(ExpertSource(ckpt, l), config.num_experts)
    skip = ["mlp.experts."]
    if layer.ple is not None:
        layer.ple.ple_embedding.ngram_embedding = ngram
        skip.append("ple.ple_embedding.ngram_embedding.")
    load_module(layer, ckpt, f"{PREFIX}layers.{l}.", emu, skip)
    if layer.ple is not None:  # the checkpoint's hashing constants must match the class' own derivation
        pe = layer.ple.ple_embedding
        ref = m._build_layer_multipliers(pe.unigram_vocab_size, pe.ngram_size, pe.ple_layer_index, pe.seed)
        assert torch.equal(pe.layer_multipliers, ref), (pe.layer_multipliers, ref)
        assert pe.ngram_heads_vocab_sizes.tolist() == pe.head_vocab_sizes
        assert pe.ngram_heads_offsets.tolist() == pe.head_offsets
    for mod in layer.modules():  # anything left on meta is a loading bug
        for n, p in list(mod.named_parameters(recurse=False)) + list(mod.named_buffers(recurse=False)):
            assert p.device.type != "meta", f"layer {l}: {n} not loaded"
    return layer.eval()


def rope(config, T: int, pos0: int = 0):
    rot = m.Qwen4MoeTextRotaryEmbedding(config)
    pos = torch.arange(pos0, pos0 + T).view(1, 1, T).expand(3, 1, T)
    return rot(torch.zeros(1, dtype=torch.float32), pos)


# ----------------------------------------------------------------------------------------- chunked QSA


def sel_from_indices(topk_indices: torch.Tensor, budget: int = 2048, group: int = 4) -> torch.Tensor:
    """Stock indexer output [B,T,budget+3] KV indices -> [T, budget/group] selected group ids, ascending, -1 pad."""
    g = topk_indices[0, :, 0:budget:group].long()
    g = torch.where(g >= 0, g // group, torch.full_like(g, 1 << 40))
    g = g.sort(dim=-1).values
    return torch.where(g == (1 << 40), -1, g).int()


def qsa_chunked(attn, hidden_states, position_embeddings, qchunk: int = 256):
    """Query-chunked `Qwen4MoeTextAttention.forward` (no cache, one sequence, positions 0..T-1).
    Same arithmetic as the stock eager path; returns (output [B,T,2048], sel [T,512])."""
    B, T, _ = hidden_states.shape
    hd = attn.head_dim
    cos, sin = position_embeddings
    q, gate = torch.chunk(attn.q_proj(hidden_states).view(B, T, -1, hd * 2), 2, dim=-1)
    gate = gate.reshape(B, T, -1)
    q = attn.q_norm(q.reshape(B, T, -1, hd)).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(hidden_states).view(B, T, -1, hd)).transpose(1, 2)
    v = attn.v_proj(hidden_states).view(B, T, -1, hd).transpose(1, 2)
    q, k = m.apply_rotary_pos_emb(q, k, cos, sin)

    ix = attn.indexer
    gs, budget = ix.compress_ratio, ix.token_budget
    qk = ix.index_qk_proj(hidden_states)
    iq, ik = torch.split(qk, [ix.index_n_heads * ix.index_head_dim, ix.index_kv_heads * ix.index_head_dim], dim=-1)
    iq = ix.q_layernorm(iq.reshape(B, T, -1, ix.index_head_dim))
    iq = m.apply_rotary_pos_emb(iq, cos=cos, sin=sin, unsqueeze_dim=2)
    ik = ik.reshape(B, T, -1, ix.index_head_dim).squeeze(2)
    n_cand = (T + gs - 1) // gs  # the stock path scores ceil(T/4) groups (the incomplete one is masked)
    G = T // gs
    pk = ix.k_layernorm(ik[:, : G * gs].reshape(B, G, gs, -1).float().mean(dim=2).to(ik.dtype))
    pk = m.apply_rotary_pos_emb(pk.unsqueeze(2), cos=cos[:, 0 : G * gs : gs], sin=sin[:, 0 : G * gs : gs], unsqueeze_dim=2).squeeze(2)
    kT = pk.transpose(-1, -2).float().unsqueeze(1)  # [B,1,128,G]

    kr, vr = m.repeat_kv(k, attn.num_key_value_groups), m.repeat_kv(v, attn.num_key_value_groups)
    out = torch.empty(B, T, q.shape[1], hd, dtype=q.dtype)
    sel = torch.full((T, budget // gs), -1, dtype=torch.int32)
    offsets = torch.arange(gs)
    for t0 in range(0, T, qchunk):
        t1 = min(T, t0 + qchunk)
        s = torch.matmul(iq[:, t0:t1].float(), kT).relu().sum(dim=-2) / math.sqrt(ix.index_head_dim)  # [B,n,G]
        if n_cand > G:
            s = F.pad(s, (0, n_cand - G), value=float("-inf"))
        counts = torch.arange(t0 + 1, t1 + 1)[None, :, None]  # count_t = t + 1
        complete = counts // gs
        s = s.masked_fill(torch.arange(n_cand) >= complete, float("-inf"))
        groups = m.select_topk_indices(s, budget // gs)  # [B,n,k], -1 = unavailable
        tok = (groups[..., None] * gs + offsets).flatten(-2).clamp_min(-1)
        tail = complete * gs + offsets[:-1]
        idx = torch.cat((tok, tail.masked_fill(tail >= counts, -1)), dim=-1)
        g = groups[0].long()
        g = torch.where(g >= 0, g, torch.full_like(g, 1 << 40)).sort(dim=-1).values
        sel[t0:t1, : g.shape[-1]] = torch.where(g == (1 << 40), -1, g).int()
        mask = build_selection_mask(idx, T).unsqueeze(1)  # [B,1,n,T]
        add = torch.where(mask, 0.0, torch.finfo(q.dtype).min)
        w = torch.matmul(q[:, :, t0:t1], kr.transpose(2, 3)) * attn.scaling + add
        w = F.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
        out[:, t0:t1] = torch.matmul(w, vr).transpose(1, 2)
    o = out.reshape(B, T, -1) * torch.sigmoid(gate)
    return attn.o_proj(o), sel


# ---------------------------------------------------------------------------------------------- the driver


class Reference:
    """Layer-major streaming forward over one sequence (positions 0..T-1, no cache)."""

    def __init__(self, weights: str, model_dir: Path | None, emulate: str, threads: int, qsa_impl: str = "auto",
                 log=print):
        torch.set_num_threads(threads)
        self.dir = Path(model_dir or DEFAULT_DIRS[weights])
        self.weights = weights
        self.ckpt = Checkpoint(self.dir)
        self.config = load_config(self.dir)
        self.emu = Emulation(emulate)
        self.qsa_impl = qsa_impl
        self.log = log
        self.ngram = MmapNgramTable(self.ckpt)
        if weights == "radixark" and self.ngram.scale is None:
            raise SystemExit("radixark checkpoint without ngram weight_scale")
        if weights == "bf16" and (f"{PREFIX}layers.0.mlp.experts.gate_up_proj" not in self.ckpt):
            raise SystemExit(f"{self.dir} does not look like the BF16 checkpoint")
        self._head = None
        self._mixer = None

    # globals
    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        name = PREFIX + "embed_tokens.weight"
        return self.emu.apply(name, self.ckpt.f32(name, ids.numpy()))

    def head(self) -> torch.Tensor:
        if self._head is None:
            self._head = self.ckpt.f32_rows("lm_head.weight", lambda w: self.emu.apply("lm_head.weight", w))
        return self._head

    def mixer(self) -> nn.Module:
        if self._mixer is None:
            with torch.device("meta"):
                mod = m.Qwen4MoeTextGatedResidual(self.config, use_combine=False)
            load_module(mod, self.ckpt, PREFIX + "hyper_connection_mixer.", self.emu)
            self._mixer = mod.eval()
        return self._mixer

    def free_globals(self):
        self._head = None

    @torch.no_grad()
    def forward(self, ids: list[int], on_layer=None, dump_layers=(), m16: bool = True, on_dump=None):
        """Returns (final_m [T,2048], captures {layer: {name: tensor}}). `on_layer(l, X_out)` sees each layer's
        output residual [T,8192]; with `on_dump(l, cap)` the captures are handed over (and not kept) per layer."""
        T = len(ids)
        ids_t = torch.tensor(ids, dtype=torch.long)
        pe = rope(self.config, T)
        cmask = create_compression_mask(self.config, torch.zeros(1, T, 1), None, None)
        use_chunked = self.qsa_impl == "chunked" or (self.qsa_impl == "auto" and T > 4096)
        X = self.embed(ids_t)[None].repeat(1, 1, self.config.hc_count)
        caps: dict[int, dict[str, torch.Tensor]] = {}
        self.stats: dict[int, dict[str, float]] = {}
        t_start = time.time()
        for l in range(self.config.num_hidden_layers):
            t0 = time.time()
            layer = build_layer(self.config, self.ckpt, l, self.emu, self.ngram if l == 1 else None)
            t_load = time.time() - t0
            cap = caps.setdefault(l, {}) if l in dump_layers else None
            X = self._layer(layer, l, X, ids_t, pe, cmask, use_chunked, cap, m16)
            if on_layer is not None:
                on_layer(l, X[0])
            if cap is not None and on_dump is not None:
                on_dump(l, caps.pop(l))
            del layer
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
            self.log(f"  layer {l:2d} ({'qsa' if l % 4 == 3 else 'gdn'}) load {t_load:.1f}s total {time.time() - t0:.1f}s "
                     f"[{time.time() - t_start:.0f}s, peak rss {rss:.1f} GiB]", flush=True)
        final_m = self.mixer()(X)[0]
        return final_m, caps

    def _layer(self, layer, l, X, ids, pe, cmask, use_chunked, cap, m16):
        st = self.stats.setdefault(l, {}) if hasattr(self, "stats") else {}
        hooks = []
        if layer.layer_type != "linear_attention":  # f16 range of the K/V cache: K after k_norm (pre-rope), V
            amax = lambda key: (lambda _m, _i, o: st.__setitem__(key, max(st.get(key, 0.0), o.abs().max().item())))
            hooks = [layer.self_attn.k_norm.register_forward_hook(amax("k_absmax")),
                     layer.self_attn.v_proj.register_forward_hook(amax("v_absmax"))]
        if cap is not None:
            cap["X_in"] = X[0].clone()
        if layer.ple is not None:
            ple_out = layer.ple(X, ids[None], None)
            if cap is not None:
                cap["ple.out"] = ple_out[0].clone()
                cap["ple.rows"] = self.ngram.last_rows[0].clone()
                cap["ple.emb"] = self.ngram.last_emb[0].reshape(X.shape[1], -1).clone()
            X = X + ple_out
        # attention half
        mixed, hyper, inj = layer.attn_hyper_connection(X)
        y, sel = self._block(layer, mixed, pe, cmask, use_chunked)
        if cap is not None:
            cap.update({"attn.m": mixed[0].clone(), "attn.inj": inj[0].clone(), "attn.y": y[0].clone()})
            if sel is not None:
                cap["sel"] = sel
            if m16:
                cap["attn.y_m16"] = self._block(layer, mixed.half().float(), pe, cmask, use_chunked)[0][0].clone()
        for h in hooks:
            h.remove()
        st.update({"attn_m_absmax": mixed.abs().max().item(), "attn_y_absmax": y.abs().max().item()})
        X = hyper + (y.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
        # MoE half
        mixed, hyper, inj = layer.mlp_hyper_connection(X)
        y = layer.mlp(mixed)
        st.update({"mlp_m_absmax": mixed.abs().max().item(), "mlp_y_absmax": y.abs().max().item()})
        if cap is not None:
            cap.update({"mlp.m": mixed[0].clone(), "mlp.inj": inj[0].clone(), "mlp.y": y[0].clone()})
            if m16:
                cap["mlp.y_m16"] = layer.mlp(mixed.half().float())[0].clone()
        X = hyper + (y.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
        if cap is not None:
            cap["X_out"] = X[0].clone()
        st["X_absmax"] = X.abs().max().item()
        return X

    def _block(self, layer, mixed, pe, cmask, use_chunked):
        if layer.layer_type == "linear_attention":
            return layer.linear_attn(mixed, cache=None, attention_mask=None), None
        if use_chunked:
            return qsa_chunked(layer.self_attn, mixed, pe)
        got = {}
        h = layer.self_attn.indexer.register_forward_hook(lambda _m, _i, out: got.__setitem__("idx", out))
        y, _ = layer.self_attn(mixed, pe, attention_mask=cmask, cache=None)
        h.remove()
        return y, sel_from_indices(got["idx"], layer.self_attn.indexer.token_budget, layer.self_attn.indexer.compress_ratio)

    @torch.no_grad()
    def logits(self, final_m: torch.Tensor, rows=None, chunk: int = 256):
        """Yields (start, logits [n, V] f32) over `rows` (default all) in chunks."""
        W = self.head()
        rows = torch.arange(final_m.shape[0]) if rows is None else torch.as_tensor(rows)
        for s in range(0, rows.numel(), chunk):
            r = rows[s : s + chunk]
            yield s, F.linear(final_m[r], W)


# ------------------------------------------------------------------------------------ HF whole-model check


class LazyHF:
    """Stock `Qwen4MoeForCausalLM` on the meta device; each decoder layer's weights are loaded by a forward
    pre-hook and dropped by a forward hook, experts and the n-gram table stream from the mmap."""

    def __init__(self, ref: Reference):
        self.ref = ref
        cfg = ref.config
        with torch.device("meta"):
            model = m.Qwen4MoeForCausalLM(cfg)
        model.model.rotary_emb = m.Qwen4MoeTextRotaryEmbedding(cfg)
        load_module(model.model.embed_tokens, ref.ckpt, PREFIX + "embed_tokens.", ref.emu)
        model.lm_head.weight = nn.Parameter(ref.head(), requires_grad=False)
        model.model.hyper_connection_mixer = ref.mixer()
        for l, layer in enumerate(model.model.layers):
            layer.mlp.experts = StreamExperts(ExpertSource(ref.ckpt, l), cfg.num_experts)
            if layer.ple is not None:
                layer.ple.ple_embedding.ngram_embedding = ref.ngram
            layer.register_forward_pre_hook(self._load)
            layer.register_forward_hook(self._drop)
            layer._ref_idx = l
        self.model = model.eval()

    def _load(self, layer, _args):
        l = layer._ref_idx
        skip = ["mlp.experts."] + (["ple.ple_embedding.ngram_embedding."] if layer.ple is not None else [])
        load_module(layer, self.ref.ckpt, f"{PREFIX}layers.{l}.", self.ref.emu, skip)

    @staticmethod
    def _drop(layer, _args, _out):
        for mod in layer.modules():
            if isinstance(mod, (StreamExperts, MmapNgramTable)):
                continue
            for n, p in list(mod.named_parameters(recurse=False)):
                setattr(mod, n, nn.Parameter(torch.empty_like(p, device="meta"), requires_grad=False))


@torch.no_grad()
def validate_hf(ref: Reference, ids: list[int], steps: int, log=print) -> dict:
    """Stock whole-model forward + generate vs the layer-major driver. Returns a summary dict."""
    hf = LazyHF(ref)
    inp = torch.tensor([ids])
    hf_x = {}
    hooks = [layer.register_forward_hook(lambda _m, _a, o, l=l: hf_x.__setitem__(l, o[0].clone()))
             for l, layer in enumerate(hf.model.model.layers)]
    t0 = time.time()
    full = hf.model(input_ids=inp, use_cache=False, logits_to_keep=0).logits[0].float()
    for h in hooks:
        h.remove()
    log(f"stock no-cache forward over {len(ids)} tokens: {time.time() - t0:.0f}s", flush=True)
    t0 = time.time()
    gen = hf.model.generate(
        inp, max_new_tokens=steps, do_sample=False, use_cache=True, return_dict_in_generate=True, output_logits=True,
        pad_token_id=EOS, eos_token_id=None, top_k=None, top_p=None, temperature=None,
    )
    new = gen.sequences[0, len(ids):].tolist()
    step_logits = torch.stack([x[0].float() for x in gen.logits])  # [steps, V]: logits that produced new[i]
    log(f"stock generate {steps} steps: {time.time() - t0:.0f}s; tokens {new}", flush=True)
    del hf

    # same shape as the stock no-cache forward: expected bitwise identical
    layer_diff = {}
    final_p, _ = ref.forward(ids, on_layer=lambda l, X: layer_diff.__setitem__(l, (X - hf_x[l]).abs().max().item()))
    drv_prompt = torch.cat([lg for _, lg in ref.logits(final_p)])
    del final_p
    # teacher-forced over prompt + generated: differs from generate's T=1 steps only by fp32 shape noise
    seq = ids + new[:-1]
    final_m, _ = ref.forward(seq)
    rows = list(range(len(ids) - 1, len(seq)))
    drv = torch.cat([lg for _, lg in ref.logits(final_m, rows)])  # [steps, V]

    def cmp(a, b):
        d = (a - b).abs().max().item()
        rel = ((a - b).norm(dim=-1) / b.norm(dim=-1)).max().item()
        kl = (F.log_softmax(b, -1).exp() * (F.log_softmax(b, -1) - F.log_softmax(a, -1))).sum(-1)
        return {"max_abs": d, "max_rel_l2": rel, "mean_kl": kl.mean().item(), "max_kl": kl.max().item(),
                "argmax_agree": (a.argmax(-1) == b.argmax(-1)).float().mean().item()}

    res = {
        "prompt_tokens": len(ids), "steps": steps, "hf_tokens": new,
        "hf_text": tokenizer_for(ref.dir).decode(new, skip_special_tokens=False),
        "driver_greedy_from_teacher_forced": drv.argmax(-1).tolist(),
        "prefill_layers_max_abs_diff(driver vs stock no-cache)": max(layer_diff.values()),
        "prefill_all_positions(driver vs stock no-cache)": cmp(drv_prompt, full),
        "generate_steps(driver teacher-forced vs stock generate)": cmp(drv, step_logits),
    }
    log(json.dumps(res, indent=1))
    return res


@torch.no_grad()
def selftest_qsa(ref: Reference, ids: list[int], layer_idx: int = 3, log=print):
    """Run layers 0..layer_idx-1 with the driver, then compare `qsa_chunked` vs the stock forward on layer_idx."""
    holder = {}
    T = len(ids)
    pe = rope(ref.config, T)
    cmask = create_compression_mask(ref.config, torch.zeros(1, T, 1), None, None)
    ids_t = torch.tensor(ids)
    X = ref.embed(ids_t)[None].repeat(1, 1, ref.config.hc_count)
    for l in range(layer_idx + 1):
        layer = build_layer(ref.config, ref.ckpt, l, ref.emu, ref.ngram if l == 1 else None)
        if l < layer_idx:
            X = ref._layer(layer, l, X, ids_t, pe, cmask, False, None, False)
            continue
        mixed = layer.attn_hyper_connection(X)[0]
        y_hf, sel_hf = ref._block(layer, mixed, pe, cmask, False)
        y_ch, sel_ch = qsa_chunked(layer.self_attn, mixed, pe, qchunk=192)
        d = ((y_hf - y_ch).norm() / y_hf.norm()).item()
        agree = (sel_hf == sel_ch).all(dim=-1).float().mean().item()
        holder = {"layer": layer_idx, "T": T, "rel_l2_y": d, "max_abs_y": (y_hf - y_ch).abs().max().item(), "sel_rows_identical": agree}
    log(f"selftest-qsa: {holder}")
    return holder


# ------------------------------------------------------------------------------------------------ prompts


def tokenizer_for(model_dir: Path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(Path(model_dir) / "tokenizer-compat" / "tokenizer.json"))


def get_ids(args, model_dir: Path) -> list[int]:
    if args.ids_file:
        return [int(x) for x in json.load(open(args.ids_file))]
    tok = tokenizer_for(model_dir)
    if args.prompt is not None:
        return tok.encode(args.prompt, add_special_tokens=False).ids
    text = open(args.text_file, encoding="utf-8").read()
    ids = tok.encode(text, add_special_tokens=False).ids[args.offset : args.offset + args.tokens]
    if len(ids) < args.tokens:
        print(f"warning: corpus has only {len(ids)} tokens after the offset")
    return ids


def sample_positions(T: int, n: int = 64, last: int = 64) -> list[int]:
    head = np.linspace(0, max(T - last - 1, 0), n).round().astype(int).tolist() if T > last else []
    return sorted(set(head) | set(range(max(T - last, 0), T)))


# --------------------------------------------------------------------------------------------------- main


def write_layer(out_dir: Path, index: dict, l: int, cap: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.contiguous() for k, v in cap.items()}
    save_file(tensors, str(out_dir / f"L{l}.safetensors"))
    index.setdefault("files", {})[f"L{l}.safetensors"] = {
        k: {"shape": list(v.shape), "dtype": str(v.dtype).removeprefix("torch.")} for k, v in tensors.items()}


def write_ops(out_dir: Path, ids, final_m, logits_last, index, settings):
    out_dir.mkdir(parents=True, exist_ok=True)
    index["settings"] = settings
    meta = {"input_ids": torch.tensor(ids, dtype=torch.int64), "final.m": final_m.contiguous(), "logits_last": logits_last.contiguous()}
    save_file(meta, str(out_dir / "meta.safetensors"))
    index["files"]["meta.safetensors"] = {k: {"shape": list(v.shape), "dtype": str(v.dtype).removeprefix("torch.")} for k, v in meta.items()}
    json.dump(index, open(out_dir / "index.json", "w"), indent=1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--weights", choices=["bf16", "radixark"], default="radixark")
    p.add_argument("--model", type=Path, help="checkpoint dir (default by --weights)")
    p.add_argument("--emulate", default="", help="grout weight formats: q8[:gdn,qsa,hc,shared,head],f16")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--prompt")
    src.add_argument("--text-file")
    src.add_argument("--ids-file", help="JSON list of token ids")
    p.add_argument("--tokens", type=int, default=1536)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--insert-eos-at", type=int, help="replace the id at this position by <|endoftext|> (PLE boundary)")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--qsa-impl", choices=["auto", "hf", "chunked"], default="auto")
    p.add_argument("--dump-ops", type=Path)
    p.add_argument("--layers", default=",".join(map(str, DUMP_LAYERS)))
    p.add_argument("--no-m16", action="store_true", help="skip the *.y_m16 re-runs")
    p.add_argument("--dump-x", type=Path, help="layerwise X.{l} at sampled positions")
    p.add_argument("--validate-hf", type=int, metavar="STEPS", help="stock whole-model forward + generate check")
    p.add_argument("--selftest-qsa", action="store_true")
    p.add_argument("--save-ids", type=Path)
    args = p.parse_args()

    ref = Reference(args.weights, args.model, args.emulate, args.threads, args.qsa_impl)
    ids = get_ids(args, ref.dir)
    if args.insert_eos_at is not None:
        ids[args.insert_eos_at] = EOS
    print(f"{len(ids)} tokens, weights {args.weights} ({ref.dir}), emulate {ref.emu}, threads {args.threads}", flush=True)
    if args.save_ids:
        json.dump(ids, open(args.save_ids, "w"))

    if args.selftest_qsa:
        selftest_qsa(ref, ids)
    if args.validate_hf:
        validate_hf(ref, ids, args.validate_hf)
    if not (args.dump_ops or args.dump_x):
        return

    layers = [int(x) for x in args.layers.split(",") if x] if args.dump_ops else []
    positions = sample_positions(len(ids))
    xs = {}

    def on_layer(l, X):
        if args.dump_x:
            xs[f"X.{l}"] = X[positions].clone()

    t0 = time.time()
    index: dict = {}
    on_dump = (lambda l, cap: write_layer(args.dump_ops, index, l, cap)) if args.dump_ops else None
    final_m, _ = ref.forward(ids, on_layer=on_layer, dump_layers=layers, m16=not args.no_m16, on_dump=on_dump)
    logits_last = next(ref.logits(final_m, [len(ids) - 1]))[1][0]
    print(f"forward {time.time() - t0:.0f}s; last-position top-5 {logits_last.topk(5).indices.tolist()}")
    settings = {
        "weights": args.weights, "model_dir": str(ref.dir), "emulate": str(ref.emu), "T": len(ids),
        "transformers": __import__("transformers").__version__, "torch": torch.__version__,
        "source": args.text_file or args.ids_file or "prompt", "offset": args.offset, "insert_eos_at": args.insert_eos_at,
        "qsa_impl": "chunked" if (args.qsa_impl == "chunked" or (args.qsa_impl == "auto" and len(ids) > 4096)) else "hf",
    }
    settings["range_stats"] = ref.stats
    if args.dump_ops:
        write_ops(args.dump_ops, ids, final_m, logits_last, index, settings)
        print(f"wrote {args.dump_ops}")
    if args.dump_x:
        xs.update({"positions": torch.tensor(positions, dtype=torch.int64), "final.m": final_m[positions].contiguous(),
                   "input_ids": torch.tensor(ids, dtype=torch.int64)})
        args.dump_x.parent.mkdir(parents=True, exist_ok=True)
        save_file(xs, str(args.dump_x), metadata={k: str(v) for k, v in settings.items()})
        print(f"wrote {args.dump_x}")


if __name__ == "__main__":
    main()
