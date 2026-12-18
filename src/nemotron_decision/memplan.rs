//! Activation memory plan of the layer-major prefill engine (PLAN §1.3;
//! owner: engine agent P1 B).
//!
//! One read is processed layer by layer over the whole sequence, so only one
//! layer's Q/K/V exists at a time. Buffers (T = read length, T_pad =
//! T.next_multiple_of(64), C_q / C_m = QKV / MLP chunk rows, all in the
//! engine-owned [`Arena`], grown lazily up to `--max-seq` and reused across
//! reads):
//!
//! | buffer | shape | lifetime |
//! |---|---|---|
//! | `resid` | f32 `[T, H]` | whole read (embedding → last layer → readout rows) |
//! | `q` | f16 `[T_pad, Hq, 128]` | per layer: written by `qkv_rope_pack`, read by fmha |
//! | `k`, `v` | f16 `[Hkv, T, 128]` (contiguous for the current T) | as `q` |
//! | `att` | f16 `[T_pad, Hq·128]` | per layer: fmha output → O GEMM input |
//! | `xn` | f16 `[max(C_q, C_m), H]` | per chunk: RMSNorm output (attention and MLP phases) |
//! | `f32s` | f32 `max(C_q·QKV, C_m·2I)` | per chunk: QKV GEMM out (→ rope pack), alias: gate|up GEMM out (→ SiLU-mul) |
//! | `h` | f16 `[C_m, I]` (none in native mode with the fused SwiGLU quantizer) | per chunk: SiLU-mul output → down GEMM |
//! | `xq` (emulated) | f16 `max(3·C_q·H, C_q·Hq·128, 2·C_m·H, C_m·I)` | per chunk: fake-quantized projection inputs (QKV groups, O chunk, gate/up groups, down) |
//! | `xq` (native) | bytes `max(C_q·H, C_q·Hq·128, C_m·H, C_m·I) + 256` | per chunk: one packed activation (FP8 codes, or NVFP4 codes + 256-aligned scales) |
//! | `kv8` (`--attn fp8`) | bytes: e4m3 Q `[T, Hq, 128]`, K, V `[Hkv, T, 128]` + e8m0 scales (Q/K per 32 dims, V per 32 tokens) | per layer: quant → FP8 fmha |
//! | `ids` | u32 `[T]` | embedding gather |
//! | `d_t` | i32 `[1]` | the read length on the device (row bound of the fixed-capacity launches) |
//! | rope tables | f32 `cos`/`sin` `[max_seq, 64]`, `qs` `[max_seq]` | persistent (built once for `max_seq`) |
//!
//! The O and down projections accumulate into `resid` (cuBLAS `beta = 1`),
//! so they need no output buffer. All work runs on one stream: the aliases
//! (`f32s`, `xq`, `xn`) are reused only after the stream has consumed the
//! previous use (stream order), never across streams.

use super::config::ArithMode;
use super::fmha_fp8::AttnPrecision;
use anyhow::{Result, anyhow};
use cutile::core::f16;
use cutile::cuda_core::Stream;
use cutile::tensor::Tensor;
use std::sync::Arc;

pub const GIB: f64 = (1u64 << 30) as f64;
pub const MIB: f64 = (1u64 << 20) as f64;

/// Model dimensions the engine runs (head dim is fixed at 128).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    pub hidden: usize,
    pub nq: usize,
    pub nkv: usize,
    pub inter: usize,
    pub layers: usize,
    pub vocab: usize,
}

impl Dims {
    /// Nemotron-3.5-Decision-8B.
    pub const NEMOTRON: Dims = Dims { hidden: 4096, nq: 32, nkv: 8, inter: 14336, layers: 34, vocab: 131072 };

    pub fn qkv_rows(&self) -> usize {
        (self.nq + 2 * self.nkv) * 128
    }

    pub fn q_width(&self) -> usize {
        self.nq * 128
    }
}

/// Chunking of the per-chunk scratch.
#[derive(Clone, Copy, Debug)]
pub struct Chunks {
    /// Rows per QKV (and O-input quantization) chunk.
    pub qkv: usize,
    /// Rows per MLP chunk.
    pub mlp: usize,
}

impl Default for Chunks {
    fn default() -> Self {
        Self { qkv: 8192, mlp: 4096 }
    }
}

impl Chunks {
    /// Defaults overridden by `GROUT_NEMO_CHUNK_QKV` / `GROUT_NEMO_CHUNK_MLP`.
    pub fn from_env() -> Self {
        let d = Self::default();
        let get = |k: &str, v: usize| std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(v);
        Self { qkv: get("GROUT_NEMO_CHUNK_QKV", d.qkv), mlp: get("GROUT_NEMO_CHUNK_MLP", d.mlp) }
    }

    /// Effective chunk rows for a read of `t` tokens (never above `t`).
    pub fn for_len(&self, t: usize) -> Chunks {
        Chunks { qkv: self.qkv.min(t).max(1), mlp: self.mlp.min(t).max(1) }
    }
}

/// One row of the peak-live table.
#[derive(Clone, Debug)]
pub struct PlanRow {
    pub name: &'static str,
    pub bytes: usize,
    pub lifetime: &'static str,
}

/// Element counts of the T-scaled and chunk-scaled buffers for capacity `t`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sizes {
    pub resid: usize,
    pub q: usize,
    pub kv: usize,
    pub att: usize,
    pub ids: usize,
    pub xn: usize,
    pub f32s: usize,
    pub h: usize,
    pub xq: usize,
    /// Bytes of the FP8 attention Q/K/V (codes + scales, `fmha_fp8::qkv8_bytes`);
    /// 0 with f16 attention.
    pub kv8: usize,
}

impl Sizes {
    /// Buffers for `mode`; `fused_swiglu` = native mode quantizes the SwiGLU
    /// output straight from the gate|up GEMM output (no `h`).
    pub fn new(d: &Dims, t: usize, c: Chunks, mode: ArithMode, fused_swiglu: bool) -> Self {
        let tp = t.next_multiple_of(64);
        let c = c.for_len(t);
        let cmax = c.qkv.max(c.mlp);
        // Largest projection input of one chunk, in elements.
        let max_in = (c.qkv * d.hidden).max(c.qkv * d.q_width()).max(c.mlp * d.hidden).max(c.mlp * d.inter);
        Self {
            resid: t * d.hidden,
            q: tp * d.q_width(),
            kv: d.nkv * t * 128,
            att: tp * d.q_width(),
            ids: t,
            xn: cmax * d.hidden.max(d.q_width()),
            f32s: (c.qkv * d.qkv_rows()).max(c.mlp * 2 * d.inter),
            h: if mode == ArithMode::Native && fused_swiglu { 0 } else { c.mlp * d.inter },
            xq: match mode {
                ArithMode::DequantF16 => 0,
                // Up to three input-scale groups of the QKV input (one f16
                // copy each), two for gate|up.
                ArithMode::Emulated => (3 * c.qkv * d.hidden).max(2 * c.mlp * d.hidden).max(max_in),
                // One packed activation at a time, <= 1 byte per element
                // (FP8), plus the 256-byte alignment of the NVFP4 scales;
                // counted in f16 elements.
                ArithMode::Native => (max_in + 256).div_ceil(2),
            },
            kv8: 0,
        }
    }

    /// The same sizes with the FP8 attention K/V buffers for `attn`.
    pub fn with_attn(mut self, d: &Dims, t: usize, attn: AttnPrecision) -> Self {
        self.kv8 = if attn.may_use_fp8(t) { super::fmha_fp8::qkv8_bytes(t, d.nq, d.nkv).iter().sum() } else { 0 };
        self
    }

    pub fn bytes(&self) -> usize {
        4 * (self.resid + self.f32s + self.ids) + 2 * (self.q + 2 * self.kv + self.att + self.xn + self.h + self.xq) + self.kv8
    }
}

/// Bytes of the rope tables for `max_seq` positions.
pub fn table_bytes(max_seq: usize) -> usize {
    4 * (2 * max_seq * 64 + max_seq)
}

/// The peak-live activation table for a read of `t` tokens.
pub fn plan(d: &Dims, t: usize, c: Chunks, mode: ArithMode, fused_swiglu: bool, max_seq: usize, attn: AttnPrecision) -> Vec<PlanRow> {
    let s = Sizes::new(d, t, c, mode, fused_swiglu).with_attn(d, t, attn);
    vec![
        PlanRow { name: "f32 residual [T, H]", bytes: 4 * s.resid, lifetime: "whole read" },
        PlanRow { name: "f16 Q [T_pad, Hq, 128]", bytes: 2 * s.q, lifetime: "per layer (pack -> fmha)" },
        PlanRow { name: "f16 K + V [Hkv, T, 128] x2", bytes: 4 * s.kv, lifetime: "per layer (pack -> fmha)" },
        PlanRow { name: "f16 attention out [T_pad, Hq*128]", bytes: 2 * s.att, lifetime: "per layer (fmha -> O GEMM)" },
        PlanRow { name: "FP8 Q + K + V codes / scales (--attn fp8)", bytes: s.kv8, lifetime: "per layer (quant -> fmha)" },
        PlanRow { name: "f16 norm chunk [C, H]", bytes: 2 * s.xn, lifetime: "per chunk" },
        PlanRow { name: "f32 QKV chunk / gate|up chunk (alias)", bytes: 4 * s.f32s, lifetime: "per chunk" },
        PlanRow { name: "f16 SiLU-mul chunk [C_m, I]", bytes: 2 * s.h, lifetime: "per chunk" },
        PlanRow {
            name: if mode == ArithMode::Native { "packed activation (native)" } else { "f16 fake-quant inputs (emulated)" },
            bytes: 2 * s.xq,
            lifetime: "per chunk",
        },
        PlanRow { name: "ids u32 [T]", bytes: 4 * s.ids, lifetime: "embedding" },
        PlanRow { name: "rope cos/sin/q-scale tables", bytes: table_bytes(max_seq), lifetime: "persistent" },
        PlanRow { name: "O / down output", bytes: 0, lifetime: "accumulated into the residual (beta = 1)" },
    ]
}

/// Renders [`plan`] as a markdown table (bytes and GiB).
pub fn plan_table(d: &Dims, t: usize, c: Chunks, mode: ArithMode, fused_swiglu: bool, max_seq: usize, attn: AttnPrecision) -> String {
    let rows = plan(d, t, c, mode, fused_swiglu, max_seq, attn);
    let mut s = format!(
        "| buffer at {t} tokens (C_q {}, C_m {}, {mode:?}{}) | bytes | GiB | lifetime |\n|---|---|---|---|\n",
        c.for_len(t).qkv,
        c.for_len(t).mlp,
        if mode == ArithMode::Native && fused_swiglu { ", fused SwiGLU" } else { "" }
    );
    let mut total = 0;
    for r in &rows {
        total += r.bytes;
        s += &format!("| {} | {} | {:.3} | {} |\n", r.name, r.bytes, r.bytes as f64 / GIB, r.lifetime);
    }
    s += &format!("| **total activations** | {total} | {:.3} | |\n", total as f64 / GIB);
    s
}

/// Device free bytes (`cuMemGetInfo`; needs a current context).
pub fn device_free() -> Option<u64> {
    let (mut free, mut total) = (0usize, 0usize);
    // SAFETY: plain driver query.
    let rc = unsafe { cutile::cuda_core::sys::cuMemGetInfo_v2(&mut free, &mut total) };
    (rc as u32 == 0).then_some(free as u64)
}

/// Whether `GROUT_MEMLOG=1`.
pub fn memlog_enabled() -> bool {
    std::env::var("GROUT_MEMLOG").is_ok_and(|v| v == "1")
}

/// Prints `stage` with device free/used memory when `GROUT_MEMLOG=1`.
/// Returns the device free bytes.
pub fn memlog(stage: &str) -> Option<u64> {
    let free = device_free();
    if memlog_enabled()
        && let Some(f) = free
    {
        let (mut fr, mut tot) = (0usize, 0usize);
        // SAFETY: plain driver query.
        unsafe { cutile::cuda_core::sys::cuMemGetInfo_v2(&mut fr, &mut tot) };
        eprintln!("memlog(nemo): {stage:<28} free {:9.0} MiB  used {:9.0} MiB", f as f64 / MIB, (tot - fr) as f64 / MIB);
    }
    free
}

type D<T> = Arc<Tensor<T>>;

/// Whether `GROUT_NEMO_ARENA_POISON=1`: fill new arenas with 0xFF bytes
/// (NaN in every f16 / f32 buffer) to check that no kernel reads arena
/// memory it has not written (outputs must stay bit-identical).
pub fn poison_enabled() -> bool {
    std::env::var("GROUT_NEMO_ARENA_POISON").is_ok_and(|v| v == "1")
}

/// An uninitialized device buffer of `n` elements (`[n.max(1)]`). Every
/// arena buffer is written before it is read (the engine zeroes the Q
/// padding rows itself), so there is no memset.
fn alloc<T: cutile::DType>(stream: &Arc<Stream>, n: usize, poison: bool) -> Result<D<T>> {
    let n = n.max(1);
    let bytes = n * size_of::<T>();
    let ptr = unsafe { cutile::cuda_core::malloc_async(bytes, stream) }
        .map_err(|e| anyhow!("nemo arena: device alloc of {bytes} bytes failed: {e:?}"))?;
    if poison {
        unsafe { cutile::cuda_core::memset_d8_async(ptr, 0xff, bytes, stream) }.map_err(|e| anyhow!("nemo arena: poison memset: {e:?}"))?;
    }
    Ok(Arc::new(unsafe { Tensor::from_raw_parts(ptr, bytes, stream.clone(), vec![n as i32], vec![1]) }))
}

/// The engine-owned activation arena (see the module doc). Holds capacity
/// for `cap` tokens; [`Arena::ensure`] grows it (all T-scaled buffers are
/// reallocated together, the old ones freed first).
pub struct Arena {
    pub cap: usize,
    pub sizes: Sizes,
    pub resid: D<f32>,
    pub q: D<f16>,
    pub k: D<f16>,
    pub v: D<f16>,
    pub att: D<f16>,
    pub ids: D<u32>,
    pub xn: D<f16>,
    pub f32s: D<f32>,
    pub h: D<f16>,
    pub xq: D<f16>,
    /// FP8 attention K/V bytes (`[1]` with f16 attention).
    pub kv8: D<u8>,
    /// The device read length `[1]` i32 (PLAN_ZERO_WARMUP_GRAPHS §2.1): the
    /// row bound of the fixed-capacity launches, written before each forward.
    pub d_t: D<i32>,
}

impl Arena {
    pub fn new(stream: &Arc<Stream>, d: &Dims, cap: usize, c: Chunks, mode: ArithMode, fused_swiglu: bool, attn: AttnPrecision) -> Result<Self> {
        let s = Sizes::new(d, cap, c, mode, fused_swiglu).with_attn(d, cap, attn);
        let p = poison_enabled();
        let a = Self {
            cap,
            sizes: s,
            resid: alloc(stream, s.resid, p)?,
            q: alloc(stream, s.q, p)?,
            k: alloc(stream, s.kv, p)?,
            v: alloc(stream, s.kv, p)?,
            att: alloc(stream, s.att, p)?,
            ids: alloc(stream, s.ids, p)?,
            xn: alloc(stream, s.xn, p)?,
            f32s: alloc(stream, s.f32s, p)?,
            h: alloc(stream, s.h, p)?,
            xq: alloc(stream, s.xq, p)?,
            kv8: alloc(stream, s.kv8, p)?,
            d_t: alloc(stream, 1, false)?,
        };
        stream.synchronize().map_err(|e| anyhow!("nemo arena: sync: {e:?}"))?;
        Ok(a)
    }

    pub fn bytes(&self) -> usize {
        self.sizes.bytes()
    }
}
