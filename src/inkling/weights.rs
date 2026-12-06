//! Inkling-2-Mini checkpoint loading.
//!
//! Tensor names are the original checkpoint's (`model.llm.*`); the mapping to
//! transformers' module names is in `conversion_mapping.py`
//! (`inkling2_loop_text`). bf16 weights are converted to f16 for cuBLAS,
//! fp32-kept parameters (attention-residual queries, router bias, message
//! gate up-projections, convolutions) are uploaded as f32, and the routed
//! experts stay packed: NVFP4 (E2M1 + e4m3 scale per 16 + per-expert fp32
//! factor) or MXFP8 (e4m3 + e8m0 scale per 32).
//!
//! The large dense projections (q/k/v/o and the unembedding) are stored as
//! Q8_0 only (int8 + f16 scale per 32 inputs, rounded from the bf16
//! checkpoint values): decode's memory-bound GEMVs read half the bytes, and
//! prefill dequantizes each matrix to f16 for cuBLAS.
//!
//! Loading streams the large tensors through pinned buffers (`upload`) and
//! converts the bf16 ones on the device, bit-identical to the host path
//! (`quantize_q8_0`, `to_f16_vec`), which `GROUT_LOAD_LEGACY=1` still runs.

use super::kernels::{load_bf16_to_f16, load_bf16_to_q8};
use super::upload::{self, Dst, Job};
use super::config::{
    CONV_K, D_REL, GATE_RANK, HEAD_DIM, HIDDEN, INTERMEDIATE, InklingConfig, KV_DIM, NUM_EXPERTS,
    NUM_HEADS, Q_DIM, REL_EXTENT,
};
use anyhow::{Context, Result, bail, ensure};
use cutile::api;
use cutile::core::{bf16, f16};
use cutile::cuda_async::device_operation::DeviceOp;
use cutile::cuda_core::bytemuck::AnyBitPattern;
use cutile::cuda_core::{Stream, f4e2m1fnx2, f8e4m3fn, f8e8m0fnu};
use cutile::tensor::{Reshape, Tensor};
use cutile::tile_kernel::TileKernel;
use memmap2::{Mmap, MmapOptions};
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Wall time (ns) `load` spends converting on the host (including first-touch
/// page faults on the mmap, unless `GROUT_LOAD_PREFAULT=1` reads it first)
/// and in H2D copies (including device allocation).
static CONVERT_NS: AtomicU64 = AtomicU64::new(0);
static H2D_NS: AtomicU64 = AtomicU64::new(0);
/// Sub-buckets of CONVERT_NS: raw byte copies (experts), dtype widening,
/// Q8_0 rounding, and concatenating fused projections.
static RAW_NS: AtomicU64 = AtomicU64::new(0);
static WIDEN_NS: AtomicU64 = AtomicU64::new(0);
static QUANT_NS: AtomicU64 = AtomicU64::new(0);
static CONCAT_NS: AtomicU64 = AtomicU64::new(0);
static RAW_BYTES: AtomicU64 = AtomicU64::new(0);
/// Streaming path: device allocations made while planning.
static ALLOC_NS: AtomicU64 = AtomicU64::new(0);

fn timed<R>(counter: &AtomicU64, f: impl FnOnce() -> R) -> R {
    let t0 = Instant::now();
    let r = f();
    counter.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    r
}

fn secs(counter: &AtomicU64) -> f64 {
    counter.load(Ordering::Relaxed) as f64 * 1e-9
}

/// Touches every page of `mmap` (in parallel) so later phases see no faults.
fn prefault(mmap: &Mmap) -> u64 {
    mmap.par_chunks(1 << 22)
        .map(|c| c.iter().step_by(4096).map(|&b| b as u64).sum::<u64>())
        .sum()
}

/// Column layout of the fused q-side projection (`[Q_SIDE_ROWS, H]`): the
/// query, relative-position states, output gate and sink logits all read the
/// same (query) input, so they share one GEMM.
pub const QS_Q: usize = 0;
pub const QS_REL: usize = Q_DIM;
pub const QS_GATE: usize = QS_REL + NUM_HEADS * D_REL;
pub const QS_SINK: usize = QS_GATE + Q_DIM;
pub const Q_SIDE_ROWS: usize = QS_SINK + NUM_HEADS;
/// Key/value projections; global layers append the dynamic conv taps
/// (`kv_heads * CONV_K` columns) after the `KV_DIM` linear outputs.
pub const KV_DYN_COLS: usize = super::config::NUM_KV_HEADS * CONV_K;
pub const KV_SIDE_ROWS_MAX: usize = KV_DIM + KV_DYN_COLS;

/// Column stride of each half of the message-gate down projection input.
pub const MESSAGE_GATE_HALF: usize = HIDDEN.next_power_of_two();

pub type DTensor<T> = Arc<Tensor<T>>;

/// Values per Q8_0 block (one f16 scale each).
pub const Q8_BLOCK: usize = 32;

/// A dense `[rows, cols]` weight in Q8_0: int8 codes with an f16 scale per
/// 32 values along a row (`w ~= q * s`, `s = amax / 127`, round to nearest).
pub struct Q8Weight {
    pub q: DTensor<i8>,
    pub s: DTensor<f16>,
    pub rows: usize,
    pub cols: usize,
}

/// Q8_0 rounding of a row-major `[rows, cols]` matrix, as ggml's reference
/// but rounding against the stored (f16) scale.
pub fn quantize_q8_0(w: &[f32], cols: usize) -> (Vec<i8>, Vec<f16>) {
    assert_eq!(cols % Q8_BLOCK, 0);
    let blocks: Vec<(f16, [i8; Q8_BLOCK])> = w
        .par_chunks_exact(Q8_BLOCK)
        .map(|b| {
            let amax = b.iter().fold(0f32, |m, x| m.max(x.abs()));
            let d16 = f16::from_f32(amax / 127.0);
            let d = d16.to_f32();
            let id = if d > 0.0 { 1.0 / d } else { 0.0 };
            let mut q = [0i8; Q8_BLOCK];
            for (o, x) in q.iter_mut().zip(b) {
                *o = (x * id).round().clamp(-127.0, 127.0) as i8;
            }
            (d16, q)
        })
        .collect();
    let mut q = Vec::with_capacity(w.len());
    let mut s = Vec::with_capacity(blocks.len());
    for (d, b) in blocks {
        s.push(d);
        q.extend_from_slice(&b);
    }
    (q, s)
}

pub struct AttnWeights {
    /// `[Q_SIDE_ROWS, H]` Q8_0: wq | wr | gate | sink.
    pub q_side: Q8Weight,
    /// `[KV_DIM (+ KV_DYN_COLS), H]` Q8_0: wk (| k weight_proj).
    pub k_side: Q8Weight,
    pub v_side: Q8Weight,
    pub kv_rows: usize,
    /// `[H, Q_DIM]` Q8_0 output projection (`wo_ud`).
    pub o_proj: Q8Weight,
    pub q_scale: DTensor<f16>,
    pub rel_scale: DTensor<f16>,
    pub rel_proj: DTensor<f16>,
    /// Lag-major conv weights `[CONV_K, KV_DIM]` f32 (lag 0 = current token).
    pub k_conv: DTensor<f32>,
    pub v_conv: DTensor<f32>,
    pub dynamic_conv: bool,
}

pub enum ExpertWeights {
    Nvfp4 {
        /// `[E * 2I, H / 2]` packed, rows interleaved (gate_i, up_i).
        w13: DTensor<f4e2m1fnx2>,
        s13: DTensor<f8e4m3fn>,
        g13: DTensor<f32>,
        /// `[E * H, I / 2]` packed.
        w2: DTensor<f4e2m1fnx2>,
        s2: DTensor<f8e4m3fn>,
        g2: DTensor<f32>,
    },
    Mxfp8 {
        w13: DTensor<f8e4m3fn>,
        s13: DTensor<f8e8m0fnu>,
        w2: DTensor<f8e4m3fn>,
        s2: DTensor<f8e8m0fnu>,
    },
}

pub struct MessageGate {
    /// `[GATE_RANK, 2 * MESSAGE_GATE_HALF]` f16, each `H`-column half zero-padded.
    pub down: DTensor<f16>,
    /// `[H, GATE_RANK]` f32.
    pub forget: DTensor<f32>,
    pub gain: DTensor<f32>,
}

pub struct LayerWeights {
    /// `[nq, H]` f32 depth-attention queries for the attention input (1 for
    /// sliding layers, 3 for global q/k/v); `None` for layer 0.
    pub attn_queries: Option<DTensor<f32>>,
    pub mlp_query: DTensor<f32>,
    /// One input norm (sliding) or q/k/v norms (global).
    pub input_norms: Vec<DTensor<f16>>,
    pub post_attn_norm: DTensor<f16>,
    pub attn: AttnWeights,
    /// Lag-major `[CONV_K, H]` f32.
    pub post_attn_conv: DTensor<f32>,
    pub post_mlp_conv: DTensor<f32>,
    pub router: DTensor<f16>,
    pub router_bias: DTensor<f32>,
    pub experts: ExpertWeights,
    /// q, k, v, mlp message gates (loop layers only).
    pub message_gates: Option<[MessageGate; 4]>,
}

pub struct ModelWeights {
    pub embed: DTensor<f16>,
    pub embed_norm: DTensor<f16>,
    pub final_norm: DTensor<f16>,
    pub final_query: DTensor<f32>,
    /// `[unpadded_vocab, H]` Q8_0.
    pub unembed: Q8Weight,
    /// Per loop layer `[4, H]` f32 message queries (q, k, v, mlp).
    pub message_queries: Vec<DTensor<f32>>,
    pub layers: Vec<LayerWeights>,
}

impl ModelWeights {
    /// Every device tensor, as (name, device address, bytes), in a fixed
    /// order (for comparing loader paths, e.g. `examples/inkling_load_check.rs`).
    pub fn tensors(&self) -> Vec<(String, u64, usize)> {
        fn t<T: cutile::DType>(v: &mut Vec<(String, u64, usize)>, name: String, x: &Tensor<T>) {
            v.push((name, dptr(x), x.num_bytes()));
        }
        fn q8(v: &mut Vec<(String, u64, usize)>, name: String, w: &Q8Weight) {
            t(v, format!("{name}.q"), &w.q);
            t(v, format!("{name}.s"), &w.s);
        }
        let mut v = Vec::new();
        t(&mut v, "embed".into(), &self.embed);
        t(&mut v, "embed_norm".into(), &self.embed_norm);
        t(&mut v, "final_norm".into(), &self.final_norm);
        t(&mut v, "final_query".into(), &self.final_query);
        q8(&mut v, "unembed".into(), &self.unembed);
        for (i, m) in self.message_queries.iter().enumerate() {
            t(&mut v, format!("message_queries.{i}"), m);
        }
        for (l, w) in self.layers.iter().enumerate() {
            let p = format!("layers.{l}");
            if let Some(a) = &w.attn_queries {
                t(&mut v, format!("{p}.attn_queries"), a);
            }
            t(&mut v, format!("{p}.mlp_query"), &w.mlp_query);
            for (i, n) in w.input_norms.iter().enumerate() {
                t(&mut v, format!("{p}.input_norms.{i}"), n);
            }
            t(&mut v, format!("{p}.post_attn_norm"), &w.post_attn_norm);
            let a = &w.attn;
            q8(&mut v, format!("{p}.q_side"), &a.q_side);
            q8(&mut v, format!("{p}.k_side"), &a.k_side);
            q8(&mut v, format!("{p}.v_side"), &a.v_side);
            q8(&mut v, format!("{p}.o_proj"), &a.o_proj);
            t(&mut v, format!("{p}.q_scale"), &a.q_scale);
            t(&mut v, format!("{p}.rel_scale"), &a.rel_scale);
            t(&mut v, format!("{p}.rel_proj"), &a.rel_proj);
            t(&mut v, format!("{p}.k_conv"), &a.k_conv);
            t(&mut v, format!("{p}.v_conv"), &a.v_conv);
            t(&mut v, format!("{p}.post_attn_conv"), &w.post_attn_conv);
            t(&mut v, format!("{p}.post_mlp_conv"), &w.post_mlp_conv);
            t(&mut v, format!("{p}.router"), &w.router);
            t(&mut v, format!("{p}.router_bias"), &w.router_bias);
            match &w.experts {
                ExpertWeights::Nvfp4 { w13, s13, g13, w2, s2, g2 } => {
                    t(&mut v, format!("{p}.w13"), w13);
                    t(&mut v, format!("{p}.s13"), s13);
                    t(&mut v, format!("{p}.g13"), g13);
                    t(&mut v, format!("{p}.w2"), w2);
                    t(&mut v, format!("{p}.s2"), s2);
                    t(&mut v, format!("{p}.g2"), g2);
                }
                ExpertWeights::Mxfp8 { w13, s13, w2, s2 } => {
                    t(&mut v, format!("{p}.w13"), w13);
                    t(&mut v, format!("{p}.s13"), s13);
                    t(&mut v, format!("{p}.w2"), w2);
                    t(&mut v, format!("{p}.s2"), s2);
                }
            }
            if let Some(gates) = &w.message_gates {
                for (i, g) in gates.iter().enumerate() {
                    t(&mut v, format!("{p}.gate{i}.down"), &g.down);
                    t(&mut v, format!("{p}.gate{i}.forget"), &g.forget);
                    t(&mut v, format!("{p}.gate{i}.gain"), &g.gain);
                }
            }
        }
        v
    }
}

struct Checkpoint<'a> {
    tensors: HashMap<String, TensorView<'a>>,
}

impl<'a> Checkpoint<'a> {
    fn get(&self, name: &str) -> Result<&TensorView<'a>> {
        self.tensors
            .get(name)
            .with_context(|| format!("tensor `{name}` not found in checkpoint"))
    }

    fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn expect_shape(&self, name: &str, shape: &[usize]) -> Result<&TensorView<'a>> {
        let view = self.get(name)?;
        ensure!(
            view.shape() == shape,
            "`{name}`: expected shape {shape:?}, got {:?}",
            view.shape()
        );
        Ok(view)
    }
}

fn to_f32_vec(view: &TensorView<'_>) -> Result<Vec<f32>> {
    timed(&CONVERT_NS, || timed(&WIDEN_NS, || to_f32_vec_inner(view)))
}

fn to_f32_vec_inner(view: &TensorView<'_>) -> Result<Vec<f32>> {
    let data = view.data();
    Ok(match view.dtype() {
        Dtype::BF16 => data
            .par_chunks_exact(2)
            .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect(),
        Dtype::F16 => data
            .par_chunks_exact(2)
            .map(|b| f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect(),
        Dtype::F32 => data
            .par_chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        other => bail!("cannot convert {other:?} to f32"),
    })
}

fn to_f16_vec(view: &TensorView<'_>) -> Result<Vec<f16>> {
    timed(&CONVERT_NS, || timed(&WIDEN_NS, || to_f16_vec_inner(view)))
}

fn to_f16_vec_inner(view: &TensorView<'_>) -> Result<Vec<f16>> {
    let data = view.data();
    Ok(match view.dtype() {
        Dtype::BF16 => data
            .par_chunks_exact(2)
            .map(|b| f16::from_f32(bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32()))
            .collect(),
        Dtype::F16 => data
            .par_chunks_exact(2)
            .map(|b| f16::from_bits(u16::from_le_bytes([b[0], b[1]])))
            .collect(),
        Dtype::F32 => data
            .par_chunks_exact(4)
            .map(|b| f16::from_f32(f32::from_le_bytes([b[0], b[1], b[2], b[3]])))
            .collect(),
        other => bail!("cannot convert {other:?} to f16"),
    })
}

/// The streaming loader's plan (see `upload`): jobs, and the checkpoint
/// mmaps (`(base address, length)`) to locate tensor bytes in the files.
struct Plan {
    jobs: Vec<Job>,
    shards: Vec<(usize, usize)>,
}

struct Uploader<'s> {
    stream: &'s Arc<Stream>,
    bytes: usize,
    /// `None`: the legacy path (host conversion, synchronous pageable H2D
    /// per tensor, `GROUT_LOAD_LEGACY=1`).
    plan: Option<Plan>,
}

fn contiguous_strides(shape: &[i32]) -> Vec<i32> {
    let mut strides = vec![1i32; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// A view of `shape` at device address `ptr` (owned elsewhere).
///
/// SAFETY: the memory must outlive every use of the view.
pub(crate) unsafe fn borrow<T: cutile::DType>(stream: &Stream, ptr: u64, shape: &[usize]) -> Tensor<T> {
    let shape: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
    let strides = contiguous_strides(&shape);
    unsafe { Tensor::borrow_raw_parts(ptr, stream.context().clone(), shape, strides) }
}

fn dptr<T: cutile::DType>(t: &Tensor<T>) -> u64 {
    t.device_pointer().cu_deviceptr()
}

impl Uploader<'_> {
    /// An uninitialized device tensor (stream-ordered, like the legacy path's).
    fn alloc<T: cutile::DType>(&mut self, shape: &[usize]) -> Result<DTensor<T>> {
        timed(&ALLOC_NS, || {
            let n: usize = shape.iter().product();
            let bytes = n * size_of::<T>();
            self.bytes += bytes;
            let ptr = unsafe { cutile::cuda_core::malloc_async(bytes, self.stream) }
                .map_err(|e| anyhow::anyhow!("device alloc of {bytes} bytes failed: {e:?}"))?;
            let shape: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
            let strides = contiguous_strides(&shape);
            Ok(Arc::new(unsafe {
                Tensor::from_raw_parts(ptr, bytes, self.stream.clone(), shape, strides)
            }))
        })
    }

    /// File index and offset of the first `len` bytes of `view`.
    fn job(&mut self, view: &TensorView<'_>, len: usize, dst: Dst) -> Result<()> {
        let plan = self.plan.as_mut().expect("streaming plan");
        let data = view.data();
        ensure!(len <= data.len(), "job past the tensor's bytes");
        let addr = data.as_ptr() as usize;
        let (file, base) = plan
            .shards
            .iter()
            .enumerate()
            .find(|(_, (b, n))| addr >= *b && addr + data.len() <= b + n)
            .map(|(i, (b, _))| (i, *b))
            .context("tensor outside every checkpoint mmap")?;
        plan.jobs.push(Job {
            file,
            off: (addr - base) as u64,
            len,
            dst,
        });
        Ok(())
    }

    /// bf16 `[rows, cols]` -> f16 converted on the device (large tensors).
    fn f16_dev(&mut self, ck: &Checkpoint, name: &str, shape: &[usize]) -> Result<DTensor<f16>> {
        let view = ck.expect_shape(name, shape)?;
        if self.plan.is_none() || view.dtype() != Dtype::BF16 {
            return self.f16(ck, name, shape);
        }
        let n: usize = shape.iter().product();
        const BK: usize = 256;
        ensure!(n % BK == 0, "`{name}`: {n} values is not a multiple of {BK}");
        let out = self.alloc::<f16>(shape)?;
        let o = out.clone();
        let stream = self.stream.clone();
        self.job(
            view,
            n * 2,
            Dst::Convert(Box::new(move |ctx, scratch| {
                const BR: usize = 16;
                let rows = n / BK;
                let x = unsafe { borrow::<bf16>(&stream, scratch, &[rows, BK]) };
                let ov = unsafe { borrow::<f16>(&stream, dptr(&o), &[rows, BK]) };
                unsafe {
                    load_bf16_to_f16(&ov, &x)
                        .generics(vec![BR.to_string(), BK.to_string()])
                        .grid((rows.div_ceil(BR) as u32, 1, 1))
                        .execute(ctx)
                }
                .map(|_| ())
                .map_err(|e| anyhow::anyhow!("load_bf16_to_f16: {e:?}"))
            })),
        )?;
        Ok(out)
    }

    /// Q8_0 `[sum rows, cols]` with the parts' first `rows` rows stacked in
    /// order (fused projections; a part may be truncated, as the unembedding
    /// is). The streaming path rounds on the device, straight into each
    /// part's rows; the legacy path concatenates on the host first.
    fn q8_rows(&mut self, parts: &[(&TensorView<'_>, usize)], cols: usize) -> Result<Q8Weight> {
        let total: usize = parts.iter().map(|p| p.1).sum();
        for (v, rows) in parts {
            ensure!(
                v.shape().len() == 2 && v.shape()[1] == cols && v.shape()[0] >= *rows,
                "q8 part shape {:?} vs {rows}x{cols}",
                v.shape()
            );
        }
        let device = self.plan.is_some() && parts.iter().all(|p| p.0.dtype() == Dtype::BF16);
        if !device {
            let mut w = Vec::with_capacity(total * cols);
            for (v, rows) in parts {
                let mut f = to_f32_vec(v)?;
                f.truncate(rows * cols);
                timed(&CONVERT_NS, || timed(&CONCAT_NS, || w.extend_from_slice(&f)));
            }
            return self.q8(w, total, cols);
        }
        ensure!(cols % Q8_BLOCK == 0, "q8 cols {cols}");
        let q = self.alloc::<i8>(&[total, cols])?;
        let s = self.alloc::<f16>(&[total, cols / Q8_BLOCK])?;
        let mut row0 = 0;
        for (v, rows) in parts {
            let (rows, r0) = (*rows, row0);
            let (qc, sc, stream) = (q.clone(), s.clone(), self.stream.clone());
            self.job(
                v,
                rows * cols * 2,
                Dst::Convert(Box::new(move |ctx, scratch| {
                    const BB: usize = 256;
                    let nb = rows * cols / Q8_BLOCK;
                    let x = unsafe { borrow::<bf16>(&stream, scratch, &[nb, Q8_BLOCK]) };
                    let qv = unsafe {
                        borrow::<i8>(&stream, dptr(&qc) + (r0 * cols) as u64, &[nb, Q8_BLOCK])
                    };
                    let sv = unsafe {
                        borrow::<f16>(&stream, dptr(&sc) + (r0 * cols / Q8_BLOCK * 2) as u64, &[nb])
                    };
                    unsafe {
                        load_bf16_to_q8(&qv, &sv, &x)
                            .generics(vec![BB.to_string()])
                            .grid((nb.div_ceil(BB) as u32, 1, 1))
                            .execute(ctx)
                    }
                    .map(|_| ())
                    .map_err(|e| anyhow::anyhow!("load_bf16_to_q8: {e:?}"))
                })),
            )?;
            row0 += rows;
        }
        Ok(Q8Weight {
            q,
            s,
            rows: total,
            cols,
        })
    }

    fn upload<T: cutile::DType + Send + Sync + Clone + 'static>(
        &mut self,
        host: Vec<T>,
        shape: &[usize],
    ) -> Result<DTensor<T>> {
        ensure!(
            host.len() == shape.iter().product::<usize>(),
            "upload shape {shape:?} mismatch"
        );
        self.bytes += host.len() * size_of::<T>();
        let t = timed(&H2D_NS, || {
            api::copy_host_vec_to_device(&Arc::new(host)).sync_on(self.stream)
        })
        .map_err(|e| anyhow::anyhow!("H2D copy failed: {e:?}"))?;
        let t = t
            .reshape(shape)
            .map_err(|e| anyhow::anyhow!("reshape failed: {e:?}"))?;
        Ok(Arc::new(t))
    }

    /// Raw checkpoint bytes, reinterpreted on the device as `T` with `shape`.
    fn upload_bytes_as<T: cutile::DType + AnyBitPattern>(
        &mut self,
        view: &TensorView<'_>,
        shape: &[usize],
    ) -> Result<DTensor<T>> {
        if self.plan.is_some() {
            let n = view.data().len();
            ensure!(
                n == shape.iter().product::<usize>() * size_of::<T>(),
                "raw upload {shape:?} vs {n} bytes"
            );
            let t = self.alloc::<T>(shape)?;
            RAW_BYTES.fetch_add(n as u64, Ordering::Relaxed);
            self.job(view, n, Dst::Device(dptr(&t)))?;
            return Ok(t);
        }
        let bytes: Vec<u8> = timed(&CONVERT_NS, || timed(&RAW_NS, || view.data().to_vec()));
        RAW_BYTES.fetch_add(bytes.len() as u64, Ordering::Relaxed);
        let n = bytes.len();
        let raw = self.upload::<u8>(bytes, &[n])?;
        raw.reinterpret::<T>(shape)
            .map_err(|e| anyhow::anyhow!("reinterpret failed: {e:?}"))
    }

    fn q8(&mut self, w: Vec<f32>, rows: usize, cols: usize) -> Result<Q8Weight> {
        ensure!(w.len() == rows * cols, "q8 shape mismatch");
        let (q, sc) = timed(&CONVERT_NS, || timed(&QUANT_NS, || quantize_q8_0(&w, cols)));
        Ok(Q8Weight {
            q: self.upload(q, &[rows, cols])?,
            s: self.upload(sc, &[rows, cols / Q8_BLOCK])?,
            rows,
            cols,
        })
    }

    fn f16(&mut self, ck: &Checkpoint, name: &str, shape: &[usize]) -> Result<DTensor<f16>> {
        let view = ck.expect_shape(name, shape)?;
        self.upload(to_f16_vec(view)?, shape)
    }

    fn f32(&mut self, ck: &Checkpoint, name: &str, shape: &[usize]) -> Result<DTensor<f32>> {
        let view = ck.expect_shape(name, shape)?;
        self.upload(to_f32_vec(view)?, shape)
    }
}

/// `nn.Conv1d` weight `[C, 1, K]` (out[t] = sum_j w[c, j] * x[t - (K-1) + j])
/// to lag-major `[K, C]` (lag 0 = current token).
fn static_conv_lag_major(w: &[f32], channels: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; CONV_K * channels];
    for c in 0..channels {
        for j in 0..CONV_K {
            out[(CONV_K - 1 - j) * channels + c] = w[c * CONV_K + j];
        }
    }
    out
}

fn concat_rows(parts: &[Vec<f16>]) -> Vec<f16> {
    let mut out = Vec::with_capacity(parts.iter().map(|p| p.len()).sum());
    for p in parts {
        out.extend_from_slice(p);
    }
    out
}

/// Reads every small (<= 4 MiB) float tensor of the text model through the
/// page cache in parallel, so the host conversions that follow don't fault
/// them in serially. Best effort: errors are ignored.
fn prefetch_small(ck: &Checkpoint, mmaps: &[Mmap], model_dir: &Path, shards: &[String]) {
    let files: Vec<Option<std::fs::File>> =
        shards.iter().map(|n| std::fs::File::open(model_dir.join(n)).ok()).collect();
    let ranges: Vec<(usize, u64, usize)> = ck
        .tensors
        .iter()
        .filter(|(name, v)| {
            name.starts_with("model.llm.")
                && matches!(v.dtype(), Dtype::BF16 | Dtype::F16 | Dtype::F32)
                && v.data().len() <= 4 << 20
        })
        .filter_map(|(_, v)| {
            let addr = v.data().as_ptr() as usize;
            mmaps.iter().enumerate().find_map(|(i, m)| {
                let base = m.as_ptr() as usize;
                (addr >= base && addr < base + m.len()).then(|| (i, (addr - base) as u64, v.data().len()))
            })
        })
        .collect();
    use std::os::unix::fs::FileExt;
    ranges.par_iter().for_each_init(Vec::new, |buf: &mut Vec<u8>, &(i, off, len)| {
        if let Some(f) = &files[i] {
            buf.resize(len, 0);
            let _ = f.read_exact_at(buf, off);
        }
    });
}

pub fn load(model_dir: &Path, cfg: &InklingConfig, stream: &Arc<Stream>) -> Result<ModelWeights> {
    let t_start = Instant::now();
    for c in [&CONVERT_NS, &H2D_NS, &RAW_NS, &WIDEN_NS, &QUANT_NS, &CONCAT_NS, &RAW_BYTES, &ALLOC_NS] {
        c.store(0, Ordering::Relaxed);
    }
    let index_path = model_dir.join("model.safetensors.index.json");
    let index_text = std::fs::read_to_string(&index_path)
        .with_context(|| format!("failed to read {}", index_path.display()))?;
    let index: crate::config::SafetensorsIndex = serde_json::from_str(&index_text)
        .with_context(|| format!("failed to parse {}", index_path.display()))?;
    let shard_names: Vec<String> = index
        .weight_map
        .values()
        .cloned()
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    let mmaps: Vec<Mmap> = shard_names
        .iter()
        .map(|name| {
            let path = model_dir.join(name);
            let file = std::fs::File::open(&path)
                .with_context(|| format!("failed to open {}", path.display()))?;
            unsafe { MmapOptions::new().map(&file) }
                .with_context(|| format!("failed to mmap {}", path.display()))
        })
        .collect::<Result<_>>()?;
    let mut prefault_s = None;
    if std::env::var("GROUT_LOAD_PREFAULT").is_ok_and(|v| v != "0") {
        let t0 = Instant::now();
        let sink: u64 = mmaps.iter().map(prefault).sum();
        std::hint::black_box(sink);
        prefault_s = Some(t0.elapsed().as_secs_f64());
    }
    let mut tensors = HashMap::new();
    for (name, mmap) in shard_names.iter().zip(&mmaps) {
        let st = SafeTensors::deserialize(&mmap[..])
            .with_context(|| format!("failed to parse {name}"))?;
        for (tname, view) in st.tensors() {
            tensors.insert(tname, view);
        }
    }
    let ck = Checkpoint { tensors };
    let legacy = std::env::var("GROUT_LOAD_LEGACY").is_ok_and(|v| v != "0");
    let mut prefetch_s = 0.0;
    if !legacy {
        // The small tensors are still converted on the host, one by one
        // through the mmap; read them into the page cache in parallel first
        // (a cold serial fault-in costs ~0.4 s).
        let t0 = Instant::now();
        prefetch_small(&ck, &mmaps, model_dir, &shard_names);
        prefetch_s = t0.elapsed().as_secs_f64();
    }
    let plan = (!legacy).then(|| Plan {
        jobs: Vec::new(),
        shards: mmaps.iter().map(|m| (m.as_ptr() as usize, m.len())).collect(),
    });
    let mut up = Uploader {
        stream,
        bytes: 0,
        plan,
    };
    let t = &cfg.text;
    let h = HIDDEN;
    let p = "model.llm";

    let embed = up.f16_dev(&ck, &format!("{p}.embed.weight"), &[t.vocab_size, h])?;
    let embed_norm = up.f16(&ck, &format!("{p}.embed_norm.weight"), &[h])?;
    let final_norm = up.f16(&ck, &format!("{p}.norm.weight"), &[h])?;
    let final_query = up.f32(&ck, &format!("{p}.attn_res.output_query"), &[h])?;
    let final_query = final_query
        .reinterpret::<f32>(&[1, h])
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    // transformers' Inkling2UnpadVocab keeps the first `unpadded_vocab_size` rows.
    let unembed = {
        let view = ck.expect_shape(&format!("{p}.unembed.weight"), &[t.vocab_size, h])?;
        up.q8_rows(&[(view, t.unpadded_vocab_size)], h)?
    };

    // Inkling2LoopMergeMessageQueries: `middle_cycle_cross_pass_queries` holds
    // (query, mlp) per loop layer and `..._kv_queries` holds (key, value).
    let num_loop = cfg.num_loop_layers();
    let mq = to_f32_vec(ck.expect_shape(
        &format!("{p}.middle_cycle_cross_pass_queries"),
        &[2 * num_loop, h],
    )?)?;
    let mkv = to_f32_vec(ck.expect_shape(
        &format!("{p}.middle_cycle_cross_pass_kv_queries"),
        &[2 * num_loop, h],
    )?)?;
    let mut message_queries = Vec::with_capacity(num_loop);
    for j in 0..num_loop {
        let row = |src: &[f32], r: usize| src[r * h..(r + 1) * h].to_vec();
        let merged = [
            row(&mq, 2 * j),
            row(&mkv, 2 * j),
            row(&mkv, 2 * j + 1),
            row(&mq, 2 * j + 1),
        ]
        .concat();
        message_queries.push(up.upload(merged, &[4, h])?);
    }

    let mut layers = Vec::with_capacity(t.num_hidden_layers);
    for l in 0..t.num_hidden_layers {
        let lp = format!("{p}.layers.{l}");
        let sliding = cfg.is_sliding(l);

        // Inkling2IndexOffsetWeightRename: attn_queries.{i} belongs to layer i + 1.
        let attn_queries = if l == 0 {
            None
        } else {
            let name = format!("{p}.attn_res.attn_queries.{}", l - 1);
            let nq = if sliding { 1 } else { 3 };
            let shape: &[usize] = if sliding { &[h] } else { &[3, h] };
            let v = to_f32_vec(ck.expect_shape(&name, shape)?)?;
            Some(up.upload(v, &[nq, h])?)
        };
        let mlp_query = {
            let v = to_f32_vec(ck.expect_shape(&format!("{p}.attn_res.mlp_queries.{l}"), &[h])?)?;
            up.upload(v, &[1, h])?
        };
        let input_norms = if sliding {
            vec![up.f16(&ck, &format!("{lp}.attn_norm.weight"), &[h])?]
        } else {
            ["q", "k", "v"]
                .iter()
                .map(|n| up.f16(&ck, &format!("{lp}.{n}_input_norm.weight"), &[h]))
                .collect::<Result<_>>()?
        };
        let post_attn_norm = up.f16(&ck, &format!("{lp}.mlp_norm.weight"), &[h])?;

        let a = format!("{lp}.attn");
        let q_side = {
            let part = |name: &str, rows: usize| -> Result<(&TensorView<'_>, usize)> {
                Ok((ck.expect_shape(&format!("{a}.{name}"), &[rows, h])?, rows))
            };
            let parts = [
                part("wq_du.weight", Q_DIM)?,
                part("wr_du.weight", NUM_HEADS * D_REL)?,
                part("gate_attn.weight", Q_DIM)?,
                part("attn_sink_proj.weight", NUM_HEADS)?,
            ];
            let w = up.q8_rows(&parts, h)?;
            ensure!(w.rows == Q_SIDE_ROWS, "q-side rows");
            w
        };
        let dynamic_conv = !sliding;
        let kv_rows = if dynamic_conv {
            KV_SIDE_ROWS_MAX
        } else {
            KV_DIM
        };
        let mut kv_side = |which: &str| -> Result<(Q8Weight, DTensor<f32>)> {
            let lin = ck.expect_shape(&format!("{a}.w{which}_dv.weight"), &[KV_DIM, h])?;
            if dynamic_conv {
                let proj =
                    ck.expect_shape(&format!("{a}.{which}_sconv.weight_proj"), &[KV_DYN_COLS, h])?;
                // Dynamic conv: static_weight is already lag-major [K, C].
                let stat = to_f32_vec(
                    ck.expect_shape(&format!("{a}.{which}_sconv.static_w"), &[CONV_K, KV_DIM])?,
                )?;
                Ok((
                    up.q8_rows(&[(lin, KV_DIM), (proj, KV_DYN_COLS)], h)?,
                    up.upload(stat, &[CONV_K, KV_DIM])?,
                ))
            } else {
                let w = to_f32_vec(
                    ck.expect_shape(&format!("{a}.{which}_sconv.weight"), &[KV_DIM, 1, CONV_K])?,
                )?;
                Ok((
                    up.q8_rows(&[(lin, KV_DIM)], h)?,
                    up.upload(static_conv_lag_major(&w, KV_DIM), &[CONV_K, KV_DIM])?,
                ))
            }
        };
        let (k_side, k_conv) = kv_side("k")?;
        let (v_side, v_conv) = kv_side("v")?;
        let attn = AttnWeights {
            q_side,
            k_side,
            v_side,
            kv_rows,
            o_proj: up.q8_rows(&[(ck.expect_shape(&format!("{a}.wo_ud.weight"), &[h, Q_DIM])?, h)], Q_DIM)?,
            q_scale: up.f16(&ck, &format!("{a}.q_l2_clip.scale"), &[NUM_HEADS, HEAD_DIM])?,
            rel_scale: up.f16(&ck, &format!("{a}.rel_l2_clip.scale"), &[NUM_HEADS, D_REL])?,
            rel_proj: up.f16(
                &ck,
                &format!("{a}.rel_logits_proj.proj"),
                &[D_REL, REL_EXTENT],
            )?,
            k_conv,
            v_conv,
            dynamic_conv,
        };

        let hconv = |up: &mut Uploader, name: &str| -> Result<DTensor<f32>> {
            let w = to_f32_vec(ck.expect_shape(&format!("{lp}.{name}.weight"), &[h, 1, CONV_K])?)?;
            up.upload(static_conv_lag_major(&w, h), &[CONV_K, h])
        };
        let post_attn_conv = hconv(&mut up, "attn_sconv")?;
        let post_mlp_conv = hconv(&mut up, "mlp_sconv")?;

        let router = up.f16(&ck, &format!("{lp}.mlp.gate.weight"), &[NUM_EXPERTS, h])?;
        let router_bias = up.f32(&ck, &format!("{lp}.mlp.gate.bias"), &[NUM_EXPERTS])?;

        let ex = format!("{lp}.mlp.experts");
        let rows13 = NUM_EXPERTS * 2 * INTERMEDIATE;
        let rows2 = NUM_EXPERTS * h;
        let experts = if ck.has(&format!("{ex}.w13_weight_amax")) {
            let factor = |name: &str| -> Result<Vec<f32>> {
                let amax = to_f32_vec(
                    ck.expect_shape(&format!("{ex}.{name}_weight_amax"), &[NUM_EXPERTS])?,
                )?;
                let den = to_f32_vec(
                    ck.expect_shape(&format!("{ex}.{name}_weight_outer_scale_denominator"), &[1])?,
                )?;
                Ok(amax.iter().map(|a| a / den[0]).collect())
            };
            let w13v = ck.expect_shape(
                &format!("{ex}.w13_weight"),
                &[NUM_EXPERTS, 2 * INTERMEDIATE, h / 2],
            )?;
            let s13v = ck.expect_shape(
                &format!("{ex}.w13_weight_scale"),
                &[NUM_EXPERTS, 2 * INTERMEDIATE, h / 16],
            )?;
            let w2v = ck.expect_shape(
                &format!("{ex}.w2_weight"),
                &[NUM_EXPERTS, h, INTERMEDIATE / 2],
            )?;
            let s2v = ck.expect_shape(
                &format!("{ex}.w2_weight_scale"),
                &[NUM_EXPERTS, h, INTERMEDIATE / 16],
            )?;
            ensure!(
                w13v.dtype() == Dtype::U8 && s13v.dtype() == Dtype::F8_E4M3,
                "unexpected NVFP4 dtypes in {ex}"
            );
            ExpertWeights::Nvfp4 {
                w13: up.upload_bytes_as(w13v, &[rows13, h / 2])?,
                s13: up.upload_bytes_as(s13v, &[rows13, h / 16])?,
                g13: up.upload(factor("w13")?, &[NUM_EXPERTS])?,
                w2: up.upload_bytes_as(w2v, &[rows2, INTERMEDIATE / 2])?,
                s2: up.upload_bytes_as(s2v, &[rows2, INTERMEDIATE / 16])?,
                g2: up.upload(factor("w2")?, &[NUM_EXPERTS])?,
            }
        } else {
            let w13v = ck.expect_shape(
                &format!("{ex}.w13_weight"),
                &[NUM_EXPERTS, 2 * INTERMEDIATE, h],
            )?;
            let s13v = ck.expect_shape(
                &format!("{ex}.w13_weight_scale"),
                &[NUM_EXPERTS, 2 * INTERMEDIATE, h / 32],
            )?;
            let w2v =
                ck.expect_shape(&format!("{ex}.w2_weight"), &[NUM_EXPERTS, h, INTERMEDIATE])?;
            let s2v = ck.expect_shape(
                &format!("{ex}.w2_weight_scale"),
                &[NUM_EXPERTS, h, INTERMEDIATE / 32],
            )?;
            ensure!(
                w13v.dtype() == Dtype::F8_E4M3 && s13v.dtype() == Dtype::U8,
                "unexpected MXFP8 dtypes in {ex}"
            );
            ExpertWeights::Mxfp8 {
                w13: up.upload_bytes_as(w13v, &[rows13, h])?,
                s13: up.upload_bytes_as(s13v, &[rows13, h / 32])?,
                w2: up.upload_bytes_as(w2v, &[rows2, INTERMEDIATE])?,
                s2: up.upload_bytes_as(s2v, &[rows2, INTERMEDIATE / 32])?,
            }
        };

        let message_gates = if cfg.is_loop_layer(l) {
            // controllers.{attn,k,v,mlp} -> {q,k,v,mlp}_message_gate
            let gate = |up: &mut Uploader, name: &str| -> Result<MessageGate> {
                let c = format!("{lp}.controllers.{name}");
                Ok(MessageGate {
                    down: {
                        // Pad each half of the `[rank, 2H]` down projection to
                        // `MESSAGE_GATE_HALF` columns to match the engine's
                        // tile-aligned gate input layout (padding columns are zero).
                        let v = to_f16_vec(
                            ck.expect_shape(&format!("{c}.down_weight"), &[GATE_RANK, 2 * h])?,
                        )?;
                        let mut padded = vec![f16::ZERO; GATE_RANK * 2 * MESSAGE_GATE_HALF];
                        for r in 0..GATE_RANK {
                            for half in 0..2 {
                                let src = &v[r * 2 * h + half * h..][..h];
                                padded[r * 2 * MESSAGE_GATE_HALF + half * MESSAGE_GATE_HALF..][..h]
                                    .copy_from_slice(src);
                            }
                        }
                        up.upload(padded, &[GATE_RANK, 2 * MESSAGE_GATE_HALF])?
                    },
                    forget: up.f32(&ck, &format!("{c}.forget_weight"), &[h, GATE_RANK])?,
                    gain: up.f32(&ck, &format!("{c}.gain_weight"), &[h, GATE_RANK])?,
                })
            };
            Some([
                gate(&mut up, "attn")?,
                gate(&mut up, "k")?,
                gate(&mut up, "v")?,
                gate(&mut up, "mlp")?,
            ])
        } else {
            None
        };

        layers.push(LayerWeights {
            attn_queries,
            mlp_query,
            input_norms,
            post_attn_norm,
            attn,
            post_attn_conv,
            post_mlp_conv,
            router,
            router_bias,
            experts,
            message_gates,
        });
    }
    if let Some(plan) = up.plan.take() {
        let t_plan = t_start.elapsed().as_secs_f64() - prefetch_s;
        let files: Vec<PathBuf> = shard_names.iter().map(|n| model_dir.join(n)).collect();
        let njobs = plan.jobs.len();
        let st = upload::run(&files, plan.jobs, stream)?;
        let total = t_start.elapsed().as_secs_f64();
        eprintln!(
            "inkling: uploaded {:.2} GiB of weights in {total:.2}s (prefetch {prefetch_s:.2}s, \
             plan {t_plan:.2}s: alloc {:.2}s, \
             host-converted {:.2}s + h2d {:.2}s; stream {:.2} GiB in {njobs} jobs: setup {:.2}s, \
             read {:.2}s, wait {:.2}s, convert launch {:.2}s, sync {:.2}s)",
            up.bytes as f64 / (1u64 << 30) as f64,
            secs(&ALLOC_NS),
            secs(&CONVERT_NS),
            secs(&H2D_NS),
            st.bytes as f64 / (1u64 << 30) as f64,
            st.setup_s,
            st.read_s,
            st.wait_s,
            st.convert_s,
            st.sync_s,
        );
        let gib = |c: &AtomicU64| c.load(Ordering::Relaxed) as f64 / (1u64 << 30) as f64;
        let rate = |b: &AtomicU64, ns: &AtomicU64| {
            b.load(Ordering::Relaxed) as f64 / ns.load(Ordering::Relaxed).max(1) as f64
        };
        eprintln!(
            "inkling: read {:.2} GiB cached ({:.2} GB/s per thread), {:.2} GiB O_DIRECT \
             ({:.2} GB/s per thread)",
            gib(&upload::CACHED_BYTES),
            rate(&upload::CACHED_BYTES, &upload::CACHED_NS),
            gib(&upload::DIRECT_BYTES),
            rate(&upload::DIRECT_BYTES, &upload::DIRECT_NS),
        );
        return Ok(ModelWeights {
            embed,
            embed_norm,
            final_norm,
            final_query,
            unembed,
            message_queries,
            layers,
        });
    }
    let total = t_start.elapsed().as_secs_f64();
    let (convert, h2d) = (secs(&CONVERT_NS), secs(&H2D_NS));
    let read = prefault_s.map_or(String::new(), |s| format!("prefault {s:.2}s, "));
    eprintln!(
        "inkling: uploaded {:.2} GiB of weights in {total:.2}s ({read}convert {convert:.2}s, \
         h2d {h2d:.2}s, other {:.2}s)",
        up.bytes as f64 / (1u64 << 30) as f64,
        total - convert - h2d - prefault_s.unwrap_or(0.0),
    );
    eprintln!(
        "inkling: convert = raw copy {:.2}s ({:.2} GiB) + widen {:.2}s + q8_0 {:.2}s + concat {:.2}s",
        secs(&RAW_NS),
        RAW_BYTES.load(Ordering::Relaxed) as f64 / (1u64 << 30) as f64,
        secs(&WIDEN_NS),
        secs(&QUANT_NS),
        secs(&CONCAT_NS),
    );
    Ok(ModelWeights {
        embed,
        embed_norm,
        final_norm,
        final_query,
        unembed,
        message_queries,
        layers,
    })
}

/// Streams `file` `reps` times through `load`'s upload pipeline into one
/// device buffer and returns (bytes, seconds): with the file in the page
/// cache, this is the warm-load rate the checkpoint itself can't show on a
/// host whose page cache can't hold it (`examples/inkling_load_check.rs`).
pub fn bench_upload_pipeline(file: &Path, reps: usize, stream: &Arc<Stream>) -> Result<(u64, f64)> {
    let len = std::fs::metadata(file)?.len() as usize;
    let dst = unsafe { cutile::cuda_core::malloc_async(len, stream) }
        .map_err(|e| anyhow::anyhow!("alloc: {e:?}"))?;
    let jobs = (0..reps)
        .map(|_| Job {
            file: 0,
            off: 0,
            len,
            dst: Dst::Device(dst),
        })
        .collect();
    let t0 = Instant::now();
    let st = upload::run(&[file.to_path_buf()], jobs, stream)?;
    let secs = t0.elapsed().as_secs_f64();
    unsafe { cutile::cuda_core::free_async(dst, stream) }.map_err(|e| anyhow::anyhow!("free: {e:?}"))?;
    Ok((st.bytes, secs))
}

/// One dense layer of the DSpark draft (`mtp.safetensors` `layers.{i}`).
pub struct MtpLayerWeights {
    pub input_norm: DTensor<f16>,
    pub post_attn_norm: DTensor<f16>,
    /// Tap-mix norm for this layer's context K/V.
    pub dflare_norm: DTensor<f16>,
    /// `[Q_DIM + 2 * KV_DIM, H]`: q | k | v (f16; `None` with `q8`).
    pub wqkv: Option<DTensor<f16>>,
    /// `[2 * KV_DIM, H]`: k_ctx | v_ctx.
    pub wkv_ctx: DTensor<f16>,
    /// `[H, Q_DIM]`.
    pub o_proj: Option<DTensor<f16>>,
    pub q_norm: DTensor<f16>,
    pub k_norm: DTensor<f16>,
    pub k_norm_ctx: DTensor<f16>,
    /// `[2 * MTP_INTERMEDIATE, H]`: gate rows, then up rows.
    pub gate_up: Option<DTensor<f16>>,
    /// `[H, MTP_INTERMEDIATE]`.
    pub down: Option<DTensor<f16>>,
    /// Q8_0 `[wqkv, o_proj, gate_up, down]` instead of the f16 ones
    /// (`GROUT_INKLING_DRAFT_Q8`, set by `InklingEngine::load_mtp`): the
    /// draft block runs them on the verify Q8_0 kernels.
    pub q8: Option<[Q8Weight; 4]>,
}

/// The DSpark draft head. The embedding and LM head are the target's.
pub struct MtpWeights {
    /// `fuse_weight` `[MTP_LAYERS + 1, MTP_TAPS]` row-major (raw, before the
    /// softmax).
    pub fuse_weight: Vec<f32>,
    pub mask_embed: DTensor<f16>,
    pub norm: DTensor<f16>,
    pub layers: Vec<MtpLayerWeights>,
    /// `markov_w1` `[padded_vocab, MTP_RANK]`: embedding of the previous token.
    pub markov_w1: DTensor<f16>,
    /// `rnn_proj` columns for `[state ; w1[prev]]`: `[3 * MTP_RANK, 2 * MTP_RANK]`.
    pub rnn_wa: DTensor<f16>,
    /// `rnn_proj` columns for `[hidden ; f_rnn]`: `[3 * MTP_RANK, 2 * H]`.
    pub rnn_wb: DTensor<f16>,
    pub rnn_bias: DTensor<f32>,
    pub markov_norm: DTensor<f16>,
    /// `hidden_out.weight` transposed to `[MTP_RANK, H]`, and its bias as
    /// `[1, H]`, for folding into the LM head at load time.
    pub hidden_out_t: DTensor<f16>,
    pub hidden_out_bias: DTensor<f16>,
}

/// Loads `mtp.safetensors` (the DSpark draft) from `model_dir`.
pub fn load_mtp(model_dir: &Path, cfg: &InklingConfig, stream: &Arc<Stream>) -> Result<MtpWeights> {
    use super::config::{MTP_INTERMEDIATE, MTP_LAYERS, MTP_RANK, MTP_TAPS};
    cfg.validate_mtp()?;
    let path = model_dir.join("mtp.safetensors");
    let file = std::fs::File::open(&path).with_context(|| {
        format!(
            "failed to open {} (download it with `grout-download --include mtp.safetensors \
             --local-dir {}`)",
            path.display(),
            model_dir.display()
        )
    })?;
    let mmap = unsafe { MmapOptions::new().map(&file) }
        .with_context(|| format!("failed to mmap {}", path.display()))?;
    let st = SafeTensors::deserialize(&mmap[..])
        .with_context(|| format!("failed to parse {}", path.display()))?;
    let ck = Checkpoint {
        tensors: st.tensors().into_iter().collect(),
    };
    let mut up = Uploader {
        stream,
        bytes: 0,
        plan: None,
    };
    let h = HIDDEN;
    let (i, r) = (MTP_INTERMEDIATE, MTP_RANK);
    let vpad = cfg.text.vocab_size;

    let fuse_weight = to_f32_vec(ck.expect_shape("fuse_weight", &[MTP_LAYERS + 1, MTP_TAPS])?)?;
    let mask_embed = up.f16(&ck, "mask_embed", &[h])?;
    let norm = up.f16(&ck, "norm.weight", &[h])?;
    let mut layers = Vec::with_capacity(MTP_LAYERS);
    for l in 0..MTP_LAYERS {
        let lp = format!("layers.{l}");
        let a = format!("{lp}.self_attn");
        let rows = |name: &str, shape: &[usize]| -> Result<Vec<f16>> {
            to_f16_vec(ck.expect_shape(&format!("{a}.{name}.weight"), shape)?)
        };
        let wqkv = concat_rows(&[
            rows("q_proj", &[Q_DIM, h])?,
            rows("k_proj", &[KV_DIM, h])?,
            rows("v_proj", &[KV_DIM, h])?,
        ]);
        let wkv_ctx = concat_rows(&[
            rows("k_proj_ctx", &[KV_DIM, h])?,
            rows("v_proj_ctx", &[KV_DIM, h])?,
        ]);
        let gate_up = concat_rows(&[
            to_f16_vec(ck.expect_shape(&format!("{lp}.mlp.gate_proj.weight"), &[i, h])?)?,
            to_f16_vec(ck.expect_shape(&format!("{lp}.mlp.up_proj.weight"), &[i, h])?)?,
        ]);
        let o_name = format!("{a}.o_proj.weight");
        let d_name = format!("{lp}.mlp.down_proj.weight");
        let (wqkv, o_proj, gate_up, down) = (
            Some(up.upload(wqkv, &[Q_DIM + 2 * KV_DIM, h])?),
            Some(up.f16(&ck, &o_name, &[h, Q_DIM])?),
            Some(up.upload(gate_up, &[2 * i, h])?),
            Some(up.f16(&ck, &d_name, &[h, i])?),
        );
        layers.push(MtpLayerWeights {
            input_norm: up.f16(&ck, &format!("{lp}.input_layernorm.weight"), &[h])?,
            post_attn_norm: up.f16(&ck, &format!("{lp}.post_attention_layernorm.weight"), &[h])?,
            dflare_norm: up.f16(&ck, &format!("{lp}.dflare_norm.weight"), &[h])?,
            wqkv,
            wkv_ctx: up.upload(wkv_ctx, &[2 * KV_DIM, h])?,
            o_proj,
            q_norm: up.f16(&ck, &format!("{a}.q_norm.weight"), &[HEAD_DIM])?,
            k_norm: up.f16(&ck, &format!("{a}.k_norm.weight"), &[HEAD_DIM])?,
            k_norm_ctx: up.f16(&ck, &format!("{a}.k_norm_ctx.weight"), &[HEAD_DIM])?,
            gate_up,
            down,
            q8: None,
        });
    }
    let m = "markov_head";
    let markov_w1 = up.f16(&ck, &format!("{m}.markov_w1.weight"), &[vpad, r])?;
    let rnn = to_f16_vec(ck.expect_shape(&format!("{m}.rnn_proj.weight"), &[3 * r, 2 * r + 2 * h])?)?;
    let width = 2 * r + 2 * h;
    let (mut wa, mut wb) = (Vec::with_capacity(3 * r * 2 * r), Vec::with_capacity(3 * r * 2 * h));
    for row in rnn.chunks_exact(width) {
        wa.extend_from_slice(&row[..2 * r]);
        wb.extend_from_slice(&row[2 * r..]);
    }
    let rnn_bias = up.f32(&ck, &format!("{m}.rnn_proj.bias"), &[3 * r])?;
    let hw = to_f16_vec(ck.expect_shape(&format!("{m}.hidden_out.weight"), &[h, r])?)?;
    let mut hw_t = vec![f16::from_f32(0.0); r * h];
    for (row, chunk) in hw.chunks_exact(r).enumerate() {
        for (col, &v) in chunk.iter().enumerate() {
            hw_t[col * h + row] = v;
        }
    }
    let weights = MtpWeights {
        fuse_weight,
        mask_embed,
        norm,
        layers,
        markov_w1,
        rnn_wa: up.upload(wa, &[3 * r, 2 * r])?,
        rnn_wb: up.upload(wb, &[3 * r, 2 * h])?,
        rnn_bias,
        markov_norm: up.f16(&ck, &format!("{m}.dflare_norm.weight"), &[h])?,
        hidden_out_t: up.upload(hw_t, &[r, h])?,
        hidden_out_bias: up.f16(&ck, &format!("{m}.hidden_out.bias"), &[h])?,
    };
    eprintln!(
        "inkling: DSpark draft loaded ({:.2} GiB)",
        up.bytes as f64 / (1u64 << 30) as f64
    );
    Ok(weights)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_conv_is_reversed_into_lag_major() {
        // channel 0: taps [w0, w1, w2, w3] multiply x[t-3], x[t-2], x[t-1], x[t]
        let w = vec![1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];
        let lag = static_conv_lag_major(&w, 2);
        // lag 0 (current token) = w3
        assert_eq!(&lag[0..2], &[4.0, 40.0]);
        assert_eq!(&lag[6..8], &[1.0, 10.0]);
    }

    #[test]
    fn q8_0_round_trips_within_half_a_step() {
        let w: Vec<f32> = (0..64).map(|i| ((i * 37 % 64) as f32 - 31.5) * 0.013).collect();
        let (q, s) = quantize_q8_0(&w, 64);
        assert_eq!(s.len(), 2);
        for (i, x) in w.iter().enumerate() {
            let d = s[i / Q8_BLOCK].to_f32();
            assert!((q[i] as f32 * d - x).abs() <= 0.5 * d + 1e-6);
        }
    }

    #[test]
    fn q_side_layout_is_contiguous() {
        assert_eq!(QS_REL, 3072);
        assert_eq!(QS_GATE, 3456);
        assert_eq!(QS_SINK, 6528);
        assert_eq!(Q_SIDE_ROWS, 6552);
        // Kernels index these as tile chunks.
        assert_eq!(QS_REL % D_REL, 0);
        assert_eq!(QS_GATE % HEAD_DIM, 0);
    }
}
