//! Qwen4 weights on the device. Struct definitions: lead (PLAN §3 P0 step 4);
//! `load` / `load_layer` bodies: workstream E, built on `inkling::upload`
//! (streaming pinned upload + on-device bf16 → f16 / Q8_0 conversion).
//!
//! Precision (PLAN §2a): routed experts stay RadixArk NVFP4; every large
//! dense projection is Q8_0 rounded from bf16 at load; router, shared-expert
//! gate, indexer and PLE key/value projections f16 (bf16 → f16 loses only
//! values below the f16 normal range, by ≤ 3e-8; host-converted ones fail
//! the load on overflow); norms, `A_log`, `dt_bias` and convs f32. The
//! loader folds `+1` into every zero-centred RMSNorm weight (hc_norm, q/k
//! norms, indexer norms, PLE norms); the GDN gated-norm weight stays plain. Convs are lag-major
//! `[4, C]` f32: row ℓ multiplies `x[t − ℓ·dil]`, `lag[ℓ][c] = w[c, 0, 3−ℓ]`.
//! `mtp.*` and `model.visual.*` are skipped.

use super::config::{
    GDN_DV, GDN_PROJ_ROWS, GDN_QKV, GDN_V_HEADS, GDN_Z, HC, HC_DI_ROWS, HC_RANK, HEAD_DIM, HIDDEN, IDX_DIM,
    IDX_PROJ_ROWS, LAYERS, MOE_INTER, NUM_EXPERTS, NUM_HEADS, NUM_KV_HEADS, PLE_DIM, PLE_LAYER, QSA_PROJ_ROWS, Qwen4Config,
    RESID, ROUTER_ROWS, SHARED_INTER, VOCAB,
};
use super::{D, Q8Weight};
use crate::inkling::kernels::{load_bf16_to_f16, load_bf16_to_q8};
use crate::inkling::upload::{self, Convert, Dst, Job};
use crate::inkling::weights::{Q8_BLOCK, borrow};
use anyhow::{Context, Result, anyhow, bail, ensure};
use cutile::api;
use cutile::core::{bf16, f16};
use cutile::cuda_async::device_operation::DeviceOp;
use cutile::cuda_core::{DeviceCopy, Stream, f4e2m1fnx2, f8e4m3fn};
use cutile::tensor::{Reshape, Tensor};
use cutile::tile_kernel::TileKernel;
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// One hyper-connection mixer (`*_hyper_connection`, or the final
/// `hyper_connection_mixer`).
pub struct HcWeights {
    /// `hc_norm` `[RESID]` f32, +1 folded; grouped RMSNorm per 2048 slice.
    pub norm: D<f32>,
    /// Q8_0 `[HC_DI_ROWS = 264, RESID]`: `input_mix_weight_down` rows 0..256,
    /// `block_inject_weight` rows 256..260, rows 260..264 zero. The final
    /// mixer has no inject: rows 256..264 are zero there.
    pub down_inject: Q8Weight,
    /// Q8_0 `[RESID, HC_RANK]` (`input_mix_weight_up`).
    pub up: Q8Weight,
}

/// Gated DeltaNet (`linear_attn`, layers with `l % 4 != 3`).
pub struct GdnWeights {
    /// Q8_0 `[GDN_PROJ_ROWS = 12352, HIDDEN]`: `in_proj_qkv` (q 0..2048 |
    /// k ..4096 | v ..8192) | `in_proj_z` ..12288 | `in_proj_b` ..12320 |
    /// `in_proj_a` ..12352 (`config::GDN_*0`).
    pub proj: Q8Weight,
    /// `conv1d` lag-major `[GDN_CONV, GDN_QKV]` f32, dilation 1.
    pub conv: D<f32>,
    /// `A_log` `[GDN_V_HEADS]` f32.
    pub a_log: D<f32>,
    /// `dt_bias` `[GDN_V_HEADS]` f32.
    pub dt_bias: D<f32>,
    /// Gated-norm weight `[GDN_DV]` f32, plain (NOT 1+w).
    pub norm: D<f32>,
    /// Q8_0 `[HIDDEN, GDN_Z = 4096]` (`out_proj`).
    pub out_proj: Q8Weight,
}

/// Qwen Sparse Attention (`self_attn`, layers 3, 7, ..., 39).
pub struct QsaWeights {
    /// Q8_0 `[QSA_PROJ_ROWS = 9216, HIDDEN]`: `q_proj` as stored (per head h:
    /// q `h*512 + [0,256)`, gate `h*512 + [256,512)`) | `k_proj` 8192..8704 |
    /// `v_proj` 8704..9216.
    pub proj: Q8Weight,
    /// `q_norm`, `k_norm` `[HEAD_DIM]` f32, +1 folded.
    pub q_norm: D<f32>,
    pub k_norm: D<f32>,
    /// `indexer.index_qk_proj` f16 `[IDX_PROJ_ROWS = 640, HIDDEN]`: iq 4×128 | ik 128.
    pub indexer: D<f16>,
    /// `indexer.q_layernorm`, `indexer.k_layernorm` `[IDX_DIM]` f32, +1 folded.
    pub iq_norm: D<f32>,
    pub ik_norm: D<f32>,
    /// Q8_0 `[HIDDEN, NUM_HEADS * HEAD_DIM = 4096]` (`o_proj`).
    pub o_proj: Q8Weight,
}

/// Routed experts of one layer, RadixArk NVFP4 (E2M1 × e4m3 per 16 × f32
/// per-expert `weight_scale_2`), per-expert tensors assembled at load.
/// Static `input_scale` is ignored (prefill quantizes activations dynamically).
pub struct Nvfp4Experts {
    /// `[NUM_EXPERTS * 2 * MOE_INTER, HIDDEN / 2]` packed; rows interleaved
    /// per expert e: row `e*1024 + 2i` = gate_i, `e*1024 + 2i + 1` = up_i.
    pub w13: D<f4e2m1fnx2>,
    /// `[NUM_EXPERTS * 2 * MOE_INTER, HIDDEN / 16]` e4m3, same row order.
    pub s13: D<f8e4m3fn>,
    /// `[NUM_EXPERTS, 2]` f32: (gate, up) `weight_scale_2`; row r of w13 uses
    /// `g13[e, r & 1]`.
    pub g13: D<f32>,
    /// `[NUM_EXPERTS * HIDDEN, MOE_INTER / 2]` packed (`down_proj`).
    pub w2: D<f4e2m1fnx2>,
    /// `[NUM_EXPERTS * HIDDEN, MOE_INTER / 16]` e4m3.
    pub s2: D<f8e4m3fn>,
    /// `[NUM_EXPERTS]` f32.
    pub g2: D<f32>,
}

pub struct MoeWeights {
    /// f16 `[ROUTER_ROWS = 264, HIDDEN]`: `mlp.gate` rows 0..256 |
    /// `shared_expert_gate` row 256 | zero rows 257..264.
    pub router: D<f16>,
    pub experts: Nvfp4Experts,
    /// Q8_0 `[2 * SHARED_INTER, HIDDEN]`, rows interleaved (gate_i, up_i).
    pub shared_gate_up: Q8Weight,
    /// Q8_0 `[HIDDEN, SHARED_INTER]`.
    pub shared_down: Q8Weight,
}

/// PLE (`layers.1.ple`), excluding the host-side n-gram table (`engram`).
pub struct PleWeights {
    /// `key_proj` f16 `[RESID, PLE_DIM]` (2048 → 8192).
    pub key: D<f16>,
    /// `value_proj` f16 `[HIDDEN, PLE_DIM]`.
    pub value: D<f16>,
    /// `norm_key`, `norm_query`, `norm_conv` `[RESID]` f32, +1 folded,
    /// grouped per 2048.
    pub norm_key: D<f32>,
    pub norm_query: D<f32>,
    pub norm_conv: D<f32>,
    /// `conv1d` lag-major `[PLE_CONV, RESID]` f32, dilation `PLE_DIL` = 3.
    pub conv: D<f32>,
}

pub enum Mixer {
    Gdn(GdnWeights),
    Qsa(QsaWeights),
}

pub struct LayerWeights {
    pub attn_hc: HcWeights,
    pub mixer: Mixer,
    pub mlp_hc: HcWeights,
    pub moe: MoeWeights,
    /// Layer `PLE_LAYER` (1) only.
    pub ple: Option<PleWeights>,
}

pub struct ModelWeights {
    /// `embed_tokens` f16 `[VOCAB, HIDDEN]` (on the GPU in basic; P6 moves it
    /// to the host).
    pub embed: D<f16>,
    pub layers: Vec<LayerWeights>,
    /// `hyper_connection_mixer` (the final norm; no inject rows).
    pub final_hc: HcWeights,
    /// `lm_head` Q8_0 `[VOCAB, HIDDEN]`.
    pub lm_head: Q8Weight,
    /// Device bytes of all of the above.
    pub bytes: usize,
}

// ---- Loader (workstream E) ---------------------------------------------------
//
// Every large tensor goes through `inkling::upload` (pinned staging buffers,
// file-ordered reads, async H2D): bf16 dense weights are converted on the
// device into their final Q8_0 / f16 tensors (bit-identical to the host
// `quantize_q8_0` / `f16::from_f32`), and the NVFP4 experts are read as whole
// file runs into the upload scratch and scattered by device-to-device copies
// (2D copies interleave the gate/up rows). Small tensors (norms, convs,
// router, A_log, ...) are converted on the host and copied synchronously.

/// Tensor-name prefix of the text decoder.
const P: &str = "model.language_model";

/// Scatter runs: file bytes between two expert tensors read anyway if the
/// gap is at most this, and the most bytes one run (upload scratch) holds.
const RUN_GAP: u64 = 4 << 20;
const RUN_MAX: u64 = 512 << 20;

/// The mmap'd checkpoint files (never read through except for small
/// host-converted tensors and headers).
pub(super) struct Files {
    paths: Vec<PathBuf>,
    maps: Vec<Mmap>,
}

impl Files {
    pub(super) fn open(dir: &Path) -> Result<Self> {
        let index_path = dir.join("model.safetensors.index.json");
        let index: crate::config::SafetensorsIndex = serde_json::from_str(
            &std::fs::read_to_string(&index_path).with_context(|| format!("failed to read {}", index_path.display()))?,
        )
        .with_context(|| format!("failed to parse {}", index_path.display()))?;
        let mut names: Vec<String> = index.weight_map.into_values().collect();
        names.sort();
        names.dedup();
        let paths: Vec<PathBuf> = names.iter().map(|n| dir.join(n)).collect();
        let maps = paths
            .iter()
            .map(|p| {
                let f = std::fs::File::open(p).with_context(|| format!("failed to open {}", p.display()))?;
                // SAFETY: checkpoint files are not modified while mapped.
                unsafe { Mmap::map(&f) }.with_context(|| format!("failed to mmap {}", p.display()))
            })
            .collect::<Result<_>>()?;
        Ok(Self { paths, maps })
    }
}

/// Device bytes by category (memory report).
#[derive(Default, Debug)]
pub(super) struct Bytes {
    pub(super) experts: usize,
    pub(super) q8: usize,
    pub(super) lm_head: usize,
    pub(super) embed: usize,
    pub(super) f16: usize,
    pub(super) f32: usize,
}

impl Bytes {
    pub(super) fn total(&self) -> usize {
        self.experts + self.q8 + self.lm_head + self.embed + self.f16 + self.f32
    }
}

/// A device-to-device copy out of the checkpoint bytes staged in the upload
/// scratch: `height` rows of `width` bytes, contiguous in the file at `off`,
/// written `pitch` bytes apart from `dst`.
#[derive(Clone, Copy)]
struct Scatter {
    off: u64,
    dst: u64,
    width: usize,
    height: usize,
    pitch: usize,
}

impl Scatter {
    fn len(&self) -> u64 {
        (self.width * self.height) as u64
    }
}

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("{name} failed: {e:?}")
}

/// `height` rows of `width` bytes from `src` (contiguous) to `dst`, rows
/// `pitch` bytes apart.
///
/// SAFETY: both ranges must be valid device memory, live until the copy
/// completes on `stream`.
unsafe fn scatter_copy(stream: &Stream, src: u64, dst: u64, width: usize, height: usize, pitch: usize) -> Result<()> {
    use cudarc::driver::sys as cs;
    let hs = stream.cu_stream() as cs::CUstream;
    let r = if pitch == width {
        unsafe { cs::cuMemcpyDtoDAsync_v2(dst, src, width * height, hs) }
    } else {
        let p = cs::CUDA_MEMCPY2D {
            srcXInBytes: 0,
            srcY: 0,
            srcMemoryType: cs::CUmemorytype::CU_MEMORYTYPE_DEVICE,
            srcHost: std::ptr::null(),
            srcDevice: src,
            srcArray: std::ptr::null_mut(),
            srcPitch: width,
            dstXInBytes: 0,
            dstY: 0,
            dstMemoryType: cs::CUmemorytype::CU_MEMORYTYPE_DEVICE,
            dstHost: std::ptr::null_mut(),
            dstDevice: dst,
            dstArray: std::ptr::null_mut(),
            dstPitch: pitch,
            WidthInBytes: width,
            Height: height,
        };
        unsafe { cs::cuMemcpy2DAsync_v2(&p, hs) }
    };
    ensure!(r == cs::CUresult::CUDA_SUCCESS, "device copy ({height} x {width} B, pitch {pitch}) failed: {r:?}");
    Ok(())
}

/// Returns the device memory pool's unused reserve (the freed upload
/// scratch, ~1 GiB) to the driver, so the engine's fit check sees it.
pub(super) fn trim_mem_pool() -> Result<()> {
    use cudarc::driver::sys as cs;
    unsafe {
        let mut dev: cs::CUdevice = 0;
        ensure!(cs::cuCtxGetDevice(&mut dev) == cs::CUresult::CUDA_SUCCESS, "cuCtxGetDevice failed");
        let mut pool: cs::CUmemoryPool = std::ptr::null_mut();
        ensure!(cs::cuDeviceGetMemPool(&mut pool, dev) == cs::CUresult::CUDA_SUCCESS, "cuDeviceGetMemPool failed");
        let r = cs::cuMemPoolTrimTo(pool, 0);
        ensure!(r == cs::CUresult::CUDA_SUCCESS, "cuMemPoolTrimTo failed: {r:?}");
    }
    Ok(())
}

fn bf16_to_f32(view: &TensorView) -> Result<Vec<f32>> {
    let d = view.data();
    Ok(match view.dtype() {
        Dtype::BF16 => d.chunks_exact(2).map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32()).collect(),
        Dtype::F32 => d.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
        other => bail!("expected BF16/F32, got {other:?}"),
    })
}

pub(super) struct Loader<'a> {
    files: &'a Files,
    views: HashMap<String, TensorView<'a>>,
    pub(super) stream: &'a Arc<Stream>,
    pub(super) jobs: Vec<Job>,
    pub(super) bytes: Bytes,
    /// Expert byte scatters per file, grouped into runs by `finish`.
    scatters: Vec<Vec<Scatter>>,
    /// Temporary device tensors, dropped after the upload has synced.
    pub(super) keep: Vec<Box<dyn std::any::Any>>,
}

impl<'a> Loader<'a> {
    pub(super) fn new(files: &'a Files, stream: &'a Arc<Stream>, want: impl Fn(&str) -> bool) -> Result<Self> {
        let mut views = HashMap::new();
        for (p, m) in files.paths.iter().zip(&files.maps) {
            let st = SafeTensors::deserialize(m).with_context(|| format!("failed to parse {}", p.display()))?;
            for (n, v) in st.tensors() {
                if want(&n) {
                    views.insert(n, v);
                }
            }
        }
        Ok(Self {
            files,
            views,
            stream,
            jobs: Vec::new(),
            bytes: Bytes::default(),
            scatters: vec![Vec::new(); files.maps.len()],
            keep: Vec::new(),
        })
    }

    pub(super) fn view(&self, name: &str, dtype: Dtype, shape: &[usize]) -> Result<&TensorView<'a>> {
        let v = self.views.get(name).with_context(|| format!("tensor `{name}` not found in checkpoint"))?;
        ensure!(
            v.dtype() == dtype && v.shape() == shape,
            "`{name}`: expected {dtype:?} {shape:?}, got {:?} {:?}",
            v.dtype(),
            v.shape()
        );
        Ok(v)
    }

    /// (file index, byte offset) of a view's data.
    pub(super) fn locate(&self, v: &TensorView) -> Result<(usize, u64)> {
        let a = v.data().as_ptr() as usize;
        self.files
            .maps
            .iter()
            .enumerate()
            .find(|(_, m)| a >= m.as_ptr() as usize && a + v.data().len() <= m.as_ptr() as usize + m.len())
            .map(|(i, m)| (i, (a - m.as_ptr() as usize) as u64))
            .context("tensor outside every checkpoint mmap")
    }

    /// An uninitialized device tensor (stream-ordered).
    pub(super) fn alloc<T: cutile::DType>(&mut self, shape: &[usize]) -> Result<D<T>> {
        let bytes = shape.iter().product::<usize>() * size_of::<T>();
        let ptr = unsafe { cutile::cuda_core::malloc_async(bytes, self.stream) }
            .map_err(|e| anyhow!("device alloc of {bytes} bytes failed: {e:?}"))?;
        let shape: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
        let mut strides = vec![1i32; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        Ok(Arc::new(unsafe { Tensor::from_raw_parts(ptr, bytes, self.stream.clone(), shape, strides) }))
    }

    /// A zero-filled device tensor.
    pub(super) fn zeros<T: cutile::DType>(&mut self, shape: &[usize]) -> Result<D<T>> {
        let t = self.alloc::<T>(shape)?;
        super::zero(self.stream, &t)?;
        Ok(t)
    }

    pub(super) fn upload<T: cutile::DType + DeviceCopy + Send + Sync + Clone + 'static>(
        &mut self,
        host: Vec<T>,
        shape: &[usize],
    ) -> Result<D<T>> {
        ensure!(host.len() == shape.iter().product::<usize>(), "upload {shape:?} of {}", host.len());
        let t = api::copy_host_vec_to_device(&Arc::new(host))
            .sync_on(self.stream)
            .map_err(|e| anyhow!("H2D copy failed: {e:?}"))?;
        Ok(Arc::new(t.reshape(shape).map_err(|e| anyhow!("reshape failed: {e:?}"))?))
    }

    /// A bf16 vector as f32, `+1` folded in if `plus_one` (zero-centred
    /// RMSNorm weights).
    pub(super) fn f32(&mut self, name: &str, len: usize, plus_one: bool) -> Result<D<f32>> {
        let mut v = bf16_to_f32(self.view(name, Dtype::BF16, &[len])?)?;
        if plus_one {
            v.iter_mut().for_each(|x| *x += 1.0);
        }
        self.bytes.f32 += len * 4;
        self.upload(v, &[len])
    }

    /// `nn.Conv1d` depthwise weight `[C, 1, 4]` → lag-major `[4, C]` f32:
    /// `lag[l][c] = w[c, 0, 3 - l]`.
    fn conv(&mut self, name: &str, channels: usize) -> Result<D<f32>> {
        let w = bf16_to_f32(self.view(name, Dtype::BF16, &[channels, 1, 4])?)?;
        let mut lag = vec![0f32; 4 * channels];
        for c in 0..channels {
            for l in 0..4 {
                lag[l * channels + c] = w[c * 4 + 3 - l];
            }
        }
        self.bytes.f32 += lag.len() * 4;
        self.upload(lag, &[4, channels])
    }

    /// f16 `[total_rows, cols]` from bf16 parts stacked in order (host
    /// conversion; rows past the parts are zero). Fails if a value
    /// overflows f16 (the Phase 0 inventory found none; values below the
    /// f16 normal range lose at most 3e-8).
    pub(super) fn f16_host(&mut self, parts: &[&str], total_rows: usize, cols: usize) -> Result<D<f16>> {
        let mut out = vec![f16::ZERO; total_rows * cols];
        let mut row = 0;
        for name in parts {
            let v = self.views.get(*name).with_context(|| format!("tensor `{name}` not found"))?;
            ensure!(
                v.dtype() == Dtype::BF16 && v.shape().len() == 2 && v.shape()[1] == cols,
                "`{name}`: {:?} {:?}, expected BF16 [_, {cols}]",
                v.dtype(),
                v.shape()
            );
            let rows = v.shape()[0];
            ensure!(row + rows <= total_rows, "f16 parts overflow {total_rows} rows");
            for (o, b) in out[row * cols..(row + rows) * cols].iter_mut().zip(v.data().chunks_exact(2)) {
                let x = bf16::from_le_bytes([b[0], b[1]]).to_f32();
                *o = f16::from_f32(x);
                ensure!(o.is_finite(), "`{name}`: {x} overflows f16");
            }
            row += rows;
        }
        self.bytes.f16 += out.len() * 2;
        self.upload(out, &[total_rows, cols])
    }

    /// A bf16 tensor converted to f16 on the device (`load_bf16_to_f16`).
    fn f16_dev(&mut self, name: &str, shape: &[usize]) -> Result<D<f16>> {
        let view = self.view(name, Dtype::BF16, shape)?;
        let (file, off) = self.locate(view)?;
        let n: usize = shape.iter().product();
        const BK: usize = 256;
        ensure!(n % BK == 0, "`{name}`: {n} values is not a multiple of {BK}");
        let out = self.alloc::<f16>(shape)?;
        let (o, stream) = (out.clone(), self.stream.clone());
        self.jobs.push(Job {
            file,
            off,
            len: n * 2,
            dst: Dst::Convert(Box::new(move |ctx, scratch| {
                const BR: usize = 16;
                let rows = n / BK;
                let x = unsafe { borrow::<bf16>(&stream, scratch, &[rows, BK]) };
                let ov = unsafe { borrow::<f16>(&stream, super::dptr(&o), &[rows, BK]) };
                unsafe {
                    load_bf16_to_f16(&ov, &x)
                        .generics(vec![BR.to_string(), BK.to_string()])
                        .grid((rows.div_ceil(BR) as u32, 1, 1))
                        .execute(ctx)
                }
                .map(|_| ())
                .map_err(kerr("load_bf16_to_f16"))
            })),
        });
        Ok(out)
    }

    /// Enqueues bf16 → Q8_0 of `name` (`[rows, cols]`) into rows
    /// `row0..row0 + rows` of `(q, s)`; `then` runs after the conversion
    /// (same stream).
    fn q8_job(&mut self, name: &str, cols: usize, q: &D<i8>, s: &D<f16>, row0: usize, then: Option<Convert>) -> Result<usize> {
        let v = self.views.get(name).with_context(|| format!("tensor `{name}` not found in checkpoint"))?;
        ensure!(
            v.dtype() == Dtype::BF16 && v.shape().len() == 2 && v.shape()[1] == cols,
            "`{name}`: {:?} {:?}, expected BF16 [_, {cols}]",
            v.dtype(),
            v.shape()
        );
        let rows = v.shape()[0];
        let (file, off) = self.locate(v)?;
        let (qc, sc, stream) = (q.clone(), s.clone(), self.stream.clone());
        self.jobs.push(Job {
            file,
            off,
            len: rows * cols * 2,
            dst: Dst::Convert(Box::new(move |ctx, scratch| {
                const BB: usize = 256;
                let nb = rows * cols / Q8_BLOCK;
                let x = unsafe { borrow::<bf16>(&stream, scratch, &[nb, Q8_BLOCK]) };
                let qv = unsafe { borrow::<i8>(&stream, super::dptr(&qc) + (row0 * cols) as u64, &[nb, Q8_BLOCK]) };
                let sv =
                    unsafe { borrow::<f16>(&stream, super::dptr(&sc) + (row0 * cols / Q8_BLOCK * 2) as u64, &[nb]) };
                unsafe {
                    load_bf16_to_q8(&qv, &sv, &x)
                        .generics(vec![BB.to_string()])
                        .grid((nb.div_ceil(BB) as u32, 1, 1))
                        .execute(ctx)
                }
                .map_err(kerr("load_bf16_to_q8"))?;
                match then {
                    Some(f) => f(ctx, scratch),
                    None => Ok(()),
                }
            })),
        });
        Ok(rows)
    }

    /// Q8_0 `[total_rows, cols]`: the parts' rows stacked in order, rows
    /// past them zero (`q = 0, s = 0`).
    pub(super) fn q8(&mut self, parts: &[&str], total_rows: usize, cols: usize, head: bool) -> Result<Q8Weight> {
        ensure!(cols % Q8_BLOCK == 0, "q8 cols {cols}");
        let pad = {
            let sum: usize = parts.iter().map(|n| self.views.get(*n).map_or(0, |v| v.shape()[0])).sum();
            sum < total_rows
        };
        let (q, s) = if pad {
            (self.zeros::<i8>(&[total_rows, cols])?, self.zeros::<f16>(&[total_rows, cols / Q8_BLOCK])?)
        } else {
            (self.alloc::<i8>(&[total_rows, cols])?, self.alloc::<f16>(&[total_rows, cols / Q8_BLOCK])?)
        };
        let mut row = 0;
        for name in parts {
            row += self.q8_job(name, cols, &q, &s, row, None)?;
            ensure!(row <= total_rows, "q8 parts overflow {total_rows} rows");
        }
        let b = total_rows * (cols + cols / Q8_BLOCK * 2);
        if head { self.bytes.lm_head += b } else { self.bytes.q8 += b }
        Ok(Q8Weight { q, s, rows: total_rows, cols })
    }

    /// Q8_0 `[2 * rows, cols]` with rows interleaved (gate_i, up_i): both
    /// are converted into a temporary `[gate; up]` and then interleaved by
    /// two strided device copies, attached to whichever conversion the
    /// (file-ordered) upload runs last.
    pub(super) fn q8_interleaved(&mut self, gate: &str, up: &str, rows: usize, cols: usize) -> Result<Q8Weight> {
        let q = self.alloc::<i8>(&[2 * rows, cols])?;
        let s = self.alloc::<f16>(&[2 * rows, cols / Q8_BLOCK])?;
        let tq = self.alloc::<i8>(&[2 * rows, cols])?;
        let ts = self.alloc::<f16>(&[2 * rows, cols / Q8_BLOCK])?;
        let lg = self.locate(self.view(gate, Dtype::BF16, &[rows, cols])?)?;
        let lu = self.locate(self.view(up, Dtype::BF16, &[rows, cols])?)?;
        let (qd, sd, tqd, tsd, stream) =
            (super::dptr(&q), super::dptr(&s), super::dptr(&tq), super::dptr(&ts), self.stream.clone());
        let interleave: Convert = Box::new(move |_ctx, _scratch| {
            let (qw, sw) = (cols, cols / Q8_BLOCK * 2);
            for (half, (qo, so)) in [(0usize, (0usize, 0usize)), (1, (rows * qw, rows * sw))] {
                unsafe {
                    scatter_copy(&stream, tqd + qo as u64, qd + (half * qw) as u64, qw, rows, 2 * qw)?;
                    scatter_copy(&stream, tsd + so as u64, sd + (half * sw) as u64, sw, rows, 2 * sw)?;
                }
            }
            Ok(())
        });
        let (first, last, last_row0, first_row0) = if lg < lu { (gate, up, rows, 0) } else { (up, gate, 0, rows) };
        self.q8_job(first, cols, &tq, &ts, first_row0, None)?;
        self.q8_job(last, cols, &tq, &ts, last_row0, Some(interleave))?;
        self.keep.push(Box::new((tq, ts)));
        self.bytes.q8 += 2 * rows * (cols + cols / Q8_BLOCK * 2);
        Ok(Q8Weight { q, s, rows: 2 * rows, cols })
    }

    pub(super) fn hc(&mut self, pre: &str, inject: bool) -> Result<HcWeights> {
        let norm = self.f32(&format!("{pre}.hc_norm.weight"), RESID, true)?;
        let down = format!("{pre}.input_mix_weight_down.weight");
        let inj = format!("{pre}.block_inject_weight.weight");
        self.view(&down, Dtype::BF16, &[HC_RANK, RESID])?;
        let parts: Vec<&str> = if inject {
            self.view(&inj, Dtype::BF16, &[HC, RESID])?;
            vec![down.as_str(), inj.as_str()]
        } else {
            vec![down.as_str()]
        };
        let down_inject = self.q8(&parts, HC_DI_ROWS, RESID, false)?;
        let upn = format!("{pre}.input_mix_weight_up.weight");
        self.view(&upn, Dtype::BF16, &[RESID, HC_RANK])?;
        let up = self.q8(&[&upn], RESID, HC_RANK, false)?;
        Ok(HcWeights { norm, down_inject, up })
    }

    fn gdn(&mut self, lp: &str) -> Result<GdnWeights> {
        let a = format!("{lp}.linear_attn");
        let names = [
            (format!("{a}.in_proj_qkv.weight"), GDN_QKV),
            (format!("{a}.in_proj_z.weight"), GDN_Z),
            (format!("{a}.in_proj_b.weight"), GDN_V_HEADS),
            (format!("{a}.in_proj_a.weight"), GDN_V_HEADS),
        ];
        for (n, r) in &names {
            self.view(n, Dtype::BF16, &[*r, HIDDEN])?;
        }
        let parts: Vec<&str> = names.iter().map(|n| n.0.as_str()).collect();
        let proj = self.q8(&parts, GDN_PROJ_ROWS, HIDDEN, false)?;
        let on = format!("{a}.out_proj.weight");
        self.view(&on, Dtype::BF16, &[HIDDEN, GDN_Z])?;
        Ok(GdnWeights {
            proj,
            conv: self.conv(&format!("{a}.conv1d.weight"), GDN_QKV)?,
            a_log: self.f32(&format!("{a}.A_log"), GDN_V_HEADS, false)?,
            dt_bias: self.f32(&format!("{a}.dt_bias"), GDN_V_HEADS, false)?,
            norm: self.f32(&format!("{a}.norm.weight"), GDN_DV, false)?,
            out_proj: self.q8(&[&on], HIDDEN, GDN_Z, false)?,
        })
    }

    pub(super) fn qsa(&mut self, lp: &str) -> Result<QsaWeights> {
        let a = format!("{lp}.self_attn");
        let names = [
            (format!("{a}.q_proj.weight"), 2 * NUM_HEADS * HEAD_DIM),
            (format!("{a}.k_proj.weight"), NUM_KV_HEADS * HEAD_DIM),
            (format!("{a}.v_proj.weight"), NUM_KV_HEADS * HEAD_DIM),
        ];
        for (n, r) in &names {
            self.view(n, Dtype::BF16, &[*r, HIDDEN])?;
        }
        let parts: Vec<&str> = names.iter().map(|n| n.0.as_str()).collect();
        let proj = self.q8(&parts, QSA_PROJ_ROWS, HIDDEN, false)?;
        let on = format!("{a}.o_proj.weight");
        self.view(&on, Dtype::BF16, &[HIDDEN, NUM_HEADS * HEAD_DIM])?;
        let idx = format!("{a}.indexer.index_qk_proj.weight");
        self.view(&idx, Dtype::BF16, &[IDX_PROJ_ROWS, HIDDEN])?;
        Ok(QsaWeights {
            proj,
            q_norm: self.f32(&format!("{a}.q_norm.weight"), HEAD_DIM, true)?,
            k_norm: self.f32(&format!("{a}.k_norm.weight"), HEAD_DIM, true)?,
            indexer: self.f16_host(&[&idx], IDX_PROJ_ROWS, HIDDEN)?,
            iq_norm: self.f32(&format!("{a}.indexer.q_layernorm.weight"), IDX_DIM, true)?,
            ik_norm: self.f32(&format!("{a}.indexer.k_layernorm.weight"), IDX_DIM, true)?,
            o_proj: self.q8(&[&on], HIDDEN, NUM_HEADS * HEAD_DIM, false)?,
        })
    }

    /// Records the scatter of one raw tensor into `dst` (rows `pitch` apart).
    fn scatter(&mut self, name: &str, dtype: Dtype, shape: &[usize], dst: u64, pitch: usize) -> Result<()> {
        let v = self.view(name, dtype, shape)?;
        let (file, off) = self.locate(v)?;
        let height = shape[0];
        let width = v.data().len() / height;
        self.scatters[file].push(Scatter { off, dst, width, height, pitch: pitch.max(width) });
        Ok(())
    }

    pub(super) fn scalar(&self, name: &str) -> Result<f32> {
        let v = self.view(name, Dtype::F32, &[])?;
        Ok(f32::from_le_bytes(v.data()[..4].try_into()?))
    }

    fn experts(&mut self, lp: &str) -> Result<Nvfp4Experts> {
        let rows13 = NUM_EXPERTS * 2 * MOE_INTER;
        let rows2 = NUM_EXPERTS * HIDDEN;
        let w13 = self.alloc::<f4e2m1fnx2>(&[rows13, HIDDEN / 2])?;
        let s13 = self.alloc::<f8e4m3fn>(&[rows13, HIDDEN / 16])?;
        let w2 = self.alloc::<f4e2m1fnx2>(&[rows2, MOE_INTER / 2])?;
        let s2 = self.alloc::<f8e4m3fn>(&[rows2, MOE_INTER / 16])?;
        let (pw13, ps13, pw2, ps2) = (super::dptr(&w13), super::dptr(&s13), super::dptr(&w2), super::dptr(&s2));
        let (wrow13, srow13) = (HIDDEN / 2, HIDDEN / 16);
        let (wrow2, srow2) = (MOE_INTER / 2, MOE_INTER / 16);
        let mut g13 = Vec::with_capacity(2 * NUM_EXPERTS);
        let mut g2 = Vec::with_capacity(NUM_EXPERTS);
        for e in 0..NUM_EXPERTS {
            let ep = format!("{lp}.mlp.experts.{e}");
            let r0 = e * 2 * MOE_INTER;
            for (half, g) in ["gate_proj", "up_proj"].iter().enumerate() {
                let r = (r0 + half) as u64;
                self.scatter(&format!("{ep}.{g}.weight"), Dtype::U8, &[MOE_INTER, wrow13], pw13 + r * wrow13 as u64, 2 * wrow13)?;
                self.scatter(
                    &format!("{ep}.{g}.weight_scale"),
                    Dtype::F8_E4M3,
                    &[MOE_INTER, srow13],
                    ps13 + r * srow13 as u64,
                    2 * srow13,
                )?;
                g13.push(self.scalar(&format!("{ep}.{g}.weight_scale_2"))?);
            }
            let r = (e * HIDDEN) as u64;
            self.scatter(&format!("{ep}.down_proj.weight"), Dtype::U8, &[HIDDEN, wrow2], pw2 + r * wrow2 as u64, wrow2)?;
            self.scatter(
                &format!("{ep}.down_proj.weight_scale"),
                Dtype::F8_E4M3,
                &[HIDDEN, srow2],
                ps2 + r * srow2 as u64,
                srow2,
            )?;
            g2.push(self.scalar(&format!("{ep}.down_proj.weight_scale_2"))?);
        }
        self.bytes.experts += rows13 * (wrow13 + srow13) + rows2 * (wrow2 + srow2) + (g13.len() + g2.len()) * 4;
        Ok(Nvfp4Experts {
            w13,
            s13,
            g13: self.upload(g13, &[NUM_EXPERTS, 2])?,
            w2,
            s2,
            g2: self.upload(g2, &[NUM_EXPERTS])?,
        })
    }

    fn moe(&mut self, lp: &str) -> Result<MoeWeights> {
        let gate = format!("{lp}.mlp.gate.weight");
        let sg = format!("{lp}.mlp.shared_expert_gate.weight");
        self.view(&gate, Dtype::BF16, &[NUM_EXPERTS, HIDDEN])?;
        self.view(&sg, Dtype::BF16, &[1, HIDDEN])?;
        let router = self.f16_host(&[&gate, &sg], ROUTER_ROWS, HIDDEN)?;
        let experts = self.experts(lp)?;
        let s = format!("{lp}.mlp.shared_expert");
        let shared_gate_up =
            self.q8_interleaved(&format!("{s}.gate_proj.weight"), &format!("{s}.up_proj.weight"), SHARED_INTER, HIDDEN)?;
        let dn = format!("{s}.down_proj.weight");
        self.view(&dn, Dtype::BF16, &[HIDDEN, SHARED_INTER])?;
        let shared_down = self.q8(&[&dn], HIDDEN, SHARED_INTER, false)?;
        Ok(MoeWeights { router, experts, shared_gate_up, shared_down })
    }

    fn ple(&mut self, lp: &str) -> Result<PleWeights> {
        let p = format!("{lp}.ple");
        Ok(PleWeights {
            key: self.f16_dev_counted(&format!("{p}.key_proj.weight"), &[RESID, PLE_DIM])?,
            value: self.f16_dev_counted(&format!("{p}.value_proj.weight"), &[HIDDEN, PLE_DIM])?,
            norm_key: self.f32(&format!("{p}.norm_key.weight"), RESID, true)?,
            norm_query: self.f32(&format!("{p}.norm_query.weight"), RESID, true)?,
            norm_conv: self.f32(&format!("{p}.norm_conv.weight"), RESID, true)?,
            conv: self.conv(&format!("{p}.conv1d.weight"), RESID)?,
        })
    }

    fn f16_dev_counted(&mut self, name: &str, shape: &[usize]) -> Result<D<f16>> {
        self.bytes.f16 += shape.iter().product::<usize>() * 2;
        self.f16_dev(name, shape)
    }

    fn layer(&mut self, cfg: &Qwen4Config, l: usize) -> Result<LayerWeights> {
        let lp = format!("{P}.layers.{l}");
        let attn_hc = self.hc(&format!("{lp}.attn_hyper_connection"), true)?;
        let mixer = if cfg.is_qsa(l) { Mixer::Qsa(self.qsa(&lp)?) } else { Mixer::Gdn(self.gdn(&lp)?) };
        let mlp_hc = self.hc(&format!("{lp}.mlp_hyper_connection"), true)?;
        let moe = self.moe(&lp)?;
        let ple = if l == PLE_LAYER { Some(self.ple(&lp)?) } else { None };
        Ok(LayerWeights { attn_hc, mixer, mlp_hc, moe, ple })
    }

    fn head(&mut self) -> Result<(D<f16>, HcWeights, Q8Weight)> {
        let embed = self.f16_dev(&format!("{P}.embed_tokens.weight"), &[VOCAB, HIDDEN])?;
        self.bytes.embed += VOCAB * HIDDEN * 2;
        let final_hc = self.hc(&format!("{P}.hyper_connection_mixer"), false)?;
        self.view("lm_head.weight", Dtype::BF16, &[VOCAB, HIDDEN])?;
        let lm_head = self.q8(&["lm_head.weight"], VOCAB, HIDDEN, true)?;
        Ok((embed, final_hc, lm_head))
    }

    /// Groups the expert scatters into file runs, adds their jobs, runs the
    /// upload and frees the temporaries.
    pub(super) fn finish(mut self, what: &str, t0: Instant) -> Result<Bytes> {
        let stream = self.stream.clone();
        let mut runs = 0usize;
        let mut run_bytes = 0u64;
        for (file, mut sc) in std::mem::take(&mut self.scatters).into_iter().enumerate() {
            sc.sort_by_key(|s| s.off);
            let mut i = 0;
            while i < sc.len() {
                let start = sc[i].off;
                let mut end = start + sc[i].len();
                let mut j = i + 1;
                while j < sc.len() && sc[j].off <= end + RUN_GAP && sc[j].off + sc[j].len() - start <= RUN_MAX {
                    end = end.max(sc[j].off + sc[j].len());
                    j += 1;
                }
                let items: Vec<Scatter> = sc[i..j].to_vec();
                let st = stream.clone();
                self.jobs.push(Job {
                    file,
                    off: start,
                    len: (end - start) as usize,
                    dst: Dst::Convert(Box::new(move |_ctx, scratch| {
                        for s in &items {
                            unsafe { scatter_copy(&st, scratch + (s.off - start), s.dst, s.width, s.height, s.pitch)? };
                        }
                        Ok(())
                    })),
                });
                runs += 1;
                run_bytes += end - start;
                i = j;
            }
        }
        let t_plan = t0.elapsed().as_secs_f64();
        let njobs = self.jobs.len();
        let jobs = std::mem::take(&mut self.jobs);
        let st = upload::run(&self.files.paths, jobs, &stream)?;
        // `run` synced the stream: the temporaries are no longer read.
        self.keep.clear();
        stream.synchronize().map_err(|e| anyhow!("stream sync: {e:?}"))?;
        trim_mem_pool()?;
        let gib = |b: f64| b / (1u64 << 30) as f64;
        let b = &self.bytes;
        eprintln!(
            "qwen4: {what}: {:.2} GiB on the device in {:.2}s (plan {t_plan:.2}s; stream {:.2} GiB in {njobs} jobs, \
             {runs} expert runs of {:.2} GiB: read {:.2}s, wait {:.2}s, convert {:.2}s, sync {:.2}s)",
            gib(b.total() as f64),
            t0.elapsed().as_secs_f64(),
            gib(st.bytes as f64),
            gib(run_bytes as f64),
            st.read_s,
            st.wait_s,
            st.convert_s,
            st.sync_s,
        );
        eprintln!(
            "qwen4: {what}: experts {:.2} GiB, dense Q8_0 {:.2}, lm_head {:.2}, embed {:.2}, f16 {:.3}, f32 {:.3}",
            gib(b.experts as f64),
            gib(b.q8 as f64),
            gib(b.lm_head as f64),
            gib(b.embed as f64),
            gib(b.f16 as f64),
            gib(b.f32 as f64),
        );
        Ok(std::mem::take(&mut self.bytes))
    }
}

/// Tensors a load needs (`layer`: one layer only, `head`: the global ones).
fn wanted(name: &str, layer: Option<usize>, head: bool) -> bool {
    if name.starts_with("mtp.") || name.starts_with("model.visual.") || name.contains(".ngram_embedding.") {
        return false;
    }
    let lp = format!("{P}.layers.");
    match name.strip_prefix(&lp) {
        Some(rest) => {
            let l: Option<usize> = rest.split('.').next().and_then(|s| s.parse().ok());
            layer.is_none() || l == layer
        }
        None => head,
    }
}

/// Loads every text-decoder weight (RESEARCH §4 names, prefix
/// `model.language_model.`) onto `stream`'s device. Owner: E.
pub fn load(model_dir: &Path, cfg: &Qwen4Config, stream: &Arc<Stream>) -> Result<ModelWeights> {
    let t0 = Instant::now();
    super::memlog::mark("weights start");
    let files = Files::open(model_dir)?;
    let mut ld = Loader::new(&files, stream, |n| wanted(n, None, true))?;
    let (embed, final_hc, lm_head) = ld.head()?;
    let layers = (0..LAYERS).map(|l| ld.layer(cfg, l)).collect::<Result<Vec<_>>>()?;
    let bytes = ld.finish("model", t0)?.total();
    super::memlog::set_weights_bytes(bytes);
    super::memlog::mark("weights done");
    Ok(ModelWeights { embed, layers, final_hc, lm_head, bytes })
}

/// One decoder layer's weights (G2 tests load single layers). Owner: E.
pub fn load_layer(model_dir: &Path, cfg: &Qwen4Config, layer: usize, stream: &Arc<Stream>) -> Result<LayerWeights> {
    ensure!(layer < LAYERS, "layer {layer} out of range");
    let t0 = Instant::now();
    let files = Files::open(model_dir)?;
    let mut ld = Loader::new(&files, stream, |n| wanted(n, Some(layer), false))?;
    let w = ld.layer(cfg, layer)?;
    ld.finish(&format!("layer {layer}"), t0)?;
    Ok(w)
}

/// The final mixer, embedding and lm_head alone (tests). Owner: E.
pub fn load_head(model_dir: &Path, cfg: &Qwen4Config, stream: &Arc<Stream>) -> Result<(D<f16>, HcWeights, Q8Weight)> {
    let _ = cfg;
    let t0 = Instant::now();
    let files = Files::open(model_dir)?;
    let mut ld = Loader::new(&files, stream, |n| wanted(n, Some(usize::MAX), true))?;
    let h = ld.head()?;
    ld.finish("head", t0)?;
    Ok(h)
}
