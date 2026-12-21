//! Text weights on the device, all in the checkpoint's native NVFP4 layout. Owner: CORE.
//!
//! # Layout contract
//! - Every projection is an [`NvLinear`]: packed E2M1 codes `[n, k/2]` (byte `j` of a row = elements `2j` (low nibble)
//!   and `2j + 1`), e4m3 block scales `[n, k/16]`, and per original projection a [`Part`] with its row range,
//!   `weight_scale_2` and (MLP only) `input_scale`. Value = `code * scale * weight_scale_2`. Codes and scales are the
//!   raw checkpoint bytes, contiguous and row-major, each in its own allocation (>= 256-byte aligned; rows are
//!   multiples of 256 bytes of codes and 32 bytes of scales), usable by `dense_fp4::gemm_nvfp4` (block-scaled MMA),
//!   by `nemotron_decision::dequant::nvfp4_to_f16` (staged f16) and by a row-major SIMT GEMV.
//! - Fused rows: `qkvg` = q `0..4096` | k `4096..4352` | v `4352..4608` | gate `4608..8704`; `gate_up` = gate
//!   `0..19968` | up `19968..39936`. Fusion never merges scales: when every part has the same `weight_scale_2`
//!   [`NvLinear::uniform_scale`] returns it; otherwise callers run per [`NvLinear::scale_runs`] entry. In the
//!   published checkpoint every fused group is uniform.
//! - Sandwich norm weights are f32 `[HIDDEN]` with the `+1` of the reference's centered RMSNorm already folded in;
//!   `final_norm` is the plain (uncentered, signed) weight, see [`FINAL_NORM_ADD`].
//!
//! Loading copies shards 1-4 through `inkling::upload` (pinned staging, O_DIRECT / page cache); the vision shard is
//! not touched. `GROUT_MEMLOG=1` prints the accounting.

use super::config::*;
use super::trellis::{PackedTrellisReader, PackedTrellisWeight};
use crate::dense_fp4::Nvfp4Weight;
use crate::inkling::upload::{self, Dst, Job};
use crate::nemotron_decision::weights::Checkpoint;
use crate::qwen4::memlog;
use anyhow::{Context, Result, anyhow, ensure};
use cutile::cuda_async::device_operation::DeviceOp;
use cutile::cuda_core::Stream;
use cutile::tensor::Tensor;
use safetensors::Dtype;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Added to `language_model.norm.weight` at load: 0 (uncentered, as in the reference; its weights have mean ~ -0.01 and
/// both signs, so their mean says nothing about centering). The per-layer sandwich norms get 1.
pub const FINAL_NORM_ADD: f32 = 0.0;

pub(crate) fn dptr<T: cutile::DType>(t: &Tensor<T>) -> u64 {
    t.device_pointer().cu_deviceptr()
}

/// One original projection inside a fused [`NvLinear`].
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    pub name: &'static str,
    /// Rows of the fused weight (= output columns).
    pub rows: Range<usize>,
    pub weight_scale_2: f32,
    /// Static activation scale (MLP projections only).
    pub input_scale: Option<f32>,
}

/// An NVFP4 projection `[n, k]` (`y = W x`), possibly several fused by rows.
pub struct NvLinear {
    pub n: usize,
    pub k: usize,
    pub w: Nvfp4Weight,
    /// In row order, covering `0..n`.
    pub parts: Vec<Part>,
}

impl NvLinear {
    /// The `weight_scale_2` shared by all parts (bit-equal), if it is.
    pub fn uniform_scale(&self) -> Option<f32> {
        let r = self.scale_runs();
        (r.len() == 1).then(|| r[0].1)
    }

    /// The static `input_scale` shared by all parts, if it is.
    pub fn uniform_input_scale(&self) -> Option<f32> {
        let s = self.parts[0].input_scale?;
        self.parts.iter().all(|p| p.input_scale.is_some_and(|x| x.to_bits() == s.to_bits())).then_some(s)
    }

    /// Maximal row runs with one `weight_scale_2`: one entry when uniform.
    pub fn scale_runs(&self) -> Vec<(Range<usize>, f32)> {
        scale_runs(&self.parts)
    }

    /// Device pointer of the packed codes (row stride `k / 2` bytes).
    pub fn codes_ptr(&self) -> u64 {
        dptr(&self.w.codes)
    }

    /// Device pointer of the e4m3 block scales (row stride `k / 16` bytes).
    pub fn scales_ptr(&self) -> u64 {
        dptr(&self.w.scales)
    }

    /// Views of rows `r`.
    ///
    /// # Safety
    /// `self` must outlive every use of the returned view.
    pub unsafe fn rows(&self, r: Range<usize>) -> Nvfp4Weight {
        assert!(r.start < r.end && r.end <= self.n, "rows {r:?} of {}", self.n);
        let (n, k) = (r.len(), self.k);
        let ctx = self.w.codes.context();
        let dims = |d: usize| (vec![n as i32, d as i32], vec![d as i32, 1]);
        let ((cs, ct), (ss, st)) = (dims(k / 2), dims(k / 16));
        unsafe {
            Nvfp4Weight {
                codes: Tensor::borrow_raw_parts(self.codes_ptr() + (r.start * k / 2) as u64, ctx.clone(), cs, ct),
                scales: Tensor::borrow_raw_parts(self.scales_ptr() + (r.start * k / 16) as u64, ctx.clone(), ss, st),
                n,
                k,
            }
        }
    }

    pub fn bytes(&self) -> usize {
        self.n * self.k / 2 + self.n * self.k / 16
    }
}

pub fn scale_runs(parts: &[Part]) -> Vec<(Range<usize>, f32)> {
    let mut v: Vec<(Range<usize>, f32)> = Vec::new();
    for p in parts {
        match v.last_mut() {
            Some((r, s)) if s.to_bits() == p.weight_scale_2.to_bits() && r.end == p.rows.start => r.end = p.rows.end,
            _ => v.push((p.rows.clone(), p.weight_scale_2)),
        }
    }
    v
}

/// An MLP projection: the checkpoint's NVFP4, or a packed `3inst` trellis weight that replaces it
/// ([`LoadOptions::trellis_mlp`]).
pub enum MlpWeight {
    Nvfp4(NvLinear),
    Trellis(PackedTrellisWeight),
}

impl MlpWeight {
    pub fn bytes(&self) -> usize {
        match self {
            Self::Nvfp4(w) => w.bytes(),
            Self::Trellis(w) => w.byte_len(),
        }
    }

    pub fn nvfp4(&self) -> Option<&NvLinear> {
        match self {
            Self::Nvfp4(w) => Some(w),
            Self::Trellis(_) => None,
        }
    }
}

/// One decoder layer. All norm weights have the `+1` folded in.
pub struct LayerWeights {
    /// Checkpoint layer number (a subset load keeps the real numbers).
    pub index: usize,
    /// `input_layernorm` (eps 1e-5).
    pub pre_attn: Arc<Tensor<f32>>,
    /// q | k | v | gate `[QKVG_ROWS, HIDDEN]`.
    pub qkvg: NvLinear,
    /// `[HIDDEN, Q_WIDTH]`.
    pub o: NvLinear,
    /// `post_attention_layernorm` (eps 1e-8).
    pub post_attn: Arc<Tensor<f32>>,
    /// `pre_feedforward_layernorm` (eps 1e-5).
    pub pre_ff: Arc<Tensor<f32>>,
    /// gate | up `[2 * INTER, HIDDEN]`.
    pub gate_up: MlpWeight,
    /// `[HIDDEN, INTER]`.
    pub down: MlpWeight,
    /// `post_feedforward_layernorm` (eps 1e-8).
    pub post_ff: Arc<Tensor<f32>>,
}

impl LayerWeights {
    pub fn global(&self) -> bool {
        is_global(self.index)
    }
}

pub struct GlimmerWeights {
    pub cfg: GlimmerConfig,
    /// `[VOCAB, HIDDEN]`.
    pub embed: NvLinear,
    pub layers: Vec<LayerWeights>,
    /// `model.language_model.norm`, no `+1` (eps 1e-5).
    pub final_norm: Arc<Tensor<f32>>,
    /// `[VOCAB, HIDDEN]`.
    pub lm_head: NvLinear,
    pub stats: LoadStats,
}

#[derive(Clone, Debug, Default)]
pub struct LoadStats {
    pub seconds: f64,
    pub read_bytes: u64,
    pub mlp_bytes: usize,
    pub attn_bytes: usize,
    pub embed_bytes: usize,
    pub head_bytes: usize,
    pub norm_bytes: usize,
}

impl LoadStats {
    pub fn device_bytes(&self) -> usize {
        self.mlp_bytes + self.attn_bytes + self.embed_bytes + self.head_bytes + self.norm_bytes
    }

    pub fn summary(&self) -> String {
        let g = |b: usize| b as f64 / (1u64 << 30) as f64;
        format!(
            "glimmer weights: {:.2} GiB device (mlp {:.2} + attn {:.2} + embed {:.2} + lm_head {:.2} + norms {:.4}); read {:.2} GB in {:.1} s",
            g(self.device_bytes()),
            g(self.mlp_bytes),
            g(self.attn_bytes),
            g(self.embed_bytes),
            g(self.head_bytes),
            g(self.norm_bytes),
            self.read_bytes as f64 / 1e9,
            self.seconds
        )
    }
}

#[derive(Clone, Debug, Default)]
pub struct LoadOptions {
    /// Layers to load (tests); default all.
    pub layers: Option<Range<usize>>,
    /// A trellis file (`examples/glimmer_trellis --quantize-all`, then `--pack`) whose MLPs replace the checkpoint's, which are then
    /// not loaded. Needs the cuda-oxide kernels.
    pub trellis_mlp: Option<PathBuf>,
}

/// An uninitialized contiguous device tensor (stream-ordered allocation).
pub(crate) fn alloc<T: cutile::DType>(stream: &Arc<Stream>, shape: &[usize]) -> Result<Tensor<T>> {
    let bytes = shape.iter().product::<usize>() * size_of::<T>();
    let ptr = unsafe { cutile::cuda_core::malloc_async(bytes, stream) }
        .map_err(|e| anyhow!("device alloc of {bytes} bytes failed: {e:?}"))?;
    let shape: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
    let mut strides = vec![1i32; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    Ok(unsafe { Tensor::from_raw_parts(ptr, bytes, stream.clone(), shape, strides) })
}

/// A device copy of `data` (synchronous), e.g. embedding override rows.
pub fn upload_f32(stream: &Arc<Stream>, data: &[f32], shape: &[usize]) -> Result<Tensor<f32>> {
    ensure!(data.len() == shape.iter().product::<usize>(), "upload of {} values as {shape:?}", data.len());
    let t = alloc::<f32>(stream, shape)?;
    unsafe { cutile::cuda_core::memcpy_htod_async(dptr(&t), data.as_ptr(), data.len(), stream) }.map_err(|e| anyhow!("H2D copy: {e:?}"))?;
    stream.synchronize().map_err(|e| anyhow!("stream sync: {e:?}"))?;
    Ok(t)
}

/// Plans the uploads of NVFP4 projections of one checkpoint (also usable for the drafter's).
pub struct Planner<'a> {
    pub ck: &'a Checkpoint,
    pub stream: &'a Arc<Stream>,
    jobs: Vec<Job>,
    /// Files read besides the checkpoint's.
    extra: Vec<PathBuf>,
}

impl<'a> Planner<'a> {
    pub fn new(ck: &'a Checkpoint, stream: &'a Arc<Stream>) -> Self {
        Self { ck, stream, jobs: Vec::new(), extra: Vec::new() }
    }

    /// Queues the bytes `off..off + len` of another file for device address `dst`.
    pub fn read_file(&mut self, path: &Path, off: u64, len: usize, dst: u64) {
        let i = self.extra.iter().position(|p| p == path).unwrap_or_else(|| {
            self.extra.push(path.into());
            self.extra.len() - 1
        });
        self.jobs.push(Job { file: self.ck.paths.len() + i, off, len, dst: Dst::Device(dst) });
    }

    /// Allocates the fusion of `subs` (`(name, module, rows)`) and queues its uploads. `act`: the modules carry a
    /// static `input_scale`.
    pub fn linear(&mut self, subs: &[(&'static str, String, usize)], k: usize, act: bool) -> Result<NvLinear> {
        let n: usize = subs.iter().map(|s| s.2).sum();
        ensure!(k % 128 == 0, "K = {k} is not a multiple of 128");
        let w = Nvfp4Weight { codes: alloc(self.stream, &[n, k / 2])?, scales: alloc(self.stream, &[n, k / 16])?, n, k };
        let mut parts = Vec::new();
        let mut r0 = 0;
        for (name, module, rows) in subs {
            let rows = *rows;
            let c = self.ck.expect(&format!("{module}.weight"), Dtype::U8, &[rows, k / 2])?;
            let s = self.ck.expect(&format!("{module}.weight_scale"), Dtype::F8_E4M3, &[rows, k / 16])?;
            for (i, base, rb) in [(c, dptr(&w.codes), k / 2), (s, dptr(&w.scales), k / 16)] {
                self.jobs.push(Job { file: i.file, off: i.off as u64, len: i.len, dst: Dst::Device(base + (r0 * rb) as u64) });
            }
            let positive = |t: &str| -> Result<f32> {
                let v = self.ck.scalar_f32(&format!("{module}.{t}"))?;
                ensure!(v.is_finite() && v > 0.0, "`{module}.{t}` = {v} must be finite and positive");
                Ok(v)
            };
            let input_scale = if act { Some(positive("input_scale")?) } else { None };
            parts.push(Part { name, rows: r0..r0 + rows, weight_scale_2: positive("weight_scale_2")?, input_scale });
            r0 += rows;
        }
        Ok(NvLinear { n, k, w, parts })
    }

    /// A BF16 vector as f32 on the device, plus `add`.
    pub fn norm(&self, name: &str, len: usize, add: f32) -> Result<Arc<Tensor<f32>>> {
        let v: Vec<f32> = self.ck.bf16_vec(name, len)?.into_iter().map(|x| x + add).collect();
        ensure!(v.iter().all(|x| x.is_finite()), "`{name}` has non-finite values");
        let t = cutile::api::copy_host_vec_to_device(&Arc::new(v))
            .sync_on(self.stream)
            .map_err(|e| anyhow!("H2D copy of `{name}` failed: {e:?}"))?;
        use cutile::tensor::Reshape;
        Ok(Arc::new(t.reshape(&[len]).map_err(|e| anyhow!("reshape failed: {e:?}"))?))
    }

    /// Runs the queued uploads; returns the bytes read.
    pub fn run(self) -> Result<u64> {
        let files = [&self.ck.paths[..], &self.extra].concat();
        Ok(upload::run(&files, self.jobs, self.stream)?.bytes)
    }
}

pub fn load(dir: &Path, stream: &Arc<Stream>) -> Result<GlimmerWeights> {
    load_with(dir, stream, &LoadOptions::default())
}

pub fn load_with(dir: &Path, stream: &Arc<Stream>, opts: &LoadOptions) -> Result<GlimmerWeights> {
    let t0 = Instant::now();
    memlog::mark("weights start");
    let cfg = GlimmerConfig::load(dir)?;
    let ck = Checkpoint::open(dir)?;
    let range = opts.layers.clone().unwrap_or(0..LAYERS);
    ensure!(range.end <= LAYERS, "layer range {range:?} past {LAYERS} layers");
    let mut pl = Planner::new(&ck, stream);
    let lm = "model.language_model";
    let embed = pl.linear(&[("embed", format!("{lm}.embed_tokens"), VOCAB)], HIDDEN, false)?;
    let lm_head = pl.linear(&[("lm_head", "lm_head".into(), VOCAB)], HIDDEN, false)?;
    let final_norm = pl.norm(&format!("{lm}.norm.weight"), HIDDEN, FINAL_NORM_ADD)?;
    let mut layers = Vec::new();
    let mut trellis = opts.trellis_mlp.as_deref().map(PackedTrellisReader::open).transpose()?;
    if let Some(t) = &trellis {
        ensure!(super::simt_gemv::simt_on(), "trellis MLPs need the cuda-oxide kernels (no PTX, or GROUT_GLIMMER_SIMT=0)");
        ensure!(range.start == 0 && range.end <= t.layers, "trellis file with {} layers for layers {range:?}", t.layers);
    }
    for l in range {
        let p = format!("{lm}.layers.{l}");
        let a = |s: &str| format!("{p}.self_attn.{s}_proj");
        let m = |s: &str| format!("{p}.mlp.{s}_proj");
        let qkvg = pl.linear(&[("q", a("q"), Q_WIDTH), ("k", a("k"), KV_WIDTH), ("v", a("v"), KV_WIDTH), ("gate", a("gate"), Q_WIDTH)], HIDDEN, false)?;
        let o = pl.linear(&[("o", a("o"), HIDDEN)], Q_WIDTH, false)?;
        let (gate_up, down) = match &mut trellis {
            Some(t) => {
                let gate_up = t.next(&mut pl, 2 * INTER, HIDDEN).with_context(|| format!("layer {l} gate|up"))?;
                (MlpWeight::Trellis(gate_up), MlpWeight::Trellis(t.next(&mut pl, HIDDEN, INTER).with_context(|| format!("layer {l} down"))?))
            }
            None => (
                MlpWeight::Nvfp4(pl.linear(&[("gate", m("gate"), INTER), ("up", m("up"), INTER)], HIDDEN, true)?),
                MlpWeight::Nvfp4(pl.linear(&[("down", m("down"), HIDDEN)], INTER, true)?),
            ),
        };
        for (name, x) in [("q|k|v|gate", Some(&qkvg)), ("gate|up", gate_up.nvfp4())] {
            let Some(x) = x else { continue };
            if x.uniform_scale().is_none() {
                eprintln!("glimmer load: layer {l}: {name} has unequal weight scales, running {} row groups", x.scale_runs().len());
            }
        }
        let norm = |s: &str| pl.norm(&format!("{p}.{s}.weight"), HIDDEN, 1.0);
        let (pre_attn, post_attn) = (norm("input_layernorm")?, norm("post_attention_layernorm")?);
        let (pre_ff, post_ff) = (norm("pre_feedforward_layernorm")?, norm("post_feedforward_layernorm")?);
        layers.push(LayerWeights { index: l, pre_attn, qkvg, o, post_attn, pre_ff, gate_up, down, post_ff });
    }
    let mut stats = LoadStats {
        mlp_bytes: layers.iter().map(|l| l.gate_up.bytes() + l.down.bytes()).sum(),
        attn_bytes: layers.iter().map(|l| l.qkvg.bytes() + l.o.bytes()).sum(),
        embed_bytes: embed.bytes(),
        head_bytes: lm_head.bytes(),
        norm_bytes: (4 * layers.len() + 1) * HIDDEN * 4,
        ..Default::default()
    };
    memlog::mark("allocated");
    stats.read_bytes = pl.run().context("glimmer weight upload")?;
    stats.seconds = t0.elapsed().as_secs_f64();
    memlog::set_weights_bytes(stats.device_bytes());
    memlog::mark("weights done");
    if memlog::enabled() {
        eprintln!("{}", stats.summary());
    }
    Ok(GlimmerWeights { cfg, embed, layers, final_norm, lm_head, stats })
}

/// Replaces the trellis MLPs of `w`, loaded from `old`, by those of `new`; matrices that are the same in both stay.
pub fn swap_trellis(w: &mut GlimmerWeights, dir: &Path, stream: &Arc<Stream>, old: &PackedTrellisReader, new: &mut PackedTrellisReader) -> Result<()> {
    ensure!(w.layers.len() == new.layers && w.layers.len() == old.layers, "{} layers, trellis file with {}", w.layers.len(), new.layers);
    let ck = Checkpoint::open(dir)?;
    let mut pl = Planner::new(&ck, stream);
    for l in &mut w.layers {
        for (x, n, k) in [(&mut l.gate_up, 2 * INTER, HIDDEN), (&mut l.down, HIDDEN, INTER)] {
            if !new.skip_same(old) {
                *x = MlpWeight::Trellis(new.next(&mut pl, n, k)?);
            }
        }
    }
    pl.run()?;
    w.stats.mlp_bytes = w.layers.iter().map(|l| l.gate_up.bytes() + l.down.bytes()).sum();
    Ok(())
}

/// Reports a test that cannot run. With `GLIMMER_REQUIRE=1` it panics instead, so that a gate run cannot pass by skipping.
pub fn skip(why: &str) {
    assert!(!std::env::var("GLIMMER_REQUIRE").is_ok_and(|v| v == "1"), "GLIMMER_REQUIRE=1: {why}");
    eprintln!("SKIP: {why}");
}

/// The fast step path needs the cuda-oxide kernels; without them the engine quietly runs the reference kernels, and a
/// test of the fast path would test nothing.
pub fn fast_path() -> bool {
    let on = crate::inkling::simt::ptx().is_some() && super::simt_gemv::simt_on();
    if !on {
        skip("the fast path is not active (no cuda-oxide PTX, or GROUT_GLIMMER_SIMT=0)");
    }
    on
}

/// Checkpoint directory for tests and examples: `$GROUT_GLIMMER_DIR` or `../hf_models/muse_glimmer_1_5_nvfp4`.
pub fn test_dir() -> PathBuf {
    let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../hf_models/muse_glimmer_1_5_nvfp4");
    std::env::var_os("GROUT_GLIMMER_DIR").map_or(d, PathBuf::from)
}

/// The reference dumps: `$GROUT_GLIMMER_REF` or `../hf_models/muse_glimmer_ref`.
pub fn test_reference_dir() -> PathBuf {
    let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("../hf_models/muse_glimmer_ref");
    std::env::var_os("GROUT_GLIMMER_REF").map_or(d, PathBuf::from)
}

/// [`test_dir`].
/// `None` (with a message) unless every shard is there and parses (a truncated shard does not).
pub fn test_checkpoint() -> Option<PathBuf> {
    let dir = test_dir();
    if let Err(e) = Checkpoint::open(&dir) {
        skip(&format!("no usable Muse Glimmer checkpoint at {}: {e:#}", dir.display()));
        return None;
    }
    Some(dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_merge_only_equal_scales() {
        let p = |name, rows, s| Part { name, rows, weight_scale_2: s, input_scale: None };
        let a = [p("q", 0..4, 0.5), p("k", 4..6, 0.5), p("v", 6..8, 0.25), p("g", 8..12, 0.25)];
        assert_eq!(scale_runs(&a), vec![(0..6, 0.5), (6..12, 0.25)]);
        assert_eq!(scale_runs(&a[..2]), vec![(0..6, 0.5)]);
    }
}
