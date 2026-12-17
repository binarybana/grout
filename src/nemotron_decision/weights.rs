//! Nemotron-Decision weights on the device (PLAN §3 P1 item 2). Owner: loader
//! agent (P1 A); the engine (agent B) codes against the public API below.
//!
//! # Layout contract (what the engine can rely on)
//! - Every projection is dequantized at load to one f16 row-major `[n, k]`
//!   device tensor (`LinearWeights::F16`, cuBLAS-ready like grout's other f16 linears:
//!   `y[t, r] = sum_j x[t, j] * w[r, j]`). Both arithmetic modes use the same
//!   f16 weights; `ArithMode::Emulated` only adds activation fake-quant at the
//!   projection inputs (`quant_emu::fake_quant`).
//! - `ArithMode::Native` (P4, `crate::dense_fp4`): no f16 copy; each
//!   format-uniform Linear keeps the checkpoint bytes fused by rows in
//!   `LinearWeights::Native` (NVFP4 codes `[n, k/2]` + e4m3
//!   scales `[n, k/16]`, or FP8 codes `[n, k]`), copied raw from the file
//!   (no repack, no staging). 4.60 GiB of linears instead of 13.81 GiB.
//! - Fused rows: `qkv` = q `0..4096` | k `4096..5120` | v `5120..6144`;
//!   `gate_up` = gate `0..14336` | up `14336..28672` (blocked, NOT
//!   interleaved). Each original projection stays a [`ProjPart`] with its own
//!   row range, format and scales; distinct scales are never merged (fusion
//!   happens after each part is dequantized independently).
//! - Parts of one fused Linear may have different formats or input scales
//!   (e.g. a checkpoint with FP8 q and NVFP4 k). The f16 weight is still
//!   fused; in Emulated mode the engine must quantize the input once per
//!   [`Linear::input_groups`] entry and run the GEMM on that group's row range
//!   (weight pointer `w + r0 * k`, output column offset `r0`, `ldc = n`). For
//!   this checkpoint every fused group is homogeneous with identical
//!   `input_scale`s (checked and logged at load), so `input_groups()` has one
//!   entry; the engine may assert that and keep one GEMM.
//! - Norm weights are f32 `[hidden]` (exact from BF16; plain `w * x_hat`, no `+1`).
//! - The embedding is BF16 `[vocab, hidden]` on the device by default
//!   ([`Embed::Device`]; 1.0 GiB, gathered row-wise into the f32 residual, no
//!   rounding). [`LoadOptions::embed_on_host`] keeps it in the mmap instead
//!   ([`Embed::Host`], gather on the CPU + H2D of `T x hidden` f32).
//! - `lm_head` (untied, BF16) is never uploaded: [`HostBf16Rows`] reads rows
//!   straight from the mmap'd checkpoint as f32 (readout uses <= 256 rows).
//!
//! # Load procedure and memory
//! Everything streams through `inkling::upload::run` (pinned staging, O_DIRECT
//! / page-cache hybrid reads, ~3.5 GB/s). Final f16 tensors are allocated up
//! front; FP8 weights are staged in the upload scratch (largest tensor, 56 MiB)
//! and dequantized straight into their final rows. NVFP4 `weight_scale`
//! tensors (0.33 GiB total) are staged in one device buffer first (in this
//! file they precede all packed weights), then each packed weight goes
//! through the scratch and is dequantized with its staged scales. No packed
//! copy of the model is ever resident; peak = final weights + scale staging +
//! scratch. Stats in [`LoadStats`]; `GROUT_MEMLOG=1` prints them.
//!
//! # Refinements of the brief's interface
//! - `load(dir, stream, mode)` takes the CUDA stream (as `qwen4::weights`);
//!   [`load_with`] takes [`LoadOptions`] (layer subset, host embedding).
//! - `Linear::weights` is a [`LinearWeights`] (f16 or packed, never both)
//!   plus `input_groups()`; `QuantFormat::act()` maps a part to its
//!   `quant_emu::ActQuant`.
//! - `LayerWeights::index` is the checkpoint layer number (a subset load keeps
//!   the real numbers).

pub use super::config::ArithMode;
use super::config::{DecisionConfig, QuantAlgo};
use super::dequant::{fp8_to_f16, nvfp4_to_f16};
use super::quant_emu::ActQuant;
use crate::inkling::kernels::load_bf16_to_f16;
use crate::inkling::upload::{self, Dst, Job};
use crate::inkling::weights::borrow;
use crate::qwen4::memlog;
use anyhow::{Context, Result, anyhow, ensure};
use cutile::core::{bf16, f16};
use cutile::cuda_async::device_operation::DeviceOp;
use cutile::cuda_core::{Stream, f4e2m1fnx2, f8e4m3fn};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// A device tensor shared between owners.
pub type D<T> = Arc<Tensor<T>>;

/// The checkpoint format of one original projection, with its scales.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum QuantFormat {
    /// `weight_scale` (e4m3 `[N, K/16]`) is applied at dequant.
    Nvfp4 { weight_scale_2: f32, input_scale: f32 },
    /// Per-tensor e4m3.
    Fp8 { weight_scale: f32, input_scale: f32 },
    Bf16,
}

impl QuantFormat {
    /// The activation quantization of this projection's input
    /// ([`ActQuant::None`] for BF16).
    pub fn act(&self) -> ActQuant {
        match *self {
            QuantFormat::Nvfp4 { input_scale, .. } => ActQuant::Nvfp4 { input_scale },
            QuantFormat::Fp8 { input_scale, .. } => ActQuant::Fp8 { input_scale },
            QuantFormat::Bf16 => ActQuant::None,
        }
    }

    /// The per-tensor weight scale (`weight_scale_2` / FP8 `weight_scale`;
    /// `None` for BF16).
    pub fn weight_scale(&self) -> Option<f32> {
        match *self {
            QuantFormat::Nvfp4 { weight_scale_2, .. } => Some(weight_scale_2),
            QuantFormat::Fp8 { weight_scale, .. } => Some(weight_scale),
            QuantFormat::Bf16 => None,
        }
    }

    pub fn algo(&self) -> QuantAlgo {
        match self {
            QuantFormat::Nvfp4 { .. } => QuantAlgo::Nvfp4,
            QuantFormat::Fp8 { .. } => QuantAlgo::Fp8,
            QuantFormat::Bf16 => QuantAlgo::Bf16,
        }
    }

    /// Short label for tables ("nvfp4", "fp8", "bf16").
    pub fn label(&self) -> &'static str {
        match self {
            QuantFormat::Nvfp4 { .. } => "nvfp4",
            QuantFormat::Fp8 { .. } => "fp8",
            QuantFormat::Bf16 => "bf16",
        }
    }
}

/// One original projection inside a (possibly fused) [`Linear`].
#[derive(Clone, Debug, PartialEq)]
pub struct ProjPart {
    /// "q", "k", "v", "o", "gate", "up" or "down".
    pub name: &'static str,
    /// Rows of the fused weight (= output columns) this part owns.
    pub rows: Range<usize>,
    pub format: QuantFormat,
}

/// A contiguous row range of a Linear whose input is quantized one way.
#[derive(Clone, Debug, PartialEq)]
pub struct InputGroup {
    pub rows: Range<usize>,
    /// [`ActQuant::None`] = BF16 part(s): no activation emulation.
    pub act: ActQuant,
}

/// A projection: f16 `[n, k]` row-major on the device (dequant-f16 /
/// emulated modes), or the checkpoint's packed weights (native mode).
pub struct Linear {
    pub n: usize,
    pub k: usize,
    pub weights: LinearWeights,
    /// In row order, covering `0..n` exactly.
    pub parts: Vec<ProjPart>,
}

/// The device weights of a [`Linear`]: exactly one representation.
pub enum LinearWeights {
    /// The dequantized f16 weight `[n, k]` ([`ArithMode::DequantF16`],
    /// [`ArithMode::Emulated`]).
    F16(D<f16>),
    /// The packed checkpoint weights ([`ArithMode::Native`]).
    Native(NativeLinear),
}

/// Packed weights of a format-uniform Linear, fused by rows like the f16
/// weight (part `p` owns rows `p.rows`), in the checkpoint layout that
/// `crate::dense_fp4` consumes directly (no repack). The per-part scalar
/// scales stay in [`ProjPart::format`].
pub enum NativeLinear {
    /// E2M1 codes `[n, k/2]` (U8, low nibble = even element) and e4m3 block
    /// scales `[n, k/16]`.
    Nvfp4 { codes: D<u8>, scales: D<u8> },
    /// e4m3 codes `[n, k]`.
    Fp8 { codes: D<u8> },
}

impl NativeLinear {
    pub fn bytes(&self) -> usize {
        let n = |t: &D<u8>| t.shape().iter().map(|&d| d as usize).product::<usize>();
        match self {
            NativeLinear::Nvfp4 { codes, scales } => n(codes) + n(scales),
            NativeLinear::Fp8 { codes } => n(codes),
        }
    }
}

impl Linear {
    /// The f16 weight (`None` in native mode).
    pub fn f16(&self) -> Option<&D<f16>> {
        match &self.weights {
            LinearWeights::F16(w) => Some(w),
            LinearWeights::Native(_) => None,
        }
    }

    /// The packed weights (`None` in the f16 modes).
    pub fn native(&self) -> Option<&NativeLinear> {
        match &self.weights {
            LinearWeights::Native(n) => Some(n),
            LinearWeights::F16(_) => None,
        }
    }

    /// See [`input_groups`].
    pub fn input_groups(&self) -> Vec<InputGroup> {
        input_groups(&self.parts)
    }

    pub fn part(&self, name: &str) -> Option<&ProjPart> {
        self.parts.iter().find(|p| p.name == name)
    }
}

/// Maximal runs of consecutive parts with the same activation quantization
/// (same format kind and bit-identical `input_scale`): the engine quantizes
/// the input once per group and runs one GEMM per group in Emulated mode.
pub fn input_groups(parts: &[ProjPart]) -> Vec<InputGroup> {
    let mut out: Vec<InputGroup> = Vec::new();
    for p in parts {
        let act = p.format.act();
        match out.last_mut() {
            Some(g) if g.act == act && g.rows.end == p.rows.start => g.rows.end = p.rows.end,
            _ => out.push(InputGroup { rows: p.rows.clone(), act }),
        }
    }
    out
}

pub struct LayerWeights {
    /// Checkpoint layer number.
    pub index: usize,
    /// `input_layernorm` f32 `[hidden]`.
    pub attn_norm: D<f32>,
    /// q|k|v `[6144, 4096]`.
    pub qkv: Linear,
    /// `[4096, 4096]`.
    pub o: Linear,
    /// `post_attention_layernorm` f32 `[hidden]`.
    pub mlp_norm: D<f32>,
    /// gate|up `[28672, 4096]`.
    pub gate_up: Linear,
    /// `[4096, 14336]`.
    pub down: Linear,
}

/// BF16 rows of a 2-D checkpoint tensor read from the mmap (lm_head, or the
/// embedding with `embed_on_host`). Cheap to clone (shares the mapping).
#[derive(Clone)]
pub struct HostBf16Rows {
    map: Arc<Mmap>,
    off: usize,
    pub rows: usize,
    pub cols: usize,
}

impl HostBf16Rows {
    /// Raw little-endian BF16 bytes of row `r`.
    pub fn row_bytes(&self, r: usize) -> &[u8] {
        assert!(r < self.rows, "row {r} >= {}", self.rows);
        let a = self.off + r * self.cols * 2;
        &self.map[a..a + self.cols * 2]
    }

    /// Row `r` as f32 (exact).
    pub fn row_f32(&self, r: usize) -> Vec<f32> {
        let mut v = vec![0f32; self.cols];
        self.row_into(r, &mut v);
        v
    }

    /// Row `r` as f32 into `out` (`cols` values).
    pub fn row_into(&self, r: usize, out: &mut [f32]) {
        assert_eq!(out.len(), self.cols);
        for (o, b) in out.iter_mut().zip(self.row_bytes(r).chunks_exact(2)) {
            *o = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
        }
    }

    /// `row r · h` in f32 (sequential sum), for the readout.
    pub fn dot(&self, r: usize, h: &[f32]) -> f32 {
        assert_eq!(h.len(), self.cols);
        self.row_bytes(r)
            .chunks_exact(2)
            .zip(h)
            .map(|(b, x)| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16) * x)
            .sum()
    }
}

/// The untied lm_head.
pub type HostLmHead = HostBf16Rows;

pub enum Embed {
    /// BF16 `[vocab, hidden]` on the device.
    Device(D<bf16>),
    /// Rows read from the mmap on the host.
    Host(HostBf16Rows),
}

/// What [`load_with`] measured.
#[derive(Clone, Debug, Default)]
pub struct LoadStats {
    pub seconds: f64,
    pub read_bytes: u64,
    /// Final device bytes by category.
    pub linear_bytes: usize,
    pub embed_bytes: usize,
    pub norm_bytes: usize,
    /// Transient device staging (NVFP4 scales) and the upload scratch.
    pub scale_staging_bytes: usize,
    pub scratch_bytes: usize,
    /// `cuMemGetInfo` free bytes before the load, at the peak (everything
    /// allocated, staging live), and after staging was released.
    pub free_before: u64,
    pub free_peak: u64,
    pub free_after: u64,
    /// Device memory size.
    pub device_total: u64,
}

impl LoadStats {
    pub fn weight_bytes(&self) -> usize {
        self.linear_bytes + self.embed_bytes + self.norm_bytes
    }

    /// One-line report (binary GiB).
    pub fn summary(&self) -> String {
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let total = self.device_total;
        format!(
            "nemo weights: {:.2} GiB device (linears {:.2} + embed {:.2} + norms {:.4}); \
             transient {:.2} GiB scale staging + {:.0} MiB upload scratch; \
             device used before {:.2} / peak {:.2} / after {:.2} GiB of {:.2} (load delta peak {:.2}, final {:.2}); \
             read {:.2} GB in {:.1} s",
            gib(self.weight_bytes() as u64),
            gib(self.linear_bytes as u64),
            gib(self.embed_bytes as u64),
            gib(self.norm_bytes as u64),
            gib(self.scale_staging_bytes as u64),
            self.scratch_bytes as f64 / (1u64 << 20) as f64,
            gib(total.saturating_sub(self.free_before)),
            gib(total.saturating_sub(self.free_peak)),
            gib(total.saturating_sub(self.free_after)),
            gib(total),
            gib(self.free_before.saturating_sub(self.free_peak)),
            gib(self.free_before.saturating_sub(self.free_after)),
            self.read_bytes as f64 / 1e9,
            self.seconds
        )
    }
}

pub struct DecisionWeights {
    pub cfg: DecisionConfig,
    pub mode: ArithMode,
    pub embed: Embed,
    pub layers: Vec<LayerWeights>,
    /// `model.norm` f32 `[hidden]`.
    pub final_norm: D<f32>,
    pub lm_head: HostLmHead,
    pub stats: LoadStats,
}

impl DecisionWeights {
    /// Device bytes of all weights.
    pub fn device_bytes(&self) -> usize {
        self.stats.weight_bytes()
    }

    /// The per-module format table: one line per layer, `fmt(q,k,v,o,gate,up,down)`.
    pub fn format_table(&self) -> String {
        let mut s = String::from("layer  q      k      v      o      gate   up     down   input_scale(qkv / o / gate_up / down)\n");
        for l in &self.layers {
            let parts: Vec<&ProjPart> =
                l.qkv.parts.iter().chain(&l.o.parts).chain(&l.gate_up.parts).chain(&l.down.parts).collect();
            s += &format!("{:>5} ", l.index);
            for p in &parts {
                s += &format!(" {:<6}", p.format.label());
            }
            let is = |lin: &Linear| {
                lin.input_groups()
                    .iter()
                    .map(|g| match g.act.input_scale() {
                        Some(input_scale) => format!("{input_scale:.5}"),
                        None => "-".into(),
                    })
                    .collect::<Vec<_>>()
                    .join("|")
            };
            s += &format!("  {} / {} / {} / {}\n", is(&l.qkv), is(&l.o), is(&l.gate_up), is(&l.down));
        }
        s
    }
}

#[derive(Clone, Debug)]
pub struct LoadOptions {
    pub mode: ArithMode,
    /// Layers to load (tests); default all.
    pub layers: Option<Range<usize>>,
    /// Keep the embedding in the mmap instead of on the device.
    pub embed_on_host: bool,
    /// Upload the NVFP4 `weight_scale` tensors in a pass of their own before
    /// the packed weights are converted. Done automatically when a
    /// checkpoint stores some scale after its weight; this forces it (tests).
    pub separate_scale_pass: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self { mode: ArithMode::DequantF16, layers: None, embed_on_host: false, separate_scale_pass: false }
    }
}

// ---- Checkpoint access ---------------------------------------------------------

/// Header info of one checkpoint tensor.
#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub file: usize,
    /// Byte offset of the data in its file, and length.
    pub off: usize,
    pub len: usize,
}

/// The mmap'd safetensors file(s) of a checkpoint directory
/// (`model.safetensors`, or the shards listed in
/// `model.safetensors.index.json`).
pub struct Checkpoint {
    pub paths: Vec<PathBuf>,
    pub maps: Vec<Arc<Mmap>>,
    pub tensors: HashMap<String, TensorInfo>,
}

impl Checkpoint {
    pub fn open(dir: &Path) -> Result<Self> {
        let single = dir.join("model.safetensors");
        let paths: Vec<PathBuf> = if single.exists() {
            vec![single]
        } else {
            let idx = dir.join("model.safetensors.index.json");
            let text = std::fs::read_to_string(&idx).with_context(|| format!("no model.safetensors(.index.json) in {}", dir.display()))?;
            let v: serde_json::Value = serde_json::from_str(&text)?;
            let mut files: Vec<String> = v
                .get("weight_map")
                .and_then(|m| m.as_object())
                .context("index without weight_map")?
                .values()
                .filter_map(|f| f.as_str().map(str::to_string))
                .collect();
            files.sort();
            files.dedup();
            files.into_iter().map(|f| dir.join(f)).collect()
        };
        let mut maps = Vec::new();
        let mut tensors = HashMap::new();
        for (fi, p) in paths.iter().enumerate() {
            let f = std::fs::File::open(p).with_context(|| format!("failed to open {}", p.display()))?;
            // SAFETY: checkpoint files are not modified while mapped.
            let m = Arc::new(unsafe { Mmap::map(&f) }.with_context(|| format!("failed to mmap {}", p.display()))?);
            let st = SafeTensors::deserialize(&m).with_context(|| format!("failed to parse {}", p.display()))?;
            let base = m.as_ptr() as usize;
            for (n, v) in st.tensors() {
                let off = v.data().as_ptr() as usize - base;
                tensors.insert(n, TensorInfo { dtype: v.dtype(), shape: v.shape().to_vec(), file: fi, off, len: v.data().len() });
            }
            maps.push(m);
        }
        Ok(Self { paths, maps, tensors })
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors.get(name).with_context(|| format!("tensor `{name}` not found in checkpoint"))
    }

    /// Info of `name`, checked against `dtype` and `shape`.
    pub fn expect(&self, name: &str, dtype: Dtype, shape: &[usize]) -> Result<&TensorInfo> {
        let i = self.info(name)?;
        ensure!(i.dtype == dtype && i.shape == shape, "`{name}`: expected {dtype:?} {shape:?}, got {:?} {:?}", i.dtype, i.shape);
        Ok(i)
    }

    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        let i = self.info(name)?;
        Ok(&self.maps[i.file][i.off..i.off + i.len])
    }

    /// A scalar (or 1-element) F32 tensor.
    pub fn scalar_f32(&self, name: &str) -> Result<f32> {
        let i = self.info(name)?;
        ensure!(i.dtype == Dtype::F32 && i.len == 4, "`{name}`: expected an F32 scalar, got {:?} {:?}", i.dtype, i.shape);
        let b = self.bytes(name)?;
        Ok(f32::from_le_bytes(b.try_into()?))
    }

    /// A BF16 vector as f32.
    pub fn bf16_vec(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        self.expect(name, Dtype::BF16, &[len])?;
        Ok(self
            .bytes(name)?
            .chunks_exact(2)
            .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
            .collect())
    }

    pub fn host_rows(&self, name: &str, rows: usize, cols: usize) -> Result<HostBf16Rows> {
        let i = self.expect(name, Dtype::BF16, &[rows, cols])?;
        Ok(HostBf16Rows { map: self.maps[i.file].clone(), off: i.off, rows, cols })
    }

    /// The format (and scales) of projection `module` (e.g.
    /// `model.layers.4.mlp.gate_proj`), checking every tensor's dtype/shape.
    /// Scalar scales must be finite and positive (an `input_scale` of 0
    /// would divide by zero in the activation quantizers).
    pub fn proj_format(&self, module: &str, algo: QuantAlgo, n: usize, k: usize) -> Result<QuantFormat> {
        let w = format!("{module}.weight");
        let f = self.proj_format_unchecked(&w, module, algo, n, k)?;
        if let Some(ws) = f.weight_scale() {
            ensure!(ws.is_finite() && ws > 0.0, "`{module}`: weight scale {ws} must be finite and positive");
        }
        f.act().validate().with_context(|| format!("`{module}`"))?;
        Ok(f)
    }

    fn proj_format_unchecked(&self, w: &str, module: &str, algo: QuantAlgo, n: usize, k: usize) -> Result<QuantFormat> {
        Ok(match algo {
            QuantAlgo::Nvfp4 => {
                ensure!(k % 16 == 0, "`{module}`: K = {k} not a multiple of 16");
                self.expect(w, Dtype::U8, &[n, k / 2])?;
                self.expect(&format!("{module}.weight_scale"), Dtype::F8_E4M3, &[n, k / 16])?;
                QuantFormat::Nvfp4 {
                    weight_scale_2: self.scalar_f32(&format!("{module}.weight_scale_2"))?,
                    input_scale: self.scalar_f32(&format!("{module}.input_scale"))?,
                }
            }
            QuantAlgo::Fp8 => {
                self.expect(w, Dtype::F8_E4M3, &[n, k])?;
                QuantFormat::Fp8 {
                    weight_scale: self.scalar_f32(&format!("{module}.weight_scale"))?,
                    input_scale: self.scalar_f32(&format!("{module}.input_scale"))?,
                }
            }
            QuantAlgo::Bf16 => {
                self.expect(w, Dtype::BF16, &[n, k])?;
                QuantFormat::Bf16
            }
        })
    }
}

// ---- Loader ----------------------------------------------------------------------

fn dptr<T: cutile::DType>(t: &Tensor<T>) -> u64 {
    t.device_pointer().cu_deviceptr()
}

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("{name} failed: {e:?}")
}

/// `cuMemGetInfo` (free, total) bytes; zeros without a context.
fn mem_info() -> (u64, u64) {
    let (mut free, mut total) = (0usize, 0usize);
    // SAFETY: plain driver query on the current context.
    let rc = unsafe { cutile::cuda_core::sys::cuMemGetInfo_v2(&mut free, &mut total) };
    if rc as u32 == 0 { (free as u64, total as u64) } else { (0, 0) }
}

fn mem_free() -> u64 {
    mem_info().0
}

fn alloc<T: cutile::DType>(stream: &Arc<Stream>, shape: &[usize]) -> Result<D<T>> {
    let bytes = shape.iter().product::<usize>() * size_of::<T>();
    let ptr = unsafe { cutile::cuda_core::malloc_async(bytes, stream) }
        .map_err(|e| anyhow!("device alloc of {bytes} bytes failed: {e:?}"))?;
    let shape: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
    let mut strides = vec![1i32; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    Ok(Arc::new(unsafe { Tensor::from_raw_parts(ptr, bytes, stream.clone(), shape, strides) }))
}

fn upload_f32(stream: &Arc<Stream>, host: Vec<f32>) -> Result<D<f32>> {
    let n = host.len();
    let t = cutile::api::copy_host_vec_to_device(&Arc::new(host))
        .sync_on(stream)
        .map_err(|e| anyhow!("H2D copy failed: {e:?}"))?;
    use cutile::tensor::Reshape;
    Ok(Arc::new(t.reshape(&[n]).map_err(|e| anyhow!("reshape failed: {e:?}"))?))
}

/// Returns the pool's unused reserve (freed staging) to the driver.
fn trim_mem_pool() {
    use cudarc::driver::sys as cs;
    unsafe {
        let mut dev: cs::CUdevice = 0;
        if cs::cuCtxGetDevice(&mut dev) != cs::CUresult::CUDA_SUCCESS {
            return;
        }
        let mut pool: cs::CUmemoryPool = std::ptr::null_mut();
        if cs::cuDeviceGetMemPool(&mut pool, dev) == cs::CUresult::CUDA_SUCCESS {
            let _ = cs::cuMemPoolTrimTo(pool, 0);
        }
    }
}

/// A part whose dequant job is planned once the scale staging exists.
struct Pending {
    module: String,
    format: QuantFormat,
    n: usize,
    k: usize,
    /// Destination: the fused tensor's address of the part's first row
    /// (native mode: of its packed codes).
    dst: u64,
    /// Native NVFP4: the address of the part's first row of block scales.
    native_scales: Option<u64>,
    /// NVFP4: offset of the part's scales in the staging buffer.
    scale_off: usize,
}

struct Planner<'a> {
    ck: &'a Checkpoint,
    cfg: &'a DecisionConfig,
    stream: &'a Arc<Stream>,
    pending: Vec<Pending>,
    scale_bytes: usize,
    linear_bytes: usize,
    native: bool,
}

impl Planner<'_> {
    /// Plans a Linear fusing `subs` (`(name, submodule, rows)`) of layer `l`.
    fn linear(&mut self, l: usize, subs: &[(&'static str, &str, usize)], k: usize) -> Result<Linear> {
        if self.native {
            return self.native_linear(l, subs, k);
        }
        let n: usize = subs.iter().map(|s| s.2).sum();
        let w = alloc::<f16>(self.stream, &[n, k])?;
        self.linear_bytes += n * k * 2;
        let mut parts = Vec::new();
        let mut r0 = 0;
        for &(name, sub, rows) in subs {
            let module = format!("model.layers.{l}.{sub}");
            let algo = self.cfg.algo(l, sub)?;
            let format = self.ck.proj_format(&module, algo, rows, k)?;
            let scale_off = self.scale_bytes;
            if algo == QuantAlgo::Nvfp4 {
                self.scale_bytes += (rows * k / 16).next_multiple_of(256);
            }
            self.pending.push(Pending { module, format, n: rows, k, dst: dptr(&w) + (r0 * k * 2) as u64, native_scales: None, scale_off });
            parts.push(ProjPart { name, rows: r0..r0 + rows, format });
            r0 += rows;
        }
        Ok(Linear { n, k, weights: LinearWeights::F16(w), parts })
    }

    /// Native mode: one packed buffer (+ block scales) per Linear; every
    /// part must have the same format (NVFP4 or FP8), true for every fused
    /// group of this checkpoint (REFERENCE_QUANT.md §1).
    fn native_linear(&mut self, l: usize, subs: &[(&'static str, &str, usize)], k: usize) -> Result<Linear> {
        let n: usize = subs.iter().map(|s| s.2).sum();
        let algo = self.cfg.algo(l, subs[0].1)?;
        for s in subs {
            ensure!(self.cfg.algo(l, s.1)? == algo, "native mode: layer {l} mixes formats in one fused linear");
        }
        let (codes, scales) = match algo {
            QuantAlgo::Nvfp4 => (alloc::<u8>(self.stream, &[n, k / 2])?, Some(alloc::<u8>(self.stream, &[n, k / 16])?)),
            QuantAlgo::Fp8 => (alloc::<u8>(self.stream, &[n, k])?, None),
            QuantAlgo::Bf16 => anyhow::bail!("native mode: layer {l} has a BF16 projection"),
        };
        let row_bytes = if algo == QuantAlgo::Nvfp4 { k / 2 } else { k };
        let mut parts = Vec::new();
        let mut r0 = 0;
        for &(name, sub, rows) in subs {
            let module = format!("model.layers.{l}.{sub}");
            let format = self.ck.proj_format(&module, algo, rows, k)?;
            let native_scales = scales.as_ref().map(|s| dptr(s) + (r0 * k / 16) as u64);
            self.pending.push(Pending { module, format, n: rows, k, dst: dptr(&codes) + (r0 * row_bytes) as u64, native_scales, scale_off: 0 });
            parts.push(ProjPart { name, rows: r0..r0 + rows, format });
            r0 += rows;
        }
        let native = match scales {
            Some(scales) => NativeLinear::Nvfp4 { codes, scales },
            None => NativeLinear::Fp8 { codes },
        };
        self.linear_bytes += native.bytes();
        Ok(Linear { n, k, weights: LinearWeights::Native(native), parts })
    }
}

/// Loads with default options (all layers, embedding on the device).
pub fn load(dir: &Path, stream: &Arc<Stream>, mode: ArithMode) -> Result<DecisionWeights> {
    load_with(dir, stream, &LoadOptions { mode, ..Default::default() })
}

pub fn load_with(dir: &Path, stream: &Arc<Stream>, opts: &LoadOptions) -> Result<DecisionWeights> {
    let t0 = Instant::now();
    memlog::mark("nemo load start");
    let cfg = DecisionConfig::load(dir)?;
    let ck = Checkpoint::open(dir)?;
    let (h, inter, v) = (cfg.hidden, cfg.intermediate, cfg.vocab);
    // Return earlier frees to the driver so the before/after figures are
    // this load's (the device is shared: other processes move them too).
    stream.synchronize().map_err(|e| anyhow!("stream sync: {e:?}"))?;
    trim_mem_pool();
    let (free_before, device_total) = mem_info();
    let mut stats = LoadStats { free_before, device_total, ..Default::default() };
    let range = opts.layers.clone().unwrap_or(0..cfg.layers);
    ensure!(range.end <= cfg.layers, "layer range {range:?} past {} layers", cfg.layers);

    // Small tensors: norms (host-converted, exact).
    let norm = |name: String| -> Result<D<f32>> { upload_f32(stream, ck.bf16_vec(&name, h)?) };
    let final_norm = norm("model.norm.weight".into())?;
    let lm_head = ck.host_rows("lm_head.weight", v, h)?;

    let native = opts.mode == ArithMode::Native;
    let mut pl = Planner { ck: &ck, cfg: &cfg, stream, pending: Vec::new(), scale_bytes: 0, linear_bytes: 0, native };
    let mut layers = Vec::new();
    for l in range.clone() {
        let lp = format!("model.layers.{l}");
        let attn_norm = norm(format!("{lp}.input_layernorm.weight"))?;
        let mlp_norm = norm(format!("{lp}.post_attention_layernorm.weight"))?;
        let (q, kv) = (cfg.q_rows(), cfg.kv_rows());
        let qkv = pl.linear(l, &[("q", "self_attn.q_proj", q), ("k", "self_attn.k_proj", kv), ("v", "self_attn.v_proj", kv)], h)?;
        let o = pl.linear(l, &[("o", "self_attn.o_proj", h)], q)?;
        let gate_up = pl.linear(l, &[("gate", "mlp.gate_proj", inter), ("up", "mlp.up_proj", inter)], h)?;
        let down = pl.linear(l, &[("down", "mlp.down_proj", h)], inter)?;
        for lin in [&qkv, &gate_up] {
            let g = lin.input_groups();
            if g.len() > 1 && memlog::enabled() {
                eprintln!("nemo load: layer {l}: fused linear has {} input groups: {g:?}", g.len());
            }
        }
        layers.push(LayerWeights { index: l, attn_norm, qkv, o, mlp_norm, gate_up, down });
    }
    stats.norm_bytes = (2 * layers.len() + 1) * h * 4;
    stats.linear_bytes = pl.linear_bytes;
    let (pending, scale_bytes) = (std::mem::take(&mut pl.pending), pl.scale_bytes);

    // Embedding.
    let mut jobs: Vec<Job> = Vec::new();
    let embed = if opts.embed_on_host {
        Embed::Host(ck.host_rows("model.embed_tokens.weight", v, h)?)
    } else {
        let i = ck.expect("model.embed_tokens.weight", Dtype::BF16, &[v, h])?;
        let e = alloc::<bf16>(stream, &[v, h])?;
        stats.embed_bytes = v * h * 2;
        jobs.push(Job { file: i.file, off: i.off as u64, len: i.len, dst: Dst::Device(dptr(&e)) });
        Embed::Device(e)
    };

    // NVFP4 scale staging.
    let staging: Option<D<u8>> = if scale_bytes > 0 { Some(alloc::<u8>(stream, &[scale_bytes])?) } else { None };
    stats.scale_staging_bytes = scale_bytes;
    let stage_ptr = staging.as_ref().map(|s| dptr(s)).unwrap_or(0);

    // `upload::run` executes jobs in file order, so a weight's conversion
    // sees its staged scales only if the scales come first in the file (true
    // for this checkpoint: all scales precede the packed weights). If any
    // scale follows its weight, stage all scales in a first pass instead.
    let mut scale_pass = opts.separate_scale_pass;
    if !native {
        for p in pending.iter().filter(|p| matches!(p.format, QuantFormat::Nvfp4 { .. })) {
            let w = ck.info(&format!("{}.weight", p.module))?;
            let s = ck.info(&format!("{}.weight_scale", p.module))?;
            scale_pass |= (s.file, s.off) > (w.file, w.off);
        }
    }
    let mut scale_jobs: Vec<Job> = Vec::new();

    for p in pending {
        let w = ck.info(&format!("{}.weight", p.module))?;
        let (n, k, dst) = (p.n, p.k, p.dst);
        let st = stream.clone();
        if native {
            // Raw copies of the checkpoint bytes into the packed buffers.
            if let Some(sd) = p.native_scales {
                let s = ck.info(&format!("{}.weight_scale", p.module))?;
                jobs.push(Job { file: s.file, off: s.off as u64, len: s.len, dst: Dst::Device(sd) });
            }
            jobs.push(Job { file: w.file, off: w.off as u64, len: w.len, dst: Dst::Device(dst) });
            continue;
        }
        match p.format {
            QuantFormat::Nvfp4 { weight_scale_2, .. } => {
                let s = ck.info(&format!("{}.weight_scale", p.module))?;
                // The scales must be copied (stream-ordered) before the packed
                // weight's conversion runs (see `scale_pass` above).
                let sp = stage_ptr + p.scale_off as u64;
                let sj = Job { file: s.file, off: s.off as u64, len: s.len, dst: Dst::Device(sp) };
                if scale_pass { scale_jobs.push(sj) } else { jobs.push(sj) }
                jobs.push(Job {
                    file: w.file,
                    off: w.off as u64,
                    len: w.len,
                    dst: Dst::Convert(Box::new(move |ctx, scratch| {
                        let wt = unsafe { borrow::<f4e2m1fnx2>(&st, scratch, &[n, k / 2]) };
                        let stt = unsafe { borrow::<f8e4m3fn>(&st, sp, &[n, k / 16]) };
                        let out = unsafe { borrow::<f16>(&st, dst, &[n, k]) };
                        nvfp4_to_f16(ctx, &out, &wt, &stt, weight_scale_2)
                    })),
                });
            }
            QuantFormat::Fp8 { weight_scale, .. } => {
                jobs.push(Job {
                    file: w.file,
                    off: w.off as u64,
                    len: w.len,
                    dst: Dst::Convert(Box::new(move |ctx, scratch| {
                        let wt = unsafe { borrow::<f8e4m3fn>(&st, scratch, &[n, k]) };
                        let out = unsafe { borrow::<f16>(&st, dst, &[n, k]) };
                        fp8_to_f16(ctx, &out, &wt, weight_scale)
                    })),
                });
            }
            QuantFormat::Bf16 => {
                const BK: usize = 256;
                const BR: usize = 16;
                ensure!((n * k) % BK == 0, "`{}`: {n}x{k} not a multiple of {BK}", p.module);
                jobs.push(Job {
                    file: w.file,
                    off: w.off as u64,
                    len: w.len,
                    dst: Dst::Convert(Box::new(move |ctx, scratch| {
                        let rows = n * k / BK;
                        let x = unsafe { borrow::<bf16>(&st, scratch, &[rows, BK]) };
                        let out = unsafe { borrow::<f16>(&st, dst, &[rows, BK]) };
                        unsafe {
                            load_bf16_to_f16(&out, &x)
                                .generics(vec![BR.to_string(), BK.to_string()])
                                .grid((rows.div_ceil(BR) as u32, 1, 1))
                                .execute(ctx)
                        }
                        .map(|_| ())
                        .map_err(kerr("load_bf16_to_f16"))
                    })),
                });
            }
        }
    }
    stats.scratch_bytes = jobs.iter().filter(|j| matches!(j.dst, Dst::Convert(_))).map(|j| j.len).max().unwrap_or(0);
    stream.synchronize().map_err(|e| anyhow!("stream sync: {e:?}"))?;
    memlog::mark("nemo allocated");
    let mut up = if scale_jobs.is_empty() { upload::Stats::default() } else { upload::run(&ck.paths, scale_jobs, stream)? };
    let u2 = upload::run(&ck.paths, jobs, stream)?;
    up.bytes += u2.bytes;
    up.read_s += u2.read_s;
    up.wait_s += u2.wait_s;
    up.convert_s += u2.convert_s;
    up.sync_s += u2.sync_s;
    up.setup_s += u2.setup_s;
    // The upload scratch was freed by `run`; the staging is still live, so
    // this is the peak minus the scratch.
    stats.free_peak = mem_free().saturating_sub(stats.scratch_bytes as u64);
    stats.read_bytes = up.bytes;
    drop(staging);
    stream.synchronize().map_err(|e| anyhow!("stream sync: {e:?}"))?;
    trim_mem_pool();
    stats.free_after = mem_free();
    stats.seconds = t0.elapsed().as_secs_f64();
    memlog::set_weights_bytes(stats.weight_bytes());
    memlog::mark("nemo weights done");
    if memlog::enabled() {
        eprintln!("{}", stats.summary());
        eprintln!(
            "nemo load: read {:.1} s, wait {:.1} s, convert {:.1} s, sync {:.1} s, setup {:.1} s",
            up.read_s, up.wait_s, up.convert_s, up.sync_s, up.setup_s
        );
    }
    Ok(DecisionWeights { cfg, mode: opts.mode, embed, layers, final_norm, lm_head, stats })
}


#[cfg(test)]
mod tests {
    use super::*;

    fn part(name: &'static str, rows: Range<usize>, format: QuantFormat) -> ProjPart {
        ProjPart { name, rows, format }
    }

    #[test]
    fn input_groups_split_on_unequal_scales() {
        let nv = |is| QuantFormat::Nvfp4 { weight_scale_2: 1e-4, input_scale: is };
        // Equal input scales (different weight scales) share one group.
        let same = [part("q", 0..4, nv(0.5)), part("k", 4..6, QuantFormat::Nvfp4 { weight_scale_2: 2e-4, input_scale: 0.5 }), part("v", 6..8, nv(0.5))];
        assert_eq!(input_groups(&same), vec![InputGroup { rows: 0..8, act: ActQuant::Nvfp4 { input_scale: 0.5 } }]);
        // Unequal scales, and mixed formats, split.
        let diff = [part("q", 0..4, nv(0.5)), part("k", 4..6, nv(0.25)), part("v", 6..8, nv(0.25))];
        assert_eq!(input_groups(&diff).iter().map(|g| g.rows.clone()).collect::<Vec<_>>(), vec![0..4, 4..8]);
        let mixed = [
            part("gate", 0..4, QuantFormat::Fp8 { weight_scale: 1.0, input_scale: 0.5 }),
            part("up", 4..8, nv(0.5)),
        ];
        let g = input_groups(&mixed);
        assert_eq!(g.len(), 2);
        assert_eq!(g[0].act, ActQuant::Fp8 { input_scale: 0.5 });
        assert_eq!(input_groups(&[part("o", 0..4, QuantFormat::Bf16)])[0].act, ActQuant::None);
        // Bitwise scale equality: -0.0 and 0.0 are different groups.
        assert_ne!(ActQuant::Fp8 { input_scale: 0.0 }, ActQuant::Fp8 { input_scale: -0.0 });
        assert!(ActQuant::Nvfp4 { input_scale: 0.0 }.validate().is_err());
        assert!(ActQuant::Fp8 { input_scale: f32::INFINITY }.validate().is_err());
        assert!(ActQuant::Fp8 { input_scale: 0.25 }.validate().is_ok() && ActQuant::None.validate().is_ok());
    }
}
