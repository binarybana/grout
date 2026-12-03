//! Host-side vision encoder for Inkling-2-Mini (spec: src/inkling/TODO.md, History "Image input").
//!
//! Loads the vision weights from a bf16 checkpoint, allocates the
//! activation buffers once (sized for `max_tokens`; each image borrows
//! exact-shape views of them), and runs a single preprocessed image through:
//!
//! ```text
//! patches [P,1200] f16 --patch GEMM--> x[1..=P] f32
//! x[0] = cls; x[1..=P] += pos_base   (add_rows_f32)
//! x = LayerNorm(x)                              (pre_layernorm, f32)
//! 23 x { ln_before -> q/k/v GEMM -> rope -> attention -> out_proj ->
//!        residual + lambda_1 ; ln_after -> fc1 -> GELU -> fc2 ->
//!        residual + lambda_2 }
//! merger: f32 -> f16 -> proj_in -> GELU -> proj_out  (no bias)
//! ```
//!
//! Weights are converted bf16 -> f16 on the host and uploaded once. The
//! stream is kept in f32 between layers (the reference computes the
//! residual stream in f32); GEMM inputs are f16 (the reference casts the
//! attention query input to f16-equivalent semantics via f16 GEMM
//! inputs), which is the same precision posture as the LM engine.

use super::vision::{PreparedImage, GRID, PATCH_LEN, pos_base, rope_tables};
use super::vision_kernels::{
    vision_add_rows_f32, vision_layernorm_f16, vision_layernorm_inplace_f32, vision_rope_f16,
    vision_residual_scale_add_f32, vision_bias_gelu_f16, vision_f32_to_f16,
};
use anyhow::{Context as _, Result, ensure, bail};
use cutile::api::{self, DeviceOpReshape};
use cutile::core::{bf16, f16};
use crate::kernels::fmha_prefill_causal_mapped;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext, value};
use cutile::cuda_core::{Context, Stream, memcpy_dtod_async, memcpy_htod_async};
use cutile::tensor::{IntoPartition, PartitionMut, Reshape, Tensor, ToHostVec};
use cutile::tile_kernel::TileKernel;
use memmap2::{Mmap, MmapOptions};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

/// Vision hidden size (the LM token hidden size is 2304, see `text_hidden_size`).
pub const HIDDEN: usize = 1024;
pub const NUM_LAYERS: usize = 23;
pub const HEADS: usize = 16;
pub const HEAD_DIM: usize = HIDDEN / HEADS; // 64
pub const INTERMEDIATE: usize = 4096; // hidden * mlp_ratio (4.0)
pub const TEXT_HIDDEN: usize = 2304;
pub const MERGER_HIDDEN: usize = 4096;
pub const ATTENTION_HEADS: usize = HEADS;

type DTensor<T> = Arc<Tensor<T>>;


fn to_f32_vec(view: &TensorView<'_>) -> Result<Vec<f32>> {
    let data = view.data();
    Ok(match view.dtype() {
        Dtype::BF16 => data
            .chunks_exact(2)
            .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect(),
        Dtype::F16 => data
            .chunks_exact(2)
            .map(|b| f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect(),
        Dtype::F32 => data
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        other => bail!("cannot convert {other:?} to f32"),
    })
}

fn to_f16_vec(view: &TensorView<'_>) -> Result<Vec<f16>> {
    let data = view.data();
    Ok(match view.dtype() {
        Dtype::BF16 => data
            .chunks_exact(2)
            .map(|b| f16::from_f32(bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32()))
            .collect(),
        Dtype::F16 => data
            .chunks_exact(2)
            .map(|b| f16::from_bits(u16::from_le_bytes([b[0], b[1]])))
            .collect(),
        Dtype::F32 => data
            .chunks_exact(4)
            .map(|b| f16::from_f32(f32::from_le_bytes([b[0], b[1], b[2], b[3]])))
            .collect(),
        other => bail!("cannot convert {other:?} to f16"),
    })
}

struct Checkpoint<'a> {
    tensors: HashMap<String, TensorView<'a>>,
}

impl<'a> Checkpoint<'a> {
    fn get(&self, name: &str) -> Result<&TensorView<'a>> {
        self.tensors.get(name).with_context(|| format!("tensor `{name}` not found in checkpoint"))
    }

    fn expect_shape(&self, name: &str, shape: &[usize]) -> Result<&TensorView<'a>> {
        let view = self.get(name)?;
        ensure!(view.shape() == shape, "`{name}`: expected shape {shape:?}, got {:?}", view.shape());
        Ok(view)
    }
}

fn upload_f16(stream: &Arc<Stream>, host: Vec<f16>, shape: &[usize]) -> Result<DTensor<f16>> {
    let expected: usize = shape.iter().product();
    ensure!(host.len() == expected, "f16 upload shape {shape:?} mismatch ({host_len} hosts)", host_len = host.len());
    let t = api::copy_host_vec_to_device(&Arc::new(host))
        .sync_on(stream)
        .map_err(|e| anyhow::anyhow!("H2D f16 copy failed: {e:?}"))?;
    let t = t.reshape(shape).context("f16 reshape failed")?;
    Ok(Arc::new(t))
}

fn upload_f32(stream: &Arc<Stream>, host: Vec<f32>, shape: &[usize]) -> Result<DTensor<f32>> {
    let expected: usize = shape.iter().product();
    ensure!(host.len() == expected, "f32 upload shape {shape:?} mismatch ({host_len} hosts)", host_len = host.len());
    let t = api::copy_host_vec_to_device(&Arc::new(host))
        .sync_on(stream)
        .map_err(|e| anyhow::anyhow!("H2D f32 copy failed: {e:?}"))?;
    let t = t.reshape(shape).context("f32 reshape failed")?;
    Ok(Arc::new(t))
}

struct Weights {
    patch_w: DTensor<f16>, // [hidden, patch_len]
    pos_table: Vec<f32>,  // [grid*grid, hidden] flattened
    cls: Vec<f32>,        // [hidden] class+position embedding (pre-LN source)
    ln_pre_w: DTensor<f16>,
    ln_pre_b: DTensor<f16>,
    wqkv: Vec<DTensor<f16>>,  // per layer: [3*hidden, hidden] fused q/k/v
    bqkv: Vec<DTensor<f16>>, // per layer: [3*hidden]
    ln1_w: Vec<DTensor<f16>>,
    ln1_b: Vec<DTensor<f16>>,
    ln2_w: Vec<DTensor<f16>>,
    ln2_b: Vec<DTensor<f16>>,
    lambda1: Vec<DTensor<f32>>,
    lambda2: Vec<DTensor<f32>>,
    out_proj: Vec<DTensor<f16>>,
    out_bias: Vec<DTensor<f16>>,
    fc1_w: Vec<DTensor<f16>>,
    fc1_b: Vec<DTensor<f16>>,
    fc2_w: Vec<DTensor<f16>>,
    fc2_b: Vec<DTensor<f16>>,
    proj_in: DTensor<f16>,  // [merger_hidden, merger_hidden]
    proj_out: DTensor<f16>, // [text_hidden, merger_hidden]
}

fn load_weights(model_dir: &Path, stream: &Arc<Stream>) -> Result<Weights> {
    let index_path = model_dir.join("model.safetensors.index.json");
    let index_text = std::fs::read_to_string(&index_path)
        .with_context(|| format!("failed to read {}", index_path.display()))?;
    let index: serde_json::Value = serde_json::from_str(&index_text).context("index.json parse")?;
    let weight_map: HashMap<String, String> =
        serde_json::from_value(index["weight_map"].clone()).context("weight_map parse")?;
    let mut shard_names: Vec<String> = weight_map.values().cloned().collect();
    shard_names.sort_unstable();
    shard_names.dedup();
    let mmaps: Vec<Mmap> = shard_names
        .iter()
        .map(|name| {
            let path = model_dir.join(name);
            let file = std::fs::File::open(&path)
                .with_context(|| format!("failed to open {}", path.display()))?;
            unsafe { MmapOptions::new().map(&file) }.context("mmap failed")
        })
        .collect::<Result<_>>()?;
    let mut tensors = HashMap::<String, TensorView>::new();
    for (i, name) in shard_names.iter().enumerate() {
        let st = SafeTensors::deserialize(&mmaps[i]).with_context(|| format!("failed to parse {name}"))?;
        for (key, view) in st.tensors() {
            tensors.insert(key, view);
        }
    }
    let ck = Checkpoint { tensors };

    let patch_w = upload_f16(
        stream,
        to_f16_vec(ck.expect_shape("model.visual.backbone.embeddings.patch_embedding.weight", &[HIDDEN, PATCH_LEN])?)?,
        &[HIDDEN, PATCH_LEN],
    )?;
    let pos_table = to_f32_vec(ck.expect_shape("model.visual.backbone.embeddings.position_embedding", &[GRID * GRID, HIDDEN])?)?;
    let class_embedding = to_f32_vec(ck.expect_shape("model.visual.backbone.embeddings.class_embedding", &[HIDDEN])?)?;
    let cls_pos = to_f32_vec(ck.expect_shape("model.visual.backbone.embeddings.cls_position_embedding", &[HIDDEN])?)?;
    let cls: Vec<f32> = class_embedding.iter().zip(cls_pos.iter()).map(|(a, b)| a + b).collect();

    let ln_pre_w = upload_f16(stream, to_f16_vec(ck.expect_shape("model.visual.backbone.ln_pre.weight", &[HIDDEN])?)?, &[HIDDEN])?;
    let ln_pre_b = upload_f16(stream, to_f16_vec(ck.expect_shape("model.visual.backbone.ln_pre.bias", &[HIDDEN])?)?, &[HIDDEN])?;

    // Per layer: fused q/k/v, rows [0..1024) = q, [1024..2048) = k, [2048..3072) = v.
    let mut wqkv = Vec::with_capacity(NUM_LAYERS);
    let mut bqkv = Vec::with_capacity(NUM_LAYERS);
    let mut ln1_w = Vec::with_capacity(NUM_LAYERS);
    let mut ln1_b = Vec::with_capacity(NUM_LAYERS);
    let mut ln2_w = Vec::with_capacity(NUM_LAYERS);
    let mut ln2_b = Vec::with_capacity(NUM_LAYERS);
    let mut lambda1 = Vec::with_capacity(NUM_LAYERS);
    let mut lambda2 = Vec::with_capacity(NUM_LAYERS);
    let mut out_proj = Vec::with_capacity(NUM_LAYERS);
    let mut out_bias = Vec::with_capacity(NUM_LAYERS);
    let mut fc1_w = Vec::with_capacity(NUM_LAYERS);
    let mut fc1_b = Vec::with_capacity(NUM_LAYERS);
    let mut fc2_w = Vec::with_capacity(NUM_LAYERS);
    let mut fc2_b = Vec::with_capacity(NUM_LAYERS);

    for i in 0..NUM_LAYERS {
        let prefix = format!("model.visual.backbone.layers.{i}");
        let q_w = to_f16_vec(ck.expect_shape(&format!("{prefix}.self_attn.q_proj.weight"), &[HIDDEN, HIDDEN])?)?;
        let k_w = to_f16_vec(ck.expect_shape(&format!("{prefix}.self_attn.k_proj.weight"), &[HIDDEN, HIDDEN])?)?;
        let v_w = to_f16_vec(ck.expect_shape(&format!("{prefix}.self_attn.v_proj.weight"), &[HIDDEN, HIDDEN])?)?;
        let q_b = to_f16_vec(ck.expect_shape(&format!("{prefix}.self_attn.q_proj.bias"), &[HIDDEN])?)?;
        let k_b = to_f16_vec(ck.expect_shape(&format!("{prefix}.self_attn.k_proj.bias"), &[HIDDEN])?)?;
        let v_b = to_f16_vec(ck.expect_shape(&format!("{prefix}.self_attn.v_proj.bias"), &[HIDDEN])?)?;
        let mut wqkv_h = Vec::with_capacity(3 * HIDDEN * HIDDEN);
        let mut bqkv_h = Vec::with_capacity(3 * HIDDEN);
        wqkv_h.extend_from_slice(&q_w);
        wqkv_h.extend_from_slice(&k_w);
        wqkv_h.extend_from_slice(&v_w);
        bqkv_h.extend_from_slice(&q_b);
        bqkv_h.extend_from_slice(&k_b);
        bqkv_h.extend_from_slice(&v_b);
        wqkv.push(upload_f16(stream, wqkv_h, &[3 * HIDDEN, HIDDEN])?);
        bqkv.push(upload_f16(stream, bqkv_h, &[3 * HIDDEN])?);

        ln1_w.push(upload_f16(stream, to_f16_vec(ck.expect_shape(&format!("{prefix}.ln_1.weight"), &[HIDDEN])?)?, &[HIDDEN])?);
        ln1_b.push(upload_f16(stream, to_f16_vec(ck.expect_shape(&format!("{prefix}.ln_1.bias"), &[HIDDEN])?)?, &[HIDDEN])?);
        ln2_w.push(upload_f16(stream, to_f16_vec(ck.expect_shape(&format!("{prefix}.ln_2.weight"), &[HIDDEN])?)?, &[HIDDEN])?);
        ln2_b.push(upload_f16(stream, to_f16_vec(ck.expect_shape(&format!("{prefix}.ln_2.bias"), &[HIDDEN])?)?, &[HIDDEN])?);
        lambda1.push(upload_f32(stream, to_f32_vec(ck.expect_shape(&format!("{prefix}.ls_1.gamma"), &[HIDDEN])?)?, &[HIDDEN])?);
        lambda2.push(upload_f32(stream, to_f32_vec(ck.expect_shape(&format!("{prefix}.ls_2.gamma"), &[HIDDEN])?)?, &[HIDDEN])?);

        out_proj.push(upload_f16(stream, to_f16_vec(ck.expect_shape(&format!("{prefix}.self_attn.out_proj.weight"), &[HIDDEN, HIDDEN])?)?, &[HIDDEN, HIDDEN])?);
        out_bias.push(upload_f16(stream, to_f16_vec(ck.expect_shape(&format!("{prefix}.self_attn.out_proj.bias"), &[HIDDEN])?)?, &[HIDDEN])?);
        fc1_w.push(upload_f16(stream, to_f16_vec(ck.expect_shape(&format!("{prefix}.mlp.c_fc.weight"), &[INTERMEDIATE, HIDDEN])?)?, &[INTERMEDIATE, HIDDEN])?);
        fc1_b.push(upload_f16(stream, to_f16_vec(ck.expect_shape(&format!("{prefix}.mlp.c_fc.bias"), &[INTERMEDIATE])?)?, &[INTERMEDIATE])?);
        fc2_w.push(upload_f16(stream, to_f16_vec(ck.expect_shape(&format!("{prefix}.mlp.c_proj.weight"), &[HIDDEN, INTERMEDIATE])?)?, &[HIDDEN, INTERMEDIATE])?);
        fc2_b.push(upload_f16(stream, to_f16_vec(ck.expect_shape(&format!("{prefix}.mlp.c_proj.bias"), &[HIDDEN])?)?, &[HIDDEN])?);
    }

    let proj_in = upload_f16(stream, to_f16_vec(ck.expect_shape("model.visual.proj_in.weight", &[MERGER_HIDDEN, MERGER_HIDDEN])?)?, &[MERGER_HIDDEN, MERGER_HIDDEN])?;
    let proj_out = upload_f16(stream, to_f16_vec(ck.expect_shape("model.visual.proj_out.weight", &[TEXT_HIDDEN, MERGER_HIDDEN])?)?, &[TEXT_HIDDEN, MERGER_HIDDEN])?;

    Ok(Weights {
        patch_w, pos_table, cls, ln_pre_w, ln_pre_b,
        wqkv, bqkv, ln1_w, ln1_b, ln2_w, ln2_b,
        lambda1, lambda2, out_proj, out_bias,
        fc1_w, fc1_b, fc2_w, fc2_b,
        proj_in, proj_out,
    })
}

/// Per-stage intermediates returned by [`VisionEncoder::encode_with_dump`].
#[derive(Default)]
pub struct VisionDump {
    /// `[S * HIDDEN]` stream after patch GEMM + position-embedding add + cls row
    pub embeddings: Vec<f32>,
    /// `[S * HIDDEN]` stream after the pre-LayerNorm
    pub pre_ln: Vec<f32>,
    /// `[NUM_LAYERS][S * HIDDEN]` output of each encoder layer
    pub layers: Vec<Vec<f32>>,
    /// `[N * TEXT_HIDDEN]` merger output (pooler_output)
    pub pooler_output: Vec<f32>,
}


/// Non-owning host copy of an f32 stream buffer for the debug dump.
fn host_copy_f32(t: &Tensor<f32>, stream: &Arc<Stream>) -> Result<Vec<f32>> {
    let alias = unsafe { t.into_shared_alias() };
    alias
        .to_host_vec()
        .sync_on(stream)
        .map_err(|e| anyhow::anyhow!("D2H copy failed: {e:?}"))
}

/// Every per-image device buffer, allocated once for `max_tokens` (flat;
/// see [`view`]) so an image request allocates nothing but its output.
struct Scratch {
    patches: Tensor<f16>, // [P, PATCH_LEN]
    pos: Tensor<f32>,     // [S, HIDDEN]
    cos: Tensor<f32>,     // [S, 32]
    sin: Tensor<f32>,     // [S, 32]
    x_a: Tensor<f32>,     // [S, HIDDEN]
    x_b: Tensor<f32>,     // [S, HIDDEN]
    y16: Tensor<f16>,     // [S, HIDDEN]
    qkv: Tensor<f32>,     // [S, 3 * HIDDEN]
    q16: Tensor<f16>,     // [S, HEADS, HEAD_DIM]
    k16: Tensor<f16>,     // [HEADS, S, HEAD_DIM]
    v16: Tensor<f16>,     // [HEADS, S, HEAD_DIM]
    att: Tensor<f16>,     // [S, HEADS, HEAD_DIM]
    o: Tensor<f32>,       // [S, HIDDEN]
    h32: Tensor<f32>,     // [S, INTERMEDIATE]
    h16: Tensor<f16>,     // [S, INTERMEDIATE]
    z16: Tensor<f16>,     // [P, HIDDEN]
    merger_h32: Tensor<f32>, // [N, MERGER_HIDDEN]
    merger_h16: Tensor<f16>, // [N, MERGER_HIDDEN]
    out: Tensor<f32>,     // [N, TEXT_HIDDEN]
}

impl Scratch {
    fn alloc(stream: &Arc<Stream>, max_tokens: usize) -> Result<Self> {
        let n = max_tokens;
        let p = n * super::vision::PATCHES_PER_TOKEN;
        let s = p + 1;
        let f32s = |len: usize| -> Result<Tensor<f32>> {
            api::zeros::<f32>(&[len]).sync_on(stream).map_err(|e| anyhow::anyhow!("alloc {len} f32: {e:?}"))
        };
        let f16s = |len: usize| -> Result<Tensor<f16>> {
            api::zeros::<f16>(&[len]).sync_on(stream).map_err(|e| anyhow::anyhow!("alloc {len} f16: {e:?}"))
        };
        Ok(Self {
            patches: f16s(p * PATCH_LEN)?,
            pos: f32s(s * HIDDEN)?,
            cos: f32s(s * 32)?,
            sin: f32s(s * 32)?,
            x_a: f32s(s * HIDDEN)?,
            x_b: f32s(s * HIDDEN)?,
            y16: f16s(s * HIDDEN)?,
            qkv: f32s(s * 3 * HIDDEN)?,
            q16: f16s(s * HIDDEN)?,
            k16: f16s(s * HIDDEN)?,
            v16: f16s(s * HIDDEN)?,
            att: f16s(s * HIDDEN)?,
            o: f32s(s * HIDDEN)?,
            h32: f32s(s * INTERMEDIATE)?,
            h16: f16s(s * INTERMEDIATE)?,
            z16: f16s(p * HIDDEN)?,
            merger_h32: f32s(n * MERGER_HIDDEN)?,
            merger_h16: f16s(n * MERGER_HIDDEN)?,
            out: f32s(n * TEXT_HIDDEN)?,
        })
    }
}

/// A contiguous `shape` view of the start of `buf`.
///
/// SAFETY: `buf` must outlive every use of the view, and at most one view of
/// a buffer may be live at a time (each encode makes one per buffer and
/// synchronizes before returning).
unsafe fn view<T: cutile::DType>(buf: &Tensor<T>, shape: &[usize]) -> Tensor<T> {
    assert!(shape.iter().product::<usize>() <= buf.size(), "view {shape:?} exceeds its buffer");
    let shape: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
    let mut strides = vec![1i32; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    unsafe { Tensor::borrow_raw_parts(dptr(buf), buf.context().clone(), shape, strides) }
}

/// Uploads `host` into the start of `buf` (async; the caller synchronizes
/// before `host` is dropped).
fn upload<T: cutile::DType>(stream: &Arc<Stream>, buf: &Tensor<T>, host: &[T]) -> Result<()> {
    ensure!(host.len() <= buf.size(), "upload of {} exceeds its buffer", host.len());
    unsafe { memcpy_htod_async(dptr(buf), host.as_ptr(), host.len(), stream) }
        .map_err(|e| anyhow::anyhow!("H2D upload failed: {e:?}"))
}

/// Host-side image preprocessing plus torch-free weight loading and the
/// 23-layer GPU forward pass. Not reentrant.
pub struct VisionEncoder {
    stream: Arc<Stream>,
    max_tokens: usize,
    eps: f32,
    weights: Weights,
    scratch: Scratch,
    // Zero bias for the merger's gelu (projector_bias = false).
    zero_bias_4k: Arc<Tensor<f16>>,
}

impl VisionEncoder {
    /// Load vision weights for `model_dir` and allocate the scratch buffers.
    /// `max_tokens` bounds the LM token count per image.
    pub fn load(model_dir: &Path, max_tokens: usize) -> Result<Self> {
        let device = Context::new(0).map_err(|e| anyhow::anyhow!("CUDA init failed: {e:?}"))?;
        let stream = device
            .new_stream()
            .map_err(|e| anyhow::anyhow!("stream creation failed: {e:?}"))?;

        let weights = load_weights(model_dir, &stream)?;
        let scratch = Scratch::alloc(&stream, max_tokens)?;

        let zero_bias_4k = Arc::new(
            api::zeros::<f16>(&[MERGER_HIDDEN])
                .sync_on(&stream)
                .map_err(|e| anyhow::anyhow!("alloc zero bias: {e:?}"))?,
        );

        Ok(VisionEncoder {
            stream,
            max_tokens,
            eps: 1e-5,
            weights,
            scratch,
            zero_bias_4k,
        })
    }
}

impl VisionEncoder {
    /// Run one image through the encoder and return its `pooler_output`
    /// `[num_tokens, TEXT_HIDDEN]` f32 (flattened `[num_tokens * TEXT_HIDDEN]`).
    pub fn encode(&mut self, prepared: &PreparedImage) -> Result<Vec<f32>> {
        let mut sink = Vec::new();
        let out = self.encode_inner(prepared, false, &mut sink)?;
        out.to_host_vec().sync_on(&self.stream).map_err(|e| anyhow::anyhow!("out D2H failed: {e:?}"))
    }

    /// Uploads `rows` rows of f32 (`rows * TEXT_HIDDEN` values) as a device
    /// tensor `[rows, TEXT_HIDDEN]`, allocating on the encoder's stream.
    /// This is the form the engine's image injection consumes.
    pub fn tensor_from_host(&mut self, host: Vec<f32>, rows: usize) -> Result<Arc<Tensor<f32>>> {
        use cutile::api;
        debug_assert_eq!(host.len(), rows * TEXT_HIDDEN);
        let dev = api::copy_host_vec_to_device(&Arc::new(host))
            .reshape(&[rows, TEXT_HIDDEN])
            .sync_on(&self.stream)
            .map_err(|e| anyhow::anyhow!("pooler output H2D failed: {e:?}"))?;
        Ok(Arc::new(dev))
    }

    /// Like [`Self::encode`], but returns the pooler output as a device
    /// tensor `[num_tokens, TEXT_HIDDEN]`. This is the form the engine's
    /// image injection consumes.
    pub fn encode_device(&mut self, prepared: &PreparedImage) -> Result<Arc<Tensor<f32>>> {
        let mut sink = Vec::new();
        let out = self.encode_inner(prepared, false, &mut sink)?;
        let n = prepared.num_tokens();
        // Its own copy: the scratch output is overwritten by the next image.
        let dev = api::zeros::<f32>(&[n, TEXT_HIDDEN])
            .sync_on(&self.stream)
            .map_err(|e| anyhow::anyhow!("alloc pooler output: {e:?}"))?;
        unsafe { memcpy_dtod_async::<u8>(dptr(&dev), dptr(&out), n * TEXT_HIDDEN * 4, &self.stream) }
            .map_err(|e| anyhow::anyhow!("pooler output D2D failed: {e:?}"))?;
        // The engine reads it on its own stream.
        self.stream.synchronize().map_err(|e| anyhow::anyhow!("encoder sync failed: {e:?}"))?;
        Ok(Arc::new(dev))
    }

    /// Like `encode`, but also returns the per-stage intermediates:
    /// `embeddings` (pre-pre_LN stream), `pre_ln`, `layers[NN]` (output of
    /// each encoder layer) and `pooler_output`. Used by the (ignored) golden
    /// test.
    pub fn encode_with_dump(&mut self, prepared: &PreparedImage) -> Result<VisionDump> {
        let mut sink = Vec::new();
        let out = self.encode_inner(prepared, true, &mut sink)?;
        let pooler_output = out.to_host_vec().sync_on(&self.stream).map_err(|e| anyhow::anyhow!("out D2H failed: {e:?}"))?;
        let mut embeddings = vec![];
        let mut pre_ln = vec![];
        let mut layers = Vec::new();
        for (name, data) in sink {
            if name == "embeddings" {
                embeddings = data;
            } else if name == "pre_ln" {
                pre_ln = data;
            } else if name.starts_with("layer_") {
                layers.push(data);
            }
        }
        Ok(VisionDump {
            embeddings,
            pre_ln,
            layers,
            pooler_output,
        })
    }

    /// The full encode pipeline; returns a view of the scratch output
    /// `[num_tokens, TEXT_HIDDEN]` (valid until the next encode). When
    /// `with_dump` is set, pushes the named host-side stage tensors into
    /// `host_dump` (each a copy of the stream at that point).
    fn encode_inner(
        &mut self,
        prepared: &PreparedImage,
        with_dump: bool,
        host_dump: &mut Vec<(String, Vec<f32>)>,
    ) -> Result<Tensor<f32>> {
        let rows = prepared.rows;
        let cols = prepared.cols;
        let n_tokens = prepared.num_tokens();
        let p = prepared.num_patches();
        let s = prepared.seq_len();
        ensure!(
            n_tokens <= self.max_tokens,
            "image has {n_tokens} tokens, max enabled is {}",
            self.max_tokens
        );
        let stream = self.stream.clone();
        let ctx = ExecutionContext::new(stream.clone());

        ensure!(
            prepared.patches.len() == p * PATCH_LEN,
            "image has {} patch values, expected {}",
            prepared.patches.len(),
            p * PATCH_LEN
        );
        // SAFETY (every `view` below): views of `self.scratch`, one per
        // buffer, all dead (or synchronized) before this returns.
        let sc = &self.scratch;

        // --- Upload per-image host data -------------------------------------
        let pos_base_vec = pos_base(&self.weights.pos_table, &self.weights.cls, rows, cols);
        let (cos, sin) = rope_tables(rows, cols);
        upload(&stream, &sc.patches, &prepared.patches)?;
        upload(&stream, &sc.pos, &pos_base_vec)?;
        upload(&stream, &sc.cos, &cos)?;
        upload(&stream, &sc.sin, &sin)?;
        // The host vectors must outlive the async copies.
        stream.synchronize().map_err(|e| anyhow::anyhow!("upload sync failed: {e:?}"))?;
        drop((pos_base_vec, cos, sin));
        let patches = unsafe { view(&sc.patches, &[p, PATCH_LEN]) };
        let pos_dev = unsafe { view(&sc.pos, &[s, HIDDEN]) };
        let cos_dev = unsafe { view(&sc.cos, &[s, 32]) };
        let sin_dev = unsafe { view(&sc.sin, &[s, 32]) };

        // --- Buffers (exact per-image shapes over the scratch) --------------
        let mut x_a = unsafe { view(&sc.x_a, &[s, HIDDEN]) };
        let mut x_b = unsafe { view(&sc.x_b, &[s, HIDDEN]) };
        let mut y16 = unsafe { view(&sc.y16, &[s, HIDDEN]) };
        let qkv = unsafe { view(&sc.qkv, &[s, 48, 64]) };
        let mut q16 = unsafe { view(&sc.q16, &[s, HEADS, HEAD_DIM]) };
        let mut k16 = unsafe { view(&sc.k16, &[HEADS, s, HEAD_DIM]) };
        let mut v16 = unsafe { view(&sc.v16, &[HEADS, s, HEAD_DIM]) };
        let o = unsafe { view(&sc.o, &[s, HIDDEN]) };
        let h32 = unsafe { view(&sc.h32, &[s, INTERMEDIATE]) };
        let mut h16 = unsafe { view(&sc.h16, &[s, INTERMEDIATE]) };

        // --- Patch GEMM: x_a rows 1..=p = patch_w @ patches^T ----------------
        {
            let x_a_ptr = dptr(&x_a) + (HIDDEN * 4) as u64; // row 1
            let pw = &self.weights.patch_w;
            unsafe {
                crate::cublas::gemm_f16_f32out_raw(&ctx, dptr(pw), dptr(&patches), x_a_ptr, HIDDEN, p, PATCH_LEN)?
            }
        }

        // --- Seed the residual stream: row 0 = cls, rows 1..=p = patches+pos --
        {
            let out_part = (&mut x_b).partition([1, HIDDEN]).map([1, 1], s as u32);
            unsafe {
                vision_add_rows_f32(out_part, &x_a, &pos_dev)
                    .generics(vec![HIDDEN.to_string()])
                    .execute(&ctx)
                    .map_err(|e| anyhow::anyhow!("vision_add_rows_f32 failed: {e:?}"))?;
            }
        }

        if with_dump {
            let data = host_copy_f32(&x_b, &stream)?;
            host_dump.push(("embeddings".to_string(), data));
        }

        // --- pre_layernorm (f32, in place over the stream) --------------------
        {
            let out_part = (&mut x_a).partition([1, HIDDEN]).map([1, 1], s as u32);
            unsafe {
                vision_layernorm_inplace_f32(
                    out_part,
                    &x_b,
                    &*self.weights.ln_pre_w,
                    &*self.weights.ln_pre_b,
                    self.eps,
                )
                .generics(vec![HIDDEN.to_string()])
                .execute(&ctx)
                .map_err(|e| anyhow::anyhow!("vision_layernorm_inplace_f32 failed: {e:?}"))?;
            }
        }

        if with_dump {
            let data = host_copy_f32(&x_a, &stream)?;
            host_dump.push(("pre_ln".to_string(), data));
        }

        let mut att = unsafe { view(&sc.att, &[s, HEADS, HEAD_DIM]) };
        let mut z16 = unsafe { view(&sc.z16, &[p, HIDDEN]) };
        let merger_h32 = unsafe { view(&sc.merger_h32, &[n_tokens, MERGER_HIDDEN]) };
        let mut merger_h16 = unsafe { view(&sc.merger_h16, &[n_tokens, MERGER_HIDDEN]) };
        let out = unsafe { view(&sc.out, &[n_tokens, TEXT_HIDDEN]) };

        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        let even_k: i32 = if s % FMHA_BN == 0 { 1 } else { 0 };
        let fmha_ntb = (s.div_ceil(FMHA_BM) * HEADS) as u32;

        for layer in 0..NUM_LAYERS {
            let w = &self.weights;

            // ln_before -> y16
            {
                let out_part = (&mut y16).partition([1, HIDDEN]).map([1, 1], s as u32);
                unsafe {
                    vision_layernorm_f16(
                        out_part,
                        &x_a,
                        &*w.ln1_w[layer],
                        &*w.ln1_b[layer],
                        self.eps,
                    )
                    .generics(vec![HIDDEN.to_string()])
                    .execute(&ctx)
                    .map_err(|e| anyhow::anyhow!("vision_layernorm_f16 (ln_before) failed: {e:?}"))?;
                }
            }

            // qkv GEMM: m = 3*HIDDEN, n = s, k = HIDDEN
            unsafe {
                crate::cublas::gemm_f16_f32out_raw(&ctx, dptr(&w.wqkv[layer]), dptr(&y16), dptr(&qkv), 3 * HIDDEN, s, HIDDEN)?
            }

            // rope: q (token-major), k/v (head-major)
            {
                let out_part = (&mut q16).partition([1, 1, HEAD_DIM]).map([1, 1, 1], (s * HEADS) as u32);
                unsafe {
                    vision_rope_f16(out_part, &qkv, &*w.bqkv[layer], &cos_dev, &sin_dev, 0i32, 1i32)
                        .execute(&ctx)
                        .map_err(|e| anyhow::anyhow!("vision_rope_f16 (q) failed: {e:?}"))?;
                }
            }
            {
                let out_part = (&mut k16).partition([1, 1, HEAD_DIM]).map([1, 1, 1], (s * HEADS) as u32);
                unsafe {
                    vision_rope_f16(out_part, &qkv, &*w.bqkv[layer], &cos_dev, &sin_dev, 16i32, 1i32)
                        .execute(&ctx)
                        .map_err(|e| anyhow::anyhow!("vision_rope_f16 (k) failed: {e:?}"))?;
                }
            }
            {
                let out_part = (&mut v16).partition([1, 1, HEAD_DIM]).map([1, 1, 1], (s * HEADS) as u32);
                unsafe {
                    vision_rope_f16(out_part, &qkv, &*w.bqkv[layer], &cos_dev, &sin_dev, 32i32, 0i32)
                        .execute(&ctx)
                        .map_err(|e| anyhow::anyhow!("vision_rope_f16 (v) failed: {e:?}"))?;
                }
            }

            // attention: fmha (non-causal) -> att [s, HEADS, HEAD_DIM] f16
            {
                let out_part = att.partition([FMHA_BM, 1, HEAD_DIM]).map([1, 1, 1], fmha_ntb);
                let result = unsafe {
                    fmha_prefill_causal_mapped(
                        value(out_part),
                        value(&q16),
                        value(&k16),
                        value(&v16),
                        value(scale),
                        value(1i32),
                        value(s as i32),
                        value(0i32),
                    )
                    .generics(vec![
                        FMHA_BM.to_string(),
                        FMHA_BN.to_string(),
                        HEAD_DIM.to_string(),
                        "0".to_string(),
                        even_k.to_string(),
                        FMHA_LAT.to_string(),
                        "1".to_string(),
                        "1".to_string(),
                        "1".to_string(),
                    ])
                    .execute(&ctx)?
                };
                att = result.0.unpartition();
            }

            // out_proj: o = att @ out_proj.T (+ bias added by residual kernel)
            unsafe {
                crate::cublas::gemm_f16_f32out_raw(
                    &ctx,
                    dptr(&w.out_proj[layer]),
                    dptr(&att),
                    dptr(&o),
                    HIDDEN,
                    s,
                    HIDDEN,
                )?
            }

            // residual + lambda_1 * (attn_out + out_bias) into x_b
            {
                let out_part = (&mut x_b).partition([1, HIDDEN]).map([1, 1], s as u32);
                unsafe {
                    vision_residual_scale_add_f32(
                        out_part,
                        &x_a,
                        &o,
                        &*w.lambda1[layer],
                        &*w.out_bias[layer],
                    )
                    .generics(vec![HIDDEN.to_string()])
                    .execute(&ctx)
                    .map_err(|e| anyhow::anyhow!("vision_residual_scale_add_f32 (attn) failed: {e:?}"))?;
                }
            }
            std::mem::swap(&mut x_a, &mut x_b); // x_a = post-attention stream

            // ln_after -> y16
            {
                let out_part = (&mut y16).partition([1, HIDDEN]).map([1, 1], s as u32);
                unsafe {
                    vision_layernorm_f16(
                        out_part,
                        &x_a,
                        &*w.ln2_w[layer],
                        &*w.ln2_b[layer],
                        self.eps,
                    )
                    .generics(vec![HIDDEN.to_string()])
                    .execute(&ctx)
                    .map_err(|e| anyhow::anyhow!("vision_layernorm_f16 (ln_after) failed: {e:?}"))?;
                }
            }

            // fc1 GEMM: h32 = y16 @ fc1_w.T ; m = INTERMEDIATE, n = s, k = HIDDEN
            unsafe {
                crate::cublas::gemm_f16_f32out_raw(
                    &ctx,
                    dptr(&w.fc1_w[layer]),
                    dptr(&y16),
                    dptr(&h32),
                    INTERMEDIATE,
                    s,
                    HIDDEN,
                )?
            }
            {
                let out_part = (&mut h16).partition([1, INTERMEDIATE]).map([1, 1], s as u32);
                unsafe {
                    vision_bias_gelu_f16(
                        out_part,
                        &h32,
                        &*w.fc1_b[layer],
                    )
                    .generics(vec![INTERMEDIATE.to_string()])
                    .execute(&ctx)
                    .map_err(|e| anyhow::anyhow!("vision_bias_gelu_f16 (fc1) failed: {e:?}"))?;
                }
            }

            // fc2 GEMM: o = h16 @ fc2_w.T ; m = HIDDEN, n = s, k = INTERMEDIATE
            unsafe {
                crate::cublas::gemm_f16_f32out_raw(
                    &ctx,
                    dptr(&w.fc2_w[layer]),
                    dptr(&h16),
                    dptr(&o),
                    HIDDEN,
                    s,
                    INTERMEDIATE,
                )?
            }

            // residual + lambda_2 * (mlp_out + fc2_bias) into x_b
            {
                let out_part = (&mut x_b).partition([1, HIDDEN]).map([1, 1], s as u32);
                unsafe {
                    vision_residual_scale_add_f32(
                        out_part,
                        &x_a,
                        &o,
                        &*w.lambda2[layer],
                        &*w.fc2_b[layer],
                    )
                    .generics(vec![HIDDEN.to_string()])
                    .execute(&ctx)
                    .map_err(|e| anyhow::anyhow!("vision_residual_scale_add_f32 (mlp) failed: {e:?}"))?;
                }
            }
            std::mem::swap(&mut x_a, &mut x_b); // x_a = post-MLP stream
            if with_dump {
                let data = host_copy_f32(&x_a, &stream)?;
                host_dump.push((format!("layer_{layer:02}"), data));
            }
        }

        // --- merger: drop class row, f32 -> f16 ------------------------------
        {
            let out_part = (&mut z16).partition([1, HIDDEN]).map([1, 1], p as u32);
            unsafe {
                vision_f32_to_f16(out_part, &x_a)
                    .generics(vec![HIDDEN.to_string()])
                    .execute(&ctx)
                    .map_err(|e| anyhow::anyhow!("vision_f32_to_f16 failed: {e:?}"))?;
            }
        }

        // proj_in GEMM: merger_h32 = z16 @ proj_in.T ; m = MERGER_HIDDEN, n = N, k = 4*HIDDEN
        {
            let z16_flat = z16.reshape(&[n_tokens, MERGER_HIDDEN]).map_err(|e| anyhow::anyhow!("z16 reshape failed: {e:?}"))?;
            unsafe {
                crate::cublas::gemm_f16_f32out_raw(
                    &ctx,
                    dptr(&self.weights.proj_in),
                    dptr(&z16_flat),
                    dptr(&merger_h32),
                    MERGER_HIDDEN,
                    n_tokens,
                    MERGER_HIDDEN,
                )?
            }
        }
        {
            let out_part = (&mut merger_h16).partition([1, MERGER_HIDDEN]).map([1, 1], n_tokens as u32);
            unsafe {
                vision_bias_gelu_f16(
                    out_part,
                    &merger_h32,
                    &*self.zero_bias_4k,
                )
                .generics(vec![MERGER_HIDDEN.to_string()])
                .execute(&ctx)
                .map_err(|e| anyhow::anyhow!("vision_bias_gelu_f16 (proj_in) failed: {e:?}"))?;
            }
        }

        // proj_out GEMM: out = merger_h16 @ proj_out.T ; m = TEXT_HIDDEN, n = N, k = MERGER_HIDDEN
        unsafe {
            crate::cublas::gemm_f16_f32out_raw(
                &ctx,
                dptr(&self.weights.proj_out),
                dptr(&merger_h16),
                dptr(&out),
                TEXT_HIDDEN,
                n_tokens,
                MERGER_HIDDEN,
            )?
        }

        Ok(out)
    }
}

const FMHA_BM: usize = 64;
const FMHA_BN: usize = 64;
const FMHA_LAT: usize = 2;

/// Raw device pointer for a tensor.
fn dptr<T: cutile::DType>(t: &Tensor<T>) -> u64 {
    t.device_pointer().cu_deviceptr()
}
