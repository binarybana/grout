//! Speculative greedy decoding with Inkling-2-Mini's own draft head
//! (`mtp.safetensors`, `mtp_config`): a DSpark/DFlare block drafter.
//!
//! # Draft
//! Each round drafts 7 tokens in one forward of 3 small dense layers over a
//! block of 8 positions `p .. p + 8`: the anchor (the last committed token,
//! at position `p`) embedded with the target's `embed` + `embed_norm`, then 7
//! copies of `mask_embed`. Attention inside the block is bidirectional; it
//! also sees context K/V that each draft layer builds from the target's
//! features ("taps") at every committed position (all of them for the global
//! layer, the 1024 before the block for local layers). Rows 1..8 of the
//! final hidden state predict the tokens *at* positions `p + 1 .. p + 8`:
//! their base logits (target LM head) are corrected one step at a time by
//! a rank-256 recurrent "Markov" head fed with the previously drafted token,
//! whose `hidden_out` projection is folded into the LM head at load time.
//!
//! # Taps
//! `target_layer_ids = [5, 23, 41, 48]` are layer *visits* (loop passes
//! counted): the running partial block `h` at the input of visits 5, 23 and
//! 41, and the target's final-norm output. The target records them in
//! `Buffers::taps` for every token of a prefill chunk or verify.
//!
//! # Round
//! `verify` runs the anchor and the 7 drafts through the target at
//! `p .. p + 8` without advancing it: the conv inputs are recorded instead of
//! advancing the conv states, and every row gets logits and a device
//! argmax. With `k` drafts accepted, `commit(k + 1)` rebuilds the conv
//! states after token `k` and writes the draft context K/V for the 8
//! verified rows (rows past `k` are overwritten by the next block). The next
//! anchor is the target's argmax at row `k`.
//!
//! Every per-round scalar lives in `Buffers::spec` (`SPEC_*` slots), so the
//! commit, draft and verify phases are each captured once as CUDA graphs.
//!
//! Numerics follow vLLM's `vllm/models/inkling2/nvidia/dspark.py` (and
//! `ops/dspark.py`), but in fp32 activations with f16 weights rather than
//! bf16 throughout.

use super::config::{
    HEAD_DIM, HIDDEN, KV_DIM, MTP_BLOCK, MTP_INTERMEDIATE, MTP_LAYERS, MTP_RANK, MTP_TAPS,
    NUM_HEADS, NUM_KV_HEADS, Q_DIM,
};
use super::dspark_kernels::{
    add_rms_norm, argmax_final, draft_attn_merge, draft_attn_split, fill_mask, head_norm_rope,
    markov_logits_argmax, markov_step, mix_rmsnorm, silu_mul,
};
use super::engine::{ARGMAX_NP, FwdMode, InklingEngine, InklingOutput, Q8_ROWS, RawGraph};
use super::kernels::{embed_norm, q8_dequant};
use super::weights::{self, DTensor, MtpWeights};
use anyhow::{Context as _, Result, anyhow, bail, ensure};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{memcpy_dtoh_async, memcpy_htod_async};
use cutile::tensor::{Reshape, Tensor};
use cutile::tile_kernel::TileKernel;
use std::sync::Arc;
use std::time::Instant;

/// `Buffers::spec` slots.
/// Position of row 0 of the taps whose draft context K/V `write_ctx` writes.
pub(super) const SPEC_CTX_POS: usize = 0;
/// Taps row of the last committed token before the anchor (`f_rnn`).
pub(super) const SPEC_FRNN_ROW: usize = 1;
/// Anchor position `p` (the draft block covers `p .. p + 8`).
pub(super) const SPEC_ANCHOR_POS: usize = 2;
/// Tokens of the last verify to commit.
pub(super) const SPEC_COMMIT_N: usize = 3;

/// Draft tokens per round.
pub const DRAFT_TOKENS: usize = MTP_BLOCK - 1;

const CH: usize = 256;
const ROW_CH: usize = weights::MESSAGE_GATE_HALF;
const QKV_COLS: usize = Q_DIM + 2 * KV_DIM;
const ATTN_BN: usize = 64;
const ATTN_SPLITS: usize = 16;
/// Padded query rows of the block attention's MMA tile.
const Q_ROWS: usize = 16;
const LOGITS_BR: usize = 64;

fn dptr<T: cutile::DType>(t: &Tensor<T>) -> u64 {
    t.device_pointer().cu_deviceptr()
}

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("kernel `{name}` failed: {e:?}")
}

/// The loaded draft head and its device state.
pub struct Dspark {
    w: MtpWeights,
    /// `softmax(fuse_weight)` rows: draft layers 0..3, then the Markov head.
    alpha: [[f32; MTP_TAPS]; MTP_LAYERS + 1],
    /// Per draft layer: 0 for global, else the sliding window.
    window: [usize; MTP_LAYERS],
    eps: f32,
    /// LM head folded with `hidden_out`: `[vocab, MTP_RANK]` f16 and `[vocab]`.
    wf: DTensor<f16>,
    bf: DTensor<f32>,
    /// neox RoPE tables `[max_seq, HEAD_DIM / 2]`.
    cos: DTensor<f32>,
    sin: DTensor<f32>,
    /// Per draft layer `[NUM_KV_HEADS, max_seq, HEAD_DIM]` K and V.
    cache: Vec<(DTensor<f16>, DTensor<f16>)>,
    // Block activations.
    x: DTensor<f32>,
    dx: DTensor<f32>,
    y16: DTensor<f16>,
    qkv: DTensor<f32>,
    q16: DTensor<f16>,
    attn_acc: DTensor<f32>,
    attn_m: DTensor<f32>,
    attn_l: DTensor<f32>,
    attn16: DTensor<f16>,
    gu: DTensor<f32>,
    act16: DTensor<f16>,
    /// `[MTP_BLOCK, 2H]` f16: final draft hidden `hN` | `f_rnn`.
    hcat: DTensor<f16>,
    /// `[MTP_BLOCK, vocab]` target logits of every `hcat` row; `base` is
    /// rows 1.. (the mask rows) as `[DRAFT_TOKENS, vocab]` base logits. Then
    /// the `[DRAFT_TOKENS, 3 * rank]` Markov context.
    base8: DTensor<f32>,
    base: DTensor<f32>,
    rctx: DTensor<f32>,
    state: DTensor<f32>,
    latent: DTensor<f32>,
    mp_v: DTensor<f32>,
    mp_i: DTensor<i32>,
    // Context K/V staging, `t_max` rows.
    ctx16: DTensor<f16>,
    ctxkv: DTensor<f32>,
}

/// Lazily captured graphs of the speculative phases, per conv parity.
#[derive(Default)]
pub struct SpecGraphs {
    warm: [bool; 3],
    graphs: [[Option<RawGraph>; 2]; 3],
}

#[derive(Debug, Clone, Copy)]
enum Phase {
    /// Conv-state rollback + draft context K/V of the last verify.
    Commit = 0,
    Draft = 1,
    Verify = 2,
}

impl InklingEngine {
    /// Loads the DSpark draft head from `mtp.safetensors`. Afterwards,
    /// greedy generation decodes speculatively and every prefill also
    /// writes the draft's context.
    pub fn load_mtp(&mut self) -> Result<()> {
        let m = self.cfg.validate_mtp()?.clone();
        ensure!(
            m.sliding_window_size > 0,
            "mtp sliding_window_size must be positive"
        );
        let t0 = Instant::now();
        let w = weights::load_mtp(&self.model_dir().to_path_buf(), &self.cfg, &self.stream)?;
        let stream = self.stream.clone();
        let zeros_f32 = |shape: &[usize]| -> Result<DTensor<f32>> {
            Ok(Arc::new(
                api::zeros::<f32>(shape)
                    .sync_on(&stream)
                    .map_err(|e| anyhow!("alloc: {e:?}"))?,
            ))
        };
        let zeros_f16 = |shape: &[usize]| -> Result<DTensor<f16>> {
            Ok(Arc::new(
                api::zeros::<f16>(shape)
                    .sync_on(&stream)
                    .map_err(|e| anyhow!("alloc: {e:?}"))?,
            ))
        };
        let zeros_i32 = |shape: &[usize]| -> Result<DTensor<i32>> {
            Ok(Arc::new(
                api::zeros::<i32>(shape)
                    .sync_on(&stream)
                    .map_err(|e| anyhow!("alloc: {e:?}"))?,
            ))
        };
        let vocab = self.cfg.text.unpadded_vocab_size;
        let (rank, inter, max_seq, t_max) = (MTP_RANK, MTP_INTERMEDIATE, self.max_seq, self.t_max);

        let mut alpha = [[0f32; MTP_TAPS]; MTP_LAYERS + 1];
        for (r, row) in alpha.iter_mut().enumerate() {
            let raw = &w.fuse_weight[r * MTP_TAPS..(r + 1) * MTP_TAPS];
            let mx = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f64> = raw.iter().map(|&x| ((x - mx) as f64).exp()).collect();
            let sum: f64 = e.iter().sum();
            for (a, e) in row.iter_mut().zip(&e) {
                *a = (e / sum) as f32;
            }
        }
        let mut window = [0usize; MTP_LAYERS];
        for &l in &m.local_layer_ids {
            window[l] = m.sliding_window_size;
        }

        // Fold `hidden_out` into the LM head: wf = U @ Wh, bf = U @ bh, with U
        // the target's (Q8_0) unembedding, dequantized for the fold only.
        let wf32 = zeros_f32(&[vocab, rank])?;
        let bf = zeros_f32(&[vocab])?;
        let u16 = zeros_f16(&[vocab, HIDDEN])?;
        self.eager(|ctx| {
            let u = &self.w.unembed;
            unsafe {
                q8_dequant(&*u16, &*u.q, &*u.s)
                    .generics(vec!["64".into(), "128".into(), "4".into()])
                    .grid((vocab.div_ceil(64) as u32, (HIDDEN / 128) as u32, 1))
                    .execute(ctx)
            }
            .map_err(kerr("q8_dequant"))?;
            self.gemm(ctx, &w.hidden_out_t, rank, HIDDEN, &u16, 0, vocab, dptr(&wf32))?;
            self.gemm(ctx, &w.hidden_out_bias, 1, HIDDEN, &u16, 0, vocab, dptr(&bf))
        })?;
        drop(u16);
        let mut host = vec![0f32; vocab * rank];
        unsafe {
            memcpy_dtoh_async(host.as_mut_ptr(), dptr(&wf32), host.len(), &self.stream)
                .map_err(|e| anyhow!("fold D2H failed: {e:?}"))?;
        }
        self.sync()?;
        let max_abs = host.iter().fold(0f32, |a, &x| a.max(x.abs()));
        ensure!(max_abs < 6.0e4, "folded Markov head |w| = {max_abs} overflows f16");
        let wf16: Vec<f16> = host.iter().map(|&x| f16::from_f32(x)).collect();
        drop(host);
        let wf = Arc::new(
            api::copy_host_vec_to_device(&Arc::new(wf16))
                .sync_on(&self.stream)
                .map_err(|e| anyhow!("H2D copy failed: {e:?}"))?
                .reshape(&[vocab, rank])
                .map_err(|e| anyhow!("reshape failed: {e:?}"))?,
        );
        drop(wf32);

        // neox RoPE: angle(p, i) = p * theta^(-2i / head_dim).
        let half = HEAD_DIM / 2;
        let mut cos = vec![0f32; max_seq * half];
        let mut sin = vec![0f32; max_seq * half];
        for i in 0..half {
            let inv = m.rope_theta.powf(-((2 * i) as f64) / HEAD_DIM as f64);
            for p in 0..max_seq {
                let a = p as f64 * inv;
                cos[p * half + i] = a.cos() as f32;
                sin[p * half + i] = a.sin() as f32;
            }
        }
        let upload = |v: Vec<f32>| -> Result<DTensor<f32>> {
            Ok(Arc::new(
                api::copy_host_vec_to_device(&Arc::new(v))
                    .sync_on(&stream)
                    .map_err(|e| anyhow!("H2D copy failed: {e:?}"))?
                    .reshape(&[max_seq, half])
                    .map_err(|e| anyhow!("reshape failed: {e:?}"))?,
            ))
        };
        let (cos, sin) = (upload(cos)?, upload(sin)?);

        let mut cache = Vec::with_capacity(MTP_LAYERS);
        for _ in 0..MTP_LAYERS {
            cache.push((
                zeros_f16(&[NUM_KV_HEADS, max_seq, HEAD_DIM])?,
                zeros_f16(&[NUM_KV_HEADS, max_seq, HEAD_DIM])?,
            ));
        }
        let nb = vocab.div_ceil(LOGITS_BR);
        let base8 = zeros_f32(&[MTP_BLOCK, vocab])?;
        // SAFETY: `base8` owns the storage for as long as `Dspark` holds both.
        let base = Arc::new(unsafe {
            Tensor::<f32>::borrow_raw_parts(
                dptr(&base8) + (vocab * 4) as u64,
                base8.context().clone(),
                vec![DRAFT_TOKENS as i32, vocab as i32],
                vec![vocab as i32, 1],
            )
        });
        let d = Dspark {
            alpha,
            window,
            eps: m.rms_norm_eps,
            wf,
            bf,
            cos,
            sin,
            cache,
            x: zeros_f32(&[MTP_BLOCK, HIDDEN])?,
            dx: zeros_f32(&[MTP_BLOCK, HIDDEN])?,
            y16: zeros_f16(&[MTP_BLOCK, HIDDEN])?,
            qkv: zeros_f32(&[MTP_BLOCK, QKV_COLS])?,
            // `head_norm_rope` stores to `q_out[t, h]` with `(t, h)` the block
            // id, so cuTile requires `q_out` to cover its whole grid: up to
            // `t_max` rows (context writes, which have no query heads) and
            // every head slot. Only `[0..8, 0..NUM_HEADS]` is ever written.
            q16: zeros_f16(&[Q_ROWS.max(t_max), NUM_HEADS + 2 * NUM_KV_HEADS, HEAD_DIM])?,
            attn_acc: zeros_f32(&[NUM_HEADS * ATTN_SPLITS, Q_ROWS, HEAD_DIM])?,
            attn_m: zeros_f32(&[NUM_HEADS * Q_ROWS, ATTN_SPLITS])?,
            attn_l: zeros_f32(&[NUM_HEADS * Q_ROWS, ATTN_SPLITS])?,
            attn16: zeros_f16(&[Q_ROWS, Q_DIM])?,
            gu: zeros_f32(&[MTP_BLOCK, 2 * inter])?,
            act16: zeros_f16(&[MTP_BLOCK, inter])?,
            hcat: zeros_f16(&[MTP_BLOCK, 2 * HIDDEN])?,
            base8,
            base,
            rctx: zeros_f32(&[DRAFT_TOKENS, 3 * rank])?,
            state: zeros_f32(&[2, rank])?,
            latent: zeros_f32(&[1, rank])?,
            mp_v: zeros_f32(&[1, nb])?,
            mp_i: zeros_i32(&[1, nb])?,
            ctx16: zeros_f16(&[t_max, HIDDEN])?,
            ctxkv: zeros_f32(&[t_max, 2 * KV_DIM])?,
            w,
        };
        self.dspark = Some(d);
        self.sync()?;
        eprintln!(
            "inkling: DSpark draft ready in {:.1}s (alpha {:?})",
            t0.elapsed().as_secs_f64(),
            self.dspark.as_ref().map(|d| d.alpha)
        );
        Ok(())
    }

    pub fn has_mtp(&self) -> bool {
        self.dspark.is_some()
    }

    fn dsp(&self) -> Result<&Dspark> {
        self.dspark.as_ref().context("DSpark draft not loaded")
    }

    /// Uploads `b.spec[0..4]` and the anchor to `b.ids[0]` and `pos` to
    /// `b.pos` (the latter two only when given).
    fn upload_spec(&mut self, spec: [i32; 4], anchor: Option<u32>, pos: Option<usize>) -> Result<()> {
        self.spec_host[..4].copy_from_slice(&spec);
        let anchor = anchor.map(|a| [a]);
        let pos = pos.map(|p| [p as i32]);
        unsafe {
            memcpy_htod_async(dptr(&self.b.spec), self.spec_host.as_ptr(), 4, &self.stream)
                .map_err(|e| anyhow!("spec H2D failed: {e:?}"))?;
            if let Some(a) = &anchor {
                memcpy_htod_async(dptr(&self.b.ids), a.as_ptr(), 1, &self.stream)
                    .map_err(|e| anyhow!("anchor H2D failed: {e:?}"))?;
            }
            if let Some(p) = &pos {
                memcpy_htod_async(dptr(&self.b.pos), p.as_ptr(), 1, &self.stream)
                    .map_err(|e| anyhow!("position H2D failed: {e:?}"))?;
            }
        }
        // The host values must outlive the async copies.
        self.sync()
    }

    /// `mix_rmsnorm` of tap-mix row `r` into f16 `out`.
    #[allow(clippy::too_many_arguments)]
    fn mix(
        &self,
        ctx: &ExecutionContext,
        out: &Tensor<f16>,
        r: usize,
        w: &Tensor<f16>,
        row_idx: i32,
        src_step: i32,
        out_chunk0: usize,
        rows: usize,
    ) -> Result<()> {
        let d = self.dsp()?;
        let a = d.alpha[r];
        unsafe {
            mix_rmsnorm(
                out,
                &*self.b.taps,
                w,
                a[0],
                a[1],
                a[2],
                a[3],
                &*self.b.spec,
                row_idx,
                0i32,
                src_step,
                0i32,
                out_chunk0 as i32,
                (HIDDEN / CH) as i32,
                1.0 / HIDDEN as f32,
                d.eps,
            )
            .generics(vec![CH.to_string()])
            .grid((rows as u32, 1, 1))
            .execute(ctx)
        }
        .map_err(kerr("mix_rmsnorm"))?;
        Ok(())
    }

    /// Draft context K/V for taps rows `0..rows` at positions
    /// `b.spec[SPEC_CTX_POS] ..`, in every draft layer.
    fn write_ctx_body(&self, ctx: &ExecutionContext, rows: usize) -> Result<()> {
        let d = self.dsp()?;
        for (l, lw) in d.w.layers.iter().enumerate() {
            self.mix(ctx, &d.ctx16, l, &lw.dflare_norm, -1, 1, 0, rows)?;
            self.gemm(ctx, &lw.wkv_ctx, 2 * KV_DIM, HIDDEN, &d.ctx16, 0, rows, dptr(&d.ctxkv))?;
            unsafe {
                head_norm_rope(
                    &*d.q16,
                    &*d.cache[l].0,
                    &*d.cache[l].1,
                    &*d.ctxkv,
                    &*lw.k_norm_ctx,
                    &*lw.k_norm_ctx,
                    &*d.cos,
                    &*d.sin,
                    &*self.b.spec,
                    SPEC_CTX_POS as i32,
                    0i32,
                    d.eps,
                )
                .grid((rows as u32, (2 * NUM_KV_HEADS) as u32, 1))
                .execute(ctx)
            }
            .map_err(kerr("head_norm_rope"))?;
        }
        Ok(())
    }

    /// Writes the draft context for the last `rows` tokens forwarded (taps
    /// rows `0..rows`), which start at position `pos0`. Eager.
    pub(super) fn write_draft_context(&mut self, pos0: usize, rows: usize) -> Result<()> {
        ensure!(rows <= self.t_max, "context rows {rows} > t_max");
        let mut spec = [0i32; 4];
        spec.copy_from_slice(&self.spec_host[..4]);
        spec[SPEC_CTX_POS] = pos0 as i32;
        self.upload_spec(spec, None, None)?;
        self.eager(|ctx| self.write_ctx_body(ctx, rows))
    }

    /// The draft forward and Markov sampling for the anchor in `b.ids[0]` at
    /// `b.spec[SPEC_ANCHOR_POS]`; writes the drafts to `b.ids[1..8]`.
    fn draft_body(&self, ctx: &ExecutionContext) -> Result<()> {
        let d = self.dsp()?;
        let tc = &self.cfg.text;
        let (eps, inv_n, nch) = (d.eps, 1.0 / HIDDEN as f32, (HIDDEN / CH) as i32);
        let rows = MTP_BLOCK as u32;
        let vocab = tc.unpadded_vocab_size;

        // f_rnn: the Markov head's mix of the taps before the anchor, into
        // the second half of every `hcat` row.
        self.mix(
            ctx,
            &d.hcat,
            MTP_LAYERS,
            &d.w.markov_norm,
            SPEC_FRNN_ROW as i32,
            0,
            HIDDEN / CH,
            MTP_BLOCK,
        )?;

        // Block input: normalized anchor embedding, then mask embeddings.
        unsafe {
            embed_norm(
                &*d.x,
                &*self.b.ids,
                &*self.w.embed,
                &*self.w.embed_norm,
                0i32,
                HIDDEN.div_ceil(ROW_CH) as i32,
                inv_n,
                tc.rms_norm_eps,
            )
            .generics(vec![ROW_CH.to_string()])
            .grid((1, 1, 1))
            .execute(ctx)
        }
        .map_err(kerr("embed_norm"))?;
        unsafe {
            fill_mask(&*d.x, &*d.w.mask_embed)
                .grid((DRAFT_TOKENS as u32, (HIDDEN / 256) as u32, 1))
                .execute(ctx)
        }
        .map_err(kerr("fill_mask"))?;

        let add_norm = |w: &Tensor<f16>, out: &Tensor<f16>, add: bool, chunk0: usize| -> Result<()> {
            unsafe {
                add_rms_norm(
                    &*d.x,
                    &*d.dx,
                    w,
                    out,
                    add as i32,
                    0i32,
                    chunk0 as i32,
                    nch,
                    inv_n,
                    eps,
                )
                .generics(vec![CH.to_string()])
                .grid((rows, 1, 1))
                .execute(ctx)
            }
            .map_err(kerr("add_rms_norm"))?;
            Ok(())
        };
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        for (l, lw) in d.w.layers.iter().enumerate() {
            add_norm(&lw.input_norm, &d.y16, l > 0, 0)?;
            self.gemm(ctx, &lw.wqkv, QKV_COLS, HIDDEN, &d.y16, 0, MTP_BLOCK, dptr(&d.qkv))?;
            let (kc, vc) = (&d.cache[l].0, &d.cache[l].1);
            unsafe {
                head_norm_rope(
                    &*d.q16,
                    &**kc,
                    &**vc,
                    &*d.qkv,
                    &*lw.q_norm,
                    &*lw.k_norm,
                    &*d.cos,
                    &*d.sin,
                    &*self.b.spec,
                    SPEC_ANCHOR_POS as i32,
                    NUM_HEADS as i32,
                    eps,
                )
                .grid((rows, (NUM_HEADS + 2 * NUM_KV_HEADS) as u32, 1))
                .execute(ctx)
            }
            .map_err(kerr("head_norm_rope"))?;
            unsafe {
                draft_attn_split(
                    &*d.attn_acc,
                    &*d.attn_m,
                    &*d.attn_l,
                    &*d.q16,
                    &**kc,
                    &**vc,
                    &*self.b.spec,
                    SPEC_ANCHOR_POS as i32,
                    d.window[l] as i32,
                    (NUM_HEADS / NUM_KV_HEADS) as i32,
                    scale,
                )
                .generics(vec![ATTN_BN.to_string(), ATTN_SPLITS.to_string()])
                .grid((NUM_HEADS as u32, ATTN_SPLITS as u32, 1))
                .execute(ctx)
            }
            .map_err(kerr("draft_attn_split"))?;
            unsafe {
                draft_attn_merge(&*d.attn16, &*d.attn_acc, &*d.attn_m, &*d.attn_l)
                    .generics(vec![ATTN_SPLITS.to_string()])
                    .grid((NUM_HEADS as u32, 1, 1))
                    .execute(ctx)
            }
            .map_err(kerr("draft_attn_merge"))?;
            self.gemm(ctx, &lw.o_proj, HIDDEN, Q_DIM, &d.attn16, 0, MTP_BLOCK, dptr(&d.dx))?;
            add_norm(&lw.post_attn_norm, &d.y16, true, 0)?;
            self.gemm(
                ctx,
                &lw.gate_up,
                2 * MTP_INTERMEDIATE,
                HIDDEN,
                &d.y16,
                0,
                MTP_BLOCK,
                dptr(&d.gu),
            )?;
            unsafe {
                silu_mul(&*d.act16, &*d.gu, (MTP_INTERMEDIATE / CH) as i32)
                    .generics(vec![CH.to_string()])
                    .grid((rows, (MTP_INTERMEDIATE / CH) as u32, 1))
                    .execute(ctx)
            }
            .map_err(kerr("silu_mul"))?;
            self.gemm(
                ctx,
                &lw.down,
                HIDDEN,
                MTP_INTERMEDIATE,
                &d.act16,
                0,
                MTP_BLOCK,
                dptr(&d.dx),
            )?;
        }
        // Final norm into the first half of `hcat`.
        add_norm(&d.w.norm, &d.hcat, true, 0)?;

        // Base logits of the 7 mask rows (hcat rows 1..8, the first H
        // columns): all 8 rows in one Q8_0 pass, `base` views rows 1.. .
        debug_assert_eq!(Q8_ROWS, MTP_BLOCK);
        self.gemm_q8_rows(ctx, &self.w.unembed, &d.hcat, 0, &d.base8, 0)?;
        self.gemm(
            ctx,
            &d.w.rnn_wb,
            3 * MTP_RANK,
            2 * HIDDEN,
            &d.hcat,
            1,
            DRAFT_TOKENS,
            dptr(&d.rctx),
        )?;
        let nb = vocab.div_ceil(LOGITS_BR);
        for i in 0..DRAFT_TOKENS {
            unsafe {
                markov_step(
                    &*d.state,
                    &*d.latent,
                    &*d.rctx,
                    &*d.w.rnn_bias,
                    &*d.w.rnn_wa,
                    &*d.w.markov_w1,
                    &*self.b.ids,
                    i as i32,
                    (i % 2) as i32,
                    ((i + 1) % 2) as i32,
                )
                .grid(((MTP_RANK / 32) as u32, 1, 1))
                .execute(ctx)
            }
            .map_err(kerr("markov_step"))?;
            unsafe {
                markov_logits_argmax(
                    &*d.mp_v,
                    &*d.mp_i,
                    &*d.wf,
                    &*d.latent,
                    &*d.base,
                    &*d.bf,
                    i as i32,
                    vocab as i32,
                )
                .generics(vec![LOGITS_BR.to_string()])
                .grid((nb as u32, 1, 1))
                .execute(ctx)
            }
            .map_err(kerr("markov_logits_argmax"))?;
            unsafe {
                argmax_final(&*self.b.ids, &*d.mp_v, &*d.mp_i, nb as i32, (i + 1) as i32)
                    .generics(vec![ARGMAX_NP.to_string()])
                    .grid((1, 1, 1))
                    .execute(ctx)
            }
            .map_err(kerr("argmax_final"))?;
        }
        Ok(())
    }

    fn phase_body(&self, ctx: &ExecutionContext, phase: Phase) -> Result<()> {
        match phase {
            Phase::Commit => {
                self.conv_commit(ctx)?;
                self.write_ctx_body(ctx, MTP_BLOCK)
            }
            Phase::Draft => self.draft_body(ctx),
            Phase::Verify => self.forward_body(
                ctx,
                MTP_BLOCK,
                FwdMode {
                    taps: true,
                    verify: true,
                },
                None,
            ),
        }
    }

    /// Runs a phase eagerly (and synchronized) the first time, JIT-compiling
    /// its kernels, then as a CUDA graph captured per conv parity, enqueued
    /// without synchronizing.
    fn run_phase(&mut self, phase: Phase) -> Result<()> {
        let p = phase as usize;
        if !self.use_cuda_graphs || !self.spec_graphs.warm[p] {
            self.spec_graphs.warm[p] = true;
            return self.eager(|ctx| self.phase_body(ctx, phase));
        }
        if self.spec_graphs.graphs[p][self.parity].is_none() {
            let graph = RawGraph::capture(&self.stream, |ctx| self.phase_body(ctx, phase))
                .with_context(|| format!("{phase:?} graph capture failed"))?;
            self.spec_graphs.graphs[p][self.parity] = Some(graph);
        }
        // Enqueue only: the round's readback synchronizes, so the phases run
        // back to back on the GPU.
        let graph = self.spec_graphs.graphs[p][self.parity]
            .as_ref()
            .expect("captured above");
        // SAFETY: the graph only references engine- and draft-owned buffers.
        unsafe { graph.launch(&self.stream) }
            .with_context(|| format!("{phase:?} graph launch failed"))
    }

    /// Reads `n` u32 from `src`.
    fn read_u32(&self, src: &Tensor<u32>, n: usize) -> Result<Vec<u32>> {
        let mut out = vec![0u32; n];
        unsafe {
            memcpy_dtoh_async(out.as_mut_ptr(), dptr(src), n, &self.stream)
                .map_err(|e| anyhow!("ids D2H failed: {e:?}"))?;
        }
        self.sync()?;
        Ok(out)
    }

    /// Runs `tokens` (exactly `MTP_BLOCK`) through the target at the current
    /// position without advancing it, and returns each row's argmax. Follow
    /// with `commit`. Eager; for tests and tools.
    pub fn verify(&mut self, tokens: &[u32]) -> Result<Vec<u32>> {
        ensure!(tokens.len() == MTP_BLOCK, "verify takes {MTP_BLOCK} tokens");
        self.upload_inputs(tokens)?;
        self.note_kv_write(self.pos + MTP_BLOCK);
        self.pending_verify = tokens.to_vec();
        self.eager(|ctx| self.phase_body(ctx, Phase::Verify))?;
        self.read_u32(&self.b.vids, MTP_BLOCK)
    }

    /// Softcapped logits of every row of the last `verify`.
    pub fn verify_logits(&self) -> Result<Vec<Vec<f32>>> {
        let vocab = self.cfg.text.unpadded_vocab_size;
        let mut all = vec![0f32; MTP_BLOCK * vocab];
        unsafe {
            memcpy_dtoh_async(all.as_mut_ptr(), dptr(&self.b.logits), all.len(), &self.stream)
                .map_err(|e| anyhow!("logits D2H failed: {e:?}"))?;
        }
        self.sync()?;
        let cap = self.cfg.text.final_logit_softcapping;
        Ok(all
            .chunks_exact(vocab)
            .map(|r| r.iter().map(|&x| (x / cap).tanh() * cap).collect())
            .collect())
    }

    /// Keeps the first `n` tokens of the last `verify` (`1..=MTP_BLOCK`):
    /// rolls the conv states to the one after token `n - 1`, writes the draft
    /// context for those tokens (when the draft is loaded) and advances the
    /// position. Eager.
    pub fn commit(&mut self, n: usize) -> Result<()> {
        ensure!((1..=MTP_BLOCK).contains(&n), "commit of {n} tokens");
        let mut spec = [0i32; 4];
        spec.copy_from_slice(&self.spec_host[..4]);
        spec[SPEC_COMMIT_N] = n as i32;
        spec[SPEC_CTX_POS] = self.pos as i32;
        self.upload_spec(spec, None, None)?;
        self.eager(|ctx| {
            self.conv_commit(ctx)?;
            if self.dspark.is_some() {
                self.write_ctx_body(ctx, n)?;
            }
            Ok(())
        })?;
        self.pos += n;
        ensure!(self.pending_verify.len() >= n, "commit without a verified block");
        self.history.extend_from_slice(&self.pending_verify[..n]);
        self.pending_verify.clear();
        Ok(())
    }

    /// Drafts 7 tokens after `anchor` at the current position (the context
    /// must be written up to it) with `f_rnn` from taps row `frnn_row`. Eager;
    /// for tests and tools.
    pub fn draft(&mut self, anchor: u32, frnn_row: usize) -> Result<Vec<u32>> {
        ensure!(self.pos + MTP_BLOCK <= self.max_seq, "draft block past max_seq");
        let mut spec = [0i32; 4];
        spec.copy_from_slice(&self.spec_host[..4]);
        spec[SPEC_FRNN_ROW] = frnn_row as i32;
        spec[SPEC_ANCHOR_POS] = self.pos as i32;
        self.upload_spec(spec, Some(anchor), Some(self.pos))?;
        self.eager(|ctx| self.draft_body(ctx))?;
        Ok(self.read_u32(&self.b.ids, MTP_BLOCK)?[1..].to_vec())
    }

    /// Debug readback of the last draft: `hN` rows (f16 -> f32, `[8, H]`)
    /// and the base logits of the mask rows (`[7, vocab]`).
    pub fn draft_debug(&self) -> Result<(Vec<f32>, Vec<f32>)> {
        let d = self.dsp()?;
        let mut hcat = vec![f16::from_f32(0.0); MTP_BLOCK * 2 * HIDDEN];
        let vocab = self.cfg.text.unpadded_vocab_size;
        let mut base = vec![0f32; DRAFT_TOKENS * vocab];
        unsafe {
            memcpy_dtoh_async(hcat.as_mut_ptr(), dptr(&d.hcat), hcat.len(), &self.stream)
                .map_err(|e| anyhow!("D2H failed: {e:?}"))?;
            memcpy_dtoh_async(base.as_mut_ptr(), dptr(&d.base), base.len(), &self.stream)
                .map_err(|e| anyhow!("D2H failed: {e:?}"))?;
        }
        self.sync()?;
        let hn = hcat
            .chunks_exact(2 * HIDDEN)
            .flat_map(|r| r[..HIDDEN].iter().map(|x| x.to_f32()))
            .collect();
        Ok((hn, base))
    }

    /// The taps of the last forward, `[MTP_TAPS][rows * H]`.
    pub fn read_taps(&self, rows: usize) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(MTP_TAPS);
        for j in 0..MTP_TAPS {
            let mut v = vec![0f32; rows * HIDDEN];
            unsafe {
                memcpy_dtoh_async(
                    v.as_mut_ptr(),
                    dptr(&self.b.taps) + (j * self.t_max * HIDDEN * 4) as u64,
                    v.len(),
                    &self.stream,
                )
                .map_err(|e| anyhow!("taps D2H failed: {e:?}"))?;
            }
            self.sync()?;
            out.push(v);
        }
        Ok(out)
    }

    /// Greedy generation with DSpark speculative decoding. The output
    /// matches plain greedy decoding up to kernel-path numerics (verify
    /// runs 8 tokens per forward).
    pub fn generate_ids_speculative(
        &mut self,
        ids: &[u32],
        max_new_tokens: usize,
    ) -> Result<InklingOutput> {
        self.generate_ids_speculative_streaming(ids, max_new_tokens, &mut |_| true)
    }

    /// [`Self::generate_ids_speculative`] with a per-token callback (see
    /// `generate_ids_streaming`).
    pub fn generate_ids_speculative_streaming(
        &mut self,
        ids: &[u32],
        max_new_tokens: usize,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<InklingOutput> {
        ensure!(max_new_tokens > 0, "max_new_tokens must be positive");
        self.dsp()?;
        let eos = self.cfg.eos_token_id;
        // Greedy device selection (the prompt's next token, and plain decode
        // steps near max_seq).
        self.upload_selection(0.0, 0)?;
        let t0 = Instant::now();
        let cached = self.resume(ids)?;
        let fed = ids.len() - cached;
        self.feed(&ids[cached..])?;
        self.take_snapshot()?;
        let mut anchor = self.next_token()?;
        let prompt_elapsed = t0.elapsed();
        let t1 = Instant::now();
        let mut out = Vec::with_capacity(max_new_tokens + MTP_BLOCK);
        out.push(anchor);
        let mut stopped = !on_token(anchor);
        // Taps row of the last prompt token within the last prefill chunk.
        let mut frnn_row = (fed - 1) % self.t_max;
        let (mut rounds, mut accepted) = (0usize, 0usize);
        let mut pending: Option<(usize, usize)> = None; // (verify pos, commit n)
        let done = |out: &Vec<u32>, stopped: bool| {
            stopped || out.last() == Some(&eos) || out.len() >= max_new_tokens
        };
        // GROUT_MTP_TIMING=1: host-side wall time per round phase.
        let timing = std::env::var("GROUT_MTP_TIMING").is_ok_and(|v| v == "1");
        let mut tm = [0f64; 5];
        let mut tick = Instant::now();
        let mut lap = |i: usize| {
            if timing {
                tm[i] += tick.elapsed().as_secs_f64();
                tick = Instant::now();
            }
        };
        while !done(&out, stopped) {
            let p = self.pos;
            if p + MTP_BLOCK > self.max_seq {
                // No room for a block: finish with plain decode steps.
                if let Some((vp, n)) = pending.take() {
                    self.pos = vp;
                    self.commit(n)?;
                }
                while !done(&out, stopped) {
                    if self.pos >= self.max_seq {
                        bail!("reached max_seq {} during generation", self.max_seq);
                    }
                    let next = self.decode_step(*out.last().unwrap())?;
                    out.push(next);
                    stopped |= !on_token(next);
                }
                break;
            }
            let (ctx_pos, n) = pending.unwrap_or((0, 0));
            lap(4);
            self.upload_spec(
                [ctx_pos as i32, frnn_row as i32, p as i32, n as i32],
                Some(anchor),
                Some(p),
            )?;
            lap(0);
            if pending.is_some() {
                self.run_phase(Phase::Commit)?;
                self.history.extend_from_slice(&self.pending_verify[..n]);
            }
            lap(1);
            self.run_phase(Phase::Draft)?;
            lap(2);
            self.note_kv_write(p + MTP_BLOCK);
            self.run_phase(Phase::Verify)?;
            lap(3);
            let mut both = self.read_u32(&self.b.ids, MTP_BLOCK)?;
            both.extend(self.read_u32(&self.b.vids, MTP_BLOCK)?);
            lap(0);
            let (drafts, target) = both.split_at(MTP_BLOCK);
            // `drafts` is the verified block: the anchor, then 7 drafts.
            self.pending_verify.clear();
            self.pending_verify.extend_from_slice(drafts);
            let mut k = 0;
            while k < DRAFT_TOKENS && drafts[k + 1] == target[k] {
                k += 1;
            }
            rounds += 1;
            accepted += k;
            for &tok in drafts[1..=k].iter().chain(std::iter::once(&target[k])) {
                if done(&out, stopped) {
                    break;
                }
                out.push(tok);
                stopped |= !on_token(tok);
            }
            anchor = target[k];
            pending = Some((p, k + 1));
            frnn_row = k;
            self.pos = p + k + 1;
        }
        // Commit the last round so the target state matches `self.pos`.
        // Commit only block tokens that made it into `out` (the round may
        // have stopped mid-block at EOS or max tokens), so the caches hold
        // the prompt plus a prefix of `out` and the next turn, whose prompt
        // contains this reply, extends them instead of rolling back.
        if let Some((vp, n)) = pending {
            self.pos = vp;
            self.commit(n.min(out.len() - (vp - ids.len())))?;
        }
        debug_assert_eq!(self.history.len(), self.pos);
        let decode_elapsed = t1.elapsed();
        if timing && rounds > 0 {
            let ms = |x: f64| x * 1e3 / rounds as f64;
            eprintln!(
                "mtp timing per round: io {:.2} ms, commit {:.2}, draft {:.2}, verify {:.2}, host {:.2}",
                ms(tm[0]),
                ms(tm[1]),
                ms(tm[2]),
                ms(tm[3]),
                ms(tm[4])
            );
        }
        let text = self
            .tokenizer
            .decode(&out, false)
            .map_err(|e| anyhow!("decode failed: {e}"))?;
        Ok(InklingOutput {
            text,
            token_ids: out,
            prompt_tokens: ids.len(),
            cached_tokens: cached,
            prompt_elapsed,
            decode_elapsed,
            spec_rounds: rounds,
            spec_accepted: accepted,
        })
    }
}
