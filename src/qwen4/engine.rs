//! `Qwen4Engine`: the Qwen4 forward pass, caches and generation loop
//! (single sequence, eager, host sampling; PLAN §1 "basic"). Owner: lead.
//!
//! Forward pass (RESEARCH §5.2), one chunk of `t <= t_max` tokens at
//! positions `pos0..pos0 + t`:
//! ```text
//! X = repeat(embed[ids], 4)                       embed_rows        (lead)
//! for l in 0..40:
//!     if l == 1: X = X + PLE(X, engram rows)      ple::ple_block    (D)
//!     m, inj = HC_pre(X, attn_hc[l])              hc::hc_pre        (D)
//!     y = GDN(m) if l % 4 != 3 else QSA(m)        gdn (A) / qsa (B)
//!     X = X + inj ⊗ y                             hc::hc_inject     (D)
//!     m, inj = HC_pre(X, mlp_hc[l]); y = MoE(m)   hc (D), moe (C)
//!     X = X + inj ⊗ y                             hc::hc_inject     (D)
//! out = HC_final(X[last])                         hc::hc_pre, inj None
//! logits = lm_head(out)                           dense::linear_q8  (E)
//! ```
//! `X` ping-pongs between `b.x[0]` and `b.x[1]` (every op that changes it
//! reads one and writes the other). The engram bytes are gathered on the
//! host (`engram`, E) and copied up before the chunk runs. Logits are only
//! computed for the chunk's last row; sampling is on the host.

use super::config::{EOS_TOKEN, HC, HIDDEN, PLE_LAYER, Qwen4Config, RESID, VOCAB};
use super::dense::{self, linear_q8};
use super::engram::{EngramStore, TOKEN_BYTES};
use super::gdn::{GdnScratch, GdnState, gdn_block};
use super::hc::{HcScratch, hc_inject, hc_pre};
use super::moe::{MoeScratch, moe_block};
use super::ple::{PleScratch, PleState, ple_block};
use super::qsa::{QsaCache, QsaScratch, qsa_block};
use super::weights::{self, Mixer, ModelWeights};
use super::{Alloc, D, dptr, nbytes, rows_view};
use crate::inkling::engine::SamplingParams;
use crate::qwen4_todo;
use anyhow::{Context as _, Result, anyhow, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::cuda_core::{Context, PinnedHostBuffer, Stream, memcpy_dtoh_async, memcpy_htod_async};
use cutile::tensor::Tensor;
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokenizers::Tokenizer;

/// Default prefill chunk (rows of every activation buffer).
pub const T_MAX: usize = 2048;
/// Default context (PLAN §1: 32K default, verified to 64K).
pub const MAX_SEQ: usize = 32_768;
/// Device memory kept free after every engine buffer: cuBLAS workspaces,
/// cuTile modules, driver slack. `GROUT_QWEN4_RESERVE_MB` overrides.
const RESERVE_MB: usize = 768;

/// Engine-owned activations (lead).
struct Buffers {
    /// Residual ping-pong `[t_max, RESID]` f32.
    x: [D<f32>; 2],
    /// Block input `[t_max, HIDDEN]` f16.
    m: D<f16>,
    /// Block output `[t_max, HIDDEN]` f32.
    y: D<f32>,
    /// Per-stream inject weights `[t_max, HC]` f32.
    inj: D<f32>,
    /// Chunk token ids `[t_max]` i32.
    ids: D<i32>,
    /// Engram FP8 rows of the chunk `[t_max, TOKEN_BYTES]` u8.
    emb_fp8: D<u8>,
    /// Logits of the chunk's last row `[1, VOCAB]` f32.
    logits: D<f32>,
}

impl Buffers {
    fn new(stream: &Arc<Stream>, t_max: usize) -> Result<Self> {
        let mut a = Alloc::new(stream);
        let b = Self {
            x: a.pair(&[t_max, RESID])?,
            m: a.zeros(&[t_max, HIDDEN])?,
            y: a.zeros(&[t_max, HIDDEN])?,
            inj: a.zeros(&[t_max, HC])?,
            ids: a.zeros(&[t_max])?,
            emb_fp8: a.zeros(&[t_max, TOKEN_BYTES])?,
            logits: a.zeros(&[1, VOCAB])?,
        };
        debug_assert_eq!(a.bytes, Self::bytes(t_max));
        Ok(b)
    }

    fn bytes(t_max: usize) -> usize {
        nbytes::<f32>(t_max * (2 * RESID + HIDDEN + HC) + VOCAB)
            + nbytes::<f16>(t_max * HIDDEN)
            + nbytes::<i32>(t_max)
            + t_max * TOKEN_BYTES
    }
}

/// Per-call scratch of each workstream, shared across layers.
struct Scratch {
    hc: HcScratch,
    gdn: GdnScratch,
    qsa: QsaScratch,
    moe: MoeScratch,
    ple: PleScratch,
}

impl Scratch {
    fn bytes(t_max: usize, max_seq: usize) -> usize {
        HcScratch::bytes(t_max, max_seq)
            + GdnScratch::bytes(t_max, max_seq)
            + QsaScratch::bytes(t_max, max_seq)
            + MoeScratch::bytes(t_max, max_seq)
            + PleScratch::bytes(t_max, max_seq)
            + dense::scratch_bytes()
    }
}

/// Page-locked staging for the per-chunk copies.
struct Host {
    ids: PinnedHostBuffer<i32>,
    emb: PinnedHostBuffer<u8>,
    logits: PinnedHostBuffer<f32>,
}

#[derive(Debug, Clone, Default)]
pub struct Qwen4Output {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub prompt_tokens: usize,
    pub prompt_elapsed: Duration,
    pub decode_elapsed: Duration,
}

impl Qwen4Output {
    pub fn prompt_tps(&self) -> f64 {
        self.prompt_tokens as f64 / self.prompt_elapsed.as_secs_f64().max(1e-9)
    }

    pub fn decode_tps(&self) -> f64 {
        self.token_ids.len().saturating_sub(1) as f64 / self.decode_elapsed.as_secs_f64().max(1e-9)
    }
}

pub struct Qwen4Engine {
    cfg: Qwen4Config,
    model_dir: PathBuf,
    tokenizer: Tokenizer,
    stream: Arc<Stream>,
    w: ModelWeights,
    engram: EngramStore,
    b: Buffers,
    sc: Scratch,
    /// Per GDN layer (`cfg.kind_index(l)`), per QSA layer, and the PLE conv.
    gdn: Vec<GdnState>,
    qsa: Vec<QsaCache>,
    ple: PleState,
    host: Host,
    t_max: usize,
    max_seq: usize,
    /// Tokens in the caches (positions `0..history.len()`).
    history: Vec<u32>,
    sampling: Option<SamplingParams>,
    presence_penalty: f32,
    /// Distinct tokens generated in the current `generate*` call (presence
    /// penalty).
    generated: HashSet<u32>,
    rng: StdRng,
    _jit_record: crate::jit_prewarm::RecordOnDrop,
}

impl Qwen4Engine {
    /// Loads the checkpoint and allocates caches for `max_seq` tokens and
    /// chunks of up to `t_max` (rounded up to whole 16-row tiles).
    pub fn load(model_dir: &Path, max_seq: usize, t_max: usize) -> Result<Self> {
        crate::model::enable_jit_disk_cache();
        // Qwen4 kernel modules must be listed in `jit_prewarm::modules()` to
        // be prewarmed (lead, at integration).
        crate::jit_prewarm::start();
        ensure!(t_max > 0 && max_seq > 0, "t_max and max_seq must be positive");
        let t_max = t_max.next_multiple_of(16);
        let cfg = Qwen4Config::from_model_dir(model_dir)?;
        let tokenizer = ["tokenizer-compat/tokenizer.json", "tokenizer.json"]
            .iter()
            .map(|f| model_dir.join(f))
            .find(|p| p.exists())
            .context("no tokenizer-compat/tokenizer.json or tokenizer.json")
            .and_then(|p| Tokenizer::from_file(&p).map_err(|e| anyhow!("{}: {e}", p.display())))?;

        let device = Context::new(0).map_err(|e| anyhow!("CUDA init failed: {e:?}"))?;
        let stream = device.new_stream().map_err(|e| anyhow!("stream creation failed: {e:?}"))?;
        let t0 = Instant::now();
        let w = weights::load(model_dir, &cfg, &stream)?;
        eprintln!("qwen4: weights loaded in {:.1}s ({:.2} GiB)", t0.elapsed().as_secs_f64(), gib(w.bytes));
        let engram = EngramStore::open(model_dir, &cfg)?;

        // Fit check before allocating anything sized by max_seq.
        let state = cfg.num_gdn() * GdnState::bytes() + cfg.num_qsa() * QsaCache::bytes(max_seq) + PleState::bytes();
        let need = Buffers::bytes(t_max) + Scratch::bytes(t_max, max_seq) + state;
        let reserve = std::env::var("GROUT_QWEN4_RESERVE_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(RESERVE_MB) << 20;
        let free = crate::inkling::dspark::device_free()? as usize;
        eprintln!(
            "qwen4: buffers {:.2} GiB (state+KV {:.2} at max_seq {max_seq}, t_max {t_max}), free {:.2} GiB, reserve {:.2}",
            gib(need),
            gib(state),
            gib(free),
            gib(reserve)
        );
        ensure!(
            need + reserve <= free,
            "qwen4: max_seq {max_seq} / t_max {t_max} need {:.2} GiB + {:.2} reserve, {:.2} GiB free; lower --max-seq-len",
            gib(need),
            gib(reserve),
            gib(free)
        );

        let b = Buffers::new(&stream, t_max)?;
        let sc = Scratch {
            hc: HcScratch::new(&stream, t_max, max_seq)?,
            gdn: GdnScratch::new(&stream, t_max, max_seq)?,
            qsa: QsaScratch::new(&stream, t_max, max_seq)?,
            moe: MoeScratch::new(&stream, t_max, max_seq)?,
            ple: PleScratch::new(&stream, t_max, max_seq)?,
        };
        let gdn = (0..cfg.num_gdn()).map(|_| GdnState::new(&stream)).collect::<Result<_>>()?;
        let qsa = (0..cfg.num_qsa()).map(|_| QsaCache::new(&stream, max_seq)).collect::<Result<_>>()?;
        let ple = PleState::new(&stream)?;
        let pinned = |e| anyhow!("pinned host alloc failed: {e:?}");
        let cu = stream.context();
        let host = Host {
            ids: PinnedHostBuffer::zeroed(cu, t_max).map_err(pinned)?,
            emb: PinnedHostBuffer::zeroed(cu, t_max * TOKEN_BYTES).map_err(pinned)?,
            logits: PinnedHostBuffer::zeroed(cu, VOCAB).map_err(pinned)?,
        };
        let engine = Self {
            cfg,
            model_dir: model_dir.to_path_buf(),
            tokenizer,
            stream,
            w,
            engram,
            b,
            sc,
            gdn,
            qsa,
            ple,
            host,
            t_max,
            max_seq,
            history: Vec::new(),
            sampling: None,
            presence_penalty: 0.0,
            generated: HashSet::new(),
            rng: StdRng::from_entropy(),
            _jit_record: crate::jit_prewarm::RecordOnDrop::new(),
        };
        engine.sync()?;
        Ok(engine)
    }

    pub fn config(&self) -> &Qwen4Config {
        &self.cfg
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Tokens currently in the caches.
    pub fn cached_tokens(&self) -> &[u32] {
        &self.history
    }

    pub fn pos(&self) -> usize {
        self.history.len()
    }

    /// `None`: greedy. Reseeds the sampler when `seed` is set.
    pub fn set_sampling(&mut self, sampling: Option<SamplingParams>) {
        if let Some(seed) = sampling.and_then(|s| s.seed) {
            self.rng = StdRng::seed_from_u64(seed);
        }
        self.sampling = sampling;
    }

    /// Subtracted from the logit of every token already generated in this
    /// call (OpenAI `presence_penalty`; Qwen non-thinking default 1.5).
    pub fn set_presence_penalty(&mut self, p: f32) {
        self.presence_penalty = p;
    }

    /// Empties every cache and recurrent state.
    pub fn reset(&mut self) -> Result<()> {
        for s in &mut self.gdn {
            s.reset(&self.stream)?;
        }
        self.qsa.iter_mut().for_each(QsaCache::reset);
        self.ple.reset(&self.stream)?;
        self.history.clear();
        self.sync()
    }

    /// Encodes text without a chat template (control tokens in `text` are
    /// matched as special tokens; the server's encoder is workstream G's).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self.tokenizer.encode(text, false).map_err(|e| anyhow!("tokenize failed: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    /// A single user turn with the generation prompt (compat template,
    /// RESEARCH §7), for the CLI.
    pub fn render_prompt(&self, prompt: &str, effort: &str) -> String {
        let open = if effort == "off" { "<think></think>" } else { "<think>" };
        format!(
            "<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{open}"
        )
    }

    /// Runs `tokens` (any length, in `t_max` chunks) through the model.
    pub fn feed(&mut self, tokens: &[u32]) -> Result<()> {
        ensure!(!tokens.is_empty(), "feed needs at least one token");
        ensure!(
            self.pos() + tokens.len() <= self.max_seq,
            "context overflow: {} + {} > max_seq {}",
            self.pos(),
            tokens.len(),
            self.max_seq
        );
        for chunk in tokens.chunks(self.t_max) {
            self.forward_chunk(chunk)?;
        }
        Ok(())
    }

    /// Feeds `tokens` and returns the last token's logits.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.feed(tokens)?;
        self.logits()
    }

    /// One decode step; returns the logits after `token`.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.feed(&[token])?;
        self.logits()
    }

    /// Logits of the last fed token.
    pub fn logits(&mut self) -> Result<Vec<f32>> {
        Ok(self.fetch_logits()?.to_vec())
    }

    /// Picks the next token from the last fed token's logits: argmax, or
    /// presence penalty + Inkling's host `pick` (temperature, top-k, top-p,
    /// min-p) when sampling.
    pub fn next_token(&mut self) -> Result<u32> {
        self.fetch_logits()?;
        let logits = self.host.logits.as_mut_slice();
        let tok = match self.sampling {
            None => crate::inkling::engine::argmax(logits) as u32,
            Some(sp) => {
                if self.presence_penalty != 0.0 {
                    for &id in &self.generated {
                        logits[id as usize] -= self.presence_penalty;
                    }
                }
                crate::inkling::engine::pick(sp, logits, &mut self.rng)
            }
        };
        self.generated.insert(tok);
        Ok(tok)
    }

    /// Prefills `ids` from an empty cache, then decodes up to `max_new`
    /// tokens, calling `on_token` with each (return `false` to stop). Stops
    /// after a stop id (`generation_config.json` eos ids).
    pub fn generate_ids_streaming(
        &mut self,
        ids: &[u32],
        max_new: usize,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<Qwen4Output> {
        // Append-only resume (keep the caches when `ids` extends
        // `history`) is Phase 3 (lead).
        self.reset()?;
        self.generated.clear();
        let t0 = Instant::now();
        self.feed(ids)?;
        let prompt_elapsed = t0.elapsed();
        let t1 = Instant::now();
        let mut out = Vec::new();
        while out.len() < max_new {
            let tok = self.next_token()?;
            out.push(tok);
            if !on_token(tok) || self.cfg.stop_ids().contains(&tok) || out.len() == max_new {
                break;
            }
            self.feed(&[tok])?;
        }
        Ok(Qwen4Output {
            text: self.tokenizer.decode(&out, true).map_err(|e| anyhow!("detokenize failed: {e}"))?,
            token_ids: out,
            prompt_tokens: ids.len(),
            prompt_elapsed,
            decode_elapsed: t1.elapsed(),
        })
    }

    /// `generate_ids_streaming` on an already-rendered prompt.
    pub fn generate(&mut self, prompt: &str, max_new: usize) -> Result<Qwen4Output> {
        let ids = self.encode(prompt)?;
        self.generate_ids_streaming(&ids, max_new, |_| true)
    }

    // ---- internals ----------------------------------------------------------

    fn sync(&self) -> Result<()> {
        self.stream.synchronize().map_err(|e| anyhow!("stream sync failed: {e:?}"))
    }

    /// The two tokens before position `pos()`, oldest first, EOS-padded
    /// (`EngramStore` applies the EOS lookback rule).
    fn engram_hist(&self) -> [u32; 2] {
        let h = &self.history;
        let at = |back: usize| if h.len() >= back { h[h.len() - back] } else { EOS_TOKEN };
        [at(2), at(1)]
    }

    /// Host-side inputs of a chunk (ids, engram rows) and their copies.
    fn upload_inputs(&mut self, tokens: &[u32]) -> Result<()> {
        let t = tokens.len();
        for (d, &s) in self.host.ids.as_mut_slice().iter_mut().zip(tokens) {
            *d = s as i32;
        }
        let hist = self.engram_hist();
        self.engram.gather(tokens, hist, &mut self.host.emb.as_mut_slice()[..t * TOKEN_BYTES]);
        // SAFETY: pinned sources and device buffers outlive the copies; the
        // chunk syncs before the staging buffers are rewritten.
        unsafe {
            memcpy_htod_async(dptr(&self.b.ids), self.host.ids.as_ptr(), t, &self.stream)
                .map_err(|e| anyhow!("ids H2D failed: {e:?}"))?;
            memcpy_htod_async(dptr(&self.b.emb_fp8), self.host.emb.as_ptr(), t * TOKEN_BYTES, &self.stream)
                .map_err(|e| anyhow!("engram H2D failed: {e:?}"))?;
        }
        Ok(())
    }

    /// One chunk at `pos()`: inputs, forward, sync. A fresh
    /// `ExecutionContext` per chunk (a long-lived one accumulates leases).
    fn forward_chunk(&mut self, tokens: &[u32]) -> Result<()> {
        let (pos0, t) = (self.pos(), tokens.len());
        ensure!(t > 0 && t <= self.t_max, "chunk of {t} tokens (t_max {})", self.t_max);
        self.upload_inputs(tokens)?;
        let ctx = ExecutionContext::new(self.stream.clone());
        let ran = self.forward_body(&ctx, pos0, t);
        let synced = self.sync();
        drop(ctx);
        ran?;
        synced?;
        self.history.extend_from_slice(tokens);
        Ok(())
    }

    /// The forward pass of one chunk (module docs), ending with the last
    /// row's logits in `b.logits`.
    fn forward_body(&mut self, ctx: &ExecutionContext, pos0: usize, t: usize) -> Result<()> {
        let Self { cfg, w, engram, b, sc, gdn, qsa, ple, .. } = self;
        let mut cur = 0;
        embed_rows(ctx, &w.embed, &b.ids, t, &b.x[cur])?;
        for (l, lw) in w.layers.iter().enumerate() {
            if l == PLE_LAYER {
                let pw = lw.ple.as_ref().context("layer 1 has no PLE weights")?;
                ple_block(ctx, pw, &b.x[cur], &b.x[cur ^ 1], &b.emb_fp8, engram.scale(), t, ple, &sc.ple)?;
                cur ^= 1;
            }
            // Attention half: GDN or QSA.
            hc_pre(ctx, &lw.attn_hc, &b.x[cur], t, &sc.hc, &b.m, Some(&b.inj))?;
            match &lw.mixer {
                Mixer::Gdn(gw) => gdn_block(ctx, gw, &b.m, t, &mut gdn[cfg.kind_index(l)], &sc.gdn, &b.y)?,
                Mixer::Qsa(qw) => qsa_block(ctx, qw, &b.m, pos0, t, &mut qsa[cfg.kind_index(l)], &sc.qsa, &b.y)?,
            }
            hc_inject(ctx, &b.x[cur], &b.x[cur ^ 1], &b.inj, &b.y, t)?;
            cur ^= 1;
            // MLP half: MoE.
            hc_pre(ctx, &lw.mlp_hc, &b.x[cur], t, &sc.hc, &b.m, Some(&b.inj))?;
            moe_block(ctx, &lw.moe, &b.m, t, &sc.moe, &b.y)?;
            hc_inject(ctx, &b.x[cur], &b.x[cur ^ 1], &b.inj, &b.y, t)?;
            cur ^= 1;
        }
        // `b.x[cur]` is H_mtp (P7). Final mixer (= the output norm) and
        // lm_head on the last row only.
        // SAFETY: the view lives inside this call; `b.x[cur]` outlives it.
        let last = unsafe { rows_view(&b.x[cur], t - 1, 1) };
        hc_pre(ctx, &w.final_hc, &last, 1, &sc.hc, &b.m, None)?;
        linear_q8(ctx, &w.lm_head, &b.m, 1, &b.logits)
    }

    /// Copies the last row's logits to pinned host memory.
    fn fetch_logits(&mut self) -> Result<&[f32]> {
        ensure!(!self.history.is_empty(), "no logits before the first token");
        // SAFETY: pinned destination of VOCAB f32; synced below.
        unsafe {
            memcpy_dtoh_async(self.host.logits.as_mut_ptr(), dptr(&self.b.logits), VOCAB, &self.stream)
                .map_err(|e| anyhow!("logits D2H failed: {e:?}"))?;
        }
        self.sync()?;
        Ok(self.host.logits.as_slice())
    }
}

/// `x[r, s, :] = embed[ids[r], :]` (f16 → f32) for every stream `s < HC`,
/// rows `r < t`. Owner: lead (P2).
fn embed_rows(ctx: &ExecutionContext, embed: &Tensor<f16>, ids: &Tensor<i32>, t: usize, x: &Tensor<f32>) -> Result<()> {
    let _ = (ctx, embed, ids, t, x);
    qwen4_todo!("engine::embed_rows (lead)")
}

fn gib(bytes: usize) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::config::LAYERS;

    /// PLAN §5: f16 K/V + pooled keys at 64K ≈ 1.29 GiB; GDN + PLE ≈ 0.13 GiB.
    #[test]
    fn state_bytes_match_plan_budget() {
        let cfg = Qwen4Config::parse(include_str!("testdata/config.json")).unwrap();
        let kv = cfg.num_qsa() * QsaCache::bytes(65_536);
        assert!((gib(kv) - 1.29).abs() < 0.02, "{}", gib(kv));
        let st = cfg.num_gdn() * GdnState::bytes() + PleState::bytes();
        assert!((gib(st) - 0.13).abs() < 0.02, "{}", gib(st));
        assert_eq!(cfg.num_gdn() + cfg.num_qsa(), LAYERS);
    }
}
