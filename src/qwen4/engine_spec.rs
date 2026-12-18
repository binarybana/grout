//! Speculative decoding with the MTP draft layer (PLAN_NEXT §S): the
//! engine side (child module of `engine.rs`). Owner: lead (Phase S).
//!
//! # Round
//! At trunk position `P` (`history.len()`), with `x_P` (the anchor: the
//! token selected after position `P − 1`) and the MTP cache through row
//! `P − 1` = `(H_{P−1}, x_P)`, whose head gave draft `d_1`:
//! 1. **Draft**: chained MTP steps 2..=k (`Mtp::draft`) give `d_2..d_k`.
//! 2. **Verify**: the trunk runs `[x_P, d_1..d_k]` (`t = k + 1` rows at
//!    `P..P+k`) on the rings (below) without committing; every row gets
//!    logits and a device selection `y_i` (the token after row `i`, chosen
//!    exactly as plain decoding would there: `verify::sample_rows`).
//! 3. **Accept**: `n` = leading drafts with `d_{i+1} == y_i`; the round
//!    commits `x_P, d_1..d_n` (`n + 1` trunk rows) and emits `y_0..y_n`.
//! 4. **Commit**: `pos0 += n + 1` (the rings need nothing else), QSA `len`.
//! 5. **MTP extend** over rows `P..P+n` = `(H_{P+i}, y_i)` (the verify's
//!    `H` rows, tokens `y_0..y_n`): writes the MTP K/V of the committed
//!    positions over the draft rows' and drafts the next `d_1` from row
//!    `P + n`. The next anchor is `y_n`.
//!
//! A `k = 0` round is a plain step through the same path (one verify row,
//! one extend row); with `t = 1` the verify uses the plain decode kernels,
//! so it is bit-identical to `Qwen4Engine::decode`.
//!
//! # Rings (ring mode)
//! While speculating, the trunk's recurrent state lives in position-indexed
//! rings so a rejected row leaves no trace and a rollback only moves `pos0`
//! (§S.3.4): GDN state slots + conv input (`gdn::ring`), the QSA indexer-key
//! tail (`qsa::qsa_core_ring`), the PLE conv history (`ple::ple_block_ring`).
//! QSA K/V and pooled keys are position-indexed already (rejected rows are
//! rewritten before any read; a group a rejected row completed is re-pooled
//! by the chunk that completes it again). `ring_enter` copies the ping-pong
//! states in after a prefill; `ring_leave` copies them back before any
//! other chunk (eager prefill, decode graphs, probes).
//!
//! # Sampling (T > 0)
//! The drafts are point masses (MTP argmax), so "draw `y_i ~ p_i` in verify
//! row `i`, accept iff `y_i == d_{i+1}`, else emit `y_i`" is exact rejection
//! sampling, and the draws use plain decoding's noise (hash of seed,
//! position, token), so a seed gives the same text as plain sampling up to
//! the verify path's rounding (Inkling `dspark.rs`, Sampling).
//!
//! # Draft tokens and the engram
//! The verify's PLE input needs the engram rows of its tokens, gathered on
//! the host: the drafts reach the host through mapped pinned words
//! (`Mtp::host_drafts`) as each draft step finishes.

use crate::tok::TokenizerExt;
use super::{Qwen4Engine, embed_rows, engine_mtp};
use crate::qwen4::engram::TOKEN_BYTES;
use crate::qwen4::config::{LAYERS, RESID, VOCAB};
use crate::qwen4::draft_policy::DraftPolicy;
use crate::qwen4::gdn::ring::{GdnRing, ring_load, ring_store};
use crate::qwen4::hc::hc_pre;
use crate::qwen4::mtp::{IndexMode, K_MAX};
use crate::qwen4::ple::{ple_ring_bytes, ple_ring_load, ple_ring_new, ple_ring_store};
use crate::qwen4::qsa::{tail_ring_bytes, tail_ring_load, tail_ring_new, tail_ring_store};
use crate::inkling::engine::RawGraph;
use crate::qwen4::sample::VOCAB_PAD;
use crate::qwen4::sample_rows::RowsSampler;
use crate::qwen4::simt_verify;
use crate::qwen4::verify::{self, RowSample};
use crate::qwen4::{Alloc, D, SP_WORDS, StepParams, dptr, nbytes};
use anyhow::{Context as _, Result, anyhow, ensure};
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::cuda_core::{Event, PinnedHostBuffer, Stream};
use cutile::tensor::Tensor;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

/// Most verify rows (MTP depth + 1).
pub const VROWS: usize = K_MAX + 1;
/// MTP row stash capacity (rows of `k = 0` rounds before a forced flush).
const STASH_ROWS: usize = 256;
const _: () = assert!(VROWS <= verify::VERIFY_ROWS_MAX);

/// Speculative decoding statistics of one `generate_spec` call.
#[derive(Debug, Clone, Default)]
pub struct SpecStats {
    /// Rounds by drafts verified (`k = 0..=K_MAX`).
    pub rounds: [usize; VROWS],
    /// Per depth `j` (1-based): rounds that verified draft `j` with drafts
    /// `1..j` accepted (`tested`), and those that accepted it (`ok`).
    pub tested: [usize; VROWS],
    pub ok: [usize; VROWS],
    /// Per depth `j`: rounds with `k >= j` (`cum_n`), and those whose drafts
    /// `1..=j` were all accepted (`cum_ok`): cumulative acceptance.
    pub cum_n: [usize; VROWS],
    pub cum_ok: [usize; VROWS],
    /// Drafts made (verified or dropped by their confidence).
    pub drafted: usize,
    /// Tokens emitted.
    pub tokens: usize,
    /// Host wall time per phase (s): draft, verify, extend + accept.
    pub draft_s: f64,
    pub verify_s: f64,
    pub extend_s: f64,
}

impl SpecStats {
    /// Conditional acceptance of depth `j`.
    pub fn accept(&self, j: usize) -> f64 {
        self.ok[j] as f64 / self.tested[j].max(1) as f64
    }

    /// Cumulative acceptance of depth `j` (drafts `1..=j` all accepted).
    pub fn cum_accept(&self, j: usize) -> f64 {
        self.cum_ok[j] as f64 / self.cum_n[j].max(1) as f64
    }

    /// Accepted drafts / verified drafts (llama.cpp's `draft_n_accepted /
    /// draft_n`).
    pub fn draft_accept(&self) -> f64 {
        let drafted: usize = (0..self.rounds.len()).map(|k| k * self.rounds[k]).sum();
        self.ok.iter().sum::<usize>() as f64 / drafted.max(1) as f64
    }

    pub fn total_rounds(&self) -> usize {
        self.rounds.iter().sum()
    }

    /// One log line.
    pub fn line(&self) -> String {
        let r = self.total_rounds().max(1);
        format!(
            "spec: {} rounds (k0/1/2/3 {}/{}/{}/{}), {:.2} tok/round, drafts accepted {:.3}, dropped {:.2}/round; accept cond {:.3}/{:.3}/{:.3} (n {}/{}/{}), cum {:.3}/{:.3}/{:.3}; ms/round draft {:.2} verify {:.2} extend {:.2}",
            self.total_rounds(),
            self.rounds[0],
            self.rounds[1],
            self.rounds[2],
            self.rounds[3],
            self.tokens as f64 / r as f64,
            self.draft_accept(),
            self.drafted.saturating_sub((0..self.rounds.len()).map(|k| k * self.rounds[k]).sum::<usize>()) as f64 / r as f64,
            self.accept(1),
            self.accept(2),
            self.accept(3),
            self.tested[1],
            self.tested[2],
            self.tested[3],
            self.cum_accept(1),
            self.cum_accept(2),
            self.cum_accept(3),
            self.draft_s * 1e3 / r as f64,
            self.verify_s * 1e3 / r as f64,
            self.extend_s * 1e3 / r as f64,
        )
    }

    fn observe(&mut self, k: usize, n: usize) {
        self.rounds[k] += 1;
        for j in 1..=k {
            if j <= n + 1 {
                self.tested[j] += 1;
                self.ok[j] += usize::from(j <= n);
            }
            self.cum_n[j] += 1;
            self.cum_ok[j] += usize::from(j <= n);
        }
    }
}

/// One speculative round's drafts (`Qwen4Engine::spec_round`).
struct SpecRound {
    /// `b.x` index of the verify output.
    cur: usize,
    /// The verified drafts `d_1..d_kv`.
    drafts: Vec<u32>,
    /// When the verified drafts were all on the host.
    t_draft: Instant,
    /// Drafts made (`>= drafts.len()`).
    kd: usize,
}

/// Spec loop state (allocated with the MTP layer).
pub(super) struct Spec {
    /// Per GDN layer (`cfg.kind_index`): state slots + conv ring.
    gdn: Vec<GdnRing>,
    /// Per QSA layer: indexer-key tail ring `[TAIL_RING, IDX_DIM]`.
    qsa: Vec<D<f32>>,
    /// PLE conv history ring `[PLE_RING, RESID]`.
    ple: D<f32>,
    /// Ring mode: the rings (not the ping-pong states) hold the trunk state
    /// at `pos() = history.len()`.
    on: bool,
    /// Verify logits: row `i` at `i * stride` (`stride` = `VOCAB_PAD` with
    /// M2's head + row sampler, `VOCAB` for the generic head; `VROWS *
    /// VOCAB_PAD + VOCAB_PAD` f32, so every row can be read as
    /// `[VOCAB_PAD]`).
    vlogits: D<f32>,
    /// M2's multi-row lm_head (`simt_verify::lm_head_rows`) + row sampler
    /// (`sample_rows`) for `t > 1` verifies: on with the `q8` verify kernels
    /// unless `GROUT_QWEN4_SPEC_ROWS=0`. Persistent (never drop a
    /// stream-ordered buffer just before a capture: `engine_verify.rs`).
    rows: Option<RowsSampler>,
    /// The last verify's selections are `rows`' (else `targets` / `host`).
    last_rows: bool,
    /// Per-row selection `StepParams` `[VROWS * SP_WORDS]`.
    vsp: D<i32>,
    /// Verify selections `y_i` `[16]` i32 (device), and the mapped host
    /// words they are mirrored to.
    targets: D<i32>,
    host: PinnedHostBuffer<i32>,
    host_view: D<i32>,
    /// Scratch presence map of a verify (`RowSample::pres`).
    vpres: D<i8>,
    /// Committed trunk rows whose MTP rows are not run yet (lazy extend:
    /// `k = 0` rounds skip the MTP): `H` `[STASH_ROWS, RESID]` and next
    /// tokens `[STASH_ROWS]` of positions `pos() - lag .. pos()`.
    stash_h: D<f32>,
    stash_ids: D<i32>,
    /// The next tokens of one `extend_rows` chunk (fixed address: graphs).
    xids: D<i32>,
    lag: usize,
    /// Verify graphs per row count (`t - 1`): V0 (embed + layer 0) and V1
    /// (the rest), each with the `b.x` index it leaves its output in.
    vgraphs0: [Option<(RawGraph, usize)>; VROWS],
    vgraphs: [Option<(RawGraph, usize)>; VROWS],
    /// Recorded after a round's MTP flush (d_1 final) and after its draft
    /// steps (`spec_round`).
    d1_ev: Event,
    draft_ev: Event,
    /// Host-released stream gate in front of V1 (`spec_round`).
    gate: Gate,
    /// MTP extend graphs by (rows, MTP cache parity, `b.x` index of `H`)
    /// and draft graphs by (step, MTP cache parity, index share). Keys end
    /// with the draft head (hot or full: `HotCover`).
    xgraphs: HashMap<(usize, usize, usize, bool), RawGraph>,
    dgraphs: HashMap<(usize, usize, bool, bool), RawGraph>,
    /// Hot-head coverage of the committed tokens (draft-head choice).
    pub(super) cover: HotCover,
    pub(super) policy: DraftPolicy,
}

/// Device bytes of the spec state (fit check; with the MTP layer).
pub(super) fn bytes(num_gdn: usize, num_qsa: usize) -> usize {
    num_gdn * GdnRing::bytes(VROWS)
        + num_qsa * tail_ring_bytes()
        + ple_ring_bytes()
        + nbytes::<f32>((VROWS + 1) * VOCAB_PAD)
        + RowsSampler::bytes()
        + nbytes::<i32>(VROWS * SP_WORDS + 16)
        + VOCAB_PAD
        + nbytes::<f32>(STASH_ROWS * RESID)
        + nbytes::<i32>(2 * STASH_ROWS)
}

/// M2's head + row sampler for multi-row verifies (`Spec::rows`).
fn rows_on() -> bool {
    simt_verify::mode().q8 && std::env::var("GROUT_QWEN4_SPEC_ROWS").map_or(true, |v| v != "0")
}

/// A stream gate on a mapped pinned word: `wait` enqueues
/// `cuStreamWaitValue32(word >= seq)`, the host opens it by storing `seq`.
pub(super) struct Gate {
    word: PinnedHostBuffer<i32>,
    seq: u32,
}

impl Gate {
    fn new(stream: &Arc<Stream>) -> Result<Self> {
        let word = PinnedHostBuffer::<i32>::zeroed(stream.context(), 1).map_err(|e| anyhow!("pinned host alloc failed: {e:?}"))?;
        Ok(Self { word, seq: 0 })
    }

    /// The next sequence number (wrap-safe: the wait compares as a signed
    /// difference).
    fn next(&mut self) -> u32 {
        self.seq = self.seq.wrapping_add(1);
        self.seq
    }

    fn wait(&self, stream: &Arc<Stream>, seq: u32) -> Result<()> {
        use cutile::cuda_core::sys;
        // SAFETY: the word is page-locked, device-mapped (UVA) and lives as
        // long as the engine; the stream outlives the call.
        let rc = unsafe {
            sys::cuStreamWaitValue32_v2(
                stream.cu_stream(),
                self.word.as_ptr() as sys::CUdeviceptr,
                seq,
                sys::CUstreamWaitValue_flags_enum_CU_STREAM_WAIT_VALUE_GEQ as _,
            )
        };
        ensure!(rc == sys::cudaError_enum_CUDA_SUCCESS, "cuStreamWaitValue32 failed: {rc}");
        Ok(())
    }

    /// Opens the gate for `seq` when dropped.
    fn opener(&self, seq: u32) -> GateOpen {
        GateOpen { word: self.word.as_ptr() as *mut i32, seq }
    }
}

pub(super) struct GateOpen {
    word: *mut i32,
    seq: u32,
}

impl Drop for GateOpen {
    fn drop(&mut self) {
        // Everything the gated work reads from host memory (the engram
        // staging) is written before the word.
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        // SAFETY: the gate's pinned word, alive while the engine is.
        unsafe { std::ptr::write_volatile(self.word, self.seq as i32) };
    }
}

pub(super) fn new_spec(stream: &Arc<Stream>, num_gdn: usize, num_qsa: usize) -> Result<Spec> {
    let mut a = Alloc::new(stream);
    let host = PinnedHostBuffer::<i32>::zeroed(stream.context(), 16).map_err(|e| anyhow!("pinned host alloc failed: {e:?}"))?;
    let targets: D<i32> = a.zeros(&[16])?;
    // SAFETY: page-locked host memory is device-accessible at the same
    // address (UVA); `host` lives in the struct next to the view.
    let host_view =
        Arc::new(unsafe { Tensor::<i32>::borrow_raw_parts(host.as_ptr() as u64, targets.context().clone(), vec![16], vec![1]) });
    Ok(Spec {
        gdn: (0..num_gdn).map(|_| GdnRing::new(stream, VROWS)).collect::<Result<_>>()?,
        qsa: (0..num_qsa).map(|_| tail_ring_new(stream)).collect::<Result<_>>()?,
        ple: ple_ring_new(stream)?,
        on: false,
        vlogits: a.zeros(&[(VROWS + 1) * VOCAB_PAD])?,
        rows: rows_on().then(|| RowsSampler::new(stream)).transpose()?,
        last_rows: false,
        vsp: a.zeros(&[VROWS * SP_WORDS])?,
        targets,
        host,
        host_view,
        vpres: a.zeros(&[VOCAB_PAD])?,
        stash_h: a.zeros(&[STASH_ROWS, RESID])?,
        stash_ids: a.zeros(&[STASH_ROWS])?,
        xids: a.zeros(&[STASH_ROWS])?,
        lag: 0,
        vgraphs0: Default::default(),
        vgraphs: Default::default(),
        d1_ev: stream.context().new_event_with_flags(None).map_err(|e| anyhow!("event create failed: {e:?}"))?,
        draft_ev: stream.context().new_event_with_flags(None).map_err(|e| anyhow!("event create failed: {e:?}"))?,
        gate: Gate::new(stream)?,
        xgraphs: HashMap::new(),
        dgraphs: HashMap::new(),
        cover: HotCover::default(),
        policy: DraftPolicy::default(),
    })
}

/// Picks the draft head when a hot-vocabulary head is built: the hot head
/// can only draft tokens of its set, so the share of committed tokens
/// outside it (an EMA over `COVER_WINDOW` tokens, kept across requests)
/// bounds what it loses against the full head. Above `MISS_FULL` (text in
/// another language or domain) the drafts go through the full head until
/// the miss rate falls under `MISS_HOT` again. Depends only on the committed
/// tokens (deterministic). `GROUT_QWEN4_MTP_HOT_FALLBACK=0` keeps the hot
/// head. The verify always uses the full head, so this is speed only.
#[derive(Debug, Clone)]
pub(super) struct HotCover {
    pub miss: f64,
    pub full: bool,
    on: bool,
}

const COVER_WINDOW: f64 = 64.0;
const MISS_FULL: f64 = 0.06;
const MISS_HOT: f64 = 0.03;

impl Default for HotCover {
    fn default() -> Self {
        Self { miss: 0.0, full: false, on: std::env::var("GROUT_QWEN4_MTP_HOT_FALLBACK").map_or(true, |v| v != "0") }
    }
}

impl HotCover {
    /// After committed tokens `toks` (`hot(t)`: in the hot set); returns
    /// whether to draft through the full head.
    pub fn observe(&mut self, toks: &[u32], hot: impl Fn(u32) -> bool) -> bool {
        for &t in toks {
            self.miss += (f64::from(!hot(t)) - self.miss) / COVER_WINDOW;
        }
        if self.on {
            if self.full && self.miss < MISS_HOT {
                self.full = false;
            } else if !self.full && self.miss > MISS_FULL {
                self.full = true;
            }
        }
        self.full
    }
}

impl Spec {
    /// Graphs captured so far (a round that captured one paid for it).
    fn graphs(&self) -> usize {
        self.xgraphs.len() + self.dgraphs.len() + self.vgraphs.iter().chain(&self.vgraphs0).filter(|g| g.is_some()).count()
    }

    /// The rings when ring mode is on (`run_layers`).
    pub(super) fn rings(&self) -> Option<Rings<'_>> {
        self.on.then_some(Rings { gdn: &self.gdn, qsa: &self.qsa, ple: &self.ple })
    }
}

/// Borrowed rings for `run_layers`.
pub(super) struct Rings<'a> {
    pub gdn: &'a [GdnRing],
    pub qsa: &'a [D<f32>],
    pub ple: &'a D<f32>,
}

/// Whether to speculate (`GROUT_QWEN4_SPEC=0` turns the loop off with the
/// MTP loaded).
fn spec_env_on() -> bool {
    std::env::var("GROUT_QWEN4_SPEC").map_or(true, |v| v != "0")
}

/// Verify graphs (`GROUT_QWEN4_SPEC_GRAPH=0`: eager).
fn gather_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GROUT_QWEN4_SPEC_TRACE").is_ok_and(|v| v == "2"))
}

fn spec_graph_on() -> bool {
    std::env::var("GROUT_QWEN4_SPEC_GRAPH").map_or(true, |v| v != "0")
}

/// Fixed draft depth (`GROUT_QWEN4_SPEC_K=0..3`), bypassing the policy.
fn fixed_k() -> Option<usize> {
    std::env::var("GROUT_QWEN4_SPEC_K").ok().and_then(|v| v.parse::<usize>().ok()).map(|k| k.min(K_MAX))
}

/// Draft index mode (`GROUT_QWEN4_MTP_SHARE=1`: index share).
fn index_mode() -> IndexMode {
    if std::env::var("GROUT_QWEN4_MTP_SHARE").is_ok_and(|v| v == "1") { IndexMode::Share } else { IndexMode::Exact }
}

impl Qwen4Engine {
    /// Whether `generate` speculates: the MTP layer is loaded, the spec
    /// state exists and device selection handles the sampling parameters.
    pub fn spec_enabled(&self) -> bool {
        self.spec.is_some() && self.mtp.is_some() && spec_env_on() && self.device_sampling()
    }

    /// Deterministic draft policy (`--deterministic`).
    pub fn set_deterministic(&mut self, on: bool) {
        if let Some(s) = self.spec.as_mut() {
            s.policy.set_deterministic(on);
        }
    }

    /// Copies the ping-pong trunk states into the rings (ring mode on).
    pub(super) fn ring_enter(&mut self) -> Result<()> {
        if self.spec.as_ref().is_some_and(|s| s.on) {
            return Ok(());
        }
        self.leave_graph_mode()?;
        let pos = self.history.len();
        let Self { spec, gdn, qsa, ple, stream, .. } = self;
        let sp = spec.as_mut().context("no spec state (MTP not loaded)")?;
        for (st, r) in gdn.iter().zip(&sp.gdn) {
            ring_load(stream, st, r, pos)?;
        }
        for (c, r) in qsa.iter().zip(&sp.qsa) {
            ensure!(c.len == pos, "qsa cache holds {} positions at {pos}", c.len);
            tail_ring_load(stream, c, r)?;
        }
        ple_ring_load(stream, ple, &sp.ple, pos)?;
        sp.on = true;
        Ok(())
    }

    /// Copies the rings back into the ping-pong states (ring mode off).
    /// Called before every chunk that is not a ring verify.
    pub(super) fn ring_leave(&mut self) -> Result<()> {
        if !self.spec.as_ref().is_some_and(|s| s.on) {
            return Ok(());
        }
        let pos = self.history.len();
        let Self { spec, gdn, qsa, ple, stream, .. } = self;
        let sp = spec.as_mut().context("no spec state")?;
        for (st, r) in gdn.iter().zip(&sp.gdn) {
            ring_store(stream, r, st, pos)?;
        }
        for (c, r) in qsa.iter().zip(&sp.qsa) {
            ensure!(c.len == pos, "qsa cache holds {} positions at {pos}", c.len);
            tail_ring_store(stream, r, c)?;
        }
        ple_ring_store(stream, &sp.ple, ple, pos)?;
        sp.on = false;
        Ok(())
    }

    /// Ring mode is lost on reset (the states are zeroed).
    pub(super) fn ring_reset(&mut self) -> Result<()> {
        if let Some(sp) = self.spec.as_mut() {
            sp.on = false;
        }
        Ok(())
    }

    /// Enqueues the verify of `tokens` (`t = len <= VROWS` rows at `pos()`)
    /// on the rings: inputs, trunk, head on every row, per-row selection
    /// into `targets` / the host words. Commits nothing. Returns the `b.x`
    /// index holding the rows' `H`. Through per-`t` graphs (the ring
    /// forward reads every position from the device `StepParams`, so one
    /// capture serves every position) unless `GROUT_QWEN4_SPEC_GRAPH=0`.
    fn verify_enqueue(&mut self, ctx: &ExecutionContext, tokens: &[u32]) -> Result<usize> {
        let t = tokens.len();
        self.verify_check(t)?;
        self.upload_inputs(tokens)?;
        self.verify_prep(t)?;
        self.verify_launch(ctx, t, None)
    }

    fn verify_check(&self, t: usize) -> Result<()> {
        ensure!((1..=VROWS).contains(&t), "verify of {t} rows");
        ensure!(self.pos() + t <= self.max_seq, "verify past max_seq");
        ensure!(self.spec.as_ref().is_some_and(|s| s.on), "verify outside ring mode");
        Ok(())
    }

    /// The verify's device words: `StepParams` of the chunk, per-row
    /// selection words, the presence scratch.
    fn verify_prep(&mut self, t: usize) -> Result<()> {
        let pos0 = self.pos();
        self.step.set_chunk(&self.stream, pos0, t)?;
        // The decode graphs' device-word bookkeeping no longer holds.
        self.gs.dev_pos = None;
        self.gs.spec_g0 = None;
        // Per-row selection parameters: row i selects the token at
        // position pos0 + i + 1 (its noise key), with the engine's words.
        let sp = self.spec.as_mut().context("no spec state")?;
        sp.last_rows = t > 1 && sp.rows.is_some();
        if !sp.last_rows {
            // Only the generic per-row sampler reads them (M2's reads the
            // chunk's `StepParams`).
            let rows: Vec<i32> = (0..t)
                .flat_map(|i| {
                    StepParams { pos0: (pos0 + i) as i32, t: 1, count: (pos0 + i + 1) as i32, token: -1, ..self.step.host }
                        .words()
                })
                .collect();
            // SAFETY: pageable source staged by the driver before returning.
            unsafe { cutile::cuda_core::memcpy_htod_async(dptr(&sp.vsp), rows.as_ptr(), rows.len(), &self.stream) }
                .map_err(|e| anyhow!("verify StepParams H2D failed: {e:?}"))?;
        }
        // The rows' presence map starts as the reply's (the generic
        // per-row sampler; M2's reads the map + `ids` directly).
        if self.presence_penalty != 0.0 && !sp.last_rows {
            engine_mtp::dtod(&self.stream, dptr(&sp.vpres), dptr(&self.sampler.pres), VOCAB_PAD)?;
        }
        Ok(())
    }

    /// Launches the verify of `t` rows whose ids are in `b.ids`: V0 (embed +
    /// layer 0, which reads no engram rows), then V1 (PLE + layers 1.. +
    /// head + selection). With `gate`, V1 waits for the host to release
    /// `gate` (`GateOpen`) and copies the engram rows from the host
    /// staging first, so the host gathers them (it needs the drafts) while
    /// V0 runs and the V1 launch is off the critical path; without, the
    /// caller uploaded the engram rows already.
    fn verify_launch(&mut self, ctx: &ExecutionContext, t: usize, gate: Option<u32>) -> Result<usize> {
        if !spec_graph_on() {
            ensure!(gate.is_none(), "gated verify needs the verify graphs");
            let cur0 = self.verify_body0(ctx, t)?;
            return self.verify_body1(ctx, t, cur0);
        }
        // Capture both halves before anything is enqueued behind the gate:
        // a capture ends with a stream sync, which would wait for the gate
        // forever.
        self.verify_graphs(t)?;
        let sp = self.spec.as_ref().context("no spec state")?;
        let (g0, _) = sp.vgraphs0[t - 1].as_ref().context("no V0 graph")?;
        // SAFETY: the engine owns every buffer the graphs use.
        unsafe { g0.launch(&self.stream)? };
        if let Some(seq) = gate {
            // Nothing may sync the stream from here until the gate opens.
            sp.gate.wait(&self.stream, seq)?;
        }
        self.verify_launch_v1(t, gate.is_some())
    }

    /// Captures the V0 / V1 graphs of `t` rows if missing (syncs the
    /// stream: never with work pending behind a closed gate).
    fn verify_graphs(&mut self, t: usize) -> Result<()> {
        if self.spec.as_ref().is_some_and(|s| s.vgraphs0[t - 1].is_none()) {
            let stream = self.stream.clone();
            let mut cur = 0;
            let g = RawGraph::capture(&stream, |gctx| {
                cur = self.verify_body0(gctx, t)?;
                Ok(())
            })?;
            self.spec.as_mut().context("no spec state")?.vgraphs0[t - 1] = Some((g, cur));
        }
        let cur0 = self.spec.as_ref().context("no spec state")?.vgraphs0[t - 1].as_ref().context("no V0 graph")?.1;
        if self.spec.as_ref().is_some_and(|s| s.vgraphs[t - 1].is_none()) {
            let t0 = Instant::now();
            let stream = self.stream.clone();
            let mut cur = 0;
            let g = RawGraph::capture(&stream, |gctx| {
                cur = self.verify_body1(gctx, t, cur0)?;
                Ok(())
            })?;
            if std::env::var("GROUT_QWEN4_SPEC_LOG").is_ok_and(|v| v == "1") {
                eprintln!("qwen4: verify graph t={t} captured in {:.2}s ({} nodes)", t0.elapsed().as_secs_f64(), g.node_count());
            }
            self.spec.as_mut().context("no spec state")?.vgraphs[t - 1] = Some((g, cur));
        }
        Ok(())
    }

    /// V1 of a graph verify of `t` rows after a V0 (of `t` or more rows:
    /// rows past `t` are rejected rows, which leave no trace). `gated`: the
    /// engram rows come from the host staging (written before the gate
    /// opens). Returns the `b.x` index of the output.
    fn verify_launch_v1(&mut self, t: usize, gated: bool) -> Result<usize> {
        let sp = self.spec.as_ref().context("no spec state")?;
        if gated {
            // SAFETY: pinned source, written before the gate opens; the
            // round syncs before the staging is rewritten.
            unsafe {
                cutile::cuda_core::memcpy_htod_async(dptr(&self.b.emb_fp8), self.host.emb.as_ptr(), t * TOKEN_BYTES, &self.stream)
                    .map_err(|e| anyhow!("engram H2D failed: {e:?}"))?;
            }
        }
        let (g1, cur) = sp.vgraphs[t - 1].as_ref().context("no verify graph")?;
        // SAFETY: the engine owns every buffer the graphs use.
        unsafe { g1.launch(&self.stream)? };
        Ok(*cur)
    }

    /// V0 of a verify: embed + layer 0 (GDN on its ring; no engram input).
    fn verify_body0(&mut self, ctx: &ExecutionContext, t: usize) -> Result<usize> {
        let pos0 = self.pos();
        embed_rows(ctx, &self.w.embed, &self.b.ids, t, &self.b.x[0])?;
        self.run_layers(ctx, pos0, t, 0..1, 0, None)
    }

    /// A speculative round of `k >= 1` drafts, all verified (fixed depth,
    /// `GROUT_QWEN4_SPEC_K`): the stashed MTP rows (which also draft d_1),
    /// draft steps 2..=k and the verify of `[anchor, d_1..d_k]`, enqueued at
    /// once with the drafts reaching the verify on the device (anchor H2D,
    /// drafts D2D). V1 waits behind the gate for the engram rows, which the
    /// host gathers token by token as the tokens become known (anchor while
    /// the MTP extend runs, d_1 while draft steps 2..=k run, the rest while
    /// V0 runs; cold rows are page faults on the mapped table).
    fn spec_round_fixed(&mut self, ctx: &ExecutionContext, anchor: u32, k: usize, mode: IndexMode) -> Result<SpecRound> {
        let t = k + 1;
        self.verify_check(t)?;
        // Draft slots 0..k are rewritten by this round's extend / draft
        // steps; poll them as they land. The first round of a request has
        // d_1 from `mtp_step` already (empty stash: nothing rewrites slot 0).
        let lag = self.spec.as_ref().context("no spec state")?.lag;
        self.mtp.as_mut().context("no mtp")?.mtp.clear_host_drafts_from(usize::from(lag == 0), k);
        self.stash_flush(ctx, false)?;
        // A flush of several extend chunks writes slot 0 once per chunk:
        // d_1 is final only after the whole flush (event, not polling).
        let sp = self.spec.as_ref().context("no spec state")?;
        sp.d1_ev.record(&self.stream).map_err(|e| anyhow!("event record failed: {e:?}"))?;
        if !spec_graph_on() {
            // Eager: wait for the drafts, then an ungated verify (an eager
            // body may sync the stream, which a pending gate would hang).
            self.spec_draft(ctx, 2, k, mode)?;
            self.sync()?;
            let drafts: Vec<u32> = self.mtp.as_ref().context("no mtp")?.mtp.host_drafts(k).iter().map(|d| d.token).collect();
            let t_draft = Instant::now();
            let mut tokens = vec![anchor];
            tokens.extend_from_slice(&drafts);
            let cur = self.verify_enqueue(ctx, &tokens)?;
            return Ok(SpecRound { cur, drafts, t_draft, kd: k });
        }
        self.spec_draft(ctx, 2, k, mode)?;
        self.host.ids.as_mut_slice()[0] = anchor as i32;
        {
            let st = self.mtp.as_ref().context("no mtp")?;
            // SAFETY: pinned source, untouched until the round's sync.
            unsafe {
                cutile::cuda_core::memcpy_htod_async(dptr(&self.b.ids), self.host.ids.as_ptr(), 1, &self.stream)
                    .map_err(|e| anyhow!("ids H2D failed: {e:?}"))?;
            }
            engine_mtp::dtod(&self.stream, dptr(&self.b.ids) + 4, dptr(&st.mtp.draft_ids), k * 4)?;
        }
        let sp = self.spec.as_mut().context("no spec state")?;
        sp.draft_ev.record(&self.stream).map_err(|e| anyhow!("event record failed: {e:?}"))?;
        let seq = sp.gate.next();
        // Opens the gate on every exit (an error must not leave the stream
        // blocked).
        let open = sp.gate.opener(seq);
        self.verify_prep(t)?;
        let cur = self.verify_launch(ctx, t, Some(seq))?;
        // Engram rows, token by token.
        let hist = self.engram_hist();
        let g0 = Instant::now();
        let mut tokens = vec![anchor; t];
        self.engram.gather_at(&tokens, hist, 0..1, self.host.emb.as_mut_slice());
        let sp = self.spec.as_ref().context("no spec state")?;
        sp.d1_ev.synchronize().map_err(|e| anyhow!("draft wait failed: {e:?}"))?;
        for i in 1..t {
            tokens[i] = if i == 1 {
                self.mtp.as_ref().context("no mtp")?.mtp.poll_draft(0).context("draft 1 not written by the flush")?
            } else {
                self.wait_draft(i - 1)?
            };
            self.engram.gather_at(&tokens, hist, i..i + 1, self.host.emb.as_mut_slice());
        }
        let t_draft = Instant::now();
        let drafts = tokens[1..].to_vec();
        drop(open);
        if gather_trace() {
            eprintln!(
                "spec-gather t {t} gather+waits {:.1} us, after drafts {:.1} us",
                g0.elapsed().as_secs_f64() * 1e6,
                t_draft.elapsed().as_secs_f64() * 1e6
            );
        }
        Ok(SpecRound { cur, drafts, t_draft, kd: k })
    }

    /// A chained speculative round (the policy's): the stashed MTP rows
    /// (which also draft d_1), then as each draft and its confidence land
    /// on the host, `keep(j)` (verify draft j?) and `more(j)` (draft step
    /// j + 1?), up to `max` drafts; then the verify of `[anchor, d_1..d_kv]`
    /// (drafts D2D, V0, V1 behind the gate). The engram row of each kept
    /// draft is gathered while the next step or V0 runs. Each extra step and
    /// the verify launch wait for a host decision (a launch gap of ~10 us
    /// each, against ~0.18 ms per draft step and 0.5-0.8 ms per verify row
    /// the decisions save). Eager mode (`GROUT_QWEN4_SPEC_GRAPH=0`) makes
    /// the same decisions and verifies ungated.
    fn spec_round_chain(
        &mut self,
        ctx: &ExecutionContext,
        anchor: u32,
        max: usize,
        mode: IndexMode,
        pol: &mut DraftPolicy,
    ) -> Result<SpecRound> {
        let graph = spec_graph_on();
        self.verify_check(max + 1)?;
        let lag = self.spec.as_ref().context("no spec state")?.lag;
        self.mtp.as_mut().context("no mtp")?.mtp.clear_host_drafts_from(usize::from(lag == 0), max);
        self.stash_flush(ctx, false)?;
        // A flush of several extend chunks writes slot 0 once per chunk:
        // d_1 is final only after the whole flush (event, not polling).
        let sp = self.spec.as_ref().context("no spec state")?;
        sp.d1_ev.record(&self.stream).map_err(|e| anyhow!("event record failed: {e:?}"))?;
        let hist = self.engram_hist();
        let g0 = Instant::now();
        let mut tokens = vec![anchor];
        if graph {
            self.host.ids.as_mut_slice()[0] = anchor as i32;
            // SAFETY: pinned source, untouched until the round's sync.
            unsafe {
                cutile::cuda_core::memcpy_htod_async(dptr(&self.b.ids), self.host.ids.as_ptr(), 1, &self.stream)
                    .map_err(|e| anyhow!("ids H2D failed: {e:?}"))?;
            }
            self.engram.gather_at(&tokens, hist, 0..1, self.host.emb.as_mut_slice());
        }
        // Spin: the GPU idles from here until the host decides.
        let sp = self.spec.as_ref().context("no spec state")?;
        while !sp.d1_ev.query().map_err(|e| anyhow!("draft wait failed: {e:?}"))? {
            std::hint::spin_loop();
        }
        // Engram rows gathered so far (graph mode), drafts made and kept.
        let mut gathered = 1;
        let (mut kd, mut kv) = (1, 0);
        loop {
            let j = kd;
            let tok = if j == 1 {
                self.mtp.as_ref().context("no mtp")?.mtp.poll_draft(0).context("draft 1 not written by the flush")?
            } else {
                self.wait_draft(j - 1)?
            };
            if !pol.keep(j, self.wait_conf(j - 1)?) {
                break;
            }
            kv = j;
            tokens.push(tok);
            if j >= max || !pol.more(j) {
                break;
            }
            kd = j + 1;
            self.spec_draft(ctx, kd, kd, mode)?;
            let sp = self.spec.as_ref().context("no spec state")?;
            sp.draft_ev.record(&self.stream).map_err(|e| anyhow!("event record failed: {e:?}"))?;
            if graph {
                self.engram.gather_at(&tokens, hist, j..j + 1, self.host.emb.as_mut_slice());
                gathered = j + 1;
            }
        }
        let t = kv + 1;
        if !graph {
            let t_draft = Instant::now();
            let cur = self.verify_enqueue(ctx, &tokens)?;
            return Ok(SpecRound { cur, drafts: tokens[1..].to_vec(), t_draft, kd });
        }
        if kv > 0 {
            let st = self.mtp.as_ref().context("no mtp")?;
            engine_mtp::dtod(&self.stream, dptr(&self.b.ids) + 4, dptr(&st.mtp.draft_ids), kv * 4)?;
        }
        // Capture before anything waits behind the gate (a capture syncs).
        self.verify_graphs(t)?;
        let sp = self.spec.as_mut().context("no spec state")?;
        let seq = sp.gate.next();
        // Opens the gate on every exit (an error must not leave the stream
        // blocked).
        let open = sp.gate.opener(seq);
        self.verify_prep(t)?;
        let cur = self.verify_launch(ctx, t, Some(seq))?;
        if gathered < t {
            self.engram.gather_at(&tokens, hist, gathered..t, self.host.emb.as_mut_slice());
        }
        let t_draft = Instant::now();
        drop(open);
        if gather_trace() {
            eprintln!(
                "spec-gather kd {kd} kv {kv} gather+waits {:.1} us, after drafts {:.1} us",
                g0.elapsed().as_secs_f64() * 1e6,
                t_draft.elapsed().as_secs_f64() * 1e6
            );
        }
        Ok(SpecRound { cur, drafts: tokens[1..].to_vec(), t_draft, kd })
    }

    /// Draft step `i + 1`'s confidence: written by the same kernel as its
    /// token, so this spins only for the mapped write's visibility.
    fn wait_conf(&self, i: usize) -> Result<f32> {
        let m = &self.mtp.as_ref().context("no mtp")?.mtp;
        let ev = &self.spec.as_ref().context("no spec state")?.draft_ev;
        let mut spins = 0u32;
        loop {
            if let Some(c) = m.poll_conf(i) {
                return Ok(c);
            }
            spins = spins.wrapping_add(1);
            if spins % 256 == 0 && ev.query().map_err(|e| anyhow!("draft event query failed: {e:?}"))? {
                return m.poll_conf(i).with_context(|| format!("draft confidence {i} not written by the round"));
            }
            std::hint::spin_loop();
        }
    }


    /// Draft-head choice after committed tokens (`HotCover`; only with a
    /// hot head built and turned on at load).
    fn hot_cover(&mut self, toks: &[u32]) {
        let Self { mtp, spec, .. } = self;
        let (Some(st), Some(sp)) = (mtp.as_mut(), spec.as_mut()) else { return };
        if st.mtp.hot.is_none() || !st.hot_wanted {
            return;
        }
        let full = sp.cover.observe(toks, |t| st.mtp.hot_contains(t));
        st.mtp.set_hot(!full);
    }

    /// Spins until draft slot `i` is written (`Mtp::poll_draft`), checking
    /// that the round's draft work has not finished without writing it.
    fn wait_draft(&self, i: usize) -> Result<u32> {
        let m = &self.mtp.as_ref().context("no mtp")?.mtp;
        let ev = &self.spec.as_ref().context("no spec state")?.draft_ev;
        let mut spins = 0u32;
        loop {
            if let Some(tok) = m.poll_draft(i) {
                return Ok(tok);
            }
            spins = spins.wrapping_add(1);
            if spins % 256 == 0 && ev.query().map_err(|e| anyhow!("draft event query failed: {e:?}"))? {
                // Done: the word must be there now (mapped writes precede it).
                return m.poll_draft(i).with_context(|| format!("draft slot {i} not written by the round"));
            }
            std::hint::spin_loop();
        }
    }

    /// V1 of a verify (after V0's `cur0`): PLE + ring trunk layers 1.., head,
    /// per-row selection. Position-independent.
    fn verify_body1(&mut self, ctx: &ExecutionContext, t: usize, cur0: usize) -> Result<usize> {
        let pos0 = self.pos();
        let cur = self.run_layers(ctx, pos0, t, 1..LAYERS, cur0, None)?;
        let this = &*self;
        let (w, b, sc, sampler) = (&this.w, &this.b, &this.sc, &this.sampler);
        let sp = this.spec.as_ref().context("no spec state")?;
        let (logits, stride) = if t == 1 {
            // Plain decode's head (bit-identical k = 0 rounds).
            this.head_last(ctx, cur, 1)?;
            (&b.logits_pad, 0)
        } else {
            hc_pre(ctx, &w.final_hc, &b.x[cur], t, &sc.hc, &b.m, None)?;
            let stride = if sp.rows.is_some() { VOCAB_PAD } else { VOCAB };
            // SAFETY: a `[VROWS, stride]` view of `vlogits`, which outlives it.
            let lv = unsafe {
                Tensor::<f32>::borrow_raw_parts(
                    dptr(&sp.vlogits),
                    sp.vlogits.context().clone(),
                    vec![VROWS as i32, stride as i32],
                    vec![stride as i32, 1],
                )
            };
            if let Some(rows) = &sp.rows {
                // M2: one head launch at row stride VOCAB_PAD, one sampler
                // for every row (same selection as the per-row path).
                simt_verify::lm_head_rows(ctx, &w.lm_head, &b.m, t, &lv, VOCAB_PAD)?;
                rows.launch(ctx, &lv, t, &sampler.pres, &b.ids, &this.step.dev)?;
                return Ok(cur);
            }
            verify::lm_head(ctx, &w.lm_head, &b.m, t, &lv)?;
            (&sp.vlogits, VOCAB)
        };
        let rs = RowSample { logits, stride, vsp: &sp.vsp, pres: &sp.vpres, out: &sp.targets, host_out: &sp.host_view };
        verify::sample_rows(ctx, sampler, &rs, t)?;
        Ok(cur)
    }

    /// Teacher-forced verify (numerics: KL `--mode verify`, tests): runs
    /// `tokens` (`1..=VROWS` rows at `pos()`) through the ring verify path,
    /// commits every row and returns their logits (`[t, VOCAB]` row-major).
    /// Enters ring mode; the MTP cache is left stale.
    pub fn verify_forced(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.verify_commit(tokens, tokens.len())
    }

    /// [`Self::verify_forced`] committing only the first `commit` rows (the
    /// rest are rejected: rollback tests).
    pub fn verify_commit(&mut self, tokens: &[u32], commit: usize) -> Result<Vec<f32>> {
        ensure!(commit <= tokens.len(), "verify_commit: {commit} of {} rows", tokens.len());
        ensure!(self.spec.is_some(), "verify_forced: no spec state (load with the MTP layer)");
        self.ring_enter()?;
        self.mtp_stale();
        let t = tokens.len();
        let ctx = ExecutionContext::new(self.stream.clone());
        let ran = self.verify_enqueue(&ctx, tokens);
        let synced = self.sync();
        drop(ctx);
        ran?;
        synced?;
        let sp = self.spec.as_ref().context("no spec state")?;
        let mut v = vec![0f32; t * VOCAB];
        if t == 1 {
            v.copy_from_slice(&super::d2h(&self.stream, &self.b.logits_pad, VOCAB)?);
        } else {
            let stride = if sp.rows.is_some() { VOCAB_PAD } else { VOCAB };
            let all = super::d2h(&self.stream, &sp.vlogits, t * stride)?;
            for (i, r) in v.chunks_mut(VOCAB).enumerate() {
                r.copy_from_slice(&all[i * stride..i * stride + VOCAB]);
            }
        }
        self.spec_commit(tokens, commit, &[])?;
        Ok(v)
    }

    /// The verify selections `y_0..y_{t-1}` (after a sync).
    fn targets_host(&self, t: usize) -> Result<Vec<u32>> {
        let sp = self.spec.as_ref().context("no spec state")?;
        if let Some(rows) = sp.rows.as_ref().filter(|_| sp.last_rows) {
            return Ok((0..t).map(|j| rows.token(j)).collect());
        }
        let h = sp.host.as_slice();
        // SAFETY: device-written mapped words, read after a sync.
        Ok((0..t).map(|i| unsafe { std::ptr::read_volatile(&h[i]) } as u32).collect())
    }

    /// Commits `c` rows of the last verify (`tokens[..c]` at `pos()`):
    /// history, QSA lengths, presence of the emitted selections
    /// `emitted`. The rings need nothing (positions come from `pos0`).
    fn spec_commit(&mut self, tokens: &[u32], c: usize, emitted: &[u32]) -> Result<()> {
        let pos = self.pos();
        self.history.extend_from_slice(&tokens[..c]);
        for q in &mut self.qsa {
            q.len = pos + c;
        }
        if self.presence_penalty != 0.0 {
            for &tok in emitted {
                if self.generated.insert(tok) {
                    // SAFETY: one byte inside the presence map; stream-ordered.
                    unsafe { cutile::cuda_core::memset_d8_async(self.sampler.pres_ptr() + tok as u64, 1, 1, &self.stream) }
                        .map_err(|e| anyhow!("presence set failed: {e:?}"))?;
                }
            }
        } else {
            self.generated.extend(emitted.iter().copied());
        }
        Ok(())
    }

    /// Appends the `c` committed rows of the last verify to the MTP stash
    /// (`H` from `b.x[cur]` rows `0..c`, next tokens `targets[0..c]`).
    fn stash_push(&mut self, cur: usize, c: usize) -> Result<()> {
        let Self { spec, b, stream, .. } = self;
        let sp = spec.as_mut().context("no spec state")?;
        ensure!(sp.lag + c <= STASH_ROWS, "mtp stash overflow");
        let row = engine_mtp::ROW;
        engine_mtp::dtod(stream, dptr(&sp.stash_h) + (sp.lag * row) as u64, dptr(&b.x[cur]), c * row)?;
        let src = match sp.rows.as_ref().filter(|_| sp.last_rows) {
            Some(rows) => dptr(&rows.out),
            None => dptr(&sp.targets),
        };
        engine_mtp::dtod(stream, dptr(&sp.stash_ids) + (sp.lag * 4) as u64, src, c * 4)?;
        sp.lag += c;
        Ok(())
    }

    /// Runs the stashed MTP rows (`Mtp::extend`, which also drafts step 1
    /// from the last one). `keep_last`: leave the last row pending instead
    /// (`mtp_after_chunk`'s state after a chunk; a stop).
    fn stash_flush(&mut self, ctx: &ExecutionContext, keep_last: bool) -> Result<()> {
        let lag = self.spec.as_ref().context("no spec state")?.lag;
        if lag == 0 {
            return Ok(());
        }
        let n = lag - usize::from(keep_last);
        let pos0 = self.pos() - lag;
        // Power-of-two chunks: a handful of extend shapes (JIT variants,
        // graphs up to VROWS rows) whatever the stash length.
        let mut s0 = 0;
        while s0 < n {
            let cn = 1usize << (n - s0).min(self.t_max).ilog2();
            self.extend_rows(ctx, s0, pos0 + s0, cn)?;
            s0 += cn;
        }
        let Self { mtp, spec, stream, .. } = self;
        let sp = spec.as_mut().context("no spec state")?;
        if keep_last {
            let st = mtp.as_mut().context("no mtp")?;
            let row = engine_mtp::ROW;
            engine_mtp::dtod(stream, dptr(&st.pending), dptr(&sp.stash_h) + ((lag - 1) * row) as u64, row)?;
        }
        sp.lag = 0;
        Ok(())
    }

    /// MTP extend over stash rows `s0..s0 + n` at `pos0` (copied into
    /// `b.x[0]`), through a graph per (n, cache parity) for `n <= VROWS`.
    fn extend_rows(&mut self, ctx: &ExecutionContext, s0: usize, pos0: usize, n: usize) -> Result<()> {
        {
            let Self { mtp, spec, b, stream, .. } = &mut *self;
            let sp = spec.as_ref().context("no spec state")?;
            let row = engine_mtp::ROW;
            engine_mtp::dtod(stream, dptr(&b.x[0]), dptr(&sp.stash_h) + (s0 * row) as u64, n * row)?;
            engine_mtp::dtod(stream, dptr(&sp.xids), dptr(&sp.stash_ids) + (s0 * 4) as u64, n * 4)?;
            mtp.as_mut().context("no mtp")?.mtp.set_rows(stream, pos0, n)?;
        }
        let eager = |this: &mut Self, ctx: &ExecutionContext| -> Result<()> {
            let Self { mtp, spec, b, sc, w, .. } = this;
            let st = mtp.as_mut().context("no mtp")?;
            let sp = spec.as_ref().context("no spec state")?;
            // SAFETY: `n <= STASH_ROWS` words of `xids`.
            let ids = unsafe { verify::view1(&sp.xids, 0, n) };
            st.mtp.extend(ctx, &engine_mtp::io(b, sc, w), 0, &ids, pos0, n)?;
            Ok(())
        };
        if !spec_graph_on() || n > VROWS {
            return eager(self, ctx);
        }
        let m = &self.mtp.as_ref().context("no mtp")?.mtp;
        ensure!(m.len == pos0 && m.cache.len == pos0, "mtp: cache holds {} rows, extend at {pos0}", m.len);
        let key = (n, m.cache.cur, 0, m.hot_on());
        if self.spec.as_ref().context("no spec state")?.xgraphs.contains_key(&key) {
            // The host side of `Mtp::extend` (the graph does the device side).
            let m = &mut self.mtp.as_mut().context("no mtp")?.mtp;
            m.len = pos0 + n;
            m.cache.len = pos0 + n;
            m.cache.cur ^= 1;
        } else {
            // Capturing runs the host side once.
            let stream = self.stream.clone();
            let g = RawGraph::capture(&stream, |gctx| eager(self, gctx))?;
            self.spec.as_mut().context("no spec state")?.xgraphs.insert(key, g);
        }
        let g = &self.spec.as_ref().context("no spec state")?.xgraphs[&key];
        // SAFETY: the engine owns every buffer the graph uses.
        unsafe { g.launch(&self.stream) }
    }

    /// MTP draft steps `from..=to` (`Mtp::draft_steps`), through a graph
    /// per (step, cache parity, mode, head) unless
    /// `GROUT_QWEN4_SPEC_GRAPH=0`. One graph per step serves both the fixed
    /// rounds (steps enqueued back to back) and the chained ones.
    fn spec_draft(&mut self, ctx: &ExecutionContext, from: usize, to: usize, mode: IndexMode) -> Result<()> {
        for i in from.max(2)..=to {
            let eager = |this: &mut Self, ctx: &ExecutionContext| -> Result<()> {
                let Self { mtp, b, sc, w, .. } = this;
                mtp.as_mut().context("no mtp")?.mtp.draft_steps(ctx, &engine_mtp::io(b, sc, w), i, i, mode)
            };
            if !spec_graph_on() {
                eager(self, ctx)?;
                continue;
            }
            let m = &self.mtp.as_ref().context("no mtp")?.mtp;
            let key = (i, m.cache.cur, matches!(mode, IndexMode::Share), m.hot_on());
            if !self.spec.as_ref().context("no spec state")?.dgraphs.contains_key(&key) {
                let stream = self.stream.clone();
                let g = RawGraph::capture(&stream, |gctx| eager(self, gctx))?;
                self.spec.as_mut().context("no spec state")?.dgraphs.insert(key, g);
            }
            let g = &self.spec.as_ref().context("no spec state")?.dgraphs[&key];
            // SAFETY: as in `extend_rows`.
            unsafe { g.launch(&self.stream)? };
        }
        Ok(())
    }

    /// Speculative decoding from the current state (server resume path):
    /// `first` is the token selected after the fed history (already
    /// emitted by the caller). Emits up to `max_new` more tokens through
    /// `on_token` (stopping as `generate_spec_streaming` does) and returns
    /// them with the statistics. Requires [`Self::spec_enabled`] and
    /// [`Self::mtp_ready`].
    pub fn decode_spec(&mut self, first: u32, max_new: usize, mut on_token: impl FnMut(u32) -> bool) -> Result<(Vec<u32>, SpecStats)> {
        ensure!(self.spec_enabled() && self.mtp_ready(), "decode_spec: MTP cache not in step with the trunk");
        let mut out = vec![first];
        let mut stats = SpecStats::default();
        if max_new > 0 {
            self.spec_decode(first, max_new + 1, &mut out, &mut on_token, &mut stats)?;
        }
        out.remove(0);
        stats.tokens = out.len();
        Ok((out, stats))
    }

    /// Prefills `ids` from an empty cache, then decodes up to `max_new`
    /// tokens speculatively (module docs), calling `on_token` with each
    /// (return `false` to stop). Falls back to plain decoding when
    /// [`Self::spec_enabled`] is false.
    pub fn generate_spec_streaming(
        &mut self,
        ids: &[u32],
        max_new: usize,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<super::Qwen4Output> {
        if !self.spec_enabled() {
            return self.generate_ids_streaming(ids, max_new, on_token);
        }
        self.reset()?;
        self.clear_generated();
        let t0 = Instant::now();
        self.feed(ids)?;
        let prompt_elapsed = t0.elapsed();
        let t1 = Instant::now();
        let mut out = Vec::with_capacity(max_new + VROWS);
        let mut stats = SpecStats::default();
        if max_new > 0 {
            let first = self.next_token()?;
            out.push(first);
            let stop = !on_token(first) || self.cfg.stop_ids().contains(&first) || out.len() >= max_new;
            if !stop {
                self.spec_decode(first, max_new, &mut out, &mut on_token, &mut stats)?;
            }
        }
        stats.tokens = out.len().saturating_sub(1);
        if std::env::var("GROUT_QWEN4_SPEC_LOG").is_ok_and(|v| v == "1") {
            eprintln!("qwen4: {} | policy {}", stats.line(), self.spec.as_ref().map_or(String::new(), |s| s.policy.table()));
        }
        Ok(super::Qwen4Output {
            text: self.tokenizer.decode_ids(&out, true).map_err(|e| anyhow!("detokenize failed: {e}"))?,
            token_ids: out,
            prompt_tokens: ids.len(),
            prompt_elapsed,
            decode_elapsed: t1.elapsed(),
            spec: Some(stats),
        })
    }

    /// The speculative decode loop from `anchor` (the token after the fed
    /// history, already in `out`) until a stop id, `on_token` returning
    /// false, or `max_new` tokens in `out`.
    fn spec_decode(
        &mut self,
        mut anchor: u32,
        max_new: usize,
        out: &mut Vec<u32>,
        on_token: &mut impl FnMut(u32) -> bool,
        st: &mut SpecStats,
    ) -> Result<()> {
        // MTP row of the last fed position with the anchor: draft d_1.
        self.mtp_step(anchor)?;
        self.ring_enter()?;
        let fixed = fixed_k();
        let mode = index_mode();
        let stops = self.cfg.stop_ids().to_vec();
        if let Some(s) = self.spec.as_mut() {
            s.policy.new_request();
        }
        if let Some(s) = self.spec.as_mut() {
            s.lag = 0;
        }
        // When the last verify finished.
        let mut last_done: Option<Instant> = None;
        let trace = std::env::var("GROUT_QWEN4_SPEC_TRACE").is_ok_and(|v| v == "1");
        // Diagnostics: commit one token per round (every position gets a
        // round, so a trace holds the acceptance run at every position).
        let step1 = std::env::var("GROUT_QWEN4_SPEC_STEP1").is_ok_and(|v| v == "1");
        loop {
            let p = self.pos();
            let room = self.max_seq.saturating_sub(p);
            ensure!(room >= 1, "reached max_seq {} during generation", self.max_seq);
            let pick = match fixed {
                Some(k) => k,
                None => self.spec.as_mut().context("no spec")?.policy.next_k(p).k,
            };
            let kmax = pick.min(room - 1).min(max_new.saturating_sub(out.len()).max(1) - 1).min(K_MAX);
            let round_t0 = last_done.unwrap_or_else(Instant::now);
            // 1. MTP rows of the stashed committed rows (with draft step 1
            // from the last), draft steps 2..=kd.
            let ctx = ExecutionContext::new(self.stream.clone());
            // A flush of more rows than one round commits (after plain
            // rounds) is not a cost of this round's size.
            let lag0 = self.spec.as_ref().map_or(0, |s| s.lag);
            let graphs0 = self.spec.as_ref().map_or(0, Spec::graphs);
            let big_flush = kmax >= 1 && lag0 > VROWS;
            // 2. Verify [anchor, d_1..d_kv] (kv <= kd: the policy drops
            // drafts by their confidence as they land): one enqueue; the
            // host only waits for the drafts (engram gather) and then for
            // the whole round.
            let ran = (|| -> Result<SpecRound> {
                if kmax >= 1 && fixed.is_some() {
                    return self.spec_round_fixed(&ctx, anchor, kmax, mode);
                }
                if kmax >= 1 {
                    // The policy rides along by value (the round borrows the
                    // engine).
                    let mut pol = self.spec.as_ref().context("no spec")?.policy.clone();
                    let r = self.spec_round_chain(&ctx, anchor, kmax, mode, &mut pol);
                    self.spec.as_mut().context("no spec")?.policy = pol;
                    return r;
                }
                if self.spec.as_ref().is_some_and(|s| s.lag + VROWS > STASH_ROWS) {
                    self.stash_flush(&ctx, false)?;
                }
                let cur = self.verify_enqueue(&ctx, &[anchor])?;
                Ok(SpecRound { cur, drafts: Vec::new(), t_draft: Instant::now(), kd: 0 })
            })();
            let synced = self.sync();
            drop(ctx);
            let SpecRound { cur, drafts, t_draft, kd } = ran?;
            synced?;
            let k = drafts.len();
            let mut tokens = Vec::with_capacity(k + 1);
            tokens.push(anchor);
            tokens.extend_from_slice(&drafts);
            let y = self.targets_host(k + 1)?;
            let t_verify = Instant::now();
            st.draft_s += (t_draft - round_t0).as_secs_f64();
            st.verify_s += (t_verify - t_draft).as_secs_f64();
            // 3. Accept: n drafts, emit y_0..y_n (stop ids / callback /
            // max_new may cut the emission short).
            let n = (0..k).take_while(|&i| drafts[i] == y[i]).count();
            let mut emitted = 0;
            let mut stop = false;
            for &tok in &y[..=if step1 { 0 } else { n }] {
                out.push(tok);
                emitted += 1;
                if !on_token(tok) || stops.contains(&tok) || out.len() >= max_new {
                    stop = true;
                    break;
                }
            }
            // 4. Commit the rows the emitted tokens follow (`emitted` <= n + 1)
            // and stash their MTP rows.
            self.spec_commit(&tokens, emitted, &y[..emitted])?;
            self.stash_push(cur, emitted)?;
            self.hot_cover(&y[..emitted]);
            st.observe(k, n);
            st.drafted += kd;
            // Round cost: last verify done -> this verify done (extend +
            // draft + verify + host work).
            // Rounds that captured a graph are not cost samples either.
            let cold = self.spec.as_ref().map_or(0, Spec::graphs) != graphs0;
            let secs = (last_done.is_some() && !big_flush && !cold).then(|| (t_verify - round_t0).as_secs_f64());
            // Fixed-depth rounds (`GROUT_QWEN4_SPEC_K`, the server's warmup)
            // leave the policy alone: they record no confidences.
            if let Some(s) = self.spec.as_mut().filter(|_| fixed.is_none()) {
                s.policy.observe(kd, k, n, secs);
            }
            if trace {
                let conf: Vec<String> = self
                    .mtp
                    .as_ref()
                    .map(|m| m.mtp.host_drafts(kd).iter().map(|d| format!("{:.4}", d.conf)).collect())
                    .unwrap_or_default();
                eprintln!(
                    "spec-round {p} k {k} n {n} {:.3} ms lag {} conf {} kd {kd}",
                    (t_verify - round_t0).as_secs_f64() * 1e3,
                    lag0,
                    conf.join(",")
                );
            }
            last_done = Some(t_verify);
            if stop {
                // Leave the MTP cache as a chunk would (rows through the
                // second-last committed one, the last row's H pending), so a
                // resume (server prefix cache) can speculate again.
                let ctx = ExecutionContext::new(self.stream.clone());
                let ran = self.stash_flush(&ctx, true);
                let synced = self.sync();
                drop(ctx);
                ran?;
                synced?;
                break;
            }
            anchor = y[emitted - 1];
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The full head takes over when the hot set misses too often and hands
    /// back once the text is covered again.
    #[test]
    fn hot_cover_hysteresis() {
        let mut c = HotCover { on: true, ..HotCover::default() };
        let hot = |t: u32| t < 100;
        assert!(!c.observe(&[1; 200], hot));
        // 1 miss in 10: above MISS_FULL after enough tokens.
        let mixed: Vec<u32> = (0..400).map(|i| if i % 10 == 0 { 500 } else { 1 }).collect();
        assert!(c.observe(&mixed, hot), "{}", c.miss);
        // 4% misses: between the thresholds, stays on the full head.
        let some: Vec<u32> = (0..400).map(|i| if i % 25 == 0 { 500 } else { 1 }).collect();
        assert!(c.observe(&some, hot), "{}", c.miss);
        assert!(!c.observe(&[1; 200], hot), "{}", c.miss);
        let mut off = HotCover { on: false, ..HotCover::default() };
        assert!(!off.observe(&[500; 200], hot));
    }
}
