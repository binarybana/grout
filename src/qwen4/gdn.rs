//! Gated DeltaNet block (Qwen3.5 GDN with a sigmoid output gate, RESEARCH
//! §5.4). Owner: workstream A.
//!
//! `linear_q8(proj)` → `gdn_prep` (causal conv k=4 + silu over the 8192 qkv
//! channels, l2norm(eps 1e-6)·128^-0.5 on q, l2norm on k, `beta = σ(b)`,
//! `g = −exp(A_log)·softplus(a + dt_bias)`, next conv state) → `gdn_scan`
//! (in-kernel loop over t; v-head j uses qk head j/2; fp32 state) →
//! `gdn_out` (`w · rms(o) · σ(z)` → f16 `[T, 4096]`) → `linear_q8(out_proj)`.
//!
//! Head mapping (checked against transformers `modeling_qwen4_moe.py`,
//! `torch_recurrent_gated_delta_rule`): q/k are `repeat_interleave`d by
//! `num_v_heads / num_k_heads = 2` along the head axis, so qk head h serves
//! v heads 2h and 2h + 1.
//!
//! Basic milestone: sequential scan, one state read + write per call (also
//! at t = 1); no PDL, graphs or SIMT. Chunked-WY prefill is Phase 5.
#![allow(clippy::too_many_arguments)]
// Kernels bind a tile before a scalar `if`/`else` assigns it in both arms.
#![allow(unused_assignments)]

use super::config::{
    GDN_A0, GDN_B0, GDN_CONV, GDN_DK, GDN_DV, GDN_K0, GDN_PROJ_ROWS, GDN_QK_HEADS, GDN_QKV, GDN_V0, GDN_V_HEADS,
    GDN_Z, GDN_Z0, RMS_EPS,
};
use super::dense::linear_q8;
use super::weights::GdnWeights;
use super::{Alloc, D, nbytes};
use anyhow::{Result, anyhow, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::Stream;
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;
use std::sync::Arc;

#[cutile::module]
pub mod qwen4_gdn_kernels {
    use cutile::core::*;

    /// Word `i` of the `StepParams` buffer (`super::super::StepParams`).
    fn sp_get(sp: &Tensor<i32, { [-1] }>, i: i32) -> i32 {
        let v: Tile<i32, { [1] }> = sp.partition(const_shape![1]).load([i]);
        tile_to_scalar(v.reshape(const_shape![]))
    }

    /// Causal depthwise conv (k = 4, lag-major weights) + silu over one
    /// 128-channel head of the qkv channels, l2norm on q / k heads (q also
    /// × 128^-0.5), and the conv-state advance; the extra column CTA
    /// (`c == nqkv`) computes `beta` and `g` for the 32 v-heads.
    ///
    /// `proj` `[>= t, 12352]` f32 (q | k | v | z | b | a), `conv_old` /
    /// `conv_new` `[3, 8192]` (pre-conv x of the 3 previous tokens, oldest
    /// first), `wl` `[4, 8192]`. Column tiles: 128-wide `c < nq` are q
    /// heads, `< nqk` k heads, `< nqkv` v heads; `b_tile` / `a_tile` index
    /// 32-wide tiles of `proj`. Grid: (t, nqkv + 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn gdn_prep(
        qkv: &Tensor<f32, { [-1, -1] }>,
        beta: &Tensor<f32, { [-1, -1] }>,
        g: &Tensor<f32, { [-1, -1] }>,
        conv_new: &Tensor<f32, { [-1, -1] }>,
        proj: &Tensor<f32, { [-1, -1] }>,
        conv_old: &Tensor<f32, { [-1, -1] }>,
        wl: &Tensor<f32, { [-1, -1] }>,
        a_log: &Tensor<f32, { [-1] }>,
        dt_bias: &Tensor<f32, { [-1] }>,
        nq: i32,
        nqk: i32,
        nqkv: i32,
        b_tile: i32,
        a_tile: i32,
        eps: f32,
        q_scale: f32,
        c0: i32,
        step: &Tensor<i32, { [-1] }>,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { qkv.set_token(gtok); beta.set_token(gtok); g.set_token(gtok); conv_new.set_token(gtok); proj.set_token(gtok); conv_old.set_token(gtok); step.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        // Chunk length from `StepParams.t` (word 1).
        let t_len: i32 = sp_get(step, 1i32);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        // `c0` is 0: a runtime offset keeps the launch check from demanding
        // `grid.y <= 8192 / 128` (the last column CTA reads only b / a).
        let c: i32 = pid.1 + c0;
        if c < nqkv {
            let sp = proj.partition(const_shape![1, 128]);
            let stp = conv_old.partition(const_shape![1, 128]);
            let wp = wl.partition(const_shape![1, 128]);
            let x0: Tile<f32, { [1, 128] }> = sp.load([t, c]);
            let mut acc: Tile<f32, { [1, 128] }> = constant(0.0f32, const_shape![1, 128]);
            for lag in 0i32..4i32 {
                let row: i32 = t - lag;
                let mut xr: Tile<f32, { [1, 128] }> = constant(0.0f32, const_shape![1, 128]);
                if row >= 0i32 {
                    xr = sp.load([row, c]);
                } else {
                    xr = stp.load([3i32 + row, c]);
                }
                let wv: Tile<f32, { [1, 128] }> = wp.load([lag, c]);
                acc = acc + wv * xr;
            }
            let one: Tile<f32, { [1, 128] }> = constant(1.0f32, const_shape![1, 128]);
            let zero: Tile<f32, { [1, 128] }> = constant(0.0f32, const_shape![1, 128]);
            let sig: Tile<f32, { [1, 128] }> = true_div(one, one + exp(zero - acc));
            let mut y: Tile<f32, { [1, 128] }> = acc * sig;
            if c < nqk {
                let ss: Tile<f32, { [1] }> = reduce_sum(y * y, 1i32);
                let ss: f32 = tile_to_scalar(ss.reshape(const_shape![]));
                let r_t: Tile<f32, { [] }> = rsqrt(scalar_to_tile(ss + eps), ftz::Disabled);
                let mut inv: f32 = tile_to_scalar(r_t);
                if c < nq {
                    inv = inv * q_scale;
                }
                let invb: Tile<f32, { [1, 128] }> = inv.broadcast(const_shape![1, 128]);
                y = y * invb;
            }
            let mut op = unsafe { qkv.partition_full_mut(const_shape![1, 128]) };
            op.store(y, [t, c]);
            // Conv-state advance `new = cat(old, x[0..t_len])[-3:]`: row t's
            // CTA stores its input if it is among the last three, row 0's
            // CTA carries over the old rows still in the window.
            let mut np = unsafe { conv_new.partition_full_mut(const_shape![1, 128]) };
            if t >= t_len - 3i32 {
                np.store(x0, [t - t_len + 3i32, c]);
            }
            if t == 0i32 {
                for i in 0i32..(3i32 - t_len) {
                    let v: Tile<f32, { [1, 128] }> = stp.load([i + t_len, c]);
                    np.store(v, [i, c]);
                }
            }
        } else {
            let pp = proj.partition(const_shape![1, 32]);
            let b: Tile<f32, { [1, 32] }> = pp.load([t, b_tile]);
            let a: Tile<f32, { [1, 32] }> = pp.load([t, a_tile]);
            let al: Tile<f32, { [32] }> = a_log.partition(const_shape![32]).load([0i32]);
            let dt: Tile<f32, { [32] }> = dt_bias.partition(const_shape![32]).load([0i32]);
            let al: Tile<f32, { [1, 32] }> = al.reshape(const_shape![1, 32]);
            let dt: Tile<f32, { [1, 32] }> = dt.reshape(const_shape![1, 32]);
            let one: Tile<f32, { [1, 32] }> = constant(1.0f32, const_shape![1, 32]);
            let zero: Tile<f32, { [1, 32] }> = constant(0.0f32, const_shape![1, 32]);
            let bt: Tile<f32, { [1, 32] }> = true_div(one, one + exp(zero - b));
            // softplus(x) = max(x, 0) + log(1 + exp(-|x|)).
            let x: Tile<f32, { [1, 32] }> = a + dt;
            let ax: Tile<f32, { [1, 32] }> = absf(x);
            let sp: Tile<f32, { [1, 32] }> = max_tile(x, zero) + log(one + exp(zero - ax));
            let gt: Tile<f32, { [1, 32] }> = zero - exp(al) * sp;
            let mut bp = unsafe { beta.partition_full_mut(const_shape![1, 32]) };
            bp.store(bt, [t, 0i32]);
            let mut gp = unsafe { g.partition_full_mut(const_shape![1, 32]) };
            gp.store(gt, [t, 0i32]);
        }
    }

    /// Gated delta rule, sequential over the chunk. One CTA per (v-head j,
    /// BV-column slice c) keeps `S[j][:, c*BV..]` (`[128, BV]` f32) in
    /// registers for the whole chunk; per token:
    /// `S *= exp(g)`, `delta = beta (v - S^T k)`, `S += k ⊗ delta`,
    /// `o = S^T q`, with q, k of qk head j / 2. Reads `s_old`, writes
    /// `s_new` once at the end. `qkv` `[>= t, 8192]` (normalized q | k | v),
    /// `beta` / `g` `[>= t, 32]`, `o` `[>= t, 4096]`. `k_tile` = first k
    /// head's 128-tile, `v_tile0` = first v BV-tile, `nvc` = 128 / BV.
    /// Grid: (32, 128 / BV).
    #[cutile::entry(print_ir = false)]
    unsafe fn gdn_scan<const BV: i32>(
        o: &Tensor<f32, { [-1, -1] }>,
        s_new: &Tensor<f32, { [-1, -1, -1] }>,
        s_old: &Tensor<f32, { [-1, -1, -1] }>,
        qkv: &Tensor<f32, { [-1, -1] }>,
        beta: &Tensor<f32, { [-1, -1] }>,
        g: &Tensor<f32, { [-1, -1] }>,
        k_tile: i32,
        v_tile0: i32,
        nvc: i32,
        step: &Tensor<i32, { [-1] }>,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { o.set_token(gtok); s_new.set_token(gtok); s_old.set_token(gtok); qkv.set_token(gtok); beta.set_token(gtok); g.set_token(gtok); step.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let t_len: i32 = sp_get(step, 1i32);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let j: i32 = pid.0;
        let c: i32 = pid.1;
        let hk: i32 = j / 2i32;
        let s3: Tile<f32, { [1, 128, BV] }> = s_old.partition(const_shape![1, 128, BV]).load([j, 0i32, c]);
        let mut s: Tile<f32, { [128, BV] }> = s3.reshape(const_shape![128, BV]);
        let qp = qkv.partition(const_shape![1, 128]);
        let vp = qkv.partition(const_shape![1, BV]);
        let bp = beta.partition(const_shape![1, 1]);
        let gp = g.partition(const_shape![1, 1]);
        let vcol: i32 = v_tile0 + j * nvc + c;
        let ocol: i32 = j * nvc + c;
        let mut op = unsafe { o.partition_full_mut(const_shape![1, BV]) };
        for t in 0i32..t_len {
            let q1: Tile<f32, { [1, 128] }> = qp.load([t, hk]);
            let k1: Tile<f32, { [1, 128] }> = qp.load([t, k_tile + hk]);
            let v1: Tile<f32, { [1, BV] }> = vp.load([t, vcol]);
            let b1: Tile<f32, { [1, 1] }> = bp.load([t, j]);
            let g1: Tile<f32, { [1, 1] }> = gp.load([t, j]);
            let bs: f32 = tile_to_scalar(b1.reshape(const_shape![]));
            let gs: f32 = tile_to_scalar(g1.reshape(const_shape![]));
            let d_t: Tile<f32, { [] }> = exp(scalar_to_tile(gs));
            let decay: f32 = tile_to_scalar(d_t);
            let kc: Tile<f32, { [128, 1] }> = k1.reshape(const_shape![128, 1]);
            let kb: Tile<f32, { [128, BV] }> = kc.broadcast(const_shape![128, BV]);
            let qc: Tile<f32, { [128, 1] }> = q1.reshape(const_shape![128, 1]);
            let qb: Tile<f32, { [128, BV] }> = qc.broadcast(const_shape![128, BV]);
            let db: Tile<f32, { [128, BV] }> = decay.broadcast(const_shape![128, BV]);
            s = s * db;
            let kv: Tile<f32, { [BV] }> = reduce_sum(s * kb, 0i32);
            let kv: Tile<f32, { [1, BV] }> = kv.reshape(const_shape![1, BV]);
            let bb: Tile<f32, { [1, BV] }> = bs.broadcast(const_shape![1, BV]);
            let delta: Tile<f32, { [1, BV] }> = (v1 - kv) * bb;
            let deltab: Tile<f32, { [128, BV] }> = delta.broadcast(const_shape![128, BV]);
            s = s + kb * deltab;
            let ov: Tile<f32, { [BV] }> = reduce_sum(s * qb, 0i32);
            let ov: Tile<f32, { [1, BV] }> = ov.reshape(const_shape![1, BV]);
            op.store(ov, [t, ocol]);
        }
        let s3o: Tile<f32, { [1, 128, BV] }> = s.reshape(const_shape![1, 128, BV]);
        let mut sp = unsafe { s_new.partition_full_mut(const_shape![1, 128, BV]) };
        sp.store(s3o, [j, 0i32, c]);
    }

    /// `RMSNormGated` with a sigmoid gate, per 128-wide v-head:
    /// `w · o · rsqrt(mean(o²) + eps) · σ(z)` → f16. `z` is `proj`'s
    /// 128-tile `z_tile0 + h`. Grid: (t, 32).
    #[cutile::entry(print_ir = false)]
    unsafe fn gdn_out(
        o16: &Tensor<f16, { [-1, -1] }>,
        o: &Tensor<f32, { [-1, -1] }>,
        proj: &Tensor<f32, { [-1, -1] }>,
        w: &Tensor<f32, { [-1] }>,
        z_tile0: i32,
        eps: f32,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { o16.set_token(gtok); o.set_token(gtok); proj.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let h: i32 = pid.1;
        let x: Tile<f32, { [1, 128] }> = o.partition(const_shape![1, 128]).load([t, h]);
        let z: Tile<f32, { [1, 128] }> = proj.partition(const_shape![1, 128]).load([t, z_tile0 + h]);
        let wv: Tile<f32, { [128] }> = w.partition(const_shape![128]).load([0i32]);
        let wv: Tile<f32, { [1, 128] }> = wv.reshape(const_shape![1, 128]);
        let ss: Tile<f32, { [1] }> = reduce_sum(x * x, 1i32);
        let ss: f32 = tile_to_scalar(ss.reshape(const_shape![]));
        let r_t: Tile<f32, { [] }> = rsqrt(scalar_to_tile(ss * 0.0078125f32 + eps), ftz::Disabled);
        let inv: f32 = tile_to_scalar(r_t);
        let one: Tile<f32, { [1, 128] }> = constant(1.0f32, const_shape![1, 128]);
        let zero: Tile<f32, { [1, 128] }> = constant(0.0f32, const_shape![1, 128]);
        let sig: Tile<f32, { [1, 128] }> = true_div(one, one + exp(zero - z));
        let invb: Tile<f32, { [1, 128] }> = inv.broadcast(const_shape![1, 128]);
        let y: Tile<f32, { [1, 128] }> = wv * (x * invb) * sig;
        let y16: Tile<f16, { [1, 128] }> = convert_tile(y);
        let mut op = unsafe { o16.partition_full_mut(const_shape![1, 128]) };
        op.store(y16, [t, h]);
    }
}

pub use qwen4_gdn_kernels::{gdn_out, gdn_prep, gdn_scan};

/// Chunked-WY prefill scan (`gdn_wy.rs`).
#[path = "gdn_wy.rs"]
pub mod wy;

/// Slot / position rings for speculative verify (`gdn_ring.rs`).
#[path = "gdn_ring.rs"]
pub mod ring;

/// v columns per `gdn_scan` CTA (grid 32 × 128 / `SCAN_BV`).
pub const SCAN_BV: usize = 32;

/// One GDN layer's recurrent state, ping-ponged (read `cur`, write
/// `cur ^ 1`, flip on success). Zero at sequence start.
pub struct GdnState {
    /// `[GDN_V_HEADS, GDN_DK, GDN_DV]` f32 (`S[h][k][v]`).
    pub s: [D<f32>; 2],
    /// Conv history, oldest first: `[GDN_CONV - 1, GDN_QKV]` f32 = pre-conv
    /// qkv of `x[t-3..t-1]`.
    pub conv: [D<f32>; 2],
    pub cur: usize,
}

impl GdnState {
    pub fn new(stream: &Arc<Stream>) -> Result<Self> {
        let mut a = Alloc::new(stream);
        Ok(Self {
            s: a.pair(&[GDN_V_HEADS, GDN_DK, GDN_DV])?,
            conv: a.pair(&[GDN_CONV - 1, GDN_QKV])?,
            cur: 0,
        })
    }

    pub fn bytes() -> usize {
        2 * nbytes::<f32>(GDN_V_HEADS * GDN_DK * GDN_DV + (GDN_CONV - 1) * GDN_QKV)
    }

    pub fn reset(&mut self, stream: &Arc<Stream>) -> Result<()> {
        self.cur = 0;
        self.s.iter().chain(&self.conv).try_for_each(|b| super::zero(stream, b))
    }
}

/// Per-call scratch shared by the 30 GDN layers. Fields are A's to change;
/// keep `new` / `bytes`.
pub struct GdnScratch {
    /// Fused projection out `[t_max, GDN_PROJ_ROWS]` f32.
    pub proj: D<f32>,
    /// Post-conv q | k | v `[t_max, GDN_QKV]` f32 (q, k normalized).
    pub qkv: D<f32>,
    /// `beta`, `g` `[t_max, GDN_V_HEADS]` f32.
    pub beta: D<f32>,
    pub g: D<f32>,
    /// Scan output `[t_max, GDN_Z]` f32, gated-normed into `o16`.
    pub o: D<f32>,
    pub o16: D<f16>,
    /// Chunked-WY scratch (`wy`).
    pub wy: wy::WyScratch,
}

impl GdnScratch {
    pub fn new(stream: &Arc<Stream>, t_max: usize, max_seq: usize) -> Result<Self> {
        let mut a = Alloc::new(stream);
        let s = Self {
            proj: a.zeros(&[t_max, GDN_PROJ_ROWS])?,
            qkv: a.zeros(&[t_max, GDN_QKV])?,
            beta: a.zeros(&[t_max, GDN_V_HEADS])?,
            g: a.zeros(&[t_max, GDN_V_HEADS])?,
            o: a.zeros(&[t_max, GDN_Z])?,
            o16: a.zeros(&[t_max, GDN_Z])?,
            wy: wy::WyScratch::new(&mut a, t_max)?,
        };
        debug_assert_eq!(a.bytes, Self::bytes(t_max, max_seq));
        Ok(s)
    }

    pub fn bytes(t_max: usize, _max_seq: usize) -> usize {
        nbytes::<f32>(t_max * (GDN_PROJ_ROWS + GDN_QKV + 2 * GDN_V_HEADS + GDN_Z))
            + nbytes::<f16>(t_max * GDN_Z)
            + wy::WyScratch::bytes(t_max)
    }
}

/// The small (non-projection) GDN weights, borrowed from `GdnWeights` or
/// set up directly by tests.
#[derive(Clone, Copy)]
pub struct GdnCoreWeights<'a> {
    /// Lag-major conv `[GDN_CONV, GDN_QKV]` f32.
    pub conv: &'a Tensor<f32>,
    pub a_log: &'a Tensor<f32>,
    pub dt_bias: &'a Tensor<f32>,
    /// Gated-norm weight `[GDN_DV]`, plain.
    pub norm: &'a Tensor<f32>,
}

impl<'a> From<&'a GdnWeights> for GdnCoreWeights<'a> {
    fn from(w: &'a GdnWeights) -> Self {
        Self { conv: &w.conv, a_log: &w.a_log, dt_bias: &w.dt_bias, norm: &w.norm }
    }
}

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("kernel `{name}` failed: {e:?}")
}

/// `y = GDN(m)` for rows `< t`: `m` `[>= t, HIDDEN]` f16, `y` `[>= t,
/// HIDDEN]` f32. Advances `st` by `t` tokens. `sp` is the `StepParams`
/// buffer (`super::StepBuf`), holding `t` in word `SP_T`.
pub fn gdn_block(
    ctx: &ExecutionContext,
    w: &GdnWeights,
    m: &Tensor<f16>,
    sp: &Tensor<i32>,
    t: usize,
    st: &mut GdnState,
    sc: &GdnScratch,
    y: &Tensor<f32>,
) -> Result<()> {
    if t == 0 {
        return Ok(());
    }
    linear_q8(ctx, &w.proj, m, t, &sc.proj)?;
    gdn_core(ctx, w.into(), &sc.proj, sp, t, st, sc)?;
    linear_q8(ctx, &w.out_proj, &sc.o16, t, y)
}

/// The GDN core between the two projections: `proj` `[>= t,
/// GDN_PROJ_ROWS]` f32 (q | k | v | z | b | a, pre-conv) → `sc.o16` rows
/// `< t` (the gated-normed scan output, `out_proj`'s input). Advances `st`
/// by `t` tokens (flips `cur`). Also leaves `sc.qkv`, `sc.beta`, `sc.g` and
/// `sc.o` for rows `< t`. The kernels read the chunk length from `sp`
/// (`StepParams.t`, which must equal `t`); `t` sizes the grids.
pub fn gdn_core(
    ctx: &ExecutionContext,
    w: GdnCoreWeights<'_>,
    proj: &Tensor<f32>,
    sp: &Tensor<i32>,
    t: usize,
    st: &mut GdnState,
    sc: &GdnScratch,
) -> Result<()> {
    gdn_core_mode(ctx, w, proj, sp, t, st, sc, ScanMode::Auto)
}

/// Which recurrence `gdn_core_mode` runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScanMode {
    /// WY for `t >= wy::wy_min_t()` (env, default 128) when it fits, else scan.
    Auto,
    /// Sequential `gdn_scan` (the reference).
    Scan,
    /// Chunked WY (falls back to the scan if `t` doesn't fit 64-row chunks).
    Wy,
}

/// `gdn_core` with an explicit scan choice.
pub fn gdn_core_mode(
    ctx: &ExecutionContext,
    w: GdnCoreWeights<'_>,
    proj: &Tensor<f32>,
    sp: &Tensor<i32>,
    t: usize,
    st: &mut GdnState,
    sc: &GdnScratch,
    mode: ScanMode,
) -> Result<()> {
    if t == 0 {
        return Ok(());
    }
    let t_max = sc.qkv.shape()[0] as usize;
    ensure!(t <= t_max && t <= proj.shape()[0] as usize, "gdn: chunk of {t} rows > scratch {t_max}");
    let (cur, nxt) = (st.cur, st.cur ^ 1);
    let nqkv = GDN_QKV / GDN_DK;
    // Token-blocked prep / out (`wy::tb_ok`) from 16 rows; decode-sized
    // chunks keep the one-row kernels (2.3 + 1.3 µs vs 5.0 + 2.5 µs at t = 1).
    // Their l2 / gated norms sum in another order than the one-row kernels'
    // (q / k a few f32 ulp apart; `g1_chunk_split`).
    let tb = wy::tb_ok(sc, t) && t >= wy::TB;
    if tb {
        wy::prep_tb(ctx, w, proj, sp, t, &st.conv[cur], &st.conv[nxt], sc)?;
    } else {
    unsafe {
        q4pdl!(gdn_prep(
            &*sc.qkv,
            &*sc.beta,
            &*sc.g,
            &*st.conv[nxt],
            proj,
            &*st.conv[cur],
            w.conv,
            w.a_log,
            w.dt_bias,
            (GDN_K0 / GDN_DK) as i32,
            (GDN_V0 / GDN_DK) as i32,
            nqkv as i32,
            (GDN_B0 / GDN_V_HEADS) as i32,
            (GDN_A0 / GDN_V_HEADS) as i32,
            1e-6f32,
            1.0 / (GDN_DK as f32).sqrt(),
            0,
            sp,
        )
        .grid((t as u32, nqkv as u32 + 1, 1)))
        .execute(ctx)
    }
    .map_err(kerr("gdn_prep"))?;
    }
    let use_wy = match mode {
        ScanMode::Auto => t >= wy::wy_min_t(),
        ScanMode::Scan => false,
        ScanMode::Wy => true,
    } && wy::wy_fits(sc, t);
    if use_wy {
        wy::gdn_wy_scan(ctx, sc, &st.s[cur], &st.s[nxt], t)?;
    } else {
        scan(ctx, sc, sp, &st.s[cur], &st.s[nxt])?;
    }
    if tb {
        wy::out_tb(ctx, w, proj, sp, t, sc)?;
    } else {
    unsafe {
        q4pdl!(gdn_out(&*sc.o16, &*sc.o, proj, w.norm, (GDN_Z0 / GDN_DV) as i32, RMS_EPS)
            .grid((t as u32, GDN_V_HEADS as u32, 1)))
            .execute(ctx)
    }
    .map_err(kerr("gdn_out"))?;
    }
    st.cur = nxt;
    Ok(())
}

/// The sequential `gdn_scan` launch.
fn scan(ctx: &ExecutionContext, sc: &GdnScratch, sp: &Tensor<i32>, s_old: &Tensor<f32>, s_new: &Tensor<f32>) -> Result<()> {
    let nvc = GDN_DV / SCAN_BV;
    unsafe {
        q4pdl!(gdn_scan(
            &*sc.o,
            s_new,
            s_old,
            &*sc.qkv,
            &*sc.beta,
            &*sc.g,
            GDN_QK_HEADS as i32,
            (GDN_V0 / SCAN_BV) as i32,
            nvc as i32,
            sp,
        )
        .generics(vec![SCAN_BV.to_string()])
        .grid((GDN_V_HEADS as u32, nvc as u32, 1)))
        .execute(ctx)
    }
    .map_err(kerr("gdn_scan"))?;
    Ok(())
}
