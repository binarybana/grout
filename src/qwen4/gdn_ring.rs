//! GDN state rings for speculative decoding (PLAN_NEXT §S.3.3-4). Owner:
//! workstream A.
//!
//! A verify step runs `t <= k + 1` rows; only the first `a` (accepted) count.
//! Instead of re-running the accepted rows, the multi-row scan writes the
//! state after **every** row into a slot ring, and the conv input rows go to
//! a position-indexed ring, so a rollback only moves the position:
//!
//! - State slots `[slots, 32, 128, 128]` f32: the state after positions
//!   `< p` (i.e. after `p` tokens) lives in slot `p % slots`. A step at
//!   `pos0` reads slot `pos0 % slots` and row `i` writes slot
//!   `(pos0 + i + 1) % slots`; needs `t < slots` (`slots = k + 2`).
//! - Conv input ring `[CONV_RING, 8192]` f32: the pre-conv qkv of position
//!   `p` lives in row `p % CONV_RING`; a step reads positions `pos0 − 3 ..
//!   pos0 − 1` and writes `pos0 .. pos0 + t − 1` (rejected rows included:
//!   they are overwritten before anything reads them). Needs `t + 3 <=
//!   CONV_RING`.
//!
//! Both are indexed by `StepParams.pos0` (word 0) alone: the device commit
//! of an `a`-row accept is `pos0 += a` (and `count`), with no GDN-specific
//! words (`gdn_slot` / `conv_len` stay unused). Plain decode steps through
//! the same path are `t = 1`, `a = 1`, and need no parity.
//!
//! Prefill keeps `GdnState` (ping-pong `cur`); `ring_load` / `ring_store`
//! convert at the switch points (host-known `pos0`, stream-ordered copies).
//! The arithmetic matches `gdn_prep` / `gdn_scan` / `gdn_out` row for row,
//! so accepted rows are bit-identical to a plain `t = a` chunk.
#![allow(clippy::too_many_arguments)]

use super::super::config::{
    GDN_A0, GDN_B0, GDN_CONV, GDN_DK, GDN_DV, GDN_K0, GDN_QK_HEADS, GDN_QKV, GDN_V_HEADS, GDN_V0, GDN_Z0, RMS_EPS,
};
use super::super::dense::linear_q8;
use super::super::weights::GdnWeights;
use super::super::{Alloc, D, dptr, nbytes};
use super::{GdnCoreWeights, GdnScratch, GdnState, gdn_out, kerr};
use anyhow::{Result, anyhow, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Stream, memcpy_dtod_async};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;
use std::sync::Arc;

/// Most rows per ring step (verify rows; n-gram rounds use 16).
pub const RING_T_MAX: usize = 16;
/// Conv input ring rows: 3 history + `RING_T_MAX` step rows.
pub const CONV_RING: usize = GDN_CONV - 1 + RING_T_MAX;
/// State columns per `gdn_scan_ring` CTA (as `gdn_scan`).
const RING_BV: usize = 32;

#[cutile::module]
pub mod qwen4_gdn_ring_kernels {
    use cutile::core::*;

    /// Word `i` of the `StepParams` buffer (`super::super::super::StepParams`).
    fn sp_get(sp: &Tensor<i32, { [-1] }>, i: i32) -> i32 {
        let v: Tile<i32, { [1] }> = sp.partition(const_shape![1]).load([i]);
        tile_to_scalar(v.reshape(const_shape![]))
    }

    /// `gdn_prep` with the conv history in the position-indexed ring `hist`
    /// `[cr, 8192]` (position `p` in row `p % cr`): lags before the step
    /// read positions `pos0 − 3 .. pos0 − 1`, and row `t`'s CTA stores its
    /// pre-conv input at position `pos0 + t`. `pos0` / `t` from `step`
    /// (words 0 / 1). Grid: (t, nqkv + 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn gdn_prep_ring(
        qkv: &Tensor<f32, { [-1, -1] }>,
        beta: &Tensor<f32, { [-1, -1] }>,
        g: &Tensor<f32, { [-1, -1] }>,
        hist: &Tensor<f32, { [-1, -1] }>,
        proj: &Tensor<f32, { [-1, -1] }>,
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
        cr: i32,
        step: &Tensor<i32, { [-1] }>,
    ) {
        let pos0: i32 = sp_get(step, 0i32);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let c: i32 = pid.1 + c0;
        if c < nqkv {
            let sp = proj.partition(const_shape![1, 128]);
            let hp = hist.partition(const_shape![1, 128]);
            let wp = wl.partition(const_shape![1, 128]);
            let x0: Tile<f32, { [1, 128] }> = sp.load([t, c]);
            let mut acc: Tile<f32, { [1, 128] }> = constant(0.0f32, const_shape![1, 128]);
            for lag in 0i32..4i32 {
                let row: i32 = t - lag;
                let mut xr: Tile<f32, { [1, 128] }> = constant(0.0f32, const_shape![1, 128]);
                if row >= 0i32 {
                    xr = sp.load([row, c]);
                } else {
                    let p: i32 = pos0 + row;
                    let r: i32 = ((p % cr) + cr) % cr;
                    xr = hp.load([r, c]);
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
            let mut hm = unsafe { hist.partition_full_mut(const_shape![1, 128]) };
            hm.store(x0, [(pos0 + t) % cr, c]);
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

    /// `gdn_scan` over the slot ring `ring` `[slots * 32, 128, 128]` (slot
    /// `s` = rows `s * 32 ..`): reads slot `pos0 % slots`, and stores the
    /// state after row `i` into slot `(pos0 + i + 1) % slots`.
    /// Grid: (32, 128 / BV).
    #[cutile::entry(print_ir = false)]
    unsafe fn gdn_scan_ring<const BV: i32>(
        o: &Tensor<f32, { [-1, -1] }>,
        ring: &Tensor<f32, { [-1, -1, -1] }>,
        qkv: &Tensor<f32, { [-1, -1] }>,
        beta: &Tensor<f32, { [-1, -1] }>,
        g: &Tensor<f32, { [-1, -1] }>,
        k_tile: i32,
        v_tile0: i32,
        nvc: i32,
        slots: i32,
        step: &Tensor<i32, { [-1] }>,
    ) {
        let pos0: i32 = sp_get(step, 0i32);
        let t_len: i32 = sp_get(step, 1i32);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let j: i32 = pid.0;
        let c: i32 = pid.1;
        let hk: i32 = j / 2i32;
        let nh: i32 = 32i32;
        let s0: i32 = pos0 % slots;
        let s3: Tile<f32, { [1, 128, BV] }> = ring.partition(const_shape![1, 128, BV]).load([s0 * nh + j, 0i32, c]);
        let mut s: Tile<f32, { [128, BV] }> = s3.reshape(const_shape![128, BV]);
        let qp = qkv.partition(const_shape![1, 128]);
        let vp = qkv.partition(const_shape![1, BV]);
        let bp = beta.partition(const_shape![1, 1]);
        let gp = g.partition(const_shape![1, 1]);
        let vcol: i32 = v_tile0 + j * nvc + c;
        let ocol: i32 = j * nvc + c;
        let mut op = unsafe { o.partition_full_mut(const_shape![1, BV]) };
        let mut rp = unsafe { ring.partition_full_mut(const_shape![1, 128, BV]) };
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
            let sl: i32 = (pos0 + t + 1i32) % slots;
            rp.store(s.reshape(const_shape![1, 128, BV]), [sl * nh + j, 0i32, c]);
        }
    }
}

pub use qwen4_gdn_ring_kernels::{gdn_prep_ring, gdn_scan_ring};

/// One layer's GDN rings (see the module doc).
pub struct GdnRing {
    /// State slots `[slots * 32, 128, 128]` f32.
    pub s: D<f32>,
    /// Conv input ring `[CONV_RING, GDN_QKV]` f32.
    pub conv: D<f32>,
    pub slots: usize,
}

impl GdnRing {
    /// Rings for steps of up to `max_rows` rows (`k + 1` for k drafts).
    pub fn new(stream: &Arc<Stream>, max_rows: usize) -> Result<Self> {
        ensure!((1..=RING_T_MAX).contains(&max_rows), "gdn ring: {max_rows} rows (max {RING_T_MAX})");
        let slots = max_rows + 1;
        let mut a = Alloc::new(stream);
        Ok(Self { s: a.zeros(&[slots * GDN_V_HEADS, GDN_DK, GDN_DV])?, conv: a.zeros(&[CONV_RING, GDN_QKV])?, slots })
    }

    pub fn bytes(max_rows: usize) -> usize {
        nbytes::<f32>((max_rows + 1) * GDN_V_HEADS * GDN_DK * GDN_DV + CONV_RING * GDN_QKV)
    }

    /// Most rows one step may run.
    pub fn max_rows(&self) -> usize {
        self.slots - 1
    }

    /// Empty sequence at `pos0 = 0`.
    pub fn reset(&self, stream: &Arc<Stream>) -> Result<()> {
        super::super::zero(stream, &self.s)?;
        super::super::zero(stream, &self.conv)
    }
}

const STATE_BYTES: usize = GDN_V_HEADS * GDN_DK * GDN_DV * 4;
const ROW_BYTES: usize = GDN_QKV * 4;

fn copy(stream: &Arc<Stream>, dst: u64, src: u64, bytes: usize) -> Result<()> {
    // SAFETY: callers pass in-bounds ranges of live allocations that outlive
    // the stream's use of them.
    unsafe { memcpy_dtod_async::<u8>(dst, src, bytes, stream) }.map_err(|e| anyhow!("gdn ring copy: {e:?}"))
}

/// `st` (after `pos0` tokens) into `ring`: state into slot `pos0 % slots`,
/// the 3 conv history rows into positions `pos0 − 3 .. pos0 − 1`.
pub fn ring_load(stream: &Arc<Stream>, st: &GdnState, ring: &GdnRing, pos0: usize) -> Result<()> {
    let slot = pos0 % ring.slots;
    copy(stream, dptr(&ring.s) + (slot * STATE_BYTES) as u64, dptr(&st.s[st.cur]), STATE_BYTES)?;
    for i in 0..GDN_CONV - 1 {
        let r = (pos0 + CONV_RING * 4 + i - (GDN_CONV - 1)) % CONV_RING;
        copy(
            stream,
            dptr(&ring.conv) + (r * ROW_BYTES) as u64,
            dptr(&st.conv[st.cur]) + (i * ROW_BYTES) as u64,
            ROW_BYTES,
        )?;
    }
    Ok(())
}

/// `ring` (after `pos0` tokens) back into `st` (`st.cur` keeps its value).
pub fn ring_store(stream: &Arc<Stream>, ring: &GdnRing, st: &GdnState, pos0: usize) -> Result<()> {
    let slot = pos0 % ring.slots;
    copy(stream, dptr(&st.s[st.cur]), dptr(&ring.s) + (slot * STATE_BYTES) as u64, STATE_BYTES)?;
    for i in 0..GDN_CONV - 1 {
        let r = (pos0 + CONV_RING * 4 + i - (GDN_CONV - 1)) % CONV_RING;
        copy(
            stream,
            dptr(&st.conv[st.cur]) + (i * ROW_BYTES) as u64,
            dptr(&ring.conv) + (r * ROW_BYTES) as u64,
            ROW_BYTES,
        )?;
    }
    Ok(())
}

/// `gdn_core` on the rings: `proj` rows `< t` at positions `pos0 ..` (both
/// from `sp`, which must hold this `t`; host `t` sizes the grids) →
/// `sc.o16`; writes the state after every row and the conv inputs. Does
/// not move anything: the caller's commit advances `pos0` by the accepted
/// rows.
pub fn gdn_core_ring(
    ctx: &ExecutionContext,
    w: GdnCoreWeights<'_>,
    proj: &Tensor<f32>,
    sp: &Tensor<i32>,
    t: usize,
    ring: &GdnRing,
    sc: &GdnScratch,
) -> Result<()> {
    if t == 0 {
        return Ok(());
    }
    ensure!(t <= ring.max_rows(), "gdn ring: step of {t} rows > {}", ring.max_rows());
    ensure!(t <= sc.qkv.shape()[0] as usize && t <= proj.shape()[0] as usize, "gdn ring: {t} rows > scratch");
    let nqkv = GDN_QKV / GDN_DK;
    unsafe {
        gdn_prep_ring(
            &*sc.qkv,
            &*sc.beta,
            &*sc.g,
            &*ring.conv,
            proj,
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
            CONV_RING as i32,
            sp,
        )
        .grid((t as u32, nqkv as u32 + 1, 1))
        .execute(ctx)
    }
    .map_err(kerr("gdn_prep_ring"))?;
    let nvc = GDN_DV / RING_BV;
    unsafe {
        gdn_scan_ring(
            &*sc.o,
            &*ring.s,
            &*sc.qkv,
            &*sc.beta,
            &*sc.g,
            GDN_QK_HEADS as i32,
            (GDN_V0 / RING_BV) as i32,
            nvc as i32,
            ring.slots as i32,
            sp,
        )
        .generics(vec![RING_BV.to_string()])
        .grid((GDN_V_HEADS as u32, nvc as u32, 1))
        .execute(ctx)
    }
    .map_err(kerr("gdn_scan_ring"))?;
    unsafe {
        gdn_out(&*sc.o16, &*sc.o, proj, w.norm, (GDN_Z0 / GDN_DV) as i32, RMS_EPS)
            .grid((t as u32, GDN_V_HEADS as u32, 1))
            .execute(ctx)
    }
    .map_err(kerr("gdn_out"))?;
    Ok(())
}

/// `gdn_block` on the rings (`gdn_core_ring` between the projections).
pub fn gdn_block_ring(
    ctx: &ExecutionContext,
    w: &GdnWeights,
    m: &Tensor<f16>,
    sp: &Tensor<i32>,
    t: usize,
    ring: &GdnRing,
    sc: &GdnScratch,
    y: &Tensor<f32>,
) -> Result<()> {
    if t == 0 {
        return Ok(());
    }
    linear_q8(ctx, &w.proj, m, t, &sc.proj)?;
    gdn_core_ring(ctx, w.into(), &sc.proj, sp, t, ring, sc)?;
    linear_q8(ctx, &w.out_proj, &sc.o16, t, y)
}
