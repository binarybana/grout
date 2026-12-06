//! PLE block at layer 1 (`Qwen4MoeTextPLELayer`, RESEARCH §5.6), applied to
//! the residual before layer 1's attention mixer. Owner: workstream D.
//!
//! Reference (transformers `modeling_qwen4_moe.py`):
//! ```text
//! emb   = table[rows]                        [T, 2048]  (RadixArk: fp8 e4m3 × f32 weight_scale)
//! key   = norm_key(key_proj(emb))            [T, 4, 2048]  grouped RMSNorm per 2048
//! val   = value_proj(emb)                    [T, 2048]
//! qry   = norm_query(X)                      [T, 4, 2048]
//! s     = sum(key * qry, -1) / sqrt(2048)    [T, 4]
//! s     = sign(s) * sqrt(max(|s|, 1e-6))     (sign(0) = 0)
//! gv    = sigmoid(s) * val                   [T, 4, 2048] → 8192
//! gvn   = norm_conv(gv)                      grouped
//! out   = gv + silu(conv1d(gvn))             depthwise, k = 4, dilation 3: taps t-9, t-6, t-3, t
//! X    += out
//! ```
//! Dequantization keeps the raw e4m3 values (exact in f16) and applies the
//! table scale to the f32 projection outputs instead (projections are
//! linear): `key_proj(fp8 · scale) = scale · key_proj(fp8)`.
//!
//! Kernels: `ple_dequant` (fp8 → f16), the two f16 projections
//! (`dense::linear_f16`), `ple_gate` (per (token, stream): norms, gate score,
//! `gvn` rows and σ(s)), `ple_conv` (conv over `gvn` with the 9-row history,
//! `x_out = x_in + gv + silu(conv)`, next history).

// `ple_conv` binds a tile before the `if`/`else` that assigns it (the DSL
// needs the binding first), which rustc reports as a dead assignment.
#![allow(unused_assignments)]

use super::config::{HC, HIDDEN, PLE_CONV, PLE_DIL, PLE_DIM, RESID, RMS_EPS};
use super::weights::PleWeights;
use super::{Alloc, D, dense, dptr, nbytes};
use anyhow::{Result, anyhow, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Stream, f8e4m3fn};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;
use std::sync::Arc;

#[cutile::module]
pub mod qwen4_ple_kernels {
    use cutile::core::*;

    /// Word `i` of the `StepParams` buffer (`super::super::StepParams`).
    fn sp_get(sp: &Tensor<i32, { [-1] }>, i: i32) -> i32 {
        let v: Tile<i32, { [1] }> = sp.partition(const_shape![1]).load([i]);
        tile_to_scalar(v.reshape(const_shape![]))
    }

    /// `1 / (1 + exp(-x))`.
    fn sigmoid<const N: i32>(x: Tile<f32, { [1, N] }>) -> Tile<f32, { [1, N] }> {
        let one: Tile<f32, { [1, N] }> = constant(1.0f32, const_shape![1, N]);
        let zero: Tile<f32, { [1, N] }> = constant(0.0f32, const_shape![1, N]);
        true_div(one, one + exp(zero - x))
    }

    /// `rsqrt(ss / 2048 + eps)` for a 2048-wide group's sum of squares.
    fn inv_rms2048(ss: Tile<f32, { [1] }>, eps: f32) -> f32 {
        let ss_s: f32 = tile_to_scalar(ss.reshape(const_shape![]));
        let ms: f32 = ss_s * 0.00048828125f32 + eps;
        let r: Tile<f32, { [] }> = rsqrt(scalar_to_tile(ms), ftz::Disabled);
        tile_to_scalar(r)
    }

    /// Raw e4m3 table bytes to f16 (exact). Grid: (T,).
    #[cutile::entry(print_ir = false)]
    unsafe fn ple_dequant(out: &Tensor<f16, { [-1, -1] }>, src: &Tensor<f8e4m3fn, { [-1, -1] }>) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(gtok); src.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let v8: Tile<f8e4m3fn, { [1, 2048] }> = src.partition(const_shape![1, 2048]).load([t, 0i32]);
        let v: Tile<f32, { [1, 2048] }> = convert_tile(v8);
        let v16: Tile<f16, { [1, 2048] }> = convert_tile(v);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, 2048]) };
        op.store(v16, [t, 0i32]);
    }

    /// Per (token t, stream s): from the raw projections (`key` `[T, 8192]`,
    /// `val` `[T, 2048]`, both still to be multiplied by `scale`) and the
    /// residual `x` `[T, 8192]`:
    /// `k = scale·key`, `v = scale·val`, `sc = Σ norm_key(k)·norm_query(x) /
    /// √2048`, `sg = σ(sign(sc)·√max(|sc|, 1e-6))`, `gv = sg·v`,
    /// `gvn[t, s] = norm_conv(gv)`, `gate[t, s] = sg`. Walks the 2048 columns
    /// in `nch` CH-wide chunks. Grid: (T, HC).
    #[cutile::entry(print_ir = false)]
    unsafe fn ple_gate<const CH: i32>(
        gvn: &Tensor<f32, { [-1, -1] }>,
        gate: &Tensor<f32, { [-1, -1] }>,
        key: &Tensor<f32, { [-1, -1] }>,
        val: &Tensor<f32, { [-1, -1] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        nk: &Tensor<f32, { [-1] }>,
        nq: &Tensor<f32, { [-1] }>,
        ncv: &Tensor<f32, { [-1] }>,
        scale: f32,
        eps: f32,
        nch: i32,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { gvn.set_token(gtok); gate.set_token(gtok); key.set_token(gtok); val.set_token(gtok); x.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let s: i32 = pid.1;
        let c0: i32 = s * nch;
        let kp = key.partition(const_shape![1, CH]);
        let xp = x.partition(const_shape![1, CH]);
        let vp = val.partition(const_shape![1, CH]);
        let nkp = nk.partition(const_shape![CH]);
        let nqp = nq.partition(const_shape![CH]);
        let ncp = ncv.partition(const_shape![CH]);
        let scb: Tile<f32, { [1, CH] }> = scale.broadcast(const_shape![1, CH]);
        let mut ssk: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
        let mut ssx: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
        let mut ssv: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
        let mut dot: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
        for c in 0i32..nch {
            let kr: Tile<f32, { [1, CH] }> = kp.load([t, c0 + c]);
            let k: Tile<f32, { [1, CH] }> = kr * scb;
            let xv: Tile<f32, { [1, CH] }> = xp.load([t, c0 + c]);
            let vr: Tile<f32, { [1, CH] }> = vp.load([t, c]);
            let v: Tile<f32, { [1, CH] }> = vr * scb;
            let wk: Tile<f32, { [CH] }> = nkp.load([c0 + c]);
            let wk: Tile<f32, { [1, CH] }> = wk.reshape(const_shape![1, CH]);
            let wq: Tile<f32, { [CH] }> = nqp.load([c0 + c]);
            let wq: Tile<f32, { [1, CH] }> = wq.reshape(const_shape![1, CH]);
            let a: Tile<f32, { [1] }> = reduce_sum(k * k, 1i32);
            let b: Tile<f32, { [1] }> = reduce_sum(xv * xv, 1i32);
            let e: Tile<f32, { [1] }> = reduce_sum(v * v, 1i32);
            let d: Tile<f32, { [1] }> = reduce_sum((k * wk) * (xv * wq), 1i32);
            ssk = ssk + a;
            ssx = ssx + b;
            ssv = ssv + e;
            dot = dot + d;
        }
        let ik: f32 = inv_rms2048(ssk, eps);
        let ix: f32 = inv_rms2048(ssx, eps);
        let dot_s: f32 = tile_to_scalar(dot.reshape(const_shape![]));
        // 1 / sqrt(2048)
        let sc: f32 = dot_s * ik * ix * 0.022097086912079608f32;
        // sign(sc) * sqrt(max(|sc|, 1e-6)); sign(0) = 0.
        let sc_t: Tile<f32, { [1, 1] }> = sc.broadcast(const_shape![1, 1]);
        let zero1: Tile<f32, { [1, 1] }> = constant(0.0f32, const_shape![1, 1]);
        let floor1: Tile<f32, { [1, 1] }> = constant(1.0e-6f32, const_shape![1, 1]);
        let mag: Tile<f32, { [1, 1] }> = max_tile(absf(sc_t), floor1);
        let r: Tile<f32, { [1, 1] }> = sqrt(mag, rounding::NearestEven, ftz::Disabled);
        let neg: Tile<f32, { [1, 1] }> = select(lt_tile(sc_t, zero1), zero1 - r, zero1);
        let sgn: Tile<f32, { [1, 1] }> = select(gt_tile(sc_t, zero1), r, neg);
        let sg_t: Tile<f32, { [1, 1] }> = sigmoid::<1>(sgn);
        let sg: f32 = tile_to_scalar(sg_t.reshape(const_shape![]));
        let mut gp = unsafe { gate.partition_full_mut(const_shape![1, 1]) };
        gp.store(sg_t, [t, s]);
        // mean(gv^2) = sg^2 · mean(v^2)
        let ssv_s: f32 = tile_to_scalar(ssv.reshape(const_shape![]));
        let ssg: Tile<f32, { [1] }> = (sg * sg * ssv_s).broadcast(const_shape![1]);
        let ig: f32 = inv_rms2048(ssg, eps);
        let sgb: Tile<f32, { [1, CH] }> = sg.broadcast(const_shape![1, CH]);
        let igb: Tile<f32, { [1, CH] }> = ig.broadcast(const_shape![1, CH]);
        let mut op = unsafe { gvn.partition_full_mut(const_shape![1, CH]) };
        for c in 0i32..nch {
            let vr: Tile<f32, { [1, CH] }> = vp.load([t, c]);
            let gv: Tile<f32, { [1, CH] }> = sgb * (vr * scb);
            let wc: Tile<f32, { [CH] }> = ncp.load([c0 + c]);
            let wc: Tile<f32, { [1, CH] }> = wc.reshape(const_shape![1, CH]);
            let y: Tile<f32, { [1, CH] }> = gv * igb * wc;
            op.store(y, [t, c0 + c]);
        }
    }

    /// `xo = xi + gv + silu(conv)` for column chunk `c` of row t, where
    /// `conv = Σ_ℓ wl[ℓ] · gvn[t − 3ℓ]` (rows before the chunk from the
    /// 9-row history `hist`, oldest first) and `gv = gate[t, s] · scale ·
    /// val[t]`; also writes the next history `new_hist = cat(hist,
    /// gvn[..t_len])[-9:]`. `hist` and `new_hist` never alias.
    /// Grid: (T, 8192 / CH); `nc = 2048 / CH`.
    #[cutile::entry(print_ir = false)]
    unsafe fn ple_conv<const CH: i32>(
        xo: &Tensor<f32, { [-1, -1] }>,
        xi: &Tensor<f32, { [-1, -1] }>,
        gvn: &Tensor<f32, { [-1, -1] }>,
        hist: &Tensor<f32, { [-1, -1] }>,
        wl: &Tensor<f32, { [-1, -1] }>,
        val: &Tensor<f32, { [-1, -1] }>,
        gate: &Tensor<f32, { [-1, -1] }>,
        new_hist: &Tensor<f32, { [-1, -1] }>,
        scale: f32,
        nc: i32,
        step: &Tensor<i32, { [-1] }>,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { xo.set_token(gtok); xi.set_token(gtok); gvn.set_token(gtok); hist.set_token(gtok); val.set_token(gtok); gate.set_token(gtok); new_hist.set_token(gtok); step.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        // Chunk length from `StepParams.t` (word 1).
        let t_len: i32 = sp_get(step, 1i32);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let c: i32 = pid.1;
        let s: i32 = c / nc;
        let vc: i32 = c - s * nc;
        let gp = gvn.partition(const_shape![1, CH]);
        let hp = hist.partition(const_shape![1, CH]);
        let wp = wl.partition(const_shape![1, CH]);
        // Oldest tap first, as the reference conv sums.
        let mut acc: Tile<f32, { [1, CH] }> = constant(0.0f32, const_shape![1, CH]);
        for k in 0i32..4i32 {
            let lag: i32 = 3i32 - k;
            let row: i32 = t - 3i32 * lag;
            let mut xr: Tile<f32, { [1, CH] }> = constant(0.0f32, const_shape![1, CH]);
            if row >= 0i32 {
                xr = gp.load([row, c]);
            } else {
                xr = hp.load([9i32 + row, c]);
            }
            let wv: Tile<f32, { [1, CH] }> = wp.load([lag, c]);
            acc = acc + wv * xr;
        }
        let sl: Tile<f32, { [1, CH] }> = acc * sigmoid::<CH>(acc);
        let gt: Tile<f32, { [1, 1] }> = gate.partition(const_shape![1, 1]).load([t, s]);
        let g: f32 = tile_to_scalar(gt.reshape(const_shape![]));
        let gb: Tile<f32, { [1, CH] }> = g.broadcast(const_shape![1, CH]);
        let scb: Tile<f32, { [1, CH] }> = scale.broadcast(const_shape![1, CH]);
        let vr: Tile<f32, { [1, CH] }> = val.partition(const_shape![1, CH]).load([t, vc]);
        let gv: Tile<f32, { [1, CH] }> = gb * (vr * scb);
        let xv: Tile<f32, { [1, CH] }> = xi.partition(const_shape![1, CH]).load([t, c]);
        let y: Tile<f32, { [1, CH] }> = xv + (gv + sl);
        let mut op = unsafe { xo.partition_full_mut(const_shape![1, CH]) };
        op.store(y, [t, c]);
        // History advance: row t keeps its gvn if among the last 9; row 0
        // carries over the old rows still in the window.
        let mut np = unsafe { new_hist.partition_full_mut(const_shape![1, CH]) };
        if t >= t_len - 9i32 {
            let x0: Tile<f32, { [1, CH] }> = gp.load([t, c]);
            np.store(x0, [t - t_len + 9i32, c]);
        }
        if t == 0i32 {
            for i in 0i32..(9i32 - t_len) {
                let v: Tile<f32, { [1, CH] }> = hp.load([i + t_len, c]);
                np.store(v, [i, c]);
            }
        }
    }

    /// `ple_conv` for speculative verify chunks (`t <= 16`) with the conv
    /// history in the position-indexed ring `ring` (`[rr, RESID]`, the
    /// `gvn` of position `p` in row `p % rr`, zeros before position 0):
    /// lags before the chunk read positions `pos0 − 9 .. pos0 − 1` from the
    /// ring, and every row's `gvn` is stored at row `(pos0 + t) % rr`
    /// (rejected rows are rewritten before any read; `t + 9 <= rr`).
    /// `pos0` / `t` from `step`. Grid: (T, 8192 / CH).
    #[cutile::entry(print_ir = false)]
    unsafe fn ple_conv_ring<const CH: i32>(
        xo: &Tensor<f32, { [-1, -1] }>,
        xi: &Tensor<f32, { [-1, -1] }>,
        gvn: &Tensor<f32, { [-1, -1] }>,
        ring: &Tensor<f32, { [-1, -1] }>,
        wl: &Tensor<f32, { [-1, -1] }>,
        val: &Tensor<f32, { [-1, -1] }>,
        gate: &Tensor<f32, { [-1, -1] }>,
        scale: f32,
        nc: i32,
        rr: i32,
        step: &Tensor<i32, { [-1] }>,
    ) {
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { xo.set_token(gtok); xi.set_token(gtok); gvn.set_token(gtok); ring.set_token(gtok); val.set_token(gtok); gate.set_token(gtok); step.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pos0: i32 = sp_get(step, 0i32);
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let c: i32 = pid.1;
        let s: i32 = c / nc;
        let vc: i32 = c - s * nc;
        let gp = gvn.partition(const_shape![1, CH]);
        let hp = ring.partition(const_shape![1, CH]);
        let wp = wl.partition(const_shape![1, CH]);
        // Oldest tap first, as `ple_conv`.
        let mut acc: Tile<f32, { [1, CH] }> = constant(0.0f32, const_shape![1, CH]);
        for k in 0i32..4i32 {
            let lag: i32 = 3i32 - k;
            let row: i32 = t - 3i32 * lag;
            let mut xr: Tile<f32, { [1, CH] }> = constant(0.0f32, const_shape![1, CH]);
            if row >= 0i32 {
                xr = gp.load([row, c]);
            } else {
                let p: i32 = pos0 + row;
                let r: i32 = ((p % rr) + rr) % rr;
                xr = hp.load([r, c]);
            }
            let wv: Tile<f32, { [1, CH] }> = wp.load([lag, c]);
            acc = acc + wv * xr;
        }
        let sl: Tile<f32, { [1, CH] }> = acc * sigmoid::<CH>(acc);
        let gt: Tile<f32, { [1, 1] }> = gate.partition(const_shape![1, 1]).load([t, s]);
        let g: f32 = tile_to_scalar(gt.reshape(const_shape![]));
        let gb: Tile<f32, { [1, CH] }> = g.broadcast(const_shape![1, CH]);
        let scb: Tile<f32, { [1, CH] }> = scale.broadcast(const_shape![1, CH]);
        let vr: Tile<f32, { [1, CH] }> = val.partition(const_shape![1, CH]).load([t, vc]);
        let gv: Tile<f32, { [1, CH] }> = gb * (vr * scb);
        let xv: Tile<f32, { [1, CH] }> = xi.partition(const_shape![1, CH]).load([t, c]);
        let y: Tile<f32, { [1, CH] }> = xv + (gv + sl);
        let mut op = unsafe { xo.partition_full_mut(const_shape![1, CH]) };
        op.store(y, [t, c]);
        let x0: Tile<f32, { [1, CH] }> = gp.load([t, c]);
        let mut rp = unsafe { ring.partition_full_mut(const_shape![1, CH]) };
        rp.store(x0, [(pos0 + t) % rr, c]);
    }
}

use qwen4_ple_kernels::{ple_conv, ple_conv_ring, ple_dequant, ple_gate};

/// Rows of conv history: `(PLE_CONV - 1) * PLE_DIL` = 9.
pub const PLE_HIST: usize = (PLE_CONV - 1) * PLE_DIL;
const _: () = assert!(PLE_HIST == 9 && PLE_CONV == 4 && PLE_DIL == 3 && PLE_DIM == HIDDEN);

/// Column chunk of `ple_gate` / `ple_conv`.
const CH: usize = 256;
const NC: usize = HIDDEN / CH;

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("kernel `{name}` failed: {e:?}")
}

/// Conv history, oldest first: `hist[cur]` `[PLE_HIST, RESID]` f32 holds
/// `gvn[t-9..t-1]` before the chunk; the block writes `hist[cur ^ 1]` and
/// flips `cur`. Zero at sequence start.
pub struct PleState {
    pub hist: [D<f32>; 2],
    pub cur: usize,
}

impl PleState {
    pub fn new(stream: &Arc<Stream>) -> Result<Self> {
        Ok(Self { hist: Alloc::new(stream).pair(&[PLE_HIST, RESID])?, cur: 0 })
    }

    pub fn bytes() -> usize {
        2 * nbytes::<f32>(PLE_HIST * RESID)
    }

    pub fn reset(&mut self, stream: &Arc<Stream>) -> Result<()> {
        self.cur = 0;
        self.hist.iter().try_for_each(|h| super::zero(stream, h))
    }
}

/// Fields are D's to change; keep `new` / `bytes`.
pub struct PleScratch {
    /// Raw e4m3 table values `[t_max, PLE_DIM]` f16 (unscaled).
    pub emb: D<f16>,
    /// `key_proj(emb)` `[t_max, RESID]` f32 (unscaled).
    pub key: D<f32>,
    /// `value_proj(emb)` `[t_max, HIDDEN]` f32 (unscaled).
    pub val: D<f32>,
    /// Per-stream gates σ(s) `[t_max, HC]` f32.
    pub s: D<f32>,
    /// `gvn = norm_conv(gv)` `[t_max, RESID]` f32 (the conv input).
    pub gvn: D<f32>,
}

impl PleScratch {
    pub fn new(stream: &Arc<Stream>, t_max: usize, max_seq: usize) -> Result<Self> {
        let mut a = Alloc::new(stream);
        let s = Self {
            emb: a.zeros(&[t_max, PLE_DIM])?,
            key: a.zeros(&[t_max, RESID])?,
            val: a.zeros(&[t_max, HIDDEN])?,
            s: a.zeros(&[t_max, HC])?,
            gvn: a.zeros(&[t_max, RESID])?,
        };
        debug_assert_eq!(a.bytes, Self::bytes(t_max, max_seq));
        Ok(s)
    }

    pub fn bytes(t_max: usize, _max_seq: usize) -> usize {
        nbytes::<f16>(t_max * PLE_DIM) + nbytes::<f32>(t_max * (2 * RESID + HIDDEN + HC))
    }
}

/// `x_out = x_in + PLE(x_in, emb)` for rows `< t` (`[>= t, RESID]` f32,
/// distinct buffers). `emb_fp8` `[>= t, 2048]` holds the chunk's engram
/// bytes (`EngramStore::gather`), `scale` the table scale.
#[allow(clippy::too_many_arguments)]
pub fn ple_block(
    ctx: &ExecutionContext,
    w: &PleWeights,
    x_in: &Tensor<f32>,
    x_out: &Tensor<f32>,
    emb_fp8: &Tensor<u8>,
    scale: f32,
    sp: &Tensor<i32>,
    t: usize,
    st: &mut PleState,
    sc: &PleScratch,
) -> Result<()> {
    ple_block_with(ctx, w, x_in, x_out, emb_fp8, scale, sp, t, st, sc, dense::linear_f16)
}

/// `ple_block` with the f16 projection supplied by the caller (signature of
/// `dense::linear_f16`: `proj(ctx, w, rows, x, t, out)` writes `out[r, :] =
/// w · x[r, :]` for `r < t`).
#[allow(clippy::too_many_arguments)]
pub fn ple_block_with<P>(
    ctx: &ExecutionContext,
    w: &PleWeights,
    x_in: &Tensor<f32>,
    x_out: &Tensor<f32>,
    emb_fp8: &Tensor<u8>,
    scale: f32,
    sp: &Tensor<i32>,
    t: usize,
    st: &mut PleState,
    sc: &PleScratch,
    mut proj: P,
) -> Result<()>
where
    P: FnMut(&ExecutionContext, &Tensor<f16>, usize, &Tensor<f16>, usize, &Tensor<f32>) -> Result<()>,
{
    ensure!(t > 0 && t <= sc.emb.shape()[0] as usize, "ple_block: t = {t}");
    ple_dequant_rows(ctx, emb_fp8, t, &sc.emb)?;
    proj(ctx, &w.key, RESID, &sc.emb, t, &sc.key)?;
    proj(ctx, &w.value, HIDDEN, &sc.emb, t, &sc.val)?;
    ple_post(ctx, w, x_in, x_out, scale, sp, t, st, sc)
}

/// Raw e4m3 bytes `emb_fp8` `[>= t, 2048]` → `emb` f16 (unscaled), rows `< t`.
pub fn ple_dequant_rows(ctx: &ExecutionContext, emb_fp8: &Tensor<u8>, t: usize, emb: &Tensor<f16>) -> Result<()> {
    ensure!(emb_fp8.shape().len() == 2 && emb_fp8.shape()[1] as usize == PLE_DIM, "emb_fp8 shape");
    let rows = emb_fp8.shape()[0] as usize;
    ensure!(t <= rows, "ple_dequant: t = {t} > {rows}");
    // SAFETY: same allocation viewed as e4m3 bytes; the view lives only for
    // this enqueue and `emb_fp8` outlives the stream's use of it.
    let fp8 = unsafe {
        Tensor::<f8e4m3fn>::borrow_raw_parts(
            dptr(emb_fp8),
            emb_fp8.context().clone(),
            vec![rows as i32, PLE_DIM as i32],
            vec![PLE_DIM as i32, 1],
        )
    };
    unsafe { q4pdl!(ple_dequant(emb, &fp8).grid((t as u32, 1, 1))).execute(ctx) }.map_err(kerr("ple_dequant"))?;
    Ok(())
}

/// The PLE block after its projections: `sc.key` / `sc.val` hold
/// `key_proj(fp8)` / `value_proj(fp8)` (unscaled) for rows `< t`. Reads
/// `st.hist[st.cur]`, writes `st.hist[st.cur ^ 1]` and flips `st.cur`.
/// `sp`: the `StepParams` buffer (`t` in word `SP_T`, read by `ple_conv`).
#[allow(clippy::too_many_arguments)]
pub fn ple_post(
    ctx: &ExecutionContext,
    w: &PleWeights,
    x_in: &Tensor<f32>,
    x_out: &Tensor<f32>,
    scale: f32,
    sp: &Tensor<i32>,
    t: usize,
    st: &mut PleState,
    sc: &PleScratch,
) -> Result<()> {
    gate_launch(ctx, w, x_in, scale, t, sc)?;
    let (old, new) = (&*st.hist[st.cur], &*st.hist[st.cur ^ 1]);
    unsafe {
        q4pdl!(ple_conv(x_out, x_in, &*sc.gvn, old, &*w.conv, &*sc.val, &*sc.s, new, scale, NC as i32, sp)
            .generics(vec![CH.to_string()])
            .grid((t as u32, (RESID / CH) as u32, 1)))
            .execute(ctx)
    }
    .map_err(kerr("ple_conv"))?;
    st.cur ^= 1;
    Ok(())
}

/// Rows of the PLE conv-history ring of speculative verify chunks
/// (`ple_post_ring`): 9 history rows + up to 16 chunk rows.
pub const PLE_RING: usize = PLE_HIST + 16;

/// A zeroed `[PLE_RING, RESID]` f32 history ring.
pub fn ple_ring_new(stream: &Arc<Stream>) -> Result<D<f32>> {
    Alloc::new(stream).zeros(&[PLE_RING, RESID])
}

pub fn ple_ring_bytes() -> usize {
    nbytes::<f32>(PLE_RING * RESID)
}

fn ring_row_copies(st: &PleState, ring: &Tensor<f32>, pos0: usize) -> Vec<(u64, u64)> {
    let row = (RESID * 4) as u64;
    (0..PLE_HIST)
        .map(|i| {
            let r = (pos0 + PLE_RING * 4 + i - PLE_HIST) % PLE_RING;
            (dptr(ring) + r as u64 * row, dptr(&st.hist[st.cur]) + i as u64 * row)
        })
        .collect()
}

/// `st`'s history (before position `pos0`) into `ring` (stream-ordered).
pub fn ple_ring_load(stream: &Arc<Stream>, st: &PleState, ring: &Tensor<f32>, pos0: usize) -> Result<()> {
    for (r, h) in ring_row_copies(st, ring, pos0) {
        // SAFETY: one RESID row inside each live buffer; stream-ordered.
        unsafe { cutile::cuda_core::memcpy_dtod_async::<u8>(r, h, RESID * 4, stream) }.map_err(|e| anyhow!("ple ring copy: {e:?}"))?;
    }
    Ok(())
}

/// `ring`'s history before `pos0` back into `st.hist[st.cur]`.
pub fn ple_ring_store(stream: &Arc<Stream>, ring: &Tensor<f32>, st: &PleState, pos0: usize) -> Result<()> {
    for (r, h) in ring_row_copies(st, ring, pos0) {
        // SAFETY: as in `ple_ring_load`.
        unsafe { cutile::cuda_core::memcpy_dtod_async::<u8>(h, r, RESID * 4, stream) }.map_err(|e| anyhow!("ple ring copy: {e:?}"))?;
    }
    Ok(())
}

/// `ple_block` on the history ring (speculative verify, `t <= 16`), with
/// the f16 projection `proj` (as `ple_block_with`). Positions from `sp`;
/// moves nothing (the commit advances `pos0`).
#[allow(clippy::too_many_arguments)]
pub fn ple_block_ring<P>(
    ctx: &ExecutionContext,
    w: &PleWeights,
    x_in: &Tensor<f32>,
    x_out: &Tensor<f32>,
    emb_fp8: &Tensor<u8>,
    scale: f32,
    sp: &Tensor<i32>,
    t: usize,
    ring: &Tensor<f32>,
    sc: &PleScratch,
    mut proj: P,
) -> Result<()>
where
    P: FnMut(&ExecutionContext, &Tensor<f16>, usize, &Tensor<f16>, usize, &Tensor<f32>) -> Result<()>,
{
    ensure!(t > 0 && t + PLE_HIST <= PLE_RING && t <= sc.emb.shape()[0] as usize, "ple ring: t = {t}");
    ensure!(ring.shape() == [PLE_RING as i32, RESID as i32], "ple ring: {:?}", ring.shape());
    ple_dequant_rows(ctx, emb_fp8, t, &sc.emb)?;
    proj(ctx, &w.key, RESID, &sc.emb, t, &sc.key)?;
    proj(ctx, &w.value, HIDDEN, &sc.emb, t, &sc.val)?;
    gate_launch(ctx, w, x_in, scale, t, sc)?;
    unsafe {
        q4pdl!(ple_conv_ring(x_out, x_in, &*sc.gvn, ring, &*w.conv, &*sc.val, &*sc.s, scale, NC as i32, PLE_RING as i32, sp)
            .generics(vec![CH.to_string()])
            .grid((t as u32, (RESID / CH) as u32, 1)))
            .execute(ctx)
    }
    .map_err(kerr("ple_conv_ring"))?;
    Ok(())
}

/// `ple_gate` over rows `< t`.
fn gate_launch(ctx: &ExecutionContext, w: &PleWeights, x_in: &Tensor<f32>, scale: f32, t: usize, sc: &PleScratch) -> Result<()> {
    unsafe {
        q4pdl!(ple_gate(
            &*sc.gvn,
            &*sc.s,
            &*sc.key,
            &*sc.val,
            x_in,
            &*w.norm_key,
            &*w.norm_query,
            &*w.norm_conv,
            scale,
            RMS_EPS,
            NC as i32,
        )
        .generics(vec![CH.to_string()])
        .grid((t as u32, HC as u32, 1)))
        .execute(ctx)
    }
    .map_err(kerr("ple_gate"))?;
    Ok(())
}
