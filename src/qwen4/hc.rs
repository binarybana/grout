//! Hyper-connections (`Qwen4MoeTextGatedResidual`, RESEARCH §5.3). Owner:
//! workstream D.
//!
//! Reference (transformers `modeling_qwen4_moe.py`, hc = 4, rank 256):
//! ```text
//! xn  = hc_norm(X)                          grouped RMSNorm, 4 × 2048, (1+w) folded by the loader
//! lo  = silu(W_down(xn) / 4)                [T, 256]
//! g   = sigmoid(W_up(lo))                   [T, 8192]
//! m   = mean_s(g[s] * xn[s])                [T, 2048]
//! inj = 2 * sigmoid(W_inject(xn) / 4)       [T, 4]   (absent in the final mixer)
//! X'  = X + inj[:, s] * y                   per stream, on the un-normed X
//! ```
//! `hc_pre` = `hc_norm` (X → xn f16) → one Q8_0 projection with the fused
//! `down_inject` rows → `hc_act` (lo f16, inj) → Q8_0 `up` → `hc_mix` (m f16).
//! The final mixer is the same with `inj = None` (its inject rows are zero
//! and are not read). `hc_inject` is the per-stream scaled add-back.

use super::Q8Weight;
use super::config::{HC, HC_DI_ROWS, HC_RANK, HIDDEN, RESID, RMS_EPS};
use super::weights::HcWeights;
use super::{Alloc, D, dense, nbytes};
use anyhow::{Result, anyhow, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::Stream;
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;
use std::sync::Arc;

#[cutile::module]
pub mod qwen4_hc_kernels {
    use cutile::core::*;

    /// `1 / (1 + exp(-x))`.
    fn sigmoid<const N: i32>(x: Tile<f32, { [1, N] }>) -> Tile<f32, { [1, N] }> {
        let one: Tile<f32, { [1, N] }> = constant(1.0f32, const_shape![1, N]);
        let zero: Tile<f32, { [1, N] }> = constant(0.0f32, const_shape![1, N]);
        true_div(one, one + exp(zero - x))
    }

    /// Grouped RMSNorm of the 4 residual streams (`hc_norm`, weight with +1
    /// folded) to the f16 projection input: `out[t, s] = x[t, s] *
    /// rsqrt(mean(x[t, s]^2) + eps) * w[s]` per 2048-wide stream s.
    /// Grid: (T, HC).
    #[cutile::entry(print_ir = false)]
    unsafe fn hc_norm(
        out: &Tensor<f16, { [-1, -1] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        w: &Tensor<f32, { [-1] }>,
        eps: f32,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { out.set_token(gtok); x.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let s: i32 = pid.1;
        let xv: Tile<f32, { [1, 2048] }> = x.partition(const_shape![1, 2048]).load([t, s]);
        let ss: Tile<f32, { [1] }> = reduce_sum(xv * xv, 1i32);
        let ss_s: f32 = tile_to_scalar(ss.reshape(const_shape![]));
        let ms: f32 = ss_s * 0.00048828125f32 + eps;
        let inv_t: Tile<f32, { [] }> = rsqrt(scalar_to_tile(ms), ftz::Disabled);
        let inv: f32 = tile_to_scalar(inv_t);
        let invb: Tile<f32, { [1, 2048] }> = inv.broadcast(const_shape![1, 2048]);
        let wv: Tile<f32, { [2048] }> = w.partition(const_shape![2048]).load([s]);
        let wv: Tile<f32, { [1, 2048] }> = wv.reshape(const_shape![1, 2048]);
        let y: Tile<f32, { [1, 2048] }> = xv * invb * wv;
        let y16: Tile<f16, { [1, 2048] }> = convert_tile(y);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, 2048]) };
        op.store(y16, [t, s]);
    }

    /// Activations of the fused `down_inject` output `d` `[T, 264]`:
    /// `lo = silu(d[:, :256] / 4)` (f16) and, if `has_inj`, `inj = 2 *
    /// sigmoid(d[:, 256..260] / 4)`. Grid: (T,).
    #[cutile::entry(print_ir = false)]
    unsafe fn hc_act(
        lo: &Tensor<f16, { [-1, -1] }>,
        inj: &Tensor<f32, { [-1, -1] }>,
        d: &Tensor<f32, { [-1, -1] }>,
        has_inj: i32,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { lo.set_token(gtok); inj.set_token(gtok); d.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let dv: Tile<f32, { [1, 256] }> = d.partition(const_shape![1, 256]).load([t, 0i32]);
        let q: Tile<f32, { [1, 256] }> = constant(0.25f32, const_shape![1, 256]);
        let z: Tile<f32, { [1, 256] }> = dv * q;
        let a: Tile<f32, { [1, 256] }> = z * sigmoid::<256>(z);
        let a16: Tile<f16, { [1, 256] }> = convert_tile(a);
        let mut lp = unsafe { lo.partition_full_mut(const_shape![1, 256]) };
        lp.store(a16, [t, 0i32]);
        if has_inj == 1i32 {
            // Columns 256..260 = tile 64 of width 4.
            let di: Tile<f32, { [1, 4] }> = d.partition(const_shape![1, 4]).load([t, 64i32]);
            let q4: Tile<f32, { [1, 4] }> = constant(0.25f32, const_shape![1, 4]);
            let two: Tile<f32, { [1, 4] }> = constant(2.0f32, const_shape![1, 4]);
            let iv: Tile<f32, { [1, 4] }> = two * sigmoid::<4>(di * q4);
            let mut ip = unsafe { inj.partition_full_mut(const_shape![1, 4]) };
            ip.store(iv, [t, 0i32]);
        }
    }

    /// `m[t, c] = mean_s sigmoid(g[t, s, c]) * xn[t, s, c]` → f16, for the
    /// CH-wide column chunk `c` (`nc = 2048 / CH` chunks per stream).
    /// Grid: (T, nc).
    #[cutile::entry(print_ir = false)]
    unsafe fn hc_mix<const CH: i32>(
        m: &Tensor<f16, { [-1, -1] }>,
        g: &Tensor<f32, { [-1, -1] }>,
        xn: &Tensor<f16, { [-1, -1] }>,
        nc: i32,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { m.set_token(gtok); g.set_token(gtok); xn.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let c: i32 = pid.1;
        let gp = g.partition(const_shape![1, CH]);
        let xp = xn.partition(const_shape![1, CH]);
        let mut acc: Tile<f32, { [1, CH] }> = constant(0.0f32, const_shape![1, CH]);
        for s in 0i32..4i32 {
            let gv: Tile<f32, { [1, CH] }> = gp.load([t, s * nc + c]);
            let x16: Tile<f16, { [1, CH] }> = xp.load([t, s * nc + c]);
            let xv: Tile<f32, { [1, CH] }> = convert_tile(x16);
            acc = acc + sigmoid::<CH>(gv) * xv;
        }
        let q: Tile<f32, { [1, CH] }> = constant(0.25f32, const_shape![1, CH]);
        let y16: Tile<f16, { [1, CH] }> = convert_tile(acc * q);
        let mut op = unsafe { m.partition_full_mut(const_shape![1, CH]) };
        op.store(y16, [t, c]);
    }

    /// `xo[t, s, c] = xi[t, s, c] + inj[t, s] * y[t, c]` for the CH-wide
    /// column chunk `c` of every stream. Grid: (T, nc = 2048 / CH).
    #[cutile::entry(print_ir = false)]
    unsafe fn hc_inject<const CH: i32>(
        xo: &Tensor<f32, { [-1, -1] }>,
        xi: &Tensor<f32, { [-1, -1] }>,
        inj: &Tensor<f32, { [-1, -1] }>,
        y: &Tensor<f32, { [-1, -1] }>,
        nc: i32,
    ) {
        // PDL: activation (and StepParams) accesses are token-ordered after
        // the wait; weights are not, so their loads may start early.
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { xo.set_token(gtok); xi.set_token(gtok); inj.set_token(gtok); y.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let c: i32 = pid.1;
        let yv: Tile<f32, { [1, CH] }> = y.partition(const_shape![1, CH]).load([t, c]);
        let ip = inj.partition(const_shape![1, 1]);
        let xp = xi.partition(const_shape![1, CH]);
        let mut op = unsafe { xo.partition_full_mut(const_shape![1, CH]) };
        for s in 0i32..4i32 {
            let iv: Tile<f32, { [1, 1] }> = ip.load([t, s]);
            let is: f32 = tile_to_scalar(iv.reshape(const_shape![]));
            let ib: Tile<f32, { [1, CH] }> = is.broadcast(const_shape![1, CH]);
            let xv: Tile<f32, { [1, CH] }> = xp.load([t, s * nc + c]);
            let r: Tile<f32, { [1, CH] }> = xv + yv * ib;
            op.store(r, [t, s * nc + c]);
        }
    }

    /// `hc_inject` fused with the next mixer's `hc_norm` (prefill, agent P):
    /// `xo[t, s] = xi[t, s] + inj[t, s] * y[t]` and `xn[t, s] = xo[t, s] *
    /// rsqrt(mean(xo[t, s]^2) + eps) * w[s]` (f16), saving the norm's re-read
    /// of `xo`. Same arithmetic as the two kernels. Grid: (T, HC).
    #[cutile::entry(print_ir = false)]
    unsafe fn hc_inject_norm(
        xo: &Tensor<f32, { [-1, -1] }>,
        xn: &Tensor<f16, { [-1, -1] }>,
        xi: &Tensor<f32, { [-1, -1] }>,
        inj: &Tensor<f32, { [-1, -1] }>,
        y: &Tensor<f32, { [-1, -1] }>,
        w: &Tensor<f32, { [-1] }>,
        eps: f32,
    ) {
        let gtok: Token = unsafe { gdc_wait_tko(None) };
        unsafe { xo.set_token(gtok); xn.set_token(gtok); xi.set_token(gtok); inj.set_token(gtok); y.set_token(gtok); }
        let _go: Token = unsafe { gdc_launch_dependents_tko(Some(gtok)) };
        let pid: (i32, i32, i32) = get_tile_block_id();
        let t: i32 = pid.0;
        let s: i32 = pid.1;
        let yv: Tile<f32, { [1, 2048] }> = y.partition(const_shape![1, 2048]).load([t, 0i32]);
        let iv: Tile<f32, { [1, 1] }> = inj.partition(const_shape![1, 1]).load([t, s]);
        let is: f32 = tile_to_scalar(iv.reshape(const_shape![]));
        let ib: Tile<f32, { [1, 2048] }> = is.broadcast(const_shape![1, 2048]);
        let xv: Tile<f32, { [1, 2048] }> = xi.partition(const_shape![1, 2048]).load([t, s]);
        let r: Tile<f32, { [1, 2048] }> = xv + yv * ib;
        let mut op = unsafe { xo.partition_full_mut(const_shape![1, 2048]) };
        op.store(r, [t, s]);
        let ss: Tile<f32, { [1] }> = reduce_sum(r * r, 1i32);
        let ss_s: f32 = tile_to_scalar(ss.reshape(const_shape![]));
        let ms: f32 = ss_s * 0.00048828125f32 + eps;
        let inv_t: Tile<f32, { [] }> = rsqrt(scalar_to_tile(ms), ftz::Disabled);
        let inv: f32 = tile_to_scalar(inv_t);
        let invb: Tile<f32, { [1, 2048] }> = inv.broadcast(const_shape![1, 2048]);
        let wv: Tile<f32, { [2048] }> = w.partition(const_shape![2048]).load([s]);
        let wv: Tile<f32, { [1, 2048] }> = wv.reshape(const_shape![1, 2048]);
        let n16: Tile<f16, { [1, 2048] }> = convert_tile(r * invb * wv);
        let mut np = unsafe { xn.partition_full_mut(const_shape![1, 2048]) };
        np.store(n16, [t, s]);
    }
}

use qwen4_hc_kernels::{hc_act, hc_inject as hc_inject_k, hc_inject_norm as hc_inject_norm_k, hc_mix, hc_norm};

/// Whether prefill chunks fuse each `hc_inject` with the next mixer's
/// `hc_norm` (`GROUT_QWEN4_HC_FUSE_NORM=0`: off).
pub fn fuse_norm_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GROUT_QWEN4_HC_FUSE_NORM").map_or(true, |v| v != "0"))
}

/// `hc_inject` (rows `< t`) that also writes `sc.xn = hc_norm(x_out)` with
/// the next mixer's norm weight `w_next`; follow with [`hc_pre_normed`].
pub fn hc_inject_norm(
    ctx: &ExecutionContext,
    x_in: &Tensor<f32>,
    x_out: &Tensor<f32>,
    inj: &Tensor<f32>,
    y: &Tensor<f32>,
    t: usize,
    w_next: &Tensor<f32>,
    sc: &HcScratch,
) -> Result<()> {
    ensure!(t > 0 && t <= sc.xn.shape()[0] as usize, "hc_inject_norm: t = {t}");
    unsafe {
        q4pdl!(hc_inject_norm_k(x_out, &*sc.xn, x_in, inj, y, w_next, RMS_EPS).grid((t as u32, HC as u32, 1))).execute(ctx)
    }
    .map_err(kerr("hc_inject_norm"))?;
    Ok(())
}

/// [`hc_pre`] after [`hc_inject_norm`] wrote `sc.xn` for this mixer (no
/// `hc_norm`; the multi-row verify mixer is not used).
pub fn hc_pre_normed(
    ctx: &ExecutionContext,
    w: &HcWeights,
    t: usize,
    sc: &HcScratch,
    m: &Tensor<f16>,
    inj: Option<&Tensor<f32>>,
) -> Result<()> {
    ensure!(t > 0 && t <= sc.xn.shape()[0] as usize, "hc_pre: t = {t}");
    dense::linear_q8(ctx, &w.down_inject, &sc.xn, t, &sc.d)?;
    launch_act(ctx, &sc.d, t, &sc.lo, inj.unwrap_or(&sc.inj_sink), inj.is_some())?;
    dense::linear_q8(ctx, &w.up, &sc.lo, t, &sc.g)?;
    launch_mix(ctx, &sc.g, &sc.xn, t, m)
}

/// Column chunk of `hc_mix` / `hc_inject` (8 CTAs per token).
const CH: usize = 256;
const NC: usize = HIDDEN / CH;

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("kernel `{name}` failed: {e:?}")
}

/// Per-call scratch, shared by all 81 mixers. Fields are D's to change;
/// keep `new` / `bytes`.
pub struct HcScratch {
    /// Normed streams `[t_max, RESID]` f16.
    pub xn: D<f16>,
    /// `down_inject` output `[t_max, HC_DI_ROWS]` f32.
    pub d: D<f32>,
    /// `silu(d / 4)` `[t_max, HC_RANK]` f16.
    pub lo: D<f16>,
    /// `up` output `[t_max, RESID]` f32 (pre-sigmoid gates).
    pub g: D<f32>,
    /// `[t_max, HC]` f32 the final mixer (`inj = None`) hands `hc_act` in
    /// place of `inj`; its store is disabled, so it is never written.
    pub inj_sink: D<f32>,
}

impl HcScratch {
    pub fn new(stream: &Arc<Stream>, t_max: usize, max_seq: usize) -> Result<Self> {
        let mut a = Alloc::new(stream);
        let s = Self {
            xn: a.zeros(&[t_max, RESID])?,
            d: a.zeros(&[t_max, HC_DI_ROWS])?,
            lo: a.zeros(&[t_max, HC_RANK])?,
            g: a.zeros(&[t_max, RESID])?,
            inj_sink: a.zeros(&[t_max, HC])?,
        };
        debug_assert_eq!(a.bytes, Self::bytes(t_max, max_seq));
        Ok(s)
    }

    pub fn bytes(t_max: usize, _max_seq: usize) -> usize {
        nbytes::<f16>(t_max * RESID)
            + nbytes::<f32>(t_max * HC_DI_ROWS)
            + nbytes::<f16>(t_max * HC_RANK)
            + nbytes::<f32>(t_max * RESID)
            + nbytes::<f32>(t_max * HC)
    }
}

/// Mixer: `x` `[>= t, RESID]` f32 → `m` `[>= t, HIDDEN]` f16 and, unless
/// this is the final mixer (`inj = None`), `inj` `[>= t, HC]` f32.
pub fn hc_pre(
    ctx: &ExecutionContext,
    w: &HcWeights,
    x: &Tensor<f32>,
    t: usize,
    sc: &HcScratch,
    m: &Tensor<f16>,
    inj: Option<&Tensor<f32>>,
) -> Result<()> {
    hc_pre_with(ctx, w, x, t, sc, m, inj, dense::linear_q8)
}

/// `hc_pre` with the Q8_0 projection supplied by the caller (tests pass a
/// local one; `hc_pre` passes `dense::linear_q8`). `proj(ctx, w, x, t, out)`
/// must write `out[r, :] = w · x[r, :]` for `r < t`.
#[allow(clippy::too_many_arguments)]
pub fn hc_pre_with<P>(
    ctx: &ExecutionContext,
    w: &HcWeights,
    x: &Tensor<f32>,
    t: usize,
    sc: &HcScratch,
    m: &Tensor<f16>,
    inj: Option<&Tensor<f32>>,
    mut proj: P,
) -> Result<()>
where
    P: FnMut(&ExecutionContext, &Q8Weight, &Tensor<f16>, usize, &Tensor<f32>) -> Result<()>,
{
    ensure!(t > 0 && t <= sc.xn.shape()[0] as usize, "hc_pre: t = {t}");
    // Verify-sized chunks: the 2-launch multi-row mixer (M2,
    // `GROUT_QWEN4_SIMT_VERIFY` `hc`); same outputs (m, inj, xn, lo).
    if t > 1 && super::simt_verify::mode().hc && super::simt_verify::hc_rows_fit(sc, t) {
        return super::simt_verify::hc_mix_rows(ctx, w, x, t, sc, m, inj);
    }
    ensure!(w.down_inject.rows == HC_DI_ROWS && w.down_inject.cols == RESID, "hc down_inject shape");
    ensure!(w.up.rows == RESID && w.up.cols == HC_RANK, "hc up shape");
    launch_norm(ctx, &w.norm, x, t, &sc.xn)?;
    proj(ctx, &w.down_inject, &sc.xn, t, &sc.d)?;
    launch_act(ctx, &sc.d, t, &sc.lo, inj.unwrap_or(&sc.inj_sink), inj.is_some())?;
    proj(ctx, &w.up, &sc.lo, t, &sc.g)?;
    launch_mix(ctx, &sc.g, &sc.xn, t, m)
}

/// `xn = hc_norm(x)` for rows `< t` (f32 `[>= t, RESID]` → f16); `w` is the
/// `[RESID]` f32 norm weight with +1 folded.
pub fn launch_norm(ctx: &ExecutionContext, w: &Tensor<f32>, x: &Tensor<f32>, t: usize, xn: &Tensor<f16>) -> Result<()> {
    unsafe { q4pdl!(hc_norm(xn, x, w, RMS_EPS).grid((t as u32, HC as u32, 1))).execute(ctx) }.map_err(kerr("hc_norm"))?;
    Ok(())
}

/// `lo = silu(d[:, :256] / 4)` (f16) and, if `has_inj`, `inj = 2σ(d[:,
/// 256..260] / 4)`, rows `< t`.
pub fn launch_act(
    ctx: &ExecutionContext,
    d: &Tensor<f32>,
    t: usize,
    lo: &Tensor<f16>,
    inj: &Tensor<f32>,
    has_inj: bool,
) -> Result<()> {
    unsafe { q4pdl!(hc_act(lo, inj, d, has_inj as i32).grid((t as u32, 1, 1))).execute(ctx) }.map_err(kerr("hc_act"))?;
    Ok(())
}

/// `m = mean_s σ(g_s) · xn_s` → f16, rows `< t`.
pub fn launch_mix(ctx: &ExecutionContext, g: &Tensor<f32>, xn: &Tensor<f16>, t: usize, m: &Tensor<f16>) -> Result<()> {
    unsafe {
        q4pdl!(hc_mix(m, g, xn, NC as i32)
            .generics(vec![CH.to_string()])
            .grid((t as u32, NC as u32, 1)))
            .execute(ctx)
    }
    .map_err(kerr("hc_mix"))?;
    Ok(())
}

/// `x_out[r, s, :] = x_in[r, s, :] + inj[r, s] * y[r, :]` for `r < t`
/// (`x_in`, `x_out` `[>= t, RESID]` f32, distinct buffers).
pub fn hc_inject(
    ctx: &ExecutionContext,
    x_in: &Tensor<f32>,
    x_out: &Tensor<f32>,
    inj: &Tensor<f32>,
    y: &Tensor<f32>,
    t: usize,
) -> Result<()> {
    ensure!(t > 0, "hc_inject: t = 0");
    unsafe {
        q4pdl!(hc_inject_k(x_out, x_in, inj, y, NC as i32)
            .generics(vec![CH.to_string()])
            .grid((t as u32, NC as u32, 1)))
            .execute(ctx)
    }
    .map_err(kerr("hc_inject"))?;
    Ok(())
}
