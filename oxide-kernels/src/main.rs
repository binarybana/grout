//! grout whole SIMT kernels (cuda-oxide `#[kernel]`), loaded from PTX by
//! `grout::inkling::simt` and launched on the engine's stream between cuTile
//! kernels. Built and embedded by grout's build.rs (`cargo oxide build --arch sm_120`).

use cuda_device::{SharedArray, kernel, launch_bounds, ptx_asm, thread, warp};
use cuda_device::convert::{cvt_f16x2_f32, cvt_f32_f16x2_hi, cvt_f32_f16x2_lo};
use cuda_device::float::{div_rn_f32, ex2_approx_f32, lg2_approx_f32, rsqrt_approx_f32, sqrt_rn_f32, tanh_approx_f32};
use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::fence::threadfence;
use cuda_device::grid::dependency;
use cuda_host::cuda_module;

mod attn;
mod attn_mt;
mod far;
mod draft;
mod glimmer_dflash;
mod gemv;
mod glimmer;
mod glimmer_attn;
mod glimmer_fused;
mod moe_mma;
mod verify;
mod q8d;
mod trellis_quant;
mod qwen4;
mod qwen4_verify;

#[cuda_module]
mod kernels {
    use super::*;

    /// Verify's conv history (the tile `conv_history`): row `t`'s conv
    /// input `xs[0]` to history row `3 + t`, and from row 0 the three state
    /// rows before the chunk (`xs[lag] = old[3 - lag]` there) to rows 0..3.
    /// `hist` points at the conv's first history row (`[rows, c_dim]`).
    macro_rules! hist_rows {
        ($hist:expr, $xs:expr, $t:expr, $c:expr, $c_dim:expr) => {{
            unsafe { *$hist.add((3 + $t) * $c_dim + $c) = $xs[0] };
            if $t == 0 {
                unsafe {
                    *$hist.add($c) = $xs[3];
                    *$hist.add($c_dim + $c) = $xs[2];
                    *$hist.add(2 * $c_dim + $c) = $xs[1];
                }
            }
        }};
    }

    #[inline(always)]
    fn key(x: f32) -> u32 {
        let b = x.to_bits();
        if b & 0x8000_0000 != 0 { !b } else { b | 0x8000_0000 }
    }

    /// Whole-kernel `route_topk`: one warp per token, 4 tokens per 128-thread
    /// block. Lane `l` owns experts `4l .. 4l+4`. Sigmoid, top-8 (ties to
    /// the lower index) and renormalized weights, as `inkling_kernels::route_topk`.
    #[kernel]
    pub unsafe fn route_topk_warp(
        idx_out: *mut i32,
        w_out: *mut f32,
        logits: *const f32,
        bias: *const f32,
        route_scale: f32,
        t_len: u32,
    ) {
        let tid = thread::threadIdx_x();
        let t = thread::blockIdx_x() * 4 + tid / 32;
        if t >= t_len {
            return;
        }
        let lane = tid % 32;
        let base = (t * 128 + lane * 4) as usize;
        let mut sc = [0.0f32; 4];
        let mut k = [0u32; 4];
        let mut j = 0usize;
        while j < 4 {
            let lg = unsafe { *logits.add(base + j) };
            let s = 1.0f32 / (1.0f32 + (0.0f32 - lg).exp());
            sc[j] = s;
            k[j] = key(s + unsafe { *bias.add((lane * 4) as usize + j) });
            j += 1;
        }
        let mut my_id = 0i32;
        let mut my_w = 0.0f32;
        let mut wsum = 0.0f32;
        let mut r = 0u32;
        while r < 8 {
            let mut best = k[0];
            let mut slot = 0u32;
            if k[1] > best { best = k[1]; slot = 1; }
            if k[2] > best { best = k[2]; slot = 2; }
            if k[3] > best { best = k[3]; slot = 3; }
            let m = warp::redux_sync_max_u32(u32::MAX, best);
            let wl = warp::ballot_sync(u32::MAX, best == m).trailing_zeros();
            let w_local = if slot == 0 { sc[0] } else if slot == 1 { sc[1] } else if slot == 2 { sc[2] } else { sc[3] };
            let slot_w = warp::shuffle_sync(u32::MAX, slot, wl);
            let w = warp::shuffle_f32_sync(u32::MAX, w_local, wl);
            if lane == wl {
                if slot == 0 { k[0] = 0; } else if slot == 1 { k[1] = 0; } else if slot == 2 { k[2] = 0; } else { k[3] = 0; }
            }
            if lane == r {
                my_id = (wl * 4 + slot_w) as i32;
                my_w = w;
            }
            wsum += w;
            r += 1;
        }
        if lane < 8 {
            let f = route_scale / (wsum + 1.0e-20f32);
            unsafe {
                *idx_out.add((t * 8 + lane) as usize) = my_id;
                *w_out.add((t * 8 + lane) as usize) = my_w * f;
            }
        }
    }

    // ---- decode glue fusion (GROUT_INKLING_FUSE) ---------------------------------
    //
    // Whole-row kernels for chunks of t < 16 rows: one CTA per row (and query)
    // holds the row in registers, 3 channels a thread (c = tid + 768 j), so a
    // row's sums are one block reduction each instead of a chunked tile loop.
    // Every kernel loads its weights and the activations written at least two
    // launches back before `griddepcontrol.wait`, and triggers its dependents
    // right after the wait (as the cuTile kernels do), so PDL stays transitive.

    const FULL: u32 = 0xffff_ffff;
    const HID: usize = 2304;
    const NTH: usize = 768;
    const NWARP: usize = 24;
    const LOG2E: f32 = 1.442_695_040_888_963_4;
    /// 1 / H, the depth norms' eps, and 1 / sqrt(H).
    const INV_H: f32 = 1.0 / 2304.0;
    const DEPTH_EPS: f32 = 1.0e-6;
    const DEPTH_SCALE: f32 = 1.0 / 48.0;

    #[inline(always)]
    fn warp_sum(v: f32) -> f32 {
        let mut v = v;
        v += warp::shuffle_xor_f32_sync(FULL, v, 16);
        v += warp::shuffle_xor_f32_sync(FULL, v, 8);
        v += warp::shuffle_xor_f32_sync(FULL, v, 4);
        v += warp::shuffle_xor_f32_sync(FULL, v, 2);
        v += warp::shuffle_xor_f32_sync(FULL, v, 1);
        v
    }

    #[inline(always)]
    fn warp_max(v: f32) -> f32 {
        let mut v = v;
        v = v.max(warp::shuffle_xor_f32_sync(FULL, v, 16));
        v = v.max(warp::shuffle_xor_f32_sync(FULL, v, 8));
        v = v.max(warp::shuffle_xor_f32_sync(FULL, v, 4));
        v = v.max(warp::shuffle_xor_f32_sync(FULL, v, 2));
        v = v.max(warp::shuffle_xor_f32_sync(FULL, v, 1));
        v
    }

    #[inline(always)]
    fn f16_to_f32(b: u16) -> f32 {
        cvt_f32_f16x2_lo(b as u32)
    }

    #[inline(always)]
    fn f32_to_f16(x: f32) -> u16 {
        cvt_f16x2_f32(x, 0.0) as u16
    }

    #[inline(always)]
    fn exp_f32(x: f32) -> f32 {
        ex2_approx_f32(x * LOG2E)
    }

    /// The depth attention of one row over the block states `x[0..8]`
    /// (`mask` bits) and the partial state `p`, queried by `qv`: scores over
    /// the unweighted RMS-normed states, softmax, the weighted sum of the
    /// normed states into `out`. `red`: [18 * 24] shared floats, `coef`: [9].
    /// Warp sums of `part[k]` for the listed `k` into `red[k * nw + warp]`.
    macro_rules! wsum_store {
        ($part:ident, $red:ident, $nw:expr, $lane:ident, $wid:ident; $($k:literal),*) => {
            $({
                let s = warp_sum($part[$k]);
                if $lane == 0 {
                    unsafe { $red[$k * $nw + $wid] = s };
                }
            })*
        };
    }

    macro_rules! depth_mix {
        ($x:ident, $p:ident, $qv:ident, $mask:expr, $red:ident, $coef:ident, $out:ident, $tid:ident) => {{
            let mask: u32 = $mask;
            let mut part = [0.0f32; 18];
                        for b in 0..8usize {
                                for j in 0..3usize {
                    part[2 * b] += $x[b][j] * $x[b][j];
                    part[2 * b + 1] += $x[b][j] * $qv[j];
                }
            }
                        for j in 0..3usize {
                part[16] += $p[j] * $p[j];
                part[17] += $p[j] * $qv[j];
            }
            let wid = $tid / 32;
            let lane = $tid % 32;
                        wsum_store!(part, $red, NWARP, lane, wid; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17);
            thread::sync_threads();
            if wid == 0 {
                let mut s = 0.0f32;
                if lane < 18 {
                    let mut i = 0usize;
                    while i < NWARP {
                        s += unsafe { $red[lane * NWARP + i] };
                        i += 1;
                    }
                }
                let st_i = if lane < 9 { lane } else { 0 };
                let ss = warp::shuffle_f32_sync(FULL, s, (2 * st_i) as u32);
                let dot = warp::shuffle_f32_sync(FULL, s, (2 * st_i + 1) as u32);
                let valid = lane < 9 && (st_i == 8 || (mask >> st_i) & 1 == 1);
                let inv = rsqrt_approx_f32(ss * INV_H + DEPTH_EPS);
                let logit = if valid { dot * inv * DEPTH_SCALE } else { f32::NEG_INFINITY };
                let m = warp_max(logit);
                let e = if valid { exp_f32(logit - m) } else { 0.0f32 };
                let den = warp_sum(e);
                if lane < 9 {
                    unsafe { $coef[lane] = div_rn_f32(e * inv, den) };
                }
            }
            thread::sync_threads();
            let mut c = [0.0f32; 9];
                        for b in 0..9usize {
                c[b] = unsafe { $coef[b] };
            }
                        for j in 0..3usize {
                let mut acc = 0.0f32;
                                for b in 0..8usize {
                    acc += c[b] * $x[b][j];
                }
                $out[j] = acc + $p[j] * c[8];
            }
        }};
    }

    /// The weighted RMS norm of the thread-held row `y` (weights `w`) into the
    /// f16 row `dst` (thread's channels). `red`: [24] shared floats.
    macro_rules! norm_f16 {
        ($y:ident, $w:ident, $eps:expr, $red:ident, $dst:expr, $tid:ident) => {{
            let mut ss = 0.0f32;
                        for j in 0..3usize {
                ss += $y[j] * $y[j];
            }
            let s = warp_sum(ss);
            if $tid % 32 == 0 {
                unsafe { $red[$tid / 32] = s };
            }
            thread::sync_threads();
            let mut tot = 0.0f32;
            let mut i = 0usize;
            while i < NWARP {
                tot += unsafe { $red[i] };
                i += 1;
            }
            let inv = rsqrt_approx_f32(tot * INV_H + $eps);
            let dst: *mut u16 = $dst;
                        for j in 0..3usize {
                unsafe { *dst.add($tid + j * NTH) = f32_to_f16($y[j] * inv * $w[j]) };
            }
        }};
    }

    /// `depth_attn` (+ the weighted RMS norm into the f16 GEMM input:
    /// Basalt's `mix_norm`) for one row and query. Grid: (T, NQ), 768 threads.
    /// Query `q = q0 + blockIdx.y` reads `queries[q]`, writes slot
    /// `out_slot0 + q` and, with `do_norm`, `xin` row `q * t_max + t` normed
    /// by `nw[q]` (`nw0..nw2`).
    #[kernel]
    #[launch_bounds(768, 1)]
    pub unsafe fn mix_norm_k(
        st: *mut f32,
        queries: *const f32,
        xin: *mut u16,
        nw0: *const u16,
        nw1: *const u16,
        nw2: *const u16,
        t_max: u32,
        block_mask: u32,
        partial_slot: u32,
        out_slot0: u32,
        q0: u32,
        do_norm: u32,
        eps: f32,
    ) {
        static mut RED: SharedArray<f32, { 18 * 24 }> = SharedArray::UNINIT;
        static mut COEF: SharedArray<f32, 9> = SharedArray::UNINIT;
        static mut RED2: SharedArray<f32, 24> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x() as usize;
        let t = thread::blockIdx_x() as usize;
        let q = q0 as usize + thread::blockIdx_y() as usize;
        let tm = t_max as usize;
        let mut qv = [0.0f32; 3];
        let mut w = [0.0f32; 3];
        let nw = if q == 0 { nw0 } else if q == 1 { nw1 } else { nw2 };
        #[unroll]
        for j in 0..3usize {
            qv[j] = unsafe { *queries.add(q * HID + tid + j * NTH) };
            if do_norm == 1 {
                w[j] = f16_to_f32(unsafe { *nw.add(tid + j * NTH) });
            }
        }
        let mut x = [[0.0f32; 3]; 8];
        #[unroll]
        for b in 0..8usize {
            if (block_mask >> b) & 1 == 1 {
                #[unroll]
                for j in 0..3usize {
                    x[b][j] = unsafe { *st.add((b * tm + t) * HID + tid + j * NTH) };
                }
            }
        }
        unsafe { dependency::wait() };
        unsafe { dependency::trigger_dependents() };
        let mut p = [0.0f32; 3];
        let prow = (partial_slot as usize * tm + t) * HID;
        #[unroll]
        for j in 0..3usize {
            p[j] = unsafe { *st.add(prow + tid + j * NTH) };
        }
        let mut y = [0.0f32; 3];
        depth_mix!(x, p, qv, block_mask, RED, COEF, y, tid);
        let orow = ((out_slot0 as usize + q) * tm + t) * HID;
        #[unroll]
        for j in 0..3usize {
            unsafe { *st.add(orow + tid + j * NTH) = y[j] };
        }
        if do_norm == 1 {
            norm_f16!(y, w, eps, RED2, unsafe { xin.add((q * tm + t) * HID) }, tid);
        }
    }

    /// The post-attention short conv + residual (`hidden_conv`), the
    /// boundary block copy, and the MLP input's depth attention (+ its norm
    /// into `xin` row `t`): Basalt's `post_attn`. Grid: (T,), 768 threads.
    ///
    /// The conv reads slot `src_slot` (the o_proj output) rows `t - lag`,
    /// or `old` rows `3 + t - lag` before the chunk, and writes `new` (the
    /// other parity). `bslot < 8` marks a boundary layer: the layer input
    /// (`h_slot`) is stored as block `bslot` (already in `block_mask`) and
    /// not added as the residual. The conv output goes to `resid_slot`, the
    /// depth attention output to `out_slot`.
    #[kernel]
    #[launch_bounds(768, 1)]
    pub unsafe fn post_attn_k(
        st: *mut f32,
        query: *const f32,
        xin: *mut u16,
        nw: *const u16,
        taps: *const f32,
        old: *const f32,
        new: *mut f32,
        t_max: u32,
        t_len: u32,
        block_mask: u32,
        bslot: u32,
        h_slot: u32,
        src_slot: u32,
        resid_slot: u32,
        out_slot: u32,
        inv_div: f32,
        do_norm: u32,
        eps: f32,
        hist: *mut f32,
    ) {
        static mut RED: SharedArray<f32, { 18 * 24 }> = SharedArray::UNINIT;
        static mut COEF: SharedArray<f32, 9> = SharedArray::UNINIT;
        static mut RED2: SharedArray<f32, 24> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x() as usize;
        let t = thread::blockIdx_x() as usize;
        let tm = t_max as usize;
        let mut qv = [0.0f32; 3];
        let mut w = [0.0f32; 3];
        let mut wl = [[0.0f32; 4]; 3];
        let mut xs = [[0.0f32; 4]; 3];
        let mut hres = [0.0f32; 3];
        let hrow = (h_slot as usize * tm + t) * HID;
        #[unroll]
        for j in 0..3usize {
            let c = tid + j * NTH;
            qv[j] = unsafe { *query.add(c) };
            if do_norm == 1 {
                w[j] = f16_to_f32(unsafe { *nw.add(c) });
            }
            #[unroll]
            for lag in 0..4usize {
                wl[j][lag] = unsafe { *taps.add(lag * HID + c) };
                if lag > t {
                    xs[j][lag] = unsafe { *old.add((3 + t - lag) * HID + c) };
                }
            }
            hres[j] = unsafe { *st.add(hrow + c) };
        }
        let mut x = [[0.0f32; 3]; 8];
        #[unroll]
        for b in 0..8usize {
            if b as u32 != bslot && (block_mask >> b) & 1 == 1 {
                #[unroll]
                for j in 0..3usize {
                    x[b][j] = unsafe { *st.add((b * tm + t) * HID + tid + j * NTH) };
                }
            }
            if b as u32 == bslot {
                #[unroll]
                for j in 0..3usize {
                    x[b][j] = hres[j];
                }
            }
        }
        unsafe { dependency::wait() };
        unsafe { dependency::trigger_dependents() };
        let srow0 = src_slot as usize * tm;
        #[unroll]
        for j in 0..3usize {
            let c = tid + j * NTH;
            #[unroll]
            for lag in 0..4usize {
                if lag <= t {
                    xs[j][lag] = unsafe { *st.add((srow0 + t - lag) * HID + c) };
                }
            }
        }
        let boundary = bslot < 8;
        let mut r = [0.0f32; 3];
        let rrow = (resid_slot as usize * tm + t) * HID;
        let tl = t_len as usize;
        #[unroll]
        for j in 0..3usize {
            let c = tid + j * NTH;
            let mut acc = 0.0f32;
            #[unroll]
            for lag in 0..4usize {
                acc += wl[j][lag] * xs[j][lag];
            }
            let mut y = (acc + xs[j][0]) * inv_div;
            if !boundary {
                y += hres[j];
            }
            r[j] = y;
            unsafe { *st.add(rrow + c) = y };
            if t + 3 >= tl {
                unsafe { *new.add((t + 3 - tl) * HID + c) = xs[j][0] };
            }
            if t == 0 && tl < 3 {
                // new[i] = old[i + tl], already in registers: xs[lag] =
                // old[3 - lag] for lag >= 1 at t == 0 (no reload after the
                // stores; selects, not a dynamic index into xs).
                #[unroll]
                for i in 0..2usize {
                    if i + tl < 3 {
                        let k = 3 - i - tl;
                        let v = if k == 1 { xs[j][1] } else if k == 2 { xs[j][2] } else { xs[j][3] };
                        unsafe { *new.add(i * HID + c) = v };
                    }
                }
            }
            if boundary {
                unsafe { *st.add((bslot as usize * tm + t) * HID + c) = hres[j] };
            }
            if !hist.is_null() {
                hist_rows!(hist, xs[j], t, c, HID);
            }
        }
        let mut y = [0.0f32; 3];
        depth_mix!(x, r, qv, block_mask, RED, COEF, y, tid);
        let orow = (out_slot as usize * tm + t) * HID;
        #[unroll]
        for j in 0..3usize {
            unsafe { *st.add(orow + tid + j * NTH) = y[j] };
        }
        if do_norm == 1 {
            norm_f16!(y, w, eps, RED2, unsafe { xin.add(t * HID) }, tid);
        }
    }

    /// `moe_combine` + the post-MLP short conv + residual: Basalt's
    /// `moe_finish`. Row `t`'s combined expert output is
    /// `sum_k w[t, k] * expert_out[pos[t, k]]`, stored to `tmp_slot` (the
    /// verify conv history reads it); the conv (rows `t - lag` recombined,
    /// `old` before the chunk) plus `resid_slot` goes to `out_slot`.
    /// Grid: (T, H / 256), 256 threads.
    #[kernel]
    #[launch_bounds(256, 1)]
    pub unsafe fn moe_finish_k(
        st: *mut f32,
        expert_out: *const f32,
        topk_w: *const f32,
        pos: *const i32,
        taps: *const f32,
        old: *const f32,
        new: *mut f32,
        t_max: u32,
        t_len: u32,
        tmp_slot: u32,
        resid_slot: u32,
        out_slot: u32,
        inv_div: f32,
        hist: *mut f32,
    ) {
        let t = thread::blockIdx_x() as usize;
        let c = thread::blockIdx_y() as usize * 256 + thread::threadIdx_x() as usize;
        let tm = t_max as usize;
        let mut wl = [0.0f32; 4];
        let mut xs = [0.0f32; 4];
        #[unroll]
        for lag in 0..4usize {
            wl[lag] = unsafe { *taps.add(lag * HID + c) };
            if lag > t {
                xs[lag] = unsafe { *old.add((3 + t - lag) * HID + c) };
            }
        }
        let res = unsafe { *st.add((resid_slot as usize * tm + t) * HID + c) };
        unsafe { dependency::wait() };
        unsafe { dependency::trigger_dependents() };
        #[unroll]
        for lag in 0..4usize {
            if lag <= t {
                let r = t - lag;
                let mut acc = 0.0f32;
                #[unroll]
                for k in 0..8usize {
                    let row = unsafe { *pos.add(r * 8 + k) } as usize;
                    let wk = unsafe { *topk_w.add(r * 8 + k) };
                    acc += unsafe { *expert_out.add(row * HID + c) } * wk;
                }
                xs[lag] = acc;
            }
        }
        let xs_old = xs;
        unsafe { *st.add((tmp_slot as usize * tm + t) * HID + c) = xs[0] };
        let mut acc = 0.0f32;
        #[unroll]
        for lag in 0..4usize {
            acc += wl[lag] * xs[lag];
        }
        let y = (acc + xs[0]) * inv_div + res;
        unsafe { *st.add((out_slot as usize * tm + t) * HID + c) = y };
        if !hist.is_null() {
            hist_rows!(hist, xs, t, c, HID);
        }
        let tl = t_len as usize;
        if t + 3 >= tl {
            unsafe { *new.add((t + 3 - tl) * HID + c) = xs[0] };
        }
        if t == 0 && tl < 3 {
            // new[i] = old[i + tl], in registers: at t == 0, xs[lag] = old[3 - lag]
            // for lag >= 1 (loaded before the wait), so no reload after the stores.
            #[unroll]
            for i in 0..2usize {
                if i + tl < 3 {
                    let k = 3 - i - tl;
                    let v = if k == 1 { xs_old[1] } else if k == 2 { xs_old[2] } else { xs_old[3] };
                    unsafe { *new.add(i * HID + c) = v };
                }
            }
        }
    }

    /// `1 + alpha * ln(max((p + 1) * inv_n_floor, 1))` (`Inkling2LoopLogScale`).
    #[inline(always)]
    fn log_scale_of(p: i32, alpha: f32, inv_n_floor: f32) -> f32 {
        let a = ((p + 1) as f32) * inv_n_floor;
        let a = if a > 1.0 { a } else { 1.0 };
        1.0 + alpha * (lg2_approx_f32(a) * core::f32::consts::LN_2)
    }

    /// `min(1, thr / (sqrt(ss) + 1e-6))` (`Inkling2LoopL2Clip`).
    #[inline(always)]
    fn l2_clip(ss: f32, thr: f32) -> f32 {
        let r = div_rn_f32(thr, sqrt_rn_f32(ss) + 1.0e-6);
        if r < 1.0 { r } else { 1.0 }
    }

    /// The f16 code of the int8 KV scale `amax / 127` and the code of `y`
    /// (`|y| <= amax`), rounded as `kv_conv_cache` with `q8 == 1`: half away
    /// from zero of the exact quotient, clamped to 127.
    #[inline(always)]
    fn q8_code(y: f32, d: f32) -> i32 {
        if !(d > 0.0) {
            return 0;
        }
        let ay = if y < 0.0 { -y } else { y };
        let ax = div_rn_f32(ay, d);
        let axc = if ax < 127.0 { ax } else { 127.0 };
        let tr = (axc as i32) as f32;
        let mut r = tr + if axc - tr >= 0.5 { 1.0 } else { 0.0 };
        if (r - 0.5) * d > ay {
            r -= 1.0;
        }
        if r < 127.0 && ay >= (r + 0.5) * d {
            r += 1.0;
        }
        let rs = if y < 0.0 { -r } else { r };
        rs as i32
    }

    /// The attention preparation of one row and KV head `g` (Basalt's
    /// `prepare`): warp 0 the head's keys, warp 1 its values (short conv,
    /// static or dynamic, L2 clip / RMS norm, into the f16 or int8 cache and
    /// the conv state), warps 2-4 its three query heads (`q_post`), warps
    /// 5-16 their relative-bias rows (`rel_table`, four warps a head).
    /// Grid: (T, 8), 544 threads. Lane `l` of a key/value warp holds
    /// channels `4l..4l+4` of the head.
    #[kernel]
    #[launch_bounds(544, 1)]
    pub unsafe fn prepare_k(
        qs: *const f32,
        q_scale: *const u16,
        rel_scale: *const u16,
        rel_proj: *const u16,
        q16: *mut u16,
        rel: *mut f32,
        pos: *const i32,
        ks: *const f32,
        vs: *const f32,
        k_wl: *const f32,
        v_wl: *const f32,
        k_old: *const f32,
        k_new: *mut f32,
        v_old: *const f32,
        v_new: *mut f32,
        kc: *mut u16,
        vc: *mut u16,
        k8: *mut i8,
        v8: *mut i8,
        ks8: *mut u16,
        vs8: *mut u16,
        // scalars
        qs_ld: u32,
        kv_ld: u32,
        dynamic: u32,
        q8: u32,
        rows16: u32,
        rows8: u32,
        ring: u32,
        t_len: u32,
        log_scale: u32,
        inv_div: f32,
        eps: f32,
        qk_thr: f32,
        rel_thr: f32,
        alpha: f32,
        inv_n_floor: f32,
        k_hist: *mut f32,
        v_hist: *mut f32,
    ) {
        let tid = thread::threadIdx_x() as usize;
        let w = tid / 32;
        let lane = tid % 32;
        let t = thread::blockIdx_x() as usize;
        let g = thread::blockIdx_y() as usize;
        let tl = t_len as usize;
        if w < 2 {
            // keys (w == 0) or values (w == 1)
            let (src, wlp, old, new) = if w == 0 { (ks, k_wl, k_old, k_new) } else { (vs, v_wl, v_old, v_new) };
            let mut wl = [[0.0f32; 4]; 4];
            let mut xs = [[0.0f32; 4]; 4];
            let c0 = g * 128 + lane * 4;
            #[unroll]
            for u in 0..4usize {
                #[unroll]
                for lag in 0..4usize {
                    wl[u][lag] = unsafe { *wlp.add(lag * 1024 + c0 + u) };
                    if lag > t {
                        xs[u][lag] = unsafe { *old.add((3 + t - lag) * 1024 + c0 + u) };
                    }
                }
            }
            unsafe { dependency::wait() };
            unsafe { dependency::trigger_dependents() };
            let ld = kv_ld as usize;
            let mut dl = [0.0f32; 4];
            if dynamic == 1 {
                #[unroll]
                for lag in 0..4usize {
                    dl[lag] = unsafe { *src.add(t * ld + 1024 + g * 4 + lag) };
                }
            }
            #[unroll]
            for u in 0..4usize {
                #[unroll]
                for lag in 0..4usize {
                    if lag <= t {
                        xs[u][lag] = unsafe { *src.add((t - lag) * ld + c0 + u) };
                    }
                }
            }
            let mut y = [0.0f32; 4];
            let mut ss = 0.0f32;
            #[unroll]
            for u in 0..4usize {
                let mut acc = 0.0f32;
                #[unroll]
                for lag in 0..4usize {
                    acc += (wl[u][lag] + dl[lag]) * xs[u][lag];
                }
                y[u] = (acc + xs[u][0]) * inv_div;
                ss += y[u] * y[u];
            }
            let ss = warp_sum(ss);
            let f = if w == 0 { l2_clip(ss, qk_thr) } else { rsqrt_approx_f32(ss * (1.0 / 128.0) + eps) };
            let p0 = unsafe { *pos } as u32;
            let row = ((p0 + t as u32) % ring) as usize;
            let mut yo = [0.0f32; 4];
            #[unroll]
            for u in 0..4usize {
                yo[u] = y[u] * f;
            }
            if q8 == 1 {
                let mut amax = 0.0f32;
                #[unroll]
                for u in 0..4usize {
                    let a = if yo[u] < 0.0 { -yo[u] } else { yo[u] };
                    amax = amax.max(a);
                }
                amax = amax.max(warp::shuffle_xor_f32_sync(FULL, amax, 8));
                amax = amax.max(warp::shuffle_xor_f32_sync(FULL, amax, 4));
                amax = amax.max(warp::shuffle_xor_f32_sync(FULL, amax, 2));
                amax = amax.max(warp::shuffle_xor_f32_sync(FULL, amax, 1));
                let d16 = f32_to_f16(div_rn_f32(amax, 127.0));
                let d = f16_to_f32(d16);
                let (codes, scales) = if w == 0 { (k8, ks8) } else { (v8, vs8) };
                let base = (g * rows8 as usize + row) * 128 + lane * 4;
                let mut packed = 0u32;
                #[unroll]
                for u in 0..4usize {
                    packed |= ((q8_code(yo[u], d) as u32) & 0xff) << (8 * u);
                }
                unsafe { *(codes.add(base) as *mut u32) = packed };
                if lane % 16 == 0 {
                    unsafe { *scales.add((g * rows8 as usize + row) * 2 + lane / 16) = d16 };
                }
            } else {
                let cache = if w == 0 { kc } else { vc };
                let base = (g * rows16 as usize + row) * 128 + lane * 4;
                let lo = cvt_f16x2_f32(yo[0], yo[1]);
                let hi = cvt_f16x2_f32(yo[2], yo[3]);
                unsafe {
                    *(cache.add(base) as *mut u32) = lo;
                    *(cache.add(base + 2) as *mut u32) = hi;
                }
            }
            let hist = if w == 0 { k_hist } else { v_hist };
            #[unroll]
            for u in 0..4usize {
                let c = c0 + u;
                if !hist.is_null() {
                    hist_rows!(hist, xs[u], t, c, 1024);
                }
                if t + 3 >= tl {
                    unsafe { *new.add((t + 3 - tl) * 1024 + c) = xs[u][0] };
                }
                if t == 0 && tl < 3 {
                    let mut i = 0usize;
                    while i < 3 - tl {
                        unsafe { *new.add(i * 1024 + c) = *old.add((i + tl) * 1024 + c) };
                        i += 1;
                    }
                }
            }
            return;
        }
        let p0 = unsafe { *pos };
        if w < 5 {
            // query head h: scale, L2 clip, log scale
            let h = g * 3 + (w - 2);
            let mut s = [0.0f32; 4];
            #[unroll]
            for u in 0..4usize {
                s[u] = f16_to_f32(unsafe { *q_scale.add(h * 128 + lane * 4 + u) });
            }
            unsafe { dependency::wait() };
            unsafe { dependency::trigger_dependents() };
            let mut y = [0.0f32; 4];
            let mut ss = 0.0f32;
            let base = t * qs_ld as usize + h * 128 + lane * 4;
            #[unroll]
            for u in 0..4usize {
                y[u] = (unsafe { *qs.add(base + u) }) * s[u];
                ss += y[u] * y[u];
            }
            let ss = warp_sum(ss);
            let mut f = l2_clip(ss, qk_thr);
            if log_scale == 1 {
                f *= log_scale_of(p0 + t as i32, alpha, inv_n_floor);
            }
            let o = (t * 24 + h) * 128 + lane * 4;
            unsafe {
                *(q16.add(o) as *mut u32) = cvt_f16x2_f32(y[0] * f, y[1] * f);
                *(q16.add(o + 2) as *mut u32) = cvt_f16x2_f32(y[2] * f, y[3] * f);
            }
            return;
        }
        if w >= 17 {
            return;
        }
        // relative-bias rows: warp 5 + 4 k + part takes head 3 g + k,
        // distances part * 256 + 2 lane + 64 i (+1), i < 4
        let k = (w - 5) / 4;
        let part = (w - 5) % 4;
        let h = g * 3 + k;
        let mut pw = [[0u32; 4]; 16];
        #[unroll]
        for j in 0..16usize {
            #[unroll]
            for i in 0..4usize {
                let d = part * 256 + 2 * lane + 64 * i;
                pw[j][i] = unsafe { *(rel_proj.add(j * 1024 + d) as *const u32) };
            }
        }
        let rs = if lane < 16 { f16_to_f32(unsafe { *rel_scale.add(h * 16 + lane) }) } else { 0.0 };
        unsafe { dependency::wait() };
        unsafe { dependency::trigger_dependents() };
        let x = if lane < 16 { (unsafe { *qs.add(t * qs_ld as usize + 3072 + h * 16 + lane) }) * rs } else { 0.0 };
        let ss = warp_sum(x * x);
        let mut f = l2_clip(ss, rel_thr);
        if log_scale == 1 {
            f *= log_scale_of(p0 + t as i32, alpha, inv_n_floor);
        }
        let yv = x * f;
        let mut yk = [0.0f32; 16];
        #[unroll]
        for j in 0..16usize {
            yk[j] = warp::shuffle_f32_sync(FULL, yv, j as u32);
        }
        let ob = (t * 24 + h) * 1024 + part * 256 + 2 * lane;
        #[unroll]
        for i in 0..4usize {
            let mut a0 = 0.0f32;
            let mut a1 = 0.0f32;
            #[unroll]
            for j in 0..16usize {
                a0 += yk[j] * cvt_f32_f16x2_lo(pw[j][i]);
                a1 += yk[j] * cvt_f32_f16x2_hi(pw[j][i]);
            }
            unsafe {
                *rel.add(ob + 64 * i) = a0;
                *rel.add(ob + 64 * i + 1) = a1;
            }
        }
    }

    /// A barrier over the `n` CTAs of a launch that share `bar` (`[count,
    /// flag]`, zero-initialized; left as found except the flag's parity).
    /// Only for grids whose CTAs can all be resident at once and whose
    /// waiting does not hold back a kernel they depend on.
    macro_rules! grid_barrier {
        ($bar:expr, $n:expr, $tid:ident) => {{
            thread::sync_threads();
            if $tid == 0 {
                let bar: *mut u32 = $bar;
                let cnt = unsafe { DeviceAtomicU32::from_ptr(bar) };
                let flag = unsafe { DeviceAtomicU32::from_ptr(bar.add(1)) };
                let f0 = flag.load(AtomicOrdering::Acquire);
                threadfence();
                let old = cnt.fetch_add(1, AtomicOrdering::AcqRel);
                if old == $n - 1 {
                    cnt.store(0, AtomicOrdering::Relaxed);
                    threadfence();
                    flag.store(f0 ^ 1, AtomicOrdering::Release);
                } else {
                    while flag.load(AtomicOrdering::Acquire) == f0 {}
                }
                threadfence();
            }
            thread::sync_threads();
        }};
    }

    /// One loop message gate (`Inkling2LoopMessageGate`) and the input norm
    /// after it, for row `t` (Basalt's controllers: down, up, blend), in one
    /// launch of 64 CTAs a row with two grid barriers. CTA `r`: rank `r` of
    /// the down projection `g = down . [rms(h) | rms(m)]`; after barrier 1,
    /// channels `36 r ..` of `y = (1 - tanh(forget . g)) h + tanh(gain . g) m`
    /// into slot `out_slot`; after barrier 2 (with `do_norm`), their weighted
    /// RMS norm into `xin` row block `blk`. Weights (the down row, the CTA's
    /// forget / gain rows) load before the PDL wait. `g64`: `[t, 64]`
    /// scratch, `part`: `[t, 64]` partial sums of squares, `bar`: `[t, 2, 2]`
    /// barrier words of this launch's stream. Grid: (64, T), 288 threads: a
    /// row's CTAs are consecutive, so they are resident together whenever
    /// 64 CTAs fit (rows wait for rows before them, never after). The
    /// engine keeps T * 64 within one wave anyway (T <= 2).
    #[kernel]
    #[launch_bounds(288, 1)]
    pub unsafe fn msg_gate_k(
        st: *mut f32,
        xin: *mut u16,
        down: *const u16,
        forget: *const f32,
        gain: *const f32,
        nw: *const u16,
        g64: *mut f32,
        part: *mut f32,
        bar: *mut u32,
        t_max: u32,
        h_slot: u32,
        m_slot: u32,
        out_slot: u32,
        blk: u32,
        down_ld: u32,
        down_half: u32,
        do_norm: u32,
        eps: f32,
    ) {
        static mut RED: SharedArray<f32, { 4 * 9 }> = SharedArray::UNINIT;
        static mut DOTS: SharedArray<f32, 72> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x() as usize;
        let r = thread::blockIdx_x() as usize;
        let t = thread::blockIdx_y() as usize;
        let tm = t_max as usize;
        let ch0 = r * 36;
        // before the wait: the weights
        let mut dh = [0.0f32; 8];
        let mut dm = [0.0f32; 8];
        let drow = r * down_ld as usize;
        #[unroll]
        for k in 0..8usize {
            let c = tid + 288 * k;
            dh[k] = f16_to_f32(unsafe { *down.add(drow + c) });
            dm[k] = f16_to_f32(unsafe { *down.add(drow + down_half as usize + c) });
        }
        // dot d = tid / 4 (forget of channel d, or gain of channel d - 36),
        // ranks 16 (tid % 4) ..
        let d = tid / 4;
        let sub = tid % 4;
        let wrow = if d < 36 { forget } else { gain };
        let ch_d = ch0 + if d < 36 { d } else { d - 36 };
        let mut wv = [0.0f32; 16];
        #[unroll]
        for k in 0..16usize {
            wv[k] = unsafe { *wrow.add(ch_d * 64 + sub * 16 + k) };
        }
        let mut nwv = 0.0f32;
        if do_norm == 1 && tid < 36 {
            nwv = f16_to_f32(unsafe { *nw.add(ch0 + tid) });
        }
        unsafe { dependency::wait() };
        unsafe { dependency::trigger_dependents() };
        // phase 1: rank r
        let hrow = (h_slot as usize * tm + t) * HID;
        let mrow = (m_slot as usize * tm + t) * HID;
        let mut p = [0.0f32; 4];
        #[unroll]
        for k in 0..8usize {
            let c = tid + 288 * k;
            let h = unsafe { *st.add(hrow + c) };
            let m = unsafe { *st.add(mrow + c) };
            p[0] += h * h;
            p[1] += m * m;
            p[2] += dh[k] * h;
            p[3] += dm[k] * m;
        }
        let wid = tid / 32;
        let lane = tid % 32;
        wsum_store!(p, RED, 9, lane, wid; 0, 1, 2, 3);
        thread::sync_threads();
        if tid == 0 {
            let mut s = [0.0f32; 4];
            #[unroll]
            for k in 0..4usize {
                let mut i = 0usize;
                while i < 9 {
                    s[k] += unsafe { RED[k * 9 + i] };
                    i += 1;
                }
            }
            let ih = rsqrt_approx_f32(s[0] * INV_H + eps);
            let im = rsqrt_approx_f32(s[1] * INV_H + eps);
            unsafe { *g64.add(t * 64 + r) = s[2] * ih + s[3] * im };
        }
        let rbar = unsafe { bar.add(t * 4) };
        grid_barrier!(rbar, 64, tid);
        // phase 2: the CTA's 36 channels
        let mut acc = 0.0f32;
        #[unroll]
        for k in 0..16usize {
            let gk = unsafe { core::ptr::read_volatile(g64.add(t * 64 + sub * 16 + k)) };
            acc += wv[k] * gk;
        }
        acc += warp::shuffle_xor_f32_sync(FULL, acc, 1);
        acc += warp::shuffle_xor_f32_sync(FULL, acc, 2);
        if sub == 0 {
            unsafe { DOTS[d] = tanh_approx_f32(acc) };
        }
        thread::sync_threads();
        let mut y = 0.0f32;
        if tid < 36 {
            let c = ch0 + tid;
            let f = unsafe { DOTS[tid] };
            let gn = unsafe { DOTS[36 + tid] };
            let h = unsafe { *st.add(hrow + c) };
            let m = unsafe { *st.add(mrow + c) };
            y = (1.0 - f) * h + gn * m;
            unsafe { *st.add((out_slot as usize * tm + t) * HID + c) = y };
        }
        if do_norm == 1 {
            // phase 3: the row's sum of squares, then the CTA's channels normed
            let s = warp_sum(y * y);
            if tid == 0 {
                unsafe { RED[0] = s };
            }
            thread::sync_threads();
            if tid == 32 {
                unsafe { *part.add(t * 64 + r) = RED[0] + s };
            }
            grid_barrier!(unsafe { rbar.add(2) }, 64, tid);
            if tid < 36 {
                let mut tot = 0.0f32;
                let mut i = 0usize;
                while i < 64 {
                    tot += unsafe { core::ptr::read_volatile(part.add(t * 64 + i)) };
                    i += 1;
                }
                let inv = rsqrt_approx_f32(tot * INV_H + eps);
                unsafe { *xin.add((blk as usize * tm + t) * HID + ch0 + tid) = f32_to_f16(y * inv * nwv) };
            }
        }
    }

    /// `msg_gate_k`'s first phase as its own launch: CTA `r` of row `t`
    /// forms rank `r` of `g = down . [rms(h) | rms(m)]` into `g64[t, r]`
    /// (the down row in registers before the PDL wait). Grid: (64, T), 288
    /// threads.
    #[kernel]
    #[launch_bounds(288, 1)]
    pub unsafe fn gate_down_k(
        st: *const f32,
        down: *const u16,
        g64: *mut f32,
        t_max: u32,
        h_slot: u32,
        m_slot: u32,
        down_ld: u32,
        down_half: u32,
        eps: f32,
    ) {
        static mut RED: SharedArray<f32, { 4 * 9 }> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x() as usize;
        let r = thread::blockIdx_x() as usize;
        let t = thread::blockIdx_y() as usize;
        let tm = t_max as usize;
        let mut dh = [0.0f32; 8];
        let mut dm = [0.0f32; 8];
        let drow = r * down_ld as usize;
        #[unroll]
        for k in 0..8usize {
            let c = tid + 288 * k;
            dh[k] = f16_to_f32(unsafe { *down.add(drow + c) });
            dm[k] = f16_to_f32(unsafe { *down.add(drow + down_half as usize + c) });
        }
        unsafe { dependency::wait() };
        unsafe { dependency::trigger_dependents() };
        let hrow = (h_slot as usize * tm + t) * HID;
        let mrow = (m_slot as usize * tm + t) * HID;
        let mut p = [0.0f32; 4];
        #[unroll]
        for k in 0..8usize {
            let c = tid + 288 * k;
            let h = unsafe { *st.add(hrow + c) };
            let m = unsafe { *st.add(mrow + c) };
            p[0] += h * h;
            p[1] += m * m;
            p[2] += dh[k] * h;
            p[3] += dm[k] * m;
        }
        let wid = tid / 32;
        let lane = tid % 32;
        wsum_store!(p, RED, 9, lane, wid; 0, 1, 2, 3);
        thread::sync_threads();
        if tid == 0 {
            let mut s = [0.0f32; 4];
            #[unroll]
            for k in 0..4usize {
                let mut i = 0usize;
                while i < 9 {
                    s[k] += unsafe { RED[k * 9 + i] };
                    i += 1;
                }
            }
            let ih = rsqrt_approx_f32(s[0] * INV_H + eps);
            let im = rsqrt_approx_f32(s[1] * INV_H + eps);
            unsafe { *g64.add(t * 64 + r) = s[2] * ih + s[3] * im };
        }
    }

    /// `msg_gate_k`'s second and third phases as their own launch: CTA `r`
    /// of row `t` blends channels `36 r ..` (`y = (1 - tanh(forget . g)) h +
    /// tanh(gain . g) m`, the forget / gain rows in registers before the PDL
    /// wait) into slot `out_slot`; with `do_norm`, the last CTA of the row
    /// to finish (counter `cnt[t]`, reset by it) norms the whole row into
    /// `xin` row block `blk` from the CTAs' partial sums of squares
    /// (`part[t, 64]`, added in a fixed order). Grid: (64, T), 288 threads.
    #[kernel]
    #[launch_bounds(288, 1)]
    pub unsafe fn gate_apply_k(
        st: *mut f32,
        xin: *mut u16,
        forget: *const f32,
        gain: *const f32,
        nw: *const u16,
        g64: *const f32,
        part: *mut f32,
        cnt: *mut u32,
        t_max: u32,
        h_slot: u32,
        m_slot: u32,
        out_slot: u32,
        blk: u32,
        do_norm: u32,
        eps: f32,
    ) {
        static mut DOTS: SharedArray<f32, 72> = SharedArray::UNINIT;
        static mut RED: SharedArray<f32, 2> = SharedArray::UNINIT;
        static mut LAST: SharedArray<u32, 1> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x() as usize;
        let r = thread::blockIdx_x() as usize;
        let t = thread::blockIdx_y() as usize;
        let tm = t_max as usize;
        let ch0 = r * 36;
        let d = tid / 4;
        let sub = tid % 4;
        let wrow = if d < 36 { forget } else { gain };
        let ch_d = ch0 + if d < 36 { d } else { d - 36 };
        let mut wv = [0.0f32; 16];
        #[unroll]
        for k in 0..16usize {
            wv[k] = unsafe { *wrow.add(ch_d * 64 + sub * 16 + k) };
        }
        let mut nwv = [0.0f32; 8];
        if do_norm == 1 {
            #[unroll]
            for k in 0..8usize {
                nwv[k] = f16_to_f32(unsafe { *nw.add(tid + 288 * k) });
            }
        }
        unsafe { dependency::wait() };
        unsafe { dependency::trigger_dependents() };
        let hrow = (h_slot as usize * tm + t) * HID;
        let mrow = (m_slot as usize * tm + t) * HID;
        let orow = (out_slot as usize * tm + t) * HID;
        let mut acc = 0.0f32;
        #[unroll]
        for k in 0..16usize {
            let gk = unsafe { *g64.add(t * 64 + sub * 16 + k) };
            acc += wv[k] * gk;
        }
        acc += warp::shuffle_xor_f32_sync(FULL, acc, 1);
        acc += warp::shuffle_xor_f32_sync(FULL, acc, 2);
        if sub == 0 {
            unsafe { DOTS[d] = super::gemv::tanh_f32(acc) };
        }
        thread::sync_threads();
        let mut y = 0.0f32;
        if tid < 36 {
            let c = ch0 + tid;
            let f = unsafe { DOTS[tid] };
            let gn = unsafe { DOTS[36 + tid] };
            let h = unsafe { *st.add(hrow + c) };
            let m = unsafe { *st.add(mrow + c) };
            y = (1.0 - f) * h + gn * m;
            unsafe { *st.add(orow + c) = y };
        }
        if do_norm != 1 {
            return;
        }
        // the CTA's 36 channels sit in warps 0 and 1 (lanes 32..36)
        let s = warp_sum(y * y);
        if tid == 32 {
            unsafe { RED[1] = s };
        }
        threadfence();
        thread::sync_threads();
        if tid == 0 {
            unsafe { *part.add(t * 64 + r) = s + RED[1] };
            threadfence();
            let ctr = unsafe { DeviceAtomicU32::from_ptr(cnt.add(t)) };
            let old = ctr.fetch_add(1, AtomicOrdering::AcqRel);
            let last = old == 63;
            if last {
                ctr.store(0, AtomicOrdering::Relaxed);
            }
            unsafe { LAST[0] = last as u32 };
        }
        thread::sync_threads();
        if unsafe { LAST[0] } == 0 {
            return;
        }
        threadfence();
        // the row's sum of squares: 64 partials in a fixed order
        let wid = tid / 32;
        let lane = tid % 32;
        if wid < 2 {
            let v = unsafe { core::ptr::read_volatile(part.add(t * 64 + wid * 32 + lane)) };
            let sw = warp_sum(v);
            if lane == 0 {
                unsafe { RED[wid] = sw };
            }
        }
        thread::sync_threads();
        let tot = unsafe { RED[0] + RED[1] };
        let inv = rsqrt_approx_f32(tot * INV_H + eps);
        let dst = unsafe { xin.add((blk as usize * tm + t) * HID) };
        #[unroll]
        for k in 0..8usize {
            let c = tid + 288 * k;
            let yv = unsafe { core::ptr::read_volatile(st.add(orow + c)) };
            unsafe { *dst.add(c) = f32_to_f16(yv * inv * nwv[k]) };
        }
    }

    /// The router GEMV (`logits = router . x`, f16 weights and input, f32
    /// sums) and `route_topk` in one launch: warp `w` of CTA `c` takes expert
    /// `8 c + w` (its weight row in registers before the PDL wait); the last
    /// CTA of a row to finish (a counter in `cnt[t]`, reset by it) ranks the
    /// 128 logits on one warp as `route_topk_warp`. Grid: (16, T), 256 threads.
    #[kernel]
    #[launch_bounds(256, 1)]
    pub unsafe fn router_k(
        idx_out: *mut i32,
        w_out: *mut f32,
        logits: *mut f32,
        router: *const u32,
        bias: *const f32,
        xin: *const u32,
        cnt: *mut u32,
        route_scale: f32,
    ) {
        static mut LAST: SharedArray<u32, 1> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x() as usize;
        let w = tid / 32;
        let lane = tid % 32;
        let c = thread::blockIdx_x() as usize;
        let t = thread::blockIdx_y() as usize;
        let e = c * 8 + w;
        let mut wr = [0u32; 36];
        #[unroll]
        for i in 0..36usize {
            wr[i] = unsafe { *router.add(e * (HID / 2) + lane + 32 * i) };
        }
        unsafe { dependency::wait() };
        unsafe { dependency::trigger_dependents() };
        let mut acc = 0.0f32;
        #[unroll]
        for i in 0..36usize {
            let xv = unsafe { *xin.add(t * (HID / 2) + lane + 32 * i) };
            acc += cvt_f32_f16x2_lo(wr[i]) * cvt_f32_f16x2_lo(xv);
            acc += cvt_f32_f16x2_hi(wr[i]) * cvt_f32_f16x2_hi(xv);
        }
        let lg = warp_sum(acc);
        if lane == 0 {
            unsafe { *logits.add(t * 128 + e) = lg };
            threadfence();
        }
        thread::sync_threads();
        if tid == 0 {
            threadfence();
            let ctr = unsafe { DeviceAtomicU32::from_ptr(cnt.add(t)) };
            let old = ctr.fetch_add(1, AtomicOrdering::AcqRel);
            let last = old == 15;
            if last {
                ctr.store(0, AtomicOrdering::Relaxed);
            }
            unsafe { LAST[0] = last as u32 };
        }
        thread::sync_threads();
        if unsafe { LAST[0] } == 0 || w != 0 {
            return;
        }
        threadfence();
        let base = t * 128 + lane * 4;
        let mut sc = [0.0f32; 4];
        let mut k = [0u32; 4];
        #[unroll]
        for j in 0..4usize {
            let l = unsafe { core::ptr::read_volatile(logits.add(base + j)) };
            let s = div_rn_f32(1.0, 1.0 + exp_f32(0.0 - l));
            sc[j] = s;
            k[j] = key(s + unsafe { *bias.add(lane * 4 + j) });
        }
        let mut my_id = 0i32;
        let mut my_w = 0.0f32;
        let mut wsum = 0.0f32;
        let mut r = 0u32;
        while r < 8 {
            let mut best = k[0];
            let mut slot = 0u32;
            if k[1] > best { best = k[1]; slot = 1; }
            if k[2] > best { best = k[2]; slot = 2; }
            if k[3] > best { best = k[3]; slot = 3; }
            let m = warp::redux_sync_max_u32(FULL, best);
            let wl = warp::ballot_sync(FULL, best == m).trailing_zeros();
            let w_local = if slot == 0 { sc[0] } else if slot == 1 { sc[1] } else if slot == 2 { sc[2] } else { sc[3] };
            let slot_w = warp::shuffle_sync(FULL, slot, wl);
            let wv = warp::shuffle_f32_sync(FULL, w_local, wl);
            if lane as u32 == wl {
                if slot == 0 { k[0] = 0; } else if slot == 1 { k[1] = 0; } else if slot == 2 { k[2] = 0; } else { k[3] = 0; }
            }
            if lane as u32 == r {
                my_id = (wl * 4 + slot_w) as i32;
                my_w = wv;
            }
            wsum += wv;
            r += 1;
        }
        if lane < 8 {
            let f = route_scale / (wsum + 1.0e-20f32);
            unsafe {
                *idx_out.add(t * 8 + lane) = my_id;
                *w_out.add(t * 8 + lane) = my_w * f;
            }
        }
    }

    /// `router_k` for this visit (CTAs 0..16) plus a guess of the next
    /// visit's experts (CTAs 16..32): the next visit's router on this
    /// visit's MLP input, its top 8 into `gidx` (Basalt's guess; the
    /// prefetch of a visit's experts into L2 reads it). Each half has its
    /// own counter, so the halves finish independently. Grid: (32, T),
    /// 256 threads. The guess writes logits to `glogits` and weights to
    /// `gw` (scratch).
    #[kernel]
    #[launch_bounds(256, 1)]
    pub unsafe fn router2_k(
        idx_out: *mut i32,
        w_out: *mut f32,
        logits: *mut f32,
        router: *const u32,
        bias: *const f32,
        cnt: *mut u32,
        gidx: *mut i32,
        gw: *mut f32,
        glogits: *mut f32,
        grouter: *const u32,
        gbias: *const f32,
        gcnt: *mut u32,
        xin: *const u32,
        route_scale: f32,
    ) {
        static mut LAST: SharedArray<u32, 1> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x() as usize;
        let w = tid / 32;
        let lane = tid % 32;
        let half = thread::blockIdx_x() as usize / 16;
        let c = thread::blockIdx_x() as usize % 16;
        let t = thread::blockIdx_y() as usize;
        let (idx_out, w_out, logits, router, bias, cnt) = if half == 0 {
            (idx_out, w_out, logits, router, bias, cnt)
        } else {
            (gidx, gw, glogits, grouter, gbias, gcnt)
        };
        let e = c * 8 + w;
        let mut wr = [0u32; 36];
        #[unroll]
        for i in 0..36usize {
            wr[i] = unsafe { *router.add(e * (HID / 2) + lane + 32 * i) };
        }
        unsafe { dependency::wait() };
        unsafe { dependency::trigger_dependents() };
        let mut acc = 0.0f32;
        #[unroll]
        for i in 0..36usize {
            let xv = unsafe { *xin.add(t * (HID / 2) + lane + 32 * i) };
            acc += cvt_f32_f16x2_lo(wr[i]) * cvt_f32_f16x2_lo(xv);
            acc += cvt_f32_f16x2_hi(wr[i]) * cvt_f32_f16x2_hi(xv);
        }
        let lg = warp_sum(acc);
        if lane == 0 {
            unsafe { *logits.add(t * 128 + e) = lg };
            threadfence();
        }
        thread::sync_threads();
        if tid == 0 {
            threadfence();
            let ctr = unsafe { DeviceAtomicU32::from_ptr(cnt.add(t)) };
            let old = ctr.fetch_add(1, AtomicOrdering::AcqRel);
            let last = old == 15;
            if last {
                ctr.store(0, AtomicOrdering::Relaxed);
            }
            unsafe { LAST[0] = last as u32 };
        }
        thread::sync_threads();
        if unsafe { LAST[0] } == 0 || w != 0 {
            return;
        }
        threadfence();
        let base = t * 128 + lane * 4;
        let mut sc = [0.0f32; 4];
        let mut k = [0u32; 4];
        #[unroll]
        for j in 0..4usize {
            let l = unsafe { core::ptr::read_volatile(logits.add(base + j)) };
            let s = div_rn_f32(1.0, 1.0 + exp_f32(0.0 - l));
            sc[j] = s;
            k[j] = key(s + unsafe { *bias.add(lane * 4 + j) });
        }
        let mut my_id = 0i32;
        let mut my_w = 0.0f32;
        let mut wsum = 0.0f32;
        let mut r = 0u32;
        while r < 8 {
            let mut best = k[0];
            let mut slot = 0u32;
            if k[1] > best { best = k[1]; slot = 1; }
            if k[2] > best { best = k[2]; slot = 2; }
            if k[3] > best { best = k[3]; slot = 3; }
            let m = warp::redux_sync_max_u32(FULL, best);
            let wl = warp::ballot_sync(FULL, best == m).trailing_zeros();
            let w_local = if slot == 0 { sc[0] } else if slot == 1 { sc[1] } else if slot == 2 { sc[2] } else { sc[3] };
            let slot_w = warp::shuffle_sync(FULL, slot, wl);
            let wv = warp::shuffle_f32_sync(FULL, w_local, wl);
            if lane as u32 == wl {
                if slot == 0 { k[0] = 0; } else if slot == 1 { k[1] = 0; } else if slot == 2 { k[2] = 0; } else { k[3] = 0; }
            }
            if lane as u32 == r {
                my_id = (wl * 4 + slot_w) as i32;
                my_w = wv;
            }
            wsum += wv;
            r += 1;
        }
        if lane < 8 {
            let f = route_scale / (wsum + 1.0e-20f32);
            unsafe {
                *idx_out.add(t * 8 + lane) = my_id;
                *w_out.add(t * 8 + lane) = my_w * f;
            }
        }
    }

    /// L2 prefetch of `n` guessed experts' weights (`gidx` `[rows, 8]`; CTA
    /// `i` takes entry `i % kpr` of row `i / kpr`; -1 = none): CTA `(i, r)`
    /// requests range `r` of that expert `e` (`base[r] + e *
    /// stride[r]`, `bytes[r]` long) in 32 KiB `cp.async.bulk.prefetch.L2`
    /// pieces, before `griddepcontrol.wait` (the guess was written several
    /// launches back), then waits and triggers so PDL stays transitive.
    /// Ranges with `bytes == 0` are skipped. Grid: (n, 4), 128 threads.
    #[kernel]
    #[launch_bounds(128, 1)]
    pub unsafe fn expert_prefetch_k(
        gidx: *const i32,
        b0: u64,
        b1: u64,
        b2: u64,
        b3: u64,
        n0: u32,
        n1: u32,
        n2: u32,
        n3: u32,
        kpr: u32,
    ) {
        let tid = thread::threadIdx_x() as u64;
        let i = thread::blockIdx_x() as usize;
        let r = thread::blockIdx_y();
        let kpr = kpr as usize;
        let e = unsafe { *gidx.add((i / kpr) * 8 + i % kpr) };
        let (base, n) = if r == 0 { (b0, n0) } else if r == 1 { (b1, n1) } else if r == 2 { (b2, n2) } else { (b3, n3) };
        if e >= 0 && n > 0 {
            let n = n as u64;
            let start = base + e as u64 * n;
            let mut o = tid * 32768;
            while o < n {
                let take = if n - o < 32768 { n - o } else { 32768 };
                unsafe {
                    ptx_asm!(
                        "cp.async.bulk.prefetch.L2.global [%0], %1;",
                        in("l") start + o,
                        in("r") take as u32,
                        clobber("memory"),
                    );
                }
                o += 128 * 32768;
            }
        }
        unsafe { dependency::wait() };
        unsafe { dependency::trigger_dependents() };
    }
}

fn main() {}
