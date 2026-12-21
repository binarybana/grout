//! The `3inst` trellis quantizer's Viterbi search (`src/glimmer/trellis_quant.rs`): blocks of 128 weights, 64 steps of two
//! weights, `2^L` edges per step.
//!
//! [`viterbi`] runs all steps of [`P`] (block, scale) problems in one CTA. The cost of an edge comes from three numbers that
//! only depend on the edge (`n0`, `n1`, and `h0 n0^2 + h1 n1^2`), so the threads decode the codebook in registers once for
//! all problems, and an edge costs each problem two FMAs, an add and a min. It keeps no backpointers: it writes the costs of all
//! states after every `STRIDE`-th step, and [`traceback`] repeats the few comparisons along the winning path.
//!
//! Units: weights divided by `scale / sqrt(85)`, so codewords are integers in `-30..=30`. With importance `h`, a step costs
//! `h0 (x0 - n0)^2 + h1 (x1 - n1)^2`; the unweighted search is `h = 1`, with the same operations.

use crate::gemv::{ldg_f32, ldg_nc_v4};
use cuda_device::convert::cvt_f16x2_f32;
use cuda_device::float::div_rn_f32;
use cuda_device::shared::cvta_generic_to_shared_u32;
use cuda_device::{DynamicSharedArray, device, kernel, launch_bounds, ptx_asm, thread, warp};

/// Problems per CTA. Shared memory holds one f32 per problem and state.
const P: usize = 20;
/// Next states per thread, all with the same predecessors.
const NS: usize = 4;
const STEPS: usize = 64;
const INF: f32 = 1.0e30;
const FULL: u32 = 0xffff_ffff;
const INV_STD: f32 = 0.108_465_23;

#[inline(always)]
fn prmt(a: u32, b: u32, sel: u32) -> u32 {
    let r: u32;
    unsafe {
        ptx_asm!("prmt.b32 %0, %1, %2, %3;", out("=r") r, in("r") a, in("r") b, in("r") sel);
    }
    r
}

#[inline(always)]
fn fmin(a: f32, b: f32) -> f32 {
    let r: f32;
    unsafe {
        ptx_asm!("min.f32 %0, %1, %2;", out("=f") r, in("f") a, in("f") b);
    }
    r
}

/// The edge's two integers as f32.
#[inline(always)]
fn decode(edge: u32) -> (f32, f32) {
    let h = edge.wrapping_mul(0x27D4_EB2D).wrapping_add(0x1656_67B1);
    // Sums of nibble pairs per byte, then of byte pairs (at most 60).
    let a = h.wrapping_sub(((h >> 4) & 0x0F0F_0F0F).wrapping_mul(15));
    let b = a.wrapping_add(a >> 8);
    // The byte as the low mantissa bits of 2^23.
    let f = |sel| f32::from_bits(prmt(b, 0x4B00_0000, sel)) - 8_388_638.0;
    (f(0x7440), f(0x7442))
}

/// Cost of an edge less the step's `h0 x0^2 + h1 x1^2`; `a = -2 h x`. Both kernels must round alike.
#[inline(always)]
fn relax(prev: f32, a: [f32; 2], n: (f32, f32), c2: f32) -> f32 {
    a[1].mul_add(n.1, a[0].mul_add(n.0, prev)) + c2
}

#[inline(always)]
fn c2(h: [f32; 2], n: (f32, f32)) -> f32 {
    (h[0] * n.0).mul_add(n.0, h[1] * n.1 * n.1)
}

/// `-2 h x` and `h0 x0^2 + h1 x1^2` of one step.
#[inline(always)]
unsafe fn step_x(w: *const f32, inv: f32, h: [f32; 2]) -> ([f32; 2], f32) {
    let x0 = unsafe { ldg_f32(w) } * inv;
    let x1 = unsafe { ldg_f32(w.add(1)) } * inv;
    let (y0, y1) = (h[0] * x0, h[1] * x1);
    ([-2.0 * y0, -2.0 * y1], y0.mul_add(x0, y1 * x1))
}

/// 16 bytes of shared memory at `addr`.
#[inline(always)]
unsafe fn lds_v4(addr: u32) -> [f32; 4] {
    let (a, b, c, d): (f32, f32, f32, f32);
    unsafe {
        ptx_asm!("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];", out("=f") a, out("=f") b, out("=f") c, out("=f") d, in("r") addr);
    }
    [a, b, c, d]
}

#[inline(always)]
unsafe fn sts_v4(addr: u32, v: [f32; 4]) {
    unsafe {
        ptx_asm!("st.shared.v4.f32 [%0], {%1, %2, %3, %4};", in("r") addr, in("f") v[0], in("f") v[1], in("f") v[2], in("f") v[3], clobber("memory"));
    }
}

#[inline(always)]
unsafe fn lds(addr: u32) -> f32 {
    let v: f32;
    unsafe {
        ptx_asm!("ld.shared.f32 %0, [%1];", out("=f") v, in("r") addr);
    }
    v
}

#[inline(always)]
unsafe fn stg_v4(p: *mut f32, v: [f32; 4]) {
    unsafe {
        ptx_asm!("st.global.v4.f32 [%0], {%1, %2, %3, %4};", in("l") p as u64, in("f") v[0], in("f") v[1], in("f") v[2], in("f") v[3], clobber("memory"));
    }
}

/// `w` `[blocks, 128]`, `inv` `[problems]` (`sqrt(85) / scale`), `h` `[128]`. Problem `q` is block
/// `q / nc`. `hist` `[problems, 64 / STRIDE, states]`. Grid: problems / P.
/// Threads: states / NS.
#[device]
unsafe fn viterbi<const L: usize, const R: usize, const STRIDE: usize>(
    cost: u32,
    hist: *mut f32,
    w: *const f32,
    inv: *const f32,
    h: *const f32,
    nb: u32,
    nc: u32,
    free_init: u32,
) {
    let states = 1usize << (L - R);
    let tid = thread::threadIdx_x() as usize;
    let st0 = tid * NS;
    let kept = st0 >> R;
    let q0 = thread::blockIdx_x() * P as u32;
    let mut wp = [w; P];
    let mut iv = [0.0f32; P];
    #[unroll]
    for j in 0..P {
        let b = (q0 + j as u32) / nc;
        let b = if b < nb { b } else { nb - 1 };
        wp[j] = unsafe { w.add(b as usize * 128) };
        iv[j] = unsafe { *inv.add(q0 as usize + j) };
    }
    let z = if free_init != 0 || tid == 0 { 0.0 } else { INF };
    let z1 = if free_init != 0 { 0.0 } else { INF };
    #[unroll]
    for s in 0..NS {
        let v = if s == 0 { z } else { z1 };
        #[unroll]
        for j in 0..P / 4 {
            unsafe { sts_v4(cost + (((st0 + s) * P + 4 * j) * 4) as u32, [v; 4]) };
        }
    }
    thread::sync_threads();
    let mut t = 0usize;
    while t < STEPS {
        let hv = unsafe { [*h.add(2 * t), *h.add(2 * t + 1)] };
        let mut a = [[0.0f32; 2]; P];
        let mut px = [0.0f32; P];
        #[unroll]
        for j in 0..P {
            (a[j], px[j]) = unsafe { step_x(wp[j].add(2 * t), iv[j], hv) };
        }
        let mut best = [[INF; P]; NS];
        let mut d = 0usize;
        while d < 1 << R {
            let cp = cost + (((d << (L - 2 * R)) | kept) * P * 4) as u32;
            let mut prev = [0.0f32; P];
            #[unroll]
            for j in 0..P / 4 {
                let v = unsafe { lds_v4(cp + 16 * j as u32) };
                prev[4 * j] = v[0];
                prev[4 * j + 1] = v[1];
                prev[4 * j + 2] = v[2];
                prev[4 * j + 3] = v[3];
            }
            #[unroll]
            for s in 0..NS {
                let n = decode(((d << (L - R)) | (st0 + s)) as u32);
                let c = c2(hv, n);
                #[unroll]
                for j in 0..P {
                    best[s][j] = fmin(best[s][j], relax(prev[j], a[j], n, c));
                }
            }
            d += 1;
        }
        thread::sync_threads();
        let keep = (t + 1) % STRIDE == 0;
        let row = (t / STRIDE) * states + st0;
        #[unroll]
        for s in 0..NS {
            #[unroll]
            for j in 0..P {
                best[s][j] += px[j];
            }
            #[unroll]
            for j in 0..P / 4 {
                let v = [best[s][4 * j], best[s][4 * j + 1], best[s][4 * j + 2], best[s][4 * j + 3]];
                unsafe { sts_v4(cost + (((st0 + s) * P + 4 * j) * 4) as u32, v) };
            }
        }
        if keep {
            #[unroll]
            for j in 0..P {
                let p = unsafe { hist.add((q0 as usize + j) * (STEPS / STRIDE) * states + row) };
                unsafe { stg_v4(p, [best[0][j], best[1][j], best[2][j], best[3][j]]) };
            }
        }
        thread::sync_threads();
        t += 1;
    }
}

/// The smallest `v` of the warp and, among equals, the smallest `id`. (sm_120 has no f32 `redux.sync`.)
#[inline(always)]
fn argmin(v: f32, id: u32) -> (f32, u32) {
    // Bits in the order of the numbers.
    let b = v.to_bits();
    let k = if b >> 31 != 0 { !b } else { b | 0x8000_0000 };
    let m = warp::redux_sync_min_u32(FULL, k);
    let id = warp::redux_sync_min_u32(FULL, if k == m { id } else { u32::MAX });
    (f32::from_bits(if m >> 31 != 0 { m ^ 0x8000_0000 } else { !m }), id)
}

#[inline(always)]
fn to_f16(v: f32) -> u16 {
    (cvt_f16x2_f32(v, 0.0) & 0xffff) as u16
}

#[inline(always)]
fn f16_f32(v: u16) -> f32 {
    cuda_device::convert::cvt_f32_f16x2_lo(v as u32)
}

/// One warp per block: the scale with the smallest error (the first of equals), the path back through `hist`, the least
/// squares scale (`refine`), and what it all reconstructs to (`recon`, may be null). `stats` `[blocks, 4]`: sums of
/// `h w^2`, `h err^2`, `err^2`, and the largest `|err|`. `row` is shared memory for one row of `hist`.
#[device]
unsafe fn traceback<const L: usize, const R: usize, const STRIDE: usize>(
    row: u32,
    syms: *mut u8,
    init: *mut i32,
    out_scale: *mut u16,
    recon: *mut u16,
    stats: *mut f32,
    hist: *const f32,
    w: *const f32,
    inv: *const f32,
    scales: *const f32,
    h: *const f32,
    nb: u32,
    nc: u32,
    free_init: u32,
    refine: u32,
) {
    let states = 1usize << (L - R);
    let deg = 1usize << R;
    let tid = thread::threadIdx_x();
    let lane = (tid % 32) as usize;
    let b = thread::blockIdx_x() * (thread::blockDim_x() / 32) + tid / 32;
    if b >= nb {
        return;
    }
    let b = b as usize;
    let w = unsafe { w.add(b * 128) };
    let rows = STEPS / STRIDE;

    let mut mse = f32::INFINITY;
    let mut q = b * nc as usize;
    let mut st = 0usize;
    let mut c = 0usize;
    while c < nc as usize {
        let qc = b * nc as usize + c;
        let last = unsafe { hist.add((qc * rows + rows - 1) * states) };
        let mut mn = f32::INFINITY;
        let mut id = 0u32;
        let mut s = lane;
        while s < states {
            let v = unsafe { *last.add(s) };
            if v < mn {
                mn = v;
                id = s as u32;
            }
            s += 32;
        }
        let (mn, id) = argmin(mn, id);
        let sc = unsafe { *scales.add(qc) };
        let e = mn * (sc * sc);
        if e < mse {
            mse = e;
            q = qc;
            st = id as usize;
        }
        c += 1;
    }
    let iv = unsafe { *inv.add(q) };
    let hq = unsafe { hist.add(q * rows * states) };

    // Each lane keeps the codewords of two steps.
    let mut kn = [(0.0f32, 0.0f32); 2];
    let mut dot_wq = 0.0f32;
    let mut dot_qq = 0.0f32;
    let mut g = rows;
    while g > 0 {
        g -= 1;
        // The costs before step `g * STRIDE`.
        let mut s = lane * 4;
        while s < states {
            let v = if g > 0 {
                let v = unsafe { ldg_nc_v4(hq.add((g - 1) * states + s) as *const u8) };
                [f32::from_bits(v[0]), f32::from_bits(v[1]), f32::from_bits(v[2]), f32::from_bits(v[3])]
            } else if free_init != 0 {
                [0.0; 4]
            } else {
                [if s == 0 { 0.0 } else { INF }, INF, INF, INF]
            };
            unsafe { sts_v4(row + 4 * s as u32, v) };
            s += 128;
        }
        warp::sync_mask(FULL);
        // Best of the edges into `st` at the group's last step; with STRIDE 2 through every edge into their tails.
        let t1 = g * STRIDE + STRIDE - 1;
        let h1 = unsafe { [*h.add(2 * t1), *h.add(2 * t1 + 1)] };
        let (a1, _) = unsafe { step_x(w.add(2 * t1), iv, h1) };
        let (h0, a0, px0) = if STRIDE == 2 {
            let h0 = unsafe { [*h.add(2 * t1 - 2), *h.add(2 * t1 - 1)] };
            let (a0, px0) = unsafe { step_x(w.add(2 * t1 - 2), iv, h0) };
            (h0, a0, px0)
        } else {
            ([0.0; 2], [0.0; 2], 0.0)
        };
        let mut bv = f32::INFINITY;
        let mut bd = 0u32;
        let mut d1 = lane;
        while d1 < deg {
            let p1 = (d1 << (L - 2 * R)) | (st >> R);
            let mut prev = INF;
            let mut dd = 0usize;
            if STRIDE == 2 {
                let mut d0 = 0usize;
                while d0 < deg {
                    let v = unsafe { lds(row + 4 * ((d0 << (L - 2 * R)) | (p1 >> R)) as u32) };
                    let n = decode(((d0 << (L - R)) | p1) as u32);
                    let v = relax(v, a0, n, c2(h0, n));
                    if v < prev {
                        prev = v;
                        dd = d0;
                    }
                    d0 += 1;
                }
                prev += px0;
            } else {
                prev = unsafe { lds(row + 4 * p1 as u32) };
            }
            let n = decode(((d1 << (L - R)) | st) as u32);
            let v = relax(prev, a1, n, c2(h1, n));
            if v < bv {
                bv = v;
                bd = (d1 * deg + dd) as u32;
            }
            d1 += 32;
        }
        let (_, best) = argmin(bv, bd);
        let ds = [best as usize / deg, best as usize % deg];
        #[unroll]
        for i in 0..STRIDE {
            let t = t1 - i;
            let edge = (ds[i] << (L - R)) | st;
            let n = decode(edge as u32);
            if lane == t % 32 {
                unsafe { *syms.add(b * STEPS + t) = (st & (deg - 1)) as u8 };
                if t < 32 {
                    kn[0] = n;
                } else {
                    kn[1] = n;
                }
            }
            let hv = unsafe { [*h.add(2 * t), *h.add(2 * t + 1)] };
            let (q0, q1) = (n.0 * INV_STD, n.1 * INV_STD);
            let (w0, w1) = unsafe { (*w.add(2 * t), *w.add(2 * t + 1)) };
            dot_wq += hv[0] * (w0 * q0) + hv[1] * (w1 * q1);
            dot_qq += hv[0] * (q0 * q0) + hv[1] * (q1 * q1);
            st = (ds[i] << (L - 2 * R)) | (st >> R);
        }
        warp::sync_mask(FULL);
    }
    let sf = if refine != 0 && dot_qq > 0.0 { div_rn_f32(dot_wq, dot_qq) } else { unsafe { *scales.add(q) } };
    let sf = to_f16(sf);
    if lane == 0 {
        unsafe {
            *init.add(b) = st as i32;
            *out_scale.add(b) = sf;
        }
    }
    let sf = f16_f32(sf);
    let mut sum = [0.0f32; 3];
    let mut top = 0.0f32;
    #[unroll]
    for i in 0..2usize {
        let t = lane + 32 * i;
        let q = [kn[i].0 * INV_STD, kn[i].1 * INV_STD];
        #[unroll]
        for e in 0..2usize {
            let j = 2 * t + e;
            let r = to_f16(q[e] * sf);
            if !recon.is_null() {
                unsafe { *recon.add(b * 128 + j) = r };
            }
            let (wv, hv) = unsafe { (*w.add(j), *h.add(j)) };
            let err = wv - f16_f32(r);
            sum[0] += hv * (wv * wv);
            sum[1] += hv * (err * err);
            sum[2] += err * err;
            let m = if err < 0.0 { -err } else { err };
            top = if m > top { m } else { top };
        }
    }
    let s = [
        warp::reduce_sum_f32(sum[0]),
        warp::reduce_sum_f32(sum[1]),
        warp::reduce_sum_f32(sum[2]),
        f32::from_bits(warp::redux_sync_max_u32(FULL, top.to_bits())),
    ];
    if lane == 0 {
        unsafe { stg_v4(stats.add(b * 4), s) };
    }
}

macro_rules! quantizer {
    ($viterbi:ident, $traceback:ident, $l:literal, $r:literal, $stride:literal, $threads:literal) => {
        #[kernel]
        #[launch_bounds($threads, 1)]
        pub unsafe fn $viterbi(hist: *mut f32, w: *const f32, inv: *const f32, h: *const f32, nb: u32, nc: u32, free_init: u32) {
            let cost = unsafe { cvta_generic_to_shared_u32(DynamicSharedArray::<u8, 16>::get_raw()) };
            unsafe { viterbi::<$l, $r, $stride>(cost, hist, w, inv, h, nb, nc, free_init) }
        }

        /// 4 warps; shared memory: one row of states each.
        #[kernel]
        pub unsafe fn $traceback(
            syms: *mut u8,
            init: *mut i32,
            out_scale: *mut u16,
            recon: *mut u16,
            stats: *mut f32,
            hist: *const f32,
            w: *const f32,
            inv: *const f32,
            scales: *const f32,
            h: *const f32,
            nb: u32,
            nc: u32,
            free_init: u32,
            refine: u32,
        ) {
            let row = unsafe { cvta_generic_to_shared_u32(DynamicSharedArray::<u8, 16>::get_raw()) } + (thread::threadIdx_x() / 32 << ($l - $r + 2));
            unsafe {
                traceback::<$l, $r, $stride>(
                    row, syms, init, out_scale, recon, stats, hist, w, inv, scales, h, nb, nc, free_init, refine,
                )
            }
        }
    };
}

quantizer!(tq_viterbi_l14_r5, tq_traceback_l14_r5, 14, 5, 2, 128);
quantizer!(tq_viterbi_l16_r6, tq_traceback_l16_r6, 16, 6, 2, 256);
quantizer!(tq_viterbi_l16_r7, tq_traceback_l16_r7, 16, 7, 1, 128);
