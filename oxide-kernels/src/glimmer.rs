//! Muse Glimmer 1.5: dense W4A16 NVFP4 projections for decode (`nr = 1`) and
//! speculative verify (`nr = 2..16`). Host side: `src/glimmer/simt_gemv.rs`.
//!
//! Weights: packed e2m1 `[m, k / 2]` (low nibble = even column), e4m3 block
//! scales `[m, k / 16]`, one f32 `g = weight_scale_2`.
//!
//! **Arithmetic** (`glm_w4_*`), per output row `r` and activation row `q`:
//! 1. `a[j] = e2m1(w[r, j]) * 2^-14 * e4m3(s[r, j / 16]) * 64` in f16, exact
//!    (6 significant bits, a multiple of 2^-18, at most 10.5);
//! 2. `acc += a * x[q]` with `mma.sync.m16n8k16` (f16 x f16, f32
//!    accumulate), over a fixed order of 16-value groups: warp `i` of the `W`
//!    that split K takes the 128-value spans `i, i + W, ...` in turn;
//! 3. the `W` partial sums added in warp order in f32;
//! 4. `y = acc * (g * 256)`, one f32 rounding.
//!
//! No rounded dequantized weight exists, and nothing in 1-4 depends on `nr`,
//! on the n-tile count, on the batch depth `NB` or on which column the row
//! sits in, only on `W`: with one `W` per weight shape, an activation row
//! gives the same bits for every `nr` (tested in `tests/glimmer_simt_gemv.rs`).
//!
//! Lane layout: lane `(gq = lane / 4, t = lane % 4)` loads 16 contiguous
//! weight bytes of two rows per 128-value span (`moe_mma.rs` explains the k
//! permutation inside an MMA). For SwiGLU the two rows are gate row `i` and
//! up row `i + m / 2`, so each lane ends up with both factors.
//!
//! PDL: weights of the first batch load before `griddepcontrol.wait`.

use crate::gemv::{FMT_NVFP4, group_sum, ldg_nc_v4, ldg_v4, pdl_launch, pdl_wait, row_dot_r, tanh_f32};
use crate::moe_mma::{e2m1_pairs, ldg_u16, scale64, x_pairs};
use cuda_device::convert::{cvt_f16x2_f32, cvt_rn_satfinite_e4m3x2_f32};
use cuda_device::float::{div_rn_f32, ex2_approx_f32, rsqrt_approx_f32};
use cuda_device::wmma::mma_m16n8k16_f32_f16;
use cuda_device::{SharedArray, device, kernel, launch_bounds, thread};

const LOG2E: f32 = 1.442_695_040_888_963_4;

/// f32 `out[q, r] = y`.
const PLAIN: u32 = 0;
/// f16 `out[q, i] = silu(y[i]) * y[i + m / 2]`.
const SWIGLU: u32 = 1;
/// f32 `out[q, r] = p1 * tanh(y * p0 / p1)`, tanh through `exp` (absolute error
/// a few 1e-7; `tanh.approx` is only good to 2^-11 relative).
const LOGITS: u32 = 2;

/// `v * sigmoid(v) * u`.
#[inline(always)]
fn swiglu(v: f32, u: f32) -> f32 {
    div_rn_f32(v, 1.0f32 + ex2_approx_f32((0.0f32 - v) * LOG2E)) * u
}

#[inline(always)]
fn to_f16(v: f32) -> u16 {
    (cvt_f16x2_f32(v, 0.0) & 0xffff) as u16
}

/// One warp of the kernel: its share of K for `R` 16-row m-tiles at once (they
/// share every activation load; `R` does not change a row's arithmetic).
#[device]
unsafe fn w4_body<const MODE: u32, const W: usize, const NTI: usize, const NB: usize, const R: usize>(
    red: *mut f32,
    out: *mut u8,
    x: *const u16,
    w: *const u8,
    s: *const u8,
    g256: f32,
    m: u32,
    k: u32,
    nr: u32,
    p0: f32,
    p1: f32,
) {
    let tid = thread::threadIdx_x() as usize;
    let wid = tid / 32;
    let lane = tid % 32;
    let gq = lane / 4;
    let t = lane % 4;
    let wi = wid % W;
    // Warp groups per CTA: blockDim / (32 W); each owns R m-tiles.
    let groups = (thread::blockDim_x() / 32) as usize / W;
    let mt = (thread::blockIdx_x() as usize * groups + wid / W) * R;
    let (ku, mu, nru) = (k as usize, m as usize, nr as usize);
    let n_ds = ku / 128;
    // First row (the gate's, for SwiGLU) and the row 8 MMA rows further.
    let (ra0, rb0, step) =
        if MODE == SWIGLU { (mt * 8 + gq, mu / 2 + mt * 8 + gq, 8) } else { (mt * 16 + gq, mt * 16 + 8 + gq, 16) };
    let limit = if MODE == SWIGLU { mu / 2 } else { mu };
    if ra0 >= limit {
        unsafe {
            pdl_wait();
            pdl_launch();
        }
        return;
    }
    let mut live = [true; R];
    let mut wa = [w; R];
    let mut wb = [w; R];
    let mut sa = [s; R];
    let mut sb = [s; R];
    #[unroll]
    for r in 0..R {
        // Past the last row: repeat the first tile, store nothing.
        live[r] = ra0 + r * step < limit;
        let o = if live[r] { r * step } else { 0 };
        wa[r] = unsafe { w.add((ra0 + o) * (ku / 2) + 16 * t) };
        wb[r] = unsafe { w.add((rb0 + o) * (ku / 2) + 16 * t) };
        sa[r] = unsafe { s.add((ra0 + o) * (ku / 16) + 2 * t) };
        sb[r] = unsafe { s.add((rb0 + o) * (ku / 16) + 2 * t) };
    }
    let mut wv = [[[[0u32; 4]; 2]; NB]; R];
    let mut sv = [[[0u32; 2]; NB]; R];
    #[unroll]
    for r in 0..R {
        #[unroll]
        for i in 0..NB {
            let ds = wi + W * i;
            if ds < n_ds {
                wv[r][i] = [unsafe { ldg_nc_v4(wa[r].add(ds * 64)) }, unsafe { ldg_nc_v4(wb[r].add(ds * 64)) }];
                sv[r][i] = [unsafe { ldg_u16(sa[r].add(ds * 8)) }, unsafe { ldg_u16(sb[r].add(ds * 8)) }];
            }
        }
    }
    unsafe {
        pdl_wait();
        pdl_launch();
    }
    let xb = unsafe { (x as *const u8).add(64 * t) };
    let mut acc = [[[0.0f32; 4]; NTI]; R];
    let mut base = wi;
    while base < n_ds {
        #[unroll]
        for i in 0..NB {
            let ds = base + W * i;
            if ds < n_ds {
                #[unroll]
                for wd in 0..4usize {
                    let mut xp = [[[0u32; 2]; 2]; NTI];
                    #[unroll]
                    for nt in 0..NTI {
                        // Columns past `nr` are zero and never stored.
                        let mut xv = [0u32; 4];
                        if nt * 8 + gq < nru {
                            xv = unsafe { ldg_v4(xb.add((nt * 8 + gq) * ku * 2 + ds * 256 + 16 * wd)) };
                        }
                        xp[nt] = x_pairs(xv);
                    }
                    #[unroll]
                    for r in 0..R {
                        let s64a = scale64(sv[r][i][0] >> (8 * (wd as u32 / 2)));
                        let s64b = scale64(sv[r][i][1] >> (8 * (wd as u32 / 2)));
                        let pa = e2m1_pairs(wv[r][i][0][wd], s64a);
                        let pb = e2m1_pairs(wv[r][i][1][wd], s64b);
                        let f0 = [pa[0], pb[0], pa[1], pb[1]];
                        let f1 = [pa[2], pb[2], pa[3], pb[3]];
                        #[unroll]
                        for nt in 0..NTI {
                            acc[r][nt] = unsafe { mma_m16n8k16_f32_f16(acc[r][nt], f0, xp[nt][0]) };
                            acc[r][nt] = unsafe { mma_m16n8k16_f32_f16(acc[r][nt], f1, xp[nt][1]) };
                        }
                    }
                }
            }
        }
        base += W * NB;
        #[unroll]
        for r in 0..R {
            #[unroll]
            for i in 0..NB {
                let ds = base + W * i;
                if ds < n_ds {
                    wv[r][i] = [unsafe { ldg_nc_v4(wa[r].add(ds * 64)) }, unsafe { ldg_nc_v4(wb[r].add(ds * 64)) }];
                    sv[r][i] = [unsafe { ldg_u16(sa[r].add(ds * 8)) }, unsafe { ldg_u16(sb[r].add(ds * 8)) }];
                }
            }
        }
    }
    if W > 1 {
        // `[group][warp - 1][m-tile][n-tile][c][lane]`.
        let g0 = (wid / W) * (W - 1);
        if wi > 0 {
            #[unroll]
            for r in 0..R {
                #[unroll]
                for nt in 0..NTI {
                    #[unroll]
                    for c in 0..4usize {
                        unsafe { *red.add(((((g0 + wi - 1) * R + r) * NTI + nt) * 4 + c) * 32 + lane) = acc[r][nt][c] };
                    }
                }
            }
        }
        thread::sync_threads();
        if wi > 0 {
            return;
        }
        let mut v = 1usize;
        while v < W {
            #[unroll]
            for r in 0..R {
                #[unroll]
                for nt in 0..NTI {
                    #[unroll]
                    for c in 0..4usize {
                        acc[r][nt][c] +=
                            unsafe { *red.add(((((g0 + v - 1) * R + r) * NTI + nt) * 4 + c) * 32 + lane) };
                    }
                }
            }
            v += 1;
        }
    }
    #[unroll]
    for r in 0..R {
        let (ra, rb) = (ra0 + r * step, rb0 + r * step);
        #[unroll]
        for nt in 0..NTI {
            #[unroll]
            for c in 0..2usize {
                let q = nt * 8 + 2 * t + c;
                if q < nru && live[r] {
                    let va = acc[r][nt][c] * g256;
                    let vb = acc[r][nt][c + 2] * g256;
                    if MODE == SWIGLU {
                        unsafe { *(out as *mut u16).add(q * limit + ra) = to_f16(swiglu(va, vb)) };
                    } else {
                        let (mut ya, mut yb) = (va, vb);
                        if MODE == LOGITS {
                            ya = p1 * tanh_f32(div_rn_f32(va * p0, p1));
                            yb = p1 * tanh_f32(div_rn_f32(vb * p0, p1));
                        }
                        unsafe { *(out as *mut f32).add(q * mu + ra) = ya };
                        if rb < mu {
                            unsafe { *(out as *mut f32).add(q * mu + rb) = yb };
                        }
                    }
                }
            }
        }
    }
}

/// Shared-memory m-tiles per CTA supported for `W > 1` (blockDim <= 256).
macro_rules! w4_variant {
    ($name:ident, $mode:expr, $w:literal, $nti:literal, $nb:literal) => {
        w4_variant!($name, $mode, $w, $nti, $nb, 1);
    };
    ($name:ident, $mode:expr, $w:literal, $nti:literal, $nb:literal, $r:literal) => {
        #[kernel]
        pub unsafe fn $name(
            out: *mut u8,
            x: *const u16,
            w: *const u8,
            s: *const u8,
            g256: f32,
            m: u32,
            k: u32,
            nr: u32,
            p0: f32,
            p1: f32,
        ) {
            static mut RED: SharedArray<f32, { (8 / $w) * ($w - 1) * $r * $nti * 4 * 32 + 1 }> = SharedArray::UNINIT;
            let red = unsafe { SharedArray::as_raw_mut_ptr(&raw mut RED) };
            unsafe { w4_body::<{ $mode }, $w, $nti, $nb, $r>(red, out, x, w, s, g256, m, k, nr, p0, p1) }
        }
    };
}

// The engine's kernels (`simt_gemv::geometry`).
w4_variant!(glm_w4_plain_w4_n1_b2, PLAIN, 4, 1, 2);
w4_variant!(glm_w4_plain_w4_n2_b2, PLAIN, 4, 2, 2);
w4_variant!(glm_w4_plain_w4_n2_b2_r2, PLAIN, 4, 2, 2, 2);
w4_variant!(glm_w4_swiglu_w8_n1_b2, SWIGLU, 8, 1, 2);
w4_variant!(glm_w4_swiglu_w8_n2_b1_r2, SWIGLU, 8, 2, 1, 2);
w4_variant!(glm_w4_logits_w4_n1_b4, LOGITS, 4, 1, 4);
w4_variant!(glm_w4_logits_w4_n2_b2, LOGITS, 4, 2, 2);
// The drafter's (`dflash.rs`, launched by name; no cross-`nr` identity needed).
w4_variant!(glm_w4_plain_w4_n1_b4, PLAIN, 4, 1, 4);
w4_variant!(glm_w4_plain_w4_n2_b4, PLAIN, 4, 2, 4);
w4_variant!(glm_w4_plain_w1_n1_b4, PLAIN, 1, 1, 4);
w4_variant!(glm_w4_plain_w1_n2_b4, PLAIN, 1, 2, 4);
w4_variant!(glm_w4_swiglu_w1_n1_b4, SWIGLU, 1, 1, 4);
w4_variant!(glm_w4_swiglu_w1_n2_b4, SWIGLU, 1, 2, 4);
// Plain forms of the SwiGLU geometry, for the microbenchmark.
w4_variant!(glm_w4_plain_w8_n1_b2, PLAIN, 8, 1, 2);
w4_variant!(glm_w4_plain_w8_n2_b1_r2, PLAIN, 8, 2, 1, 2);

// ---- SIMT FMA comparators (one activation row per launch, or MR rows) ------

/// `R` weight rows per group of `LPR` lanes, one activation row (`row_dot_r`).
#[device]
unsafe fn fma_body<const LPR: u32, const NB: usize, const R: usize>(
    out: *mut f32,
    x: *const u16,
    w: *const u8,
    s: *const u8,
    g: f32,
    m: u32,
    k: u32,
) {
    let tid = thread::threadIdx_x();
    let lane = tid % 32;
    let groups = thread::blockDim_x() / LPR;
    let row = ((thread::blockIdx_x() * groups + tid / LPR) * R as u32) as usize;
    let (ku, mu) = (k as usize, m as usize);
    let r0 = if row + R <= mu { row } else { mu - R };
    let acc = unsafe {
        row_dot_r::<FMT_NVFP4, LPR, NB, R, true>(
            w.add(r0 * (ku / 2)),
            ku / 2,
            s.add(r0 * (ku / 16)),
            ku / 16,
            x as *const u8,
            lane % LPR,
            k / (32 * LPR),
        )
    };
    #[unroll]
    for r in 0..R {
        let v = group_sum::<LPR>(acc[r]) * g;
        if lane % LPR == 0 {
            unsafe { *out.add(r0 + r) = v };
        }
    }
}

macro_rules! fma_variant {
    ($name:ident, $lpr:literal, $nb:literal, $r:literal) => {
        #[kernel]
        pub unsafe fn $name(
            out: *mut f32,
            x: *const u16,
            w: *const u8,
            s: *const u8,
            g256: f32,
            m: u32,
            k: u32,
            _nr: u32,
            _p0: f32,
            _p1: f32,
        ) {
            unsafe { fma_body::<$lpr, $nb, $r>(out, x, w, s, g256 * 0.00390625f32, m, k) }
        }
    };
}

fma_variant!(glm_fma_l16_b4_r1, 16, 4, 1);
fma_variant!(glm_fma_l16_b8_r2, 16, 8, 2);

/// One weight row per 16 lanes, `nr <= MR` activation rows.
#[device]
unsafe fn fma_rows_body<const NB: usize, const MR: usize>(
    out: *mut f32,
    x: *const u16,
    w: *const u8,
    s: *const u8,
    g: f32,
    m: u32,
    k: u32,
    nr: u32,
) {
    use crate::gemv::dot_e2m1x8;
    use cuda_device::convert::{cvt_f32x2_f16x2, cvt_rn_f16x2_e4m3x2};
    let tid = thread::threadIdx_x();
    let sub = tid as usize % 16;
    let row = (thread::blockIdx_x() * (thread::blockDim_x() / 16) + tid / 16) as usize;
    let (ku, mu) = (k as usize, m as usize);
    let r = if row < mu { row } else { mu - 1 };
    let (wrow, srow) = unsafe { (w.add(r * (ku / 2)), s.add(r * (ku / 16))) };
    let n_it = ku / 512;
    let mut acc = [0.0f32; MR];
    let mut base = 0usize;
    let mut first = true;
    while base < n_it {
        let mut wv = [[0u32; 4]; NB];
        let mut sv = [0u32; NB];
        #[unroll]
        for j in 0..NB {
            if base + j < n_it {
                let c = (base + j) * 16 + sub;
                wv[j] = unsafe { ldg_nc_v4(wrow.add(c * 16)) };
                sv[j] = unsafe { ldg_u16(srow.add(c * 2)) };
            }
        }
        if first {
            unsafe {
                pdl_wait();
                pdl_launch();
            }
            first = false;
        }
        #[unroll]
        for j in 0..NB {
            if base + j < n_it {
                let c = (base + j) * 16 + sub;
                let (s0, s1) = cvt_f32x2_f16x2(cvt_rn_f16x2_e4m3x2(sv[j] as u16));
                #[unroll]
                for q in 0..MR {
                    if q < nr as usize {
                        let xp = unsafe { (x as *const u8).add(q * ku * 2 + c * 64) };
                        let d0 = dot_e2m1x8(wv[j][0], unsafe { ldg_v4(xp) }, 0.0);
                        let d0 = dot_e2m1x8(wv[j][1], unsafe { ldg_v4(xp.add(16)) }, d0);
                        let d1 = dot_e2m1x8(wv[j][2], unsafe { ldg_v4(xp.add(32)) }, 0.0);
                        let d1 = dot_e2m1x8(wv[j][3], unsafe { ldg_v4(xp.add(48)) }, d1);
                        acc[q] = d0.mul_add(s0, acc[q]);
                        acc[q] = d1.mul_add(s1, acc[q]);
                    }
                }
            }
        }
        base += NB;
    }
    #[unroll]
    for q in 0..MR {
        if q < nr as usize {
            let v = group_sum::<16>(acc[q]) * 16384.0f32 * g;
            if sub == q % 16 && row < mu {
                unsafe { *out.add(q * mu + row) = v };
            }
        }
    }
}

macro_rules! fma_rows_variant {
    ($name:ident, $nb:literal, $mr:literal) => {
        #[kernel]
        pub unsafe fn $name(
            out: *mut f32,
            x: *const u16,
            w: *const u8,
            s: *const u8,
            g256: f32,
            m: u32,
            k: u32,
            nr: u32,
            _p0: f32,
            _p1: f32,
        ) {
            unsafe { fma_rows_body::<$nb, $mr>(out, x, w, s, g256 * 0.00390625f32, m, k, nr) }
        }
    };
}

fma_rows_variant!(glm_fma_rows_b2_m8, 2, 8);

// ---- Decode glue: sandwich norms around the residual ------------------------

/// Channels of the residual stream, and the lanes one row is spread over.
const HID: usize = 6656;
const GLUE_LANES: usize = HID / 8;
const GLUE_WARPS: usize = GLUE_LANES / 32;

/// `sum_i v[i]^2` over the CTA's `HID` channels (8 per lane): per lane in
/// channel order, then the warp's shuffle sum, then the warps in order.
#[device]
unsafe fn row_ss(v: &[f32; 8], red: *mut f32, tid: usize) -> f32 {
    let mut ss = 0.0f32;
    #[unroll]
    for j in 0..8usize {
        ss = v[j].mul_add(v[j], ss);
    }
    let ss = group_sum::<32>(ss);
    if tid % 32 == 0 {
        unsafe { *red.add(tid / 32) = ss };
    }
    thread::sync_threads();
    let mut tot = 0.0f32;
    let mut i = 0usize;
    while i < GLUE_WARPS {
        tot += unsafe { *red.add(i) };
        i += 1;
    }
    tot
}

#[inline(always)]
unsafe fn ldg_f32x8(p: *const f32) -> [f32; 8] {
    let a = unsafe { ldg_v4(p as *const u8) };
    let b = unsafe { ldg_v4((p as *const u8).add(16)) };
    [
        f32::from_bits(a[0]),
        f32::from_bits(a[1]),
        f32::from_bits(a[2]),
        f32::from_bits(a[3]),
        f32::from_bits(b[0]),
        f32::from_bits(b[1]),
        f32::from_bits(b[2]),
        f32::from_bits(b[3]),
    ]
}

/// For row `q = blockIdx.x` (all in f32):
/// `h[q] += y[q] * rsqrt(mean(y[q]^2) + eps_post) * w_post` (skipped when
/// `y` is null), then
/// `u[q] = f16(h[q] * rsqrt(mean(h[q]^2) + eps_next) * w_next)`.
/// `w_*` are the effective norm weights (`+1` folded in). One CTA per row, so
/// a row's result does not depend on the number of rows. Grid: (nr,), 832
/// threads. PDL: `h` and the weights load before the wait, so `h` must not
/// be written by the kernel launched immediately before this one.
#[kernel]
#[launch_bounds(832, 1)]
pub unsafe fn glm_glue_k(
    h: *mut f32,
    u: *mut u16,
    y: *const f32,
    w_post: *const f32,
    w_next: *const f32,
    eps_post: f32,
    eps_next: f32,
) {
    static mut RED: SharedArray<f32, GLUE_WARPS> = SharedArray::UNINIT;
    static mut RED2: SharedArray<f32, GLUE_WARPS> = SharedArray::UNINIT;
    const INV_N: f32 = 1.0 / HID as f32;
    let tid = thread::threadIdx_x() as usize;
    let off = thread::blockIdx_x() as usize * HID + tid * 8;
    let hp = unsafe { h.add(off) };
    let wn = unsafe { ldg_f32x8(w_next.add(tid * 8)) };
    let has_y = !y.is_null();
    let mut hv = unsafe { ldg_f32x8(hp) };
    let mut wp = [0.0f32; 8];
    if has_y {
        wp = unsafe { ldg_f32x8(w_post.add(tid * 8)) };
    }
    unsafe {
        pdl_wait();
        pdl_launch();
    }
    if has_y {
        let yv = unsafe { ldg_f32x8(y.add(off)) };
        let red = unsafe { SharedArray::as_raw_mut_ptr(&raw mut RED) };
        let tot = unsafe { row_ss(&yv, red, tid) };
        let inv = rsqrt_approx_f32(tot * INV_N + eps_post);
        #[unroll]
        for j in 0..8usize {
            hv[j] += yv[j] * inv * wp[j];
            unsafe { *hp.add(j) = hv[j] };
        }
    }
    let red2 = unsafe { SharedArray::as_raw_mut_ptr(&raw mut RED2) };
    let tot = unsafe { row_ss(&hv, red2, tid) };
    let inv = rsqrt_approx_f32(tot * INV_N + eps_next);
    let up = unsafe { u.add(off) };
    #[unroll]
    for j in 0..8usize {
        unsafe { *up.add(j) = to_f16(hv[j] * inv * wn[j]) };
    }
}

// ---- Packed 3inst trellis MMA GEMV -----------------------------------------
//
// Weights: tiles of 8 rows x 128 columns, `64 R + 32` bytes each, `[m / 8, k / 128]` (`pack_tile` in
// `src/glimmer/trellis.rs`). An element is `(v - 30) / sqrt(85) * scale`, with `v` a nibble sum of a hash of the
// `L`-bit window of the symbol stream that ends at its step.
//
// Arithmetic, per output row and activation row:
// 1. for each 128-value span `acc = sum (v - 30) x` by `mma.sync.m16n8k16`: exact f16 integers, f32 accumulate from 0;
// 2. the spans `i, i + W, ...` of warp `i`: `sum = fma(acc, scale, sum)` in f32;
// 3. the `W` partial sums added in warp order, then `y = sum * f32(1 / sqrt(85))`.
// As for `glm_w4_*`, only `W` can change a row's bits.
//
// The decode is most of the instructions at `nr <= 8`, hence integers without the scale (no f16 multiply per pair) and 9
// instructions per pair.

const INV_SQRT_85: f32 = 0.108_465_23;

#[inline(always)]
fn shf_r_wrap(lo: u32, hi: u32, shift: u32) -> u32 {
    let r: u32;
    unsafe {
        cuda_device::ptx_asm!("shf.r.wrap.b32 %0, %1, %2, %3;", out("=r") r, in("r") lo, in("r") hi, in("r") shift);
    }
    r
}

#[inline(always)]
pub(crate) fn shfl_idx_u32(v: u32, src: u32) -> u32 {
    let r: u32;
    unsafe {
        cuda_device::ptx_asm!("shfl.sync.idx.b32 %0, %1, %2, 31, 0xffffffff;", out("=r") r, in("r") v, in("r") src);
    }
    r
}

#[inline(always)]
fn hsub2_t3(a: u32, b: u32) -> u32 {
    let r: u32;
    unsafe {
        cuda_device::ptx_asm!("sub.rn.f16x2 %0, %1, %2;", out("=r") r, in("r") a, in("r") b);
    }
    r
}

#[inline(always)]
pub(crate) fn extract_edge<const L: usize, const RBITS: usize>(n: &[u32; 4], k_in_lane: usize) -> u32 {
    let off = (15 - k_in_lane) * RBITS;
    let wi = off / 32;
    let bi = (off % 32) as u32;
    let lo = n[wi];
    let hi = if wi + 1 < 4 { n[wi + 1] } else { 0 };
    shf_r_wrap(lo, hi, bi) & ((1u32 << L) - 1)
}

// Predicated weight loads: no branch, so the loop stays convergent. Without `ok` the result is arbitrary, for
// `ld_z` 0.
#[inline(always)]
unsafe fn ld_v2(p: u64, ok: u32) -> [u32; 2] {
    let (a, b): (u32, u32);
    unsafe {
        cuda_device::ptx_asm!("{{ .reg .pred q; setp.ne.b32 q, %3, 0; @q ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2]; }}", out("=r") a, out("=r") b, in("l") p, in("r") ok);
    }
    [a, b]
}
#[inline(always)]
unsafe fn ld_u32(p: u64, ok: u32) -> u32 {
    let a: u32;
    unsafe {
        cuda_device::ptx_asm!("{{ .reg .pred q; setp.ne.b32 q, %2, 0; @q ld.global.nc.L1::no_allocate.u32 %0, [%1]; }}", out("=r") a, in("l") p, in("r") ok);
    }
    a
}
#[inline(always)]
unsafe fn ld_u16(p: u64, ok: u32) -> u32 {
    let a: u32;
    unsafe {
        cuda_device::ptx_asm!("{{ .reg .pred q; setp.ne.b32 q, %2, 0; @q ld.global.nc.L1::no_allocate.u16 %0, [%1]; }}", out("=r") a, in("l") p, in("r") ok);
    }
    a
}
#[inline(always)]
unsafe fn ld_z(p: u64, ok: u32) -> u32 {
    let a: u32;
    unsafe {
        cuda_device::ptx_asm!("{{ .reg .pred q; setp.ne.b32 q, %2, 0; mov.b32 %0, 0; @q ld.global.nc.L1::no_allocate.u32 %0, [%1]; }}", out("=r") a, in("l") p, in("r") ok);
    }
    a
}

/// Lane pointers into one tile row: `[8 l, 4 l, 2 l, 4 gq]` past the starts of the tile's regions.
#[inline(always)]
pub(crate) fn t3_ptrs<const RBITS: usize>(tile: u64, lane: u64) -> [u64; 4] {
    [tile + 8 * lane, tile + 256 + 4 * lane, tile + 128 * (RBITS as u64 / 2) + 2 * lane, tile + 64 * RBITS as u64 + 4 * (lane / 4)]
}

/// Lane's words `[a, b, e, h, z]` of one block of 8 rows.
#[inline(always)]
pub(crate) unsafe fn t3_load<const RBITS: usize>(p: &[u64; 4], off: u64, ok: u32) -> [u32; 5] {
    unsafe {
        let [a, b] = ld_v2(p[0] + off, ok);
        let e = if RBITS >= 6 { ld_u32(p[1] + off, ok) } else { 0 };
        let h = if RBITS % 2 == 1 { ld_u16(p[2] + off, ok) } else { 0 };
        let z = ld_z(p[3] + off, ok);
        [a, b, e, h, z]
    }
}

/// The lane's `16 R + L - R` bits, and the block scale. The bits above its own are the next lane's lowest
/// (`next`: its first word), or for a row's last lane the initial state.
#[inline(always)]
pub(crate) fn t3_window<const RBITS: usize>(q: [u32; 5], next: u32, last: bool) -> ([u32; 4], f32) {
    let [a, b, e, h, z] = q;
    let up = if last { z } else { next };
    let w = match RBITS {
        5 => [a, b, h | up << 16, 0],
        6 => [a, b, e, up],
        _ => [a, b, e, h | up << 16],
    };
    (w, cuda_device::convert::cvt_f32_f16x2_lo(z >> 16))
}

/// `3inst` codebook: f16 pair of integers in `-30..=30`, the nibble sums of the hash's halves less 30.
/// `bytes` is `0x00FF_00FF`.
#[inline(always)]
pub(crate) fn decode_3inst_int(edge: u32, bytes: u32) -> u32 {
    let h = edge.wrapping_mul(0x27D4_EB2D).wrapping_add(0x1656_67B1);
    // (h & m) + ((h >> 4) & m), then the byte pairs: at most 60, no carries.
    let a = h.wrapping_sub(((h >> 4) & 0x0F0F_0F0F).wrapping_mul(15));
    let b = a.wrapping_add(a >> 8) & bytes;
    hsub2_t3(b | 0x6400_6400, 0x641E_641E)
}

/// The lane's 16 activations of one 128-value span at `p + off`, per n-tile (`xrow8` bytes apart): `[wd][nt]` is elements
/// `4 wd ..`. Columns past `nr` are zero and never stored; nothing loads without `ok`.
#[device]
unsafe fn t3_x<const NTI: usize>(p: u64, off: usize, xrow8: u64, gq: usize, nr: usize, ok: bool) -> [[[u32; 4]; NTI]; 4] {
    let mut x = [[[0u32; 4]; NTI]; 4];
    #[unroll]
    for wd in 0..4usize {
        #[unroll]
        for nt in 0..NTI {
            if nt * 8 + gq < nr && ok {
                x[wd][nt] = unsafe { ldg_v4((p + nt as u64 * xrow8 + (off + 16 * wd) as u64) as *const u8) };
            }
        }
    }
    x
}

/// One warp of the kernel: its share of k for `RM` 16-row m-tiles, with `NB` blocks loaded ahead (`NB` divides `RM`). The
/// `RM` tiles of one k share its activations in registers. `KF` ("k first"): the activations also load one k ahead, and
/// every 4 of them go through all tiles before the next 4; else one tile after the other. A row's bits are the same.
#[device]
unsafe fn trellis_body<
    const MODE: u32,
    const W: usize,
    const NTI: usize,
    const NB: usize,
    const RM: usize,
    const KF: bool,
    const L: usize,
    const RBITS: usize,
>(
    red: *mut f32,
    out: *mut u8,
    x: *const u16,
    w: *const u8,
    m: u32,
    k: u32,
    nr: u32,
) {
    let tid = thread::threadIdx_x() as usize;
    let wid = tid / 32;
    let lane = tid % 32;
    let gq = lane / 4;
    let t = lane % 4;
    let wi = wid % W;
    let groups = (thread::blockDim_x() / 32) as usize / W;
    let mt = (thread::blockIdx_x() as usize * groups + wid / W) * RM;
    let (ku, mu, nru) = (k as usize, m as usize, nr as usize);
    let n_ds = k / 128;
    // Bytes of one block of 8 rows.
    let tb = 64 * RBITS as u64 + 32;
    let row8 = n_ds as u64 * tb;
    let (ra0, rb0, step) =
        if MODE == SWIGLU { (mt * 8 + gq, mu / 2 + mt * 8 + gq, 8) } else { (mt * 16 + gq, mt * 16 + 8 + gq, 16) };
    let limit = if MODE == SWIGLU { mu / 2 } else { mu };
    let span = W as u64 * tb;
    let mut live = [true; RM];
    #[unroll]
    for r in 0..RM {
        live[r] = ra0 + r * step < limit;
    }
    let mut pa = t3_ptrs::<RBITS>(w as u64 + (ra0 / 8) as u64 * row8 + wi as u64 * tb, lane as u64);
    let mut pb = t3_ptrs::<RBITS>(w as u64 + (rb0 / 8) as u64 * row8 + wi as u64 * tb, lane as u64);
    // The order of a warp's blocks: the `RM` tiles of one k, then the next k.
    let tile = (step / 8) as u64 * row8;
    let mut qv = [[[0u32; 5]; 2]; NB];
    #[unroll]
    for j in 0..NB {
        let ok = (wi + W * (j / RM) < n_ds as usize && live[j % RM]) as u32;
        let off = (j / RM) as u64 * span + (j % RM) as u64 * tile;
        qv[j] = unsafe { [t3_load::<RBITS>(&pa, off, ok), t3_load::<RBITS>(&pb, off, ok)] };
    }
    unsafe {
        pdl_wait();
        pdl_launch();
    }
    // `0x00FF_00FF`, opaque to ptxas: it would otherwise materialize it once per decode.
    let bytes = 0x00FF_00FF ^ (nr >> 31);
    // Lane `t` decodes steps `16 (3 - t) ..`, i.e. elements `32 (3 - t) ..`.
    let mut xb = x as u64 + 64 * (3 - t as u64) + gq as u64 * ku as u64 * 2 + wi as u64 * 256;
    let xrow8 = ku as u64 * 16;
    let mut acc = [[[0.0f32; 4]; NTI]; RM];
    // The same trip count for every warp keeps the loop convergent; blocks past the end have scale 0.
    let rounds = n_ds.div_ceil(W as u32);
    let mut it = 0u32;
    let mut ds = wi as u32;
    // Carried across the loop's back edge, or ptxas would sink each load to its use.
    let mut xn = [[[0u32; 4]; NTI]; 4];
    if KF {
        xn = unsafe { t3_x::<NTI>(xb, 0, xrow8, gq, nru, ds < n_ds) };
    }
    while it < rounds {
        let mut xv = xn;
        if KF {
            xn = unsafe { t3_x::<NTI>(xb, W * 256, xrow8, gq, nru, ds + (W as u32) < n_ds) };
        } else {
            xv = unsafe { t3_x::<NTI>(xb, 0, xrow8, gq, nru, ds < n_ds) };
        }
        let mut n = [[[0u32; 4]; 2]; RM];
        let mut sc = [[0.0f32; 2]; RM];
        let mut blk = [[[0.0f32; 4]; NTI]; RM];
        #[unroll]
        for i in 0..6 * RM {
            // Stage 0 of a tile takes its block and refills the slot, 1..=4 multiply, 5 adds it up.
            let (r, stage) = if KF { (i % RM, i / RM) } else { (i / 6, i % 6) };
            if stage == 0 {
                let q = qv[r % NB];
                (n[r][0], sc[r][0]) = t3_window::<RBITS>(q[0], shfl_idx_u32(q[0][0], (lane as u32 + 1) & 31), t == 3);
                (n[r][1], sc[r][1]) = t3_window::<RBITS>(q[1], shfl_idx_u32(q[1][0], (lane as u32 + 1) & 31), t == 3);
                // ptxas moves these loads to the end of the iteration, so each iteration's blocks load as one batch.
                let (un, rn) = ((r + NB) / RM, (r + NB) % RM);
                let ok = (ds + ((W * un) as u32) < n_ds && live[rn]) as u32;
                let off = un as u64 * span + rn as u64 * tile;
                qv[r % NB] = unsafe { [t3_load::<RBITS>(&pa, off, ok), t3_load::<RBITS>(&pb, off, ok)] };
            } else if stage <= 4 {
                let wd = stage - 1;
                #[unroll]
                for h in 0..2usize {
                    let k0 = wd * 4 + 2 * h;
                    let d = |n: &[u32; 4], k: usize| decode_3inst_int(extract_edge::<L, RBITS>(n, k), bytes);
                    let f = [d(&n[r][0], k0), d(&n[r][1], k0), d(&n[r][0], k0 + 1), d(&n[r][1], k0 + 1)];
                    #[unroll]
                    for nt in 0..NTI {
                        blk[r][nt] = unsafe { mma_m16n8k16_f32_f16(blk[r][nt], f, [xv[wd][nt][2 * h], xv[wd][nt][2 * h + 1]]) };
                    }
                }
            } else {
                #[unroll]
                for nt in 0..NTI {
                    #[unroll]
                    for c in 0..4usize {
                        acc[r][nt][c] = blk[r][nt][c].mul_add(sc[r][c / 2], acc[r][nt][c]);
                    }
                }
            }
        }
        #[unroll]
        for j in 0..4usize {
            pa[j] += span;
            pb[j] += span;
        }
        xb += W as u64 * 256;
        ds += W as u32;
        it += 1;
    }
    if W > 1 {
        let g0 = (wid / W) * (W - 1);
        if wi > 0 {
            #[unroll]
            for r in 0..RM {
                #[unroll]
                for nt in 0..NTI {
                    #[unroll]
                    for c in 0..4usize {
                        unsafe { *red.add(((((g0 + wi - 1) * RM + r) * NTI + nt) * 4 + c) * 32 + lane) = acc[r][nt][c] };
                    }
                }
            }
        }
        thread::sync_threads();
        if wi > 0 {
            return;
        }
        let mut v = 1usize;
        while v < W {
            #[unroll]
            for r in 0..RM {
                #[unroll]
                for nt in 0..NTI {
                    #[unroll]
                    for c in 0..4usize {
                        acc[r][nt][c] +=
                            unsafe { *red.add(((((g0 + v - 1) * RM + r) * NTI + nt) * 4 + c) * 32 + lane) };
                    }
                }
            }
            v += 1;
        }
    }
    #[unroll]
    for r in 0..RM {
        let (ra, rb) = (ra0 + r * step, rb0 + r * step);
        #[unroll]
        for nt in 0..NTI {
            #[unroll]
            for c in 0..2usize {
                let q = nt * 8 + 2 * t + c;
                if q < nru && live[r] {
                    let va = acc[r][nt][c] * INV_SQRT_85;
                    let vb = acc[r][nt][c + 2] * INV_SQRT_85;
                    if MODE == SWIGLU {
                        unsafe { *(out as *mut u16).add(q * limit + ra) = to_f16(swiglu(va, vb)) };
                    } else {
                        unsafe { *(out as *mut f32).add(q * mu + ra) = va };
                        if rb < mu {
                            unsafe { *(out as *mut f32).add(q * mu + rb) = vb };
                        }
                    }
                }
            }
        }
    }
}

macro_rules! t3_variant {
    ($name:ident, $mode:expr, $w:literal, $warps:literal, $nti:literal, $nb:literal, $rm:literal, $kf:literal, $l:literal, $rbits:literal) => {
        #[kernel]
        pub unsafe fn $name(out: *mut u8, x: *const u16, w: *const u32, m: u32, k: u32, nr: u32) {
            static mut RED: SharedArray<f32, { ($warps / $w) * ($w - 1) * $rm * $nti * 4 * 32 + 1 }> = SharedArray::UNINIT;
            let red = unsafe { SharedArray::as_raw_mut_ptr(&raw mut RED) };
            unsafe { trellis_body::<{ $mode }, $w, $nti, $nb, $rm, $kf, $l, $rbits>(red, out, x, w as *const u8, m, k, nr) }
        }
    };
}

// Per format: (epilogue, W, warps per CTA at most, n-tiles, NB, RM, KF), as `PackedTrellisWeight::kernel` picks them.
t3_variant!(glm_t3_l14_r5_swiglu_w4_n1_b1_r2, SWIGLU, 4, 8, 1, 1, 2, false, 14, 5);
t3_variant!(glm_t3_l14_r5_swiglu_w4_n2_b1_r4, SWIGLU, 4, 8, 2, 1, 4, false, 14, 5);
t3_variant!(glm_t3_l14_r5_plain_w8_n1_b1, PLAIN, 8, 8, 1, 1, 1, false, 14, 5);
t3_variant!(glm_t3_l14_r5_plain_w8_n2_b3_r3, PLAIN, 8, 8, 2, 3, 3, true, 14, 5);
t3_variant!(glm_t3_l12_r6_swiglu_w4_n1_b1_r2, SWIGLU, 4, 8, 1, 1, 2, false, 12, 6);
t3_variant!(glm_t3_l12_r6_swiglu_w4_n2_b1_r4, SWIGLU, 4, 8, 2, 1, 4, false, 12, 6);
t3_variant!(glm_t3_l12_r6_plain_w8_n1_b1, PLAIN, 8, 8, 1, 1, 1, false, 12, 6);
t3_variant!(glm_t3_l12_r6_plain_w8_n2_b3_r3, PLAIN, 8, 8, 2, 3, 3, true, 12, 6);
t3_variant!(glm_t3_l16_r6_swiglu_w4_n1_b1_r2, SWIGLU, 4, 8, 1, 1, 2, false, 16, 6);
t3_variant!(glm_t3_l16_r6_swiglu_w4_n2_b1_r4, SWIGLU, 4, 8, 2, 1, 4, false, 16, 6);
t3_variant!(glm_t3_l16_r6_plain_w8_n1_b1, PLAIN, 8, 8, 1, 1, 1, false, 16, 6);
t3_variant!(glm_t3_l16_r6_plain_w8_n2_b3_r3, PLAIN, 8, 8, 2, 3, 3, true, 16, 6);
t3_variant!(glm_t3_l16_r7_swiglu_w4_n1_b1_r2, SWIGLU, 4, 8, 1, 1, 2, false, 16, 7);
t3_variant!(glm_t3_l16_r7_swiglu_w4_n2_b1_r4, SWIGLU, 4, 8, 2, 1, 4, false, 16, 7);
t3_variant!(glm_t3_l16_r7_plain_w8_n1_b1, PLAIN, 8, 8, 1, 1, 1, false, 16, 7);
t3_variant!(glm_t3_l16_r7_plain_w8_n2_b3_r3, PLAIN, 8, 8, 2, 3, 3, true, 16, 7);

// ---- Packed 3inst trellis -> f16, for the staged prefill GEMMs ------------

/// Stores 16 bytes where `ok`.
#[inline(always)]
unsafe fn st_v4(p: u64, v: [u32; 4], ok: u32) {
    unsafe {
        cuda_device::ptx_asm!("{{ .reg .pred q; setp.ne.b32 q, %5, 0; @q st.global.v4.u32 [%0], {%1, %2, %3, %4}; }}", in("l") p, in("r") v[0], in("r") v[1], in("r") v[2], in("r") v[3], in("r") ok);
    }
}

/// `out[b, j] = f16(q[b, j] * (f32(1 / sqrt(85)) * scale[b]))` for the 128-weight blocks `b` of `nrows` rows from
/// `row0` on (`bpr` blocks per row): one f32 rounding of the multiplier, one of the product, one to f16, as in cuTile's
/// `trellis_3inst_to_f16`. A warp decodes one tile of 8 rows with the GEMV's lane mapping, so it reads every sector once:
/// lane `4 row + t` takes steps `16 (3 - t) ..` of its row.
#[device]
unsafe fn t3_dequant_body<const L: usize, const RBITS: usize>(out: *mut u32, w: *const u32, row0: u32, bpr: u32, nrows: u32) {
    let tid = thread::threadIdx_x() as usize;
    let (wid, lane) = (tid / 32, tid % 32);
    let warps = (thread::blockDim_x() / 32) as usize;
    let group = (thread::blockIdx_x() as usize * warps + wid) as u32;
    let (tr, ds) = (group / bpr, group % bpr);
    let (gq, t) = (lane as u32 / 4, lane % 4);
    // Row of the tile row, relative to `row0`; negative or past the end: not asked for.
    let r = (tr * 8 + gq) as i32 - (row0 % 8) as i32;
    if tr * 8 < row0 % 8 + nrows {
        let tile = w as u64 + ((row0 / 8 + tr) * bpr + ds) as u64 * (64 * RBITS as u64 + 32);
        let q = unsafe { t3_load::<RBITS>(&t3_ptrs::<RBITS>(tile, lane as u64), 0, 1) };
        let next = shfl_idx_u32(q[0], (lane as u32 + 1) & 31);
        let (win, sc) = t3_window::<RBITS>(q, next, t == 3);
        let mult = INV_SQRT_85 * sc;
        let ok = (r >= 0 && r < nrows as i32) as u32;
        let dst = (out as u64).wrapping_add(((r as i64 * bpr as i64 + ds as i64) * 256 + 64 * (3 - t as i64)) as u64);
        #[unroll]
        for v4 in 0..4usize {
            let mut o = [0u32; 4];
            #[unroll]
            for j in 0..4usize {
                let off = (15 - (4 * v4 + j)) * RBITS;
                let word = |i: usize| match i { 0 => win[0], 1 => win[1], 2 => win[2], 3 => win[3], _ => 0 };
                let edge = shf_r_wrap(word(off / 32), word(off / 32 + 1), (off % 32) as u32) & ((1u32 << L) - 1);
                let h = edge.wrapping_mul(0x27D4_EB2D).wrapping_add(0x1656_67B1);
                let a = (h & 0x0F0F_0F0F).wrapping_add((h >> 4) & 0x0F0F_0F0F);
                let c = (a & 0x00FF_00FF).wrapping_add((a >> 8) & 0x00FF_00FF);
                let q0 = ((c & 0xFFFF) as i32 - 30) as f32;
                let q1 = ((c >> 16) as i32 - 30) as f32;
                o[j] = to_f16(q0 * mult) as u32 | (to_f16(q1 * mult) as u32) << 16;
            }
            unsafe { st_v4(dst + 16 * v4 as u64, o, ok) };
        }
    }
}

/// [`st_v4`] with an L2 `evict_last` policy `pol`.
#[inline(always)]
unsafe fn st_v4_pol(p: u64, v: [u32; 4], ok: u32, pol: u64) {
    unsafe {
        cuda_device::ptx_asm!("{{ .reg .pred q; setp.ne.b32 q, %5, 0; @q st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %6; }}", in("l") p, in("r") v[0], in("r") v[1], in("r") v[2], in("r") v[3], in("r") ok, in("l") pol);
    }
}

/// [`t3_dequant_body`] to e4m3: byte `[b, j] = e4m3(q[b, j] * (f * scale[b]))`, nearest, ties to even.
///
/// The stores are L2 `evict_last`: the GEMM reads a slice right back, and the next slice overwrites it. This pays where the
/// slice nearly fills the 96 MB L2; `evict_first` on the packed loads changed nothing, nor did `decode_3inst_int`'s shorter
/// nibble sum (the compiler's order of equal instructions is worth 6%, more than either).
#[device]
unsafe fn t3_dequant8_body<const L: usize, const RBITS: usize>(out: *mut u32, w: *const u32, row0: u32, bpr: u32, nrows: u32, f: f32) {
    let tid = thread::threadIdx_x() as usize;
    let (wid, lane) = (tid / 32, tid % 32);
    let warps = (thread::blockDim_x() / 32) as usize;
    let group = (thread::blockIdx_x() as usize * warps + wid) as u32;
    let (tr, ds) = (group / bpr, group % bpr);
    let (gq, t) = (lane as u32 / 4, lane % 4);
    let r = (tr * 8 + gq) as i32 - (row0 % 8) as i32;
    if tr * 8 < row0 % 8 + nrows {
        let tile = w as u64 + ((row0 / 8 + tr) * bpr + ds) as u64 * (64 * RBITS as u64 + 32);
        let q = unsafe { t3_load::<RBITS>(&t3_ptrs::<RBITS>(tile, lane as u64), 0, 1) };
        let next = shfl_idx_u32(q[0], (lane as u32 + 1) & 31);
        let (win, sc) = t3_window::<RBITS>(q, next, t == 3);
        let mult = f * sc;
        let pol: u64;
        unsafe { cuda_device::ptx_asm!("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;", out("=l") pol) };
        let ok = (r >= 0 && r < nrows as i32) as u32;
        let dst = (out as u64).wrapping_add(((r as i64 * bpr as i64 + ds as i64) * 128 + 32 * (3 - t as i64)) as u64);
        #[unroll]
        for v4 in 0..2usize {
            let mut o = [0u32; 4];
            #[unroll]
            for j in 0..8usize {
                let off = (15 - (8 * v4 + j)) * RBITS;
                let word = |i: usize| match i { 0 => win[0], 1 => win[1], 2 => win[2], 3 => win[3], _ => 0 };
                let edge = shf_r_wrap(word(off / 32), word(off / 32 + 1), (off % 32) as u32) & ((1u32 << L) - 1);
                let h = edge.wrapping_mul(0x27D4_EB2D).wrapping_add(0x1656_67B1);
                let a = (h & 0x0F0F_0F0F).wrapping_add((h >> 4) & 0x0F0F_0F0F);
                let c = (a & 0x00FF_00FF).wrapping_add((a >> 8) & 0x00FF_00FF);
                let q0 = ((c & 0xFFFF) as i32 - 30) as f32;
                let q1 = ((c >> 16) as i32 - 30) as f32;
                o[j / 2] |= (cvt_rn_satfinite_e4m3x2_f32(q0 * mult, q1 * mult) as u32) << (16 * (j % 2));
            }
            unsafe { st_v4_pol(dst + 16 * v4 as u64, o, ok, pol) };
        }
    }
}

macro_rules! t3_dequant8 {
    ($name:ident, $l:literal, $rbits:literal) => {
        #[kernel]
        pub unsafe fn $name(out: *mut u32, w: *const u32, row0: u32, bpr: u32, nrows: u32, f: f32) {
            unsafe { t3_dequant8_body::<$l, $rbits>(out, w, row0, bpr, nrows, f) }
        }
    };
}

t3_dequant8!(glm_t3_l14_r5_dequant8, 14, 5);
t3_dequant8!(glm_t3_l12_r6_dequant8, 12, 6);
t3_dequant8!(glm_t3_l16_r6_dequant8, 16, 6);
t3_dequant8!(glm_t3_l16_r7_dequant8, 16, 7);

macro_rules! t3_dequant {
    ($name:ident, $l:literal, $rbits:literal) => {
        #[kernel]
        pub unsafe fn $name(out: *mut u32, w: *const u32, row0: u32, bpr: u32, nrows: u32) {
            unsafe { t3_dequant_body::<$l, $rbits>(out, w, row0, bpr, nrows) }
        }
    };
}

t3_dequant!(glm_t3_l14_r5_dequant, 14, 5);
t3_dequant!(glm_t3_l12_r6_dequant, 12, 6);
t3_dequant!(glm_t3_l16_r6_dequant, 16, 6);
t3_dequant!(glm_t3_l16_r7_dequant, 16, 7);
