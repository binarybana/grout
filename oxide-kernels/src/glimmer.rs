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
use cuda_device::convert::cvt_f16x2_f32;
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

// ---- Packed 3inst trellis MMA GEMV (parameterized over L, R, W_WORDS) -----

const INV_SQRT_85: f32 = 0.108_465_23;

#[inline(always)]
unsafe fn ldg_nc_u32(p: *const u32) -> u32 {
    let r: u32;
    unsafe {
        cuda_device::ptx_asm!("ld.global.nc.u32 %0, [%1];", out("=r") r, in("l") p as u64);
    }
    r
}

#[inline(always)]
fn shf_r_wrap(lo: u32, hi: u32, shift: u32) -> u32 {
    let r: u32;
    unsafe {
        cuda_device::ptx_asm!("shf.r.wrap.b32 %0, %1, %2, %3;", out("=r") r, in("r") lo, in("r") hi, in("r") shift);
    }
    r
}

#[inline(always)]
fn shfl_idx_u32(v: u32, src: u32) -> u32 {
    let r: u32;
    unsafe {
        cuda_device::ptx_asm!("shfl.sync.idx.b32 %0, %1, %2, 31, 0xffffffff;", out("=r") r, in("r") v, in("r") src);
    }
    r
}

#[inline(always)]
fn hmul2_t3(a: u32, b: u32) -> u32 {
    let r: u32;
    unsafe {
        cuda_device::ptx_asm!("mul.rn.f16x2 %0, %1, %2;", out("=r") r, in("r") a, in("r") b);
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

/// LUT-free `3inst` codebook decode for one `L`-bit edge -> `f16x2` `(w0, w1)` scaled by `sf2`.
/// Uses IEEE-754 f16 magic bias (`0x6400 = 1024.0`, `0x641E = 1054.0`): zero I2F/F2H!
#[inline(always)]
fn decode_3inst_pair(edge: u32, sf2: u32) -> u32 {
    let h = edge.wrapping_mul(0x27D4_EB2D).wrapping_add(0x1656_67B1);
    let a = (h & 0x0F0F_0F0F).wrapping_add((h >> 4) & 0x0F0F_0F0F);
    let b = (a & 0x00FF_00FF).wrapping_add((a >> 8) & 0x00FF_00FF);
    hmul2_t3(hsub2_t3(b | 0x6400_6400, 0x641E_641E), sf2)
}

/// Coalesced, zero-overlap per-lane contiguous load of `W_WORDS` `u32`s across `t = 0..3`.
/// For `W_WORDS = 11` (`R=5`): stride 3 (`t=0..2` load 3 words, `t=3` loads 2 words).
/// For `W_WORDS = 13, 15` (`R=6,7`): stride 4 (`t=0..2` load 4 words, `t=3` loads 1 or 3 words).
#[inline(always)]
unsafe fn prefetch_t3_quad<const W_WORDS: usize>(p_lane: *const u32, base_idx: usize) -> [u32; 4] {
    let w0 = if base_idx < W_WORDS { unsafe { ldg_nc_u32(p_lane) } } else { 0 };
    let w1 = if base_idx + 1 < W_WORDS { unsafe { ldg_nc_u32(p_lane.add(1)) } } else { 0 };
    let w2 = if base_idx + 2 < W_WORDS { unsafe { ldg_nc_u32(p_lane.add(2)) } } else { 0 };
    let w3 = if W_WORDS > 12 && base_idx + 3 < W_WORDS { unsafe { ldg_nc_u32(p_lane.add(3)) } } else { 0 };
    [w0, w1, w2, w3]
}

/// Reassemble lane `t`'s bit-normalized `[u32; 4]` window using ONLY 2–3 `shfl_idx` from `t - 1`
/// (plus 1 `shfl_idx` from `t = 3` for the `f16` block scale).
/// Lane `t` decodes global steps `16*(3 - t) .. 16*(3 - t) + 16` (`lo_bit = 16 * t * RBITS`).
#[inline(always)]
fn unpack_t3_lane<const RBITS: usize, const W_WORDS: usize>(
    q: [u32; 4],
    gq: usize,
    t: usize,
) -> ([u32; 4], u32) {
    let base_lane = (gq * 4) as u32;
    let prev_lane = base_lane + (t.wrapping_sub(1) & 3) as u32;
    // Scale sits in top 16 bits of word[W_WORDS - 1], which is always owned by t = 3!
    let sc_reg = match W_WORDS {
        11 => q[1], // word 10 = 3*3 + 1
        13 => q[0], // word 12 = 4*3 + 0
        _ => q[2],  // word 14 = 4*3 + 2
    };
    let sc = shfl_idx_u32(sc_reg >> 16, base_lane + 3);
    let sf2 = sc | (sc << 16);

    let (r0, r1, r2, r3, r4, shift) = if RBITS == 5 {
        // Stride 3: t=0 has [0,1,2], t=1 has [3,4,5], t=2 has [6,7,8], t=3 has [9,10]
        let p1 = shfl_idx_u32(q[1], prev_lane);
        let p2 = shfl_idx_u32(q[2], prev_lane);
        match t {
            0 => (q[0], q[1], q[2], 0, 0, 0u32),       // bits 0..89   -> [0,1,2], shift 0
            1 => (p2, q[0], q[1], q[2], 0, 16u32),     // bits 80..169 -> [2,3,4,5], shift 16
            2 => (p2, q[0], q[1], 0, 0, 0u32),         // bits 160..249-> [5,6,7], shift 0
            _ => (p1, p2, q[0], q[1], 0, 16u32),       // bits 240..329-> [7,8,9,10], shift 16
        }
    } else if RBITS == 6 {
        // Stride 4: t=0 has [0..3], t=1 has [4..7], t=2 has [8..11], t=3 has [12]
        let p1 = shfl_idx_u32(q[1], prev_lane);
        let p2 = shfl_idx_u32(q[2], prev_lane);
        let p3 = shfl_idx_u32(q[3], prev_lane);
        match t {
            0 => (q[0], q[1], q[2], q[3], 0, 0u32),    // bits 0..102  -> [0,1,2,3], shift 0
            1 => (p3, q[0], q[1], q[2], 0, 0u32),      // bits 96..198 -> [3,4,5,6], shift 0
            2 => (p2, p3, q[0], q[1], 0, 0u32),        // bits 192..294-> [6,7,8,9], shift 0
            _ => (p1, p2, p3, q[0], 0, 0u32),          // bits 288..390-> [9,10,11,12], shift 0
        }
    } else {
        // R = 7, stride 4: t=0 has [0..3], t=1 has [4..7], t=2 has [8..11], t=3 has [12..14]
        let p2 = shfl_idx_u32(q[2], prev_lane);
        let p3 = shfl_idx_u32(q[3], prev_lane);
        match t {
            0 => (q[0], q[1], q[2], q[3], 0, 0u32),    // bits 0..121  -> [0,1,2,3], shift 0
            1 => (p3, q[0], q[1], q[2], q[3], 16u32),  // bits 112..233-> [3,4,5,6,7], shift 16
            2 => (p3, q[0], q[1], q[2], 0, 0u32),      // bits 224..345-> [7,8,9,10], shift 0
            _ => (p2, p3, q[0], q[1], q[2], 16u32),    // bits 336..457-> [10,11,12,13,14], shift 16
        }
    };
    let n0 = shf_r_wrap(r0, r1, shift);
    let n1 = shf_r_wrap(r1, r2, shift);
    let n2 = shf_r_wrap(r2, r3, shift);
    let n3 = shf_r_wrap(r3, r4, shift);
    ([n0, n1, n2, n3], sf2)
}

#[inline(always)]
fn extract_edge<const L: usize, const RBITS: usize>(n: &[u32; 4], k_in_lane: usize) -> u32 {
    let off = (15 - k_in_lane) * RBITS;
    let wi = off / 32;
    let bi = (off % 32) as u32;
    let lo = n[wi];
    let hi = if wi + 1 < 4 { n[wi + 1] } else { 0 };
    shf_r_wrap(lo, hi, bi) & ((1u32 << L) - 1)
}

/// Parameterized 3inst trellis MMA GEMV (`PLAIN` or `SWIGLU`), matching `w4_body`'s
/// exact warp/CTA geometry and PDL contract.
#[device]
unsafe fn trellis_body<
    const MODE: u32,
    const W: usize,
    const NTI: usize,
    const NB: usize,
    const RM: usize,
    const L: usize,
    const RBITS: usize,
    const W_WORDS: usize,
>(
    red: *mut f32,
    out: *mut u8,
    x: *const u16,
    w: *const u32,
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
    let n_ds = ku / 128;
    let row_words = n_ds * W_WORDS;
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
    let lane_stride = if W_WORDS == 11 { 3 } else { 4 };
    let base_idx = t * lane_stride;

    let mut live = [true; RM];
    let mut wa = [w; RM];
    let mut wb = [w; RM];
    #[unroll]
    for r in 0..RM {
        live[r] = ra0 + r * step < limit;
        let o = if live[r] { r * step } else { 0 };
        wa[r] = unsafe { w.add((ra0 + o) * row_words + base_idx) };
        wb[r] = unsafe { w.add((rb0 + o) * row_words + base_idx) };
    }

    let mut qv = [[[[0u32; 4]; 2]; NB]; RM];
    #[unroll]
    for r in 0..RM {
        #[unroll]
        for i in 0..NB {
            let ds = wi + W * i;
            if ds < n_ds {
                qv[r][i] = [
                    unsafe { prefetch_t3_quad::<W_WORDS>(wa[r].add(ds * W_WORDS), base_idx) },
                    unsafe { prefetch_t3_quad::<W_WORDS>(wb[r].add(ds * W_WORDS), base_idx) },
                ];
            }
        }
    }
    unsafe {
        pdl_wait();
        pdl_launch();
    }
    // Lane `t` handles global steps `16*(3 - t)..16*(3 - t) + 16`, i.e. elements `32*(3 - t)..32*(4 - t)`.
    let xb = unsafe { (x as *const u8).add(64 * (3 - t)) };
    let mut acc = [[[0.0f32; 4]; NTI]; RM];
    let mut base = wi;
    while base < n_ds {
        #[unroll]
        for i in 0..NB {
            let ds = base + W * i;
            if ds < n_ds {
                let mut na = [[[0u32; 4]; 2]; RM];
                let mut sf = [[0u32; 2]; RM];
                #[unroll]
                for r in 0..RM {
                    let (a, sa) = unpack_t3_lane::<RBITS, W_WORDS>(qv[r][i][0], gq, t);
                    let (b, sb) = unpack_t3_lane::<RBITS, W_WORDS>(qv[r][i][1], gq, t);
                    na[r] = [a, b];
                    sf[r] = [sa, sb];
                }
                #[unroll]
                for wd in 0..4usize {
                    let mut xv = [[0u32; 4]; NTI];
                    #[unroll]
                    for nt in 0..NTI {
                        if nt * 8 + gq < nru {
                            xv[nt] = unsafe { ldg_v4(xb.add((nt * 8 + gq) * ku * 2 + ds * 256 + 16 * wd)) };
                        }
                    }
                    #[unroll]
                    for r in 0..RM {
                        let a_n = &na[r][0];
                        let b_n = &na[r][1];
                        let sa = sf[r][0];
                        let sb = sf[r][1];
                        let k0 = wd * 4;
                        let pa0 = decode_3inst_pair(extract_edge::<L, RBITS>(a_n, k0), sa);
                        let pa1 = decode_3inst_pair(extract_edge::<L, RBITS>(a_n, k0 + 1), sa);
                        let pb0 = decode_3inst_pair(extract_edge::<L, RBITS>(b_n, k0), sb);
                        let pb1 = decode_3inst_pair(extract_edge::<L, RBITS>(b_n, k0 + 1), sb);
                        let f0 = [pa0, pb0, pa1, pb1];
                        let pa2 = decode_3inst_pair(extract_edge::<L, RBITS>(a_n, k0 + 2), sa);
                        let pa3 = decode_3inst_pair(extract_edge::<L, RBITS>(a_n, k0 + 3), sa);
                        let pb2 = decode_3inst_pair(extract_edge::<L, RBITS>(b_n, k0 + 2), sb);
                        let pb3 = decode_3inst_pair(extract_edge::<L, RBITS>(b_n, k0 + 3), sb);
                        let f1 = [pa2, pb2, pa3, pb3];
                        #[unroll]
                        for nt in 0..NTI {
                            acc[r][nt] = unsafe { mma_m16n8k16_f32_f16(acc[r][nt], f0, [xv[nt][0], xv[nt][1]]) };
                            acc[r][nt] = unsafe { mma_m16n8k16_f32_f16(acc[r][nt], f1, [xv[nt][2], xv[nt][3]]) };
                        }
                    }
                }
            }
        }
        base += W * NB;
        #[unroll]
        for r in 0..RM {
            #[unroll]
            for i in 0..NB {
                let ds = base + W * i;
                if ds < n_ds {
                    qv[r][i] = [
                        unsafe { prefetch_t3_quad::<W_WORDS>(wa[r].add(ds * W_WORDS), base_idx) },
                        unsafe { prefetch_t3_quad::<W_WORDS>(wb[r].add(ds * W_WORDS), base_idx) },
                    ];
                }
            }
        }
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
    ($name:ident, $mode:expr, $w:literal, $nti:literal, $nb:literal, $rm:literal, $l:literal, $rbits:literal, $ww:literal) => {
        #[kernel]
        pub unsafe fn $name(out: *mut u8, x: *const u16, w: *const u32, m: u32, k: u32, nr: u32) {
            static mut RED: SharedArray<f32, { (8 / $w) * ($w - 1) * $rm * $nti * 4 * 32 + 1 }> = SharedArray::UNINIT;
            let red = unsafe { SharedArray::as_raw_mut_ptr(&raw mut RED) };
            unsafe { trellis_body::<{ $mode }, $w, $nti, $nb, $rm, $l, $rbits, $ww>(red, out, x, w, m, k, nr) }
        }
    };
}

// R = 5, L = 14 (2.750 bpw packed, 11 u32/block)
t3_variant!(glm_t3_l14_r5_plain_w4_n1_b2, PLAIN, 4, 1, 2, 1, 14, 5, 11);
t3_variant!(glm_t3_l14_r5_plain_w4_n2_b2, PLAIN, 4, 2, 2, 1, 14, 5, 11);
t3_variant!(glm_t3_l14_r5_plain_w4_n2_b2_r2, PLAIN, 4, 2, 2, 2, 14, 5, 11);
t3_variant!(glm_t3_l14_r5_plain_w8_n1_b2, PLAIN, 8, 1, 2, 1, 14, 5, 11);
t3_variant!(glm_t3_l14_r5_plain_w8_n2_b1_r2, PLAIN, 8, 2, 1, 2, 14, 5, 11);
t3_variant!(glm_t3_l14_r5_swiglu_w8_n1_b2, SWIGLU, 8, 1, 2, 1, 14, 5, 11);
t3_variant!(glm_t3_l14_r5_swiglu_w8_n2_b1_r2, SWIGLU, 8, 2, 1, 2, 14, 5, 11);

// R = 6, L = 12 (3.250 bpw packed, 13 u32/block)
t3_variant!(glm_t3_l12_r6_plain_w4_n1_b2, PLAIN, 4, 1, 2, 1, 12, 6, 13);
t3_variant!(glm_t3_l12_r6_plain_w4_n2_b2, PLAIN, 4, 2, 2, 1, 12, 6, 13);
t3_variant!(glm_t3_l12_r6_plain_w4_n2_b2_r2, PLAIN, 4, 2, 2, 2, 12, 6, 13);
t3_variant!(glm_t3_l12_r6_plain_w8_n1_b2, PLAIN, 8, 1, 2, 1, 12, 6, 13);
t3_variant!(glm_t3_l12_r6_plain_w8_n2_b1_r2, PLAIN, 8, 2, 1, 2, 12, 6, 13);
t3_variant!(glm_t3_l12_r6_swiglu_w8_n1_b2, SWIGLU, 8, 1, 2, 1, 12, 6, 13);
t3_variant!(glm_t3_l12_r6_swiglu_w8_n2_b1_r2, SWIGLU, 8, 2, 1, 2, 12, 6, 13);

// R = 7, L = 16 (3.750 bpw packed, 15 u32/block)
t3_variant!(glm_t3_l16_r7_plain_w4_n1_b2, PLAIN, 4, 1, 2, 1, 16, 7, 15);
t3_variant!(glm_t3_l16_r7_plain_w4_n2_b2, PLAIN, 4, 2, 2, 1, 16, 7, 15);
t3_variant!(glm_t3_l16_r7_plain_w4_n2_b2_r2, PLAIN, 4, 2, 2, 2, 16, 7, 15);
t3_variant!(glm_t3_l16_r7_plain_w8_n1_b2, PLAIN, 8, 1, 2, 1, 16, 7, 15);
t3_variant!(glm_t3_l16_r7_plain_w8_n2_b1_r2, PLAIN, 8, 2, 1, 2, 16, 7, 15);
t3_variant!(glm_t3_l16_r7_swiglu_w8_n1_b2, SWIGLU, 8, 1, 2, 1, 16, 7, 15);
t3_variant!(glm_t3_l16_r7_swiglu_w8_n2_b1_r2, SWIGLU, 8, 2, 1, 2, 16, 7, 15);

// ---- Packed 3inst trellis -> f16, for the staged prefill GEMMs ------------

/// Blocks each warp decodes one after the other.
const T3_DQ_PER_WARP: usize = 4;

/// `out[b, j] = f16(q[b, j] * (f32(1 / sqrt(85)) * scale[b]))` for `nb` consecutive 128-weight blocks: one f32
/// rounding of the multiplier, one of the product, one to f16, as in cuTile's `trellis_3inst_to_f16`. Every edge is an
/// `L`-bit window of the packed stream, so all 64 steps decode independently: lane `i` takes steps `2i, 2i + 1`.
#[device]
unsafe fn t3_dequant_body<const L: usize, const RBITS: usize, const W_WORDS: usize>(out: *mut u32, w: *const u32, nb: u32) {
    let tid = thread::threadIdx_x() as usize;
    let (wid, lane) = (tid / 32, tid % 32);
    let warps = (thread::blockDim_x() / 32) as usize;
    let first = (thread::blockIdx_x() as usize * warps + wid) * T3_DQ_PER_WARP;
    #[unroll]
    for i in 0..T3_DQ_PER_WARP {
        let b = first + i;
        if b < nb as usize {
            let p = unsafe { w.add(b * W_WORDS) };
            let sc = unsafe { ldg_nc_u32(p.add(W_WORDS - 1)) } >> 16;
            let mult = INV_SQRT_85 * cuda_device::convert::cvt_f32_f16x2_lo(sc);
            #[unroll]
            for j in 0..2usize {
                let s = 2 * lane + j;
                let off = (63 - s) * RBITS;
                let wi = off / 32;
                // `wi + 1` stays inside the block for every `RBITS`.
                let (lo, hi) = unsafe { (ldg_nc_u32(p.add(wi)), ldg_nc_u32(p.add(wi + 1))) };
                let edge = shf_r_wrap(lo, hi, (off % 32) as u32) & ((1u32 << L) - 1);
                let h = edge.wrapping_mul(0x27D4_EB2D).wrapping_add(0x1656_67B1);
                let a = (h & 0x0F0F_0F0F).wrapping_add((h >> 4) & 0x0F0F_0F0F);
                let c = (a & 0x00FF_00FF).wrapping_add((a >> 8) & 0x00FF_00FF);
                let q0 = ((c & 0xFFFF) as i32 - 30) as f32;
                let q1 = ((c >> 16) as i32 - 30) as f32;
                unsafe { *out.add(b * 64 + s) = to_f16(q0 * mult) as u32 | (to_f16(q1 * mult) as u32) << 16 };
            }
        }
    }
}

macro_rules! t3_dequant {
    ($name:ident, $l:literal, $rbits:literal, $ww:literal) => {
        #[kernel]
        pub unsafe fn $name(out: *mut u32, w: *const u32, nb: u32) {
            unsafe { t3_dequant_body::<$l, $rbits, $ww>(out, w, nb) }
        }
    };
}

t3_dequant!(glm_t3_l14_r5_dequant, 14, 5, 11);
t3_dequant!(glm_t3_l12_r6_dequant, 12, 6, 13);
t3_dequant!(glm_t3_l16_r6_dequant, 16, 6, 13);
t3_dequant!(glm_t3_l16_r7_dequant, 16, 7, 15);

// R = 6, L = 16 (3.250 bpw packed, 13 u32/block; the free initial state has 10 bits)
t3_variant!(glm_t3_l16_r6_plain_w4_n1_b2, PLAIN, 4, 1, 2, 1, 16, 6, 13);
t3_variant!(glm_t3_l16_r6_plain_w4_n2_b2, PLAIN, 4, 2, 2, 1, 16, 6, 13);
t3_variant!(glm_t3_l16_r6_plain_w4_n2_b2_r2, PLAIN, 4, 2, 2, 2, 16, 6, 13);
t3_variant!(glm_t3_l16_r6_plain_w8_n1_b2, PLAIN, 8, 1, 2, 1, 16, 6, 13);
t3_variant!(glm_t3_l16_r6_plain_w8_n2_b1_r2, PLAIN, 8, 2, 1, 2, 16, 6, 13);
t3_variant!(glm_t3_l16_r6_swiglu_w8_n1_b2, SWIGLU, 8, 1, 2, 1, 16, 6, 13);
t3_variant!(glm_t3_l16_r6_swiglu_w8_n2_b1_r2, SWIGLU, 8, 2, 1, 2, 16, 6, 13);
