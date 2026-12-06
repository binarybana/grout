//! Qwen4-35B-A3B decode kernels (one token, `t == 1`): whole-row fusions of
//! the cuTile chains in `src/qwen4/{hc,moe}.rs` and the NVFP4 expert GEMVs
//! with Qwen4's plain SwiGLU. Host side: `src/qwen4/simt.rs`.
//!
//! - `q4_moe_up2_nvfp4`: Inkling's `moe_up2_nvfp4_simt` with plain SwiGLU
//!   (`silu(g) * u`, no softcaps) and the `[E, 2]` gate/up factor `g13`. The
//!   down projection reuses `moe_down2_nvfp4_simt` (`g2` is `[E]`).
//! - `q4_hc_down_k` + `q4_hc_up_mix_k`: the hyper-connection mixer (6 cuTile
//!   launches incl. the inject → 2, with the inject moved into the producer).
//! - `q4_gemv_q8_inject_*`: the dense Q8_0 GEMV whose epilogue adds the block
//!   output into the 4 residual streams (`X' = X + inj[s] * y`).
//! - `q4_router_k`, `q4_moe_up_k`, `q4_moe_down_k`: the MoE block in 3
//!   launches (router GEMV + softmax top-8; routed + shared gate_up with
//!   SwiGLU; routed + shared down, fixed-order combine, inject).
//!
//! PDL: every kernel loads only weights (and data written at least two
//! launches back) before `griddepcontrol.wait`, then triggers its dependents,
//! so PDL stays transitive. Without a PDL launch the wait is a no-op.

use crate::gemv::{
    FMT_NVFP4, FMT_Q8, dot_e2m1x8, dot_i8x4, f16_to_f32, group_sum, ldg_f32, ldg_i32, ldg_nc_u16, ldg_nc_v4, ldg_v4,
    pdl_launch, pdl_wait, row_dot, row_dot_r,
};
use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::convert::{cvt_f16x2_f32, cvt_f32x2_f16x2, cvt_rn_f16x2_e4m3x2};
use cuda_device::fence::threadfence;
use cuda_device::float::{div_rn_f32, ex2_approx_f32, sqrt_rn_f32};
use cuda_device::{SharedArray, kernel, launch_bounds, thread, warp};

const HID: usize = 2048;
const RESID: usize = 4 * HID;
/// `down_inject` rows (256 lo | 4 inject | 4 zero).
const DI_ROWS: usize = 264;
const RANK: usize = 256;
const MOE_I: usize = 512;
const LOG2E: f32 = 1.442_695_040_888_963_4;

#[inline(always)]
fn exp_f32(x: f32) -> f32 {
    ex2_approx_f32(x * LOG2E)
}

/// `1 / (1 + exp(-x))` (the tile kernels' `true_div(1, 1 + exp(0 - x))`).
#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    div_rn_f32(1.0f32, 1.0f32 + exp_f32(0.0f32 - x))
}

#[inline(always)]
fn f32_to_f16(x: f32) -> u16 {
    (cvt_f16x2_f32(x, 0.0) & 0xffff) as u16
}

#[inline(always)]
fn warp_sum(v: f32) -> f32 {
    group_sum::<32>(v)
}

/// Order-preserving u32 key of an f32 (larger float, larger key).
#[inline(always)]
fn key(x: f32) -> u32 {
    let b = x.to_bits();
    if b & 0x8000_0000 != 0 { !b } else { b | 0x8000_0000 }
}

// ---- NVFP4 expert gate_up GEMV, plain SwiGLU -------------------------------

/// `moe_up2_nvfp4_simt` with Qwen4's SwiGLU: `act[a, i] = silu(g13[e, 0] *
/// gate_i) * (g13[e, 1] * up_i)` for the interleaved (gate_i, up_i) rows of
/// expert `e = idx[a]` against `x[a / top_k]`. 8 lanes per row pair.
/// Grid: (assignments, rows_per_expert / (2 * block_threads / 8)).
#[kernel]
pub unsafe fn q4_moe_up2_nvfp4(
    act: *mut u16,
    x: *const u16,
    idx: *const i32,
    w: *const u8,
    s: *const u8,
    g13: *const f32,
    top_k: u32,
    rows_per_expert: u32,
    k: u32,
) {
    const LPR: u32 = 8;
    unsafe {
        pdl_wait();
        pdl_launch();
    }
    let tid = thread::threadIdx_x();
    let lane = tid % 32;
    let a = thread::blockIdx_x();
    let e = unsafe { ldg_i32(idx.add(a as usize)) } as u32;
    let t = a / top_k;
    let pairs_per_cta = thread::blockDim_x() / LPR;
    let pi = thread::blockIdx_y() * pairs_per_cta + tid / LPR;
    let row = (e * rows_per_expert + 2 * pi) as usize;
    let ku = k as usize;
    let (wrow, srow) = unsafe { (w.add(row * (ku / 2)), s.add(row * (ku / 16))) };
    let xrow = unsafe { (x as *const u8).add(t as usize * ku * 2) };
    let n_it = k / (32 * LPR);
    let acc =
        unsafe { row_dot_r::<FMT_NVFP4, LPR, 9, 2, false>(wrow, ku / 2, srow, ku / 16, xrow, lane % LPR, n_it) };
    let gv = group_sum::<LPR>(acc[0]) * unsafe { ldg_f32(g13.add(2 * e as usize)) };
    let u = group_sum::<LPR>(acc[1]) * unsafe { ldg_f32(g13.add(2 * e as usize + 1)) };
    if lane % LPR == 0 {
        let y = gv * sigmoid(gv) * u;
        unsafe { *act.add(a as usize * (rows_per_expert / 2) as usize + pi as usize) = f32_to_f16(y) };
    }
}

// ---- Dense Q8_0 GEMV + inject epilogue -------------------------------------

/// `y[r] = w[r] . x` (Q8_0, `gemv_q8`'s arithmetic as `gemv_q8_body`), then
/// `xo[s, r] = xi[s, r] + inj[s] * y[r]` for the 4 streams (`m` = stream
/// width; lanes 0..4 of the row's group take one stream each). `inj ==
/// null`: only `y`. `y == null`: no `y` store.
#[inline(always)]
unsafe fn gemv_q8_inject_body<const LPR: u32, const NB: usize>(
    xo: *mut f32,
    xi: *const f32,
    inj: *const f32,
    y: *mut f32,
    x: *const u16,
    w: *const i8,
    s: *const u16,
    m: u32,
    k: u32,
) {
    let tid = thread::threadIdx_x();
    let lane = tid % 32;
    let rpw = 32 / LPR;
    let row = (thread::blockIdx_x() * (thread::blockDim_x() / 32) + tid / 32) * rpw + lane / LPR;
    let r = if row < m { row } else { m - 1 };
    let ku = k as usize;
    let wrow = unsafe { (w as *const u8).add(r as usize * ku) };
    let srow = unsafe { (s as *const u8).add(r as usize * (ku / 32) * 2) };
    // The inject weights and this row's residual were written several
    // launches back (complete under PDL before this launch): load them
    // before `row_dot`'s wait.
    let sub = (lane % LPR) as usize;
    let o = sub * m as usize + r as usize;
    let has_inj = sub < 4 && !inj.is_null();
    let (iv, xv) = if has_inj { unsafe { (ldg_f32(inj.add(sub)), ldg_f32(xi.add(o))) } } else { (0.0f32, 0.0f32) };
    let acc = unsafe { row_dot::<FMT_Q8, LPR, NB, true>(wrow, srow, x as *const u8, lane % LPR, k / (16 * LPR)) };
    let acc = group_sum::<LPR>(acc);
    if row < m {
        if sub == 0 && !y.is_null() {
            unsafe { *y.add(row as usize) = acc };
        }
        if has_inj {
            unsafe { *xo.add(o) = xv + acc * iv };
        }
    }
}

macro_rules! q8_inject_variant {
    ($name:ident, $lpr:literal, $nb:literal) => {
        #[kernel]
        pub unsafe fn $name(
            xo: *mut f32,
            xi: *const f32,
            inj: *const f32,
            y: *mut f32,
            x: *const u16,
            w: *const i8,
            s: *const u16,
            m: u32,
            k: u32,
        ) {
            unsafe { gemv_q8_inject_body::<$lpr, $nb>(xo, xi, inj, y, x, w, s, m, k) }
        }
    };
}

q8_inject_variant!(q4_gemv_q8_inject_l32, 32, 6);
q8_inject_variant!(q4_gemv_q8_inject_l16, 16, 4);

// ---- Hyper-connection mixer -----------------------------------------------

/// `hc_norm` + the `down_inject` projection for one token, split-K over the
/// 4 streams: CTA `(g, s)` normalizes stream `s` of `x` (its RMS over 2048
/// channels, weight `nw`, rounded to f16 like `hc_norm`) into shared memory,
/// and warp `w` dots row `8 g + w` of `down_inject` over that slice into
/// `part[s, row]`. CTAs with `g == 0` also store the normed stream to `xn`
/// (f16, `[RESID]`) for `q4_hc_up_mix_k`, which sums the parts.
/// Grid: (33 with inject / 32 without, 4), 256 threads.
#[kernel]
#[launch_bounds(256, 1)]
pub unsafe fn q4_hc_down_k(xn: *mut u16, part: *mut f32, x: *const f32, nw: *const f32, w: *const u8, sc: *const u8, eps: f32) {
    static mut XS: SharedArray<u32, 1024> = SharedArray::UNINIT;
    static mut RED: SharedArray<f32, 8> = SharedArray::UNINIT;
    let tid = thread::threadIdx_x() as usize;
    let wid = tid / 32;
    let lane = tid % 32;
    let g = thread::blockIdx_x() as usize;
    let s = thread::blockIdx_y() as usize;
    let row = g * 8 + wid;
    // Weights first (before the PDL wait): lane chunks lane + 32 i of the
    // row's stream-s slice (16 int8 each; Q8_0 block = 2 chunks).
    let wrow = unsafe { w.add(row * RESID + s * HID) };
    let srow = unsafe { sc.add((row * (RESID / 32) + s * (HID / 32)) * 2) };
    let mut wv = [[0u32; 4]; 4];
    let mut sv = [0u32; 4];
    #[unroll]
    for i in 0..4usize {
        let c = lane + 32 * i;
        wv[i] = unsafe { ldg_nc_v4(wrow.add(c * 16)) };
        sv[i] = unsafe { ldg_nc_u16(srow.add((c / 2) * 2)) };
    }
    let nwp = unsafe { (nw as *const u8).add((s * HID + tid * 8) * 4) };
    let na = unsafe { ldg_nc_v4(nwp) };
    let nb = unsafe { ldg_nc_v4(nwp.add(16)) };
    unsafe {
        pdl_wait();
        pdl_launch();
    }
    let xp = unsafe { (x as *const u8).add((s * HID + tid * 8) * 4) };
    let xa = unsafe { ldg_v4(xp) };
    let xb = unsafe { ldg_v4(xp.add(16)) };
    let mut xv = [0.0f32; 8];
    let mut nv = [0.0f32; 8];
    #[unroll]
    for j in 0..4usize {
        xv[j] = f32::from_bits(xa[j]);
        xv[4 + j] = f32::from_bits(xb[j]);
        nv[j] = f32::from_bits(na[j]);
        nv[4 + j] = f32::from_bits(nb[j]);
    }
    let mut ss = 0.0f32;
    #[unroll]
    for j in 0..8usize {
        ss += xv[j] * xv[j];
    }
    let ss = warp_sum(ss);
    if lane == 0 {
        unsafe { RED[wid] = ss };
    }
    thread::sync_threads();
    let mut tot = 0.0f32;
    #[unroll]
    for i in 0..8usize {
        tot += unsafe { RED[i] };
    }
    let inv = div_rn_f32(1.0f32, sqrt_rn_f32(tot * (1.0f32 / HID as f32) + eps));
    let mut pk = [0u32; 4];
    #[unroll]
    for j in 0..4usize {
        pk[j] = cvt_f16x2_f32(xv[2 * j] * inv * nv[2 * j], xv[2 * j + 1] * inv * nv[2 * j + 1]);
        unsafe { XS[tid * 4 + j] = pk[j] };
    }
    if g == 0 {
        let dst = unsafe { (xn as *mut u32).add((s * HID + tid * 8) / 2) };
        #[unroll]
        for j in 0..4usize {
            unsafe { *dst.add(j) = pk[j] };
        }
    }
    thread::sync_threads();
    let mut acc = 0.0f32;
    #[unroll]
    for i in 0..4usize {
        let c = lane + 32 * i;
        let b = c * 8;
        let d = dot_i8x4(wv[i][0], unsafe { XS[b] }, unsafe { XS[b + 1] }, 0.0);
        let d = dot_i8x4(wv[i][1], unsafe { XS[b + 2] }, unsafe { XS[b + 3] }, d);
        let d = dot_i8x4(wv[i][2], unsafe { XS[b + 4] }, unsafe { XS[b + 5] }, d);
        let d = dot_i8x4(wv[i][3], unsafe { XS[b + 6] }, unsafe { XS[b + 7] }, d);
        acc = d.mul_add(f16_to_f32(sv[i]), acc);
    }
    let acc = warp_sum(acc);
    if lane == 0 {
        unsafe { *part.add(s * DI_ROWS + row) = acc };
    }
}

/// `hc_act` + the `up` projection + `hc_mix`. Every CTA sums the 4 stream
/// parts of `q4_hc_down_k` (stream order) into `lo = silu(d / 4)` (f16, in
/// shared memory; CTA 0 also stores it to `lo_out`, and with `has_inj` the
/// inject weights `inj = 2 sigmoid(d / 4)` of rows 256..260 to `inj_out`).
/// Then a group of 16 lanes per channel `c` dots the 4 rows `s * 2048 + c`
/// of `up` (Q8_0 `[RESID, 256]`, loaded before the PDL wait) with `lo`, and
/// `m[c] = f16(sum_s sigmoid(g_s) * xn[s, c] / 4)` (stream order).
/// Grid: (2048 / 16), 256 threads.
#[kernel]
#[launch_bounds(256, 1)]
pub unsafe fn q4_hc_up_mix_k(
    m: *mut u16,
    lo_out: *mut u16,
    inj_out: *mut f32,
    part: *const f32,
    xn: *const u16,
    w: *const u8,
    sc: *const u8,
    has_inj: u32,
) {
    const LPR: usize = 16;
    static mut LO: SharedArray<u16, 256> = SharedArray::UNINIT;
    let tid = thread::threadIdx_x() as usize;
    let lane = tid % 32;
    let sub = lane % LPR;
    let c = thread::blockIdx_x() as usize * (thread::blockDim_x() as usize / LPR) + tid / LPR;
    // Row s * 2048 + c is 256 int8 = 16 chunks: chunk `sub` of each.
    let mut wv = [[0u32; 4]; 4];
    let mut sv = [0u32; 4];
    #[unroll]
    for r in 0..4usize {
        let row = r * HID + c;
        wv[r] = unsafe { ldg_nc_v4(w.add(row * RANK + sub * 16)) };
        sv[r] = unsafe { ldg_nc_u16(sc.add((row * (RANK / 32) + sub / 2) * 2)) };
    }
    unsafe {
        pdl_wait();
        pdl_launch();
    }
    {
        let p0 = unsafe { ldg_f32(part.add(tid)) };
        let p1 = unsafe { ldg_f32(part.add(DI_ROWS + tid)) };
        let p2 = unsafe { ldg_f32(part.add(2 * DI_ROWS + tid)) };
        let p3 = unsafe { ldg_f32(part.add(3 * DI_ROWS + tid)) };
        let z = (((p0 + p1) + p2) + p3) * 0.25f32;
        let l = f32_to_f16(z * sigmoid(z));
        unsafe { LO[tid] = l };
        if thread::blockIdx_x() == 0 {
            unsafe { *lo_out.add(tid) = l };
            if has_inj == 1 && tid < 4 {
                let r = RANK + tid;
                let q0 = unsafe { ldg_f32(part.add(r)) };
                let q1 = unsafe { ldg_f32(part.add(DI_ROWS + r)) };
                let q2 = unsafe { ldg_f32(part.add(2 * DI_ROWS + r)) };
                let q3 = unsafe { ldg_f32(part.add(3 * DI_ROWS + r)) };
                let zi = (((q0 + q1) + q2) + q3) * 0.25f32;
                unsafe { *inj_out.add(tid) = 2.0f32 * sigmoid(zi) };
            }
        }
    }
    thread::sync_threads();
    // Chunk `sub` of lo: values 16 sub .. 16 sub + 16.
    let mut xl = [0u32; 8];
    #[unroll]
    for j in 0..8usize {
        let a = unsafe { LO[sub * 16 + 2 * j] } as u32;
        let b = unsafe { LO[sub * 16 + 2 * j + 1] } as u32;
        xl[j] = a | (b << 16);
    }
    let mut g = [0.0f32; 4];
    #[unroll]
    for r in 0..4usize {
        let d = dot_i8x4(wv[r][0], xl[0], xl[1], 0.0);
        let d = dot_i8x4(wv[r][1], xl[2], xl[3], d);
        let d = dot_i8x4(wv[r][2], xl[4], xl[5], d);
        let d = dot_i8x4(wv[r][3], xl[6], xl[7], d);
        g[r] = group_sum::<16>(d.mul_add(f16_to_f32(sv[r]), 0.0f32));
    }
    if sub == 0 {
        let x0 = f16_to_f32(unsafe { *xn.add(c) } as u32);
        let x1 = f16_to_f32(unsafe { *xn.add(HID + c) } as u32);
        let x2 = f16_to_f32(unsafe { *xn.add(2 * HID + c) } as u32);
        let x3 = f16_to_f32(unsafe { *xn.add(3 * HID + c) } as u32);
        let mut a = 0.0f32;
        a += sigmoid(g[0]) * x0;
        a += sigmoid(g[1]) * x1;
        a += sigmoid(g[2]) * x2;
        a += sigmoid(g[3]) * x3;
        unsafe { *m.add(c) = f32_to_f16(a * 0.25f32) };
    }
}

// ---- MoE block in 3 launches ------------------------------------------------

/// Router GEMV (f16 `[264, 2048]` weights and input, f32 sums) and the
/// softmax top-8 (`route_top8`'s contract: selection by logit, ties to the
/// lower id, weights = softmax over the 8 chosen logits). Warp `w` of CTA
/// `b` takes row `4 b + w` (its weights in registers before the PDL wait);
/// all 264 logits go to `logits` (column 256 = the shared-expert gate). The
/// last CTA (counter `cnt[0]`, reset by it) ranks the 256 routed logits on
/// one warp (lane `l` owns experts `8 l .. 8 l + 8`). Grid: (66), 128 threads.
#[kernel]
#[launch_bounds(128, 1)]
pub unsafe fn q4_router_k(
    idx_out: *mut i32,
    w_out: *mut f32,
    logits: *mut f32,
    router: *const u32,
    xin: *const u32,
    cnt: *mut u32,
) {
    static mut LAST: SharedArray<u32, 1> = SharedArray::UNINIT;
    let tid = thread::threadIdx_x() as usize;
    let wid = tid / 32;
    let lane = tid % 32;
    let e = thread::blockIdx_x() as usize * 4 + wid;
    let mut wr = [0u32; 32];
    #[unroll]
    for i in 0..32usize {
        wr[i] = unsafe { *router.add(e * (HID / 2) + lane + 32 * i) };
    }
    unsafe {
        pdl_wait();
        pdl_launch();
    }
    let mut acc = 0.0f32;
    #[unroll]
    for i in 0..32usize {
        let xv = unsafe { *xin.add(lane + 32 * i) };
        let (w0, w1) = cvt_f32x2_f16x2(wr[i]);
        let (x0, x1) = cvt_f32x2_f16x2(xv);
        acc = w0.mul_add(x0, acc);
        acc = w1.mul_add(x1, acc);
    }
    let lg = warp_sum(acc);
    if lane == 0 {
        unsafe { *logits.add(e) = lg };
        threadfence();
    }
    thread::sync_threads();
    if tid == 0 {
        threadfence();
        let ctr = unsafe { DeviceAtomicU32::from_ptr(cnt) };
        let old = ctr.fetch_add(1, AtomicOrdering::AcqRel);
        let last = old == thread::gridDim_x() - 1;
        if last {
            ctr.store(0, AtomicOrdering::Relaxed);
        }
        unsafe { LAST[0] = last as u32 };
    }
    thread::sync_threads();
    if unsafe { LAST[0] } == 0 || wid != 0 {
        return;
    }
    threadfence();
    let mut v = [0.0f32; 8];
    let mut kk = [0u32; 8];
    #[unroll]
    for j in 0..8usize {
        v[j] = unsafe { core::ptr::read_volatile(logits.add(lane * 8 + j)) };
        kk[j] = key(v[j]);
    }
    let mut my_id = 0i32;
    let mut my_v = 0.0f32;
    let mut r = 0u32;
    while r < 8 {
        let mut best = kk[0];
        let mut slot = 0u32;
        #[unroll]
        for j in 1..8usize {
            if kk[j] > best {
                best = kk[j];
                slot = j as u32;
            }
        }
        let mx = warp::redux_sync_max_u32(0xffff_ffff, best);
        let wl = warp::ballot_sync(0xffff_ffff, best == mx).trailing_zeros();
        let mut vl = 0.0f32;
        #[unroll]
        for j in 0..8usize {
            if slot == j as u32 {
                vl = v[j];
            }
        }
        let slot_w = warp::shuffle_sync(0xffff_ffff, slot, wl);
        let vw = warp::shuffle_f32_sync(0xffff_ffff, vl, wl);
        if lane as u32 == wl {
            #[unroll]
            for j in 0..8usize {
                if slot == j as u32 {
                    kk[j] = 0;
                }
            }
        }
        if lane as u32 == r {
            my_id = (wl * 8 + slot_w) as i32;
            my_v = vw;
        }
        r += 1;
    }
    let m0 = warp::shuffle_f32_sync(0xffff_ffff, my_v, 0);
    let ev = if lane < 8 { exp_f32(my_v - m0) } else { 0.0f32 };
    let sum = warp_sum(ev);
    if lane < 8 {
        unsafe {
            *idx_out.add(lane) = my_id;
            *w_out.add(lane) = div_rn_f32(ev, sum);
        }
    }
}

/// Routed expert gate_up (CTA rows `a < 8`, NVFP4, expert `idx[a]`, as
/// `q4_moe_up2_nvfp4`, 8 lanes per row pair) and the shared expert's gate_up
/// (`a = 8, 9`: pairs `0..256` / `256..512` of the Q8_0 `[1024, 2048]`
/// interleaved rows, 16 lanes per pair, weights loaded before the PDL
/// wait), each with plain SwiGLU into f16 `act[min(a, 8), :512]`.
/// Grid: (10, 512 / (block_threads / 8)).
#[kernel]
pub unsafe fn q4_moe_up_k(
    act: *mut u16,
    x: *const u16,
    idx: *const i32,
    w13: *const u8,
    s13: *const u8,
    g13: *const f32,
    shw: *const u8,
    shs: *const u8,
) {
    const LPR: u32 = 8;
    const SLPR: u32 = 16;
    let tid = thread::threadIdx_x();
    let lane = tid % 32;
    let a = thread::blockIdx_x();
    let (pi, lpr) = if a < 8 {
        (thread::blockIdx_y() * (thread::blockDim_x() / LPR) + tid / LPR, LPR)
    } else {
        let per_cta = thread::blockDim_x() / SLPR;
        ((a - 8) * (MOE_I as u32 / 2) + thread::blockIdx_y() * per_cta + tid / SLPR, SLPR)
    };
    let (gv, u) = if a < 8 {
        unsafe {
            pdl_wait();
            pdl_launch();
        }
        let e = unsafe { ldg_i32(idx.add(a as usize)) } as usize;
        let row = e * 2 * MOE_I + 2 * pi as usize;
        let (wrow, srow) = unsafe { (w13.add(row * (HID / 2)), s13.add(row * (HID / 16))) };
        let acc = unsafe {
            row_dot_r::<FMT_NVFP4, LPR, 9, 2, false>(
                wrow,
                HID / 2,
                srow,
                HID / 16,
                x as *const u8,
                lane % LPR,
                (HID / (32 * LPR as usize)) as u32,
            )
        };
        (
            group_sum::<LPR>(acc[0]) * unsafe { ldg_f32(g13.add(2 * e)) },
            group_sum::<LPR>(acc[1]) * unsafe { ldg_f32(g13.add(2 * e + 1)) },
        )
    } else {
        let row = 2 * pi as usize;
        let (wrow, srow) = unsafe { (shw.add(row * HID), shs.add(row * (HID / 32) * 2)) };
        let acc = unsafe {
            row_dot_r::<FMT_Q8, SLPR, 8, 2, true>(
                wrow,
                HID,
                srow,
                (HID / 32) * 2,
                x as *const u8,
                lane % SLPR,
                (HID / (16 * SLPR as usize)) as u32,
            )
        };
        (group_sum::<SLPR>(acc[0]), group_sum::<SLPR>(acc[1]))
    };
    if lane % lpr == 0 {
        let y = gv * sigmoid(gv) * u;
        let ar = if a < 8 { a } else { 8 };
        unsafe { *act.add(ar as usize * MOE_I + pi as usize) = f32_to_f16(y) };
    }
}

/// Routed down projections (NVFP4 `[2048, 512]` rows of experts `idx[0..8]`)
/// and the shared expert's (Q8_0 `[2048, 512]`, input `act` row 8), combined
/// in a fixed order, `y[c] = sum_k w_k * down_k[c] + sigmoid(logits[256]) *
/// shared[c]` (`moe_combine`'s formula), then the inject `xo[s, c] = xi[s, c]
/// + inj[s] * y[c]` (`inj == null`: `y` only). A group of 16 lanes per output
/// channel: one 16-byte chunk of each routed row and two of the shared row a
/// lane, all issued before the PDL wait (the expert ids and weights come from
/// the router, two launches back). Grid: (2048 / (block_threads / 16)).
#[kernel]
pub unsafe fn q4_moe_down_k(
    xo: *mut f32,
    xi: *const f32,
    inj: *const f32,
    y: *mut f32,
    act: *const u16,
    idx: *const i32,
    tw: *const f32,
    logits: *const f32,
    w2: *const u8,
    s2: *const u8,
    g2: *const f32,
    shw: *const u8,
    shs: *const u8,
) {
    const LPR: usize = 16;
    let tid = thread::threadIdx_x() as usize;
    let lane = tid % 32;
    let sub = lane % LPR;
    let c = thread::blockIdx_x() as usize * (thread::blockDim_x() as usize / LPR) + tid / LPR;
    let mut ids = [0usize; 8];
    let mut wv = [[0u32; 4]; 8];
    let mut sv = [0u32; 8];
    #[unroll]
    for k in 0..8usize {
        ids[k] = unsafe { ldg_i32(idx.add(k)) } as usize;
        let row = ids[k] * HID + c;
        wv[k] = unsafe { ldg_nc_v4(w2.add(row * (MOE_I / 2) + sub * 16)) };
        sv[k] = unsafe { ldg_nc_u16(s2.add(row * (MOE_I / 16) + sub * 2)) };
    }
    let mut shv = [[0u32; 4]; 2];
    let mut shsv = [0u32; 2];
    #[unroll]
    for j in 0..2usize {
        let cc = sub + LPR * j;
        shv[j] = unsafe { ldg_nc_v4(shw.add(c * MOE_I + cc * 16)) };
        shsv[j] = unsafe { ldg_nc_u16(shs.add(c * (MOE_I / 32) * 2 + (cc / 2) * 2)) };
    }
    // Router outputs (two launches back), the inject weights (three back)
    // and this channel's residual (four or more back) are complete before
    // the up kernel triggered this launch: load them before the wait too.
    let mut gw = [0.0f32; 8];
    #[unroll]
    for k in 0..8usize {
        gw[k] = unsafe { ldg_f32(g2.add(ids[k])) } * unsafe { ldg_f32(tw.add(k)) };
    }
    let gate_l = unsafe { ldg_f32(logits.add(256)) };
    let has_inj = sub < 4 && !inj.is_null();
    let (iv, xv) = if has_inj {
        unsafe { (ldg_f32(inj.add(sub)), ldg_f32(xi.add(sub * HID + c))) }
    } else {
        (0.0f32, 0.0f32)
    };
    unsafe {
        pdl_wait();
        pdl_launch();
    }
    let ab = act as *const u8;
    let mut yk = [0.0f32; 8];
    #[unroll]
    for k in 0..8usize {
        let xp = unsafe { ab.add(k * MOE_I * 2 + sub * 64) };
        let xa = unsafe { ldg_v4(xp) };
        let xb = unsafe { ldg_v4(xp.add(16)) };
        let xc = unsafe { ldg_v4(xp.add(32)) };
        let xd = unsafe { ldg_v4(xp.add(48)) };
        let w = wv[k];
        let d0 = dot_e2m1x8(w[0], xa, 0.0);
        let d0 = dot_e2m1x8(w[1], xb, d0);
        let d1 = dot_e2m1x8(w[2], xc, 0.0);
        let d1 = dot_e2m1x8(w[3], xd, d1);
        let (s0, s1) = cvt_f32x2_f16x2(cvt_rn_f16x2_e4m3x2(sv[k] as u16));
        let acc = d0.mul_add(s0, 0.0f32);
        yk[k] = d1.mul_add(s1, acc);
    }
    let mut sh = 0.0f32;
    #[unroll]
    for j in 0..2usize {
        let cc = sub + LPR * j;
        let xp = unsafe { ab.add(8 * MOE_I * 2 + cc * 32) };
        let xa = unsafe { ldg_v4(xp) };
        let xb = unsafe { ldg_v4(xp.add(16)) };
        let w = shv[j];
        let d = dot_i8x4(w[0], xa[0], xa[1], 0.0);
        let d = dot_i8x4(w[1], xa[2], xa[3], d);
        let d = dot_i8x4(w[2], xb[0], xb[1], d);
        let d = dot_i8x4(w[3], xb[2], xb[3], d);
        sh = d.mul_add(f16_to_f32(shsv[j]), sh);
    }
    #[unroll]
    for k in 0..8usize {
        yk[k] = group_sum::<16>(yk[k]);
    }
    let sh = group_sum::<16>(sh);
    let mut r = 0.0f32;
    #[unroll]
    for k in 0..8usize {
        r += (yk[k] * 16384.0f32) * gw[k];
    }
    let out = r + sh * sigmoid(gate_l);
    if sub == 0 && !y.is_null() {
        unsafe { *y.add(c) = out };
    }
    if has_inj {
        unsafe { *xo.add(sub * HID + c) = xv + out * iv };
    }
}
