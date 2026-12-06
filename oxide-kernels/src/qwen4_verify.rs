//! Qwen4-35B-A3B multi-row kernels for speculative verify (`nr` = 2..16 rows
//! of one chunk; MTP verifies 2-4, n-gram up to 16). Host side:
//! `src/qwen4/simt_verify.rs`.
//!
//! Most kernels are the one-token kernels of `qwen4.rs` with a row index
//! folded into the grid (`blockIdx.x = block * nr + q`, so the CTAs of one
//! weight block run side by side and every row after the first reads the
//! block's weights from L2): each row's arithmetic is the one-token
//! kernel's, so a verify row is bit-identical to decoding that token alone
//! through the fused T=1 path. Expert weights are read from DRAM once per
//! distinct expert of the block (the L2 serves the repeats), which is the
//! dedup the verify cost model needs without a union pass.
//!
//! - `q4v_hc_down_k` / `q4v_hc_up_mix_k`: the HC mixer (`q4_hc_down_k` /
//!   `q4_hc_up_mix_k`), split-K parts in `[nr, 4, 264]`.
//! - `q4v_router_k`: the router GEMV for all rows with the weights in
//!   registers (read once), then the last CTA ranks every row (one warp per
//!   row, `q4_router_k`'s top-8).
//! - `q4v_moe_up_k` / `q4v_moe_down_k`: routed + shared gate_up, and routed +
//!   shared down with the fixed-order combine and the inject, per row.
//! - `q4v_q8_mma_inj_w*_n*`: the tensor-core multi-row Q8_0 GEMM
//!   (`verify.rs` `gemm_q8_mma_*`, time flat in rows) with the residual
//!   inject in its epilogue (`X' = X + inj[s] * y` for the 4 streams) and an
//!   optional `y` store.
//!
//! PDL as in `qwen4.rs`: weights (and data at least two launches old) load
//! before `griddepcontrol.wait`.

use crate::gemv::{
    FMT_NVFP4, FMT_Q8, dot_e2m1x8, dot_i8x4, f16_to_f32, group_sum, ldg_f32, ldg_i32, ldg_nc_u16, ldg_nc_v4, ldg_v4,
    pdl_launch, pdl_wait, row_dot_r,
};
use crate::verify::{a_frags, dot4, i8x4_f32, ldg_nc_v2};
use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::convert::{cvt_f16x2_f32, cvt_f32x2_f16x2, cvt_rn_f16x2_e4m3x2};
use cuda_device::fence::threadfence;
use cuda_device::float::{div_rn_f32, ex2_approx_f32, sqrt_rn_f32};
use cuda_device::{SharedArray, device, kernel, launch_bounds, thread, warp};

const HID: usize = 2048;
const RESID: usize = 4 * HID;
/// `down_inject` rows (256 lo | 4 inject | 4 zero).
const DI_ROWS: usize = 264;
const RANK: usize = 256;
const MOE_I: usize = 512;
/// Router rows (256 routed | shared gate | 7 pad).
const ROUTER_ROWS: usize = 264;
/// `act` rows per verify row: 8 routed + 1 shared.
const ACT_ROWS: usize = 9;
const LOG2E: f32 = 1.442_695_040_888_963_4;

#[inline(always)]
fn exp_f32(x: f32) -> f32 {
    ex2_approx_f32(x * LOG2E)
}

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

#[inline(always)]
fn key(x: f32) -> u32 {
    let b = x.to_bits();
    if b & 0x8000_0000 != 0 { !b } else { b | 0x8000_0000 }
}

// ---- Hyper-connection mixer, nr rows ----------------------------------------

/// `q4_hc_down_k` for row `q = blockIdx.x % nr` of `x` (`[nr, RESID]` f32):
/// group `g = blockIdx.x / nr`, stream `s = blockIdx.y`. Writes `xn` row `q`
/// (`[nr, RESID]` f16, CTAs with `g == 0`) and `part[q, s, row]`
/// (`[nr, 4, 264]` f32). Grid: (groups * nr, 4), 256 threads.
#[kernel]
#[launch_bounds(256, 1)]
pub unsafe fn q4v_hc_down_k(
    xn: *mut u16,
    part: *mut f32,
    x: *const f32,
    nw: *const f32,
    w: *const u8,
    sc: *const u8,
    eps: f32,
    nr: u32,
) {
    static mut XS: SharedArray<u32, 1024> = SharedArray::UNINIT;
    static mut RED: SharedArray<f32, 8> = SharedArray::UNINIT;
    let tid = thread::threadIdx_x() as usize;
    let wid = tid / 32;
    let lane = tid % 32;
    let g = (thread::blockIdx_x() / nr) as usize;
    let q = (thread::blockIdx_x() % nr) as usize;
    let s = thread::blockIdx_y() as usize;
    let row = g * 8 + wid;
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
    let xp = unsafe { (x as *const u8).add((q * RESID + s * HID + tid * 8) * 4) };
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
        let dst = unsafe { (xn as *mut u32).add((q * RESID + s * HID + tid * 8) / 2) };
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
        unsafe { *part.add((q * 4 + s) * DI_ROWS + row) = acc };
    }
}

/// `q4_hc_up_mix_k` for row `q = blockIdx.x % nr`, channel group
/// `blockIdx.x / nr`: parts `[nr, 4, 264]`, `xn` `[nr, RESID]` f16, `m`
/// `[nr, 2048]` f16, `lo_out` `[nr, 256]` f16, `inj_out` `[nr, 4]` f32.
/// Grid: (128 * nr), 256 threads.
#[kernel]
#[launch_bounds(256, 1)]
pub unsafe fn q4v_hc_up_mix_k(
    m: *mut u16,
    lo_out: *mut u16,
    inj_out: *mut f32,
    part: *const f32,
    xn: *const u16,
    w: *const u8,
    sc: *const u8,
    has_inj: u32,
    nr: u32,
) {
    const LPR: usize = 16;
    static mut LO: SharedArray<u16, 256> = SharedArray::UNINIT;
    let tid = thread::threadIdx_x() as usize;
    let lane = tid % 32;
    let sub = lane % LPR;
    let cg = (thread::blockIdx_x() / nr) as usize;
    let q = (thread::blockIdx_x() % nr) as usize;
    let c = cg * (thread::blockDim_x() as usize / LPR) + tid / LPR;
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
    let part = unsafe { part.add(q * 4 * DI_ROWS) };
    {
        let p0 = unsafe { ldg_f32(part.add(tid)) };
        let p1 = unsafe { ldg_f32(part.add(DI_ROWS + tid)) };
        let p2 = unsafe { ldg_f32(part.add(2 * DI_ROWS + tid)) };
        let p3 = unsafe { ldg_f32(part.add(3 * DI_ROWS + tid)) };
        let z = (((p0 + p1) + p2) + p3) * 0.25f32;
        let l = f32_to_f16(z * sigmoid(z));
        unsafe { LO[tid] = l };
        if cg == 0 {
            unsafe { *lo_out.add(q * RANK + tid) = l };
            if has_inj == 1 && tid < 4 {
                let r = RANK + tid;
                let q0 = unsafe { ldg_f32(part.add(r)) };
                let q1 = unsafe { ldg_f32(part.add(DI_ROWS + r)) };
                let q2 = unsafe { ldg_f32(part.add(2 * DI_ROWS + r)) };
                let q3 = unsafe { ldg_f32(part.add(3 * DI_ROWS + r)) };
                let zi = (((q0 + q1) + q2) + q3) * 0.25f32;
                unsafe { *inj_out.add(q * 4 + tid) = 2.0f32 * sigmoid(zi) };
            }
        }
    }
    thread::sync_threads();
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
        let xr = unsafe { xn.add(q * RESID) };
        let x0 = f16_to_f32(unsafe { *xr.add(c) } as u32);
        let x1 = f16_to_f32(unsafe { *xr.add(HID + c) } as u32);
        let x2 = f16_to_f32(unsafe { *xr.add(2 * HID + c) } as u32);
        let x3 = f16_to_f32(unsafe { *xr.add(3 * HID + c) } as u32);
        let mut a = 0.0f32;
        a += sigmoid(g[0]) * x0;
        a += sigmoid(g[1]) * x1;
        a += sigmoid(g[2]) * x2;
        a += sigmoid(g[3]) * x3;
        unsafe { *m.add(q * HID + c) = f32_to_f16(a * 0.25f32) };
    }
}

// ---- MoE block, nr rows -------------------------------------------------------

/// Router GEMV of `nr` rows of `xin` (`[nr, 2048]` f16) into `logits`
/// (`[nr, 264]` f32), the weights read once into registers (warp `w` of CTA
/// `b` owns row `4 b + w`); then the last CTA (counter `cnt[0]`, reset by
/// it) ranks each row's 256 routed logits on one warp (`q4_router_k`'s
/// top-8: by logit, ties to the lower id, softmax over the 8) into
/// `idx_out` / `w_out` (`[nr, 8]`). Grid: (66), 128 threads.
#[kernel]
#[launch_bounds(128, 1)]
pub unsafe fn q4v_router_k(
    idx_out: *mut i32,
    w_out: *mut f32,
    logits: *mut f32,
    router: *const u32,
    xin: *const u32,
    cnt: *mut u32,
    nr: u32,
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
    let mut q = 0usize;
    while q < nr as usize {
        let xr = unsafe { xin.add(q * (HID / 2)) };
        let mut acc = 0.0f32;
        #[unroll]
        for i in 0..32usize {
            let xv = unsafe { *xr.add(lane + 32 * i) };
            let (w0, w1) = cvt_f32x2_f16x2(wr[i]);
            let (x0, x1) = cvt_f32x2_f16x2(xv);
            acc = w0.mul_add(x0, acc);
            acc = w1.mul_add(x1, acc);
        }
        let lg = warp_sum(acc);
        if lane == 0 {
            unsafe { *logits.add(q * ROUTER_ROWS + e) = lg };
        }
        q += 1;
    }
    if lane == 0 {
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
    if unsafe { LAST[0] } == 0 {
        return;
    }
    threadfence();
    let mut q = wid;
    while q < nr as usize {
        let lr = unsafe { logits.add(q * ROUTER_ROWS) };
        let mut v = [0.0f32; 8];
        let mut kk = [0u32; 8];
        #[unroll]
        for j in 0..8usize {
            v[j] = unsafe { core::ptr::read_volatile(lr.add(lane * 8 + j)) };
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
                *idx_out.add(q * 8 + lane) = my_id;
                *w_out.add(q * 8 + lane) = div_rn_f32(ev, sum);
            }
        }
        q += 4;
    }
}

/// `q4_moe_up_k` for row `q = blockIdx.x % nr`, slot `a = blockIdx.x / nr`
/// (`a < 8` routed expert `idx[q, a]`, NVFP4; `a = 8, 9` the shared
/// expert's halves, Q8_0), SwiGLU into f16 `act[q * 9 + min(a, 8), :512]`.
/// Grid: (10 * nr, 512 / (block_threads / 8)).
#[kernel]
pub unsafe fn q4v_moe_up_k(
    act: *mut u16,
    x: *const u16,
    idx: *const i32,
    w13: *const u8,
    s13: *const u8,
    g13: *const f32,
    shw: *const u8,
    shs: *const u8,
    nr: u32,
) {
    const LPR: u32 = 8;
    const SLPR: u32 = 16;
    let tid = thread::threadIdx_x();
    let lane = tid % 32;
    let a = thread::blockIdx_x() / nr;
    let q = (thread::blockIdx_x() % nr) as usize;
    let xq = unsafe { (x as *const u8).add(q * HID * 2) };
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
        let e = unsafe { ldg_i32(idx.add(q * 8 + a as usize)) } as usize;
        let row = e * 2 * MOE_I + 2 * pi as usize;
        let (wrow, srow) = unsafe { (w13.add(row * (HID / 2)), s13.add(row * (HID / 16))) };
        let acc = unsafe {
            row_dot_r::<FMT_NVFP4, LPR, 9, 2, false>(wrow, HID / 2, srow, HID / 16, xq, lane % LPR, (HID / (32 * LPR as usize)) as u32)
        };
        (
            group_sum::<LPR>(acc[0]) * unsafe { ldg_f32(g13.add(2 * e)) },
            group_sum::<LPR>(acc[1]) * unsafe { ldg_f32(g13.add(2 * e + 1)) },
        )
    } else {
        let row = 2 * pi as usize;
        let (wrow, srow) = unsafe { (shw.add(row * HID), shs.add(row * (HID / 32) * 2)) };
        let acc = unsafe {
            row_dot_r::<FMT_Q8, SLPR, 8, 2, true>(wrow, HID, srow, (HID / 32) * 2, xq, lane % SLPR, (HID / (16 * SLPR as usize)) as u32)
        };
        (group_sum::<SLPR>(acc[0]), group_sum::<SLPR>(acc[1]))
    };
    if lane % lpr == 0 {
        let y = gv * sigmoid(gv) * u;
        let ar = if a < 8 { a as usize } else { 8 };
        unsafe { *act.add((q * ACT_ROWS + ar) * MOE_I + pi as usize) = f32_to_f16(y) };
    }
}

/// `q4_moe_down_k` for row `q = blockIdx.x % nr`, channel group
/// `blockIdx.x / nr`: routed (`idx[q, :]`, weights `tw[q, :]`) + shared
/// down from `act` rows `q * 9 ..`, combined with the gate `logits[q,
/// 256]` into `y[q]` (`[nr, 2048]`, optional) and the inject `xo[q, s, c] =
/// xi[q, s, c] + inj[q, s] * y[q, c]` (`inj == null`: `y` only).
/// Grid: (2048 / (block_threads / 16) * nr).
#[kernel]
pub unsafe fn q4v_moe_down_k(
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
    nr: u32,
) {
    const LPR: usize = 16;
    let tid = thread::threadIdx_x() as usize;
    let lane = tid % 32;
    let sub = lane % LPR;
    let cg = (thread::blockIdx_x() / nr) as usize;
    let q = (thread::blockIdx_x() % nr) as usize;
    let c = cg * (thread::blockDim_x() as usize / LPR) + tid / LPR;
    let idx = unsafe { idx.add(q * 8) };
    let tw = unsafe { tw.add(q * 8) };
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
    let mut gw = [0.0f32; 8];
    #[unroll]
    for k in 0..8usize {
        gw[k] = unsafe { ldg_f32(g2.add(ids[k])) } * unsafe { ldg_f32(tw.add(k)) };
    }
    let gate_l = unsafe { ldg_f32(logits.add(q * ROUTER_ROWS + 256)) };
    let has_inj = sub < 4 && !inj.is_null();
    let o = q * RESID + sub * HID + c;
    let (iv, xv) = if has_inj { unsafe { (ldg_f32(inj.add(q * 4 + sub)), ldg_f32(xi.add(o))) } } else { (0.0f32, 0.0f32) };
    unsafe {
        pdl_wait();
        pdl_launch();
    }
    let ab = unsafe { (act as *const u8).add(q * ACT_ROWS * MOE_I * 2) };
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
        unsafe { *y.add(q * HID + c) = out };
    }
    if has_inj {
        unsafe { *xo.add(o) = xv + out * iv };
    }
}

// ---- Dense Q8_0 multi-row GEMM on the tensor cores + inject ------------------

/// `verify.rs`'s `q8_mma_body` (`W` warps splitting K, `NT` 8-row n-tiles,
/// rows `0..nr` of `x` `[nr, k]` f16) with the epilogue `y[q, r]` (row
/// stride `ldy`; `y == null`: none) and, with `inj != null`, `xo[q, s, r] =
/// xi[q, s, r] + inj[q, s] * y[q, r]` (stream width `m`, `[nr, 4, m]`).
#[device]
unsafe fn q8_mma_inj_body<const W: usize, const NT: usize, const NB: usize>(
    red: *mut f32,
    y: *mut f32,
    xo: *mut f32,
    xi: *const f32,
    inj: *const f32,
    x: *const u16,
    w: *const i8,
    s: *const u16,
    m: u32,
    k: u32,
    nr: u32,
    ldy: u32,
) {
    let tid = thread::threadIdx_x() as usize;
    let wi = tid / 32;
    let lane = tid % 32;
    let g = lane / 4;
    let t = lane % 4;
    let ku = k as usize;
    let mu = m as usize;
    let row0 = thread::blockIdx_x() as usize * 16;
    let ra = if row0 + g < mu { row0 + g } else { mu - 1 };
    let rb = if row0 + g + 8 < mu { row0 + g + 8 } else { mu - 1 };
    let wa = unsafe { (w as *const u8).add(ra * ku + 8 * t) };
    let wb = unsafe { (w as *const u8).add(rb * ku + 8 * t) };
    let sa = unsafe { (s as *const u8).add(ra * (ku / 32) * 2) };
    let sb = unsafe { (s as *const u8).add(rb * (ku / 32) * 2) };
    let mut xp = [core::ptr::null::<u8>(); NT];
    #[unroll]
    for nt in 0..NT {
        let n = nt * 8 + g;
        let n = if n < nr as usize { n } else { nr as usize - 1 };
        xp[nt] = unsafe { (x as *const u8).add((n * ku + 8 * t) * 2) };
    }
    let nblk = ku / 32;
    let per = nblk / W;
    let b0 = wi * per;
    let mut acc = [[0.0f32; 4]; NT];
    let mut base = 0usize;
    let mut first = true;
    while base < per {
        let mut wva = [[0u32; 2]; NB];
        let mut wvb = [[0u32; 2]; NB];
        let mut sva = [0u32; NB];
        let mut svb = [0u32; NB];
        #[unroll]
        for j in 0..NB {
            if base + j < per {
                let b = b0 + base + j;
                wva[j] = unsafe { ldg_nc_v2(wa.add(b * 32)) };
                wvb[j] = unsafe { ldg_nc_v2(wb.add(b * 32)) };
                sva[j] = unsafe { ldg_nc_u16(sa.add(b * 2)) };
                svb[j] = unsafe { ldg_nc_u16(sb.add(b * 2)) };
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
            if base + j < per {
                let b = b0 + base + j;
                let fr = a_frags(wva[j], wvb[j]);
                let fa = f16_to_f32(sva[j]);
                let fb = f16_to_f32(svb[j]);
                #[unroll]
                for nt in 0..NT {
                    let xv = unsafe { ldg_v4(xp[nt].add(b * 64)) };
                    let d = unsafe { cuda_device::wmma::mma_m16n8k16_f32_f16([0.0; 4], fr[0], [xv[0], xv[1]]) };
                    let d = unsafe { cuda_device::wmma::mma_m16n8k16_f32_f16(d, fr[1], [xv[2], xv[3]]) };
                    acc[nt][0] = d[0].mul_add(fa, acc[nt][0]);
                    acc[nt][1] = d[1].mul_add(fa, acc[nt][1]);
                    acc[nt][2] = d[2].mul_add(fb, acc[nt][2]);
                    acc[nt][3] = d[3].mul_add(fb, acc[nt][3]);
                }
            }
        }
        base += NB;
    }
    if W > 1 {
        if wi > 0 {
            #[unroll]
            for nt in 0..NT {
                #[unroll]
                for e in 0..4usize {
                    unsafe { *red.add(((wi - 1) * NT * 4 + nt * 4 + e) * 32 + lane) = acc[nt][e] };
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
            for nt in 0..NT {
                #[unroll]
                for e in 0..4usize {
                    acc[nt][e] += unsafe { *red.add(((v - 1) * NT * 4 + nt * 4 + e) * 32 + lane) };
                }
            }
            v += 1;
        }
    }
    #[unroll]
    for nt in 0..NT {
        #[unroll]
        for e in 0..4usize {
            let col = nt * 8 + 2 * t + (e & 1);
            let row = row0 + g + if e >= 2 { 8 } else { 0 };
            if col < nr as usize && row < mu {
                let v = acc[nt][e];
                if !y.is_null() {
                    unsafe { *y.add(col * ldy as usize + row) = v };
                }
                if !inj.is_null() {
                    #[unroll]
                    for st in 0..4usize {
                        let o = (col * 4 + st) * mu + row;
                        let iv = unsafe { ldg_f32(inj.add(col * 4 + st)) };
                        let xv = unsafe { ldg_f32(xi.add(o)) };
                        unsafe { *xo.add(o) = xv + v * iv };
                    }
                }
            }
        }
    }
}

macro_rules! q8_mma_inj_variant {
    ($name:ident, $w:literal, $nt:literal, $nb:literal) => {
        #[kernel]
        pub unsafe fn $name(
            y: *mut f32,
            xo: *mut f32,
            xi: *const f32,
            inj: *const f32,
            x: *const u16,
            w: *const i8,
            s: *const u16,
            m: u32,
            k: u32,
            nr: u32,
            ldy: u32,
        ) {
            static mut RED: SharedArray<f32, { ($w - 1) * $nt * 4 * 32 + 1 }> = SharedArray::UNINIT;
            let red = unsafe { SharedArray::as_raw_mut_ptr(&raw mut RED) };
            unsafe { q8_mma_inj_body::<$w, $nt, $nb>(red, y, xo, xi, inj, x, w, s, m, k, nr, ldy) }
        }
    };
}

q8_mma_inj_variant!(q4v_q8_mma_inj_w4_n1, 4, 1, 6);
q8_mma_inj_variant!(q4v_q8_mma_inj_w8_n1, 8, 1, 6);
q8_mma_inj_variant!(q4v_q8_mma_inj_w4_n2, 4, 2, 6);
q8_mma_inj_variant!(q4v_q8_mma_inj_w8_n2, 8, 2, 6);

// ---- Dense Q8_0 multi-row FMA GEMV with an output row stride (lm_head) ------

/// `verify.rs`'s `q8_rows_body` (rows `0..nr` of `x` `[nr, k]`) writing
/// `out[q * ldo + r]` (skipped when null): the verify lm_head into `[rows,
/// VOCAB_PAD]` logits; with `inj` non-null also `X' = X + inj ⊗ y` (`m ==
/// HIDDEN`, as `q4v_q8_mma_inj`) for the out_proj at 1-2 rows.
/// Weights converted once per 16-value chunk, activations re-read per row.
#[device]
unsafe fn q8_rows_ld_body<const LPR: u32, const NB: usize, const MR: usize>(
    out: *mut f32,
    xo: *mut f32,
    xi: *const f32,
    inj: *const f32,
    x: *const u16,
    w: *const i8,
    s: *const u16,
    m: u32,
    k: u32,
    nr: u32,
    ldo: u32,
) {
    let tid = thread::threadIdx_x();
    let lane = tid % 32;
    let rpw = 32 / LPR;
    let row = (thread::blockIdx_x() * (thread::blockDim_x() / 32) + tid / 32) * rpw + lane / LPR;
    let r = if row < m { row } else { m - 1 };
    let ku = k as usize;
    let wrow = unsafe { (w as *const u8).add(r as usize * ku) };
    let srow = unsafe { (s as *const u8).add(r as usize * (ku / 32) * 2) };
    let xs = ku * 2;
    let xb = x as *const u8;
    let sub = lane % LPR;
    let n_it = k / (16 * LPR);
    let mut acc = [0.0f32; MR];
    let mut base = 0u32;
    let mut first = true;
    while base < n_it {
        let mut wv = [[0u32; 4]; NB];
        let mut sv = [0u32; NB];
        #[unroll]
        for j in 0..NB {
            let it = base + j as u32;
            if it < n_it {
                let c = (it * LPR + sub) as usize;
                wv[j] = unsafe { ldg_nc_v4(wrow.add(c * 16)) };
                sv[j] = unsafe { ldg_nc_u16(srow.add((c / 2) * 2)) };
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
            let it = base + j as u32;
            if it < n_it {
                let c = (it * LPR + sub) as usize;
                let sc = f16_to_f32(sv[j]);
                let w0 = i8x4_f32(wv[j][0]);
                let w1 = i8x4_f32(wv[j][1]);
                let w2 = i8x4_f32(wv[j][2]);
                let w3 = i8x4_f32(wv[j][3]);
                #[unroll]
                for q in 0..MR {
                    if (q as u32) < nr {
                        let xp = unsafe { xb.add(q * xs + c * 32) };
                        let xa = unsafe { ldg_v4(xp) };
                        let xc = unsafe { ldg_v4(xp.add(16)) };
                        let d = dot4(w0, xa[0], xa[1], 0.0);
                        let d = dot4(w1, xa[2], xa[3], d);
                        let d = dot4(w2, xc[0], xc[1], d);
                        let d = dot4(w3, xc[2], xc[3], d);
                        acc[q] = d.mul_add(sc, acc[q]);
                    }
                }
            }
        }
        base += NB as u32;
    }
    #[unroll]
    for q in 0..MR {
        if (q as u32) < nr {
            let v = group_sum::<LPR>(acc[q]);
            if sub == (q as u32) % LPR && row < m {
                if !out.is_null() {
                    unsafe { *out.add(q * ldo as usize + row as usize) = v };
                }
                if !inj.is_null() {
                    // X' = X + inj ⊗ y (`q4v_q8_mma_inj`'s epilogue).
                    #[unroll]
                    for st in 0..4usize {
                        let o = (q * 4 + st) * m as usize + row as usize;
                        let iv = unsafe { ldg_f32(inj.add(q * 4 + st)) };
                        let xv = unsafe { ldg_f32(xi.add(o)) };
                        unsafe { *xo.add(o) = xv + v * iv };
                    }
                }
            }
        }
    }
}

macro_rules! q8_rows_ld_variant {
    ($name:ident, $lpr:literal, $nb:literal, $mr:literal) => {
        #[kernel]
        pub unsafe fn $name(
            out: *mut f32,
            xo: *mut f32,
            xi: *const f32,
            inj: *const f32,
            x: *const u16,
            w: *const i8,
            s: *const u16,
            m: u32,
            k: u32,
            nr: u32,
            ldo: u32,
        ) {
            unsafe { q8_rows_ld_body::<$lpr, $nb, $mr>(out, xo, xi, inj, x, w, s, m, k, nr, ldo) }
        }
    };
}

q8_rows_ld_variant!(q4v_q8_rows_ld_l32_nb3_r4, 32, 3, 4);
q8_rows_ld_variant!(q4v_q8_rows_ld_l16_nb2_r8, 16, 2, 8);

// ---- Exact dense rows: the T = 1 GEMV arithmetic, rows sharing weights ------

/// `row_dot::<FMT_Q8, LPR, NB, true>` (`gemv.rs`) for `nr <= NR` activation
/// rows at `x + q * xs` sharing each weight chunk's loads: per row the same
/// operations in the same order as `row_dot` (so the same bits as the
/// T = 1 GEMV), the weights read once.
#[device]
unsafe fn row_dot_q8_x<const LPR: u32, const NB: usize, const NR: usize>(
    wrow: *const u8,
    srow: *const u8,
    x: *const u8,
    xs: usize,
    nr: usize,
    sub: u32,
    n_it: u32,
) -> [f32; NR] {
    let mut acc = [0.0f32; NR];
    let mut base = 0u32;
    let mut first = true;
    while base < n_it {
        let mut wv = [[0u32; 4]; NB];
        let mut sv = [0u32; NB];
        #[unroll]
        for j in 0..NB {
            let it = base + j as u32;
            if it < n_it {
                let c = (it * LPR + sub) as usize;
                wv[j] = unsafe { ldg_nc_v4(wrow.add(c * 16)) };
                sv[j] = unsafe { ldg_nc_u16(srow.add((c / 2) * 2)) };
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
            let it = base + j as u32;
            if it < n_it {
                let c = (it * LPR + sub) as usize;
                let w = wv[j];
                let sc = f16_to_f32(sv[j]);
                #[unroll]
                for q in 0..NR {
                    if q < nr {
                        let xp = unsafe { x.add(q * xs + c * 32) };
                        let xa = unsafe { ldg_v4(xp) };
                        let xb = unsafe { ldg_v4(xp.add(16)) };
                        let d = dot_i8x4(w[0], xa[0], xa[1], 0.0);
                        let d = dot_i8x4(w[1], xa[2], xa[3], d);
                        let d = dot_i8x4(w[2], xb[0], xb[1], d);
                        let d = dot_i8x4(w[3], xb[2], xb[3], d);
                        acc[q] = d.mul_add(sc, acc[q]);
                    }
                }
            }
        }
        base += NB as u32;
    }
    acc
}

/// `gemv_q8_body` (`gemv.rs`) for tokens `XR * blockIdx.y ..` (`< nr`) of
/// `x` (`[nr, k]` f16) into `out[q * ldo + r]`: each row bit-identical to
/// plain decode's T = 1 GEMV of the same `LPR` / `NB` / block size, the
/// weights read once per token group. Grid: `(ceil(m / rows_per_cta),
/// ceil(nr / XR))`.
#[inline(always)]
unsafe fn gemv_q8_rows_body<const LPR: u32, const NB: usize, const XR: usize>(
    out: *mut f32,
    x: *const u16,
    w: *const i8,
    s: *const u16,
    m: u32,
    k: u32,
    nr: u32,
    ldo: u32,
) {
    let tid = thread::threadIdx_x();
    let lane = tid % 32;
    let rpw = 32 / LPR;
    let q0 = thread::blockIdx_y() as usize * XR;
    let n = (nr as usize - q0).min(XR);
    let row = (thread::blockIdx_x() * (thread::blockDim_x() / 32) + tid / 32) * rpw + lane / LPR;
    let r = if row < m { row } else { m - 1 };
    let ku = k as usize;
    let wrow = unsafe { (w as *const u8).add(r as usize * ku) };
    let srow = unsafe { (s as *const u8).add(r as usize * (ku / 32) * 2) };
    let xrow = unsafe { (x as *const u8).add(q0 * ku * 2) };
    let acc = unsafe { row_dot_q8_x::<LPR, NB, XR>(wrow, srow, xrow, ku * 2, n, lane % LPR, k / (16 * LPR)) };
    for q in 0..XR {
        if q < n {
            let v = group_sum::<LPR>(acc[q]);
            if lane % LPR == 0 && row < m {
                unsafe { *out.add((q0 + q) * ldo as usize + row as usize) = v };
            }
        }
    }
}

macro_rules! q8_rows_exact {
    ($name:ident, $lpr:literal, $nb:literal, $xr:literal) => {
        #[kernel]
        pub unsafe fn $name(out: *mut f32, x: *const u16, w: *const i8, s: *const u16, m: u32, k: u32, nr: u32, ldo: u32) {
            unsafe { gemv_q8_rows_body::<$lpr, $nb, $xr>(out, x, w, s, m, k, nr, ldo) }
        }
    };
}

// The `simt::q8_choice` kernels: `gemv_q8_l32` (32, 6), `gemv_q8_l16_nb2`,
// `gemv_q8_l32_nb3` (lm_head); `_x{1,2,4}` = tokens per CTA.
q8_rows_exact!(q4v_gemv_q8_rows_l32_x1, 32, 6, 1);
q8_rows_exact!(q4v_gemv_q8_rows_l32_x2, 32, 6, 2);
q8_rows_exact!(q4v_gemv_q8_rows_l32_x4, 32, 6, 4);
q8_rows_exact!(q4v_gemv_q8_rows_l16_nb2_x1, 16, 2, 1);
q8_rows_exact!(q4v_gemv_q8_rows_l16_nb2_x2, 16, 2, 2);
q8_rows_exact!(q4v_gemv_q8_rows_l16_nb2_x4, 16, 2, 4);
q8_rows_exact!(q4v_gemv_q8_rows_l32_nb3_x1, 32, 3, 1);
q8_rows_exact!(q4v_gemv_q8_rows_l32_nb3_x2, 32, 3, 2);
q8_rows_exact!(q4v_gemv_q8_rows_l32_nb3_x4, 32, 3, 4);

/// `gemv_q8_inject_body` (`qwen4.rs`) for tokens `XR * blockIdx.y ..`:
/// `x` row `q`, residual rows `xi` / `xo` at `q * 4 * m`, `inj` row `q`,
/// `y` row `q` (stride `m`). Bit-identical per row to
/// `q4_gemv_q8_inject_*`.
#[inline(always)]
unsafe fn gemv_q8_inject_rows_body<const LPR: u32, const NB: usize, const XR: usize>(
    xo: *mut f32,
    xi: *const f32,
    inj: *const f32,
    y: *mut f32,
    x: *const u16,
    w: *const i8,
    s: *const u16,
    m: u32,
    k: u32,
    nr: u32,
) {
    let tid = thread::threadIdx_x();
    let lane = tid % 32;
    let rpw = 32 / LPR;
    let q0 = thread::blockIdx_y() as usize * XR;
    let n = (nr as usize - q0).min(XR);
    let row = (thread::blockIdx_x() * (thread::blockDim_x() / 32) + tid / 32) * rpw + lane / LPR;
    let r = if row < m { row } else { m - 1 };
    let ku = k as usize;
    let mu = m as usize;
    let wrow = unsafe { (w as *const u8).add(r as usize * ku) };
    let srow = unsafe { (s as *const u8).add(r as usize * (ku / 32) * 2) };
    let xrow = unsafe { (x as *const u8).add(q0 * ku * 2) };
    let sub = (lane % LPR) as usize;
    let has_inj = sub < 4 && !inj.is_null();
    // Inject weights and residual rows: written several launches back.
    let mut iv = [0.0f32; XR];
    let mut xv = [0.0f32; XR];
    for q in 0..XR {
        if q < n && has_inj {
            let o = (q0 + q) * 4 * mu + sub * mu + r as usize;
            iv[q] = unsafe { ldg_f32(inj.add((q0 + q) * 4 + sub)) };
            xv[q] = unsafe { ldg_f32(xi.add(o)) };
        }
    }
    let acc = unsafe { row_dot_q8_x::<LPR, NB, XR>(wrow, srow, xrow, ku * 2, n, lane % LPR, k / (16 * LPR)) };
    for q in 0..XR {
        if q < n {
            let v = group_sum::<LPR>(acc[q]);
            if row < m {
                if sub == 0 && !y.is_null() {
                    unsafe { *y.add((q0 + q) * mu + row as usize) = v };
                }
                if has_inj {
                    let o = (q0 + q) * 4 * mu + sub * mu + r as usize;
                    unsafe { *xo.add(o) = xv[q] + v * iv[q] };
                }
            }
        }
    }
}

macro_rules! q8_inject_rows_exact {
    ($name:ident, $lpr:literal, $nb:literal, $xr:literal) => {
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
            nr: u32,
        ) {
            unsafe { gemv_q8_inject_rows_body::<$lpr, $nb, $xr>(xo, xi, inj, y, x, w, s, m, k, nr) }
        }
    };
}

q8_inject_rows_exact!(q4v_gemv_q8_inject_rows_l32_x1, 32, 6, 1);
q8_inject_rows_exact!(q4v_gemv_q8_inject_rows_l32_x2, 32, 6, 2);
q8_inject_rows_exact!(q4v_gemv_q8_inject_rows_l32_x4, 32, 6, 4);
q8_inject_rows_exact!(q4v_gemv_q8_inject_rows_l16_x1, 16, 4, 1);
q8_inject_rows_exact!(q4v_gemv_q8_inject_rows_l16_x2, 16, 4, 2);
q8_inject_rows_exact!(q4v_gemv_q8_inject_rows_l16_x4, 16, 4, 4);
