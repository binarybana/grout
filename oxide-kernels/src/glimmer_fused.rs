//! Muse Glimmer: trellis MLP projections of prefill blocks in FP8 without unpacking. The packed `3inst` weights are decoded
//! in registers to the e4m3 codes `t3_dequant8_body` writes and multiplied with `fp8::quantize`'s activations on the FP8
//! tensor cores. Host side: `PackedTrellisWeight::fused_fp8` (`src/glimmer/trellis.rs`).
//!
//! `out[r, j] = acc[r, j] * (gs[r] * alpha)`, `acc` the f32 sum of `mma.sync.m16n8k32` (e4m3) over k in order, from zero:
//! the arithmetic of `glm_gemm_fp8`, with the activations as the A operand and the weights as B.
//!
//! CTA: `WARPS` warps over the same `16 MT` rows (grid y), each warp `RN` tiles of 8 weight rows (grid x) and all of k. Per
//! 128-column block:
//! - the activation codes `[16 MT, 128]` go to shared memory by `cp.async`, `S` stages, one CTA barrier;
//! - a lane decodes its 32 weights of each tile with the GEMV's lane mapping (`t3_window`), and the warp passes them through
//!   its own shared memory to the MMA's B layout (`ldmatrix`);
//! - live 16-row tiles only (a uniform branch), so one kernel serves 1..=16 MT rows.
//!
//! A row's bits depend on nothing but its activations and the weights: not on the grid, `MT`, `RN`, `WARPS` or `t`.

use crate::glimmer::{decode_3inst_int, extract_edge, shfl_idx_u32, t3_load, t3_ptrs, t3_window};
use cuda_device::convert::{cvt_f32x2_f16x2, cvt_rn_satfinite_e4m3x2_f32};
use cuda_device::shared::cvta_generic_to_shared_u32;
use cuda_device::{DynamicSharedArray, device, kernel, launch_bounds, ptx_asm, thread};

/// Shared-memory row pitch: 128 bytes and 16 of padding, so that 8 rows' 16-byte reads hit disjoint banks.
const PITCH: u32 = 144;

#[inline(always)]
unsafe fn cp_async16(saddr: u32, g: u64, bytes: u32) {
    unsafe {
        ptx_asm!("cp.async.cg.shared.global [%0], [%1], 16, %2;", in("r") saddr, in("l") g, in("r") bytes, clobber("memory"));
    }
}

#[inline(always)]
unsafe fn cp_commit() {
    unsafe { ptx_asm!("cp.async.commit_group;", clobber("memory")) };
}

/// Waits until at most `n` (0..=2) groups are pending.
#[inline(always)]
unsafe fn cp_wait(n: usize) {
    unsafe {
        match n {
            0 => ptx_asm!("cp.async.wait_group 0;", clobber("memory")),
            1 => ptx_asm!("cp.async.wait_group 1;", clobber("memory")),
            _ => ptx_asm!("cp.async.wait_group 2;", clobber("memory")),
        }
    }
}

#[inline(always)]
unsafe fn syncwarp() {
    unsafe { ptx_asm!("bar.warp.sync -1;", clobber("memory")) };
}

#[inline(always)]
unsafe fn sts_v4(addr: u32, v: [u32; 4]) {
    unsafe {
        ptx_asm!("st.shared.v4.u32 [%0], {%1, %2, %3, %4};", in("r") addr, in("r") v[0], in("r") v[1], in("r") v[2], in("r") v[3], clobber("memory"));
    }
}

#[inline(always)]
unsafe fn ldsm_x4(addr: u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        ptx_asm!(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];",
            out("=r") a,
            out("=r") b,
            out("=r") c,
            out("=r") d,
            in("r") addr,
            clobber("memory"),
        );
    }
    [a, b, c, d]
}

/// `c + a b` for e4m3 `a [16, 32]`, `b [32, 8]`, f32 `c`: the MXFP8 block-scaled MMA with unit scales, as `glm_gemm_fp8`
/// (twice the rate of the plain e4m3 MMA on an RTX 5090; needs `sm_120a`).
#[inline(always)]
unsafe fn mma_e4m3(c: [f32; 4], a: [u32; 4], b: [u32; 2]) -> [f32; 4] {
    let (d0, d1, d2, d3): (f32, f32, f32, f32);
    unsafe {
        ptx_asm!(
            "{{ .reg .b32 one; mov.b32 one, 0x7f7f7f7f; mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, one, {0, 0}, one, {0, 0}; }}",
            out("=f") d0,
            out("=f") d1,
            out("=f") d2,
            out("=f") d3,
            in("r") a[0],
            in("r") a[1],
            in("r") a[2],
            in("r") a[3],
            in("r") b[0],
            in("r") b[1],
            in("f") c[0],
            in("f") c[1],
            in("f") c[2],
            in("f") c[3],
        );
    }
    [d0, d1, d2, d3]
}

#[inline(always)]
unsafe fn st_v2_f32(p: u64, a: f32, b: f32) {
    unsafe { ptx_asm!("st.global.v2.f32 [%0], {%1, %2};", in("l") p, in("f") a, in("f") b, clobber("memory")) };
}

#[inline(always)]
unsafe fn ld_f32(p: u64) -> f32 {
    let v: f32;
    unsafe { ptx_asm!("ld.global.f32 %0, [%1];", out("=f") v, in("l") p) };
    v
}

/// The kernel; `sb` is the dynamic shared memory: `S` activation stages `[16 MT, PITCH]`, then per warp two `[8 RN, PITCH]`.
/// `a [rows, k]` e4m3 codes, `gs [rows]`, `out` f32 with row stride `ldo`; `f` = `t3_dequant8_body`'s multiplier.
#[device]
unsafe fn t3f_body<const RN: usize, const MT: usize, const WARPS: usize, const S: usize, const NB: usize, const L: usize, const RBITS: usize>(
    sb: u32,
    out: *mut f32,
    a: *const u8,
    gs: *const f32,
    w: *const u8,
    n: u32,
    k: u32,
    t: u32,
    ldo: u32,
    f: f32,
    alpha: f32,
) {
    let tid = thread::threadIdx_x() as usize;
    let (wid, lane) = (tid / 32, tid % 32);
    let tq = lane % 4;
    let tu = 16 * MT as u32;
    let tok0 = thread::blockIdx_y() * tu;
    let tlive = if t - tok0 < tu { t - tok0 } else { tu };
    let mtl = tlive.div_ceil(16);
    let n_ds = k / 128;
    let tb = 64 * RBITS as u64 + 32;
    let row8 = n_ds as u64 * tb;
    let tile0 = (thread::blockIdx_x() as usize * WARPS + wid) * RN;
    let mut live = [0u32; RN];
    let mut p = [[0u64; 4]; RN];
    #[unroll]
    for r in 0..RN {
        live[r] = (((tile0 + r) * 8) < n as usize) as u32;
        p[r] = t3_ptrs::<RBITS>(w as u64 + (tile0 + r) as u64 * row8, lane as u64);
    }
    let stage_bytes = tu * PITCH;
    let wsm = sb + S as u32 * stage_bytes + (wid * RN * 16) as u32 * PITCH;
    let chunks = (tu * 8) as usize;
    let per = chunks.div_ceil(WARPS * 32);
    let a0 = a as u64 + tok0 as u64 * k as u64;
    // Copies of block `ds` to stage `st`, rows past `t` zero.
    let issue = |st: u32, ds: u32| {
        if ds < n_ds {
            #[unroll]
            for j in 0..per {
                let c = tid + j * WARPS * 32;
                if c < chunks {
                    let (row, col) = ((c / 8) as u32, (c % 8) as u32);
                    let ok = row < tlive;
                    let src = a0 + (row as u64 * k as u64 + ds as u64 * 128 + col as u64 * 16) * ok as u64;
                    unsafe { cp_async16(sb + st * stage_bytes + row * PITCH + col * 16, if ok { src } else { a as u64 }, 16 * ok as u32) };
                }
            }
        }
        unsafe { cp_commit() };
    };
    let mut qv = [[[0u32; 5]; RN]; NB];
    #[unroll]
    for j in 0..NB {
        #[unroll]
        for r in 0..RN {
            qv[j][r] = unsafe { t3_load::<RBITS>(&p[r], j as u64 * tb, ((j as u32) < n_ds) as u32 & live[r]) };
        }
    }
    #[unroll]
    for s in 0..S - 1 {
        issue(s as u32, s as u32);
    }
    // `0x00FF_00FF`, opaque to ptxas (see `trellis_body`).
    let bytes = 0x00FF_00FF ^ (t >> 31);
    // ldmatrix lane addresses: matrix `lane / 8`, its row `lane % 8`.
    let (mi, mr) = ((lane / 8) as u32, (lane % 8) as u32);
    let b_addr = wsm + mr * PITCH + (mi / 2) * 32 + (mi % 2) * 16;
    let a_addr = (mr + (mi % 2) * 8) * PITCH + (mi / 2) * 16;
    let st_addr = wsm + (lane / 4) as u32 * PITCH + (3 - tq as u32) * 32;
    let mut acc = [[[0.0f32; 4]; RN]; MT];
    let wbuf = (RN * 8) as u32 * PITCH;
    // Iteration `j` multiplies block `j - 1` and then decodes block `j` into the other buffer, while the MMAs run.
    let rounds = (n_ds + 1).div_ceil(NB as u32);
    let mut it = 0u32;
    while it < rounds {
        #[unroll]
        for u in 0..NB {
            let j = it * NB as u32 + u as u32;
            if j >= 1 && j <= n_ds {
                let here = j - 1;
                unsafe { cp_wait(S - 2) };
                thread::sync_threads();
                issue((here + S as u32 - 1) % S as u32, here + S as u32 - 1);
                // Block `here`'s weights are stored, and the reads of the other buffer (block `here - 1`) done.
                unsafe { syncwarp() };
                let cur = (here % 2) * wbuf;
                let mut bf = [[[0u32; 2]; 4]; RN];
                #[unroll]
                for r in 0..RN {
                    #[unroll]
                    for jj in 0..2usize {
                        let v = unsafe { ldsm_x4(b_addr + cur + (r * 8) as u32 * PITCH + 64 * jj as u32) };
                        bf[r][2 * jj] = [v[0], v[1]];
                        bf[r][2 * jj + 1] = [v[2], v[3]];
                    }
                }
                let abase = sb + (here % S as u32) * stage_bytes + a_addr;
                // All tiles' fragments first (dead rows are zeros in the stage): the loads then overlap.
                #[unroll]
                for c in 0..4usize {
                    let mut af = [[0u32; 4]; MT];
                    #[unroll]
                    for m in 0..MT {
                        af[m] = unsafe { ldsm_x4(abase + (16 * m) as u32 * PITCH + 32 * c as u32) };
                    }
                    #[unroll]
                    for m in 0..MT {
                        if (m as u32) < mtl {
                            #[unroll]
                            for r in 0..RN {
                                acc[m][r] = unsafe { mma_e4m3(acc[m][r], af[m], bf[r][c]) };
                            }
                        }
                    }
                }
            }
            if j < n_ds {
                // Block `j` (slot `u`), as `t3_dequant8_body`: `e4m3(f32(q) * (f * scale))`; the slot then loads block `j + NB`.
                let dst = st_addr + (j % 2) * wbuf;
                #[unroll]
                for r in 0..RN {
                    let q = qv[u][r];
                    let (win, sc) = t3_window::<RBITS>(q, shfl_idx_u32(q[0], (lane as u32 + 1) & 31), tq == 3);
                    let mult = f * sc;
                    #[unroll]
                    for h in 0..2usize {
                        let mut o = [0u32; 4];
                        #[unroll]
                        for e in 0..8usize {
                            let (q0, q1) = cvt_f32x2_f16x2(decode_3inst_int(extract_edge::<L, RBITS>(&win, 8 * h + e), bytes));
                            o[e / 2] |= (cvt_rn_satfinite_e4m3x2_f32(q0 * mult, q1 * mult) as u32) << (16 * (e % 2));
                        }
                        unsafe { sts_v4(dst + (r * 8) as u32 * PITCH + 16 * h as u32, o) };
                    }
                }
                // After the decode, which keeps `q`'s registers (`win`): a refill before it waits for its load in a move.
                #[unroll]
                for r in 0..RN {
                    let nx = j + NB as u32;
                    qv[u][r] = unsafe { t3_load::<RBITS>(&p[r], nx as u64 * tb, (nx < n_ds) as u32 & live[r]) };
                }
            }
        }
        it += 1;
    }
    unsafe { cp_wait(0) };
    #[unroll]
    for m in 0..MT {
        if (m as u32) < mtl {
            #[unroll]
            for h in 0..2usize {
                let row = tok0 + (16 * m + 8 * h + lane / 4) as u32;
                if row < t {
                    let s = unsafe { ld_f32(gs as u64 + 4 * row as u64) } * alpha;
                    #[unroll]
                    for r in 0..RN {
                        if live[r] != 0 {
                            let col = (tile0 + r) * 8 + 2 * tq;
                            let p = out as u64 + 4 * (row as u64 * ldo as u64 + col as u64);
                            unsafe { st_v2_f32(p, acc[m][r][2 * h] * s, acc[m][r][2 * h + 1] * s) };
                        }
                    }
                }
            }
        }
    }
}

macro_rules! t3f_variant {
    ($name:ident, $rn:literal, $mt:literal, $warps:literal, $s:literal, $nb:literal, $l:literal, $rbits:literal, $threads:literal, $ctas:literal) => {
        #[kernel]
        #[launch_bounds($threads, $ctas)]
        pub unsafe fn $name(out: *mut f32, a: *const u8, gs: *const f32, w: *const u32, n: u32, k: u32, t: u32, ldo: u32, f: f32, alpha: f32) {
            let sb = unsafe { cvta_generic_to_shared_u32(DynamicSharedArray::<u8, 128>::get_raw()) };
            unsafe { t3f_body::<$rn, $mt, $warps, $s, $nb, $l, $rbits>(sb, out, a, gs, w as *const u8, n, k, t, ldo, f, alpha) }
        }
    };
}

// `glm_t3f_l{L}_r{R}_n{RN}_m{MT}_w{WARPS}_s{S}_b{NB}`, as `PackedTrellisWeight::fused_name` names them; (threads, CTAs per SM)
// for `launch_bounds`. Per format the geometries of `trellis::FUSED`.
t3f_variant!(glm_t3f_l14_r5_n2_m4_w8_s2_b2, 2, 4, 8, 2, 2, 14, 5, 256, 2);
t3f_variant!(glm_t3f_l14_r5_n2_m8_w8_s2_b2, 2, 8, 8, 2, 2, 14, 5, 256, 1);
t3f_variant!(glm_t3f_l14_r5_n1_m4_w8_s2_b4, 1, 4, 8, 2, 4, 14, 5, 256, 2);
t3f_variant!(glm_t3f_l14_r5_n1_m8_w8_s2_b4, 1, 8, 8, 2, 4, 14, 5, 256, 2);
t3f_variant!(glm_t3f_l12_r6_n2_m4_w8_s2_b2, 2, 4, 8, 2, 2, 12, 6, 256, 2);
t3f_variant!(glm_t3f_l12_r6_n2_m8_w8_s2_b2, 2, 8, 8, 2, 2, 12, 6, 256, 1);
t3f_variant!(glm_t3f_l12_r6_n1_m4_w8_s2_b4, 1, 4, 8, 2, 4, 12, 6, 256, 2);
t3f_variant!(glm_t3f_l12_r6_n1_m8_w8_s2_b4, 1, 8, 8, 2, 4, 12, 6, 256, 2);
t3f_variant!(glm_t3f_l16_r6_n2_m4_w8_s2_b2, 2, 4, 8, 2, 2, 16, 6, 256, 2);
t3f_variant!(glm_t3f_l16_r6_n2_m8_w8_s2_b2, 2, 8, 8, 2, 2, 16, 6, 256, 1);
t3f_variant!(glm_t3f_l16_r6_n1_m4_w8_s2_b4, 1, 4, 8, 2, 4, 16, 6, 256, 2);
t3f_variant!(glm_t3f_l16_r6_n1_m8_w8_s2_b4, 1, 8, 8, 2, 4, 16, 6, 256, 2);
t3f_variant!(glm_t3f_l16_r7_n2_m4_w8_s2_b2, 2, 4, 8, 2, 2, 16, 7, 256, 2);
t3f_variant!(glm_t3f_l16_r7_n2_m8_w8_s2_b2, 2, 8, 8, 2, 2, 16, 7, 256, 1);
t3f_variant!(glm_t3f_l16_r7_n1_m4_w8_s2_b4, 1, 4, 8, 2, 4, 16, 7, 256, 2);
t3f_variant!(glm_t3f_l16_r7_n1_m8_w8_s2_b4, 1, 8, 8, 2, 4, 16, 7, 256, 2);
