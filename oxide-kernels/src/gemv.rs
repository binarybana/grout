//! Weight-streaming decode GEMVs as whole SIMT kernels, MMVQ-style (llama.cpp
//! / Basalt): a group of `LPR` lanes per weight row, 128-bit non-caching
//! weight loads, every load of a row issued before any of it is consumed,
//! f16 activations widened to f32 and f32 accumulation (the tile kernels'
//! arithmetic, in a different summation order).
//!
//! Formats (row-major `[rows, K]`, scales `[rows, K / block]`):
//! - Q8_0: int8 values, f16 scale per 32.
//! - NVFP4: E2M1 pairs (low nibble first), e4m3 scale per 16, f32 factor per expert.
//! - MXFP8: e4m3 values, e8m0 scale per 32.
//!
//! A *chunk* is the 16 weight bytes one lane loads at once; chunk `c` of a row
//! belongs to lane `c % LPR` of the row's group, so an iteration of a group
//! reads `16 * LPR` contiguous bytes.
//!
//! PDL: the dense GEMV issues its first weight loads before
//! `griddepcontrol.wait` (weights never depend on the previous kernel); the
//! MoE GEMVs must wait first, since the expert ids come from the router.

use cuda_device::convert::{cvt_f16x2_f32, cvt_f32x2_f16x2, cvt_rn_f16x2_e4m3x2};
use cuda_device::{device, kernel, ptx_asm, thread, warp};

pub const FMT_Q8: u32 = 0;
pub const FMT_NVFP4: u32 = 1;
pub const FMT_MXFP8: u32 = 2;

#[inline(always)]
pub(crate) unsafe fn ldg_nc_v4(p: *const u8) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        ptx_asm!(
            "ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];",
            out("=r") a,
            out("=r") b,
            out("=r") c,
            out("=r") d,
            in("l") p as u64,
        );
    }
    [a, b, c, d]
}

/// Activation load (coherent: written by the previous kernel).
#[inline(always)]
pub(crate) unsafe fn ldg_v4(p: *const u8) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        ptx_asm!(
            "ld.global.v4.u32 {%0, %1, %2, %3}, [%4];",
            out("=r") a,
            out("=r") b,
            out("=r") c,
            out("=r") d,
            in("l") p as u64,
        );
    }
    [a, b, c, d]
}

#[inline(always)]
pub(crate) unsafe fn ldg_nc_u16(p: *const u8) -> u32 {
    let v: u16;
    unsafe {
        ptx_asm!("ld.global.nc.u16 %0, [%1];", out("=h") v, in("l") p as u64);
    }
    v as u32
}

#[inline(always)]
pub(crate) unsafe fn ldg_nc_u8(p: *const u8) -> u32 {
    let v: u16;
    unsafe {
        ptx_asm!("ld.global.nc.u8 %0, [%1];", out("=h") v, in("l") p as u64);
    }
    v as u32
}

#[inline(always)]
pub(crate) unsafe fn ldg_i32(p: *const i32) -> i32 {
    let v: u32;
    unsafe {
        ptx_asm!("ld.global.u32 %0, [%1];", out("=r") v, in("l") p as u64);
    }
    v as i32
}

#[inline(always)]
pub(crate) unsafe fn ldg_f32(p: *const f32) -> f32 {
    let v: f32;
    unsafe {
        ptx_asm!("ld.global.f32 %0, [%1];", out("=f") v, in("l") p as u64);
    }
    v
}

#[inline(always)]
pub(crate) unsafe fn pdl_wait() {
    unsafe {
        ptx_asm!("griddepcontrol.wait;", clobber("memory"));
    }
}

#[inline(always)]
pub(crate) unsafe fn pdl_launch() {
    unsafe {
        ptx_asm!("griddepcontrol.launch_dependents;", clobber("memory"));
    }
}

#[inline(always)]
pub(crate) fn f16_to_f32(h: u32) -> f32 {
    cvt_f32x2_f16x2(h).0
}

/// `sum_j w_j * x_j` over four int8 values of `w` and the f16 pairs `xa, xb`.
#[inline(always)]
pub(crate) fn dot_i8x4(w: u32, xa: u32, xb: u32, acc: f32) -> f32 {
    let (x0, x1) = cvt_f32x2_f16x2(xa);
    let (x2, x3) = cvt_f32x2_f16x2(xb);
    let w0 = ((w << 24) as i32 >> 24) as f32;
    let w1 = ((w << 16) as i32 >> 24) as f32;
    let w2 = ((w << 8) as i32 >> 24) as f32;
    let w3 = (w as i32 >> 24) as f32;
    let acc = w0.mul_add(x0, acc);
    let acc = w1.mul_add(x1, acc);
    let acc = w2.mul_add(x2, acc);
    w3.mul_add(x3, acc)
}

/// Four e4m3 values of `w` against f16 pairs `xa, xb`.
#[inline(always)]
pub(crate) fn dot_e4m3x4(w: u32, xa: u32, xb: u32, acc: f32) -> f32 {
    let (w0, w1) = cvt_f32x2_f16x2(cvt_rn_f16x2_e4m3x2((w & 0xffff) as u16));
    let (w2, w3) = cvt_f32x2_f16x2(cvt_rn_f16x2_e4m3x2((w >> 16) as u16));
    let (x0, x1) = cvt_f32x2_f16x2(xa);
    let (x2, x3) = cvt_f32x2_f16x2(xb);
    let acc = w0.mul_add(x0, acc);
    let acc = w1.mul_add(x1, acc);
    let acc = w2.mul_add(x2, acc);
    w3.mul_add(x3, acc)
}

/// Eight E2M1 values of `w` (value `2j` in the low nibble of byte `j`, `2j+1`
/// in the high one) against four f16 pairs `x` (`x[i]` = values `2i, 2i+1`);
/// result scaled by 2^-14. Each nibble becomes an f16 by moving its sign to
/// bit 15 and its exponent/mantissa to bits 9..12 (exact: the value's
/// exponent rebased from bias 1 to 15), two at a time: nibbles `k` and
/// `k + 4` sit 16 bits apart, so one shift and mask places both halves.
#[inline(always)]
pub(crate) fn dot_e2m1x8(w: u32, x: [u32; 4], acc: f32) -> f32 {
    const M: u32 = 0x0e00_0e00;
    const S: u32 = 0x8000_8000;
    // (v0, v4), (v1, v5), (v2, v6), (v3, v7)
    let p0 = ((w << 9) & M) | ((w << 12) & S);
    let p1 = ((w << 5) & M) | ((w << 8) & S);
    let p2 = ((w << 1) & M) | ((w << 4) & S);
    let p3 = ((w >> 3) & M) | (w & S);
    let (w0, w4) = cvt_f32x2_f16x2(p0);
    let (w1, w5) = cvt_f32x2_f16x2(p1);
    let (w2, w6) = cvt_f32x2_f16x2(p2);
    let (w3, w7) = cvt_f32x2_f16x2(p3);
    let (x0, x1) = cvt_f32x2_f16x2(x[0]);
    let (x2, x3) = cvt_f32x2_f16x2(x[1]);
    let (x4, x5) = cvt_f32x2_f16x2(x[2]);
    let (x6, x7) = cvt_f32x2_f16x2(x[3]);
    let acc = w0.mul_add(x0, acc);
    let acc = w1.mul_add(x1, acc);
    let acc = w2.mul_add(x2, acc);
    let acc = w3.mul_add(x3, acc);
    let acc = w4.mul_add(x4, acc);
    let acc = w5.mul_add(x5, acc);
    let acc = w6.mul_add(x6, acc);
    w7.mul_add(x7, acc)
}

/// One lane's share of `dot(w_row, x)`: chunks `sub, sub + LPR, ...` of the
/// row, `n_it` of them. `PDL_IN`: issue the first batch of weight loads, then
/// `griddepcontrol.wait`, then the activation loads.
#[device]
pub(crate) unsafe fn row_dot<const FMT: u32, const LPR: u32, const NB: usize, const PDL_IN: bool>(
    wrow: *const u8,
    srow: *const u8,
    xrow: *const u8,
    sub: u32,
    n_it: u32,
) -> f32 {
    let mut acc = 0.0f32;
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
                sv[j] = unsafe {
                    if FMT == FMT_Q8 {
                        ldg_nc_u16(srow.add((c / 2) * 2))
                    } else if FMT == FMT_NVFP4 {
                        ldg_nc_u16(srow.add(c * 2))
                    } else {
                        ldg_nc_u8(srow.add(c / 2))
                    }
                };
            }
        }
        if PDL_IN && first {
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
                if FMT == FMT_NVFP4 {
                    // 32 values: two 16-value blocks of 8 bytes.
                    let xp = unsafe { xrow.add(c * 64) };
                    let xa = unsafe { ldg_v4(xp) };
                    let xb = unsafe { ldg_v4(xp.add(16)) };
                    let xc = unsafe { ldg_v4(xp.add(32)) };
                    let xd = unsafe { ldg_v4(xp.add(48)) };
                    let d0 = dot_e2m1x8(w[0], xa, 0.0);
                    let d0 = dot_e2m1x8(w[1], xb, d0);
                    let d1 = dot_e2m1x8(w[2], xc, 0.0);
                    let d1 = dot_e2m1x8(w[3], xd, d1);
                    let (s0, s1) = cvt_f32x2_f16x2(cvt_rn_f16x2_e4m3x2(sv[j] as u16));
                    acc = d0.mul_add(s0, acc);
                    acc = d1.mul_add(s1, acc);
                } else {
                    // 16 values, half of a 32-value block.
                    let xp = unsafe { xrow.add(c * 32) };
                    let xa = unsafe { ldg_v4(xp) };
                    let xb = unsafe { ldg_v4(xp.add(16)) };
                    let d = if FMT == FMT_Q8 {
                        let d = dot_i8x4(w[0], xa[0], xa[1], 0.0);
                        let d = dot_i8x4(w[1], xa[2], xa[3], d);
                        let d = dot_i8x4(w[2], xb[0], xb[1], d);
                        dot_i8x4(w[3], xb[2], xb[3], d)
                    } else {
                        let d = dot_e4m3x4(w[0], xa[0], xa[1], 0.0);
                        let d = dot_e4m3x4(w[1], xa[2], xa[3], d);
                        let d = dot_e4m3x4(w[2], xb[0], xb[1], d);
                        dot_e4m3x4(w[3], xb[2], xb[3], d)
                    };
                    let sc = if FMT == FMT_Q8 {
                        f16_to_f32(sv[j])
                    } else {
                        f32::from_bits(sv[j] << 23)
                    };
                    acc = d.mul_add(sc, acc);
                }
            }
        }
        base += NB as u32;
    }
    if FMT == FMT_NVFP4 {
        acc * 16384.0f32
    } else {
        acc
    }
}

/// `row_dot` over `R` rows at once (rows `r` at `wrow + r * wstride`,
/// scales at `srow + r * sstride`), sharing each chunk's activation loads
/// among the rows: NVFP4 reads 64 activation bytes per 16 weight bytes, so
/// one row per lane group is bound by the activation loads, not DRAM. Each
/// row's sum is formed in the same order as `row_dot`'s (the same bits).
#[device]
pub(crate) unsafe fn row_dot_r<const FMT: u32, const LPR: u32, const NB: usize, const R: usize, const PDL_IN: bool>(
    wrow: *const u8,
    wstride: usize,
    srow: *const u8,
    sstride: usize,
    xrow: *const u8,
    sub: u32,
    n_it: u32,
) -> [f32; R] {
    let mut acc = [0.0f32; R];
    let mut base = 0u32;
    let mut first = true;
    while base < n_it {
        let mut wv = [[[0u32; 4]; NB]; R];
        let mut sv = [[0u32; NB]; R];
        #[unroll]
        for r in 0..R {
            #[unroll]
            for j in 0..NB {
                let it = base + j as u32;
                if it < n_it {
                    let c = (it * LPR + sub) as usize;
                    wv[r][j] = unsafe { ldg_nc_v4(wrow.add(r * wstride + c * 16)) };
                    sv[r][j] = unsafe {
                        if FMT == FMT_Q8 {
                            ldg_nc_u16(srow.add(r * sstride + (c / 2) * 2))
                        } else if FMT == FMT_NVFP4 {
                            ldg_nc_u16(srow.add(r * sstride + c * 2))
                        } else {
                            ldg_nc_u8(srow.add(r * sstride + c / 2))
                        }
                    };
                }
            }
        }
        if PDL_IN && first {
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
                if FMT == FMT_NVFP4 {
                    let xp = unsafe { xrow.add(c * 64) };
                    let xa = unsafe { ldg_v4(xp) };
                    let xb = unsafe { ldg_v4(xp.add(16)) };
                    let xc = unsafe { ldg_v4(xp.add(32)) };
                    let xd = unsafe { ldg_v4(xp.add(48)) };
                    #[unroll]
                    for r in 0..R {
                        let w = wv[r][j];
                        let d0 = dot_e2m1x8(w[0], xa, 0.0);
                        let d0 = dot_e2m1x8(w[1], xb, d0);
                        let d1 = dot_e2m1x8(w[2], xc, 0.0);
                        let d1 = dot_e2m1x8(w[3], xd, d1);
                        let (s0, s1) = cvt_f32x2_f16x2(cvt_rn_f16x2_e4m3x2(sv[r][j] as u16));
                        acc[r] = d0.mul_add(s0, acc[r]);
                        acc[r] = d1.mul_add(s1, acc[r]);
                    }
                } else {
                    let xp = unsafe { xrow.add(c * 32) };
                    let xa = unsafe { ldg_v4(xp) };
                    let xb = unsafe { ldg_v4(xp.add(16)) };
                    #[unroll]
                    for r in 0..R {
                        let w = wv[r][j];
                        let d = if FMT == FMT_Q8 {
                            let d = dot_i8x4(w[0], xa[0], xa[1], 0.0);
                            let d = dot_i8x4(w[1], xa[2], xa[3], d);
                            let d = dot_i8x4(w[2], xb[0], xb[1], d);
                            dot_i8x4(w[3], xb[2], xb[3], d)
                        } else {
                            let d = dot_e4m3x4(w[0], xa[0], xa[1], 0.0);
                            let d = dot_e4m3x4(w[1], xa[2], xa[3], d);
                            let d = dot_e4m3x4(w[2], xb[0], xb[1], d);
                            dot_e4m3x4(w[3], xb[2], xb[3], d)
                        };
                        let sc = if FMT == FMT_Q8 {
                            f16_to_f32(sv[r][j])
                        } else {
                            f32::from_bits(sv[r][j] << 23)
                        };
                        acc[r] = d.mul_add(sc, acc[r]);
                    }
                }
            }
        }
        base += NB as u32;
    }
    if FMT == FMT_NVFP4 {
        #[unroll]
        for r in 0..R {
            acc[r] *= 16384.0f32;
        }
    }
    acc
}

/// `moe_up_body` with each lane group taking one (gate, up) row pair
/// (`row_dot_r::<.., 2, ..>`): no shuffle for SwiGLU, half the activation
/// loads. Grid: (assignments, rows_per_expert / (2 * block_threads / LPR)).
#[inline(always)]
unsafe fn moe_up2_body<const FMT: u32, const LPR: u32, const NB: usize>(
    act: *mut u16,
    x: *const u16,
    idx: *const i32,
    w: *const u8,
    s: *const u8,
    g: *const f32,
    top_k: u32,
    rows_per_expert: u32,
    k: u32,
    gate_cap: f32,
    up_cap: f32,
) {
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
    let (wrow, srow, wst, sst) = if FMT == FMT_NVFP4 {
        unsafe { (w.add(row * (ku / 2)), s.add(row * (ku / 16)), ku / 2, ku / 16) }
    } else {
        unsafe { (w.add(row * ku), s.add(row * (ku / 32)), ku, ku / 32) }
    };
    let xrow = unsafe { (x as *const u8).add(t as usize * ku * 2) };
    let vpc = if FMT == FMT_NVFP4 { 32 } else { 16 };
    let n_it = k / (vpc * LPR);
    let acc = unsafe { row_dot_r::<FMT, LPR, NB, 2, false>(wrow, wst, srow, sst, xrow, lane % LPR, n_it) };
    let mut gv = group_sum::<LPR>(acc[0]);
    let mut u = group_sum::<LPR>(acc[1]);
    if FMT == FMT_NVFP4 {
        let ge = unsafe { ldg_f32(g.add(e as usize)) };
        gv *= ge;
        u *= ge;
    }
    if lane % LPR == 0 {
        let sig = 1.0f32 / (1.0f32 + (0.0f32 - gv).exp());
        let gcap = tanh_f32(gv / gate_cap) * gate_cap;
        let ucap = tanh_f32(u / up_cap) * up_cap;
        let y = gcap * sig * ucap;
        let half_rows = rows_per_expert / 2;
        unsafe {
            *act.add(a as usize * half_rows as usize + pi as usize) = (cvt_f16x2_f32(y, 0.0) & 0xffff) as u16;
        }
    }
}

/// `moe_down_body` with `R` adjacent output rows per lane group. Grid:
/// (assignments, rows_per_expert / (R * block_threads / LPR)).
#[inline(always)]
unsafe fn moe_down_r_body<const FMT: u32, const LPR: u32, const NB: usize, const R: usize>(
    out: *mut f32,
    act: *const u16,
    idx: *const i32,
    w: *const u8,
    s: *const u8,
    g: *const f32,
    rows_per_expert: u32,
    k: u32,
) {
    let tid = thread::threadIdx_x();
    let lane = tid % 32;
    let a = thread::blockIdx_x();
    let e = unsafe { ldg_i32(idx.add(a as usize)) } as u32;
    let groups_per_cta = thread::blockDim_x() / LPR;
    let lr = (thread::blockIdx_y() * groups_per_cta + tid / LPR) * R as u32;
    let row = (e * rows_per_expert + lr) as usize;
    let ku = k as usize;
    let (wrow, srow, wst, sst) = if FMT == FMT_NVFP4 {
        unsafe { (w.add(row * (ku / 2)), s.add(row * (ku / 16)), ku / 2, ku / 16) }
    } else {
        unsafe { (w.add(row * ku), s.add(row * (ku / 32)), ku, ku / 32) }
    };
    let xrow = unsafe { (act as *const u8).add(a as usize * ku * 2) };
    let vpc = if FMT == FMT_NVFP4 { 32 } else { 16 };
    let n_it = k / (vpc * LPR);
    let acc = unsafe { row_dot_r::<FMT, LPR, NB, R, true>(wrow, wst, srow, sst, xrow, lane % LPR, n_it) };
    let ge = if FMT == FMT_NVFP4 { unsafe { ldg_f32(g.add(e as usize)) } } else { 1.0f32 };
    for r in 0..R {
        let mut v = group_sum::<LPR>(acc[r]);
        if FMT == FMT_NVFP4 {
            v *= ge;
        }
        if lane % LPR == 0 {
            unsafe { *out.add(a as usize * rows_per_expert as usize + lr as usize + r) = v };
        }
    }
}

#[kernel]
pub unsafe fn moe_up2_nvfp4_simt(
    act: *mut u16,
    x: *const u16,
    idx: *const i32,
    w: *const u8,
    s: *const u8,
    g: *const f32,
    top_k: u32,
    rows_per_expert: u32,
    k: u32,
    gate_cap: f32,
    up_cap: f32,
) {
    unsafe { moe_up2_body::<FMT_NVFP4, 8, 9>(act, x, idx, w, s, g, top_k, rows_per_expert, k, gate_cap, up_cap) }
}

#[kernel]
pub unsafe fn moe_down2_nvfp4_simt(
    out: *mut f32,
    act: *const u16,
    idx: *const i32,
    w: *const u8,
    s: *const u8,
    g: *const f32,
    rows_per_expert: u32,
    k: u32,
) {
    unsafe { moe_down_r_body::<FMT_NVFP4, 4, 9, 2>(out, act, idx, w, s, g, rows_per_expert, k) }
}

/// Sum over each aligned group of `LPR` lanes (all lanes get the sum).
#[inline(always)]
pub(crate) fn group_sum<const LPR: u32>(v: f32) -> f32 {
    let mut v = v;
    let mut o = LPR / 2;
    while o > 0 {
        v += warp::shuffle_xor_f32(v, o);
        o /= 2;
    }
    v
}

/// Dense GEMV: `out[out_row, r] = sum_k w[r, k] * s[r, k / 32] * x[x_row, k]`
/// (the `gemv_q8` contract), `K % (16 * LPR) == 0`. Any block size that is a
/// multiple of 32; `32 / LPR` rows per warp.
#[inline(always)]
unsafe fn gemv_q8_body<const LPR: u32, const NB: usize>(
    out: *mut f32,
    x: *const u16,
    w: *const i8,
    s: *const u16,
    m: u32,
    k: u32,
    x_row: u32,
    out_row: u32,
) {
    let tid = thread::threadIdx_x();
    let lane = tid % 32;
    let rpw = 32 / LPR;
    let row = (thread::blockIdx_x() * (thread::blockDim_x() / 32) + tid / 32) * rpw + lane / LPR;
    let r = if row < m { row } else { m - 1 };
    let ku = k as usize;
    let wrow = unsafe { (w as *const u8).add(r as usize * ku) };
    let srow = unsafe { (s as *const u8).add(r as usize * (ku / 32) * 2) };
    let xrow = unsafe { (x as *const u8).add(x_row as usize * ku * 2) };
    let acc = unsafe { row_dot::<FMT_Q8, LPR, NB, true>(wrow, srow, xrow, lane % LPR, k / (16 * LPR)) };
    let acc = group_sum::<LPR>(acc);
    if lane % LPR == 0 && row < m {
        unsafe { *out.add(out_row as usize * m as usize + row as usize) = acc };
    }
}

#[kernel]
pub unsafe fn gemv_q8_l16(
    out: *mut f32,
    x: *const u16,
    w: *const i8,
    s: *const u16,
    m: u32,
    k: u32,
    x_row: u32,
    out_row: u32,
) {
    unsafe { gemv_q8_body::<16, 12>(out, x, w, s, m, k, x_row, out_row) }
}

#[kernel]
pub unsafe fn gemv_q8_l32(
    out: *mut f32,
    x: *const u16,
    w: *const i8,
    s: *const u16,
    m: u32,
    k: u32,
    x_row: u32,
    out_row: u32,
) {
    unsafe { gemv_q8_body::<32, 6>(out, x, w, s, m, k, x_row, out_row) }
}

#[kernel]
pub unsafe fn gemv_q8_l8(
    out: *mut f32,
    x: *const u16,
    w: *const i8,
    s: *const u16,
    m: u32,
    k: u32,
    x_row: u32,
    out_row: u32,
) {
    unsafe { gemv_q8_body::<8, 12>(out, x, w, s, m, k, x_row, out_row) }
}

#[kernel]
pub unsafe fn gemv_q8_l16_nb4(
    out: *mut f32,
    x: *const u16,
    w: *const i8,
    s: *const u16,
    m: u32,
    k: u32,
    x_row: u32,
    out_row: u32,
) {
    unsafe { gemv_q8_body::<16, 4>(out, x, w, s, m, k, x_row, out_row) }
}

macro_rules! q8_variant {
    ($name:ident, $lpr:literal, $nb:literal) => {
        #[kernel]
        pub unsafe fn $name(
            out: *mut f32,
            x: *const u16,
            w: *const i8,
            s: *const u16,
            m: u32,
            k: u32,
            x_row: u32,
            out_row: u32,
        ) {
            unsafe { gemv_q8_body::<$lpr, $nb>(out, x, w, s, m, k, x_row, out_row) }
        }
    };
}

q8_variant!(gemv_q8_l16_nb2, 16, 2);
q8_variant!(gemv_q8_l16_nb6, 16, 6);
q8_variant!(gemv_q8_l32_nb3, 32, 3);
q8_variant!(gemv_q8_l8_nb4, 8, 4);

/// `tanh` via `exp`: `1 - 2 / (exp(2x) + 1)`, saturating for large `|x|`.
#[inline(always)]
pub(crate) fn tanh_f32(x: f32) -> f32 {
    let e = (2.0f32 * x).exp();
    1.0f32 - 2.0f32 / (e + 1.0f32)
}

/// Expert gate_up GEMV + softcapped SwiGLU over interleaved (gate, up) rows:
/// the `moe_up_nvfp4` / `moe_up_mxfp8` contract. Grid: (assignments,
/// rows_per_expert / (block_threads / LPR)). `FMT_NVFP4` multiplies by `g[e]`.
#[inline(always)]
unsafe fn moe_up_body<const FMT: u32, const LPR: u32, const NB: usize>(
    act: *mut u16,
    x: *const u16,
    idx: *const i32,
    w: *const u8,
    s: *const u8,
    g: *const f32,
    top_k: u32,
    rows_per_expert: u32,
    k: u32,
    gate_cap: f32,
    up_cap: f32,
) {
    unsafe {
        pdl_wait();
        pdl_launch();
    }
    let tid = thread::threadIdx_x();
    let lane = tid % 32;
    // Decode / GEMV verify order is the identity: assignment = CTA row.
    let a = thread::blockIdx_x();
    let e = unsafe { ldg_i32(idx.add(a as usize)) } as u32;
    let t = a / top_k;
    let rows_per_cta = thread::blockDim_x() / LPR;
    let lr = thread::blockIdx_y() * rows_per_cta + tid / LPR;
    let row = (e * rows_per_expert + lr) as usize;
    let ku = k as usize;
    let (wrow, srow) = if FMT == FMT_NVFP4 {
        unsafe { (w.add(row * (ku / 2)), s.add(row * (ku / 16))) }
    } else {
        unsafe { (w.add(row * ku), s.add(row * (ku / 32))) }
    };
    let xrow = unsafe { (x as *const u8).add(t as usize * ku * 2) };
    let vpc = if FMT == FMT_NVFP4 { 32 } else { 16 };
    let n_it = k / (vpc * LPR);
    let acc = unsafe { row_dot::<FMT, LPR, NB, false>(wrow, srow, xrow, lane % LPR, n_it) };
    let mut acc = group_sum::<LPR>(acc);
    if FMT == FMT_NVFP4 {
        acc *= unsafe { ldg_f32(g.add(e as usize)) };
    }
    // Odd rows (up) sit LPR lanes above their gate rows.
    let u = warp::shuffle_xor_f32(acc, LPR);
    if lane % (2 * LPR) == 0 {
        let gv = acc;
        let sig = 1.0f32 / (1.0f32 + (0.0f32 - gv).exp());
        let gcap = tanh_f32(gv / gate_cap) * gate_cap;
        let ucap = tanh_f32(u / up_cap) * up_cap;
        let y = gcap * sig * ucap;
        let half_rows = rows_per_expert / 2;
        unsafe {
            *act.add(a as usize * half_rows as usize + (lr / 2) as usize) =
                (cvt_f16x2_f32(y, 0.0) & 0xffff) as u16;
        }
    }
}

/// Expert down GEMV (`moe_down_nvfp4` / `moe_down_mxfp8` contract): f32
/// `out[a, r]`. Grid: (assignments, rows_per_expert / (block_threads / LPR)).
#[inline(always)]
unsafe fn moe_down_body<const FMT: u32, const LPR: u32, const NB: usize>(
    out: *mut f32,
    act: *const u16,
    idx: *const i32,
    w: *const u8,
    s: *const u8,
    g: *const f32,
    rows_per_expert: u32,
    k: u32,
) {
    // The expert ids come from the router, two launches back (the up GEMV
    // sits between), so under PDL they are complete when this kernel
    // starts: the ids and the first weight batch are read before
    // `griddepcontrol.wait` (in `row_dot`), only the activations after.
    let tid = thread::threadIdx_x();
    let lane = tid % 32;
    // Decode / GEMV verify order is the identity: assignment = CTA row.
    let a = thread::blockIdx_x();
    let e = unsafe { ldg_i32(idx.add(a as usize)) } as u32;
    let rows_per_cta = thread::blockDim_x() / LPR;
    let lr = thread::blockIdx_y() * rows_per_cta + tid / LPR;
    let row = (e * rows_per_expert + lr) as usize;
    let ku = k as usize;
    let (wrow, srow) = if FMT == FMT_NVFP4 {
        unsafe { (w.add(row * (ku / 2)), s.add(row * (ku / 16))) }
    } else {
        unsafe { (w.add(row * ku), s.add(row * (ku / 32))) }
    };
    let xrow = unsafe { (act as *const u8).add(a as usize * ku * 2) };
    let vpc = if FMT == FMT_NVFP4 { 32 } else { 16 };
    let n_it = k / (vpc * LPR);
    let acc = unsafe { row_dot::<FMT, LPR, NB, true>(wrow, srow, xrow, lane % LPR, n_it) };
    let mut acc = group_sum::<LPR>(acc);
    if FMT == FMT_NVFP4 {
        acc *= unsafe { ldg_f32(g.add(e as usize)) };
    }
    if lane % LPR == 0 {
        unsafe { *out.add(a as usize * rows_per_expert as usize + lr as usize) = acc };
    }
}

#[kernel]
pub unsafe fn moe_up_nvfp4_simt(
    act: *mut u16,
    x: *const u16,
    idx: *const i32,
    w: *const u8,
    s: *const u8,
    g: *const f32,
    top_k: u32,
    rows_per_expert: u32,
    k: u32,
    gate_cap: f32,
    up_cap: f32,
) {
    unsafe {
        moe_up_body::<FMT_NVFP4, 8, 9>(act, x, idx, w, s, g, top_k, rows_per_expert, k, gate_cap, up_cap)
    }
}

#[kernel]
pub unsafe fn moe_down_nvfp4_simt(
    out: *mut f32,
    act: *const u16,
    idx: *const i32,
    w: *const u8,
    s: *const u8,
    g: *const f32,
    rows_per_expert: u32,
    k: u32,
) {
    unsafe { moe_down_body::<FMT_NVFP4, 4, 9>(out, act, idx, w, s, g, rows_per_expert, k) }
}

#[kernel]
pub unsafe fn moe_up_mxfp8_simt(
    act: *mut u16,
    x: *const u16,
    idx: *const i32,
    w: *const u8,
    s: *const u8,
    top_k: u32,
    rows_per_expert: u32,
    k: u32,
    gate_cap: f32,
    up_cap: f32,
) {
    unsafe {
        moe_up_body::<FMT_MXFP8, 16, 9>(
            act,
            x,
            idx,
            w,
            s,
            core::ptr::null(),
            top_k,
            rows_per_expert,
            k,
            gate_cap,
            up_cap,
        )
    }
}

#[kernel]
pub unsafe fn moe_down_mxfp8_simt(
    out: *mut f32,
    act: *const u16,
    idx: *const i32,
    w: *const u8,
    s: *const u8,
    rows_per_expert: u32,
    k: u32,
) {
    unsafe { moe_down_body::<FMT_MXFP8, 8, 9>(out, act, idx, w, s, core::ptr::null(), rows_per_expert, k) }
}
