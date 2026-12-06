//! Multi-row weight-streaming kernels for speculative verify (2-16 rows):
//! each weight is read once for every row of the block.
//!
//! `gemm_q8_rows_*`: the Q8_0 dense projection for `nr <= MR` rows,
//! `out[out_row0 + j, r] = sum_k w[r, k] * s[r, k / 32] * x[x_row0 + j, k]`.
//! The lane layout is the decode GEMV's (`gemv.rs`, `LPR` lanes per weight
//! row, 16-byte chunks `sub, sub + LPR, ...`), and each row's arithmetic is
//! the decode GEMV's in the same order (16-value chunk dot from zero, then
//! `acc += dot * scale`, then the lane-group shuffle sum), so with the same
//! `LPR` a verify row is bit-identical to decoding that token alone. The
//! chunk's 16 int8 weights are converted once and reused for every row;
//! the f16 activations (a few KB a row, L1/L2-resident) are re-read per row.
//! PDL: the first weight batch is issued before `griddepcontrol.wait`.

use crate::gemv::{f16_to_f32, group_sum, ldg_nc_u16, ldg_nc_v4, ldg_v4, pdl_launch, pdl_wait};
use cuda_device::convert::cvt_f32x2_f16x2;
use cuda_device::{device, kernel, ptx_asm, thread};

/// The four int8 values of `w` as f32 (byte 0 first).
#[inline(always)]
pub(crate) fn i8x4_f32(w: u32) -> [f32; 4] {
    [
        ((w << 24) as i32 >> 24) as f32,
        ((w << 16) as i32 >> 24) as f32,
        ((w << 8) as i32 >> 24) as f32,
        (w as i32 >> 24) as f32,
    ]
}

/// `dot_i8x4`'s FMA chain on pre-converted weights.
#[inline(always)]
pub(crate) fn dot4(w: [f32; 4], xa: u32, xb: u32, acc: f32) -> f32 {
    let (x0, x1) = cvt_f32x2_f16x2(xa);
    let (x2, x3) = cvt_f32x2_f16x2(xb);
    let acc = w[0].mul_add(x0, acc);
    let acc = w[1].mul_add(x1, acc);
    let acc = w[2].mul_add(x2, acc);
    w[3].mul_add(x3, acc)
}

#[device]
unsafe fn q8_rows_body<const LPR: u32, const NB: usize, const MR: usize>(
    out: *mut f32,
    x: *const u16,
    w: *const i8,
    s: *const u16,
    m: u32,
    k: u32,
    nr: u32,
    x_row0: u32,
    out_row0: u32,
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
    let xb = unsafe { (x as *const u8).add(x_row0 as usize * xs) };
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
                let w0 = i8x4_f32(wv[j][0]);
                let w1 = i8x4_f32(wv[j][1]);
                let w2 = i8x4_f32(wv[j][2]);
                let w3 = i8x4_f32(wv[j][3]);
                let sc = f16_to_f32(sv[j]);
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
                unsafe { *out.add((out_row0 as usize + q) * m as usize + row as usize) = v };
            }
        }
    }
}

macro_rules! q8_rows_variant {
    ($name:ident, $lpr:literal, $nb:literal, $mr:literal) => {
        #[kernel]
        pub unsafe fn $name(
            out: *mut f32,
            x: *const u16,
            w: *const i8,
            s: *const u16,
            m: u32,
            k: u32,
            nr: u32,
            x_row0: u32,
            out_row0: u32,
        ) {
            unsafe { q8_rows_body::<$lpr, $nb, $mr>(out, x, w, s, m, k, nr, x_row0, out_row0) }
        }
    };
}

q8_rows_variant!(gemm_q8_rows_l16_nb4_r4, 16, 4, 4);
q8_rows_variant!(gemm_q8_rows_l16_nb4_r8, 16, 4, 8);
q8_rows_variant!(gemm_q8_rows_l16_nb4_r16, 16, 4, 16);
q8_rows_variant!(gemm_q8_rows_l16_nb2_r8, 16, 2, 8);
q8_rows_variant!(gemm_q8_rows_l16_nb2_r16, 16, 2, 16);
q8_rows_variant!(gemm_q8_rows_l32_nb3_r4, 32, 3, 4);
q8_rows_variant!(gemm_q8_rows_l32_nb3_r8, 32, 3, 8);
q8_rows_variant!(gemm_q8_rows_l32_nb3_r16, 32, 3, 16);
q8_rows_variant!(gemm_q8_rows_l8_nb4_r8, 8, 4, 8);
q8_rows_variant!(gemm_q8_rows_l8_nb4_r16, 8, 4, 16);

// ---------------------------------------------------------------------------
// Tensor-core multi-row Q8_0 GEMM (`gemm_q8_mma_*`), for 2-16 rows.
//
// A warp computes a 16-weight-row x 8-activation-row tile per n-tile with
// `mma.sync.m16n8k16` (f16 in, f32 accumulate). The int8 weights convert
// to f16 exactly; one Q8_0 block (32 values) is two MMAs into a zeroed
// accumulator, scaled by the row's block scale and added in f32 (products
// exact, so only the summation order differs from the GEMV). The k index
// inside an MMA is permuted so each lane's weights and activations are
// contiguous: lane (g = lane / 4, t = lane % 4) holds bytes `8t .. 8t + 8`
// of block `b` of weight rows g and g + 8, and activations `8t .. 8t + 8` of
// row g of the n-tile; MMA j (0, 1) takes bytes `8t + 4j .. + 4` as its
// logical k `2t, 2t + 1, 2t + 8, 2t + 9`. The CTA's `W` warps split the
// blocks of K; warp 0 sums their tiles from shared memory. Grid: (M / 16,).
// ---------------------------------------------------------------------------

#[inline(always)]
pub(crate) unsafe fn ldg_nc_v2(p: *const u8) -> [u32; 2] {
    let (a, b): (u32, u32);
    unsafe {
        cuda_device::ptx_asm!(
            "ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];",
            out("=r") a,
            out("=r") b,
            in("l") p as u64,
        );
    }
    [a, b]
}

/// Two int8 values (bytes `sel` of `w ^ 0x80808080`, by `prmt` selector)
/// as an exact f16x2: `0x64XX` is `1024 + XX`, minus 1152.
#[inline(always)]
pub(crate) fn i8x2_f16x2(wx: u32, sel: u32) -> u32 {
    let r: u32;
    let d: u32;
    unsafe {
        cuda_device::ptx_asm!("prmt.b32 %0, %1, %2, %3;", out("=r") r, in("r") wx, in("r") 0x6464_6464u32, in("r") sel);
        cuda_device::ptx_asm!("sub.rn.f16x2 %0, %1, %2;", out("=r") d, in("r") r, in("r") 0x6480_6480u32);
    }
    d
}

/// A fragments of the two MMAs of one block from the 8 bytes `[w0, w1]` of
/// row g and `[v0, v1]` of row g + 8.
#[inline(always)]
pub(crate) fn a_frags(wa: [u32; 2], wb: [u32; 2]) -> [[u32; 4]; 2] {
    let mut f = [[0u32; 4]; 2];
    #[allow(clippy::needless_range_loop)]
    for j in 0..2 {
        let a = wa[j] ^ 0x8080_8080;
        let b = wb[j] ^ 0x8080_8080;
        f[j] = [i8x2_f16x2(a, 0x5140), i8x2_f16x2(b, 0x5140), i8x2_f16x2(a, 0x7362), i8x2_f16x2(b, 0x7362)];
    }
    f
}

#[device]
unsafe fn q8_mma_body<const W: usize, const NT: usize, const NB: usize>(
    red: *mut f32,
    out: *mut f32,
    x: *const u16,
    w: *const i8,
    s: *const u16,
    m: u32,
    k: u32,
    nr: u32,
    x_row0: u32,
    out_row0: u32,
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
    // Activation row of this lane in each n-tile (rows past `nr` repeat the
    // last one; their outputs are not stored).
    let mut xp = [core::ptr::null::<u8>(); NT];
    #[unroll]
    for nt in 0..NT {
        let n = nt * 8 + g;
        let n = if n < nr as usize { n } else { nr as usize - 1 };
        xp[nt] = unsafe { (x as *const u8).add(((x_row0 as usize + n) * ku + 8 * t) * 2) };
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
                unsafe { *out.add((out_row0 as usize + col) * mu + row) = acc[nt][e] };
            }
        }
    }
}

macro_rules! q8_mma_variant {
    ($name:ident, $w:literal, $nt:literal, $nb:literal) => {
        #[kernel]
        pub unsafe fn $name(
            out: *mut f32,
            x: *const u16,
            w: *const i8,
            s: *const u16,
            m: u32,
            k: u32,
            nr: u32,
            x_row0: u32,
            out_row0: u32,
        ) {
            static mut RED: cuda_device::SharedArray<f32, { ($w - 1) * $nt * 4 * 32 + 1 }> =
                cuda_device::SharedArray::UNINIT;
            let red = unsafe { cuda_device::SharedArray::as_raw_mut_ptr(&raw mut RED) };
            unsafe { q8_mma_body::<$w, $nt, $nb>(red, out, x, w, s, m, k, nr, x_row0, out_row0) }
        }
    };
}

q8_mma_variant!(gemm_q8_mma_w1_n1, 1, 1, 8);
q8_mma_variant!(gemm_q8_mma_w2_n1, 2, 1, 8);
q8_mma_variant!(gemm_q8_mma_w4_n1, 4, 1, 6);
q8_mma_variant!(gemm_q8_mma_w8_n1, 8, 1, 6);
q8_mma_variant!(gemm_q8_mma_w1_n2, 1, 2, 8);
q8_mma_variant!(gemm_q8_mma_w2_n2, 2, 2, 8);
q8_mma_variant!(gemm_q8_mma_w4_n2, 4, 2, 6);
q8_mma_variant!(gemm_q8_mma_w8_n2, 8, 2, 6);

// ---------------------------------------------------------------------------
// Expert-deduplicated MoE GEMVs for verify (`moe_{up,down}_*_dedup_simt`):
// the decode expert GEMVs' lane layout (`gemv.rs` `moe_up_body` /
// `moe_down_body`), but the CTA of an expert's first assignment `f` reads
// each weight row once for every verify token routed to that expert (the
// others exit). Same output layout as the tile `moe_*_nvfp4_dedup`: token
// `q`'s rows of region `f` (`f * nt + q`), so `moe_dedup_pos` and the
// combine are unchanged. Per token the arithmetic is the decode GEMV's.
// ---------------------------------------------------------------------------

use crate::gemv::{FMT_MXFP8, FMT_NVFP4, dot_e2m1x8, dot_e4m3x4, ldg_f32, ldg_i32, ldg_nc_u8, tanh_f32};
use cuda_device::convert::{cvt_f16x2_f32, cvt_rn_f16x2_e4m3x2};
use cuda_device::warp;

/// Tokens routed to expert `idx[a]` (bit `q` = token `q`), or 0 when `a` is
/// not the expert's first assignment. Every lane gets the same answer.
#[inline(always)]
pub(crate) unsafe fn dedup_tokens(idx: *const i32, a: u32, n_assign: u32, top_k: u32) -> (u32, u32) {
    let lane = thread::threadIdx_x() % 32;
    let e = unsafe { ldg_i32(idx.add(a as usize)) } as u32;
    let mut first = 0u32;
    let mut mask = 0u32;
    let mut j0 = 0u32;
    while j0 < n_assign {
        let j = j0 + lane;
        let hit = j < n_assign && unsafe { ldg_i32(idx.add(j as usize)) } as u32 == e;
        let b = warp::ballot_sync(u32::MAX, hit);
        if first == 0 && b != 0 {
            first = j0 + b.trailing_zeros() + 1;
        }
        if hit {
            mask |= 1 << (j / top_k);
        }
        j0 += 32;
    }
    let mut m = mask;
    m |= warp::shuffle_xor_sync(u32::MAX, m, 16);
    m |= warp::shuffle_xor_sync(u32::MAX, m, 8);
    m |= warp::shuffle_xor_sync(u32::MAX, m, 4);
    m |= warp::shuffle_xor_sync(u32::MAX, m, 2);
    m |= warp::shuffle_xor_sync(u32::MAX, m, 1);
    (e, if first == a + 1 { m } else { 0 })
}

/// One 16-byte weight chunk `c` (`w`, block scale bits `sv`) against an
/// activation row: `row_dot`'s inner step, returned as the term to add.
#[inline(always)]
unsafe fn chunk_term<const FMT: u32>(w: [u32; 4], sv: u32, xrow: *const u8, c: usize, acc: f32) -> f32 {
    if FMT == FMT_NVFP4 {
        let xp = unsafe { xrow.add(c * 64) };
        let xa = unsafe { ldg_v4(xp) };
        let xb = unsafe { ldg_v4(xp.add(16)) };
        let xc = unsafe { ldg_v4(xp.add(32)) };
        let xd = unsafe { ldg_v4(xp.add(48)) };
        let d0 = dot_e2m1x8(w[0], xa, 0.0);
        let d0 = dot_e2m1x8(w[1], xb, d0);
        let d1 = dot_e2m1x8(w[2], xc, 0.0);
        let d1 = dot_e2m1x8(w[3], xd, d1);
        let (s0, s1) = cvt_f32x2_f16x2(cvt_rn_f16x2_e4m3x2(sv as u16));
        let acc = d0.mul_add(s0, acc);
        d1.mul_add(s1, acc)
    } else {
        let xp = unsafe { xrow.add(c * 32) };
        let xa = unsafe { ldg_v4(xp) };
        let xb = unsafe { ldg_v4(xp.add(16)) };
        let d = dot_e4m3x4(w[0], xa[0], xa[1], 0.0);
        let d = dot_e4m3x4(w[1], xa[2], xa[3], d);
        let d = dot_e4m3x4(w[2], xb[0], xb[1], d);
        let d = dot_e4m3x4(w[3], xb[2], xb[3], d);
        d.mul_add(f32::from_bits(sv << 23), acc)
    }
}

/// Up to 4 tokens of `mask` from its lowest bits: their ids and count, and
/// `mask` without them.
#[inline(always)]
fn take4(mask: u32) -> ([usize; 4], usize, u32) {
    let mut m = mask;
    let mut q = [0usize; 4];
    let mut n = 0usize;
    #[allow(clippy::needless_range_loop)]
    for i in 0..4 {
        if m != 0 {
            q[i] = m.trailing_zeros() as usize;
            m &= m - 1;
            n = i + 1;
        }
    }
    (q, n, m)
}

/// `row_dot` for tokens `q[..n]` (`n <= 4`): `x + q * xs` is token `q`'s
/// activation row.
#[device]
unsafe fn rows_dot4<const FMT: u32, const LPR: u32, const NB: usize>(
    wrow: *const u8,
    srow: *const u8,
    x: *const u8,
    xs: usize,
    q: [usize; 4],
    n: usize,
    sub: u32,
    n_it: u32,
) -> [f32; 4] {
    let mut acc = [0.0f32; 4];
    let mut base = 0u32;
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
                    if FMT == FMT_NVFP4 { ldg_nc_u16(srow.add(c * 2)) } else { ldg_nc_u8(srow.add(c / 2)) }
                };
            }
        }
        #[unroll]
        for j in 0..NB {
            let it = base + j as u32;
            if it < n_it {
                let c = (it * LPR + sub) as usize;
                acc[0] = unsafe { chunk_term::<FMT>(wv[j], sv[j], x.add(q[0] * xs), c, acc[0]) };
                #[unroll]
                for i in 1..4usize {
                    if i < n {
                        acc[i] = unsafe { chunk_term::<FMT>(wv[j], sv[j], x.add(q[i] * xs), c, acc[i]) };
                    }
                }
            }
        }
        base += NB as u32;
    }
    if FMT == FMT_NVFP4 {
        #[unroll]
        for i in 0..4usize {
            acc[i] *= 16384.0f32;
        }
    }
    acc
}

#[device]
unsafe fn moe_up_dedup_body<const FMT: u32, const LPR: u32, const NB: usize>(
    act: *mut u16,
    x: *const u16,
    idx: *const i32,
    w: *const u8,
    s: *const u8,
    g: *const f32,
    n_assign: u32,
    top_k: u32,
    nt: u32,
    rows_per_expert: u32,
    k: u32,
    gate_cap: f32,
    up_cap: f32,
) {
    unsafe {
        pdl_wait();
        pdl_launch();
    }
    let a = thread::blockIdx_x();
    let (e, mut mask) = unsafe { dedup_tokens(idx, a, n_assign, top_k) };
    if mask == 0 {
        return;
    }
    let tid = thread::threadIdx_x();
    let lane = tid % 32;
    let rows_per_cta = thread::blockDim_x() / LPR;
    let lr = thread::blockIdx_y() * rows_per_cta + tid / LPR;
    let row = (e * rows_per_expert + lr) as usize;
    let ku = k as usize;
    let (wrow, srow) = if FMT == FMT_NVFP4 {
        unsafe { (w.add(row * (ku / 2)), s.add(row * (ku / 16))) }
    } else {
        unsafe { (w.add(row * ku), s.add(row * (ku / 32))) }
    };
    let vpc = if FMT == FMT_NVFP4 { 32 } else { 16 };
    let n_it = k / (vpc * LPR);
    let gf = if FMT == FMT_NVFP4 { unsafe { ldg_f32(g.add(e as usize)) } } else { 1.0 };
    let half_rows = (rows_per_expert / 2) as usize;
    // Tokens in groups of 4 (a group past the first re-streams the rows;
    // verify blocks rarely route more than 4 tokens to one expert).
    while mask != 0 {
        let (q, n, rest) = take4(mask);
        mask = rest;
        let acc = unsafe { rows_dot4::<FMT, LPR, NB>(wrow, srow, x as *const u8, ku * 2, q, n, lane % LPR, n_it) };
        #[unroll]
        for i in 0..4usize {
            if i < n {
                let mut v = group_sum::<LPR>(acc[i]);
                if FMT == FMT_NVFP4 {
                    v *= gf;
                }
                let u = warp::shuffle_xor_f32(v, LPR);
                if lane % (2 * LPR) == 0 {
                    let sig = 1.0f32 / (1.0f32 + (0.0f32 - v).exp());
                    let gcap = tanh_f32(v / gate_cap) * gate_cap;
                    let ucap = tanh_f32(u / up_cap) * up_cap;
                    let y = gcap * sig * ucap;
                    unsafe {
                        *act.add(((a * nt) as usize + q[i]) * half_rows + (lr / 2) as usize) =
                            (cvt_f16x2_f32(y, 0.0) & 0xffff) as u16;
                    }
                }
            }
        }
    }
}

#[device]
unsafe fn moe_down_dedup_body<const FMT: u32, const LPR: u32, const NB: usize>(
    out: *mut f32,
    act: *const u16,
    idx: *const i32,
    w: *const u8,
    s: *const u8,
    g: *const f32,
    n_assign: u32,
    top_k: u32,
    nt: u32,
    rows_per_expert: u32,
    k: u32,
) {
    // The expert ids come from the router two launches back (the up GEMV
    // between), so they are complete when this kernel starts under PDL:
    // the dedup and an L2 prefetch of the CTA's weight rows run before
    // `griddepcontrol.wait`.
    let a = thread::blockIdx_x();
    let (e, mut mask) = unsafe { dedup_tokens(idx, a, n_assign, top_k) };
    if mask == 0 {
        unsafe {
            pdl_wait();
            pdl_launch();
        }
        return;
    }
    let tid = thread::threadIdx_x();
    let lane = tid % 32;
    let rows_per_cta = thread::blockDim_x() / LPR;
    let lr = thread::blockIdx_y() * rows_per_cta + tid / LPR;
    let row = (e * rows_per_expert + lr) as usize;
    let ku = k as usize;
    let (wrow, srow, wbytes) = if FMT == FMT_NVFP4 {
        unsafe { (w.add(row * (ku / 2)), s.add(row * (ku / 16)), ku / 2) }
    } else {
        unsafe { (w.add(row * ku), s.add(row * (ku / 32)), ku) }
    };
    let mut off = ((lane % LPR) * 128) as usize;
    while off < wbytes {
        unsafe { prefetch_l2(wrow.add(off)) };
        off += LPR as usize * 128;
    }
    unsafe {
        pdl_wait();
        pdl_launch();
    }
    let vpc = if FMT == FMT_NVFP4 { 32 } else { 16 };
    let n_it = k / (vpc * LPR);
    let xb = unsafe { (act as *const u8).add((a * nt) as usize * ku * 2) };
    let gf = if FMT == FMT_NVFP4 { unsafe { ldg_f32(g.add(e as usize)) } } else { 1.0 };
    while mask != 0 {
        let (q, n, rest) = take4(mask);
        mask = rest;
        let acc = unsafe { rows_dot4::<FMT, LPR, NB>(wrow, srow, xb, ku * 2, q, n, lane % LPR, n_it) };
        #[unroll]
        for i in 0..4usize {
            if i < n {
                let mut v = group_sum::<LPR>(acc[i]);
                if FMT == FMT_NVFP4 {
                    v *= gf;
                }
                if lane % LPR == 0 {
                    unsafe { *out.add(((a * nt) as usize + q[i]) * rows_per_expert as usize + lr as usize) = v };
                }
            }
        }
    }
}

/// `prefetch.global.L2` of the line holding `p`.
#[inline(always)]
unsafe fn prefetch_l2(p: *const u8) {
    unsafe {
        ptx_asm!("prefetch.global.L2 [%0];", in("l") p as u64, clobber("memory"));
    }
}

#[kernel]
pub unsafe fn moe_up_nvfp4_dedup_simt(
    act: *mut u16,
    x: *const u16,
    idx: *const i32,
    w: *const u8,
    s: *const u8,
    g: *const f32,
    n_assign: u32,
    top_k: u32,
    nt: u32,
    rows_per_expert: u32,
    k: u32,
    gate_cap: f32,
    up_cap: f32,
) {
    unsafe {
        moe_up_dedup_body::<FMT_NVFP4, 8, 3>(act, x, idx, w, s, g, n_assign, top_k, nt, rows_per_expert, k, gate_cap, up_cap)
    }
}

#[kernel]
pub unsafe fn moe_down_nvfp4_dedup_simt(
    out: *mut f32,
    act: *const u16,
    idx: *const i32,
    w: *const u8,
    s: *const u8,
    g: *const f32,
    n_assign: u32,
    top_k: u32,
    nt: u32,
    rows_per_expert: u32,
    k: u32,
) {
    unsafe { moe_down_dedup_body::<FMT_NVFP4, 4, 3>(out, act, idx, w, s, g, n_assign, top_k, nt, rows_per_expert, k) }
}

#[kernel]
pub unsafe fn moe_up_mxfp8_dedup_simt(
    act: *mut u16,
    x: *const u16,
    idx: *const i32,
    w: *const u8,
    s: *const u8,
    g: *const f32,
    n_assign: u32,
    top_k: u32,
    nt: u32,
    rows_per_expert: u32,
    k: u32,
    gate_cap: f32,
    up_cap: f32,
) {
    unsafe {
        moe_up_dedup_body::<FMT_MXFP8, 16, 3>(act, x, idx, w, s, g, n_assign, top_k, nt, rows_per_expert, k, gate_cap, up_cap)
    }
}

#[kernel]
pub unsafe fn moe_down_mxfp8_dedup_simt(
    out: *mut f32,
    act: *const u16,
    idx: *const i32,
    w: *const u8,
    s: *const u8,
    g: *const f32,
    n_assign: u32,
    top_k: u32,
    nt: u32,
    rows_per_expert: u32,
    k: u32,
) {
    unsafe { moe_down_dedup_body::<FMT_MXFP8, 8, 3>(out, act, idx, w, s, g, n_assign, top_k, nt, rows_per_expert, k) }
}
