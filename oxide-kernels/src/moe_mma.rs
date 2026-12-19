//! Expert-deduplicated NVFP4 expert GEMMs for verify on the tensor cores
//! (`moe_{up,down}_nvfp4_dedup_mma_*`): the SIMT dedup kernels' contract
//! (`verify.rs`: the CTA of an expert's first assignment `a` serves every
//! verify token routed to that expert, the others exit; token `q`'s rows go
//! to region `a * nt + q`), but a warp computes 16 weight rows x 8 tokens
//! with `mma.sync.m16n8k16` (f16 in, f32 accumulate), so the activations
//! are read once per 16 weight rows instead of once per row and token.
//!
//! Weights: each e2m1 nibble becomes an f16 times 2^-14 (sign to bit 15,
//! exponent / mantissa to bits 9..11, as `gemv::dot_e2m1x8`), then is
//! multiplied by its 16-value block's e4m3 scale times 64 in f16. Both
//! steps are exact (the product has at most 8 significant bits and is a
//! multiple of 2^-18 below 10.5), so the MMA sums exact products in f32 and
//! only the summation order differs from the GEMV; the result is scaled by
//! `2^8 * g` (the expert's global scale).
//!
//! Lane `(g = lane / 4, t = lane % 4)` loads, per 64-value span of K, bytes
//! `8t .. 8t + 8` (values `16t .. 16t + 16`, exactly scale block `t`) of
//! weight rows `g` and `g + 8`, i.e. a full 32-byte sector per lane quad.
//! The k index inside each MMA is permuted so the lane's values are
//! contiguous: MMA `j` (0..4) of the span takes the nibble pairs
//! `(v_i, v_{i+4})` of word `j / 2`, `i = 2 (j % 2) + {0, 1}`, as logical k
//! `(2t, 2t + 1)` and `(2t + 8, 2t + 9)`; the activations are paired the
//! same way with `prmt`. The CTA's `W` warps split K; warp 0 sums their
//! tiles through shared memory and writes the outputs.

use crate::gemv::{ldg_f32, ldg_nc_u8, ldg_v4, pdl_launch, pdl_wait, tanh_f32};
use crate::verify::dedup_tokens;
use cuda_device::convert::{cvt_f16x2_f32, cvt_rn_f16x2_e4m3x2};
use cuda_device::{SharedArray, device, kernel, ptx_asm, thread, warp};

#[inline(always)]
unsafe fn ldg_w2(p: *const u8) -> [u32; 2] {
    let (a, b): (u32, u32);
    unsafe {
        ptx_asm!(
            "ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];",
            out("=r") a,
            out("=r") b,
            in("l") p as u64,
        );
    }
    [a, b]
}

#[inline(always)]
fn prmt(a: u32, b: u32, sel: u32) -> u32 {
    let r: u32;
    unsafe {
        ptx_asm!("prmt.b32 %0, %1, %2, %3;", out("=r") r, in("r") a, in("r") b, in("r") sel);
    }
    r
}

#[inline(always)]
fn hmul2(a: u32, b: u32) -> u32 {
    let r: u32;
    unsafe {
        ptx_asm!("mul.rn.f16x2 %0, %1, %2;", out("=r") r, in("r") a, in("r") b);
    }
    r
}

/// The 8 e2m1 nibbles of `w` (nibble `i` = value `i`) as f16x2 pairs
/// `(v0, v4), (v1, v5), (v2, v6), (v3, v7)`, each times `2^-14 * s` with
/// `s` (f16x2, both halves equal) the block scale times 64.
#[inline(always)]
pub(crate) fn e2m1_pairs(w: u32, s: u32) -> [u32; 4] {
    const M: u32 = 0x0e00_0e00;
    const S: u32 = 0x8000_8000;
    [
        hmul2(((w << 9) & M) | ((w << 12) & S), s),
        hmul2(((w << 5) & M) | ((w << 8) & S), s),
        hmul2(((w << 1) & M) | ((w << 4) & S), s),
        hmul2(((w >> 3) & M) | (w & S), s),
    ]
}

/// An e4m3 scale byte as an f16x2 of (64 s, 64 s).
#[inline(always)]
pub(crate) fn scale64(sb: u32) -> u32 {
    let sb = sb & 0xff;
    hmul2(cvt_rn_f16x2_e4m3x2((sb | (sb << 8)) as u16), 0x5400_5400)
}

/// Activation pairs matching `e2m1_pairs` for 8 f16 values `x` (4 words):
/// `[(x0, x4), (x1, x5)]` and `[(x2, x6), (x3, x7)]`.
#[inline(always)]
pub(crate) fn x_pairs(x: [u32; 4]) -> [[u32; 2]; 2] {
    [[prmt(x[0], x[2], 0x5410), prmt(x[0], x[2], 0x7632)], [prmt(x[1], x[3], 0x5410), prmt(x[1], x[3], 0x7632)]]
}

/// `UP`: gate/up rows (even / odd row pairs), SwiGLU with caps into f16
/// `act`; else the down rows into f32 `out`. `NTI` 8-token n-tiles (1 for
/// up to 8 verify rows, 2 for 16), `W` warps splitting K (`k / 64`
/// divisible by `W`), `NS` spans per warp loaded at once (`k / 64 / W`).
#[device]
unsafe fn moe_mma_body<const UP: bool, const W: usize, const NTI: usize, const NS: usize>(
    red: *mut f32,
    out: *mut f32,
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
    // Up: the expert ids come from the router just before (wait first).
    // Down: they are two launches back, so dedup and the weight loads go
    // before the wait.
    if UP {
        unsafe {
            pdl_wait();
            pdl_launch();
        }
    }
    let a = thread::blockIdx_x();
    let (e, mask) = unsafe { dedup_tokens(idx, a, n_assign, top_k) };
    if mask == 0 {
        if !UP {
            unsafe {
                pdl_wait();
                pdl_launch();
            }
        }
        return;
    }
    let tid = thread::threadIdx_x() as usize;
    let wi = tid / 32;
    let lane = tid % 32;
    let gq = lane / 4;
    let t = lane % 4;
    let ku = k as usize;
    let rpe = rows_per_expert as usize;
    let row0 = thread::blockIdx_y() as usize * 16;
    let ra = e as usize * rpe + row0 + gq;
    let rb = ra + 8;
    let wa = unsafe { w.add(ra * (ku / 2) + 8 * t) };
    let wb = unsafe { w.add(rb * (ku / 2) + 8 * t) };
    let sa = unsafe { s.add(ra * (ku / 16) + t) };
    let sb = unsafe { s.add(rb * (ku / 16) + t) };
    let sp0 = wi * NS;
    // This warp's spans: weights (two words per row) and scale bytes.
    let mut wv = [[[0u32; 2]; 2]; NS];
    let mut sv = [[0u32; 2]; NS];
    #[unroll]
    for i in 0..NS {
        let sp = sp0 + i;
        wv[i] = [unsafe { ldg_w2(wa.add(sp * 32)) }, unsafe { ldg_w2(wb.add(sp * 32)) }];
        sv[i] = [unsafe { ldg_nc_u8(sa.add(sp * 4)) }, unsafe { ldg_nc_u8(sb.add(sp * 4)) }];
    }
    if !UP {
        unsafe {
            pdl_wait();
            pdl_launch();
        }
    }
    // Tokens of the mask in order; column n of n-tile i is token
    // `toks[8 i + n]` (past the count: the first token, not stored).
    let count = mask.count_ones() as usize;
    let mut toks = [0u32; 16];
    let mut m = mask;
    let first = mask.trailing_zeros();
    #[unroll]
    for n in 0..16usize {
        toks[n] = if m != 0 { m.trailing_zeros() } else { first };
        if m != 0 {
            m &= m - 1;
        }
    }
    // Activation rows of this lane's column in each n-tile.
    let mut xr = [core::ptr::null::<u8>(); NTI];
    #[unroll]
    for i in 0..NTI {
        let q = toks[8 * i + gq] as usize;
        xr[i] = if UP {
            unsafe { (x as *const u8).add((q * ku + 16 * t) * 2) }
        } else {
            unsafe { (act as *const u8).add((((a * nt) as usize + q) * ku + 16 * t) * 2) }
        };
    }
    let mut acc = [[0.0f32; 4]; NTI];
    #[unroll]
    for i in 0..NS {
        let sp = sp0 + i;
        let s64a = scale64(sv[i][0]);
        let s64b = scale64(sv[i][1]);
        #[unroll]
        for wd in 0..2usize {
            let pa = e2m1_pairs(wv[i][0][wd], s64a);
            let pb = e2m1_pairs(wv[i][1][wd], s64b);
            let fa = [[pa[0], pb[0], pa[1], pb[1]], [pa[2], pb[2], pa[3], pb[3]]];
            #[unroll]
            for nti in 0..NTI {
                let xv = unsafe { ldg_v4(xr[nti].add(sp * 128 + 16 * wd)) };
                let xp = x_pairs(xv);
                acc[nti] = unsafe { cuda_device::wmma::mma_m16n8k16_f32_f16(acc[nti], fa[0], xp[0]) };
                acc[nti] = unsafe { cuda_device::wmma::mma_m16n8k16_f32_f16(acc[nti], fa[1], xp[1]) };
            }
        }
    }
    if W > 1 {
        if wi > 0 {
            #[unroll]
            for nti in 0..NTI {
                #[unroll]
                for c in 0..4usize {
                    unsafe { *red.add(((wi - 1) * NTI * 4 + nti * 4 + c) * 32 + lane) = acc[nti][c] };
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
            for nti in 0..NTI {
                #[unroll]
                for c in 0..4usize {
                    acc[nti][c] += unsafe { *red.add(((v - 1) * NTI * 4 + nti * 4 + c) * 32 + lane) };
                }
            }
            v += 1;
        }
    }
    let f = unsafe { ldg_f32(g.add(e as usize)) } * 256.0f32;
    #[unroll]
    for nti in 0..NTI {
        #[unroll]
        for c in 0..4usize {
            let col = nti * 8 + 2 * t + (c & 1);
            let row = row0 + gq + if c >= 2 { 8 } else { 0 };
            let v = acc[nti][c] * f;
            let q = toks[col] as usize;
            if UP {
                // Row pairs (2i gate, 2i + 1 up) sit in lanes gq, gq ^ 1.
                let u = warp::shuffle_xor_f32(v, 4);
                if gq % 2 == 0 && col < count {
                    let sig = 1.0f32 / (1.0f32 + (0.0f32 - v).exp());
                    let gcap = tanh_f32(v / gate_cap) * gate_cap;
                    let ucap = tanh_f32(u / up_cap) * up_cap;
                    let y = gcap * sig * ucap;
                    unsafe {
                        *act.add(((a * nt) as usize + q) * (rpe / 2) + row / 2) = (cvt_f16x2_f32(y, 0.0) & 0xffff) as u16;
                    }
                }
            } else if col < count {
                unsafe { *out.add(((a * nt) as usize + q) * rpe + row) = v };
            }
        }
    }
}

macro_rules! moe_mma_variant {
    ($up:ident, $down:ident, $wu:expr, $nsu:expr, $wd:expr, $nsd:expr, $nti:expr) => {
        #[kernel]
        pub unsafe fn $up(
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
            static mut RED: SharedArray<f32, { 8 * 2 * 4 * 32 }> = SharedArray::UNINIT;
            let red = unsafe { SharedArray::as_raw_mut_ptr(&raw mut RED) };
            unsafe {
                moe_mma_body::<true, $wu, $nti, $nsu>(
                    red,
                    core::ptr::null_mut(),
                    act,
                    x,
                    idx,
                    w,
                    s,
                    g,
                    n_assign,
                    top_k,
                    nt,
                    rows_per_expert,
                    k,
                    gate_cap,
                    up_cap,
                )
            }
        }

        #[kernel]
        pub unsafe fn $down(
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
            static mut RED: SharedArray<f32, { 8 * 2 * 4 * 32 }> = SharedArray::UNINIT;
            let red = unsafe { SharedArray::as_raw_mut_ptr(&raw mut RED) };
            unsafe {
                moe_mma_body::<false, $wd, $nti, $nsd>(
                    red,
                    out,
                    act as *mut u16,
                    core::ptr::null(),
                    idx,
                    w,
                    s,
                    g,
                    n_assign,
                    top_k,
                    nt,
                    rows_per_expert,
                    k,
                    1.0,
                    1.0,
                )
            }
        }
    };
}

// Up: K = 2304 = 36 spans, 4 warps x 9; down: K = 1152 = 18 spans, 2 x 9.
moe_mma_variant!(moe_up_nvfp4_dedup_mma_n1, moe_down_nvfp4_dedup_mma_n1, 4, 9, 2, 9, 1);
moe_mma_variant!(moe_up_nvfp4_dedup_mma_n2, moe_down_nvfp4_dedup_mma_n2, 4, 9, 2, 9, 2);

// ---------------------------------------------------------------------------
// `moe_{up,down}_nvfp4_dedup_mma2_*`: the same tensor-core arithmetic, laid
// out for streaming: each warp owns one 16-row m-tile over the whole of K
// (no cross-warp reduction), a CTA `W` m-tiles of one expert. A lane loads 16
// contiguous weight bytes of rows g and g + 8 per 128-value "double span"
// (32 values = two scale blocks; `ld.global.nc.v4`, plus one u16 of
// scales per row), `NB` double spans in flight, and the activations of its
// token column (64 bytes) for each n-tile. Per double span: 8 MMAs per
// n-tile. Grid: (assignments, rows / (16 W)).
// ---------------------------------------------------------------------------

#[inline(always)]
unsafe fn ldg_w4(p: *const u8) -> [u32; 4] {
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

#[inline(always)]
pub(crate) unsafe fn ldg_u16(p: *const u8) -> u32 {
    let v: u16;
    unsafe {
        ptx_asm!("ld.global.nc.u16 %0, [%1];", out("=h") v, in("l") p as u64);
    }
    v as u32
}

#[device]
unsafe fn moe_mma2_body<const UP: bool, const NTI: usize, const NB: usize>(
    out: *mut f32,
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
    if UP {
        unsafe {
            pdl_wait();
            pdl_launch();
        }
    }
    let a = thread::blockIdx_x();
    let (e, mask) = unsafe { dedup_tokens(idx, a, n_assign, top_k) };
    if mask == 0 {
        if !UP {
            unsafe {
                pdl_wait();
                pdl_launch();
            }
        }
        return;
    }
    let tid = thread::threadIdx_x() as usize;
    let wi = tid / 32;
    let lane = tid % 32;
    let gq = lane / 4;
    let t = lane % 4;
    let ku = k as usize;
    let rpe = rows_per_expert as usize;
    let nw = (thread::blockDim_x() / 32) as usize;
    let row0 = (thread::blockIdx_y() as usize * nw + wi) * 16;
    let ra = e as usize * rpe + row0 + gq;
    let rb = ra + 8;
    let wa = unsafe { w.add(ra * (ku / 2) + 16 * t) };
    let wb = unsafe { w.add(rb * (ku / 2) + 16 * t) };
    let sa = unsafe { s.add(ra * (ku / 16) + 2 * t) };
    let sb = unsafe { s.add(rb * (ku / 16) + 2 * t) };
    let n_ds = ku / 128;
    // The first batch of weights (they do not depend on earlier kernels).
    let mut wv = [[[0u32; 4]; 2]; NB];
    let mut sv = [[0u32; 2]; NB];
    #[unroll]
    for i in 0..NB {
        if i < n_ds {
            wv[i] = [unsafe { ldg_w4(wa.add(i * 64)) }, unsafe { ldg_w4(wb.add(i * 64)) }];
            sv[i] = [unsafe { ldg_u16(sa.add(i * 8)) }, unsafe { ldg_u16(sb.add(i * 8)) }];
        }
    }
    if !UP {
        unsafe {
            pdl_wait();
            pdl_launch();
        }
    }
    let count = mask.count_ones() as usize;
    let mut toks = [0u32; 16];
    let mut m = mask;
    let first = mask.trailing_zeros();
    #[unroll]
    for n in 0..16usize {
        toks[n] = if m != 0 { m.trailing_zeros() } else { first };
        if m != 0 {
            m &= m - 1;
        }
    }
    let mut xr = [core::ptr::null::<u8>(); NTI];
    #[unroll]
    for i in 0..NTI {
        let q = toks[8 * i + gq] as usize;
        xr[i] = if UP {
            unsafe { (x as *const u8).add((q * ku + 32 * t) * 2) }
        } else {
            unsafe { (act as *const u8).add((((a * nt) as usize + q) * ku + 32 * t) * 2) }
        };
    }
    let mut acc = [[0.0f32; 4]; NTI];
    let mut base = 0usize;
    while base < n_ds {
        #[unroll]
        for i in 0..NB {
            let ds = base + i;
            if ds < n_ds {
                #[unroll]
                for wd in 0..4usize {
                    let blk = wd / 2;
                    let s64a = scale64(sv[i][0] >> (8 * blk));
                    let s64b = scale64(sv[i][1] >> (8 * blk));
                    let pa = e2m1_pairs(wv[i][0][wd], s64a);
                    let pb = e2m1_pairs(wv[i][1][wd], s64b);
                    let fa = [[pa[0], pb[0], pa[1], pb[1]], [pa[2], pb[2], pa[3], pb[3]]];
                    #[unroll]
                    for nti in 0..NTI {
                        let xv = unsafe { ldg_v4(xr[nti].add(ds * 256 + 16 * wd)) };
                        let xp = x_pairs(xv);
                        acc[nti] = unsafe { cuda_device::wmma::mma_m16n8k16_f32_f16(acc[nti], fa[0], xp[0]) };
                        acc[nti] = unsafe { cuda_device::wmma::mma_m16n8k16_f32_f16(acc[nti], fa[1], xp[1]) };
                    }
                }
            }
        }
        base += NB;
        // Next batch.
        #[unroll]
        for i in 0..NB {
            let ds = base + i;
            if ds < n_ds {
                wv[i] = [unsafe { ldg_w4(wa.add(ds * 64)) }, unsafe { ldg_w4(wb.add(ds * 64)) }];
                sv[i] = [unsafe { ldg_u16(sa.add(ds * 8)) }, unsafe { ldg_u16(sb.add(ds * 8)) }];
            }
        }
    }
    let f = unsafe { ldg_f32(g.add(e as usize)) } * 256.0f32;
    #[unroll]
    for nti in 0..NTI {
        #[unroll]
        for c in 0..4usize {
            let col = nti * 8 + 2 * t + (c & 1);
            let row = row0 + gq + if c >= 2 { 8 } else { 0 };
            let v = acc[nti][c] * f;
            let q = toks[col] as usize;
            if UP {
                let u = warp::shuffle_xor_f32(v, 4);
                if gq % 2 == 0 && col < count {
                    let sig = 1.0f32 / (1.0f32 + (0.0f32 - v).exp());
                    let gcap = tanh_f32(v / gate_cap) * gate_cap;
                    let ucap = tanh_f32(u / up_cap) * up_cap;
                    let y = gcap * sig * ucap;
                    unsafe {
                        *act.add(((a * nt) as usize + q) * (rpe / 2) + row / 2) = (cvt_f16x2_f32(y, 0.0) & 0xffff) as u16;
                    }
                }
            } else if col < count {
                unsafe { *out.add(((a * nt) as usize + q) * rpe + row) = v };
            }
        }
    }
}

macro_rules! moe_mma2_variant {
    ($up:ident, $down:ident, $nti:expr, $nb:expr) => {
        #[kernel]
        pub unsafe fn $up(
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
                moe_mma2_body::<true, $nti, $nb>(
                    core::ptr::null_mut(),
                    act,
                    x,
                    idx,
                    w,
                    s,
                    g,
                    n_assign,
                    top_k,
                    nt,
                    rows_per_expert,
                    k,
                    gate_cap,
                    up_cap,
                )
            }
        }

        #[kernel]
        pub unsafe fn $down(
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
            unsafe {
                moe_mma2_body::<false, $nti, $nb>(
                    out,
                    act as *mut u16,
                    core::ptr::null(),
                    idx,
                    w,
                    s,
                    g,
                    n_assign,
                    top_k,
                    nt,
                    rows_per_expert,
                    k,
                    1.0,
                    1.0,
                )
            }
        }
    };
}

moe_mma2_variant!(moe_up_nvfp4_dedup_mma2_n1b3, moe_down_nvfp4_dedup_mma2_n1b3, 1, 3);
moe_mma2_variant!(moe_up_nvfp4_dedup_mma2_n2b3, moe_down_nvfp4_dedup_mma2_n2b3, 2, 3);
moe_mma2_variant!(moe_up_nvfp4_dedup_mma2_n1b6, moe_down_nvfp4_dedup_mma2_n1b6, 1, 6);
moe_mma2_variant!(moe_up_nvfp4_dedup_mma2_n2b6, moe_down_nvfp4_dedup_mma2_n2b6, 2, 6);
