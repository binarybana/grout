//! Q8_0 dense projections for short prefill chunks on the tensor cores
//! (`gemm_q8d_mma_w{W}_n{NT}`), with the prefill path's arithmetic:
//! `out[out_row0 + j, r] = sum_k f16(w[r, k] * s[r, k / 32]) * x[x_row0 + j, k]`
//! in f32, i.e. the weights `q8_dequant` would write (each int8 is made an
//! exact f16, then `mul.rn.f16x2` by its f16 block scale: the product of an
//! 8-bit integer and an f16 is exact in f32, so this is the same single
//! rounding as `q8_dequant`'s f32 multiply + RN convert) fed to
//! f16 x f16 -> f32 MMAs. Only the f32 summation order differs from
//! `q8_dequant` + cuBLAS, so no dequantized copy of the weights is needed.
//!
//! The lane layout is `verify.rs`'s `gemm_q8_mma` (16 weight rows a CTA,
//! lane `(g, t)` owns bytes `8t..8t+8` of each 32-value block of rows `g`
//! and `g + 8`, the k index permuted inside each MMA so those bytes and the
//! matching 8 activations are contiguous; `W` warps split K and sum through
//! shared memory in warp order), but the block scale is applied to the
//! weights before the MMA instead of to its result, and `NT` 8-row n-tiles
//! accumulate straight into f32. Each output is a fixed-order sum, the same
//! for any chunk length. PDL: the first weight batch is issued before
//! `griddepcontrol.wait`.

use crate::gemv::{ldg_nc_u16, ldg_v4, pdl_launch, pdl_wait};
use cuda_device::{device, kernel, ptx_asm, thread};

#[inline(always)]
unsafe fn ldg_nc_v2(p: *const u8) -> [u32; 2] {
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

/// Bytes `sel` of `wx` (int8 values offset by 128, i.e. `w ^ 0x80`) as an
/// exact f16x2: `0x64XX` is `1024 + XX`, minus 1152.
#[inline(always)]
fn i8x2_f16x2(wx: u32, sel: u32) -> u32 {
    let r: u32;
    let d: u32;
    unsafe {
        ptx_asm!("prmt.b32 %0, %1, %2, %3;", out("=r") r, in("r") wx, in("r") 0x6464_6464u32, in("r") sel);
        ptx_asm!("sub.rn.f16x2 %0, %1, %2;", out("=r") d, in("r") r, in("r") 0x6480_6480u32);
    }
    d
}

#[inline(always)]
fn hmul2(a: u32, b: u32) -> u32 {
    let r: u32;
    unsafe {
        ptx_asm!("mul.rn.f16x2 %0, %1, %2;", out("=r") r, in("r") a, in("r") b);
    }
    r
}

/// Dequantized A fragments of the two MMAs of one block: the 8 bytes
/// `wa` of row g (scale `sa`, f16x2) and `wb` of row g + 8 (`sb`).
#[inline(always)]
fn a_frags_dq(wa: [u32; 2], wb: [u32; 2], sa: u32, sb: u32) -> [[u32; 4]; 2] {
    let mut f = [[0u32; 4]; 2];
    #[allow(clippy::needless_range_loop)]
    for j in 0..2 {
        let a = wa[j] ^ 0x8080_8080;
        let b = wb[j] ^ 0x8080_8080;
        f[j] = [
            hmul2(i8x2_f16x2(a, 0x5140), sa),
            hmul2(i8x2_f16x2(b, 0x5140), sb),
            hmul2(i8x2_f16x2(a, 0x7362), sa),
            hmul2(i8x2_f16x2(b, 0x7362), sb),
        ];
    }
    f
}

#[device]
unsafe fn q8d_mma_body<const W: usize, const NT: usize, const NB: usize>(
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
                let fr = a_frags_dq(wva[j], wvb[j], sva[j] | (sva[j] << 16), svb[j] | (svb[j] << 16));
                #[unroll]
                for nt in 0..NT {
                    let xv = unsafe { ldg_v4(xp[nt].add(b * 64)) };
                    acc[nt] = unsafe { cuda_device::wmma::mma_m16n8k16_f32_f16(acc[nt], fr[0], [xv[0], xv[1]]) };
                    acc[nt] = unsafe { cuda_device::wmma::mma_m16n8k16_f32_f16(acc[nt], fr[1], [xv[2], xv[3]]) };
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

macro_rules! q8d_mma_variant {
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
            unsafe { q8d_mma_body::<$w, $nt, $nb>(red, out, x, w, s, m, k, nr, x_row0, out_row0) }
        }
    };
}

q8d_mma_variant!(gemm_q8d_mma_w8_n2, 8, 2, 6);
q8d_mma_variant!(gemm_q8d_mma_w8_n4, 8, 4, 4);
q8d_mma_variant!(gemm_q8d_mma_w8_n8, 8, 8, 2);
q8d_mma_variant!(gemm_q8d_mma_w4_n8, 4, 8, 2);
