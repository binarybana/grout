//! Muse Glimmer DFlash-2 drafter (`src/glimmer/dflash.rs`): everything that is
//! not an NVFP4 projection (those run `glimmer.rs`'s `glm_w4_*`).
//!
//! One CTA per block row wherever a kernel works on whole residual rows, so a
//! row's bits never depend on the number of rows. Residual, norms and block
//! convolutions are f32; f16 only where a projection or the attention reads.
//!
//! Step words (`step`, i32, uploaded per launch of a graph): see `SW_*`.
//! PDL: before `griddepcontrol.wait` a kernel only reads weights and the step
//! words, which no kernel of the drafter writes.

use crate::gemv::{group_sum, ldg_f32, ldg_i32, ldg_nc_v4, ldg_v4, pdl_launch, pdl_wait};
use cuda_device::convert::{cvt_f16x2_f32, cvt_f32_f16x2_hi, cvt_f32_f16x2_lo, cvt_rn_f16x2_e4m3x2};
use cuda_device::float::{div_rn_f32, ex2_approx_f32, rsqrt_approx_f32};
use cuda_device::wmma::mma_m16n8k16_f32_f16;
use cuda_device::{DynamicSharedArray, SharedArray, device, kernel, launch_bounds, ptx_asm, thread, warp};

/// First position of the rows being appended to the context.
const SW_POS0: usize = 0;
/// How many of them are live.
const SW_N: usize = 1;
/// Committed positions = the anchor's position.
const SW_LEN: usize = 2;
/// Lowest position the context ring still holds.
const SW_LO: usize = 3;
const SW_ANCHOR: usize = 4;
/// First tap row to append.
const SW_ROW0: usize = 5;

/// Alternative choices kept per draft position (`src/glimmer/dflash.rs`).
const ALTS: usize = 3;
const HID: usize = 6656;
/// 8 channels per lane.
const ROW_THREADS: usize = HID / 8;
const ROW_WARPS: usize = ROW_THREADS / 32;
const FULL: u32 = 0xffff_ffff;
const LOG2E: f32 = 1.442_695_f32;
const NEG: f32 = -1.0e30_f32;
/// Convolution groups (16 channels each).
const GROUPS: usize = HID / 16;

#[inline(always)]
fn to_f16(v: f32) -> u16 {
    (cvt_f16x2_f32(v, 0.0) & 0xffff) as u16
}

/// `cvt_f16x2_f32(a, b)` puts `a` low (as `attn.rs` uses it for P).
#[inline(always)]
fn pack2(lo: f32, hi: f32) -> u32 {
    cvt_f16x2_f32(lo, hi)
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
fn fmax(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// 8 f32 (two aligned 16-byte loads), coherent.
#[inline(always)]
unsafe fn ld8(p: *const f32) -> [f32; 8] {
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

/// `w * v * rsqrt(mean(v^2) + 1e-5)` of the CTA's row (8 channels per lane),
/// to f32 `h` and f16 `u` (either may be null).
#[device]
unsafe fn norm_out(v: &[f32; 8], w: &[f32; 8], red: *mut f32, h: *mut f32, u: *mut u16, tid: usize) {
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
    while i < ROW_WARPS {
        tot += unsafe { *red.add(i) };
        i += 1;
    }
    let inv = rsqrt_approx_f32(tot * (1.0 / HID as f32) + 1.0e-5);
    #[unroll]
    for j in 0..8usize {
        let y = v[j] * inv * w[j];
        if !h.is_null() {
            unsafe { *h.add(j) = y };
        }
        if !u.is_null() {
            unsafe { *u.add(j) = to_f16(y) };
        }
    }
}

/// Row `t` of the block: `x = embed[t == 0 ? anchor : mask]` (raw, no
/// `embed_norm`; `f16(f32(code * scale) * g2)` as every dequantized weight of
/// the oracle), and layer 0's input norm of it. Grid: (rows,), 832 threads.
#[kernel]
#[launch_bounds(832, 1)]
pub unsafe fn dfl_embed_k(
    x: *mut f32,
    h: *mut f32,
    u: *mut u16,
    ids_out: *mut u32,
    step: *const i32,
    codes: *const u8,
    scales: *const u8,
    g2: f32,
    w: *const f32,
    mask: u32,
) {
    static mut RED: SharedArray<f32, ROW_WARPS> = SharedArray::UNINIT;
    let red = unsafe { SharedArray::as_raw_mut_ptr(&raw mut RED) };
    let tid = thread::threadIdx_x() as usize;
    let t = thread::blockIdx_x() as usize;
    let wv = unsafe { ld8(w.add(tid * 8)) };
    unsafe { pdl_wait() };
    unsafe { pdl_launch() };
    let id = if t == 0 { unsafe { ldg_i32(step.add(SW_ANCHOR)) as u32 } } else { mask };
    if tid == 0 {
        unsafe { *ids_out.add(t) = id };
    }
    let c = unsafe { core::ptr::read_volatile((codes.add(id as usize * (HID / 2) + tid * 4)) as *const u32) };
    let sb = unsafe { core::ptr::read_volatile(scales.add(id as usize * (HID / 16) + tid / 2)) } as u32;
    let s = cvt_f32_f16x2_lo(cvt_rn_f16x2_e4m3x2((sb | (sb << 8)) as u16));
    let off = t * HID + tid * 8;
    let mut v = [0.0f32; 8];
    #[unroll]
    for j in 0..8usize {
        // e2m1 nibble -> f16 value * 2^-14.
        let n = (c >> (4 * j as u32)) & 15;
        let f = cvt_f32_f16x2_lo(((n & 7) << 9) | ((n & 8) << 12)) * 16384.0f32;
        v[j] = cvt_f32_f16x2_lo(to_f16(f * s * g2) as u32);
        unsafe { *x.add(off + j) = v[j] };
    }
    unsafe { norm_out(&v, &wv, red, h.add(off), u.add(off), tid) };
}

/// f16 rows `[t, 5 * HID]` of the five tapped residuals (tap rows
/// `step[ROW0] + t`), each times `gain`. Rows past `step[N]` are zeroed.
/// Grid: (rows,), 832 threads.
#[kernel]
#[launch_bounds(832, 1)]
pub unsafe fn dfl_taps_k(
    out: *mut u16,
    step: *const i32,
    t0: *const f32,
    t1: *const f32,
    t2: *const f32,
    t3: *const f32,
    t4: *const f32,
    gain: f32,
) {
    let tid = thread::threadIdx_x() as usize;
    let t = thread::blockIdx_x() as usize;
    unsafe { pdl_wait() };
    unsafe { pdl_launch() };
    let live = (t as i32) < unsafe { ldg_i32(step.add(SW_N)) };
    let row = unsafe { ldg_i32(step.add(SW_ROW0)) } as usize + t;
    let src = [t0, t1, t2, t3, t4];
    #[unroll]
    for i in 0..5usize {
        let mut v = [0.0f32; 8];
        if live {
            v = unsafe { ld8(src[i].add(row * HID + tid * 8)) };
        }
        let o = unsafe { out.add((t * 5 + i) * HID + tid * 8) as *mut u32 };
        #[unroll]
        for j in 0..4usize {
            unsafe { *o.add(j) = pack2(v[2 * j] * gain, v[2 * j + 1] * gain) };
        }
    }
}

/// `u[t] = f16(w * y[t] * rsqrt(mean(y[t]^2) + eps'))` with `y` scaled back by
/// `ungain` first (`hidden_norm` of the context projection). Grid: (rows,).
#[kernel]
#[launch_bounds(832, 1)]
pub unsafe fn dfl_norm_k(u: *mut u16, y: *const f32, w: *const f32, ungain: f32) {
    static mut RED: SharedArray<f32, ROW_WARPS> = SharedArray::UNINIT;
    let red = unsafe { SharedArray::as_raw_mut_ptr(&raw mut RED) };
    let tid = thread::threadIdx_x() as usize;
    let off = thread::blockIdx_x() as usize * HID + tid * 8;
    let wv = unsafe { ld8(w.add(tid * 8)) };
    unsafe { pdl_wait() };
    unsafe { pdl_launch() };
    let mut v = unsafe { ld8(y.add(off)) };
    #[unroll]
    for j in 0..8usize {
        v[j] *= ungain;
    }
    unsafe { norm_out(&v, &wv, red, core::ptr::null_mut(), u.add(off), tid) };
}

/// Block convolution, one side, at 8 channels of row `t`: `coef[tap, c] =
/// base[tap, c] + delta[t, tap, c / 16]`, `coef[0] * y[t] + coef[1] * y[t-1]`
/// (nothing before row 0).
#[device]
unsafe fn conv8(y: *const f32, delta: *const f32, b0: &[f32; 8], b1: &[f32; 8], side: usize, t: usize, tid: usize) -> [f32; 8] {
    let d = unsafe { delta.add(t * 4 * GROUPS + side * 2 * GROUPS + tid / 2) };
    let d0 = unsafe { ldg_f32(d) };
    let d1 = unsafe { ldg_f32(d.add(GROUPS)) };
    let cur = unsafe { ld8(y.add(t * HID + tid * 8)) };
    let mut prev = [0.0f32; 8];
    if t > 0 {
        prev = unsafe { ld8(y.add((t - 1) * HID + tid * 8)) };
    }
    let mut o = [0.0f32; 8];
    #[unroll]
    for j in 0..8usize {
        o[j] = (b0[j] + d0) * cur[j] + (b1[j] + d1) * prev[j];
    }
    o
}

/// `prepare`: `a[t] = f16(conv(side 0, h)[t])`. `base` `[2 sides, 2 taps,
/// HID]`, `delta` `[rows, 2, 2, GROUPS]`. Grid: (rows,), 832 threads.
#[kernel]
#[launch_bounds(832, 1)]
pub unsafe fn dfl_prepare_k(a: *mut u16, h: *const f32, delta: *const f32, base: *const f32) {
    let tid = thread::threadIdx_x() as usize;
    let t = thread::blockIdx_x() as usize;
    let b0 = unsafe { ld8(base.add(tid * 8)) };
    let b1 = unsafe { ld8(base.add(HID + tid * 8)) };
    unsafe { pdl_wait() };
    unsafe { pdl_launch() };
    let o = unsafe { conv8(h, delta, &b0, &b1, 0, t, tid) };
    let ap = unsafe { a.add(t * HID + tid * 8) as *mut u32 };
    #[unroll]
    for j in 0..4usize {
        unsafe { *ap.add(j) = pack2(o[2 * j], o[2 * j + 1]) };
    }
}

/// `finish` + residual + the next norm: `x[t] += conv(side 1, y)[t]`, then
/// `h[t] = w * R(x[t])` in f32 and f16 (`h` may be null). Grid: (rows,).
#[kernel]
#[launch_bounds(832, 1)]
pub unsafe fn dfl_finish_k(
    x: *mut f32,
    h: *mut f32,
    u: *mut u16,
    y: *const f32,
    delta: *const f32,
    base: *const f32,
    w: *const f32,
) {
    static mut RED: SharedArray<f32, ROW_WARPS> = SharedArray::UNINIT;
    let red = unsafe { SharedArray::as_raw_mut_ptr(&raw mut RED) };
    let tid = thread::threadIdx_x() as usize;
    let t = thread::blockIdx_x() as usize;
    let b0 = unsafe { ld8(base.add(2 * HID + tid * 8)) };
    let b1 = unsafe { ld8(base.add(3 * HID + tid * 8)) };
    let wv = unsafe { ld8(w.add(tid * 8)) };
    unsafe { pdl_wait() };
    unsafe { pdl_launch() };
    let o = unsafe { conv8(y, delta, &b0, &b1, 1, t, tid) };
    let off = t * HID + tid * 8;
    let mut v = unsafe { ld8(x.add(off)) };
    #[unroll]
    for j in 0..8usize {
        v[j] += o[j];
        unsafe { *x.add(off + j) = v[j] };
    }
    let hp = if h.is_null() { h } else { unsafe { h.add(off) } };
    unsafe { norm_out(&v, &wv, red, hp, u.add(off), tid) };
}

// ---- dense f16 projection (the BF16 matrices) --------------------------------

/// Span `ds` of weight rows `g` and `g + 8` (`wp` at row `g`, value `32 t`).
#[device]
unsafe fn load_f16w(wp: *const u8, ku: usize, ds: usize) -> [[[u32; 4]; 4]; 2] {
    let mut v = [[[0u32; 4]; 4]; 2];
    #[unroll]
    for h in 0..2usize {
        #[unroll]
        for i in 0..4usize {
            v[h][i] = unsafe { ldg_nc_v4(wp.add(h * 8 * ku * 2 + ds * 256 + 16 * i)) };
        }
    }
    v
}

/// f32 `out[q, r] = sum_k w[r, k] x[q, k]`, `w` f16 `[m, k]`, `q < nr <= 16`:
/// `mma.sync.m16n8k16`, one 16-row weight tile per CTA, four warps splitting
/// K in 128-value spans. Lane `(g, t)` takes values `32 t ..` of a span for
/// weight rows `g`, `g + 8` and activation rows `g` (+8): the k index inside
/// each MMA is permuted alike on both sides. Grid: (m / 16,), 128 threads.
#[kernel]
#[launch_bounds(128, 2)]
pub unsafe fn dfl_f16_proj_k(out: *mut f32, x: *const u8, w: *const u8, m: u32, k: u32, nr: u32) {
    const W: usize = 4;
    static mut RED: SharedArray<f32, { 3 * 2 * 4 * 32 }> = SharedArray::UNINIT;
    let red = unsafe { SharedArray::as_raw_mut_ptr(&raw mut RED) };
    let tid = thread::threadIdx_x() as usize;
    let (wi, lane) = (tid / 32, tid % 32);
    let (g, t) = (lane / 4, lane % 4);
    let r = thread::blockIdx_x() as usize * 16 + g;
    let (ku, mu, nru) = (k as usize, m as usize, nr as usize);
    let n_ds = ku / 128;
    let wp = unsafe { w.add((r * ku + 32 * t) * 2) };
    let xp = unsafe { x.add(32 * t * 2) };
    let mut ds = wi;
    let mut wv = unsafe { load_f16w(wp, ku, ds) };
    unsafe { pdl_wait() };
    unsafe { pdl_launch() };
    let mut acc = [[0.0f32; 4]; 2];
    while ds < n_ds {
        let next = ds + W;
        let wn = if next < n_ds { unsafe { load_f16w(wp, ku, next) } } else { wv };
        #[unroll]
        for nt in 0..2usize {
            let q = nt * 8 + g;
            // Every lane of the warp runs the MMA; absent rows are zero.
            let mut xv = [[0u32; 4]; 4];
            if q < nru {
                #[unroll]
                for i in 0..4usize {
                    xv[i] = unsafe { ldg_v4(xp.add(q * ku * 2 + ds * 256 + 16 * i)) };
                }
            }
            #[unroll]
            for j in 0..8usize {
                let (i, e) = (j / 2, 2 * (j % 2));
                let a = [wv[0][i][e], wv[1][i][e], wv[0][i][e + 1], wv[1][i][e + 1]];
                acc[nt] = unsafe { mma_m16n8k16_f32_f16(acc[nt], a, [xv[i][e], xv[i][e + 1]]) };
            }
        }
        wv = wn;
        ds = next;
    }
    if wi > 0 {
        #[unroll]
        for nt in 0..2usize {
            #[unroll]
            for c in 0..4usize {
                unsafe { *red.add((((wi - 1) * 2 + nt) * 4 + c) * 32 + lane) = acc[nt][c] };
            }
        }
    }
    thread::sync_threads();
    if wi > 0 {
        return;
    }
    #[unroll]
    for nt in 0..2usize {
        #[unroll]
        for c in 0..4usize {
            #[unroll]
            for v in 0..3usize {
                acc[nt][c] += unsafe { *red.add(((v * 2 + nt) * 4 + c) * 32 + lane) };
            }
            let q = nt * 8 + 2 * t + c % 2;
            if q < nru {
                unsafe { *out.add(q * mu + r + 8 * (c / 2)) = acc[nt][c] };
            }
        }
    }
}

// ---- attention ----------------------------------------------------------------

const KVH: usize = 8;
const QPK: usize = 4;
const WINDOW: i32 = 2048;

/// QK norm, RoPE and the K / V ring write of one block row and layer.
///
/// `src` `[layers, rows, stride]` f32 holds (`q` non-null) q heads 0..32, then
/// k heads 0..8 and v heads 0..8 at column `kv_col`, 128 channels each. `q` /
/// `k`: `w * R(x, 1e-5)`, then half-split RoPE at the row's position, to f16.
/// Row `t` has position `step[pos_word] + t`; with `cnt_word >= 0` rows `t >=
/// step[cnt_word]` write nothing. `ring` f16 `[layers, 2 (K, V), 8, r_rows,
/// 128]`, position `p` at ring row `p % r_rows`. `qn` / `kn` `[layers, 128]`.
/// cos / sin of `p * f_i` from tables of `p >> 10` and `p & 1023`, `[1024, 64,
/// 2]` each. Grid: (rows, layers), 384 threads: warp `w` takes vectors `4 w ..`
/// (q: 0..32, k: 32..40, v: 40..48).
#[kernel]
#[launch_bounds(384, 1)]
pub unsafe fn dfl_qkv_k(
    q: *mut u16,
    ring: *mut u16,
    src: *const f32,
    stride: u32,
    src_rows: u32,
    kv_col: u32,
    step: *const i32,
    pos_word: u32,
    cnt_word: i32,
    r_rows: u32,
    layer0: u32,
    qn: *const f32,
    kn: *const f32,
    rope_hi: *const f32,
    rope_lo: *const f32,
) {
    let tid = thread::threadIdx_x() as usize;
    let (wid, lane) = (tid / 32, tid % 32);
    let t = thread::blockIdx_x() as usize;
    let li = thread::blockIdx_y() as usize;
    let layer = layer0 as usize + li;
    let chans = [2 * lane, 2 * lane + 1, 64 + 2 * lane, 64 + 2 * lane + 1];
    let is_q = wid < 8;
    let nw = if is_q { unsafe { qn.add(layer * 128) } } else { unsafe { kn.add(layer * 128) } };
    let mut w = [0.0f32; 4];
    #[unroll]
    for j in 0..4usize {
        w[j] = unsafe { *nw.add(chans[j]) };
    }
    let pos = unsafe { ldg_i32(step.add(pos_word as usize)) } as usize + t;
    let live = cnt_word < 0 || (t as i32) < unsafe { ldg_i32(step.add(cnt_word as usize)) };
    let mut cs = [[0.0f32; 2]; 2];
    // Dead rows of an append at the end of the context lie past the table.
    let hi = if pos >> 10 < 1023 { pos >> 10 } else { 1023 };
    #[unroll]
    for j in 0..2usize {
        let f = 2 * lane + j;
        let a = unsafe { rope_hi.add((hi * 64 + f) * 2) };
        let b = unsafe { rope_lo.add(((pos & 1023) * 64 + f) * 2) };
        let (ca, sa, cb, sb) = unsafe { (*a, *a.add(1), *b, *b.add(1)) };
        cs[j] = [ca * cb - sa * sb, sa * cb + ca * sb];
    }
    unsafe { pdl_wait() };
    unsafe { pdl_launch() };
    if !live || (is_q && q.is_null()) {
        return;
    }
    let row = unsafe { src.add((li * src_rows as usize + t) * stride as usize) };
    let rr = r_rows as usize;
    #[unroll]
    for i in 0..4usize {
        let vec = wid * 4 + i;
        let is_v = vec >= 40;
        let col = if is_q { vec * 128 } else { kv_col as usize + (vec - 32) * 128 };
        let mut v = [0.0f32; 4];
        #[unroll]
        for j in 0..4usize {
            v[j] = unsafe { ldg_f32(row.add(col + chans[j])) };
        }
        if !is_v {
            let ss = group_sum::<32>(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
            let inv = rsqrt_approx_f32(ss * (1.0 / 128.0) + 1.0e-5);
            #[unroll]
            for j in 0..4usize {
                v[j] = v[j] * inv * w[j];
            }
            #[unroll]
            for j in 0..2usize {
                let (a, b) = (v[j], v[j + 2]);
                v[j] = a * cs[j][0] - b * cs[j][1];
                v[j + 2] = b * cs[j][0] + a * cs[j][1];
            }
        }
        let dst = if is_q {
            unsafe { q.add((t * 32 + vec) * 128) }
        } else {
            unsafe { ring.add(((layer * 16 + vec - 32) * rr + pos % rr) * 128) }
        };
        #[unroll]
        for j in 0..4usize {
            unsafe { *dst.add(chans[j]) = to_f16(v[j]) };
        }
    }
}

/// K of 16 ring rows: `[n8 tile][4 x 16 bytes]` of key `8 tile + g`,
/// channels `32 c ..`.
#[device]
unsafe fn load_k(kc: *const u8, row0: usize, g: usize, c: usize) -> [[[u32; 4]; 4]; 2] {
    let kb = unsafe { kc.add(row0 * 256) };
    let mut k = [[[0u32; 4]; 4]; 2];
    #[unroll]
    for nt in 0..2usize {
        #[unroll]
        for i in 0..4usize {
            k[nt][i] = unsafe { ldg_v4(kb.add((8 * nt + g) * 256 + 64 * c + 16 * i)) };
        }
    }
    k
}

/// V of 16 ring rows: `[key 2c, 2c+1, 2c+8, 2c+9][2 x 16 bytes]`, channels
/// `16 g ..`.
#[device]
unsafe fn load_v(vc: *const u8, row0: usize, g: usize, c: usize) -> [[[u32; 4]; 2]; 4] {
    let vb = unsafe { vc.add(row0 * 256) };
    let mut v = [[[0u32; 4]; 2]; 4];
    #[unroll]
    for i in 0..4usize {
        let key = (i / 2) * 8 + 2 * c + (i % 2);
        v[i] = [unsafe { ldg_v4(vb.add(key * 256 + 32 * g)) }, unsafe { ldg_v4(vb.add(key * 256 + 32 * g + 16)) }];
    }
    v
}

/// Warps per CTA. 16 would leave 128 registers a thread; the loop keeps ~160
/// alive (partial, Q, next K and V) and spills cost more than the warps gain.
const AW: usize = 8;

/// Block attention of one layer: row `t` (position `P + t`, `P = step[LEN]`)
/// sees every ring key in `[max(lo, P + t - 2047), P + rows)`: the committed
/// context inside the window and the whole block. Softmax scale `128^-0.5`.
/// `out` f16 `[rows, 4096]`, head-major.
///
/// One CTA per (16 query rows, KV head): query row `i` is token `i / 4`, head
/// `4 kvh + i % 4`. Its 8 warps take the 16-key tiles round robin, each with
/// its own online softmax (`attn.rs`'s MMA layouts); then the maxima and sums
/// are shared, every warp rescales its partial, and all lanes add them up.
/// Grid: (ceil(4 rows / 16), 8), 256 threads; dynamic shared memory of
/// `ATTN_SMEM` bytes in `dflash.rs` (static arrays stop at 48 KiB).
#[kernel]
#[launch_bounds(256, 1)]
pub unsafe fn dfl_attn_k(out: *mut u16, q: *const u8, ring: *const u8, step: *const i32, r_rows: u32, rows: u32) {
    // Partials `[warp][16 rows][128]`, then `[warp][16 rows][m, l]`.
    let red = unsafe { DynamicSharedArray::<u8, 16>::get_raw() }.cast::<f32>();
    let ml = unsafe { red.add(AW * 16 * 128) };
    let tid = thread::threadIdx_x() as usize;
    let (wi, lane) = (tid / 32, tid % 32);
    let (g, c) = (lane / 4, lane % 4);
    let mt = thread::blockIdx_x() as usize;
    let kvh = thread::blockIdx_y() as usize;
    let rr = r_rows as usize;
    let p0 = unsafe { ldg_i32(step.add(SW_LEN)) };
    let lo = unsafe { ldg_i32(step.add(SW_LO)) };
    unsafe { pdl_wait() };
    unsafe { pdl_launch() };
    let first = fmax_i(lo, p0 - WINDOW + 1);
    let first = if first > 0 { first } else { 0 };
    let end = p0 + rows as i32;
    let tile0 = first as usize / 16;
    let tile_end = (end as usize).div_ceil(16);
    let kc = unsafe { ring.add(kvh * rr * 256) };
    let vc = unsafe { ring.add((KVH + kvh) * rr * 256) };

    let mut tok = [0usize; 2];
    let mut lo_q = [0i32; 2];
    let mut qa = [[0u32; 4]; 8];
    let mut wr = [[0u32; 16]; 2];
    #[unroll]
    for h in 0..2usize {
        let r = mt * 16 + g + 8 * h;
        tok[h] = r / QPK;
        lo_q[h] = fmax_i(first, p0 + tok[h] as i32 - WINDOW + 1);
        let qp = unsafe { q.add(((tok[h] * 32 + kvh * QPK + r % QPK) * 128 + 32 * c) * 2) };
        if tok[h] < rows as usize {
            #[unroll]
            for i in 0..4usize {
                let a = unsafe { ldg_v4(qp.add(16 * i)) };
                wr[h][4 * i] = a[0];
                wr[h][4 * i + 1] = a[1];
                wr[h][4 * i + 2] = a[2];
                wr[h][4 * i + 3] = a[3];
            }
        }
    }
    #[unroll]
    for j in 0..8usize {
        qa[j] = [wr[0][2 * j], wr[1][2 * j], wr[0][2 * j + 1], wr[1][2 * j + 1]];
    }
    const SL: f32 = 0.088_388_35 * LOG2E;

    let mut m = [NEG; 2];
    let mut l = [0.0f32; 2];
    let mut o = [[0.0f32; 4]; 16];
    let mut jt = tile0 + wi;
    let mut kr = [[[0u32; 4]; 4]; 2];
    let mut vr = [[[0u32; 4]; 2]; 4];
    if jt < tile_end {
        kr = unsafe { load_k(kc, (jt * 16) % rr, g, c) };
        vr = unsafe { load_v(vc, (jt * 16) % rr, g, c) };
    }
    while jt < tile_end {
        let key0 = (jt * 16) as i32;
        let mut s = [[0.0f32; 4]; 2];
        #[unroll]
        for nt in 0..2usize {
            let mut a = [0.0f32; 4];
            #[unroll]
            for j in 0..8usize {
                a = unsafe { mma_m16n8k16_f32_f16(a, qa[j], [kr[nt][j / 2][2 * (j % 2)], kr[nt][j / 2][2 * (j % 2) + 1]]) };
            }
            #[unroll]
            for e in 0..4usize {
                s[nt][e] = a[e] * SL;
            }
        }
        let nx = jt + AW;
        if nx < tile_end {
            kr = unsafe { load_k(kc, (nx * 16) % rr, g, c) };
        }
        let mut valid = [[true; 4]; 2];
        #[unroll]
        for nt in 0..2usize {
            #[unroll]
            for e in 0..4usize {
                let key = key0 + (nt * 8 + 2 * c + (e & 1)) as i32;
                let v = key >= lo_q[e / 2] && key < end;
                valid[nt][e] = v;
                if !v {
                    s[nt][e] = NEG;
                }
            }
        }
        let mut alpha = [0.0f32; 2];
        let mut mn = [0.0f32; 2];
        #[unroll]
        for h in 0..2usize {
            let mut mx = fmax(fmax(s[0][2 * h], s[0][2 * h + 1]), fmax(s[1][2 * h], s[1][2 * h + 1]));
            mx = fmax(mx, warp::shuffle_xor_f32(mx, 1));
            mx = fmax(mx, warp::shuffle_xor_f32(mx, 2));
            mn[h] = fmax(m[h], mx);
            alpha[h] = ex2_approx_f32(m[h] - mn[h]);
            m[h] = mn[h];
        }
        let mut p = [[0.0f32; 4]; 2];
        #[unroll]
        for nt in 0..2usize {
            #[unroll]
            for e in 0..4usize {
                let pe = ex2_approx_f32(s[nt][e] - mn[e / 2]);
                p[nt][e] = if valid[nt][e] { pe } else { 0.0 };
            }
        }
        #[unroll]
        for h in 0..2usize {
            l[h] = l[h] * alpha[h] + (p[0][2 * h] + p[0][2 * h + 1] + p[1][2 * h] + p[1][2 * h + 1]);
        }
        let pa = [pack2(p[0][0], p[0][1]), pack2(p[0][2], p[0][3]), pack2(p[1][0], p[1][1]), pack2(p[1][2], p[1][3])];
        #[unroll]
        for t in 0..16usize {
            o[t][0] *= alpha[0];
            o[t][1] *= alpha[0];
            o[t][2] *= alpha[1];
            o[t][3] *= alpha[1];
            // Channel 16 g + t of keys 2c, 2c+1 (b0) and 2c+8, 2c+9 (b1).
            let (half, word) = (t / 8, (t % 8) / 2);
            let sel = if t % 2 == 0 { 0x5410u32 } else { 0x7632u32 };
            let b0 = prmt(vr[0][half][word], vr[1][half][word], sel);
            let b1 = prmt(vr[2][half][word], vr[3][half][word], sel);
            o[t] = unsafe { mma_m16n8k16_f32_f16(o[t], pa, [b0, b1]) };
        }
        if nx < tile_end {
            vr = unsafe { load_v(vc, (nx * 16) % rr, g, c) };
        }
        jt = nx;
    }
    // `l` so far covers the four keys-columns of this lane only.
    #[unroll]
    for h in 0..2usize {
        l[h] += warp::shuffle_xor_f32(l[h], 1);
        l[h] += warp::shuffle_xor_f32(l[h], 2);
        if c == 0 {
            unsafe {
                *ml.add((wi * 16 + g + 8 * h) * 2) = m[h];
                *ml.add((wi * 16 + g + 8 * h) * 2 + 1) = l[h];
            }
        }
    }
    thread::sync_threads();
    #[unroll]
    for h in 0..2usize {
        let row = g + 8 * h;
        let mut mm = NEG;
        let mut i = 0usize;
        while i < AW {
            mm = fmax(mm, unsafe { *ml.add((i * 16 + row) * 2) });
            i += 1;
        }
        let mut tot = 0.0f32;
        i = 0;
        while i < AW {
            let (mi, li) = unsafe { (*ml.add((i * 16 + row) * 2), *ml.add((i * 16 + row) * 2 + 1)) };
            tot += li * ex2_approx_f32(mi - mm);
            i += 1;
        }
        let f = div_rn_f32(ex2_approx_f32(m[h] - mm), tot);
        #[unroll]
        for t in 0..16usize {
            #[unroll]
            for e in 0..2usize {
                unsafe { *red.add((wi * 16 + row) * 128 + 16 * (2 * c + e) + t) = o[t][2 * h + e] * f };
            }
        }
    }
    thread::sync_threads();
    // 2048 outputs over 256 threads.
    #[unroll]
    for i in 0..8usize {
        let idx = i * 256 + tid;
        let mut v = 0.0f32;
        let mut k = 0usize;
        while k < AW {
            v += unsafe { *red.add(k * 2048 + idx) };
            k += 1;
        }
        let (r, ch) = (mt * 16 + idx / 128, idx % 128);
        if r / QPK < rows as usize {
            unsafe { *out.add((r / QPK) * 4096 + (kvh * QPK + r % QPK) * 128 + ch) = to_f16(v) };
        }
    }
}

#[inline(always)]
fn fmax_i(a: i32, b: i32) -> i32 {
    if a > b { a } else { b }
}

// ---- candidates and selector --------------------------------------------------

/// Candidates per row.
const TOPK: usize = 16;

/// The warp's 16 largest of `v` (`N` per lane, ids `id`), in order: lane `i <
/// 16` returns the `i`-th. Larger value first, equal values by smaller id.
#[device]
unsafe fn warp_top16<const N: usize>(v: [f32; N], id: [u32; N]) -> (f32, u32) {
    let lane = thread::threadIdx_x() % 32;
    let mut v = v;
    let mut res = (f32::NEG_INFINITY, u32::MAX);
    let mut n = 0u32;
    while n < TOPK as u32 {
        let (mut bv, mut bi) = (f32::NEG_INFINITY, u32::MAX);
        #[unroll]
        for j in 0..N {
            let take = v[j] > bv || (v[j] == bv && id[j] < bi);
            bv = if take { v[j] } else { bv };
            bi = if take { id[j] } else { bi };
        }
        let mut o = 16u32;
        while o > 0 {
            let (ov, oi) = (warp::shuffle_xor_f32_sync(FULL, bv, o), warp::shuffle_xor_sync(FULL, bi, o));
            let take = ov > bv || (ov == bv && oi < bi);
            bv = if take { ov } else { bv };
            bi = if take { oi } else { bi };
            o >>= 1;
        }
        if lane == n {
            res = (bv, bi);
        }
        #[unroll]
        for j in 0..N {
            v[j] = if id[j] == bi { f32::NEG_INFINITY } else { v[j] };
        }
        n += 1;
    }
    res
}

/// Values per warp of the first top-k pass.
const TK_SPAN: usize = 1024;

/// First pass: warp `j` of row `t` writes the top 16 of logits `1024 j ..` to
/// `part[t, j]` (16 f32, then 16 u32). Grid: (ceil(V / 4096), rows), 128
/// threads.
#[kernel]
pub unsafe fn dfl_topk1_k(part: *mut u32, logits: *const f32, vocab: u32, spans: u32) {
    let tid = thread::threadIdx_x() as usize;
    let lane = tid % 32;
    let j = thread::blockIdx_x() as usize * 4 + tid / 32;
    let t = thread::blockIdx_y() as usize;
    unsafe { pdl_wait() };
    unsafe { pdl_launch() };
    if j >= spans as usize {
        return;
    }
    let row = unsafe { logits.add(t * vocab as usize) };
    let mut v = [f32::NEG_INFINITY; 32];
    let mut id = [u32::MAX; 32];
    #[unroll]
    for i in 0..8usize {
        let base = j * TK_SPAN + (i * 32 + lane) * 4;
        if base < vocab as usize {
            let x = unsafe { ldg_v4(row.add(base) as *const u8) };
            #[unroll]
            for e in 0..4usize {
                v[i * 4 + e] = f32::from_bits(x[e]);
                id[i * 4 + e] = (base + e) as u32;
            }
        }
    }
    let (bv, bi) = unsafe { warp_top16::<32>(v, id) };
    if lane < TOPK {
        let p = unsafe { part.add((t * spans as usize + j) * 32 + lane) };
        unsafe {
            *p = bv.to_bits();
            *p.add(16) = bi;
        }
    }
}

/// Second pass: row `t`'s `spans` lists to `unary[t, 16]` / `cand[t, 16]`,
/// best first. Grid: (rows,), 256 threads; `spans * 16 <= 8 * 32 * 13`.
#[kernel]
#[launch_bounds(256, 1)]
pub unsafe fn dfl_topk2_k(unary: *mut f32, cand: *mut u32, part: *const u32, spans: u32) {
    const N: usize = 13;
    static mut S: SharedArray<u32, { 8 * 32 }> = SharedArray::UNINIT;
    let s = unsafe { SharedArray::as_raw_mut_ptr(&raw mut S) };
    let tid = thread::threadIdx_x() as usize;
    let (wid, lane) = (tid / 32, tid % 32);
    let t = thread::blockIdx_x() as usize;
    unsafe { pdl_wait() };
    unsafe { pdl_launch() };
    let p = unsafe { part.add(t * spans as usize * 32) };
    let total = spans as usize * 16;
    let mut v = [f32::NEG_INFINITY; N];
    let mut id = [u32::MAX; N];
    #[unroll]
    for i in 0..N {
        let e = i * 256 + tid;
        if e < total {
            let a = (e / 16) * 32 + e % 16;
            v[i] = unsafe { ldg_f32(p.add(a) as *const f32) };
            id[i] = unsafe { ldg_i32(p.add(a + 16) as *const i32) } as u32;
        }
    }
    let (bv, bi) = unsafe { warp_top16::<N>(v, id) };
    if lane < TOPK {
        unsafe {
            *s.add(wid * 32 + lane) = bv.to_bits();
            *s.add(wid * 32 + 16 + lane) = bi;
        }
    }
    thread::sync_threads();
    if wid > 0 {
        return;
    }
    let mut v = [f32::NEG_INFINITY; 4];
    let mut id = [u32::MAX; 4];
    #[unroll]
    for i in 0..4usize {
        let e = i * 32 + lane;
        v[i] = f32::from_bits(unsafe { *s.add((e / 16) * 32 + e % 16) });
        id[i] = unsafe { *s.add((e / 16) * 32 + 16 + e % 16) };
    }
    let (bv, bi) = unsafe { warp_top16::<4>(v, id) };
    if lane < TOPK {
        unsafe {
            *unary.add(t * TOPK + lane) = bv;
            *cand.add(t * TOPK + lane) = bi;
        }
    }
}

/// The greedy walk of the candidate selector: for `i` in `0..rows`,
/// `score[c] = unary[i, c] + sum_r A[prev]_r g[i]_r B[cand[i, c]]_r`, `prev` =
/// the anchor, then the token chosen before; the first largest `c` wins (the
/// candidates are ordered by unary logit). Writes `ids[i + 1]`, and to
/// `conf[i]` the softmax probability of the choice among the 16 candidates.
/// `A`, `B` f16 `[V, 256]`. One CTA, 512 threads: warp `c` scores candidate
/// `c`, lane `l` channels `8 l ..`.
#[kernel]
#[launch_bounds(512, 1)]
pub unsafe fn dfl_select_k(
    ids: *mut u32,
    conf: *mut f32,
    unary: *const f32,
    cand: *const u32,
    g: *const f32,
    a: *const u8,
    b: *const u8,
    step: *const i32,
    rows: u32,
    alt_ids: *mut u32,
    alt_p: *mut f32,
) {
    static mut SC: SharedArray<f32, TOPK> = SharedArray::UNINIT;
    let sc = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SC) };
    let tid = thread::threadIdx_x() as usize;
    let (c, lane) = (tid / 32, tid % 32);
    unsafe { pdl_wait() };
    unsafe { pdl_launch() };
    let mut prev = unsafe { ldg_i32(step.add(SW_ANCHOR)) } as usize;
    let mut i = 0usize;
    while i < rows as usize {
        let id = unsafe { ldg_i32(cand.add(i * TOPK + c) as *const i32) } as usize;
        let av = unsafe { ldg_nc_v4(a.add(prev * 512 + lane * 16)) };
        let bv = unsafe { ldg_nc_v4(b.add(id * 512 + lane * 16)) };
        let gv = unsafe { ld8(g.add(i * 256 + lane * 8)) };
        let mut d = 0.0f32;
        #[unroll]
        for j in 0..4usize {
            d = (cvt_f32_f16x2_lo(av[j]) * gv[2 * j]).mul_add(cvt_f32_f16x2_lo(bv[j]), d);
            d = (cvt_f32_f16x2_hi(av[j]) * gv[2 * j + 1]).mul_add(cvt_f32_f16x2_hi(bv[j]), d);
        }
        let d = group_sum::<32>(d);
        if lane == 0 {
            unsafe { *sc.add(c) = d + ldg_f32(unary.add(i * TOPK + c)) };
        }
        thread::sync_threads();
        let mut best = 0usize;
        let mut bs = unsafe { *sc };
        #[unroll]
        for k in 1..TOPK {
            let v = unsafe { *sc.add(k) };
            best = if v > bs { k } else { best };
            bs = if v > bs { v } else { bs };
        }
        prev = unsafe { ldg_i32(cand.add(i * TOPK + best) as *const i32) } as usize;
        if tid == 0 {
            let mut z = 0.0f32;
            #[unroll]
            for k in 0..TOPK {
                z += ex2_approx_f32((unsafe { *sc.add(k) } - bs) * LOG2E);
            }
            unsafe {
                *ids.add(i + 1) = prev as u32;
                *conf.add(i) = div_rn_f32(1.0, z);
            }
            // The next best choices, in the walk's order (alternative drafts). Loops, not unrolled: one thread, and
            // cuda-oxide's passes take superlinear time in unrolled branches.
            let mut taken = 1u32 << best;
            let mut r = 0usize;
            while r < ALTS {
                let mut at = 0usize;
                let mut v = NEG;
                let mut k = 0usize;
                while k < TOPK {
                    let x = unsafe { *sc.add(k) };
                    if (taken >> k) & 1 == 0 && x > v {
                        (at, v) = (k, x);
                    }
                    k += 1;
                }
                taken |= 1 << at;
                unsafe {
                    *alt_ids.add(i * ALTS + r) = ldg_i32(cand.add(i * TOPK + at) as *const i32) as u32;
                    *alt_p.add(i * ALTS + r) = div_rn_f32(ex2_approx_f32((v - bs) * LOG2E), z);
                }
                r += 1;
            }
        }
        thread::sync_threads();
        i += 1;
    }
}

/// BF16 to f16 in place (round to nearest; BF16 has fewer significant bits,
/// so only values below 2^-14 can change). Grid: (ceil(n / 2048),), 256
/// threads of 8 values.
#[kernel]
pub unsafe fn dfl_bf16_to_f16_k(p: *mut u16, n: u32) {
    let i = (thread::blockIdx_x() * 256 + thread::threadIdx_x()) as usize * 8;
    #[unroll]
    for j in 0..8usize {
        if i + j < n as usize {
            let q = unsafe { p.add(i + j) };
            unsafe { *q = to_f16(f32::from_bits((*q as u32) << 16)) };
        }
    }
}
