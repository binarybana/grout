//! The far part of global-layer prefill attention read straight from the
//! int8 KV cache, on int8 tensor cores (`attn_far_i8`): the
//! work of `kv_dequant_kv` + the tile `attention_prefill_far_split` for the
//! far key tiles (every row of the query block sees them, no mask, no
//! relative bias), with the same partial-state layout, so the tile
//! `attention_far_merge` folds the splits as before.
//!
//! Numerics: Q is quantized per (token, head, 64-channel group) to int8
//! (scale amax / 127, round to nearest), so Q K^T runs as exact int8 x int8
//! -> int32 MMAs (`mma.sync.m16n8k32.s8`, 4x the f16 -> f32 rate on an RTX
//! 5090), one int32 accumulator per scale group, the Q and K group scales
//! applied to the int32 dot products in f32. V is dequantized to f16 in
//! shared memory exactly as `kv_dequant` does (`round_f16(code * scale)`)
//! and P V runs on f16 MMAs: f32 accumulate (the same products as the tile
//! kernel), or (`hacc`) f16 accumulate within each 64-key tile, added to
//! the f32 state per tile (2x the f32-accumulate rate, but only ~1% faster
//! end to end once the pipeline below removed the CTA barrier). The softmax
//! runs in base 2 (`m` stored in natural-log units).
//!
//! CTA = (query block `qb` of 64 tokens, KV head, split `z`), 12 warps: warp
//! `w` owns head `kvh * 3 + w / 4`, tokens `qb * 64 + 16 (w % 4) ..+16`, so
//! the three heads of a GQA group share each K / V tile. Key tiles of 64
//! in three shared-memory stages (padded rows, see `K_ROW`): K int8 codes
//! (+ scales) by `cp.async`, V codes read two tiles ahead into registers and
//! stored dequantized one tile ahead; per stage a "full" and an "empty"
//! mbarrier instead of a CTA barrier per tile, so the 12 warps drift apart
//! and one warp's softmax overlaps another's MMAs (a `bar.sync` per tile
//! kept them in lockstep: 1.32x slower with f32 accumulation).
//!
//! Lane `(g = lane / 4, c = lane % 4)`: rows `g`, `g + 8` of its warp. QK^T
//! takes the k index of each MMA permuted so a lane reads 16 contiguous
//! bytes of key `g` (channels `64 grp + 16 c ..+16`): k-step `j` of group
//! `grp` uses bytes `8 j ..+4` (b0) and `8 j + 4 ..+4` (b1) of those, Q's A
//! fragments the same map. P V: standard (`ldmatrix.trans` of the f16 V
//! tile; output channel of n8 tile `t`, column `n` is `8 t + n`).

use crate::gemv::{ldg_i32, pdl_launch, pdl_wait};
use cuda_device::convert::{cvt_f16x2_f32, cvt_f32x2_f16x2};
use cuda_device::float::ex2_approx_f32;
use cuda_device::shared::cvta_generic_to_shared_u32;
use cuda_device::{DynamicSharedArray, device, kernel, launch_bounds, ptx_asm, thread, warp};

const LOG2E: f32 = 1.442_695_f32;
const LN2: f32 = 0.693_147_2_f32;
const NEG: f32 = -1.0e30_f32;
/// Tokens per CTA (x the 3 heads of a KV head = 16-row warps).
pub const TOK: usize = 64;
/// Warps per head.
const WPH: usize = TOK / 16;
const WARPS: usize = 3 * WPH;
const NTHREADS: usize = WARPS * 32;
/// Keys per shared-memory tile; `SUB` tiles per 64-key cache tile.
pub const BN: usize = 64;
const SUB: usize = 64 / BN;
/// n8 key tiles and k16 key steps per tile.
const NT8: usize = BN / 8;
const KK16: usize = BN / 16;
/// 8-code V chunks per thread per tile.
const NV: usize = (BN * 16 + NTHREADS - 1) / NTHREADS;
/// Shared memory per stage: a K code tile, its scales, a dequantized f16 V
/// tile. Rows are padded instead of swizzled (K: 192-byte rows, so the
/// 16-byte reads of keys `g` and `g + 1` hit disjoint banks; V: 272-byte
/// rows for conflict-free `ldmatrix`), which keeps every per-lane offset a
/// compile-time immediate on one base register per buffer.
const K_ROW: usize = 192;
const V_ROW: usize = 272;
const K_BYTES: usize = BN * K_ROW;
const KS_BYTES: usize = BN * 4;
const V_BYTES: usize = BN * V_ROW;
const STAGES: usize = 3;
const KS0: usize = STAGES * K_BYTES;
const V0: usize = KS0 + STAGES * KS_BYTES;
/// Per stage a "full" and an "empty" mbarrier (8 bytes each).
const BAR0: usize = V0 + STAGES * V_BYTES;
/// Dynamic shared memory per CTA (bytes); the host sets the function's limit.
pub const FAR_SMEM: usize = BAR0 + 16 * STAGES;

#[inline(always)]
unsafe fn lds_v4(addr: u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        ptx_asm!(
            "ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];",
            out("=r") a,
            out("=r") b,
            out("=r") c,
            out("=r") d,
            in("r") addr,
        );
    }
    [a, b, c, d]
}

#[inline(always)]
unsafe fn lds_v2(addr: u32) -> [u32; 2] {
    let (a, b): (u32, u32);
    unsafe {
        ptx_asm!("ld.shared.v2.u32 {%0, %1}, [%2];", out("=r") a, out("=r") b, in("r") addr);
    }
    [a, b]
}

#[inline(always)]
unsafe fn sts_v4(addr: u32, v: [u32; 4]) {
    unsafe {
        ptx_asm!(
            "st.shared.v4.u32 [%0], {%1, %2, %3, %4};",
            in("r") addr,
            in("r") v[0],
            in("r") v[1],
            in("r") v[2],
            in("r") v[3],
            clobber("memory"),
        );
    }
}

#[inline(always)]
unsafe fn cp_async16(saddr: u32, g: *const u8) {
    unsafe {
        ptx_asm!("cp.async.cg.shared.global [%0], [%1], 16;", in("r") saddr, in("l") g as u64, clobber("memory"));
    }
}

#[inline(always)]
unsafe fn ldsm_x4_t(addr: u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        ptx_asm!(
            "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];",
            out("=r") a,
            out("=r") b,
            out("=r") c,
            out("=r") d,
            in("r") addr,
        );
    }
    [a, b, c, d]
}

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

#[inline(always)]
unsafe fn ldg_u16(p: *const u8) -> u32 {
    let v: u16;
    unsafe {
        ptx_asm!("ld.global.nc.u16 %0, [%1];", out("=h") v, in("l") p as u64);
    }
    v as u32
}

#[inline(always)]
unsafe fn ldg_v4_f16(p: *const u8) -> [u32; 4] {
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
unsafe fn stg_v2(p: *mut f32, a: f32, b: f32) {
    unsafe {
        ptx_asm!("st.global.v2.f32 [%0], {%1, %2};", in("l") p as u64, in("f") a, in("f") b, clobber("memory"));
    }
}

/// `mma.sync.m16n8k16` with f16 inputs and an f16 accumulator.
#[inline(always)]
unsafe fn mma_f16acc(c: [u32; 2], a: [u32; 4], b: [u32; 2]) -> [u32; 2] {
    let (d0, d1): (u32, u32);
    unsafe {
        ptx_asm!(
            "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};",
            out("=r") d0,
            out("=r") d1,
            in("r") a[0],
            in("r") a[1],
            in("r") a[2],
            in("r") a[3],
            in("r") b[0],
            in("r") b[1],
            in("r") c[0],
            in("r") c[1],
        );
    }
    [d0, d1]
}

/// Round to nearest (ties to even) as an int.
#[inline(always)]
fn rni(x: f32) -> i32 {
    let r: i32;
    unsafe {
        ptx_asm!("cvt.rni.s32.f32 %0, %1;", out("=r") r, in("f") x);
    }
    r
}

/// f32 bits of 1.5 * 2^23: `MAGIC + d` (as int) is the f32 `1.5 * 2^23 + d`
/// for |d| < 2^22.
const MAGIC: u32 = 0x4B40_0000;

/// The int32 dot product `d` from an accumulator started at `MAGIC`.
#[inline(always)]
fn unmagic(x: i32) -> f32 {
    f32::from_bits(x as u32) - 12_582_912.0
}

/// `max.f32` (one FMNMX; a compare + select would be two instructions).
#[inline(always)]
fn fmax(a: f32, b: f32) -> f32 {
    let r: f32;
    unsafe {
        ptx_asm!("max.f32 %0, %1, %2;", out("=f") r, in("f") a, in("f") b, options(register_only));
    }
    r
}

#[inline(always)]
fn fabs(a: f32) -> f32 {
    let r: f32;
    unsafe {
        ptx_asm!("abs.f32 %0, %1;", out("=f") r, in("f") a, options(register_only));
    }
    r
}

/// Issues the `cp.async` copies of key tile `jt`'s codes and scales into
/// stage `b`; the stage's `bar` gets this thread's arrival when they land.
#[inline(always)]
unsafe fn load_k(sb: u32, b: usize, k8h: *const u8, ksh: *const u8, jt: usize, tid: usize, bar: u32) {
    let kb = sb + (b * K_BYTES) as u32;
    let src = unsafe { k8h.add(jt * BN * 128) };
    let mut i = tid;
    while i < BN * 8 {
        let r = i / 8;
        let ch = i % 8;
        let dst = kb + (r * K_ROW + ch * 16) as u32;
        unsafe { cp_async16(dst, src.add(i * 16)) };
        i += NTHREADS;
    }
    if tid < KS_BYTES / 16 && KS_BYTES / 16 <= NTHREADS {
        let dst = sb + (KS0 + b * KS_BYTES + tid * 16) as u32;
        unsafe { cp_async16(dst, ksh.add(jt * BN * 4 + tid * 16)) };
    }
    unsafe { cp_mbar_arrive(bar) };
}

#[inline(always)]
unsafe fn mbar_init(addr: u32, count: u32) {
    unsafe {
        ptx_asm!("mbarrier.init.shared::cta.b64 [%0], %1;", in("r") addr, in("r") count, clobber("memory"));
    }
}

#[inline(always)]
unsafe fn mbar_arrive(addr: u32) {
    unsafe {
        ptx_asm!("mbarrier.arrive.shared::cta.b64 _, [%0];", in("r") addr, clobber("memory"));
    }
}

/// Arrive on `addr` once this thread's earlier `cp.async` copies land.
#[inline(always)]
unsafe fn cp_mbar_arrive(addr: u32) {
    unsafe {
        ptx_asm!("cp.async.mbarrier.arrive.shared::cta.b64 [%0];", in("r") addr, clobber("memory"));
    }
}

#[inline(always)]
unsafe fn mbar_wait(addr: u32, parity: u32) {
    loop {
        let r: u32;
        unsafe {
            ptx_asm!(
                "{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }",
                out("=r") r,
                in("r") addr,
                in("r") parity,
                clobber("memory"),
            );
        }
        if r != 0 {
            break;
        }
    }
}

/// One thread's share of a V tile: up to three 8-code chunks (`i = tid +
/// 384 n`: key `i / 16`, channels `8 (i % 16) ..+8`) and their scales.
#[derive(Clone, Copy)]
struct VRegs {
    c: [[u32; 2]; NV],
    s: [u32; NV],
}

#[inline(always)]
unsafe fn load_v(v8h: *const u8, vsh: *const u8, jt: usize, tid: usize) -> VRegs {
    let mut v = VRegs { c: [[0; 2]; NV], s: [0; NV] };
    for n in 0..NV {
        let i = tid + n * NTHREADS;
        if i < BN * 16 {
            let r = jt * BN + i / 16;
            let j = i % 16;
            v.c[n] = unsafe { ldg_nc_v2(v8h.add(r * 128 + 8 * j)) };
            v.s[n] = unsafe { ldg_u16(vsh.add(r * 4 + 2 * (j / 8))) };
        }
    }
    v
}

#[inline(always)]
fn prmt(a: u32, b: u32, sel: u32) -> u32 {
    let r: u32;
    unsafe {
        ptx_asm!("prmt.b32 %0, %1, %2, %3;", out("=r") r, in("r") a, in("r") b, in("r") sel, options(register_only));
    }
    r
}

/// Four int8 codes (one word) times the f16x2 scale pair `s2` as two f16x2:
/// the codes become exact f16 (`0x64XX` is `1024 + XX`, minus 1152 after
/// flipping the sign bit), then one f16 multiply rounds `code * scale` once,
/// exactly as `kv_dequant` (`round_f16(code * scale)`).
#[inline(always)]
fn deq4(w: u32, s2: u32) -> [u32; 2] {
    let wx = w ^ 0x8080_8080;
    let lo = prmt(wx, 0x6464_6464, 0x5140);
    let hi = prmt(wx, 0x6464_6464, 0x7362);
    let (a, b): (u32, u32);
    unsafe {
        ptx_asm!(
            "{ .reg .b32 t0, t1; sub.rn.f16x2 t0, %2, %4; sub.rn.f16x2 t1, %3, %4; mul.rn.f16x2 %0, t0, %5; mul.rn.f16x2 %1, t1, %5; }",
            out("=r") a,
            out("=r") b,
            in("r") lo,
            in("r") hi,
            in("r") 0x6480_6480u32,
            in("r") s2,
            options(register_only),
        );
    }
    [a, b]
}

#[inline(always)]
unsafe fn store_v(sb: u32, b: usize, v: &VRegs, tid: usize) {
    let vb = sb + (V0 + b * V_BYTES) as u32;
    for n in 0..NV {
        let i = tid + n * NTHREADS;
        if i < BN * 16 {
            let r = i / 16;
            let j = i % 16;
            let s2 = v.s[n] | (v.s[n] << 16);
            let lo = deq4(v.c[n][0], s2);
            let hi = deq4(v.c[n][1], s2);
            unsafe { sts_v4(vb + (r * V_ROW + j * 16) as u32, [lo[0], lo[1], hi[0], hi[1]]) };
        }
    }
}

/// Quantizes this lane's 16 Q values of a (row, group) slice to int8 words
/// (the four lanes of a quad share the group's scale); returns the words and
/// `amax / 127`.
#[inline(always)]
unsafe fn quant_q(q: *const u8, ok: bool) -> ([u32; 4], f32) {
    let mut x = [0.0f32; 16];
    if ok {
        let a = unsafe { ldg_v4_f16(q) };
        let b = unsafe { ldg_v4_f16(q.add(16)) };
        let w = [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]];
            for i in 0..8usize {
            let (lo, hi) = cvt_f32x2_f16x2(w[i]);
            x[2 * i] = lo;
            x[2 * i + 1] = hi;
        }
    }
    let mut amax = 0.0f32;
    for i in 0..16usize {
        amax = fmax(amax, fabs(x[i]));
    }
    amax = fmax(amax, warp::shuffle_xor_f32(amax, 1));
    amax = fmax(amax, warp::shuffle_xor_f32(amax, 2));
    let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    let mut out = [0u32; 4];
    for i in 0..4usize {
        let b0 = (rni(x[4 * i] * inv) as u32) & 0xff;
        let b1 = (rni(x[4 * i + 1] * inv) as u32) & 0xff;
        let b2 = (rni(x[4 * i + 2] * inv) as u32) & 0xff;
        let b3 = (rni(x[4 * i + 3] * inv) as u32) & 0xff;
        out[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    (out, amax * (1.0 / 127.0))
}

/// Far key tiles `[z * split_tiles, min(.. + split_tiles, far_end(qb)))` of
/// query block `qb` (64 tokens from `pos[0] + 64 qb`) for the three heads of
/// KV head `blockIdx.y`, from the int8 cache (`[kv_heads, rows_cap, 128]`
/// codes, `[.., 2]` f16 scales); writes the partial state at row block
/// `(slot0 + z) * nqb + qb` of `part_*` (`[rows, num_heads(, 128)]`), as
/// `attention_prefill_far_split`. `hacc != 0`: P V accumulated in f16 within
/// each 64-key tile, else f32.
/// Grid: (nqb, kv_heads, splits), 384 threads, `FAR_SMEM` dynamic shared.
#[kernel]
#[launch_bounds(384, 1)]
pub unsafe fn attn_far_i8(
    part_acc: *mut f32,
    part_m: *mut f32,
    part_l: *mut f32,
    q: *const u16,
    k8: *const u8,
    ks: *const u8,
    v8: *const u8,
    vs: *const u8,
    rows_cap: u32,
    pos: *const i32,
    t_len: u32,
    num_heads: u32,
    rel_extent: u32,
    scale: f32,
    split_tiles: u32,
    slot0: u32,
    nqb: u32,
    hacc: u32,
) {
    let tid = thread::threadIdx_x() as usize;
    let wi = tid / 32;
    let lane = tid % 32;
    let g = lane / 4;
    let c = lane % 4;
    let qb = thread::blockIdx_x() as usize;
    let kvh = thread::blockIdx_y() as usize;
    let z = thread::blockIdx_z() as usize;
    let nh = num_heads as usize;
    let head = kvh * 3 + wi / WPH;
    let tok0 = qb * TOK + 16 * (wi % WPH);

    let sb = unsafe { cvta_generic_to_shared_u32(DynamicSharedArray::<u8, 128>::get_raw()) };

    unsafe { pdl_wait() };
    let pos0 = unsafe { ldg_i32(pos) };
    let fe = pos0 + (qb * TOK / 64 * 64) as i32 - rel_extent as i32 + 1;
    let far_end = if fe > 0 { (fe / 64) as usize * SUB } else { 0 };
    let lo = z * split_tiles as usize * SUB;
    let hi0 = lo + split_tiles as usize * SUB;
    let hi = if hi0 < far_end { hi0 } else { far_end };
    let n = if hi > lo { hi - lo } else { 0 };

    let head_base = kvh * rows_cap as usize;
    let k8h = unsafe { k8.add(head_base * 128) };
    let v8h = unsafe { v8.add(head_base * 128) };
    let ksh = unsafe { ks.add(head_base * 4) };
    let vsh = unsafe { vs.add(head_base * 4) };

    // Stage `s` has a "full" barrier (all threads stored their V
    // share and their K copies landed) and an "empty" one (all warps are
    // done reading it). Tile `i` lives in stage `i % 3`; at iteration `i`
    // each thread fills stage `(i + 1) % 3` (after the warps released tile
    // `i - 2` there) from V registers loaded one iteration earlier, so warps
    // may drift by about a tile instead of meeting at a CTA barrier.
    let full = |st: usize| sb + (BAR0 + 16 * st) as u32;
    let empty = |st: usize| sb + (BAR0 + 16 * st + 8) as u32;
    if tid == 0 {
        for st in 0..STAGES {
            unsafe {
                mbar_init(full(st), NTHREADS as u32);
                mbar_init(empty(st), WARPS as u32);
            }
        }
    }
    thread::sync_threads();
    let mut vnext = VRegs { c: [[0; 2]; NV], s: [0; NV] };
    if n > 0 {
        unsafe { load_k(sb, 0, k8h, ksh, lo, tid, full(0)) };
        let v = unsafe { load_v(v8h, vsh, lo, tid) };
        unsafe { store_v(sb, 0, &v, tid) };
        unsafe { mbar_arrive(full(0)) };
        if n > 1 {
            vnext = unsafe { load_v(v8h, vsh, lo + 1, tid) };
        }
    }

    // Q: int8 words per (row half h, group) and the score multipliers.
    // (One scale per row instead of per group, which makes the scores two
    // FFMAs per element, measured only 1-2% faster with ~3% more error.)
    let mut qw = [[[0u32; 4]; 2]; 2];
    let mut qa = [[0.0f32; 2]; 2];
    let sl = scale * LOG2E;
    #[unroll]
    for h in 0..2usize {
        let tok = tok0 + g + 8 * h;
        let ok = tok < t_len as usize;
        let qp0 = unsafe { (q as *const u8).add(((tok * nh + head) * 128 + 16 * c) * 2) };
        #[unroll]
        for grp in 0..2usize {
            let (w, s) = unsafe { quant_q(qp0.add(128 * grp), ok) };
            qw[h][grp] = w;
            qa[h][grp] = s * sl;
        }
    }
    // A fragments: [grp][k-step j].
    let mut qf = [[[0u32; 4]; 2]; 2];
    #[unroll]
    for grp in 0..2usize {
        #[unroll]
        for j in 0..2usize {
            qf[grp][j] = [qw[0][grp][2 * j], qw[1][grp][2 * j], qw[0][grp][2 * j + 1], qw[1][grp][2 * j + 1]];
        }
    }

    let mut m = [NEG; 2];
    let mut l = [0.0f32; 2];
    let mut o = [[0.0f32; 4]; 16];
    let mut i = 0usize;
    while i < n {
        let b = i % STAGES;
        let jt = lo + i;
        if i + 1 < n {
            // Fill stage `(i + 1) % 3` once every warp released tile `i - 2`.
            let s1 = (i + 1) % STAGES;
            if i >= 2 {
                unsafe { mbar_wait(empty(s1), (((i - 2) / STAGES) & 1) as u32) };
            }
            unsafe { load_k(sb, s1, k8h, ksh, jt + 1, tid, full(s1)) };
            unsafe { store_v(sb, s1, &vnext, tid) };
            unsafe { mbar_arrive(full(s1)) };
            if i + 2 < n {
                vnext = unsafe { load_v(v8h, vsh, jt + 2, tid) };
            }
        }
        unsafe { mbar_wait(full(b), ((i / STAGES) & 1) as u32) };

        // S = Q K^T (log2 units).
        let kb = sb + (b * K_BYTES) as u32;
        let ksb = sb + (KS0 + b * KS_BYTES) as u32;
        let mut s = [[0.0f32; 4]; NT8];
        #[unroll]
        for nt in 0..NT8 {
            let key = nt * 8 + g;
            // Accumulators start at the bits of 1.5 * 2^23, so each int32
            // dot product d (|d| < 2^22) comes out as the f32 bits of
            // 1.5 * 2^23 + d (no I2F).
            let mut acc = [[MAGIC as i32; 4]; 2];
            #[unroll]
            for grp in 0..2usize {
                let u = unsafe { lds_v4(kb + (key * K_ROW + 64 * grp + 16 * c) as u32) };
                acc[grp] = unsafe { cuda_device::wmma::mma_m16n8k32_s32_s8(acc[grp], qf[grp][0], [u[0], u[1]]) };
                acc[grp] = unsafe { cuda_device::wmma::mma_m16n8k32_s32_s8(acc[grp], qf[grp][1], [u[2], u[3]]) };
            }
            let kw = unsafe { lds_v2(ksb + ((nt * 8 + 2 * c) * 4) as u32) };
            let (k00, k01) = cvt_f32x2_f16x2(kw[0]);
            let (k10, k11) = cvt_f32x2_f16x2(kw[1]);
            #[unroll]
            for e in 0..4usize {
                let h = e / 2;
                let (kg0, kg1) = if e & 1 == 0 { (k00, k01) } else { (k10, k11) };
                s[nt][e] = (qa[h][0] * kg0) * unmagic(acc[0][e]) + (qa[h][1] * kg1) * unmagic(acc[1][e]);
            }
        }

        // Online softmax, rows g (h = 0) and g + 8 (h = 1). The state is
        // rescaled only when some row of the warp has a new maximum (at
        // depth most tiles do not raise it); alpha = 1 exactly otherwise.
        let mut alpha = [1.0f32; 2];
        let mut mxs = [NEG; 2];
        #[unroll]
        for h in 0..2usize {
            let mut mx = NEG;
            #[unroll]
            for nt in 0..NT8 {
                mx = fmax(mx, fmax(s[nt][2 * h], s[nt][2 * h + 1]));
            }
            mx = fmax(mx, warp::shuffle_xor_f32(mx, 1));
            mx = fmax(mx, warp::shuffle_xor_f32(mx, 2));
            mxs[h] = mx;
        }
        let grow = warp::any(mxs[0] > m[0] || mxs[1] > m[1]);
        if grow {
            #[unroll]
            for h in 0..2usize {
                let mn = fmax(m[h], mxs[h]);
                alpha[h] = ex2_approx_f32(m[h] - mn);
                m[h] = mn;
            }
        }
        let mut psum = [0.0f32; 2];
        #[unroll]
        for nt in 0..NT8 {
            #[unroll]
            for e in 0..4usize {
                let p = ex2_approx_f32(s[nt][e] - m[e / 2]);
                s[nt][e] = p;
                psum[e / 2] += p;
            }
        }
        #[unroll]
        for h in 0..2usize {
            l[h] = if grow { l[h] * alpha[h] + psum[h] } else { l[h] + psum[h] };
        }
        // P as A fragments per 16-key step.
        let mut pa = [[0u32; 4]; KK16];
        #[unroll]
        for kk in 0..KK16 {
            pa[kk] = [
                cvt_f16x2_f32(s[2 * kk][0], s[2 * kk][1]),
                cvt_f16x2_f32(s[2 * kk][2], s[2 * kk][3]),
                cvt_f16x2_f32(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                cvt_f16x2_f32(s[2 * kk + 1][2], s[2 * kk + 1][3]),
            ];
        }

        // O = O * alpha + P V.
        let vb = sb + (V0 + b * V_BYTES) as u32;
        let mi = lane / 8;
        let rr = lane % 8;
        if hacc != 0 {
            let mut oh = [[0u32; 2]; 16];
            #[unroll]
            for kk in 0..KK16 {
                let key = 16 * kk + (mi % 2) * 8 + rr;
                #[unroll]
                for np in 0..8usize {
                    let chunk = 2 * np + mi / 2;
                    let bf = unsafe { ldsm_x4_t(vb + (key * V_ROW + chunk * 16) as u32) };
                    oh[2 * np] = unsafe { mma_f16acc(oh[2 * np], pa[kk], [bf[0], bf[1]]) };
                    oh[2 * np + 1] = unsafe { mma_f16acc(oh[2 * np + 1], pa[kk], [bf[2], bf[3]]) };
                }
            }
            if grow {
                #[unroll]
                for t in 0..16usize {
                    o[t][0] *= alpha[0];
                    o[t][1] *= alpha[0];
                    o[t][2] *= alpha[1];
                    o[t][3] *= alpha[1];
                }
            }
            #[unroll]
            for t in 0..16usize {
                let (x0, x1) = cvt_f32x2_f16x2(oh[t][0]);
                let (x2, x3) = cvt_f32x2_f16x2(oh[t][1]);
                o[t][0] += x0;
                o[t][1] += x1;
                o[t][2] += x2;
                o[t][3] += x3;
            }
        } else {
            if grow {
                #[unroll]
                for t in 0..16usize {
                    o[t][0] *= alpha[0];
                    o[t][1] *= alpha[0];
                    o[t][2] *= alpha[1];
                    o[t][3] *= alpha[1];
                }
            }
            #[unroll]
            for kk in 0..KK16 {
                let key = 16 * kk + (mi % 2) * 8 + rr;
                #[unroll]
                for np in 0..8usize {
                    let chunk = 2 * np + mi / 2;
                    let bf = unsafe { ldsm_x4_t(vb + (key * V_ROW + chunk * 16) as u32) };
                    o[2 * np] = unsafe { cuda_device::wmma::mma_m16n8k16_f32_f16(o[2 * np], pa[kk], [bf[0], bf[1]]) };
                    o[2 * np + 1] =
                        unsafe { cuda_device::wmma::mma_m16n8k16_f32_f16(o[2 * np + 1], pa[kk], [bf[2], bf[3]]) };
                }
            }
        }

        // Release stage `b`.
        warp::sync_mask(0xffff_ffff);
        if lane == 0 {
            unsafe { mbar_arrive(empty(b)) };
        }
        i += 1;
    }
    unsafe { pdl_launch() };

    // Partials: row ((slot0 + z) * nqb + qb) * 64 + token-in-block, head.
    #[unroll]
    for h in 0..2usize {
        l[h] += warp::shuffle_xor_f32(l[h], 1);
        l[h] += warp::shuffle_xor_f32(l[h], 2);
    }
    let rb = (slot0 as usize + z) * nqb as usize * 64 + qb * TOK + 16 * (wi % WPH);
    #[unroll]
    for h in 0..2usize {
        let row = rb + g + 8 * h;
        let ri = row * nh + head;
        if c == 0 {
            unsafe {
                *part_m.add(ri) = m[h] * LN2;
                *part_l.add(ri) = l[h];
            }
        }
        let pa = unsafe { part_acc.add(ri * 128 + 2 * c) };
        #[unroll]
        for t in 0..16usize {
            unsafe { stg_v2(pa.add(8 * t), o[t][2 * h], o[t][2 * h + 1]) };
        }
    }
}
