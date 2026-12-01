//! DSpark draft-head kernels (`GROUT_INKLING_SIMT_DRAFT`): the per-step
//! Markov logits pass with its argmax and confidence in one launch, and
//! whole-row RMS norms for the draft block's 8 rows (the tile kernels loop
//! over 256-channel chunks in one CTA per row: ~9 us a launch).
//!
//! Draft numerics only change drafts (acceptance), never outputs: every
//! draft token is verified by the target.

use crate::gemv::{group_sum, pdl_launch, pdl_wait};
use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::convert::cvt_f16x2_f32;
use cuda_device::convert::cvt_f32_f16x2_lo;
use cuda_device::fence::threadfence;
use cuda_device::float::{div_rn_f32, ex2_approx_f32, lg2_approx_f32, sqrt_rn_f32};
use cuda_device::{SharedArray, kernel, launch_bounds, ptx_asm, thread, warp};

const FULL: u32 = 0xffff_ffff;
const LOG2E: f32 = 1.442_695_040_888_963_4;
const NEG: f32 = -3.0e38;

#[inline(always)]
fn exp_f32(x: f32) -> f32 {
    ex2_approx_f32(x * LOG2E)
}

#[inline(always)]
fn tanh_f32(x: f32) -> f32 {
    crate::gemv::tanh_f32(x)
}

/// `lowbias32` (the tile `hash_i32`, on u32 bits: its shifts are logical).
#[inline(always)]
fn hash_u32(x: u32) -> u32 {
    let x = x ^ (x >> 16);
    let x = x.wrapping_mul(0x7feb_352d);
    let x = x ^ (x >> 15);
    let x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

/// The Gumbel noise `dspark_kernels::gumbel_score` adds for vocab row
/// `idx` at position `p` (`lg2.approx`-based logs: the same `u`, a few ulps
/// off the tile `log`).
#[inline(always)]
fn gumbel_noise(hs: u32, idx: u32) -> f32 {
    let h = hash_u32(hs ^ idx);
    let h23 = (h >> 9) & 0x7f_ffff;
    let u = (h23 as f32 + 0.5) * 1.192_092_9e-7;
    let ln2 = core::f32::consts::LN_2;
    let e = -(lg2_approx_f32(u) * ln2);
    let e = if e > 1.490_116_1e-8 { e } else { 1.490_116_1e-8 };
    -(lg2_approx_f32(e) * ln2)
}

/// Running argmax + confidence statistics over a set of vocab rows: the
/// best score and its (smallest) index, the best of the others, and the
/// online softmax (max, sum of exp) of the tempered capped logits with the
/// value at the best row.
#[derive(Clone, Copy)]
struct Stats {
    mx: f32,
    ix: u32,
    sec: f32,
    zm: f32,
    zs: f32,
    zsel: f32,
}

impl Stats {
    #[inline(always)]
    fn empty() -> Stats {
        Stats { mx: NEG, ix: u32::MAX, sec: NEG, zm: NEG, zs: 0.0, zsel: NEG }
    }

    /// Merge (associative; ties go to the smaller index).
    #[inline(always)]
    fn merge(self, b: Stats) -> Stats {
        let a_wins = self.mx > b.mx || (self.mx == b.mx && self.ix < b.ix);
        let (w, l) = if a_wins { (self, b) } else { (b, self) };
        let sec = if w.sec > l.mx { w.sec } else { l.mx };
        let zm = if self.zm > b.zm { self.zm } else { b.zm };
        let zs = self.zs * exp_f32(self.zm - zm) + b.zs * exp_f32(b.zm - zm);
        Stats { mx: w.mx, ix: w.ix, sec, zm, zs, zsel: w.zsel }
    }

    #[inline(always)]
    fn shfl_xor(self, o: u32) -> Stats {
        Stats {
            mx: warp::shuffle_xor_f32_sync(FULL, self.mx, o),
            ix: warp::shuffle_xor_sync(FULL, self.ix, o),
            sec: warp::shuffle_xor_f32_sync(FULL, self.sec, o),
            zm: warp::shuffle_xor_f32_sync(FULL, self.zm, o),
            zs: warp::shuffle_xor_f32_sync(FULL, self.zs, o),
            zsel: warp::shuffle_xor_f32_sync(FULL, self.zsel, o),
        }
    }

    #[inline(always)]
    fn warp_merge(self) -> Stats {
        let mut s = self;
        s = s.merge(s.shfl_xor(16));
        s = s.merge(s.shfl_xor(8));
        s = s.merge(s.shfl_xor(4));
        s = s.merge(s.shfl_xor(2));
        s.merge(s.shfl_xor(1))
    }

    #[inline(always)]
    unsafe fn store(self, p: *mut f32) {
        unsafe {
            *p = self.mx;
            *p.add(1) = f32::from_bits(self.ix);
            *p.add(2) = self.sec;
            *p.add(3) = self.zm;
            *p.add(4) = self.zs;
            *p.add(5) = self.zsel;
        }
    }

    #[inline(always)]
    unsafe fn load_volatile(p: *const f32) -> Stats {
        unsafe {
            Stats {
                mx: core::ptr::read_volatile(p),
                ix: core::ptr::read_volatile(p.add(1)).to_bits(),
                sec: core::ptr::read_volatile(p.add(2)),
                zm: core::ptr::read_volatile(p.add(3)),
                zs: core::ptr::read_volatile(p.add(4)),
                zsel: core::ptr::read_volatile(p.add(5)),
            }
        }
    }
}

#[inline(always)]
unsafe fn ldg_nc_v4(p: *const u8) -> [u32; 4] {
    unsafe { crate::gemv::ldg_nc_v4(p) }
}

/// An L2 `evict_last` cache policy (`createpolicy`): lines loaded with it
/// outlive normal ones, so the Markov head stays in L2 across a draft's steps.
#[inline(always)]
fn evict_last_policy() -> u64 {
    let p: u64;
    unsafe {
        ptx_asm!("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;", out("=l") p);
    }
    p
}

/// `ld.global.nc` 16 bytes with an L2 cache policy.
#[inline(always)]
unsafe fn ldg_nc_v4_pol(p: *const u8, pol: u64) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        ptx_asm!(
            "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;",
            out("=r") a,
            out("=r") b,
            out("=r") c,
            out("=r") d,
            in("l") p as u64,
            in("l") pol,
        );
    }
    [a, b, c, d]
}

/// Coherent f32 load (activations written by the previous kernels).
#[inline(always)]
unsafe fn ldg_f32(p: *const f32) -> f32 {
    let v: f32;
    unsafe {
        ptx_asm!("ld.global.f32 %0, [%1];", out("=f") v, in("l") p as u64);
    }
    v
}

#[inline(always)]
fn i8_f32(w: u32, k: u32) -> f32 {
    ((w << (24 - 8 * k)) as i32 >> 24) as f32
}

/// Markov rows per CTA (8 warps x 4 iterations x 8 rows).
pub const MARKOV_ROWS_PER_CTA: u32 = 256;
const MK_THREADS: usize = 256;
const MK_WARPS: usize = MK_THREADS / 32;
const MK_ITERS: usize = 4;
const MK_U: usize = 4;

/// One Markov draft step's logits over the int8 folded head and their
/// argmax + confidence (`markov_logits_argmax` + `argmax_final` +
/// `markov_conf` in one launch; grid-strides over 256-row chunks): row `r`'s logit is `(wq[r] . latent) *
/// wqs[r] + base[step + 1, r] + bf[r]` (Gumbel scores at T > 0 with
/// `gumbel`), each CTA reduces its 256 rows to `Stats` in `part`, and the
/// last CTA to finish (counter `cnt[0]`, reset by it) writes the argmax to
/// `ids[step + 1]`, the draft's probability to `conf[step]` and its margin
/// over the runner-up to `conf[8 + step]`. A forced step (`step + 1 <=
/// spec[4]`, an n-gram token already in `ids`) writes probability 1 and an
/// infinite margin. Lane group `g` (16 lanes, 16 bytes each) takes a row.
/// Grid: (ceil(V / 256),), 256 threads.
#[kernel]
#[launch_bounds(256, 3)]
pub unsafe fn markov_logits_k(
    ids: *mut u32,
    conf: *mut f32,
    part: *mut f32,
    cnt: *mut u32,
    wq: *const u8,
    wqs: *const f32,
    latent: *const f32,
    base: *const f32,
    bf: *const f32,
    spec: *const i32,
    samp: *const i32,
    step: u32,
    vocab: u32,
    cap: f32,
    gumbel: u32,
    l2_last: u32,
) {
    static mut WS: SharedArray<f32, { 6 * 8 }> = SharedArray::UNINIT;
    static mut LAST: SharedArray<u32, 1> = SharedArray::UNINIT;
    let ws = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WS) };
    let lastp = unsafe { SharedArray::as_raw_mut_ptr(&raw mut LAST) };
    let tid = thread::threadIdx_x() as usize;
    let lane = tid % 32;
    let wid = tid / 32;
    let sub = lane % 16;
    let grp = lane / 16;
    let b = thread::blockIdx_x() as usize;
    let nblk = thread::gridDim_x();
    let v = vocab as usize;
    // Grid-stride over 256-row chunks: iteration g of this warp covers rows
    // `rbase(g) .. + 8` (chunk `b + (g / 4) grid`, quarter `g % 4`).
    let nchunks = v.div_ceil(MARKOV_ROWS_PER_CTA as usize);
    let rbase_of = |g: usize| -> usize {
        let chunk = b + (g / MK_ITERS) * nblk as usize;
        chunk * MARKOV_ROWS_PER_CTA as usize + (g % MK_ITERS) * (MK_WARPS * MK_U * 2) + wid * (MK_U * 2)
    };
    let n_it = if b < nchunks { ((nchunks - 1 - b) / nblk as usize + 1) * MK_ITERS } else { 0 };
    let row0 = rbase_of(0);
    let pol = if l2_last != 0 { evict_last_policy() } else { 0 };
    // First iteration's weights before the wait (the head never changes).
    let mut w = [[0u32; 4]; MK_U];
    #[unroll]
    for u in 0..MK_U {
        let r = row0 + u * 2 + grp;
        if r < v {
            w[u] = if l2_last != 0 {
                unsafe { ldg_nc_v4_pol(wq.add(r * 256 + sub * 16), pol) }
            } else {
                unsafe { ldg_nc_v4(wq.add(r * 256 + sub * 16)) }
            };
        }
    }
    unsafe { pdl_wait() };
    unsafe { pdl_launch() };
    let forced_n = unsafe { *spec.add(4) };
    if (step + 1) as i32 <= forced_n {
        if b == 0 && tid == 0 {
            unsafe {
                *conf.add(step as usize) = 1.0;
                *conf.add(8 + step as usize) = f32::INFINITY;
            }
        }
        return;
    }
    let mut lat = [0.0f32; 16];
    #[unroll]
    for k in 0..16usize {
        lat[k] = unsafe { ldg_f32(latent.add(sub * 16 + k)) };
    }
    let inv_t0 = f32::from_bits(unsafe { *samp } as u32);
    let tz = if inv_t0 > 0.0 { inv_t0 } else { 1.0 };
    let inv_cap = div_rn_f32(1.0, cap);
    let capt = cap * tz;
    let gum = gumbel != 0 && inv_t0 > 0.0;
    let mut hs = 0u32;
    if gum {
        let seed = unsafe { *samp.add(1) } as u32;
        let p = (unsafe { *spec.add(2) } + step as i32) as u32;
        hs = hash_u32(hash_u32(p) ^ seed);
    }
    let brow = unsafe { base.add((step as usize + 1) * v) };
    let mut st = Stats::empty();
    let mut it = 0usize;
    while it < n_it {
        let rbase = rbase_of(it);
        let mut wn = [[0u32; 4]; MK_U];
        if it + 1 < n_it {
            let nbase = rbase_of(it + 1);
            #[unroll]
            for u in 0..MK_U {
                let r = nbase + u * 2 + grp;
                if r < v {
                    wn[u] = if l2_last != 0 {
                        unsafe { ldg_nc_v4_pol(wq.add(r * 256 + sub * 16), pol) }
                    } else {
                        unsafe { ldg_nc_v4(wq.add(r * 256 + sub * 16)) }
                    };
                }
            }
        }
        // Lane l < 8 finishes row `rbase + l` (= u 2 + group): its scale and
        // base logit load now, the dot comes from its group by a shuffle.
        let r = rbase + lane;
        let ok = lane < 8 && r < v;
        let rr = if ok { r } else { 0 };
        let mut sc = 0.0f32;
        let mut bv = 0.0f32;
        if ok {
            sc = unsafe { *wqs.add(rr) };
            bv = unsafe { ldg_f32(brow.add(rr)) } + unsafe { *bf.add(rr) };
        }
        let mut dot = 0.0f32;
        #[unroll]
        for u in 0..MK_U {
            let mut acc = 0.0f32;
            #[unroll]
            for q in 0..4usize {
                #[unroll]
                for k in 0..4u32 {
                    acc = i8_f32(w[u][q], k).mul_add(lat[q * 4 + k as usize], acc);
                }
            }
            let g = group_sum::<16>(acc);
            let d = warp::shuffle_f32_sync(FULL, g, ((lane % 2) * 16) as u32);
            if lane / 2 == u {
                dot = d;
            }
        }
        if ok {
            let mut x = dot * sc + bv;
            let th = tanh_f32(x * inv_cap);
            let zc = th * capt;
            if gum {
                x = (th * cap) * inv_t0 + gumbel_noise(hs, r as u32);
            }
            let one = Stats { mx: x, ix: r as u32, sec: NEG, zm: zc, zs: 1.0, zsel: zc };
            st = st.merge(one);
        }
        w = wn;
        it += 1;
    }
    // Merge across the warp (lanes 0..8 hold rows), then the CTA.
    let st = st.warp_merge();
    if lane == 0 {
        unsafe { st.store(ws.add(wid * 6)) };
    }
    thread::sync_threads();
    if wid == 0 {
        let mut c = if lane < MK_WARPS { unsafe { Stats::load_volatile(ws.add(lane * 6)) } } else { Stats::empty() };
        c = c.merge(c.shfl_xor(4));
        c = c.merge(c.shfl_xor(2));
        c = c.merge(c.shfl_xor(1));
        if lane == 0 {
            unsafe { c.store(part.add(b * 6)) };
            threadfence();
            let ctr = unsafe { DeviceAtomicU32::from_ptr(cnt) };
            let old = ctr.fetch_add(1, AtomicOrdering::AcqRel);
            let last = old == nblk - 1;
            if last {
                ctr.store(0, AtomicOrdering::Relaxed);
            }
            unsafe { *lastp = last as u32 };
        }
    }
    thread::sync_threads();
    if unsafe { core::ptr::read_volatile(lastp) } == 0 {
        return;
    }
    threadfence();
    let mut s = Stats::empty();
    let mut j = tid;
    while j < nblk as usize {
        s = s.merge(unsafe { Stats::load_volatile(part.add(j * 6)) });
        j += MK_THREADS;
    }
    let s = s.warp_merge();
    if lane == 0 {
        unsafe { s.store(ws.add(wid * 6)) };
    }
    thread::sync_threads();
    if wid == 0 {
        let mut c = if lane < MK_WARPS { unsafe { Stats::load_volatile(ws.add(lane * 6)) } } else { Stats::empty() };
        c = c.merge(c.shfl_xor(4));
        c = c.merge(c.shfl_xor(2));
        c = c.merge(c.shfl_xor(1));
        if lane != 0 {
            return;
        }
        let q = div_rn_f32(exp_f32(c.zsel - c.zm), c.zs);
        unsafe {
            *ids.add(step as usize + 1) = c.ix;
            *conf.add(step as usize) = q;
            *conf.add(8 + step as usize) = c.mx - c.sec;
        }
    }
}

const NT: usize = 768;
const NWARP: usize = 24;
const HID: usize = 2304;

#[inline(always)]
fn warp_sum(v: f32) -> f32 {
    let mut v = v;
    v += warp::shuffle_xor_f32_sync(FULL, v, 16);
    v += warp::shuffle_xor_f32_sync(FULL, v, 8);
    v += warp::shuffle_xor_f32_sync(FULL, v, 4);
    v += warp::shuffle_xor_f32_sync(FULL, v, 2);
    v += warp::shuffle_xor_f32_sync(FULL, v, 1);
    v
}

/// The weighted RMS norm of the thread-held row `y` (channels `tid + 768 j`)
/// to f16 `dst`.
#[inline(always)]
unsafe fn norm_row(y: [f32; 3], w: [f32; 3], eps: f32, red: *mut f32, dst: *mut u16, tid: usize) {
    let ss = y[0] * y[0] + y[1] * y[1] + y[2] * y[2];
    let s = warp_sum(ss);
    if tid % 32 == 0 {
        unsafe { *red.add(tid / 32) = s };
    }
    thread::sync_threads();
    let mut tot = 0.0f32;
    let mut i = 0usize;
    while i < NWARP {
        tot += unsafe { *red.add(i) };
        i += 1;
    }
    let inv = div_rn_f32(1.0, sqrt_rn_f32(tot * (1.0 / HID as f32) + eps));
    for j in 0..3usize {
        unsafe { *dst.add(tid + j * NT) = cvt_f16x2_f32(y[j] * inv * w[j], 0.0) as u16 };
    }
}

/// `add_rms_norm` for one row per CTA: `x[t] += d[t]` (when `add`), then
/// the weighted RMS norm of `x[t]` to f16 `out[(out_row0 + t) * out_ld +
/// out_col0 ..]`. Grid: (T,), 768 threads.
#[kernel]
#[launch_bounds(768, 1)]
pub unsafe fn draft_add_norm_k(
    x: *mut f32,
    d: *const f32,
    w: *const u16,
    out: *mut u16,
    add: u32,
    out_row0: u32,
    out_ld: u32,
    out_col0: u32,
    eps: f32,
) {
    static mut RED: SharedArray<f32, 24> = SharedArray::UNINIT;
    let red = unsafe { SharedArray::as_raw_mut_ptr(&raw mut RED) };
    let tid = thread::threadIdx_x() as usize;
    let t = thread::blockIdx_x() as usize;
    let mut wv = [0.0f32; 3];
    #[unroll]
    for j in 0..3usize {
        wv[j] = cvt_f32_f16x2_lo(unsafe { *w.add(tid + j * NT) } as u32);
    }
    unsafe { pdl_wait() };
    unsafe { pdl_launch() };
    let mut y = [0.0f32; 3];
    #[unroll]
    for j in 0..3usize {
        let c = t * HID + tid + j * NT;
        let mut v = unsafe { ldg_f32(x.add(c)) };
        if add == 1 {
            v += unsafe { ldg_f32(d.add(c)) };
            unsafe { *x.add(c) = v };
        }
        y[j] = v;
    }
    let dst = unsafe { out.add((out_row0 as usize + t) * out_ld as usize + out_col0 as usize) };
    unsafe { norm_row(y, wv, eps, red, dst, tid) };
}

/// `mix_rmsnorm` for one row per CTA: the tap mix `sum_j a_j taps[j, row]`
/// of row `src_row0 + t * src_step` (+ `spec[row_idx]` when `row_idx >=
/// 0`), `taps` `[4, t_max, H]`, normed to f16 `out[t * out_ld + out_col0
/// ..]`. Grid: (T,), 768 threads.
#[kernel]
#[launch_bounds(768, 1)]
pub unsafe fn draft_mix_norm_k(
    out: *mut u16,
    taps: *const f32,
    w: *const u16,
    a0: f32,
    a1: f32,
    a2: f32,
    a3: f32,
    spec: *const i32,
    row_idx: i32,
    src_row0: u32,
    src_step: u32,
    t_max: u32,
    out_ld: u32,
    out_col0: u32,
    eps: f32,
) {
    static mut RED: SharedArray<f32, 24> = SharedArray::UNINIT;
    let red = unsafe { SharedArray::as_raw_mut_ptr(&raw mut RED) };
    let tid = thread::threadIdx_x() as usize;
    let t = thread::blockIdx_x() as usize;
    let mut wv = [0.0f32; 3];
    #[unroll]
    for j in 0..3usize {
        wv[j] = cvt_f32_f16x2_lo(unsafe { *w.add(tid + j * NT) } as u32);
    }
    unsafe { pdl_wait() };
    unsafe { pdl_launch() };
    let mut row = src_row0 as usize + t * src_step as usize;
    if row_idx >= 0 {
        row = (row as i32 + unsafe { *spec.add(row_idx as usize) }) as usize;
    }
    let plane = t_max as usize * HID;
    let p = unsafe { taps.add(row * HID) };
    let mut y = [0.0f32; 3];
    #[unroll]
    for j in 0..3usize {
        let c = tid + j * NT;
        let x0 = unsafe { ldg_f32(p.add(c)) };
        let x1 = unsafe { ldg_f32(p.add(plane + c)) };
        let x2 = unsafe { ldg_f32(p.add(2 * plane + c)) };
        let x3 = unsafe { ldg_f32(p.add(3 * plane + c)) };
        y[j] = x0 * a0 + x1 * a1 + x2 * a2 + x3 * a3;
    }
    let dst = unsafe { out.add(t * out_ld as usize + out_col0 as usize) };
    unsafe { norm_row(y, wv, eps, red, dst, tid) };
}

/// One step of the recurrent Markov head (`dspark_kernels::markov_step`):
/// warp `w` of CTA `j` owns state lane `r = 8 j + w` and its three rows of
/// `wa` (`[768, 512]` f16: gate, candidate, output; columns `0..256` act on
/// the state, `256..512` on `w1[prev]`), lane `l` columns `16 l ..`:
/// `raw = rctx[step] + bias + wa @ [s ; w1[prev]]`, `s' = sigmoid(g) s +
/// (1 - sigmoid(g)) tanh(c)` into `state[out_row]`, `latent = tanh(o)`.
/// `prev = ids[step]`, `s = state[in_row]` (zero at step 0). The weights
/// load before the PDL wait. Grid: (32,), 256 threads.
#[kernel]
#[launch_bounds(256, 1)]
pub unsafe fn markov_step_k(
    state: *mut f32,
    latent: *mut f32,
    rctx: *const f32,
    bias: *const f32,
    wa: *const u8,
    w1: *const u8,
    ids: *const u32,
    step: u32,
    in_row: u32,
    out_row: u32,
) {
    let tid = thread::threadIdx_x() as usize;
    let lane = tid % 32;
    let r = thread::blockIdx_x() as usize * 8 + tid / 32;
    let mut w = [[0u32; 8]; 3];
    #[unroll]
    for g in 0..3usize {
        let row = unsafe { wa.add(((g * 256 + r) * 512 + lane * 16) * 2) };
        let a = unsafe { ldg_nc_v4(row) };
        let b = unsafe { ldg_nc_v4(row.add(16)) };
        w[g] = [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]];
    }
    let mut bv = [0.0f32; 3];
    #[unroll]
    for g in 0..3usize {
        bv[g] = unsafe { *bias.add(g * 256 + r) };
    }
    unsafe { pdl_wait() };
    unsafe { pdl_launch() };
    let prev = unsafe { core::ptr::read_volatile(ids.add(step as usize)) } as usize;
    let mut x = [0.0f32; 16];
    if lane < 16 {
        if step > 0 {
            #[unroll]
            for k in 0..16usize {
                x[k] = unsafe { ldg_f32(state.add(in_row as usize * 256 + lane * 16 + k)) };
            }
        }
    } else {
        let e = unsafe { w1.add((prev * 256 + (lane - 16) * 16) * 2) };
        let a = unsafe { ldg_nc_v4(e) };
        let b = unsafe { ldg_nc_v4(e.add(16)) };
        let h = [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]];
        #[unroll]
        for k in 0..8usize {
            x[2 * k] = cvt_f32_f16x2_lo(h[k]);
            x[2 * k + 1] = cvt_f32_f16x2_lo(h[k] >> 16);
        }
    }
    let mut raw = [0.0f32; 3];
    #[unroll]
    for g in 0..3usize {
        let mut acc = 0.0f32;
        #[unroll]
        for k in 0..8usize {
            acc = cvt_f32_f16x2_lo(w[g][k]).mul_add(x[2 * k], acc);
            acc = cvt_f32_f16x2_lo(w[g][k] >> 16).mul_add(x[2 * k + 1], acc);
        }
        raw[g] = warp_sum(acc);
    }
    if lane == 0 {
        let g = raw[0] + unsafe { ldg_f32(rctx.add(step as usize * 768 + r)) } + bv[0];
        let c = raw[1] + unsafe { ldg_f32(rctx.add(step as usize * 768 + 256 + r)) } + bv[1];
        let o = raw[2] + unsafe { ldg_f32(rctx.add(step as usize * 768 + 512 + r)) } + bv[2];
        let s_old = if step > 0 { unsafe { ldg_f32(state.add(in_row as usize * 256 + r)) } } else { 0.0 };
        let gate = div_rn_f32(1.0, 1.0 + exp_f32(-g));
        let s_new = gate * s_old + (1.0 - gate) * tanh_f32(c);
        unsafe {
            *state.add(out_row as usize * 256 + r) = s_new;
            *latent.add(r) = tanh_f32(o);
        }
    }
}

/// f16 `[rows, K]` to Q8_0 (`weights::quantize_q8_0`): thread `i` takes
/// 32-value block `i`: `d = f16(amax / 127)`, codes `round(x / d)` (half
/// away from zero, clamped to 127) into `q`, `d` into `s`. Grid: (ceil(n /
/// 256),), 256 threads.
#[kernel]
pub unsafe fn q8_from_f16_k(q: *mut u8, s: *mut u16, x: *const u8, nblocks: u32) {
    let i = (thread::blockIdx_x() * 256 + thread::threadIdx_x()) as usize;
    if i >= nblocks as usize {
        return;
    }
    let mut v = [0.0f32; 32];
    let mut amax = 0.0f32;
    #[unroll]
    for c in 0..4usize {
        let w = unsafe { ldg_nc_v4(x.add(i * 64 + c * 16)) };
        #[unroll]
        for k in 0..4usize {
            let lo = cvt_f32_f16x2_lo(w[k]);
            let hi = cvt_f32_f16x2_lo(w[k] >> 16);
            v[c * 8 + 2 * k] = lo;
            v[c * 8 + 2 * k + 1] = hi;
            let (al, ah) = (if lo < 0.0 { -lo } else { lo }, if hi < 0.0 { -hi } else { hi });
            amax = if al > amax { al } else { amax };
            amax = if ah > amax { ah } else { amax };
        }
    }
    let d16 = cvt_f16x2_f32(div_rn_f32(amax, 127.0), 0.0) as u16;
    let d = cvt_f32_f16x2_lo(d16 as u32);
    let id = if d > 0.0 { div_rn_f32(1.0, d) } else { 0.0 };
    let mut out = [0u32; 8];
    #[unroll]
    for j in 0..32usize {
        let xs = v[j] * id;
        let ax = if xs < 0.0 { -xs } else { xs };
        let t = (ax as i32) as f32;
        let r = t + if ax - t >= 0.5 { 1.0 } else { 0.0 };
        let r = if r < 127.0 { r } else { 127.0 };
        let c = (if xs < 0.0 { -r } else { r }) as i32;
        out[j / 4] |= ((c as u32) & 0xff) << (8 * (j % 4));
    }
    #[unroll]
    for k in 0..8usize {
        unsafe { *(q.add(i * 32 + k * 4) as *mut u32) = out[k] };
    }
    unsafe { *s.add(i) = d16 };
}
