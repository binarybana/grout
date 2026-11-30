//! Split-K decode / verify attention over an int8 global KV cache
//! (`attn_decode_i8`): the tile `attention_split_grouped` for the global
//! layers with int8 K / V, written to stream the cache at DRAM bandwidth.
//!
//! One CTA per (row tile `mt` of 16 query rows, key split, KV head); its four
//! warps take interleaved 16-key blocks of the split's 64-key tiles (warp `w`
//! takes keys `64 jt + 16 w ..`), each with its own online softmax, merged in
//! shared memory at the end. Rows are the tile kernel's: row `r` of the GQA
//! group is token `r / group`, head `kvh * group + r % group`.
//!
//! Per 16-key block a warp runs QK^T as `mma.sync.m16n8k16` (two n8 key
//! tiles x eight k16 steps, int8 codes converted to f16 exactly, one f32
//! accumulator per 64-channel scale group, the group scales applied to the
//! f32 dot products), the online softmax in f32 (base 2), and PV as 16 more
//! MMAs with the V group scale folded into P. Lane `(g = lane / 4, c = lane %
//! 4)`:
//! - QK^T: B fragment of key `g` of each n8 tile; the k index inside each MMA
//!   is permuted so the lane's bytes are contiguous: k-step `j` takes bytes
//!   `64 (j / 4) + 16 c + 4 (j % 4) ..+4` (logical k `2c, 2c+1, 2c+8, 2c+9`),
//!   i.e. two 16-byte loads per key; Q's A fragments use the same map.
//! - PV: B fragment of keys `2c, 2c+1, 2c+8, 2c+9` (the S accumulator's
//!   columns, so P needs no shuffle); the output channel of n8 tile `t`,
//!   column `n` is `64 (t / 8) + 8 n + t % 8`, so each lane reads 8 bytes per
//!   key and scale group, and tiles 0-7 / 8-15 use one V scale group each.
//!
//! Keys more than `rel_extent` before the first query are visible to every
//! row and carry no relative bias: those blocks skip all masking. Partials
//! go to `part_acc[kvh * splits + s, r, :]` / `part_m` / `part_l` exactly
//! as the tile kernel writes them (`m` in natural-log units), for the tile
//! `attention_merge_grouped`.

use crate::gemv::{ldg_i32, ldg_v4, pdl_launch, pdl_wait};
use cuda_device::convert::{cvt_f16x2_f32, cvt_f32x2_f16x2};
use cuda_device::float::ex2_approx_f32;
use cuda_device::{device, kernel, launch_bounds, ptx_asm, thread, warp};

pub(crate) const LOG2E: f32 = 1.442_695_f32;
pub(crate) const LN2: f32 = 0.693_147_2_f32;
pub(crate) const NEG: f32 = -1.0e30_f32;
pub(crate) const WARPS: usize = 4;
/// Shared memory: per warp 16 rows x 128 channels of accumulator, then
/// (m, l) per warp and row.
pub(crate) const RED_ACC: usize = WARPS * 16 * 128;
pub(crate) const RED_LEN: usize = RED_ACC + WARPS * 16 * 2;

#[inline(always)]
unsafe fn ldg_nc_v4(p: *const u8) -> [u32; 4] {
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
pub(crate) unsafe fn ldg_f32_rel(p: *const f32) -> f32 {
    let v: f32;
    unsafe {
        ptx_asm!("ld.global.f32 %0, [%1];", out("=f") v, in("l") p as u64);
    }
    v
}

#[inline(always)]
pub(crate) fn prmt(a: u32, b: u32, sel: u32) -> u32 {
    let r: u32;
    unsafe {
        ptx_asm!("prmt.b32 %0, %1, %2, %3;", out("=r") r, in("r") a, in("r") b, in("r") sel);
    }
    r
}

/// Two int8 values (bytes picked by `sel` from `wx = w ^ 0x80808080`) as an
/// exact f16x2: `0x64XX` is `1024 + XX`, minus 1152.
#[inline(always)]
pub(crate) fn i8x2_f16x2(wx: u32, sel: u32) -> u32 {
    let r = prmt(wx, 0x6464_6464, sel);
    let d: u32;
    unsafe {
        ptx_asm!("sub.rn.f16x2 %0, %1, %2;", out("=r") d, in("r") r, in("r") 0x6480_6480u32);
    }
    d
}

#[inline(always)]
pub(crate) fn fmax(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// One 16-key block's cache bytes for this lane.
#[derive(Clone, Copy)]
struct Blk {
    /// K: [n8 tile][scale group] 16 bytes of key `8 tile + g`.
    k: [[[u32; 4]; 2]; 2],
    /// V: [key 2c, 2c+1, 2c+8, 2c+9][scale group] 8 bytes at `8 g`.
    v: [[[u32; 2]; 2]; 4],
    /// K / V scales (f16x2: group 0, group 1) of keys [tile][2c, 2c+1].
    ks: [[u32; 2]; 2],
    vs: [[u32; 2]; 2],
}

#[inline(always)]
unsafe fn load_blk(k8: *const u8, ks: *const u8, v8: *const u8, vs: *const u8, key0: usize, g: usize, c: usize, half: bool) -> Blk {
    // `half` (timing study): only the first 64 bytes of each K / V row.
    let h2 = if half { 0 } else { 64 };
    let kb = unsafe { k8.add(key0 * 128) };
    let vb = unsafe { v8.add(key0 * 128) };
    let ksb = unsafe { ks.add(key0 * 4) };
    let vsb = unsafe { vs.add(key0 * 4) };
    let k = [
        [
            unsafe { ldg_nc_v4(kb.add(g * 128 + 16 * c)) },
            unsafe { ldg_nc_v4(kb.add(g * 128 + h2 + 16 * c)) },
        ],
        [
            unsafe { ldg_nc_v4(kb.add((8 + g) * 128 + 16 * c)) },
            unsafe { ldg_nc_v4(kb.add((8 + g) * 128 + h2 + 16 * c)) },
        ],
    ];
    let k0 = 2 * c;
    let v = [
        [unsafe { ldg_nc_v2(vb.add(k0 * 128 + 8 * g)) }, unsafe { ldg_nc_v2(vb.add(k0 * 128 + h2 + 8 * g)) }],
        [unsafe { ldg_nc_v2(vb.add((k0 + 1) * 128 + 8 * g)) }, unsafe { ldg_nc_v2(vb.add((k0 + 1) * 128 + h2 + 8 * g)) }],
        [unsafe { ldg_nc_v2(vb.add((k0 + 8) * 128 + 8 * g)) }, unsafe { ldg_nc_v2(vb.add((k0 + 8) * 128 + h2 + 8 * g)) }],
        [unsafe { ldg_nc_v2(vb.add((k0 + 9) * 128 + 8 * g)) }, unsafe { ldg_nc_v2(vb.add((k0 + 9) * 128 + h2 + 8 * g)) }],
    ];
    let ks = [unsafe { ldg_nc_v2(ksb.add(8 * c)) }, unsafe { ldg_nc_v2(ksb.add(32 + 8 * c)) }];
    let vs = [unsafe { ldg_nc_v2(vsb.add(8 * c)) }, unsafe { ldg_nc_v2(vsb.add(32 + 8 * c)) }];
    Blk { k, v, ks, vs }
}

#[device]
unsafe fn attn_i8_body(
    red: *mut f32,
    part_acc: *mut f32,
    part_m: *mut f32,
    part_l: *mut f32,
    bmp: u32,
    q: *const u16,
    k8: *const u8,
    ks: *const u8,
    v8: *const u8,
    vs: *const u8,
    rows_cap: u32,
    rel: *const f32,
    pos: *const i32,
    t_len: u32,
    group: u32,
    num_heads: u32,
    rel_extent: u32,
    min_tiles: u32,
    scale: f32,
    list: *const u32,
    cnt: *const u32,
    list_cap: u32,
    hi_mode: u32,
    hi_local: u32,
) {
    let tid = thread::threadIdx_x() as usize;
    let wi = tid / 32;
    let lane = tid % 32;
    let g = lane / 4;
    let c = lane % 4;
    let mt = thread::blockIdx_x() as usize;
    let split = thread::blockIdx_y() as usize;
    let kvh = thread::blockIdx_z() as usize;
    let splits = thread::gridDim_y() as usize;
    let group = group as usize;
    let t_len_u = t_len as usize;
    let nh = num_heads as usize;
    let ext = rel_extent as i32;

    // PDL: `pos` is written by the host before the graph and cache rows
    // before `pos0` by earlier steps, so they may be read before the wait
    // (only the preceding kernel can still be running); the queries, the
    // bias and the rows the current tokens write come after it.
    let pos0 = unsafe { ldg_i32(pos) };
    let p_last = pos0 + t_len as i32 - 1;
    let tile_end = (p_last / 64 + 1) as usize;
    // Block-sparse: the splits share out `cnt[kvh]` tiles of `list` (written
    // by the preceding `sparse_select`, so after the wait).
    let sparse = list as usize != 0;
    let lst = unsafe { list.add(kvh * list_cap as usize) };
    if sparse {
        unsafe { pdl_wait() };
    }
    let n_tiles = if sparse { (unsafe { ldg_i32(cnt.add(kvh) as *const i32) }) as usize } else { tile_end };
    let per0 = n_tiles.div_ceil(splits);
    let per = if per0 > min_tiles as usize { per0 } else { min_tiles as usize };
    let jt0 = split * per;
    let jt1 = if jt0 + per < n_tiles { jt0 + per } else { n_tiles };
    let nblk = if jt1 > jt0 { jt1 - jt0 } else { 0 };
    let tile_at = |i: usize| -> usize { if sparse { (unsafe { ldg_i32(lst.add(i) as *const i32) }) as usize } else { i } };

    let head_base = kvh * rows_cap as usize;
    let k8h = unsafe { k8.add(head_base * 128) };
    let v8h = unsafe { v8.add(head_base * 128) };
    let ksh = unsafe { ks.add(head_base * 4) };
    let vsh = unsafe { vs.add(head_base * 4) };
    let mut cur = Blk { k: [[[0; 4]; 2]; 2], v: [[[0; 2]; 2]; 4], ks: [[0; 2]; 2], vs: [[0; 2]; 2] };
    let first = if nblk > 0 { tile_at(jt0) * 64 + 16 * wi } else { 0 };
    let early = !sparse && nblk > 0 && (first + 16) as i32 <= pos0;
    // Precision emulation: key tiles before `hi_thr` keep only the high
    // nibble of their K (`hi_mode & 1`) / V (`& 2`) codes (`16 (c >> 4) + 8`);
    // `& 4`: they load only half of each row (timing only, wrong values).
    let hi_thr = if hi_mode != 0 && tile_end > hi_local as usize { tile_end - hi_local as usize } else { 0 };
    let half_at = |key: usize| -> bool { hi_mode & 4 != 0 && key / 64 < hi_thr };
    if early {
        cur = unsafe { load_blk(k8h, ksh, v8h, vsh, first, g, c, half_at(first)) };
    }
    unsafe { pdl_wait() };
    if nblk > 0 && !early {
        cur = unsafe { load_blk(k8h, ksh, v8h, vsh, first, g, c, half_at(first)) };
    }

    // Rows g and g + 8 of this row tile.
    let mut tok = [0usize; 2];
    let mut head = [0usize; 2];
    let mut ok = [false; 2];
    #[unroll]
    for h in 0..2usize {
        let r = mt * 16 + g + 8 * h;
        tok[h] = r / group;
        head[h] = kvh * group + r % group;
        ok[h] = tok[h] < t_len_u;
    }
    // Q A fragments: k-step j = 4 half + jj takes channels
    // 64 half + 16 c + 4 jj + (0, 1 | 2, 3).
    let mut qa = [[0u32; 4]; 8];
    #[unroll]
    for half in 0..2usize {
        let mut wr = [[0u32; 8]; 2];
        #[unroll]
        for h in 0..2usize {
            if ok[h] {
                let qp = unsafe { (q as *const u8).add(((tok[h] * nh + head[h]) * 128 + 64 * half + 16 * c) * 2) };
                let a = unsafe { ldg_v4(qp) };
                let b = unsafe { ldg_v4(qp.add(16)) };
                wr[h] = [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]];
            }
        }
        #[unroll]
        for jj in 0..4usize {
            qa[half * 4 + jj] = [wr[0][2 * jj], wr[1][2 * jj], wr[0][2 * jj + 1], wr[1][2 * jj + 1]];
        }
    }
    let sl = scale * LOG2E;

    let mut m = [NEG; 2];
    let mut l = [0.0f32; 2];
    let mut o = [[0.0f32; 4]; 16];
    let mut i = 0usize;
    while i < nblk {
        let key0 = tile_at(jt0 + i) * 64 + 16 * wi;
        // Prefetch the next block (the last one again at the end).
        let ni = if i + 1 < nblk { i + 1 } else { i };
        let nkey = tile_at(jt0 + ni) * 64 + 16 * wi;
        let nxt = unsafe { load_blk(k8h, ksh, v8h, vsh, nkey, g, c, half_at(nkey)) };
        if key0 / 64 < hi_thr {
            if hi_mode & 1 != 0 {
                #[unroll]
                for a in 0..2usize {
                    #[unroll]
                    for b in 0..2usize {
                        #[unroll]
                        for e in 0..4usize {
                            cur.k[a][b][e] = (cur.k[a][b][e] & 0xF0F0_F0F0) | 0x0808_0808;
                        }
                    }
                }
            }
            if hi_mode & 2 != 0 {
                #[unroll]
                for a in 0..4usize {
                    #[unroll]
                    for b in 0..2usize {
                        #[unroll]
                        for e in 0..2usize {
                            cur.v[a][b][e] = (cur.v[a][b][e] & 0xF0F0_F0F0) | 0x0808_0808;
                        }
                    }
                }
            }
        }

        // S = Q K^T, one accumulator per scale group.
        let mut s = [[0.0f32; 4]; 2];
        #[unroll]
        for nt in 0..2usize {
            let mut a0 = [0.0f32; 4];
            let mut a1 = [0.0f32; 4];
            #[unroll]
            for jj in 0..4usize {
                let w0 = cur.k[nt][0][jj] ^ 0x8080_8080;
                let w1 = cur.k[nt][1][jj] ^ 0x8080_8080;
                a0 = unsafe {
                    cuda_device::wmma::mma_m16n8k16_f32_f16(a0, qa[jj], [i8x2_f16x2(w0, 0x5140), i8x2_f16x2(w0, 0x7362)])
                };
                a1 = unsafe {
                    cuda_device::wmma::mma_m16n8k16_f32_f16(a1, qa[4 + jj], [i8x2_f16x2(w1, 0x5140), i8x2_f16x2(w1, 0x7362)])
                };
            }
            let (k00, k01) = cvt_f32x2_f16x2(cur.ks[nt][0]);
            let (k10, k11) = cvt_f32x2_f16x2(cur.ks[nt][1]);
            s[nt][0] = (a0[0] * k00 + a1[0] * k01) * sl;
            s[nt][1] = (a0[1] * k10 + a1[1] * k11) * sl;
            s[nt][2] = (a0[2] * k00 + a1[2] * k01) * sl;
            s[nt][3] = (a0[3] * k10 + a1[3] * k11) * sl;
        }

        // Masks and relative bias near the query positions.
        let near = key0 as i32 + 15 + ext > pos0;
        let mut valid = [[true; 4]; 2];
        if near {
            #[unroll]
            for nt in 0..2usize {
                #[unroll]
                for e in 0..4usize {
                    let h = e / 2;
                    let key = (key0 + nt * 8 + 2 * c + (e & 1)) as i32;
                    let d = pos0 + tok[h] as i32 - key;
                    let v = ok[h] && d >= 0;
                    valid[nt][e] = v;
                    if v && d < ext {
                        let b = unsafe {
                            ldg_f32_rel(rel.add((tok[h] * nh + head[h]) * rel_extent as usize + d as usize))
                        };
                        s[nt][e] += b * LOG2E;
                    }
                    if !v {
                        s[nt][e] = NEG;
                    }
                }
            }
        }

        // Online softmax (base 2), rows g (h = 0) and g + 8 (h = 1).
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
        #[unroll]
        for t in 0..16usize {
            o[t][0] *= alpha[0];
            o[t][1] *= alpha[0];
            o[t][2] *= alpha[1];
            o[t][3] *= alpha[1];
        }

        // P (times the V scale of its key and group) as A fragments.
        let mut pa = [[0u32; 4]; 2];
        #[unroll]
        for grp in 0..2usize {
            let mut sv = [[0.0f32; 2]; 2];
            #[unroll]
            for nt in 0..2usize {
                #[unroll]
                for kk in 0..2usize {
                    let (s0, s1) = cvt_f32x2_f16x2(cur.vs[nt][kk]);
                    sv[nt][kk] = if grp == 0 { s0 } else { s1 };
                }
            }
            pa[grp] = [
                cvt_f16x2_f32(p[0][0] * sv[0][0], p[0][1] * sv[0][1]),
                cvt_f16x2_f32(p[0][2] * sv[0][0], p[0][3] * sv[0][1]),
                cvt_f16x2_f32(p[1][0] * sv[1][0], p[1][1] * sv[1][1]),
                cvt_f16x2_f32(p[1][2] * sv[1][0], p[1][3] * sv[1][1]),
            ];
        }

        // O += P V over the 16 channel tiles, two at a time.
        #[unroll]
        for t2 in 0..8usize {
            let grp = t2 / 4;
            let word = (t2 % 4) / 2;
            let sel = if t2 % 2 == 0 { 0x5140u32 } else { 0x7362u32 };
            let x01 = prmt(cur.v[0][grp][word], cur.v[1][grp][word], sel) ^ 0x8080_8080;
            let x23 = prmt(cur.v[2][grp][word], cur.v[3][grp][word], sel) ^ 0x8080_8080;
            let t = 2 * t2;
            o[t] = unsafe {
                cuda_device::wmma::mma_m16n8k16_f32_f16(o[t], pa[grp], [i8x2_f16x2(x01, 0x5140), i8x2_f16x2(x23, 0x5140)])
            };
            o[t + 1] = unsafe {
                cuda_device::wmma::mma_m16n8k16_f32_f16(o[t + 1], pa[grp], [i8x2_f16x2(x01, 0x7362), i8x2_f16x2(x23, 0x7362)])
            };
        }
        cur = nxt;
        i += 1;
    }
    unsafe { pdl_launch() };

    unsafe { finish::<false>(red, part_acc, part_m, part_l, bmp, m, l, o, group, false) };
}

/// Merges the four warps' (m, l, o) in shared memory and writes the CTA's
/// partial. `F16`: the f16 kernels' output channel map (`16 n + t`), else
/// the int8 one (`64 (t / 8) + 8 n + t % 8`).
#[device]
unsafe fn finish<const F16: bool>(
    red: *mut f32,
    part_acc: *mut f32,
    part_m: *mut f32,
    part_l: *mut f32,
    bmp: u32,
    m: [f32; 2],
    l: [f32; 2],
    o: [[f32; 4]; 16],
    group: usize,
    draft: bool,
) {
    let tid = thread::threadIdx_x() as usize;
    let wi = tid / 32;
    let lane = tid % 32;
    let g = lane / 4;
    let c = lane % 4;
    let mt = thread::blockIdx_x() as usize;
    let split = thread::blockIdx_y() as usize;
    let kvh = thread::blockIdx_z() as usize;
    let splits = thread::gridDim_y() as usize;
    let mut l = l;
    // Merge the four warps' states in shared memory.
    #[unroll]
    for h in 0..2usize {
        l[h] += warp::shuffle_xor_f32(l[h], 1);
        l[h] += warp::shuffle_xor_f32(l[h], 2);
    }
    let ml = unsafe { red.add(RED_ACC) };
    if c == 0 {
        #[unroll]
        for h in 0..2usize {
            unsafe {
                *ml.add((wi * 16 + g + 8 * h) * 2) = m[h];
                *ml.add((wi * 16 + g + 8 * h) * 2 + 1) = l[h];
            }
        }
    }
    thread::sync_threads();
    let mut f = [0.0f32; 2];
    #[unroll]
    for h in 0..2usize {
        let mut mm = NEG;
        #[unroll]
        for w in 0..WARPS {
            mm = fmax(mm, unsafe { *ml.add((w * 16 + g + 8 * h) * 2) });
        }
        f[h] = ex2_approx_f32(m[h] - mm);
    }
    let accw = unsafe { red.add(wi * 16 * 128) };
    #[unroll]
    for t in 0..16usize {
        #[unroll]
        for e in 0..4usize {
            let h = e / 2;
            let n = 2 * c + (e & 1);
            let ch = if F16 { 16 * n + t } else { 64 * (t / 8) + 8 * n + t % 8 };
            unsafe { *accw.add((g + 8 * h) * 128 + ch) = o[t][e] * f[h] };
        }
    }
    thread::sync_threads();
    let prow = kvh * splits + split;
    let bmp = bmp as usize;
    let nthreads = WARPS * 32;
    let mut idx = tid;
    while idx < 16 * 128 {
        let row = idx / 128;
        let r = mt * 16 + row;
        let mut sum = 0.0f32;
        #[unroll]
        for w in 0..WARPS {
            sum += unsafe { *red.add(w * 16 * 128 + idx) };
        }
        if draft {
            // `draft_attn_merge` layout: acc[head * splits + s, tok, :].
            let (tok, head) = (r / group, kvh * group + r % group);
            if tok < 16 {
                unsafe { *part_acc.add(((head * splits + split) * 16 + tok) * 128 + idx % 128) = sum };
            }
        } else if r < bmp {
            unsafe { *part_acc.add((prow * bmp + r) * 128 + idx % 128) = sum };
        }
        idx += nthreads;
    }
    if tid < 16 {
        let r = mt * 16 + tid;
        let mut mm = NEG;
        #[unroll]
        for w in 0..WARPS {
            mm = fmax(mm, unsafe { *ml.add((w * 16 + tid) * 2) });
        }
        let mut ll = 0.0f32;
        #[unroll]
        for w in 0..WARPS {
            let mw = unsafe { *ml.add((w * 16 + tid) * 2) };
            ll += unsafe { *ml.add((w * 16 + tid) * 2 + 1) } * ex2_approx_f32(mw - mm);
        }
        if draft {
            // m / l[head * 16 + tok, s].
            let (tok, head) = (r / group, kvh * group + r % group);
            if tok < 16 {
                unsafe {
                    *part_m.add((head * 16 + tok) * splits + split) = mm * LN2;
                    *part_l.add((head * 16 + tok) * splits + split) = ll;
                }
            }
        } else if r < bmp {
            unsafe {
                *part_m.add(prow * bmp + r) = mm * LN2;
                *part_l.add(prow * bmp + r) = ll;
            }
        }
    }
}

/// Grid: (ceil(t_len * group / 16), splits, kv_heads), 128 threads.
/// `list` null: every key tile; else the `cnt[kvh]` tiles of
/// `list[kvh * list_cap ..]` (block-sparse).
#[kernel]
#[launch_bounds(128, 2)]
pub unsafe fn attn_decode_i8(
    part_acc: *mut f32,
    part_m: *mut f32,
    part_l: *mut f32,
    bmp: u32,
    q: *const u16,
    k8: *const u8,
    ks: *const u8,
    v8: *const u8,
    vs: *const u8,
    rows_cap: u32,
    rel: *const f32,
    pos: *const i32,
    t_len: u32,
    group: u32,
    num_heads: u32,
    rel_extent: u32,
    min_tiles: u32,
    scale: f32,
    list: *const u32,
    cnt: *const u32,
    list_cap: u32,
    hi_mode: u32,
    hi_local: u32,
) {
    static mut RED: cuda_device::SharedArray<f32, RED_LEN> = cuda_device::SharedArray::UNINIT;
    let red = unsafe { cuda_device::SharedArray::as_raw_mut_ptr(&raw mut RED) };
    unsafe {
        attn_i8_body(
            red, part_acc, part_m, part_l, bmp, q, k8, ks, v8, vs, rows_cap, rel, pos, t_len, group, num_heads, rel_extent,
            min_tiles, scale, list, cnt, list_cap, hi_mode, hi_local,
        )
    }
}

// ---------------------------------------------------------------------------
// f16 caches (`attn_decode_f16`): the sliding-window rings and an f16 global
// cache. Same CTA / warp / softmax structure; no scale groups, so the QK^T
// k index maps lane c to channels `32 c ..`: k-step j takes `32 c + 4 j
// ..+4` (64 contiguous bytes of key g per n8 tile), and the PV output
// channel of tile t, column n is `16 n + t` (32 contiguous bytes per key).
// Key `p` lives at cache row `p % ring_rows`.
// ---------------------------------------------------------------------------

#[device]
unsafe fn load_k16(kc: *const u8, row0: usize, g: usize, c: usize) -> [[[u32; 4]; 4]; 2] {
    let kb = unsafe { kc.add(row0 * 256) };
    let mut k = [[[0u32; 4]; 4]; 2];
    #[unroll]
    for nt in 0..2usize {
        #[unroll]
        for i in 0..4usize {
            k[nt][i] = unsafe { ldg_nc_v4(kb.add((8 * nt + g) * 256 + 64 * c + 16 * i)) };
        }
    }
    k
}

#[device]
unsafe fn load_v16(vc: *const u8, row0: usize, g: usize, c: usize) -> [[[u32; 4]; 2]; 4] {
    let vb = unsafe { vc.add(row0 * 256) };
    let mut v = [[[0u32; 4]; 2]; 4];
    #[unroll]
    for i in 0..4usize {
        let key = (i / 2) * 8 + 2 * c + (i % 2);
        v[i] = [unsafe { ldg_nc_v4(vb.add(key * 256 + 32 * g)) }, unsafe { ldg_nc_v4(vb.add(key * 256 + 32 * g + 16)) }];
    }
    v
}

#[device]
unsafe fn attn_f16_body(
    red: *mut f32,
    part_acc: *mut f32,
    part_m: *mut f32,
    part_l: *mut f32,
    bmp: u32,
    q: *const u16,
    kc: *const u8,
    vc: *const u8,
    rows_cap: u32,
    ring_rows: u32,
    window: u32,
    rel: *const f32,
    pos: *const i32,
    t_len: u32,
    group: u32,
    num_heads: u32,
    rel_extent: u32,
    min_tiles: u32,
    scale: f32,
    kend_off: u32,
) {
    let tid = thread::threadIdx_x() as usize;
    let wi = tid / 32;
    let lane = tid % 32;
    let g = lane / 4;
    let c = lane % 4;
    let mt = thread::blockIdx_x() as usize;
    let split = thread::blockIdx_y() as usize;
    let kvh = thread::blockIdx_z() as usize;
    let splits = thread::gridDim_y() as usize;
    let group = group as usize;
    let t_len_u = t_len as usize;
    let nh = num_heads as usize;
    let ext = rel_extent as i32;
    let win = window as i32;
    // Draft mode (`kend_off > 0`, `draft_attn_split`'s semantics): every
    // row sees keys `[max(p - window, 0), p + kend_off)`, no bias; partials
    // in `draft_attn_merge`'s layout.
    let draft = kend_off > 0;
    let ring = ring_rows as usize;

    // PDL as in `attn_i8_body` (ring rows before `pos0` are older keys).
    let pos0 = unsafe { ldg_i32(pos) };
    let p_last = if draft { pos0 + kend_off as i32 - 1 } else { pos0 + t_len as i32 - 1 };
    let first_vis = if draft { pos0 - win } else { pos0 - win + 1 };
    let start = if win > 0 && first_vis > 0 { first_vis as usize } else { 0 };
    let tile0 = start / 64;
    let tile_end = (p_last / 64 + 1) as usize;
    let per0 = (tile_end - tile0).div_ceil(splits);
    let per = if per0 > min_tiles as usize { per0 } else { min_tiles as usize };
    let jt0 = tile0 + split * per;
    let jt1 = if jt0 + per < tile_end { jt0 + per } else { tile_end };
    let nblk = if jt1 > jt0 { jt1 - jt0 } else { 0 };

    let head_base = kvh * rows_cap as usize;
    let kch = unsafe { kc.add(head_base * 256) };
    let vch = unsafe { vc.add(head_base * 256) };
    // K: [n8 tile][4 x 16 bytes] of key `8 tile + g`, channels `32 c ..`;
    // V: [key 2c, 2c+1, 2c+8, 2c+9][2 x 16 bytes], channels `16 g ..`.
    let mut kr = [[[0u32; 4]; 4]; 2];
    let mut vr = [[[0u32; 4]; 2]; 4];
    let first = jt0 * 64 + 16 * wi;
    let early = nblk > 0 && (first + 16) as i32 <= pos0;
    if early {
        kr = unsafe { load_k16(kch, first % ring, g, c) };
        vr = unsafe { load_v16(vch, first % ring, g, c) };
    }
    unsafe { pdl_wait() };
    if nblk > 0 && !early {
        kr = unsafe { load_k16(kch, first % ring, g, c) };
        vr = unsafe { load_v16(vch, first % ring, g, c) };
    }

    let mut tok = [0usize; 2];
    let mut head = [0usize; 2];
    let mut ok = [false; 2];
    #[unroll]
    for h in 0..2usize {
        let r = mt * 16 + g + 8 * h;
        tok[h] = r / group;
        head[h] = kvh * group + r % group;
        ok[h] = tok[h] < t_len_u;
    }
    // Q A fragments: k-step j takes channels 32 c + 4 j + (0, 1 | 2, 3).
    let mut qa = [[0u32; 4]; 8];
    let mut wr = [[0u32; 16]; 2];
    #[unroll]
    for h in 0..2usize {
        if ok[h] {
            let qp = unsafe { (q as *const u8).add(((tok[h] * nh + head[h]) * 128 + 32 * c) * 2) };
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
    let sl = scale * LOG2E;

    let mut m = [NEG; 2];
    let mut l = [0.0f32; 2];
    let mut o = [[0.0f32; 4]; 16];
    let mut i = 0usize;
    while i < nblk {
        let key0 = (jt0 + i) * 64 + 16 * wi;
        // S = Q K^T.
        let mut s = [[0.0f32; 4]; 2];
        #[unroll]
        for nt in 0..2usize {
            let mut a = [0.0f32; 4];
            #[unroll]
            for j in 0..8usize {
                let w0 = kr[nt][j / 2][2 * (j % 2)];
                let w1 = kr[nt][j / 2][2 * (j % 2) + 1];
                a = unsafe { cuda_device::wmma::mma_m16n8k16_f32_f16(a, qa[j], [w0, w1]) };
            }
            #[unroll]
            for e in 0..4usize {
                s[nt][e] = a[e] * sl;
            }
        }
        // The next block's keys into the freed registers (its values after
        // PV): the f16 block is twice the int8 one, so no full prefetch.
        let next = (jt0 + i + 1) * 64 + 16 * wi;
        if i + 1 < nblk {
            kr = unsafe { load_k16(kch, next % ring, g, c) };
        }

        // Masks and bias: every row sees the whole block without bias unless
        // it is within `rel_extent` of the first query or (windowed) out of
        // the last one's window.
        let mut valid = [[true; 4]; 2];
        let near = if draft {
            key0 as i32 + 15 > p_last || key0 < start
        } else {
            key0 as i32 + 15 + ext > pos0 || (win > 0 && (key0 as i32) <= p_last - win)
        };
        if near && draft {
            #[unroll]
            for nt in 0..2usize {
                #[unroll]
                for e in 0..4usize {
                    let key = key0 + nt * 8 + 2 * c + (e & 1);
                    let v = key >= start && key as i32 <= p_last;
                    valid[nt][e] = v;
                    if !v {
                        s[nt][e] = NEG;
                    }
                }
            }
        } else if near {
            #[unroll]
            for nt in 0..2usize {
                #[unroll]
                for e in 0..4usize {
                    let h = e / 2;
                    let key = (key0 + nt * 8 + 2 * c + (e & 1)) as i32;
                    let d = pos0 + tok[h] as i32 - key;
                    let v = ok[h] && d >= 0 && (win == 0 || d < win);
                    valid[nt][e] = v;
                    if v && d < ext {
                        let b = unsafe { ldg_f32_rel(rel.add((tok[h] * nh + head[h]) * rel_extent as usize + d as usize)) };
                        s[nt][e] += b * LOG2E;
                    }
                    if !v {
                        s[nt][e] = NEG;
                    }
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
        let pa = [
            cvt_f16x2_f32(p[0][0], p[0][1]),
            cvt_f16x2_f32(p[0][2], p[0][3]),
            cvt_f16x2_f32(p[1][0], p[1][1]),
            cvt_f16x2_f32(p[1][2], p[1][3]),
        ];
        #[unroll]
        for t in 0..16usize {
            o[t][0] *= alpha[0];
            o[t][1] *= alpha[0];
            o[t][2] *= alpha[1];
            o[t][3] *= alpha[1];
            // Channel 16 g + t of keys 2c, 2c+1 (b0b1) and 2c+8, 2c+9 (b2b3).
            let half = t / 8;
            let word = (t % 8) / 2;
            let sel = if t % 2 == 0 { 0x5410u32 } else { 0x7632u32 };
            let b01 = prmt(vr[0][half][word], vr[1][half][word], sel);
            let b23 = prmt(vr[2][half][word], vr[3][half][word], sel);
            o[t] = unsafe { cuda_device::wmma::mma_m16n8k16_f32_f16(o[t], pa, [b01, b23]) };
        }
        if i + 1 < nblk {
            vr = unsafe { load_v16(vch, next % ring, g, c) };
        }
        i += 1;
    }
    unsafe { pdl_launch() };
    unsafe { finish::<true>(red, part_acc, part_m, part_l, bmp, m, l, o, group, draft) };
}

/// f16 caches (sliding rings, f16 global). Grid as `attn_decode_i8`.
#[kernel]
#[launch_bounds(128, 2)]
pub unsafe fn attn_decode_f16(
    part_acc: *mut f32,
    part_m: *mut f32,
    part_l: *mut f32,
    bmp: u32,
    q: *const u16,
    kc: *const u8,
    vc: *const u8,
    rows_cap: u32,
    ring_rows: u32,
    window: u32,
    rel: *const f32,
    pos: *const i32,
    t_len: u32,
    group: u32,
    num_heads: u32,
    rel_extent: u32,
    min_tiles: u32,
    scale: f32,
    kend_off: u32,
) {
    static mut RED16: cuda_device::SharedArray<f32, RED_LEN> = cuda_device::SharedArray::UNINIT;
    let red = unsafe { cuda_device::SharedArray::as_raw_mut_ptr(&raw mut RED16) };
    unsafe {
        attn_f16_body(
            red, part_acc, part_m, part_l, bmp, q, kc, vc, rows_cap, ring_rows, window, rel, pos, t_len, group, num_heads,
            rel_extent, min_tiles, scale, kend_off,
        )
    }
}

// ---------------------------------------------------------------------------
// Block-sparse long-context decode (`GROUT_INKLING_SPARSE`, opt-in, lossy):
// per 64-key block of an int8 global cache, the channel-wise max / min of
// the dequantized keys (`ksum_update`); per decode / verify call, an upper
// bound of each block's score for every query row of a KV head
// (`sparse_score`: `sum_c max(q_c max_c, q_c min_c)`, max over the rows);
// the top `budget` far blocks plus the last `local` blocks
// (`sparse_select`); and `attn_decode_i8` over that block list.
// ---------------------------------------------------------------------------

#[inline(always)]
fn f32_to_f16_bits(x: f32) -> u32 {
    cvt_f16x2_f32(x, 0.0) & 0xffff
}

/// Summaries of the blocks holding keys `[pos0, pos0 + t_len)`:
/// `ksum[kvh, b, 0..128]` = max, `[128..256]` = min (f16) over the block's
/// keys up to `pos0 + t_len - 1`. Grid: (kv_heads, ceil(t_len / 64) + 1),
/// 128 threads (one per channel).
#[kernel]
pub unsafe fn ksum_update(
    ksum: *mut u16,
    k8: *const u8,
    ks: *const u8,
    rows_cap: u32,
    nblk_cap: u32,
    pos: *const i32,
    t_len: u32,
) {
    unsafe { pdl_wait() };
    let ch = thread::threadIdx_x() as usize;
    let kvh = thread::blockIdx_y() as usize;
    let pos0 = unsafe { ldg_i32(pos) } as usize;
    let p_last = pos0 + t_len as usize - 1;
    let b = pos0 / 64 + thread::blockIdx_x() as usize;
    if b * 64 > p_last || b >= nblk_cap as usize {
        unsafe { pdl_launch() };
        return;
    }
    let k_end = if b * 64 + 64 <= p_last + 1 { b * 64 + 64 } else { p_last + 1 };
    let base = kvh * rows_cap as usize;
    let mut mx = -65504.0f32;
    let mut mn = 65504.0f32;
    let mut k = b * 64;
    while k < k_end {
        let code = unsafe { *k8.add((base + k) * 128 + ch) } as i8 as f32;
        let sw = unsafe { *(ks.add((base + k) * 4 + (ch / 64) * 2) as *const u16) } as u32;
        let v = code * cvt_f32x2_f16x2(sw).0;
        mx = fmax(mx, v);
        mn = if v < mn { v } else { mn };
        k += 1;
    }
    unsafe {
        let o = ksum.add((kvh * nblk_cap as usize + b) * 256);
        *o.add(ch) = f32_to_f16_bits(mx) as u16;
        *o.add(128 + ch) = f32_to_f16_bits(mn) as u16;
        pdl_launch();
    }
}

/// Upper-bound score of every far block (`b < tile_end - local`) for KV
/// head `blockIdx.y`: max over its `t_len * group` query rows. One warp per
/// block, grid-stride. Grid: (n, kv_heads), 256 threads.
#[kernel]
pub unsafe fn sparse_score(
    score: *mut f32,
    ksum: *const u16,
    nblk_cap: u32,
    q: *const u16,
    pos: *const i32,
    t_len: u32,
    group: u32,
    num_heads: u32,
    local: u32,
) {
    unsafe { pdl_wait() };
    let tid = thread::threadIdx_x() as usize;
    let lane = tid % 32;
    let kvh = thread::blockIdx_y() as usize;
    let pos0 = unsafe { ldg_i32(pos) } as usize;
    let p_last = pos0 + t_len as usize - 1;
    let tile_end = p_last / 64 + 1;
    let n_far = if tile_end > local as usize { tile_end - local as usize } else { 0 };
    let rows = t_len as usize * group as usize;
    let nh = num_heads as usize;
    let group = group as usize;
    let warps = thread::blockDim_x() as usize / 32;
    let mut b = thread::blockIdx_x() as usize * warps + tid / 32;
    let stride = thread::gridDim_x() as usize * warps;
    while b < n_far {
        let sp = unsafe { (ksum as *const u8).add(((kvh * nblk_cap as usize + b) * 256 + 4 * lane) * 2) };
        let mxw = unsafe { ldg_nc_v2(sp) };
        let mnw = unsafe { ldg_nc_v2(sp.add(256)) };
        let (mx0, mx1) = cvt_f32x2_f16x2(mxw[0]);
        let (mx2, mx3) = cvt_f32x2_f16x2(mxw[1]);
        let (mn0, mn1) = cvt_f32x2_f16x2(mnw[0]);
        let (mn2, mn3) = cvt_f32x2_f16x2(mnw[1]);
        let mut best = -3.0e38f32;
        let mut r = 0usize;
        while r < rows {
            let head = kvh * group + r % group;
            let qp = unsafe { (q as *const u8).add((((r / group) * nh + head) * 128 + 4 * lane) * 2) };
            let qw: [u32; 2];
            unsafe {
                let (a, bb): (u32, u32);
                ptx_asm!("ld.global.v2.u32 {%0, %1}, [%2];", out("=r") a, out("=r") bb, in("l") qp as u64);
                qw = [a, bb];
            }
            let (q0, q1) = cvt_f32x2_f16x2(qw[0]);
            let (q2, q3) = cvt_f32x2_f16x2(qw[1]);
            let mut sc = fmax(q0 * mx0, q0 * mn0) + fmax(q1 * mx1, q1 * mn1);
            sc += fmax(q2 * mx2, q2 * mn2) + fmax(q3 * mx3, q3 * mn3);
            sc += warp::shuffle_xor_f32(sc, 16);
            sc += warp::shuffle_xor_f32(sc, 8);
            sc += warp::shuffle_xor_f32(sc, 4);
            sc += warp::shuffle_xor_f32(sc, 2);
            sc += warp::shuffle_xor_f32(sc, 1);
            best = fmax(best, sc);
            r += 1;
        }
        if lane == 0 {
            unsafe { *score.add(kvh * nblk_cap as usize + b) = best };
        }
        b += stride;
    }
    unsafe { pdl_launch() };
}

#[inline(always)]
fn sort_key(x: f32) -> u32 {
    let b = x.to_bits();
    if b & 0x8000_0000 != 0 { !b } else { b | 0x8000_0000 }
}

#[inline(always)]
unsafe fn atom_add_u32(p: *mut u32, v: u32) -> u32 {
    let r: u32;
    unsafe {
        ptx_asm!("atom.add.u32 %0, [%1], %2;", out("=r") r, in("l") p as u64, in("r") v, clobber("memory"));
    }
    r
}

const SEL_THREADS: usize = 1024;
/// Far blocks `sparse_select` handles (8192 x 64 = 512K keys).
pub const SEL_MAX_BLOCKS: usize = 8192;

/// Block list of KV head `blockIdx.x`: the `budget` far blocks with the
/// highest `score` (all of them when there are no more) followed by the
/// last `local` blocks, as tile indices in `list[kvh * list_cap ..]`, and
/// its length in `cnt[kvh]`. Radix select on the scores' order-preserving
/// bit patterns, 8 bits per pass. Grid: (kv_heads,), 1024 threads.
#[kernel]
pub unsafe fn sparse_select(
    list: *mut u32,
    cnt: *mut u32,
    list_cap: u32,
    score: *const f32,
    nblk_cap: u32,
    pos: *const i32,
    t_len: u32,
    local: u32,
    budget: u32,
    budget_frac: u32,
) {
    static mut KEYS: cuda_device::SharedArray<u32, SEL_MAX_BLOCKS> = cuda_device::SharedArray::UNINIT;
    static mut HIST: cuda_device::SharedArray<u32, 260> = cuda_device::SharedArray::UNINIT;
    let keys = unsafe { cuda_device::SharedArray::as_raw_mut_ptr(&raw mut KEYS) };
    let hist = unsafe { cuda_device::SharedArray::as_raw_mut_ptr(&raw mut HIST) };
    unsafe { pdl_wait() };
    let tid = thread::threadIdx_x() as usize;
    let kvh = thread::blockIdx_x() as usize;
    let pos0 = unsafe { ldg_i32(pos) } as usize;
    let p_last = pos0 + t_len as usize - 1;
    let tile_end = p_last / 64 + 1;
    let local = local as usize;
    let n_far0 = if tile_end > local { tile_end - local } else { 0 };
    let n_far = if n_far0 < SEL_MAX_BLOCKS { n_far0 } else { SEL_MAX_BLOCKS };
    // At least `budget_frac / 1024` of the far blocks.
    let bf = n_far * budget_frac as usize / 1024;
    let budget = if bf > budget as usize { bf } else { budget as usize };
    let out = unsafe { list.add(kvh * list_cap as usize) };
    if n_far <= budget {
        // Dense: every tile.
        let mut i = tid;
        while i < tile_end {
            unsafe { *out.add(i) = i as u32 };
            i += SEL_THREADS;
        }
        if tid == 0 {
            unsafe { *cnt.add(kvh) = tile_end as u32 };
        }
        unsafe { pdl_launch() };
        return;
    }
    let mut i = tid;
    while i < n_far {
        unsafe { *keys.add(i) = sort_key(*score.add(kvh * nblk_cap as usize + i)) };
        i += SEL_THREADS;
    }
    // hist[256] = prefix, hist[257] = still needed, hist[258] = taken.
    if tid == 0 {
        unsafe {
            *hist.add(256) = 0;
            *hist.add(257) = budget as u32;
            *hist.add(258) = 0;
            *hist.add(259) = 0;
        }
    }
    let mut mask = 0u32;
    let mut shift = 32u32;
    while shift > 0 {
        shift -= 8;
        if tid < 256 {
            unsafe { *hist.add(tid) = 0 };
        }
        thread::sync_threads();
        let prefix = unsafe { *hist.add(256) };
        let mut i = tid;
        while i < n_far {
            let k = unsafe { *keys.add(i) };
            if k & mask == prefix {
                unsafe { atom_add_u32(hist.add(((k >> shift) & 255) as usize), 1) };
            }
            i += SEL_THREADS;
        }
        thread::sync_threads();
        if tid < 32 {
            // Warp 0 finds the bin holding the `need`-th largest key: lane L
            // sums bins 255 - 8L - 7 ..= 255 - 8L, an inclusive scan over
            // lanes (descending bins), and the lane where it crosses `need`
            // walks its eight bins.
            let need = unsafe { *hist.add(257) };
            let top = 255 - 8 * tid;
            let mut own = 0u32;
            #[unroll]
            for j in 0..8usize {
                own += unsafe { *hist.add(top - j) };
            }
            let mut incl = own;
            let mut d = 1u32;
            while d < 32 {
                let up = warp::shuffle_up(incl, d);
                if tid as u32 >= d {
                    incl += up;
                }
                d *= 2;
            }
            let before = incl - own;
            if incl >= need && before < need {
                let mut left = need - before;
                let mut bin = top;
                let mut j = 0usize;
                while j < 8 {
                    let h = unsafe { *hist.add(top - j) };
                    bin = top - j;
                    if h >= left {
                        break;
                    }
                    left -= h;
                    j += 1;
                }
                unsafe {
                    *hist.add(256) = prefix | ((bin as u32) << shift);
                    *hist.add(257) = left;
                }
            }
        }
        thread::sync_threads();
        mask |= 255 << shift;
    }
    // Keys above the threshold, then `need` of the ones equal to it.
    let thr = unsafe { *hist.add(256) };
    let need_eq = unsafe { *hist.add(257) };
    let mut i = tid;
    while i < n_far {
        let k = unsafe { *keys.add(i) };
        if k > thr {
            let at = unsafe { atom_add_u32(hist.add(258), 1) };
            unsafe { *out.add(at as usize) = i as u32 };
        } else if k == thr {
            let e = unsafe { atom_add_u32(hist.add(259), 1) };
            if e < need_eq {
                let at = unsafe { atom_add_u32(hist.add(258), 1) };
                unsafe { *out.add(at as usize) = i as u32 };
            }
        }
        i += SEL_THREADS;
    }
    thread::sync_threads();
    let taken = unsafe { *hist.add(258) } as usize;
    // Local tiles (and any far tiles past SEL_MAX_BLOCKS are dropped).
    let mut j = tid;
    while j < tile_end - n_far0 {
        unsafe { *out.add(taken + j) = (n_far0 + j) as u32 };
        j += SEL_THREADS;
    }
    if tid == 0 {
        unsafe { *cnt.add(kvh) = (taken + tile_end - n_far0) as u32 };
    }
    unsafe { pdl_launch() };
}
