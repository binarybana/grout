//! `attn_decode_i8_mt`: `attn_decode_i8` (int8 KV, split-K flash decode) with
//! `mtc` 16-row tiles per CTA, so verify blocks of more than 5 tokens (more
//! than 16 rows of the GQA group) and the DSpark draft's 8-token block (24
//! rows) stream each key block from DRAM once instead of once per row tile.
//!
//! The CTA has `mtc` groups of four warps; group `wg` owns row tile
//! `blockIdx.x * mtc + wg`, and warp `w` of every group takes the same 16-key
//! blocks (`64 jt + 16 w`), each warp with its own online softmax exactly as
//! in `attn_decode_i8` (same per-row arithmetic). The groups load the key
//! blocks through L1 (`ld.global.nc`, allocating), so the twin warps of a
//! block read it from L1 / L2. The groups merge their warps' states one
//! after the other through the same shared buffer.
//!
//! Draft mode (`kend_off > 0`, the DSpark block's semantics as in
//! `attn_decode_f16`): every row sees keys `[0, p + kend_off)`, no bias,
//! partials in `draft_attn_merge`'s layout.

use crate::attn::{fmax, i8x2_f16x2, ldg_f32_rel, prmt, LN2, LOG2E, NEG, RED_ACC, RED_LEN, WARPS};
use crate::gemv::{ldg_i32, ldg_v4, pdl_launch, pdl_wait};
use cuda_device::convert::{cvt_f16x2_f32, cvt_f32x2_f16x2};
use cuda_device::float::ex2_approx_f32;
use cuda_device::{device, kernel, launch_bounds, ptx_asm, thread, warp};

#[inline(always)]
unsafe fn ldg_l1_v4(p: *const u8) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    unsafe {
        ptx_asm!(
            "ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];",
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
unsafe fn ldg_l1_v2(p: *const u8) -> [u32; 2] {
    let (a, b): (u32, u32);
    unsafe {
        ptx_asm!(
            "ld.global.nc.v2.u32 {%0, %1}, [%2];",
            out("=r") a,
            out("=r") b,
            in("l") p as u64,
        );
    }
    [a, b]
}

/// One 16-key block's cache bytes for this lane (`attn::Blk`'s layout).
#[derive(Clone, Copy)]
struct Blk {
    k: [[[u32; 4]; 2]; 2],
    v: [[[u32; 2]; 2]; 4],
    ks: [[u32; 2]; 2],
    vs: [[u32; 2]; 2],
}

#[inline(always)]
unsafe fn load_blk(k8: *const u8, ks: *const u8, v8: *const u8, vs: *const u8, key0: usize, g: usize, c: usize) -> Blk {
    let kb = unsafe { k8.add(key0 * 128) };
    let vb = unsafe { v8.add(key0 * 128) };
    let ksb = unsafe { ks.add(key0 * 4) };
    let vsb = unsafe { vs.add(key0 * 4) };
    let k = [
        [
            unsafe { ldg_l1_v4(kb.add(g * 128 + 16 * c)) },
            unsafe { ldg_l1_v4(kb.add(g * 128 + 64 + 16 * c)) },
        ],
        [
            unsafe { ldg_l1_v4(kb.add((8 + g) * 128 + 16 * c)) },
            unsafe { ldg_l1_v4(kb.add((8 + g) * 128 + 64 + 16 * c)) },
        ],
    ];
    let k0 = 2 * c;
    let v = [
        [unsafe { ldg_l1_v2(vb.add(k0 * 128 + 8 * g)) }, unsafe { ldg_l1_v2(vb.add(k0 * 128 + 64 + 8 * g)) }],
        [unsafe { ldg_l1_v2(vb.add((k0 + 1) * 128 + 8 * g)) }, unsafe { ldg_l1_v2(vb.add((k0 + 1) * 128 + 64 + 8 * g)) }],
        [unsafe { ldg_l1_v2(vb.add((k0 + 8) * 128 + 8 * g)) }, unsafe { ldg_l1_v2(vb.add((k0 + 8) * 128 + 64 + 8 * g)) }],
        [unsafe { ldg_l1_v2(vb.add((k0 + 9) * 128 + 8 * g)) }, unsafe { ldg_l1_v2(vb.add((k0 + 9) * 128 + 64 + 8 * g)) }],
    ];
    let ks = [unsafe { ldg_l1_v2(ksb.add(8 * c)) }, unsafe { ldg_l1_v2(ksb.add(32 + 8 * c)) }];
    let vs = [unsafe { ldg_l1_v2(vsb.add(8 * c)) }, unsafe { ldg_l1_v2(vsb.add(32 + 8 * c)) }];
    Blk { k, v, ks, vs }
}

#[device]
unsafe fn attn_i8_mt_body(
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
    kend_off: u32,
    mtc: u32,
) {
    let tid_all = thread::threadIdx_x() as usize;
    let wg = tid_all / (WARPS * 32);
    let tid = tid_all % (WARPS * 32);
    let wi = tid / 32;
    let lane = tid % 32;
    let g = lane / 4;
    let c = lane % 4;
    let mt = thread::blockIdx_x() as usize * mtc as usize + wg;
    let splits = thread::gridDim_y() as usize;
    let split = thread::blockIdx_y() as usize;
    let kvh = thread::blockIdx_z() as usize;
    let group = group as usize;
    let t_len_u = t_len as usize;
    let nh = num_heads as usize;
    let ext = rel_extent as i32;
    let draft = kend_off > 0;

    // PDL as in `attn_decode_i8`: cache rows before `pos0` may be read
    // before the wait.
    let pos0 = unsafe { ldg_i32(pos) };
    let p_last = if draft { pos0 + kend_off as i32 - 1 } else { pos0 + t_len as i32 - 1 };
    let n_tiles = (p_last / 64 + 1) as usize;
    let per0 = n_tiles.div_ceil(splits);
    let per = if per0 > min_tiles as usize { per0 } else { min_tiles as usize };
    let jt0 = split * per;
    let jt1 = if jt0 + per < n_tiles { jt0 + per } else { n_tiles };
    let nblk = if jt1 > jt0 { jt1 - jt0 } else { 0 };

    let head_base = kvh * rows_cap as usize;
    let k8h = unsafe { k8.add(head_base * 128) };
    let v8h = unsafe { v8.add(head_base * 128) };
    let ksh = unsafe { ks.add(head_base * 4) };
    let vsh = unsafe { vs.add(head_base * 4) };
    let mut cur = Blk { k: [[[0; 4]; 2]; 2], v: [[[0; 2]; 2]; 4], ks: [[0; 2]; 2], vs: [[0; 2]; 2] };
    let first = jt0 * 64 + 16 * wi;
    let early = nblk > 0 && (first + 16) as i32 <= pos0;
    if early {
        cur = unsafe { load_blk(k8h, ksh, v8h, vsh, first, g, c) };
    }
    unsafe { pdl_wait() };
    if nblk > 0 && !early {
        cur = unsafe { load_blk(k8h, ksh, v8h, vsh, first, g, c) };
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
        let key0 = (jt0 + i) * 64 + 16 * wi;
        let ni = if i + 1 < nblk { i + 1 } else { i };
        let nxt = unsafe { load_blk(k8h, ksh, v8h, vsh, (jt0 + ni) * 64 + 16 * wi, g, c) };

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

        let mut valid = [[true; 4]; 2];
        if draft {
            if key0 as i32 + 15 > p_last {
                #[unroll]
                for nt in 0..2usize {
                    #[unroll]
                    for e in 0..4usize {
                        let key = (key0 + nt * 8 + 2 * c + (e & 1)) as i32;
                        let v = key <= p_last;
                        valid[nt][e] = v;
                        if !v {
                            s[nt][e] = NEG;
                        }
                    }
                }
            }
        } else if key0 as i32 + 15 + ext > pos0 {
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

    // Merge: the groups take turns with the shared buffer (every thread
    // passes the same barriers).
    let mut l = l;
    #[unroll]
    for h in 0..2usize {
        l[h] += warp::shuffle_xor_f32(l[h], 1);
        l[h] += warp::shuffle_xor_f32(l[h], 2);
    }
    let ml = unsafe { red.add(RED_ACC) };
    let prow = kvh * splits + split;
    let bmp = bmp as usize;
    let mut gs = 0usize;
    while gs < mtc as usize {
        let mine = gs == wg;
        if mine && c == 0 {
            #[unroll]
            for h in 0..2usize {
                unsafe {
                    *ml.add((wi * 16 + g + 8 * h) * 2) = m[h];
                    *ml.add((wi * 16 + g + 8 * h) * 2 + 1) = l[h];
                }
            }
        }
        thread::sync_threads();
        if mine {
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
                    let ch = 64 * (t / 8) + 8 * n + t % 8;
                    unsafe { *accw.add((g + 8 * h) * 128 + ch) = o[t][e] * f[h] };
                }
            }
        }
        thread::sync_threads();
        if mine {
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
                    let (tk, hd) = (r / group, kvh * group + r % group);
                    if tk < 16 {
                        unsafe { *part_acc.add(((hd * splits + split) * 16 + tk) * 128 + idx % 128) = sum };
                    }
                } else if r < bmp {
                    unsafe { *part_acc.add((prow * bmp + r) * 128 + idx % 128) = sum };
                }
                idx += WARPS * 32;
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
                    let (tk, hd) = (r / group, kvh * group + r % group);
                    if tk < 16 {
                        unsafe {
                            *part_m.add((hd * 16 + tk) * splits + split) = mm * LN2;
                            *part_l.add((hd * 16 + tk) * splits + split) = ll;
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
        thread::sync_threads();
        gs += 1;
    }
}

/// Grid: (ceil(ceil(t_len * group / 16) / mtc), splits, kv_heads),
/// `128 * mtc` threads (`mtc` <= 2).
#[kernel]
#[launch_bounds(256, 1)]
pub unsafe fn attn_decode_i8_mt(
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
    kend_off: u32,
    mtc: u32,
) {
    static mut REDMT: cuda_device::SharedArray<f32, RED_LEN> = cuda_device::SharedArray::UNINIT;
    let red = unsafe { cuda_device::SharedArray::as_raw_mut_ptr(&raw mut REDMT) };
    unsafe {
        attn_i8_mt_body(
            red, part_acc, part_m, part_l, bmp, q, k8, ks, v8, vs, rows_cap, rel, pos, t_len, group, num_heads, rel_extent,
            min_tiles, scale, kend_off, mtc,
        )
    }
}
