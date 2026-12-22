//! Muse-Glimmer decode / verify attention (GQA 16:1, 128-wide heads): `glm_attn_split_*` + `glm_attn_merge`
//! (host: `src/glimmer/attn.rs`, layouts: `src/glimmer/kv.rs`).
//!
//! One split CTA takes the 16 query heads that share KV head `kvh` for ONE token (the MMA's 16 rows), so K and V are
//! loaded once for the whole group. It visits the 64-key tiles `jt % splits == split` among those its token sees, in
//! ascending order; its four warps take interleaved 16-key blocks (`64 jt + 16 w ..`), each with its own online
//! softmax, merged in shared memory. Everything a row goes through (tiles, order, split, warp) is a function of the
//! token's absolute position, so its result does not depend on the block it is computed in.
//!
//! Per 16-key block: QK^T is two n8 key tiles x eight k16 steps, the k index permuted so lane `(g = lane / 4, c =
//! lane % 4)` takes channels `32 c .. 32 c + 32` of key `g` (64 contiguous f16 bytes, or 16 bytes of e2m1 pairs and
//! two e4m3 scales); PV is 16 MMAs, output channel `16 n + t` for tile `t`, column `n`, so lane `g` takes channels
//! `16 g .. 16 g + 16` of keys `2c, 2c+1, 2c+8, 2c+9` (one NVFP4 group each). NVFP4 values are rebuilt exactly in f16
//! (code x scale has at most 6 significant bits).
//!
//! Keys a token does not see get score -1e30 and P = 0, and their V is zeroed: those rows may hold stale NaN / inf.

use crate::attn::{LOG2E, NEG, RED_ACC, RED_LEN, WARPS, fmax, prmt};
use crate::gemv::{ldg_i32, ldg_nc_u8, ldg_v4, pdl_launch, pdl_wait};
use cuda_device::convert::{cvt_f16x2_f32, cvt_rn_satfinite_e4m3x2_f16x2, cvt_rn_satfinite_e4m3x2_f32};
use cuda_device::float::ex2_approx_f32;
use cuda_device::{device, kernel, launch_bounds, ptx_asm, thread, warp};

#[inline(always)]
unsafe fn ldnc_v4(p: *const u8) -> [u32; 4] {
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
unsafe fn ldnc_v2(p: *const u8) -> [u32; 2] {
    let (a, b): (u32, u32);
    unsafe {
        ptx_asm!("ld.global.nc.v2.u32 {%0, %1}, [%2];", out("=r") a, out("=r") b, in("l") p as u64);
    }
    [a, b]
}

#[inline(always)]
fn mul_f16x2(a: u32, b: u32) -> u32 {
    let r: u32;
    unsafe {
        ptx_asm!("mul.rn.f16x2 %0, %1, %2;", out("=r") r, in("r") a, in("r") b);
    }
    r
}

/// High bytes of the f16 values of four e2m1 codes (low 16 bits of `c`; the low bytes are 0).
#[inline(always)]
fn e2m1_hi(c: u32) -> u32 {
    // |v| = 0, .5, 1, 1.5 | 2, 3, 4, 6.
    let mag = prmt(0x3E3C_3800, 0x4644_4240, c & 0x7777);
    // A selector nibble with bit 3 set replicates the byte's sign: 0xFF, else 0x80.
    let s = prmt(0x8080_8080, 0x8080_8080, c & 0x8888);
    mag | ((s & 0x0101_0101) << 7)
}

/// Two e4m3 scale bytes as f16x2, subnormals included: the bits shifted into f16 position, times 256.
#[inline(always)]
fn e4m3x2(a: u32, b: u32) -> u32 {
    mul_f16x2((a << 7) | (b << 23), 0x5C00_5C00)
}

/// One 16-key block's bytes for this lane. f16: `k[tile]` 64 bytes, `v[key]` 32 bytes. NVFP4: `k[tile][0]` codes,
/// `ks[tile]` the two scales, `v[key][0][0..2]` codes, `vs` the scale bytes.
#[derive(Clone, Copy)]
struct Keys {
    k: [[[u32; 4]; 4]; 2],
    ks: [[u32; 2]; 2],
}

#[derive(Clone, Copy)]
struct Vals {
    v: [[[u32; 4]; 2]; 4],
    vs: [u32; 4],
}

/// Where the 16-key block's keys lie. A block of a draft tree (`src/glimmer/tree.rs`) has rows that share positions, so
/// the key at position `pos0 + d` of a query is the staging row `pos0 + map[d]` of its ancestor at depth `d` (the block's
/// rows are staged in row order). Positions before `pos0`, and past the block, are where they are. Only the address
/// changes: tiles, warps and summation order follow the position.
#[derive(Clone, Copy)]
struct Staged {
    first: usize,
    pos0: usize,
    /// `pos0 % rows`.
    base: usize,
    rows: usize,
    map: *const i32,
}

/// Ring row of key `k` of the block, whose contiguous rows start at `row`.
#[device]
unsafe fn key_row(row: usize, k: usize, s: Staged) -> usize {
    // No branches: cuda-oxide's passes take superlinear time in the blocks of the unrolled loads.
    let d = (s.first + k).wrapping_sub(s.pos0);
    let r = s.base + unsafe { ldg_i32(s.map.add(d & (TREE_ROWS - 1))) } as usize;
    let r = r - (s.rows & ((r >= s.rows) as usize).wrapping_neg());
    let tree = ((d < TREE_ROWS) as usize).wrapping_neg();
    (r & tree) | ((row + k) & !tree)
}

#[device]
unsafe fn load_k<const NV: bool>(kb: *const u8, sb: *const u8, row: usize, g: usize, c: usize, st: Staged) -> Keys {
    let mut r = Keys { k: [[[0; 4]; 4]; 2], ks: [[0; 2]; 2] };
    #[unroll]
    for nt in 0..2usize {
        let key = unsafe { key_row(row, 8 * nt + g, st) };
        if NV {
            r.k[nt][0] = unsafe { ldnc_v4(kb.add(key * 64 + 16 * c)) };
            let s = unsafe { sb.add(key * 8 + 2 * c) };
            r.ks[nt] = [unsafe { ldg_nc_u8(s) }, unsafe { ldg_nc_u8(s.add(1)) }];
        } else {
            #[unroll]
            for i in 0..4usize {
                r.k[nt][i] = unsafe { ldnc_v4(kb.add(key * 256 + 64 * c + 16 * i)) };
            }
        }
    }
    r
}

#[device]
unsafe fn load_v<const NV: bool>(vb: *const u8, sb: *const u8, row: usize, g: usize, c: usize, st: Staged) -> Vals {
    let mut r = Vals { v: [[[0; 4]; 2]; 4], vs: [0; 4] };
    #[unroll]
    for i in 0..4usize {
        let key = unsafe { key_row(row, (i / 2) * 8 + 2 * c + (i % 2), st) };
        if NV {
            let w = unsafe { ldnc_v2(vb.add(key * 64 + 8 * g)) };
            r.v[i][0][0] = w[0];
            r.v[i][0][1] = w[1];
            r.vs[i] = unsafe { ldg_nc_u8(sb.add(key * 8 + g)) };
        } else {
            r.v[i][0] = unsafe { ldnc_v4(vb.add(key * 256 + 32 * g)) };
            r.v[i][1] = unsafe { ldnc_v4(vb.add(key * 256 + 32 * g + 16)) };
        }
    }
    r
}

/// Key splits of a token at position `p`, at most `max`: short contexts don't pay for 64 near-empty CTAs. Position
/// only, so that a row's bits don't depend on its block.
#[inline(always)]
fn splits_at(p: usize, max: usize) -> usize {
    let s = if p < 4096 {
        16
    } else if p < 65536 {
        32
    } else {
        64
    };
    if s < max { s } else { max }
}

/// Rows of a block a draft tree can have.
pub const TREE_ROWS: usize = 16;

/// Position of block row `tok`: `pos0 + depth[tok]`. `tree` is `[TREE_ROWS]` depths then `[TREE_ROWS][TREE_ROWS]` maps;
/// a plain block has `depth[r] = r` and identity maps.
#[device]
unsafe fn row_pos(tree: *const i32, step: *const i32, tok: usize) -> usize {
    unsafe { ldg_i32(step) as usize + ldg_i32(tree.add(tok)) as usize }
}

/// Partials: `part[(t * 2 + kvh) * max_splits + split]` = `[16 rows, 130]` f32 (acc, m in log2 units, l).
pub const PART_ROW: usize = 130;

#[device]
unsafe fn split_body<const NV: bool>(
    red: *mut f32,
    part: *mut f32,
    q: *const u8,
    kv: *const u8,
    kvs: *const u8,
    step: *const i32,
    tree: *const i32,
    cache_rows: u32,
    window: u32,
    scale: f32,
) {
    let tid = thread::threadIdx_x() as usize;
    let wi = tid / 32;
    let lane = tid % 32;
    let g = lane / 4;
    let c = lane % 4;
    let tok = thread::blockIdx_x() as usize;
    let split = thread::blockIdx_y() as usize;
    let kvh = thread::blockIdx_z() as usize;
    let max_splits = thread::gridDim_y() as usize;
    let rows = cache_rows as usize;

    // PDL: the step words and rows before `pos0` were written by earlier steps; the queries and the block's own rows
    // come from the preceding kernels.
    let pos0 = unsafe { ldg_i32(step) } as usize;
    let p = unsafe { row_pos(tree, step, tok) };
    let map = unsafe { tree.add(TREE_ROWS + tok * TREE_ROWS) };
    let splits = splits_at(p, max_splits);
    if split >= splits {
        unsafe { pdl_launch() };
        return;
    }
    let win = window as usize;
    // Keys [lo, p] (window 0: all).
    let lo = if win > 0 && p + 1 > win { p + 1 - win } else { 0 };
    let t0 = lo / 64;
    let t_end = p / 64 + 1;
    // First tile >= t0 with tile % splits == split.
    let mut jt = t0 + (split + splits - t0 % splits) % splits;

    let rb = if NV { 64usize } else { 256 };
    let kb = unsafe { kv.add(kvh * rows * rb) };
    let vb = unsafe { kv.add((2 + kvh) * rows * rb) };
    let ksb = unsafe { kvs.add(kvh * rows * 8) };
    let vsb = unsafe { kvs.add((2 + kvh) * rows * 8) };
    let mut kr = Keys { k: [[[0; 4]; 4]; 2], ks: [[0; 2]; 2] };
    let mut vr = Vals { v: [[[0; 4]; 2]; 4], vs: [0; 4] };
    let first = jt * 64 + 16 * wi;
    let early = jt < t_end && first + 16 <= pos0;
    let mut st = Staged { first, pos0, base: pos0 % rows, rows, map };
    if early {
        kr = unsafe { load_k::<NV>(kb, ksb, first % rows, g, c, st) };
        vr = unsafe { load_v::<NV>(vb, vsb, first % rows, g, c, st) };
    }
    unsafe { pdl_wait() };
    if jt < t_end && !early {
        kr = unsafe { load_k::<NV>(kb, ksb, first % rows, g, c, st) };
        vr = unsafe { load_v::<NV>(vb, vsb, first % rows, g, c, st) };
    }

    // Q A fragments: rows g and g + 8, k-step j takes channels 32 c + 4 j + (0, 1 | 2, 3).
    let mut qa = [[0u32; 4]; 8];
    let mut wr = [[0u32; 16]; 2];
    #[unroll]
    for h in 0..2usize {
        let qp = unsafe { q.add(((tok * 32 + kvh * 16 + g + 8 * h) * 128 + 32 * c) * 2) };
        #[unroll]
        for i in 0..4usize {
            let a = unsafe { ldg_v4(qp.add(16 * i)) };
            wr[h][4 * i] = a[0];
            wr[h][4 * i + 1] = a[1];
            wr[h][4 * i + 2] = a[2];
            wr[h][4 * i + 3] = a[3];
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
    while jt < t_end {
        let key0 = jt * 64 + 16 * wi;
        // S = Q K^T.
        let mut s = [[0.0f32; 4]; 2];
        #[unroll]
        for nt in 0..2usize {
            let mut a = [0.0f32; 4];
            let mut sc = [0u32; 2];
            if NV {
                sc = [e4m3x2(kr.ks[nt][0], kr.ks[nt][0]), e4m3x2(kr.ks[nt][1], kr.ks[nt][1])];
            }
            #[unroll]
            for j in 0..8usize {
                let w = if NV {
                    // Channels 4 j ..+4: 16 bits of codes.
                    let h = e2m1_hi(kr.k[nt][0][j / 2] >> (16 * (j % 2)));
                    [
                        mul_f16x2(prmt(h, 0, 0x1404), sc[j / 4]),
                        mul_f16x2(prmt(h, 0, 0x3424), sc[j / 4]),
                    ]
                } else {
                    [kr.k[nt][j / 2][2 * (j % 2)], kr.k[nt][j / 2][2 * (j % 2) + 1]]
                };
                a = unsafe { cuda_device::wmma::mma_m16n8k16_f32_f16(a, qa[j], w) };
            }
            #[unroll]
            for e in 0..4usize {
                s[nt][e] = a[e] * sl;
            }
        }
        // The next block's keys into the freed registers.
        let next = (jt + splits) * 64 + 16 * wi;
        st.first = next;
        if jt + splits < t_end {
            kr = unsafe { load_k::<NV>(kb, ksb, next % rows, g, c, st) };
        }

        let mut valid = [[true; 2]; 2];
        if key0 < lo || key0 + 15 > p {
            #[unroll]
            for nt in 0..2usize {
                #[unroll]
                for e in 0..2usize {
                    let key = key0 + nt * 8 + 2 * c + e;
                    let v = key >= lo && key <= p;
                    valid[nt][e] = v;
                    if !v {
                        s[nt][e] = NEG;
                        s[nt][2 + e] = NEG;
                        vr.v[2 * nt + e] = [[0; 4]; 2];
                        vr.vs[2 * nt + e] = 0;
                    }
                }
            }
        }
        let mut alpha = [0.0f32; 2];
        #[unroll]
        for h in 0..2usize {
            let mut mx = fmax(fmax(s[0][2 * h], s[0][2 * h + 1]), fmax(s[1][2 * h], s[1][2 * h + 1]));
            mx = fmax(mx, warp::shuffle_xor_f32(mx, 1));
            mx = fmax(mx, warp::shuffle_xor_f32(mx, 2));
            let mn = fmax(m[h], mx);
            alpha[h] = ex2_approx_f32(m[h] - mn);
            m[h] = mn;
        }
        let mut pr = [[0.0f32; 4]; 2];
        #[unroll]
        for nt in 0..2usize {
            #[unroll]
            for e in 0..4usize {
                let pe = ex2_approx_f32(s[nt][e] - m[e / 2]);
                pr[nt][e] = if valid[nt][e % 2] { pe } else { 0.0 };
            }
        }
        #[unroll]
        for h in 0..2usize {
            l[h] = l[h] * alpha[h] + (pr[0][2 * h] + pr[0][2 * h + 1] + pr[1][2 * h] + pr[1][2 * h + 1]);
        }
        let pa = [
            cvt_f16x2_f32(pr[0][0], pr[0][1]),
            cvt_f16x2_f32(pr[0][2], pr[0][3]),
            cvt_f16x2_f32(pr[1][0], pr[1][1]),
            cvt_f16x2_f32(pr[1][2], pr[1][3]),
        ];
        // O += P V, channel 16 g + t of keys 2c, 2c+1 (b01) and 2c+8, 2c+9 (b23).
        let mut vsc = [0u32; 2];
        if NV {
            vsc = [e4m3x2(vr.vs[0], vr.vs[1]), e4m3x2(vr.vs[2], vr.vs[3])];
        }
        #[unroll]
        for t4 in 0..4usize {
            let mut h = [0u32; 4];
            if NV {
                #[unroll]
                for i in 0..4usize {
                    h[i] = e2m1_hi(vr.v[i][0][t4 / 2] >> (16 * (t4 % 2)));
                }
            }
            #[unroll]
            for i in 0..4usize {
                let t = 4 * t4 + i;
                let (b01, b23) = if NV {
                    // Bytes (0, h0[i], 0, h1[i]).
                    let sel = 0x4000u32 + 0x1010 * i as u32;
                    (
                        mul_f16x2(prmt(h[0], h[1], sel) & 0xFF00_FF00, vsc[0]),
                        mul_f16x2(prmt(h[2], h[3], sel) & 0xFF00_FF00, vsc[1]),
                    )
                } else {
                    let (half, word) = (t / 8, (t % 8) / 2);
                    let sel = if t % 2 == 0 { 0x5410u32 } else { 0x7632u32 };
                    (prmt(vr.v[0][half][word], vr.v[1][half][word], sel), prmt(vr.v[2][half][word], vr.v[3][half][word], sel))
                };
                let a = [o[t][0] * alpha[0], o[t][1] * alpha[0], o[t][2] * alpha[1], o[t][3] * alpha[1]];
                o[t] = unsafe { cuda_device::wmma::mma_m16n8k16_f32_f16(a, pa, [b01, b23]) };
            }
        }
        if jt + splits < t_end {
            vr = unsafe { load_v::<NV>(vb, vsb, next % rows, g, c, st) };
        }
        jt += splits;
    }
    unsafe { pdl_launch() };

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
            unsafe { *accw.add((g + 8 * h) * 128 + 16 * (2 * c + (e & 1)) + t) = o[t][e] * f[h] };
        }
    }
    thread::sync_threads();
    let out = unsafe { part.add(((tok * 2 + kvh) * max_splits + split) * 16 * PART_ROW) };
    let mut idx = tid;
    while idx < 16 * 128 {
        let mut sum = 0.0f32;
        #[unroll]
        for w in 0..WARPS {
            sum += unsafe { *red.add(w * 16 * 128 + idx) };
        }
        unsafe { *out.add(idx / 128 * PART_ROW + idx % 128) = sum };
        idx += WARPS * 32;
    }
    if tid < 16 {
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
        unsafe {
            *out.add(tid * PART_ROW + 128) = mm;
            *out.add(tid * PART_ROW + 129) = ll;
        }
    }
}

// ---------------------------------------------------------------------------
// FP8 variant of the NVFP4 split (`glm_attn_split_nvfp4_fp8`, lossy, `GROUT_GLIMMER_ATTN_STEP_FP8=1`).
//
// Same grid, partials, merge, visibility rules and draft-tree position map as above, with both products on e4m3 operands on the MXFP8 MMA
// (`m16n8k32`, twice the MACs per instruction of the f16 one). A key tile is 128 keys, a warp 32 of them.
// - S = Q K^T: Q (f16) and K (NVFP4 code x scale, exact in f16) rounded to e4m3, unit block scales (both are unit
//   RMS per head);
// - O += P V: P as `e4m3(256 P)` at the block scale 2^-8; V as `e4m3(v / 2^e)` with one scale `2^e` per 32 keys at
//   absolute positions and 16-channel group, from the largest NVFP4 scale of the keys the row sees.
// Every operand of a row is a function of the row's position alone, so the bits do not depend on the block.

/// e2m1 x e4m3 block scale, for 32 keys: codes of this lane's 32 channels of keys `8 nt + g`.
#[derive(Clone, Copy)]
struct Keys8 {
    k: [[u32; 4]; 4],
    ks: [[u32; 2]; 4],
}

/// Codes of channels `16 g .. 16 g + 16` of keys `8 nt + 2 c + e` (index `2 nt + e`) and their scale bytes.
#[derive(Clone, Copy)]
struct Vals8 {
    v: [[u32; 2]; 8],
    vs: [u32; 8],
}

#[device]
unsafe fn load_k8(kb: *const u8, sb: *const u8, row: usize, g: usize, c: usize, st: Staged) -> Keys8 {
    let mut r = Keys8 { k: [[0; 4]; 4], ks: [[0; 2]; 4] };
    #[unroll]
    for nt in 0..4usize {
        let key = unsafe { key_row(row, 8 * nt + g, st) };
        r.k[nt] = unsafe { ldnc_v4(kb.add(key * 64 + 16 * c)) };
        let s = unsafe { sb.add(key * 8 + 2 * c) };
        r.ks[nt] = [unsafe { ldg_nc_u8(s) }, unsafe { ldg_nc_u8(s.add(1)) }];
    }
    r
}

#[device]
unsafe fn load_v8(vb: *const u8, sb: *const u8, row: usize, g: usize, c: usize, st: Staged) -> Vals8 {
    let mut r = Vals8 { v: [[0; 2]; 8], vs: [0; 8] };
    #[unroll]
    for i in 0..8usize {
        let key = unsafe { key_row(row, 8 * (i / 2) + 2 * c + (i % 2), st) };
        r.v[i] = unsafe { ldnc_v2(vb.add(key * 64 + 8 * g)) };
        r.vs[i] = unsafe { ldg_nc_u8(sb.add(key * 8 + g)) };
    }
    r
}

/// The e4m3 bytes of the four values `code x sc` (`sc` f16x2 of equal halves) of the four e2m1 codes in `c`'s low 16
/// bits, in code order.
#[inline(always)]
fn e2m1_e4m3x4(c: u32, sc: u32) -> u32 {
    let h = e2m1_hi(c);
    let lo = cvt_rn_satfinite_e4m3x2_f16x2(mul_f16x2(prmt(h, 0, 0x1404), sc)) as u32;
    let hi = cvt_rn_satfinite_e4m3x2_f16x2(mul_f16x2(prmt(h, 0, 0x3424), sc)) as u32;
    lo | (hi << 16)
}

/// `c + (a sa) (b sb)` for e4m3 `a [16, 32]`, `b [32, 8]`, `sa` / `sb` e8m0 block scales replicated to all bytes.
#[inline(always)]
unsafe fn mma_mx8(c: [f32; 4], a: [u32; 4], b: [u32; 2], sa: u32, sb: u32) -> [f32; 4] {
    let (d0, d1, d2, d3): (f32, f32, f32, f32);
    unsafe {
        ptx_asm!(
            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};",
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
            in("r") sa,
            in("r") sb,
        );
    }
    [d0, d1, d2, d3]
}

/// e8m0 1.0 and 2^-8 in all four bytes.
const ONE_E8: u32 = 0x7F7F_7F7F;
const P_E8: u32 = 0x7777_7777;

#[device]
unsafe fn split_fp8_body(
    red: *mut f32,
    part: *mut f32,
    q: *const u8,
    kv: *const u8,
    kvs: *const u8,
    step: *const i32,
    tree: *const i32,
    cache_rows: u32,
    window: u32,
    scale: f32,
) {
    let tid = thread::threadIdx_x() as usize;
    let wi = tid / 32;
    let lane = tid % 32;
    let g = lane / 4;
    let c = lane % 4;
    let tok = thread::blockIdx_x() as usize;
    let split = thread::blockIdx_y() as usize;
    let kvh = thread::blockIdx_z() as usize;
    let max_splits = thread::gridDim_y() as usize;
    let rows = cache_rows as usize;

    let pos0 = unsafe { ldg_i32(step) } as usize;
    let p = unsafe { row_pos(tree, step, tok) };
    let map = unsafe { tree.add(TREE_ROWS + tok * TREE_ROWS) };
    let splits = splits_at(p, max_splits);
    if split >= splits {
        unsafe { pdl_launch() };
        return;
    }
    let win = window as usize;
    let lo = if win > 0 && p + 1 > win { p + 1 - win } else { 0 };
    let t0 = lo / 128;
    let t_end = p / 128 + 1;
    let mut jt = t0 + (split + splits - t0 % splits) % splits;

    let kb = unsafe { kv.add(kvh * rows * 64) };
    let vb = unsafe { kv.add((2 + kvh) * rows * 64) };
    let ksb = unsafe { kvs.add(kvh * rows * 8) };
    let vsb = unsafe { kvs.add((2 + kvh) * rows * 8) };
    // A warp's 32 keys may lie past the cache (the last tile): they are invisible, any rows will do.
    let at = |key: usize| if key < rows { key % rows } else { rows - 32 };
    let mut kr = Keys8 { k: [[0; 4]; 4], ks: [[0; 2]; 4] };
    let mut vr = Vals8 { v: [[0; 2]; 8], vs: [0; 8] };
    let first = jt * 128 + 32 * wi;
    let early = jt < t_end && first + 32 <= pos0;
    let mut st = Staged { first, pos0, base: pos0 % rows, rows, map };
    if early {
        kr = unsafe { load_k8(kb, ksb, at(first), g, c, st) };
        vr = unsafe { load_v8(vb, vsb, at(first), g, c, st) };
    }
    unsafe { pdl_wait() };
    if jt < t_end && !early {
        kr = unsafe { load_k8(kb, ksb, at(first), g, c, st) };
        vr = unsafe { load_v8(vb, vsb, at(first), g, c, st) };
    }

    // Q A fragments of the four k32 steps: rows g and g + 8, step j takes channels 32 c + 8 j + (0..4 | 4..8).
    let mut qa = [[0u32; 4]; 4];
    #[unroll]
    for h in 0..2usize {
        let qp = unsafe { q.add(((tok * 32 + kvh * 16 + g + 8 * h) * 128 + 32 * c) * 2) };
        let mut wr = [0u32; 16];
        #[unroll]
        for i in 0..4usize {
            let a = unsafe { ldg_v4(qp.add(16 * i)) };
            wr[4 * i] = a[0];
            wr[4 * i + 1] = a[1];
            wr[4 * i + 2] = a[2];
            wr[4 * i + 3] = a[3];
        }
        #[unroll]
        for j in 0..4usize {
            #[unroll]
            for half in 0..2usize {
                let w = 4 * j + 2 * half;
                let lo16 = cvt_rn_satfinite_e4m3x2_f16x2(wr[w]) as u32;
                let hi16 = cvt_rn_satfinite_e4m3x2_f16x2(wr[w + 1]) as u32;
                qa[j][2 * half + h] = lo16 | (hi16 << 16);
            }
        }
    }
    let sl = scale * LOG2E;

    let mut m = [NEG; 2];
    let mut l = [0.0f32; 2];
    let mut o = [[0.0f32; 4]; 16];
    while jt < t_end {
        let key0 = jt * 128 + 32 * wi;
        // S = Q K^T.
        let mut s = [[0.0f32; 4]; 4];
        #[unroll]
        for nt in 0..4usize {
            // 16 channels share a scale: words 0..4 and 4..8 of this lane's 32.
            let sc = [e4m3x2(kr.ks[nt][0], kr.ks[nt][0]), e4m3x2(kr.ks[nt][1], kr.ks[nt][1])];
            let mut w = [0u32; 8];
            #[unroll]
            for i in 0..8usize {
                w[i] = e2m1_e4m3x4(kr.k[nt][i / 2] >> (16 * (i % 2)), sc[i / 4]);
            }
            let mut a = [0.0f32; 4];
            #[unroll]
            for j in 0..4usize {
                a = unsafe { mma_mx8(a, qa[j], [w[2 * j], w[2 * j + 1]], ONE_E8, ONE_E8) };
            }
            #[unroll]
            for e in 0..4usize {
                s[nt][e] = a[e] * sl;
            }
        }
        let next = (jt + splits) * 128 + 32 * wi;
        st.first = next;
        if jt + splits < t_end {
            kr = unsafe { load_k8(kb, ksb, at(next), g, c, st) };
        }

        let mut valid = [[true; 2]; 4];
        if key0 < lo || key0 + 31 > p {
            #[unroll]
            for nt in 0..4usize {
                #[unroll]
                for e in 0..2usize {
                    let key = key0 + nt * 8 + 2 * c + e;
                    let v = key >= lo && key <= p;
                    valid[nt][e] = v;
                    if !v {
                        s[nt][e] = NEG;
                        s[nt][2 + e] = NEG;
                        vr.v[2 * nt + e] = [0; 2];
                        vr.vs[2 * nt + e] = 0;
                    }
                }
            }
        }
        let mut alpha = [0.0f32; 2];
        #[unroll]
        for h in 0..2usize {
            let mut mx = fmax(fmax(s[0][2 * h], s[0][2 * h + 1]), fmax(s[1][2 * h], s[1][2 * h + 1]));
            mx = fmax(mx, fmax(fmax(s[2][2 * h], s[2][2 * h + 1]), fmax(s[3][2 * h], s[3][2 * h + 1])));
            mx = fmax(mx, warp::shuffle_xor_f32(mx, 1));
            mx = fmax(mx, warp::shuffle_xor_f32(mx, 2));
            let mn = fmax(m[h], mx);
            alpha[h] = ex2_approx_f32(m[h] - mn);
            m[h] = mn;
        }
        let mut pr = [[0.0f32; 4]; 4];
        #[unroll]
        for nt in 0..4usize {
            #[unroll]
            for e in 0..4usize {
                let pe = ex2_approx_f32(s[nt][e] - m[e / 2]);
                pr[nt][e] = if valid[nt][e % 2] { pe } else { 0.0 };
            }
        }
        #[unroll]
        for h in 0..2usize {
            let mut ps = pr[0][2 * h] + pr[0][2 * h + 1] + pr[1][2 * h] + pr[1][2 * h + 1];
            ps += pr[2][2 * h] + pr[2][2 * h + 1] + pr[3][2 * h] + pr[3][2 * h + 1];
            l[h] = l[h] * alpha[h] + ps;
        }
        // A fragments of P: k positions of this lane are keys (2c, 2c + 1) of tiles 0, 1 | 2, 3.
        let p8 = |x: f32, y: f32| cvt_rn_satfinite_e4m3x2_f32(x * 256.0, y * 256.0) as u32;
        let pa = [
            p8(pr[0][0], pr[0][1]) | (p8(pr[1][0], pr[1][1]) << 16),
            p8(pr[0][2], pr[0][3]) | (p8(pr[1][2], pr[1][3]) << 16),
            p8(pr[2][0], pr[2][1]) | (p8(pr[3][0], pr[3][1]) << 16),
            p8(pr[2][2], pr[2][3]) | (p8(pr[3][2], pr[3][3]) << 16),
        ];
        // The V scale of this group and 32 keys: from the largest scale byte (e4m3 codes order like their values).
        let mut bmax = 0u32;
        #[unroll]
        for i in 0..8usize {
            bmax = if vr.vs[i] > bmax { vr.vs[i] } else { bmax };
        }
        let mut bf = bmax as f32;
        bf = fmax(bf, warp::shuffle_xor_f32(bf, 1));
        bf = fmax(bf, warp::shuffle_xor_f32(bf, 2));
        // `2^e`, e = floor(log2 smax) - 4 (e4m3: bias 7): every |v| / 2^e is at most 6 smax / 2^e < 448.
        let eb = bf as u32 >> 3;
        let vb8 = (eb + 116) * 0x0101_0101;
        // f16x2 of 2^-e = 2^(11 - eb).
        let inv = (26 - eb) << 10;
        let inv = inv | (inv << 16);
        let mut w = [[0u32; 4]; 8];
        #[unroll]
        for i in 0..8usize {
            let sc = mul_f16x2(e4m3x2(vr.vs[i], vr.vs[i]), inv);
            #[unroll]
            for u in 0..4usize {
                w[i][u] = e2m1_e4m3x4(vr.v[i][u / 2] >> (16 * (u % 2)), sc);
            }
        }
        // O += P V, channel 16 g + t: byte t % 4 of word t / 4 of each key, transposed over keys 0..4 and 4..8.
        #[unroll]
        for u in 0..4usize {
            let mut b = [[0u32; 4]; 2];
            #[unroll]
            for half in 0..2usize {
                let k = 4 * half;
                let (a0, a1) = (prmt(w[k][u], w[k + 1][u], 0x5140), prmt(w[k + 2][u], w[k + 3][u], 0x5140));
                let (a2, a3) = (prmt(w[k][u], w[k + 1][u], 0x7362), prmt(w[k + 2][u], w[k + 3][u], 0x7362));
                b[half] = [prmt(a0, a1, 0x5410), prmt(a0, a1, 0x7632), prmt(a2, a3, 0x5410), prmt(a2, a3, 0x7632)];
            }
            #[unroll]
            for i in 0..4usize {
                let t = 4 * u + i;
                let a = [o[t][0] * alpha[0], o[t][1] * alpha[0], o[t][2] * alpha[1], o[t][3] * alpha[1]];
                o[t] = unsafe { mma_mx8(a, pa, [b[0][i], b[1][i]], P_E8, vb8) };
            }
        }
        if jt + splits < t_end {
            vr = unsafe { load_v8(vb, vsb, at(next), g, c, st) };
        }
        jt += splits;
    }
    unsafe { pdl_launch() };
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
            unsafe { *accw.add((g + 8 * h) * 128 + 16 * (2 * c + (e & 1)) + t) = o[t][e] * f[h] };
        }
    }
    thread::sync_threads();
    let out = unsafe { part.add(((tok * 2 + kvh) * max_splits + split) * 16 * PART_ROW) };
    let mut idx = tid;
    while idx < 16 * 128 {
        let mut sum = 0.0f32;
        #[unroll]
        for w in 0..WARPS {
            sum += unsafe { *red.add(w * 16 * 128 + idx) };
        }
        unsafe { *out.add(idx / 128 * PART_ROW + idx % 128) = sum };
        idx += WARPS * 32;
    }
    if tid < 16 {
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
        unsafe {
            *out.add(tid * PART_ROW + 128) = mm;
            *out.add(tid * PART_ROW + 129) = ll;
        }
    }
}

/// f16 cache `[4, cache_rows, 128]` (key `p` at row `p % cache_rows`). Grid: (t, splits, 2), 128 threads.
#[kernel]
#[launch_bounds(128, 2)]
pub unsafe fn glm_attn_split_f16(
    part: *mut f32,
    q: *const u8,
    kv: *const u8,
    kvs: *const u8,
    step: *const i32,
    tree: *const i32,
    cache_rows: u32,
    window: u32,
    scale: f32,
) {
    static mut RED_F: cuda_device::SharedArray<f32, RED_LEN> = cuda_device::SharedArray::UNINIT;
    let red = unsafe { cuda_device::SharedArray::as_raw_mut_ptr(&raw mut RED_F) };
    unsafe { split_body::<false>(red, part, q, kv, kvs, step, tree, cache_rows, window, scale) }
}

/// NVFP4 cache: codes `kv` `[4, cache_rows, 64]`, scales `kvs` `[4, cache_rows, 8]`. Grid as the f16 kernel.
#[kernel]
#[launch_bounds(128, 2)]
pub unsafe fn glm_attn_split_nvfp4(
    part: *mut f32,
    q: *const u8,
    kv: *const u8,
    kvs: *const u8,
    step: *const i32,
    tree: *const i32,
    cache_rows: u32,
    window: u32,
    scale: f32,
) {
    static mut RED_N: cuda_device::SharedArray<f32, RED_LEN> = cuda_device::SharedArray::UNINIT;
    let red = unsafe { cuda_device::SharedArray::as_raw_mut_ptr(&raw mut RED_N) };
    unsafe { split_body::<true>(red, part, q, kv, kvs, step, tree, cache_rows, window, scale) }
}

/// Combines the splits of head `blockIdx.y` (4 heads per CTA, a warp each) of token `blockIdx.x` in split order, times
/// sigmoid(gate): f16 `out[t, 4096]`. `gate` points at the gate columns of row 0 of the fused projection (f32, row
/// stride `stride`). Grid: (t, 8), 128 threads.
#[kernel]
#[launch_bounds(128, 4)]
pub unsafe fn glm_attn_merge(out: *mut u8, part: *const f32, gate: *const u8, step: *const i32, tree: *const i32, stride: u32, max_splits: u32) {
    unsafe { pdl_wait() };
    let tid = thread::threadIdx_x() as usize;
    let lane = tid % 32;
    let tok = thread::blockIdx_x() as usize;
    let head = thread::blockIdx_y() as usize * 4 + tid / 32;
    let max_splits = max_splits as usize;
    let splits = splits_at(unsafe { row_pos(tree, step, tok) }, max_splits);
    let (kvh, row) = (head / 16, head % 16);
    let base = unsafe { part.add((tok * 2 + kvh) * max_splits * 16 * PART_ROW + row * PART_ROW) };
    // Each lane reads (m, l) of splits lane, lane + 32, ..: the row's maximum and sum.
    let mut mm = NEG;
    let mut s = lane;
    while s < splits {
        mm = fmax(mm, unsafe { *base.add(s * 16 * PART_ROW + 128) });
        s += 32;
    }
    #[unroll]
    for i in 0..5u32 {
        mm = fmax(mm, warp::shuffle_xor_f32(mm, 1 << i));
    }
    let mut ll = 0.0f32;
    let mut a = [0.0f32; 4];
    s = 0;
    while s < splits {
        let b = unsafe { base.add(s * 16 * PART_ROW) };
        let f = ex2_approx_f32(unsafe { *b.add(128) } - mm);
        ll += unsafe { *b.add(129) } * f;
        let w = unsafe { [*b.add(4 * lane), *b.add(4 * lane + 1), *b.add(4 * lane + 2), *b.add(4 * lane + 3)] };
        #[unroll]
        for i in 0..4usize {
            a[i] += w[i] * f;
        }
        s += 1;
    }
    let gw = unsafe { ldg_v4(gate.add((tok * stride as usize + head * 128 + 4 * lane) * 4)) };
    let inv = 1.0 / ll;
    let mut y = [0.0f32; 4];
    #[unroll]
    for i in 0..4usize {
        y[i] = a[i] * inv / (1.0 + ex2_approx_f32(-f32::from_bits(gw[i]) * LOG2E));
    }
    let op = unsafe { out.add(((tok * 32 + head) * 128 + 4 * lane) * 2) as *mut u32 };
    unsafe {
        *op = cvt_f16x2_f32(y[0], y[1]);
        *op.add(1) = cvt_f16x2_f32(y[2], y[3]);
        pdl_launch();
    }
}

/// Moves one cache row of position `src` to position `dst` in each plane of `table`: entry `(base, row bytes, rows)`
/// (a row lies at `base + (pos % rows) * row_bytes`; row bytes a multiple of 8, at most 256). The commit of a draft
/// sibling: its K / V rows go to their position (`src/glimmer/tree.rs`). Grid: (entries,), 32 threads.
#[kernel]
#[launch_bounds(32, 1)]
pub unsafe fn glm_kv_move(table: *const u64, src: u32, dst: u32) {
    let e = thread::blockIdx_x() as usize;
    let lane = thread::threadIdx_x() as usize;
    let (base, bytes, rows) = unsafe { (*table.add(3 * e), *table.add(3 * e + 1) as usize, *table.add(3 * e + 2)) };
    if lane * 8 < bytes {
        let at = |p: u32| (base as usize + (p as u64 % rows) as usize * bytes + lane * 8) as *mut u64;
        unsafe { core::ptr::write_volatile(at(dst), core::ptr::read_volatile(at(src))) };
    }
}

/// [`glm_attn_split_nvfp4`] with e4m3 operands (lossy; module section above). Same arguments and grid.
#[kernel]
#[launch_bounds(128, 2)]
pub unsafe fn glm_attn_split_nvfp4_fp8(
    part: *mut f32,
    q: *const u8,
    kv: *const u8,
    kvs: *const u8,
    step: *const i32,
    tree: *const i32,
    cache_rows: u32,
    window: u32,
    scale: f32,
) {
    static mut RED_8: cuda_device::SharedArray<f32, RED_LEN> = cuda_device::SharedArray::UNINIT;
    let red = unsafe { cuda_device::SharedArray::as_raw_mut_ptr(&raw mut RED_8) };
    unsafe { split_fp8_body(red, part, q, kv, kvs, step, tree, cache_rows, window, scale) }
}
