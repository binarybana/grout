//! Glue kernels of the Glimmer text decoder (embedding gather + norm, sandwich norms, SwiGLU, NVFP4 activation
//! quantizer, logit softcap). Owner: CORE. The QK norm, RoPE and the attention output gate are in `attn.rs`.
//!
//! Arithmetic (REFERENCE.md §1): every norm is `x * rsqrt(mean(x^2) + eps)` in f32, times its weight (the `+1` of the
//! centered norms is folded in at load). Values are rounded to f16 only where a projection reads them.
//!
//! Tiles must have power-of-two sides, so the widths (6656 = 13 x 512, 19968 = 39 x 512) are walked in chunks of
//! `BC` columns. One CTA covers `BR` rows; rows past the live ones hold junk (callers pad buffers to `ROWS_PAD`).
//! A row's result never depends on other rows or on the row count.
//!
//! Row scales `rs [rows]` multiply a projection output before use: dynamic per-token activation scales of the W4A4
//! path (`quantize_rows`), ones otherwise (an exact identity).

use super::config::*;
use super::weights::NvLinear;
use anyhow::{Result, anyhow, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{f4e2m1fnx2, f8e4m3fn};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;

/// Row granularity every activation buffer is padded to (also what `attn::attention` asks for).
pub const ROWS_PAD: usize = 64;
/// Rows per CTA of the glue kernels.
pub const BR: usize = 8;
/// Columns per step.
pub const BC: usize = 512;

#[cutile::module]
pub mod glimmer_core_kernels {
    use cutile::core::*;

    /// `out[r] = e · rsqrt(mean(e²) + eps)`, `e = f32(f16(code · scale · g2))` of embedding row `ids[r]`
    /// (`NORM == 0`: `e` itself). Grid: (rows, 1, 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn glm_embed<const BC: i32, const BCP: i32, const BCS: i32, const NCH: i32, const NORM: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        ids: &Tensor<u32, { [-1] }>,
        codes: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        scales: &Tensor<f8e4m3fn, { [-1, -1] }>,
        g2: f32,
        inv_n: f32,
        eps: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        let idt: Tile<u32, { [1] }> = ids.partition(const_shape![1]).load([r]);
        let idi: Tile<i32, { [1] }> = bitcast(idt);
        let id: i32 = tile_to_scalar(idi.reshape(const_shape![]));
        let cp = codes.partition(const_shape![1, BCP]);
        let sp = scales.partition(const_shape![1, BCS]);
        let g: Tile<f32, { [BCS, 16] }> = broadcast_scalar(g2, const_shape![BCS, 16]);
        let mut inv: f32 = 1.0f32;
        if NORM == 1 {
            let mut ss: Tile<f32, { [1] }> = constant(0.0f32, const_shape![1]);
            for c in 0i32..NCH {
                let p: Tile<f4e2m1fnx2, { [1, BCP] }> = cp.load([id, c]);
                let u: Tile<f4e2m1fn, { [1, BC] }> = p.unpack(const_shape![1, BC]);
                let v: Tile<f32, { [1, BC] }> = convert_tile(u);
                let v2: Tile<f32, { [BCS, 16] }> = v.reshape(const_shape![BCS, 16]);
                let s8: Tile<f8e4m3fn, { [1, BCS] }> = sp.load([id, c]);
                let s: Tile<f32, { [1, BCS] }> = convert_tile(s8);
                let s2: Tile<f32, { [BCS, 1] }> = s.reshape(const_shape![BCS, 1]);
                let e: Tile<f32, { [BCS, 16] }> = (v2 * s2.broadcast(const_shape![BCS, 16])) * g;
                let e16: Tile<f16, { [BCS, 16] }> = convert_tile(e);
                let ef: Tile<f32, { [BCS, 16] }> = convert_tile(e16);
                let e1: Tile<f32, { [1, BC] }> = ef.reshape(const_shape![1, BC]);
                let part: Tile<f32, { [1] }> = reduce_sum(e1 * e1, 1i32);
                ss = ss + part;
            }
            let sss: f32 = tile_to_scalar(ss.reshape(const_shape![]));
            let ms: f32 = sss * inv_n + eps;
            let it: Tile<f32, { [] }> = rsqrt(scalar_to_tile(ms), ftz::Disabled);
            inv = tile_to_scalar(it);
        }
        let ib: Tile<f32, { [1, BC] }> = broadcast_scalar(inv, const_shape![1, BC]);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, BC]) };
        for c in 0i32..NCH {
            let p: Tile<f4e2m1fnx2, { [1, BCP] }> = cp.load([id, c]);
            let u: Tile<f4e2m1fn, { [1, BC] }> = p.unpack(const_shape![1, BC]);
            let v: Tile<f32, { [1, BC] }> = convert_tile(u);
            let v2: Tile<f32, { [BCS, 16] }> = v.reshape(const_shape![BCS, 16]);
            let s8: Tile<f8e4m3fn, { [1, BCS] }> = sp.load([id, c]);
            let s: Tile<f32, { [1, BCS] }> = convert_tile(s8);
            let s2: Tile<f32, { [BCS, 1] }> = s.reshape(const_shape![BCS, 1]);
            let e: Tile<f32, { [BCS, 16] }> = (v2 * s2.broadcast(const_shape![BCS, 16])) * g;
            let e16: Tile<f16, { [BCS, 16] }> = convert_tile(e);
            let ef: Tile<f32, { [BCS, 16] }> = convert_tile(e16);
            let e1: Tile<f32, { [1, BC] }> = ef.reshape(const_shape![1, BC]);
            op.store(e1 * ib, [r, c]);
        }
    }

    /// `out[r] = f16(w · (x[r] · rsqrt(mean(x[r]²) + eps)))`. Grid: (ceil(rows / BR), 1, 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn glm_rms_f16<const BR: i32, const BC: i32, const NCH: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        w: &Tensor<f32, { [-1] }>,
        inv_n: f32,
        eps: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        let xp = x.partition(const_shape![BR, BC]);
        let wp = w.partition(const_shape![BC]);
        let mut ss: Tile<f32, { [BR] }> = constant(0.0f32, const_shape![BR]);
        for c in 0i32..NCH {
            let v: Tile<f32, { [BR, BC] }> = xp.load([r, c]);
            let part: Tile<f32, { [BR] }> = reduce_sum(v * v, 1i32);
            ss = ss + part;
        }
        let nt: Tile<f32, { [BR] }> = broadcast_scalar(inv_n, const_shape![BR]);
        let et: Tile<f32, { [BR] }> = broadcast_scalar(eps, const_shape![BR]);
        let inv: Tile<f32, { [BR] }> = rsqrt(ss * nt + et, ftz::Disabled);
        let inv2: Tile<f32, { [BR, 1] }> = inv.reshape(const_shape![BR, 1]);
        let ib: Tile<f32, { [BR, BC] }> = inv2.broadcast(const_shape![BR, BC]);
        let mut op = unsafe { out.partition_full_mut(const_shape![BR, BC]) };
        for c in 0i32..NCH {
            let v: Tile<f32, { [BR, BC] }> = xp.load([r, c]);
            let wv: Tile<f32, { [BC] }> = wp.load([c]);
            let wv2: Tile<f32, { [1, BC] }> = wv.reshape(const_shape![1, BC]);
            let y: Tile<f32, { [BR, BC] }> = (v * ib) * wv2.broadcast(const_shape![BR, BC]);
            let y16: Tile<f16, { [BR, BC] }> = convert_tile(y);
            op.store(y16, [r, c]);
        }
    }

    /// Fused `post_norm -> residual add -> next pre_norm`:
    /// `h1 = h0 + w_post · R(rs·y, eps_post)`, `x = f16(w_pre · R(h1, eps_pre))`. `h0` and `h1` are different
    /// buffers (same-tensor load + store is a known cuTile hazard). Grid: (ceil(rows / BR), 1, 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn glm_post_add_pre<const BR: i32, const BC: i32, const NCH: i32>(
        h1: &Tensor<f32, { [-1, -1] }>,
        x: &Tensor<f16, { [-1, -1] }>,
        h0: &Tensor<f32, { [-1, -1] }>,
        y: &Tensor<f32, { [-1, -1] }>,
        rs: &Tensor<f32, { [-1] }>,
        w_post: &Tensor<f32, { [-1] }>,
        w_pre: &Tensor<f32, { [-1] }>,
        inv_n: f32,
        eps_post: f32,
        eps_pre: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        let yp = y.partition(const_shape![BR, BC]);
        let hp = h0.partition(const_shape![BR, BC]);
        let qp = w_post.partition(const_shape![BC]);
        let pp = w_pre.partition(const_shape![BC]);
        let rt: Tile<f32, { [BR] }> = rs.partition(const_shape![BR]).load([r]);
        let rt2: Tile<f32, { [BR, 1] }> = rt.reshape(const_shape![BR, 1]);
        let rb: Tile<f32, { [BR, BC] }> = rt2.broadcast(const_shape![BR, BC]);
        let nt: Tile<f32, { [BR] }> = broadcast_scalar(inv_n, const_shape![BR]);
        let e0: Tile<f32, { [BR] }> = broadcast_scalar(eps_post, const_shape![BR]);
        let e1: Tile<f32, { [BR] }> = broadcast_scalar(eps_pre, const_shape![BR]);
        let mut ss: Tile<f32, { [BR] }> = constant(0.0f32, const_shape![BR]);
        for c in 0i32..NCH {
            let v0: Tile<f32, { [BR, BC] }> = yp.load([r, c]);
            let v: Tile<f32, { [BR, BC] }> = v0 * rb;
            let part: Tile<f32, { [BR] }> = reduce_sum(v * v, 1i32);
            ss = ss + part;
        }
        let inv: Tile<f32, { [BR] }> = rsqrt(ss * nt + e0, ftz::Disabled);
        let inv2: Tile<f32, { [BR, 1] }> = inv.reshape(const_shape![BR, 1]);
        let ib: Tile<f32, { [BR, BC] }> = inv2.broadcast(const_shape![BR, BC]);
        let mut st: Tile<f32, { [BR] }> = constant(0.0f32, const_shape![BR]);
        let mut op = unsafe { h1.partition_full_mut(const_shape![BR, BC]) };
        for c in 0i32..NCH {
            let v0: Tile<f32, { [BR, BC] }> = yp.load([r, c]);
            let h: Tile<f32, { [BR, BC] }> = hp.load([r, c]);
            let wv: Tile<f32, { [BC] }> = qp.load([c]);
            let wv2: Tile<f32, { [1, BC] }> = wv.reshape(const_shape![1, BC]);
            let d: Tile<f32, { [BR, BC] }> = ((v0 * rb) * ib) * wv2.broadcast(const_shape![BR, BC]);
            let hn: Tile<f32, { [BR, BC] }> = h + d;
            let part: Tile<f32, { [BR] }> = reduce_sum(hn * hn, 1i32);
            st = st + part;
            op.store(hn, [r, c]);
        }
        let jnv: Tile<f32, { [BR] }> = rsqrt(st * nt + e1, ftz::Disabled);
        let jnv2: Tile<f32, { [BR, 1] }> = jnv.reshape(const_shape![BR, 1]);
        let jb: Tile<f32, { [BR, BC] }> = jnv2.broadcast(const_shape![BR, BC]);
        let mut xp = unsafe { x.partition_full_mut(const_shape![BR, BC]) };
        for c in 0i32..NCH {
            let v0: Tile<f32, { [BR, BC] }> = yp.load([r, c]);
            let h: Tile<f32, { [BR, BC] }> = hp.load([r, c]);
            let wv: Tile<f32, { [BC] }> = qp.load([c]);
            let wv2: Tile<f32, { [1, BC] }> = wv.reshape(const_shape![1, BC]);
            let d: Tile<f32, { [BR, BC] }> = ((v0 * rb) * ib) * wv2.broadcast(const_shape![BR, BC]);
            let hn: Tile<f32, { [BR, BC] }> = h + d;
            let pv: Tile<f32, { [BC] }> = pp.load([c]);
            let pv2: Tile<f32, { [1, BC] }> = pv.reshape(const_shape![1, BC]);
            let z: Tile<f32, { [BR, BC] }> = (hn * jb) * pv2.broadcast(const_shape![BR, BC]);
            let z16: Tile<f16, { [BR, BC] }> = convert_tile(z);
            xp.store(z16, [r, c]);
        }
    }

    /// `out[r, j] = f16(silu(g) · u)`, `g = rs[r] · gu[r, j]`, `u = rs[r] · gu[r, I + j]`, `I = NCH · BC`.
    /// Grid: (ceil(rows / BR), NCH, 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn glm_silu_mul<const BR: i32, const BC: i32, const NCH: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        gu: &Tensor<f32, { [-1, -1] }>,
        rs: &Tensor<f32, { [-1] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        let c: i32 = pid.1;
        let gp = gu.partition(const_shape![BR, BC]);
        let rt: Tile<f32, { [BR] }> = rs.partition(const_shape![BR]).load([r]);
        let rt2: Tile<f32, { [BR, 1] }> = rt.reshape(const_shape![BR, 1]);
        let rb: Tile<f32, { [BR, BC] }> = rt2.broadcast(const_shape![BR, BC]);
        let g0: Tile<f32, { [BR, BC] }> = gp.load([r, c]);
        let u0: Tile<f32, { [BR, BC] }> = gp.load([r, c + NCH]);
        let g: Tile<f32, { [BR, BC] }> = g0 * rb;
        let u: Tile<f32, { [BR, BC] }> = u0 * rb;
        let one: Tile<f32, { [BR, BC] }> = constant(1.0f32, const_shape![BR, BC]);
        let zero: Tile<f32, { [BR, BC] }> = constant(0.0f32, const_shape![BR, BC]);
        let e: Tile<f32, { [BR, BC] }> = exp(zero - g);
        let s: Tile<f32, { [BR, BC] }> = g / (one + e);
        let y16: Tile<f16, { [BR, BC] }> = convert_tile(s * u);
        let mut op = unsafe { out.partition_full_mut(const_shape![BR, BC]) };
        op.store(y16, [r, c]);
    }

    /// NVFP4 activation quantizer (REFERENCE.md §4): per row a global scale `s` (`DYN == 1`:
    /// `max(amax(row), 1e-12) / 2688`, else `s_static`), per 16 elements
    /// `S = e4m3(clamp(amax / (6 s), 2^-9, 448))`, codes `e2m1(x / (S s))` saturating at ±6.
    /// `rs_out[r] = s` for `DYN`, 1 otherwise (the caller folds `s_static` into the GEMM's alpha).
    /// Grid: (ceil(rows / BR), 1, 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn glm_quant_rows<const BR: i32, const BC: i32, const BCP: i32, const BCS: i32, const NCH: i32, const DYN: i32>(
        codes: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        scales: &Tensor<f8e4m3fn, { [-1, -1] }>,
        rs_out: &Tensor<f32, { [-1] }>,
        x: &Tensor<f16, { [-1, -1] }>,
        s_static: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r: i32 = pid.0;
        let xp = x.partition(const_shape![BR, BC]);
        let mut s: Tile<f32, { [BR] }> = broadcast_scalar(s_static, const_shape![BR]);
        let mut rs: Tile<f32, { [BR] }> = constant(1.0f32, const_shape![BR]);
        if DYN == 1 {
            let mut am: Tile<f32, { [BR] }> = constant(0.0f32, const_shape![BR]);
            for c in 0i32..NCH {
                let xh: Tile<f16, { [BR, BC] }> = xp.load([r, c]);
                let xf: Tile<f32, { [BR, BC] }> = convert_tile(xh);
                let m: Tile<f32, { [BR] }> = reduce_max(absf(xf), 1i32);
                am = max_tile(am, m);
            }
            let tiny: Tile<f32, { [BR] }> = constant(1.0e-12f32, const_shape![BR]);
            let den: Tile<f32, { [BR] }> = constant(2688.0f32, const_shape![BR]);
            s = max_tile(am, tiny) / den;
            rs = s;
        }
        let mut rp = unsafe { rs_out.partition_full_mut(const_shape![BR]) };
        rp.store(rs, [r]);
        let s2: Tile<f32, { [BR, 1] }> = s.reshape(const_shape![BR, 1]);
        let sb: Tile<f32, { [BR, BCS] }> = s2.broadcast(const_shape![BR, BCS]);
        let six: Tile<f32, { [BR, BCS] }> = constant(6.0f32, const_shape![BR, BCS]);
        let lo: Tile<f32, { [BR, BCS] }> = constant(0.001953125f32, const_shape![BR, BCS]);
        let hi: Tile<f32, { [BR, BCS] }> = constant(448.0f32, const_shape![BR, BCS]);
        let p6: Tile<f32, { [BR, BCS, 16] }> = constant(6.0f32, const_shape![BR, BCS, 16]);
        let n6: Tile<f32, { [BR, BCS, 16] }> = constant(-6.0f32, const_shape![BR, BCS, 16]);
        let d6: Tile<f32, { [BR, BCS] }> = six * sb;
        let mut cp = unsafe { codes.partition_full_mut(const_shape![BR, BCP]) };
        let mut sp = unsafe { scales.partition_full_mut(const_shape![BR, BCS]) };
        for c in 0i32..NCH {
            let xh: Tile<f16, { [BR, BC] }> = xp.load([r, c]);
            let xf: Tile<f32, { [BR, BC] }> = convert_tile(xh);
            let x3: Tile<f32, { [BR, BCS, 16] }> = xf.reshape(const_shape![BR, BCS, 16]);
            let am: Tile<f32, { [BR, BCS] }> = reduce_max(absf(x3), 2i32);
            let q: Tile<f32, { [BR, BCS] }> = min_tile(max_tile(am / d6, lo), hi);
            let s8: Tile<f8e4m3fn, { [BR, BCS] }> = convert_tile(q);
            let sf: Tile<f32, { [BR, BCS] }> = convert_tile(s8);
            let sc: Tile<f32, { [BR, BCS] }> = sf * sb;
            let sc3: Tile<f32, { [BR, BCS, 1] }> = sc.reshape(const_shape![BR, BCS, 1]);
            let v: Tile<f32, { [BR, BCS, 16] }> = x3 / sc3.broadcast(const_shape![BR, BCS, 16]);
            let a: Tile<f32, { [BR, BCS, 16] }> = min_tile(max_tile(v, n6), p6);
            let c4: Tile<f4e2m1fn, { [BR, BCS, 16] }> = convert_tile(a);
            let c2: Tile<f4e2m1fn, { [BR, BC] }> = c4.reshape(const_shape![BR, BC]);
            let pk: Tile<f4e2m1fnx2, { [BR, BCP] }> = c2.pack(const_shape![BR, BCP]);
            cp.store(pk, [r, c]);
            sp.store(s8, [r, c]);
        }
    }

    /// `out = cap · tanh(x · mult / cap)`, f32 `[rows, cols]`. Grid: (rows, cols / BC, 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn glm_softcap<const BC: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        x: &Tensor<f32, { [-1, -1] }>,
        mult: f32,
        cap: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let v: Tile<f32, { [1, BC] }> = x.partition(const_shape![1, BC]).load([pid.0, pid.1]);
        let m: Tile<f32, { [1, BC] }> = broadcast_scalar(mult, const_shape![1, BC]);
        let t: Tile<f32, { [1, BC] }> = broadcast_scalar(cap, const_shape![1, BC]);
        let y: Tile<f32, { [1, BC] }> = t * tanh((v * m) / t);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, BC]) };
        op.store(y, [pid.0, pid.1]);
    }
}

use glimmer_core_kernels::*;

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("glimmer kernel `{name}` failed: {e:?}")
}

fn dims<T: cutile::DType>(t: &Tensor<T>) -> Vec<usize> {
    t.shape().iter().map(|&d| d as usize).collect()
}

/// `t` is `[>= rows rounded up to the CTA tile, cols]`.
fn check<T: cutile::DType>(what: &str, t: &Tensor<T>, rows: usize, cols: usize) -> Result<()> {
    let d = dims(t);
    ensure!(d.len() == 2 && d[0] >= rows.next_multiple_of(BR) && d[1] == cols, "{what}: {d:?} for {rows} rows x {cols}");
    Ok(())
}

fn check_vec(what: &str, t: &Tensor<f32>, n: usize) -> Result<()> {
    ensure!(dims(t) == [n], "{what}: {:?}, want [{n}]", dims(t));
    Ok(())
}

fn rows_grid(t: usize) -> (u32, u32, u32) {
    (t.div_ceil(BR) as u32, 1, 1)
}

/// Embedding rows `ids[..t]` into `out [.., HIDDEN]`, through the weightless `embed_norm` unless `!norm` (the drafter
/// reads raw embeddings).
pub fn embed(ctx: &ExecutionContext, out: &Tensor<f32>, ids: &Tensor<u32>, w: &NvLinear, t: usize, norm: bool) -> Result<()> {
    let k = w.k;
    check("embed out", out, t, k)?;
    ensure!(dims(ids).len() == 1 && dims(ids)[0] >= t && k % BC == 0, "embed ids {:?} for {t}", dims(ids));
    let g2 = w.uniform_scale().ok_or_else(|| anyhow!("embed: several weight scales"))?;
    unsafe {
        glm_embed(out, ids, &w.w.codes, &w.w.scales, g2, 1.0f32 / k as f32, RMS_EPS)
            .generics(vec![BC.to_string(), (BC / 2).to_string(), (BC / 16).to_string(), (k / BC).to_string(), (norm as i32).to_string()])
            .grid((t as u32, 1, 1))
            .execute(ctx)
    }
    .map_err(kerr("glm_embed"))?;
    Ok(())
}

/// `out = f16(w · R(x, eps))` for `t` rows.
pub fn rms_f16(ctx: &ExecutionContext, out: &Tensor<f16>, x: &Tensor<f32>, w: &Tensor<f32>, eps: f32, t: usize) -> Result<()> {
    let h = dims(w)[0];
    check("rms x", x, t, h)?;
    check("rms out", out, t, h)?;
    unsafe {
        glm_rms_f16(out, x, w, 1.0f32 / h as f32, eps)
            .generics(vec![BR.to_string(), BC.to_string(), (h / BC).to_string()])
            .grid(rows_grid(t))
            .execute(ctx)
    }
    .map_err(kerr("glm_rms_f16"))?;
    Ok(())
}

/// `h1 = h0 + w_post · R(rs·y, POST_NORM_EPS)`, `x = f16(w_pre · R(h1, RMS_EPS))` for `t` rows.
#[allow(clippy::too_many_arguments)]
pub fn post_add_pre(
    ctx: &ExecutionContext,
    h1: &Tensor<f32>,
    x: &Tensor<f16>,
    h0: &Tensor<f32>,
    y: &Tensor<f32>,
    rs: &Tensor<f32>,
    w_post: &Tensor<f32>,
    w_pre: &Tensor<f32>,
    t: usize,
) -> Result<()> {
    let h = dims(w_post)[0];
    check_vec("w_pre", w_pre, h)?;
    for (n, a) in [("h1", h1), ("h0", h0), ("y", y)] {
        check(n, a, t, h)?;
    }
    check("x", x, t, h)?;
    ensure!(dims(rs)[0] >= t.next_multiple_of(BR), "row scales {:?} for {t} rows", dims(rs));
    ensure!(super::weights::dptr(h0) != super::weights::dptr(h1), "post_add_pre: h0 and h1 must be different buffers");
    unsafe {
        glm_post_add_pre(h1, x, h0, y, rs, w_post, w_pre, 1.0f32 / h as f32, POST_NORM_EPS, RMS_EPS)
            .generics(vec![BR.to_string(), BC.to_string(), (h / BC).to_string()])
            .grid(rows_grid(t))
            .execute(ctx)
    }
    .map_err(kerr("glm_post_add_pre"))?;
    Ok(())
}

/// SwiGLU: `out [.., I] = f16(silu(rs·gate) · (rs·up))` of `gu [.., 2I]`.
pub fn silu_mul(ctx: &ExecutionContext, out: &Tensor<f16>, gu: &Tensor<f32>, rs: &Tensor<f32>, t: usize) -> Result<()> {
    let i = dims(out)[1];
    check("silu out", out, t, i)?;
    check("silu gate|up", gu, t, 2 * i)?;
    ensure!(i % BC == 0, "silu: width {i}");
    unsafe {
        glm_silu_mul(out, gu, rs)
            .generics(vec![BR.to_string(), BC.to_string(), (i / BC).to_string()])
            .grid((t.div_ceil(BR) as u32, (i / BC) as u32, 1))
            .execute(ctx)
    }
    .map_err(kerr("glm_silu_mul"))?;
    Ok(())
}

/// NVFP4-quantizes `x [.., K]` (`t` rows). `input_scale: None` = dynamic per-token scales written to `rs`; `Some(s)` =
/// static, `rs` filled with ones (the GEMM's alpha carries `s`).
pub fn quantize_rows(
    ctx: &ExecutionContext,
    codes: &Tensor<f4e2m1fnx2>,
    scales: &Tensor<f8e4m3fn>,
    rs: &Tensor<f32>,
    x: &Tensor<f16>,
    input_scale: Option<f32>,
    t: usize,
) -> Result<()> {
    let k = dims(x)[1];
    check("quant x", x, t, k)?;
    check("quant codes", codes, t, k / 2)?;
    check("quant scales", scales, t, k / 16)?;
    unsafe {
        glm_quant_rows(codes, scales, rs, x, input_scale.unwrap_or(1.0))
            .generics(vec![
                BR.to_string(),
                BC.to_string(),
                (BC / 2).to_string(),
                (BC / 16).to_string(),
                (k / BC).to_string(),
                (input_scale.is_none() as i32).to_string(),
            ])
            .grid(rows_grid(t))
            .execute(ctx)
    }
    .map_err(kerr("glm_quant_rows"))?;
    Ok(())
}

/// `out = SOFTCAP · tanh(x · mult / SOFTCAP)` for `t` rows of `[t, VOCAB]`-shaped tensors (cols a multiple of 64).
pub fn softcap(ctx: &ExecutionContext, out: &Tensor<f32>, x: &Tensor<f32>, mult: f32, t: usize) -> Result<()> {
    const C: usize = 64;
    let (o, i) = (dims(out), dims(x));
    ensure!(o == i && o.len() == 2 && o[0] >= t && o[1] % C == 0, "softcap: {i:?} -> {o:?} for {t} rows");
    unsafe {
        glm_softcap(out, x, mult, SOFTCAP)
            .generics(vec![C.to_string()])
            .grid((t as u32, (o[1] / C) as u32, 1))
            .execute(ctx)
    }
    .map_err(kerr("glm_softcap"))?;
    Ok(())
}
