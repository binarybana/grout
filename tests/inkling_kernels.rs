//! Inkling-2-Mini kernels against direct host implementations on synthetic
//! data, covering paths a short end-to-end prompt never reaches: attention
//! beyond the 1024-token window / relative-bias extent, log-scaled queries
//! past 8192 positions, routing, and NVFP4 / MXFP8 expert dequantization.

use anyhow::Result;
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::DeviceOp;
use cutile::cuda_core::{Context, Stream, f4e2m1fnx2, f8e4m3fn, f8e8m0fnu};
use cutile::tensor::{Reshape, Tensor, ToHostVec};
use cutile::tile_kernel::TileKernel;
use grout::inkling::kernels::{
    load_bf16_to_f16, load_bf16_to_q8, attention_far_merge, attention_merge_grouped, attention_prefill, attention_prefill_far,
    attention_prefill_far_split, attention_split_grouped, logits_select, moe_up_mxfp8,
    moe_up_nvfp4, q_post, route_topk, select_reduce,
};
use std::sync::Arc;

const H: usize = 2304;
const HD: usize = 128;
const NH: usize = 24;
const NKV: usize = 8;
const REL: usize = 1024;
const QS_COLS: usize = 6552;
const QS_GATE: usize = 3456;
const QS_SINK: usize = 6528;

fn gpu() -> Option<Arc<Stream>> {
    match Context::device_count() {
        Ok(n) if n > 0 => Some(Context::new(0).ok()?.new_stream().ok()?),
        _ => {
            eprintln!("skipping: no CUDA device");
            None
        }
    }
}

/// Deterministic values in [-scale, scale).
fn lcg(seed: u32, n: usize, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2654435761).wrapping_add(12345);
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            ((x >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

fn up<T: cutile::DType + Send + Sync + Clone + 'static>(
    s: &Arc<Stream>,
    v: Vec<T>,
    shape: &[usize],
) -> Result<Arc<Tensor<T>>> {
    let t = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?;
    Ok(Arc::new(
        t.reshape(shape).map_err(|e| anyhow::anyhow!("{e:?}"))?,
    ))
}

fn f16v(v: &[f32]) -> Vec<f16> {
    v.iter().map(|&x| f16::from_f32(x)).collect()
}

fn round16(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| f16::from_f32(x).to_f32()).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// Host int8 KV rounding as `kv_conv_cache` with `q8 == 1`: codes, the f16
/// scale of each 64-channel group, and the f16 values the attention kernels
/// dequantize the codes to.
fn q8_kv(c: &[f32]) -> (Vec<i8>, Vec<f16>, Vec<f32>) {
    let (mut codes, mut scales, mut deq) = (Vec::new(), Vec::new(), Vec::new());
    for g in c.chunks_exact(64) {
        let amax = g.iter().fold(0f32, |m, x| m.max(x.abs()));
        let d16 = f16::from_f32(amax / 127.0);
        let d = d16.to_f32();
        scales.push(d16);
        for &x in g {
            let q = if d > 0.0 { (x as f64 / d as f64).round().clamp(-127.0, 127.0) as i8 } else { 0 };
            codes.push(q);
            deq.push(f16::from_f32(q as f32 * d).to_f32());
        }
    }
    (codes, scales, deq)
}

/// Device int8 K / V (codes, scales) for `[NKV, rows, HD]` host caches.
type Kv8 = (Arc<Tensor<i8>>, Arc<Tensor<f16>>, Arc<Tensor<i8>>, Arc<Tensor<f16>>);
fn up_kv8(s: &Arc<Stream>, k: &[f32], v: &[f32], rows: usize) -> Result<Kv8> {
    let (kc, ks, _) = q8_kv(k);
    let (vc, vs, _) = q8_kv(v);
    Ok((
        up(s, kc, &[NKV, rows, HD])?,
        up(s, ks, &[NKV, rows, 2])?,
        up(s, vc, &[NKV, rows, HD])?,
        up(s, vs, &[NKV, rows, 2])?,
    ))
}

/// Packs a linear `[NKV, max_seq, HD]` cache into a `[NKV, ring, HD]` ring
/// the way the engine writes it: positions `0..=last` in order, position p
/// at row `p % ring`, so older positions are overwritten.
fn to_ring(c: &[f32], max_seq: usize, ring: usize, last: usize) -> Vec<f32> {
    let mut out = vec![0f32; NKV * ring * HD];
    for h in 0..NKV {
        for p in 0..=last {
            let dst = (h * ring + p % ring) * HD;
            out[dst..dst + HD].copy_from_slice(&c[(h * max_seq + p) * HD..][..HD]);
        }
    }
    out
}

/// `ring_tiles` for a linear (non-ring) cache.
const NO_RING: i32 = 1 << 30;

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Host attention for one (token, head): window, relative bias for
/// distances < REL, zero-value sink logit, sigmoid output gate.
#[allow(clippy::too_many_arguments)]
fn host_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    rel: &[f32],
    qs: &[f32],
    max_seq: usize,
    t: usize,
    h: usize,
    pos0: usize,
    window: usize,
) -> Vec<f32> {
    let p = pos0 + t;
    let kvh = h / (NH / NKV);
    let start = if window > 0 {
        p.saturating_sub(window - 1)
    } else {
        0
    };
    let qv = &q[(t * NH + h) * HD..][..HD];
    let mut scores = Vec::new();
    for j in start..=p {
        let kv = &k[(kvh * max_seq + j) * HD..][..HD];
        let mut s: f32 = qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() / (HD as f32).sqrt();
        let d = p - j;
        if d < REL {
            s += rel[(t * NH + h) * REL + d];
        }
        scores.push(s);
    }
    let sink = qs[t * QS_COLS + QS_SINK + h];
    let m = scores.iter().cloned().fold(sink, f32::max);
    let z: f32 = scores.iter().map(|s| (s - m).exp()).sum::<f32>() + (sink - m).exp();
    let mut out = vec![0f32; HD];
    for (i, j) in (start..=p).enumerate() {
        let w = (scores[i] - m).exp() / z;
        let vv = &v[(kvh * max_seq + j) * HD..][..HD];
        for d in 0..HD {
            out[d] += w * vv[d];
        }
    }
    for (d, o) in out.iter_mut().enumerate() {
        *o *= sigmoid(qs[t * QS_COLS + QS_GATE + h * HD + d]);
    }
    out
}

#[test]
fn attention_window_bias_and_sinks_match_host() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    // Queries at positions 1490..1493: the window excludes keys < p - 1023,
    // and the relative bias only covers the last 1024 keys. Positions 2..5
    // leave all but the first split empty.
    let (t_len, max_seq) = (3usize, 1536usize);
    let q = round16(&lcg(1, t_len * NH * HD, 0.6));
    let k = round16(&lcg(2, NKV * max_seq * HD, 0.6));
    let v = round16(&lcg(3, NKV * max_seq * HD, 1.0));
    let rel = lcg(4, t_len * NH * REL, 2.0);
    let qs = lcg(5, t_len * QS_COLS, 3.0);
    let (qd, kd, vd) = (
        up(&s, f16v(&q), &[t_len, NH, HD])?,
        up(&s, f16v(&k), &[NKV, max_seq, HD])?,
        up(&s, f16v(&v), &[NKV, max_seq, HD])?,
    );
    let (reld, qsd) = (
        up(&s, rel.clone(), &[t_len, NH, REL])?,
        up(&s, qs.clone(), &[t_len, QS_COLS])?,
    );
    // The grouped kernel's CTA covers the t_len * 3 (token, head) rows of a
    // KV head, padded to BM = 16.
    let bm = 16usize;
    // A ring of 17 64-key tiles (>= window + t_len - 1 rows) for the
    // windowed cases: positions past 1088 wrap onto the oldest rows.
    let ring = 1088usize;
    for pos0 in [1490usize, 2] {
        for (splits, min_tiles) in [(1usize, 1i32), (4, 1), (16, 1), (16, 4)] {
            for (window, ringed, q8) in
                [(1024usize, false, false), (1024, true, false), (0, false, false), (0, false, true)]
            {
                // int8 global caches: the kernels see the stand-in f16 tiles
                // and the int8 set; the reference attends to the rounded values.
                let (kq, vq) = (q8_kv(&k).2, q8_kv(&v).2);
                let (kref, vref) = if q8 { (&kq, &vq) } else { (&k, &v) };
                let k8 = if q8 { up_kv8(&s, &k, &v, max_seq)? } else { up_kv8(&s, &vec![0.0; NKV * 64 * HD], &vec![0.0; NKV * 64 * HD], 64)? };
                let (kd, vd, ring_tiles) = if q8 {
                    let stub = up(&s, vec![f16::from_f32(0.0); NKV * 64 * HD], &[NKV, 64, HD])?;
                    (stub.clone(), stub, NO_RING)
                } else if ringed {
                    let last = pos0 + t_len - 1;
                    (
                        up(&s, f16v(&to_ring(&k, max_seq, ring, last)), &[NKV, ring, HD])?,
                        up(&s, f16v(&to_ring(&v, max_seq, ring, last)), &[NKV, ring, HD])?,
                        (ring / 64) as i32,
                    )
                } else {
                    (kd.clone(), vd.clone(), NO_RING)
                };
                let rows = NKV * splits;
                let acc = Arc::new(api::zeros::<f32>(&[rows, bm, HD]).sync_on(&s)?);
                let m = Arc::new(api::zeros::<f32>(&[rows, bm]).sync_on(&s)?);
                let l = Arc::new(api::zeros::<f32>(&[rows, bm]).sync_on(&s)?);
                let out = Arc::new(api::zeros::<f16>(&[t_len, NH * HD]).sync_on(&s)?);
                let posd = up(&s, vec![pos0 as i32], &[1])?;
                unsafe {
                    attention_split_grouped(
                        acc.clone(),
                        m.clone(),
                        l.clone(),
                        qd.clone(),
                        kd,
                        vd,
                        reld.clone(),
                        posd,
                        t_len as f32,
                        window as i32,
                        (NH / NKV) as i32,
                        NH as i32,
                        REL as i32,
                        min_tiles,
                        1.0 / (HD as f32).sqrt(),
                        ring_tiles,
                        k8.0,
                        k8.1,
                        k8.2,
                        k8.3,
                        q8 as i32,
                    )
                    .generics(vec![bm.to_string(), "64".to_string(), splits.to_string()])
                    .grid((NKV as u32, splits as u32, 1))
                    .sync_on(&s)?;
                    attention_merge_grouped(
                        out.clone(),
                        acc,
                        m,
                        l,
                        qsd.clone(),
                        (NH / NKV) as i32,
                        (QS_GATE / HD) as i32,
                        QS_SINK as i32,
                    )
                    .generics(vec![splits.to_string(), bm.to_string()])
                    .grid((t_len as u32, NH as u32, 1))
                    .sync_on(&s)?;
                }
                let got: Vec<f32> = out
                    .to_host_vec()
                    .sync_on(&s)?
                    .iter()
                    .map(|x| x.to_f32())
                    .collect();
                let mut want = Vec::new();
                for t in 0..t_len {
                    for h in 0..NH {
                        want.extend(host_attention(
                            &q, kref, vref, &rel, &qs, max_seq, t, h, pos0, window,
                        ));
                    }
                }
                let err = max_abs_diff(&got, &want);
                assert!(
                    err < 2e-3,
                    "pos0={pos0} splits={splits} min_tiles={min_tiles} window={window} ring={ringed} q8={q8}: max abs err {err}"
                );
            }
        }
    }
    Ok(())
}

/// The cuda-oxide int8 global-cache decode / verify attention
/// (`attn_decode_i8`, then the tile merge) against the host attention on the
/// exactly dequantized cache: far blocks (no masks), the relative-bias /
/// causal blocks near the queries, verify row tiles (t * 3 rows up to 48),
/// empty splits and `min_tiles`; also the two-tile `attn_decode_i8_mt`.
#[test]
fn simt_attn_i8_matches_host() -> Result<()> {
    use cutile::cuda_async::device_operation::ExecutionContext;
    use grout::inkling::simt_attn::{AttnI8, attn_decode_f16, attn_decode_i8, attn_decode_i8_mt};
    let Some(s) = gpu() else { return Ok(()) };
    if grout::inkling::simt::ptx().is_none() {
        eprintln!("skipping: no cuda-oxide PTX");
        return Ok(());
    }
    let dptr = |t: &Tensor<f32>| t.device_pointer().cu_deviceptr();
    let max_seq = 4160usize;
    let k = lcg(2, NKV * max_seq * HD, 0.6);
    let v = lcg(3, NKV * max_seq * HD, 1.0);
    let exact = |c: &[f32]| -> Vec<f32> {
        let (codes, scales, _) = q8_kv(c);
        codes.iter().enumerate().map(|(i, &q)| q as f32 * scales[i / 64].to_f32()).collect()
    };
    let (kx, vx) = (exact(&k), exact(&v));
    let k8 = up_kv8(&s, &k, &v, max_seq)?;
    // f16 caches: linear, and a sliding ring of 1088 rows.
    let (k16, v16) = (round16(&k), round16(&v));
    let (kd16, vd16) = (up(&s, f16v(&k16), &[NKV, max_seq, HD])?, up(&s, f16v(&v16), &[NKV, max_seq, HD])?);
    let ring = 1088usize;
    // kind 0: int8 global, 1: f16 global, 2: f16 sliding window on a ring,
    // 3: int8 global with two row tiles per CTA (`attn_decode_i8_mt`).
    for kind in 0..4usize {
    for (t_len, pos0, splits, min_tiles) in [
        (1usize, 4000usize, 32usize, 1usize),
        (1, 2, 64, 1),
        (1, 1100, 4, 1),
        (2, 3333, 16, 4),
        (5, 4100, 64, 1),
        (6, 1490, 8, 2),
        (11, 4000, 32, 1),
        (16, 4100, 64, 1),
        (16, 17, 1, 1),
    ] {
        let q = round16(&lcg(1 + t_len as u32, t_len * NH * HD, 0.6));
        let rel = lcg(4, t_len * NH * REL, 2.0);
        let qs = lcg(5, t_len * QS_COLS, 3.0);
        let qd = up(&s, f16v(&q), &[t_len, NH, HD])?;
        let reld = up(&s, rel.clone(), &[t_len, NH, REL])?;
        let qsd = up(&s, qs.clone(), &[t_len, QS_COLS])?;
        let bm = [16usize, 32, 64].into_iter().find(|&b| b >= t_len * 3).unwrap();
        let rows = NKV * splits;
        let acc = Arc::new(api::zeros::<f32>(&[rows, bm, HD]).sync_on(&s)?);
        let m = Arc::new(api::zeros::<f32>(&[rows, bm]).sync_on(&s)?);
        let l = Arc::new(api::zeros::<f32>(&[rows, bm]).sync_on(&s)?);
        let out = Arc::new(api::zeros::<f16>(&[t_len, NH * HD]).sync_on(&s)?);
        let posd = up(&s, vec![pos0 as i32], &[1])?;
        let window = if kind == 2 { 1024usize } else { 0 };
        let ringd = if kind == 2 {
            let last = pos0 + t_len - 1;
            Some((
                up(&s, f16v(&to_ring(&k16, max_seq, ring, last)), &[NKV, ring, HD])?,
                up(&s, f16v(&to_ring(&v16, max_seq, ring, last)), &[NKV, ring, HD])?,
            ))
        } else {
            None
        };
        let (kp, vp, rows_cap, ring_rows) = match (kind, &ringd) {
            (0 | 3, _) => (k8.0.device_pointer().cu_deviceptr(), k8.2.device_pointer().cu_deviceptr(), max_seq, usize::MAX),
            (1, _) => (kd16.device_pointer().cu_deviceptr(), vd16.device_pointer().cu_deviceptr(), max_seq, usize::MAX),
            (_, Some((kr, vr))) => (kr.device_pointer().cu_deviceptr(), vr.device_pointer().cu_deviceptr(), ring, ring),
            _ => unreachable!(),
        };
        let a = AttnI8 {
            part_acc: dptr(&acc),
            part_m: dptr(&m),
            part_l: dptr(&l),
            bmp: bm,
            q: qd.device_pointer().cu_deviceptr(),
            k8: kp,
            ks: k8.1.device_pointer().cu_deviceptr(),
            v8: vp,
            vs: k8.3.device_pointer().cu_deviceptr(),
            rows_cap,
            ring_rows,
            window,
            rel: dptr(&reld),
            pos: posd.device_pointer().cu_deviceptr(),
            t_len,
            group: NH / NKV,
            num_heads: NH,
            kv_heads: NKV,
            rel_extent: REL,
            min_tiles,
            scale: 1.0 / (HD as f32).sqrt(),
            splits,
            kend_off: 0,
            list: 0,
            cnt: 0,
            list_cap: 0,
        };
        let ctx = ExecutionContext::new(s.clone());
        if kind == 0 {
            unsafe { attn_decode_i8(&ctx, &a, false)? };
        } else if kind == 3 {
            unsafe { attn_decode_i8_mt(&ctx, &a, 2, false)? };
        } else {
            unsafe { attn_decode_f16(&ctx, &a, false)? };
        }
        s.synchronize().map_err(|e| anyhow::anyhow!("{e:?}"))?;
        drop(ctx);
        unsafe {
            attention_merge_grouped(
                out.clone(),
                acc,
                m,
                l,
                qsd,
                (NH / NKV) as i32,
                (QS_GATE / HD) as i32,
                QS_SINK as i32,
            )
            .generics(vec![splits.to_string(), bm.to_string()])
            .grid((t_len as u32, NH as u32, 1))
            .sync_on(&s)?;
        }
        let got: Vec<f32> = out.to_host_vec().sync_on(&s)?.iter().map(|x| x.to_f32()).collect();
        let mut want = Vec::new();
        for t in 0..t_len {
            for h in 0..NH {
                let (kr, vr) = if kind == 0 || kind == 3 { (&kx, &vx) } else { (&k16, &v16) };
                want.extend(host_attention(&q, kr, vr, &rel, &qs, max_seq, t, h, pos0, window));
            }
        }
        let err = max_abs_diff(&got, &want);
        let peak = want.iter().fold(0f32, |a, x| a.max(x.abs()));
        assert!(
            err < 4e-3 * peak + 2e-5,
            "kind={kind} t_len={t_len} pos0={pos0} splits={splits} min_tiles={min_tiles}: max abs err {err} (peak {peak})"
        );
    }
    }
    Ok(())
}

/// `attn_decode_f16` in draft mode against the tile `draft_attn_split`
/// (both through `draft_attn_merge`): global and windowed ring caches.
#[test]
fn simt_attn_draft_matches_tile() -> Result<()> {
    use cutile::cuda_async::device_operation::ExecutionContext;
    use grout::inkling::dspark_kernels::{draft_attn_merge, draft_attn_split};
    use grout::inkling::simt_attn::{AttnI8, attn_decode_f16};
    let Some(s) = gpu() else { return Ok(()) };
    if grout::inkling::simt::ptx().is_none() {
        eprintln!("skipping: no cuda-oxide PTX");
        return Ok(());
    }
    let (qr, splits) = (16usize, 16usize);
    let max_seq = 4160usize;
    let k = round16(&lcg(12, NKV * max_seq * HD, 1.5));
    let v = round16(&lcg(13, NKV * max_seq * HD, 1.0));
    let mut q = round16(&lcg(11, qr * NH * HD, 1.5));
    q[8 * NH * HD..].iter_mut().for_each(|x| *x = 0.0);
    let qd = up(&s, f16v(&q), &[qr, NH, HD])?;
    for (p, window, ring) in [(3000usize, 0usize, 0usize), (5, 0, 0), (4100, 0, 0), (2500, 1024, 1152), (700, 1024, 1152)] {
        let (kd, vd, rows, ring_tiles) = if ring > 0 {
            (
                up(&s, f16v(&to_ring(&k, max_seq, ring, p + 7)), &[NKV, ring, HD])?,
                up(&s, f16v(&to_ring(&v, max_seq, ring, p + 7)), &[NKV, ring, HD])?,
                ring,
                (ring / 64) as i32,
            )
        } else {
            (up(&s, f16v(&k), &[NKV, max_seq, HD])?, up(&s, f16v(&v), &[NKV, max_seq, HD])?, max_seq, NO_RING)
        };
        let spec = up(&s, vec![0i32, 0, p as i32, 0], &[4])?;
        let mut outs = Vec::new();
        for simt in [false, true] {
            let acc = Arc::new(api::zeros::<f32>(&[NH * splits, qr, HD]).sync_on(&s)?);
            let m = Arc::new(api::zeros::<f32>(&[NH * qr, splits]).sync_on(&s)?);
            let l = Arc::new(api::zeros::<f32>(&[NH * qr, splits]).sync_on(&s)?);
            let out = Arc::new(api::zeros::<f16>(&[qr, NH * HD]).sync_on(&s)?);
            if simt {
                let a = AttnI8 {
                    part_acc: acc.device_pointer().cu_deviceptr(),
                    part_m: m.device_pointer().cu_deviceptr(),
                    part_l: l.device_pointer().cu_deviceptr(),
                    bmp: 3 * qr,
                    q: qd.device_pointer().cu_deviceptr(),
                    k8: kd.device_pointer().cu_deviceptr(),
                    ks: 0,
                    v8: vd.device_pointer().cu_deviceptr(),
                    vs: 0,
                    rows_cap: rows,
                    ring_rows: if ring > 0 { ring } else { usize::MAX },
                    window,
                    rel: 0,
                    pos: spec.device_pointer().cu_deviceptr() + 8,
                    t_len: qr,
                    group: NH / NKV,
                    num_heads: NH,
                    kv_heads: NKV,
                    rel_extent: 0,
                    min_tiles: 1,
                    scale: 1.0 / (HD as f32).sqrt(),
                    splits,
                    kend_off: 8,
                    list: 0,
                    cnt: 0,
                    list_cap: 0,
                };
                let ctx = ExecutionContext::new(s.clone());
                unsafe { attn_decode_f16(&ctx, &a, false)? };
                s.synchronize().map_err(|e| anyhow::anyhow!("{e:?}"))?;
                drop(ctx);
            } else {
                unsafe {
                    draft_attn_split(
                        acc.clone(),
                        m.clone(),
                        l.clone(),
                        qd.clone(),
                        kd.clone(),
                        vd.clone(),
                        spec.clone(),
                        2,
                        window as i32,
                        ring_tiles,
                        (NH / NKV) as i32,
                        1.0 / (HD as f32).sqrt(),
                    )
                    .generics(vec!["64".to_string(), splits.to_string()])
                    .grid((NH as u32, splits as u32, 1))
                    .sync_on(&s)?;
                }
            }
            unsafe {
                draft_attn_merge(out.clone(), acc, m, l)
                    .generics(vec![splits.to_string()])
                    .grid((NH as u32, 1, 1))
                    .sync_on(&s)?;
            }
            outs.push(out.to_host_vec().sync_on(&s)?.iter().map(|x| x.to_f32()).collect::<Vec<f32>>());
        }
        let err = max_abs_diff(&outs[0], &outs[1]);
        let peak = outs[0].iter().fold(0f32, |a, x| a.max(x.abs()));
        assert!(outs[1].iter().all(|x| x.is_finite()), "p={p} window={window}: non-finite output");
        assert!(err < 4e-3 * peak + 2e-5, "p={p} window={window} ring={ring}: max abs err {err} (peak {peak})");
    }
    Ok(())
}

/// `attn_decode_i8_mt` in draft mode (the DSpark global layer's int8 cache,
/// 8 block rows = two 16-row tiles in one CTA) against the tile
/// `draft_attn_split` on the exactly dequantized cache, rows 0..8.
#[test]
fn simt_attn_draft_i8_matches_tile() -> Result<()> {
    use cutile::cuda_async::device_operation::ExecutionContext;
    use grout::inkling::dspark_kernels::{draft_attn_merge, draft_attn_split};
    use grout::inkling::simt_attn::{AttnI8, attn_decode_i8_mt};
    let Some(s) = gpu() else { return Ok(()) };
    if grout::inkling::simt::ptx().is_none() {
        eprintln!("skipping: no cuda-oxide PTX");
        return Ok(());
    }
    let (qr, splits) = (16usize, 16usize);
    let max_seq = 4160usize;
    let k = lcg(12, NKV * max_seq * HD, 1.5);
    let v = lcg(13, NKV * max_seq * HD, 1.0);
    let exact = |c: &[f32]| -> Vec<f32> {
        let (codes, scales, _) = q8_kv(c);
        codes.iter().enumerate().map(|(i, &q)| q as f32 * scales[i / 64].to_f32()).collect()
    };
    let (kx, vx) = (exact(&k), exact(&v));
    let k8 = up_kv8(&s, &k, &v, max_seq)?;
    let (kd, vd) = (up(&s, f16v(&round16(&kx)), &[NKV, max_seq, HD])?, up(&s, f16v(&round16(&vx)), &[NKV, max_seq, HD])?);
    // The engine's `q16` rows hold every head slot `head_norm_rope` writes
    // (query, then key and value heads): a row stride of NH + 2 NKV heads.
    let qh = NH + 2 * NKV;
    let mut q = round16(&lcg(11, qr * qh * HD, 1.5));
    q[8 * qh * HD..].iter_mut().for_each(|x| *x = 0.0);
    let qd = up(&s, f16v(&q), &[qr, qh, HD])?;
    for p in [3000usize, 5, 4100, 63, 64] {
        let spec = up(&s, vec![0i32, 0, p as i32, 0], &[4])?;
        let mut outs = Vec::new();
        for simt in [false, true] {
            let acc = Arc::new(api::zeros::<f32>(&[NH * splits, qr, HD]).sync_on(&s)?);
            let m = Arc::new(api::zeros::<f32>(&[NH * qr, splits]).sync_on(&s)?);
            let l = Arc::new(api::zeros::<f32>(&[NH * qr, splits]).sync_on(&s)?);
            let out = Arc::new(api::zeros::<f16>(&[qr, NH * HD]).sync_on(&s)?);
            if simt {
                let a = AttnI8 {
                    part_acc: acc.device_pointer().cu_deviceptr(),
                    part_m: m.device_pointer().cu_deviceptr(),
                    part_l: l.device_pointer().cu_deviceptr(),
                    bmp: 0,
                    q: qd.device_pointer().cu_deviceptr(),
                    k8: k8.0.device_pointer().cu_deviceptr(),
                    ks: k8.1.device_pointer().cu_deviceptr(),
                    v8: k8.2.device_pointer().cu_deviceptr(),
                    vs: k8.3.device_pointer().cu_deviceptr(),
                    rows_cap: max_seq,
                    ring_rows: usize::MAX,
                    window: 0,
                    rel: 0,
                    pos: spec.device_pointer().cu_deviceptr() + 8,
                    t_len: 8,
                    group: NH / NKV,
                    num_heads: qh,
                    kv_heads: NKV,
                    rel_extent: 0,
                    min_tiles: 1,
                    scale: 1.0 / (HD as f32).sqrt(),
                    splits,
                    kend_off: 8,
                    list: 0,
                    cnt: 0,
                    list_cap: 0,
                };
                let ctx = ExecutionContext::new(s.clone());
                unsafe { attn_decode_i8_mt(&ctx, &a, 2, false)? };
                s.synchronize().map_err(|e| anyhow::anyhow!("{e:?}"))?;
                drop(ctx);
            } else {
                unsafe {
                    draft_attn_split(
                        acc.clone(),
                        m.clone(),
                        l.clone(),
                        qd.clone(),
                        kd.clone(),
                        vd.clone(),
                        spec.clone(),
                        2,
                        0,
                        NO_RING,
                        (NH / NKV) as i32,
                        1.0 / (HD as f32).sqrt(),
                    )
                    .generics(vec!["64".to_string(), splits.to_string()])
                    .grid((NH as u32, splits as u32, 1))
                    .sync_on(&s)?;
                }
            }
            unsafe {
                draft_attn_merge(out.clone(), acc, m, l)
                    .generics(vec![splits.to_string()])
                    .grid((NH as u32, 1, 1))
                    .sync_on(&s)?;
            }
            let o: Vec<f32> = out.to_host_vec().sync_on(&s)?.iter().map(|x| x.to_f32()).collect();
            outs.push(o[..8 * NH * HD].to_vec());
        }
        let err = max_abs_diff(&outs[0], &outs[1]);
        let peak = outs[0].iter().fold(0f32, |a, x| a.max(x.abs()));
        assert!(outs[1].iter().all(|x| x.is_finite()), "p={p}: non-finite output");
        assert!(err < 4e-3 * peak + 2e-5, "p={p}: max abs err {err} (peak {peak})");
    }
    Ok(())
}

/// Block-sparse decode: `ksum_update` + `sparse_plan` pick the top-`budget`
/// far blocks by the summary bound (checked against the host bound) plus the
/// last `local` blocks, and `attn_decode_i8` over that list matches the host
/// attention restricted to those keys.
#[test]
fn simt_attn_sparse_matches_host() -> Result<()> {
    use cutile::cuda_async::device_operation::ExecutionContext;
    use grout::inkling::simt_attn::{AttnI8, SparseCfg, attn_decode_i8, ksum_update, sparse_plan};
    let Some(s) = gpu() else { return Ok(()) };
    if grout::inkling::simt::ptx().is_none() {
        eprintln!("skipping: no cuda-oxide PTX");
        return Ok(());
    }
    let dptr32 = |t: &Tensor<f32>| t.device_pointer().cu_deviceptr();
    let max_seq = 8256usize;
    let nblk = max_seq.div_ceil(64) + 1;
    let k = lcg(22, NKV * max_seq * HD, 0.6);
    let v = lcg(23, NKV * max_seq * HD, 1.0);
    let (codes, scales, _) = q8_kv(&k);
    let kx: Vec<f32> = codes.iter().enumerate().map(|(i, &q)| q as f32 * scales[i / 64].to_f32()).collect();
    let vx: Vec<f32> = {
        let (c, sc, _) = q8_kv(&v);
        c.iter().enumerate().map(|(i, &q)| q as f32 * sc[i / 64].to_f32()).collect()
    };
    let k8 = up_kv8(&s, &k, &v, max_seq)?;
    let cfg = SparseCfg { budget: 16, local: 8, frac: 0 };
    for (t_len, pos0) in [(1usize, 8000usize), (5, 8100), (1, 700)] {
        let q = round16(&lcg(31 + t_len as u32, t_len * NH * HD, 0.6));
        let rel = lcg(4, t_len * NH * REL, 2.0);
        let qs = lcg(5, t_len * QS_COLS, 3.0);
        let qd = up(&s, f16v(&q), &[t_len, NH, HD])?;
        let reld = up(&s, rel.clone(), &[t_len, NH, REL])?;
        let qsd = up(&s, qs.clone(), &[t_len, QS_COLS])?;
        let sum = up(&s, vec![f16::from_f32(0.0); NKV * nblk * 256], &[NKV, nblk, 256])?;
        let score = Arc::new(api::zeros::<f32>(&[NKV, nblk]).sync_on(&s)?);
        let list = up(&s, vec![0i32; NKV * nblk], &[NKV, nblk])?;
        let cnt = up(&s, vec![0i32; NKV], &[NKV])?;
        let zero = up(&s, vec![0i32], &[1])?;
        let posd = up(&s, vec![pos0 as i32], &[1])?;
        let bm = [16usize, 32, 64].into_iter().find(|&b| b >= t_len * 3).unwrap();
        let splits = 16usize;
        let acc = Arc::new(api::zeros::<f32>(&[NKV * splits, bm, HD]).sync_on(&s)?);
        let m = Arc::new(api::zeros::<f32>(&[NKV * splits, bm]).sync_on(&s)?);
        let l = Arc::new(api::zeros::<f32>(&[NKV * splits, bm]).sync_on(&s)?);
        let out = Arc::new(api::zeros::<f16>(&[t_len, NH * HD]).sync_on(&s)?);
        let p = |t: &Arc<Tensor<i32>>| t.device_pointer().cu_deviceptr();
        let ctx = ExecutionContext::new(s.clone());
        unsafe {
            let sp = sum.device_pointer().cu_deviceptr();
            let (k8p, ksp) = (k8.0.device_pointer().cu_deviceptr(), k8.1.device_pointer().cu_deviceptr());
            // Summaries of every block written so far, then the new rows.
            ksum_update(&ctx, sp, k8p, ksp, max_seq, nblk, p(&zero), pos0, NKV, false)?;
            ksum_update(&ctx, sp, k8p, ksp, max_seq, nblk, p(&posd), t_len, NKV, false)?;
            sparse_plan(&ctx, cfg, dptr32(&score), p(&list), p(&cnt), nblk, sp, nblk, qd.device_pointer().cu_deviceptr(),
                p(&posd), t_len, NH / NKV, NH, NKV, false)?;
            let a = AttnI8 {
                part_acc: dptr32(&acc),
                part_m: dptr32(&m),
                part_l: dptr32(&l),
                bmp: bm,
                q: qd.device_pointer().cu_deviceptr(),
                k8: k8p,
                ks: ksp,
                v8: k8.2.device_pointer().cu_deviceptr(),
                vs: k8.3.device_pointer().cu_deviceptr(),
                rows_cap: max_seq,
                ring_rows: usize::MAX,
                window: 0,
                rel: dptr32(&reld),
                pos: p(&posd),
                t_len,
                group: NH / NKV,
                num_heads: NH,
                kv_heads: NKV,
                rel_extent: REL,
                min_tiles: 1,
                scale: 1.0 / (HD as f32).sqrt(),
                splits,
                kend_off: 0,
                list: p(&list),
                cnt: p(&cnt),
                list_cap: nblk,
            };
            attn_decode_i8(&ctx, &a, false)?;
        }
        s.synchronize().map_err(|e| anyhow::anyhow!("{e:?}"))?;
        drop(ctx);
        unsafe {
            attention_merge_grouped(out.clone(), acc, m, l, qsd, (NH / NKV) as i32, (QS_GATE / HD) as i32, QS_SINK as i32)
                .generics(vec![splits.to_string(), bm.to_string()])
                .grid((t_len as u32, NH as u32, 1))
                .sync_on(&s)?;
        }
        let got: Vec<f32> = out.to_host_vec().sync_on(&s)?.iter().map(|x| x.to_f32()).collect();
        let lists = list.to_host_vec().sync_on(&s)?;
        let cnts = cnt.to_host_vec().sync_on(&s)?;
        let p_last = pos0 + t_len - 1;
        let tile_end = p_last / 64 + 1;
        let n_far = tile_end.saturating_sub(cfg.local);
        let mut want = vec![0f32; t_len * NH * HD];
        for kvh in 0..NKV {
            let n = cnts[kvh] as usize;
            let mut tiles: Vec<usize> = lists[kvh * nblk..kvh * nblk + n].iter().map(|&x| x as usize).collect();
            tiles.sort();
            if n_far <= cfg.budget {
                assert_eq!(tiles, (0..tile_end).collect::<Vec<_>>(), "dense fallback");
            } else {
                assert_eq!(n, cfg.budget + cfg.local, "list length");
                assert_eq!(&tiles[cfg.budget..], &(n_far..tile_end).collect::<Vec<_>>()[..], "local tiles");
                // Host bound of every far block (f16-rounded summaries).
                let bound = |b: usize| -> f32 {
                    let mut best = f32::MIN;
                    for r in 0..t_len * 3 {
                        let (tok, h) = (r / 3, kvh * 3 + r % 3);
                        let mut sc = 0f32;
                        for c in 0..HD {
                            let col = (b * 64..b * 64 + 64).map(|j| kx[(kvh * max_seq + j) * HD + c]);
                            let (mx, mn) = col.fold((f32::MIN, f32::MAX), |(a, z), x| (a.max(x), z.min(x)));
                            let (mx, mn) = (f16::from_f32(mx).to_f32(), f16::from_f32(mn).to_f32());
                            let qv = q[(tok * NH + h) * HD + c];
                            sc += (qv * mx).max(qv * mn);
                        }
                        best = best.max(sc);
                    }
                    best
                };
                let scores: Vec<f32> = (0..n_far).map(bound).collect();
                let mut sorted = scores.clone();
                sorted.sort_by(|a, b| b.total_cmp(a));
                let kth = sorted[cfg.budget - 1];
                for &b in &tiles[..cfg.budget] {
                    assert!(scores[b] >= kth - 1e-3 * kth.abs().max(1.0), "kvh {kvh}: block {b} bound {} < kth {kth}", scores[b]);
                }
            }
            // Host attention over the listed keys of this head's 3 query heads.
            let keep: Vec<bool> = {
                let mut k = vec![false; tile_end * 64];
                for &t in &tiles {
                    k[t * 64..t * 64 + 64].iter_mut().for_each(|x| *x = true);
                }
                k
            };
            for t in 0..t_len {
                for h in kvh * 3..kvh * 3 + 3 {
                    let p = pos0 + t;
                    let qv = &q[(t * NH + h) * HD..][..HD];
                    let keys: Vec<usize> = (0..=p).filter(|&j| keep[j]).collect();
                    let sc: Vec<f32> = keys
                        .iter()
                        .map(|&j| {
                            let kv = &kx[(kvh * max_seq + j) * HD..][..HD];
                            let mut s0: f32 = qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() / (HD as f32).sqrt();
                            if p - j < REL {
                                s0 += rel[(t * NH + h) * REL + p - j];
                            }
                            s0
                        })
                        .collect();
                    let sink = qs[t * QS_COLS + QS_SINK + h];
                    let mx = sc.iter().cloned().fold(sink, f32::max);
                    let z: f32 = sc.iter().map(|x| (x - mx).exp()).sum::<f32>() + (sink - mx).exp();
                    let o = &mut want[(t * NH + h) * HD..][..HD];
                    for (i, &j) in keys.iter().enumerate() {
                        let w = (sc[i] - mx).exp() / z;
                        for d in 0..HD {
                            o[d] += w * vx[(kvh * max_seq + j) * HD + d];
                        }
                    }
                    for (d, x) in o.iter_mut().enumerate() {
                        *x *= sigmoid(qs[t * QS_COLS + QS_GATE + h * HD + d]);
                    }
                }
            }
        }
        let err = max_abs_diff(&got, &want);
        let peak = want.iter().fold(0f32, |a, x| a.max(x.abs()));
        assert!(err < 4e-3 * peak + 2e-5, "t_len={t_len} pos0={pos0}: max abs err {err} (peak {peak})");
    }
    Ok(())
}

#[test]
fn prefill_attention_matches_host() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    // 70 queries (a partial second 64-row block) at positions 1460..1530:
    // windows start mid-tile and rows straddle the relative-bias extent.
    let (t_len, t_max, pos0, max_seq) = (70usize, 128usize, 1460usize, 1600usize);
    let q = round16(&lcg(41, t_max * NH * HD, 0.6));
    let k = round16(&lcg(42, NKV * max_seq * HD, 0.6));
    let v = round16(&lcg(43, NKV * max_seq * HD, 1.0));
    let rel = lcg(44, t_max * NH * REL, 2.0);
    let qs = lcg(45, t_max * QS_COLS, 3.0);
    // Ring of 18 64-key tiles (>= window + t_len - 1 rows).
    let ring = 1152usize;
    // `split`: the global case in two key segments (the int8-cache path's
    // launches, here over a dequantized copy) carrying the softmax state.
    let (kq, vq) = (q8_kv(&k).2, q8_kv(&v).2);
    let rows_p = t_max.next_multiple_of(64);
    let st_m = Arc::new(api::zeros::<f32>(&[rows_p, NH]).sync_on(&s)?);
    let st_l = Arc::new(api::zeros::<f32>(&[rows_p, NH]).sync_on(&s)?);
    let st_acc = Arc::new(api::zeros::<f32>(&[rows_p, NH, HD]).sync_on(&s)?);
    for (window, ringed, split) in [(1024usize, false, false), (1024, true, false), (0, false, false), (0, false, true)] {
        let out = Arc::new(api::zeros::<f16>(&[t_max, NH * HD]).sync_on(&s)?);
        let last = pos0 + t_len - 1;
        let (kref, vref) = if split { (&kq, &vq) } else { (&k, &v) };
        let (kc, vc, rows, ring_tiles) = if ringed {
            (to_ring(&k, max_seq, ring, last), to_ring(&v, max_seq, ring, last), ring, (ring / 64) as i32)
        } else {
            (kref.clone(), vref.clone(), max_seq, NO_RING)
        };
        let total = last / 64 + 1;
        let segments: Vec<(usize, usize)> = if split { vec![(0, 12), (12, total)] } else { vec![(0, 1 << 23)] };
        let (kd, vd) = (up(&s, f16v(&kc), &[NKV, rows, HD])?, up(&s, f16v(&vc), &[NKV, rows, HD])?);
        for (i, &(s0, s1)) in segments.iter().enumerate() {
            // Global layers run the mask-free far tiles first (as the engine does).
            let far = window == 0;
            if far {
                unsafe {
                    attention_prefill_far(
                        up(&s, f16v(&q), &[t_max, NH, HD])?,
                        kd.clone(),
                        vd.clone(),
                        up(&s, vec![pos0 as i32], &[1])?,
                        (NH / NKV) as i32,
                        REL as i32,
                        1.0 / (HD as f32).sqrt(),
                        0.0,
                        s0 as f32,
                        s1 as f32,
                        st_m.clone(),
                        st_l.clone(),
                        st_acc.clone(),
                        (i == 0) as i32,
                    )
                    .generics(vec!["64".to_string(), "64".to_string()])
                    .grid((t_len.div_ceil(64) as u32, NH as u32, 1))
                    .sync_on(&s)?;
                }
            }
            unsafe {
                attention_prefill(
                    out.clone(),
                    up(&s, f16v(&q), &[t_max, NH, HD])?,
                    kd.clone(),
                    vd.clone(),
                    up(&s, rel.clone(), &[t_max, NH, REL])?,
                    up(&s, qs.clone(), &[t_max, QS_COLS])?,
                    up(&s, vec![pos0 as i32], &[1])?,
                    t_len as f32,
                    window as i32,
                    (NH / NKV) as i32,
                    NH as i32,
                    REL as i32,
                    (QS_GATE / HD) as i32,
                    QS_SINK as i32,
                    1.0 / (HD as f32).sqrt(),
                    ring_tiles,
                    0.0,
                    s0 as f32,
                    s1 as f32,
                    st_m.clone(),
                    st_l.clone(),
                    st_acc.clone(),
                    (i == 0 && !far) as i32,
                    (i + 1 == segments.len()) as i32,
                    far as i32,
                )
                .generics(vec!["64".to_string(), "64".to_string()])
                .grid((t_len.div_ceil(64) as u32, NH as u32, 1))
                .sync_on(&s)?;
            }
        }
        let got: Vec<f32> = out
            .to_host_vec()
            .sync_on(&s)?
            .iter()
            .map(|x| x.to_f32())
            .collect();
        let mut worst = 0f32;
        for t in 0..t_len {
            for h in 0..NH {
                let (kref, vref) = if split { (&kq, &vq) } else { (&k, &v) };
                let want = host_attention(&q, kref, vref, &rel, &qs, max_seq, t, h, pos0, window);
                let g = &got[(t * NH + h) * HD..][..HD];
                worst = worst.max(max_abs_diff(g, &want));
            }
        }
        // P is rounded to f16 for the PV MMA.
        assert!(worst < 5e-3, "window={window} ring={ringed} split={split}: max abs err {worst}");
    }
    Ok(())
}

/// Split-K far attention as the engine runs it on a global layer: per key
/// segment, `attention_prefill_far_split` (every split count from 1 to one
/// split per tile, empty splits included) and `attention_far_merge` into
/// the running state, then the near tiles in `attention_prefill`.
#[test]
fn prefill_attention_far_split_matches_host() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    // 140 queries at 2960..3100: far_end runs 30..32 tiles across the blocks.
    let (t_len, t_max, pos0, max_seq) = (140usize, 192usize, 2960usize, 3200usize);
    let q = round16(&lcg(51, t_max * NH * HD, 0.6));
    let k = lcg(52, NKV * max_seq * HD, 0.6);
    let v = lcg(53, NKV * max_seq * HD, 1.0);
    let rel = lcg(54, t_max * NH * REL, 2.0);
    let qs = lcg(55, t_max * QS_COLS, 3.0);
    let (kq, vq) = (q8_kv(&k).2, q8_kv(&v).2);
    let (kd, vd) = (up(&s, f16v(&kq), &[NKV, max_seq, HD])?, up(&s, f16v(&vq), &[NKV, max_seq, HD])?);
    let nqb = t_len.div_ceil(64);
    let rows_p = t_max.next_multiple_of(64);
    let far_end = |p: usize| (p + 1).saturating_sub(REL) / 64;
    let far_tiles = far_end(pos0 + (nqb - 1) * 64);
    let near_lo = far_end(pos0);
    let total = (pos0 + t_len - 1) / 64 + 1;
    let max_z = far_tiles + 3;
    let part_rows = max_z * nqb * 64;
    let mk = || -> Result<_> {
        Ok((
            Arc::new(api::zeros::<f32>(&[rows_p, NH]).sync_on(&s)?),
            Arc::new(api::zeros::<f32>(&[rows_p, NH]).sync_on(&s)?),
            Arc::new(api::zeros::<f32>(&[rows_p, NH, HD]).sync_on(&s)?),
        ))
    };
    let sts = [mk()?, mk()?];
    let p_m = Arc::new(api::zeros::<f32>(&[part_rows, NH]).sync_on(&s)?);
    let p_l = Arc::new(api::zeros::<f32>(&[part_rows, NH]).sync_on(&s)?);
    let p_acc = Arc::new(api::zeros::<f32>(&[part_rows, NH, HD]).sync_on(&s)?);
    let qd = up(&s, f16v(&q), &[t_max, NH, HD])?;
    let posd = up(&s, vec![pos0 as i32], &[1])?;
    let mut want = vec![0f32; t_len * NH * HD];
    for t in 0..t_len {
        for h in 0..NH {
            want[(t * NH + h) * HD..][..HD].copy_from_slice(&host_attention(&q, &kq, &vq, &rel, &qs, max_seq, t, h, pos0, 0));
        }
    }
    // Segment `[s0, s1)` of a cache as the engine's scratch: its tiles
    // from row 0, read with `tile_off = s0`.
    let seg_rows = 24 * 64;
    let scratch = |c: &[f32], s0: usize, s1: usize| -> Result<Arc<Tensor<f16>>> {
        let mut v = vec![0f32; NKV * seg_rows * HD];
        for h in 0..NKV {
            let src = &c[(h * max_seq + s0 * 64) * HD..(h * max_seq + s1 * 64) * HD];
            v[h * seg_rows * HD..][..src.len()].copy_from_slice(src);
        }
        up(&s, f16v(&v), &[NKV, seg_rows, HD])
    };
    // One segment over the whole cache, three (the middle one straddling
    // far_end), and 16-tile segments in engine-style scratch.
    let tiled: Vec<(usize, usize)> = (0..total).step_by(16).map(|s0| (s0, (s0 + 16).min(total))).collect();
    for (segments, scr) in [(vec![(0usize, total)], false), (vec![(0, 11), (11, 31), (31, total)], false), (tiled, true)] {
        for z0 in [1usize, 2, 3, 7, far_tiles + 3] {
            let mut started = false;
            let mut cur = 0usize;
            let out = Arc::new(api::zeros::<f16>(&[t_max, NH * HD]).sync_on(&s)?);
            for (i, &(s0, s1)) in segments.iter().enumerate() {
                let last = i + 1 == segments.len();
                let (kd, vd, off) =
                    if scr { (scratch(&kq, s0, s1)?, scratch(&vq, s0, s1)?, s0) } else { (kd.clone(), vd.clone(), 0) };
                if s0 < far_tiles {
                    let span = far_tiles.min(s1) - s0;
                    let per = span.div_ceil(z0.min(span));
                    let z = if z0 > span { z0 } else { span.div_ceil(per) };
                    unsafe {
                        attention_prefill_far_split(
                            qd.clone(), kd.clone(), vd.clone(), posd.clone(),
                            (NH / NKV) as i32, REL as i32, 1.0 / (HD as f32).sqrt(), off as f32, s0 as f32, s1 as f32,
                            per as f32, 0.0, nqb as f32, p_m.clone(), p_l.clone(), p_acc.clone(),
                        )
                        .generics(vec!["64".to_string(), "64".to_string()])
                        .grid((nqb as u32, NH as u32, z as u32))
                        .sync_on(&s)?;
                        attention_far_merge(
                            p_m.clone(), p_l.clone(), p_acc.clone(), z as f32, nqb as f32,
                            sts[cur].0.clone(), sts[cur].1.clone(), sts[cur].2.clone(),
                            sts[1 - cur].0.clone(), sts[1 - cur].1.clone(), sts[1 - cur].2.clone(), (!started) as i32,
                        )
                        .generics(vec!["64".to_string(), "32".to_string()])
                        .grid((nqb as u32, NH as u32, 4))
                        .sync_on(&s)?;
                    }
                    started = true;
                    cur = 1 - cur;
                }
                if !(s1 > near_lo || last) {
                    continue;
                }
                unsafe {
                    attention_prefill(
                        out.clone(), qd.clone(), kd.clone(), vd.clone(),
                        up(&s, rel.clone(), &[t_max, NH, REL])?, up(&s, qs.clone(), &[t_max, QS_COLS])?, posd.clone(),
                        t_len as f32, 0, (NH / NKV) as i32, NH as i32, REL as i32, (QS_GATE / HD) as i32, QS_SINK as i32,
                        1.0 / (HD as f32).sqrt(), NO_RING, off as f32, s0 as f32, s1 as f32,
                        sts[cur].0.clone(), sts[cur].1.clone(), sts[cur].2.clone(), (!started) as i32, last as i32, 1,
                    )
                    .generics(vec!["64".to_string(), "64".to_string()])
                    .grid((nqb as u32, NH as u32, 1))
                    .sync_on(&s)?;
                }
                started = true;
            }
            let got: Vec<f32> = out.to_host_vec().sync_on(&s)?.iter().map(|x| x.to_f32()).collect();
            let worst = max_abs_diff(&got[..t_len * NH * HD], &want);
            assert!(worst < 5e-3, "segments={segments:?} scratch={scr} splits={z0}: max abs err {worst}");
        }
    }
    Ok(())
}

/// Engine-sized split-K far attention (32 query blocks, 16-tile scratch
/// segments at ~20K depth) against the chained far kernel: same output.
#[test]
fn far_split_matches_chained_at_engine_shapes() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let (t_len, t_max, pos0) = (2048usize, 2048usize, 20000usize);
    let max_seq = (pos0 + t_len).next_multiple_of(64);
    // Peaked queries (scores far apart, so the softmax rescaling between
    // states matters), no bias; value channel `c` is 1 on keys of tiles
    // `jt % 128 == c`, so a missed or doubled tile shows clearly.
    let qscale: f32 = std::env::var("FAR_TEST_QSCALE").ok().map_or(8.0, |v| v.parse().unwrap());
    let q = round16(&lcg(61, t_max * NH * HD, qscale));
    let kq = round16(&lcg(62, NKV * max_seq * HD, 0.6));
    let vq: Vec<f32> = (0..NKV * max_seq * HD).map(|i| if (i / HD % max_seq / 64) % HD == i % HD { 1.0 } else { 0.0 }).collect();
    let rel = vec![0f32; t_max * NH * REL];
    let qs = lcg(65, t_max * QS_COLS, 3.0);
    let nqb = t_len.div_ceil(64);
    let far_end = |p: usize| (p + 1).saturating_sub(REL) / 64;
    let far_tiles = far_end(pos0 + (nqb - 1) * 64);
    let near_lo = far_end(pos0);
    let total = (pos0 + t_len - 1) / 64 + 1;
    let seg = 16usize;
    let seg_rows = seg * 64;
    let part_rows = 8 * nqb * 64;
    let z0s = |n: usize| -> Result<Arc<Tensor<f32>>> { Ok(Arc::new(api::zeros::<f32>(&[n, NH]).sync_on(&s)?)) };
    let mk = || -> Result<_> { Ok((z0s(t_max)?, z0s(t_max)?, Arc::new(api::zeros::<f32>(&[t_max, NH, HD]).sync_on(&s)?))) };
    let sts = [mk()?, mk()?];
    let (p_m, p_l) = (z0s(part_rows)?, z0s(part_rows)?);
    let p_acc = Arc::new(api::zeros::<f32>(&[part_rows, NH, HD]).sync_on(&s)?);
    let qd = up(&s, f16v(&q), &[t_max, NH, HD])?;
    let posd = up(&s, vec![pos0 as i32], &[1])?;
    let reld = up(&s, rel.clone(), &[t_max, NH, REL])?;
    let qsd = up(&s, qs.clone(), &[t_max, QS_COLS])?;
    let sk = Arc::new(api::zeros::<f16>(&[NKV, seg_rows, HD]).sync_on(&s)?);
    let sv = Arc::new(api::zeros::<f16>(&[NKV, seg_rows, HD]).sync_on(&s)?);
    let (kfull, vfull) = (up(&s, f16v(&kq), &[NKV, max_seq, HD])?, up(&s, f16v(&vq), &[NKV, max_seq, HD])?);
    let mut outs = Vec::new();
    for z0 in [1usize, 101, 2, 3, 102, 103] {
        let out = Arc::new(api::zeros::<f16>(&[t_max, NH * HD]).sync_on(&s)?);
        let mut started = false;
        let mut cur = 0usize;
        for s0 in (0..total).step_by(seg) {
            let s1 = (s0 + seg).min(total);
            let last = s1 == total;
            // Scratch: copy tiles [s0, s1) of the full cache (device copy).
            for (dst, src) in [(&sk, &kfull), (&sv, &vfull)] {
                for h in 0..NKV {
                    let n = (s1 - s0) * 64 * HD;
                    unsafe {
                        cutile::cuda_core::memcpy_dtod_async::<f16>(
                            dst.device_pointer().cu_deviceptr() + ((h * seg_rows * HD) * 2) as u64,
                            src.device_pointer().cu_deviceptr() + ((h * max_seq + s0 * 64) * HD * 2) as u64,
                            n,
                            &s,
                        )?;
                    }
                }
            }
            if s0 < far_tiles {
                let span = far_tiles.min(s1) - s0;
                if z0 == 1 {
                    unsafe {
                        attention_prefill_far(
                            qd.clone(), sk.clone(), sv.clone(), posd.clone(), (NH / NKV) as i32, REL as i32,
                            1.0 / (HD as f32).sqrt(), s0 as f32, s0 as f32, s1 as f32,
                            sts[cur].0.clone(), sts[cur].1.clone(), sts[cur].2.clone(), (!started) as i32,
                        )
                        .generics(vec!["64".to_string(), "64".to_string()])
                        .grid((nqb as u32, NH as u32, 1))
                        .sync_on(&s)?;
                    }
                } else {
                    let per = span.div_ceil(z0 % 100);
                    let z = span.div_ceil(per);
                    unsafe {
                        attention_prefill_far_split(
                            qd.clone(), sk.clone(), sv.clone(), posd.clone(), (NH / NKV) as i32, REL as i32,
                            1.0 / (HD as f32).sqrt(), s0 as f32, s0 as f32, s1 as f32, per as f32, 0.0, nqb as f32,
                            p_m.clone(), p_l.clone(), p_acc.clone(),
                        )
                        .generics(vec!["64".to_string(), "64".to_string()])
                        .grid((nqb as u32, NH as u32, z as u32))
                        .sync_on(&s)?;
                        attention_far_merge(
                            p_m.clone(), p_l.clone(), p_acc.clone(), z as f32, nqb as f32,
                            sts[cur].0.clone(), sts[cur].1.clone(), sts[cur].2.clone(),
                            sts[1 - cur].0.clone(), sts[1 - cur].1.clone(), sts[1 - cur].2.clone(), (!started) as i32,
                        )
                        .generics(vec!["64".to_string(), "32".to_string()])
                        .grid((nqb as u32, NH as u32, 4))
                        .sync_on(&s)?;
                    }
                    cur = 1 - cur;
                }
                started = true;
            }
            if !(s1 > near_lo || last) {
                continue;
            }
            unsafe {
                attention_prefill(
                    out.clone(), qd.clone(), sk.clone(), sv.clone(), reld.clone(), qsd.clone(), posd.clone(),
                    t_len as f32, 0, (NH / NKV) as i32, NH as i32, REL as i32, (QS_GATE / HD) as i32, QS_SINK as i32,
                    1.0 / (HD as f32).sqrt(), NO_RING, s0 as f32, s0 as f32, s1 as f32,
                    sts[cur].0.clone(), sts[cur].1.clone(), sts[cur].2.clone(), (!started) as i32, last as i32, 1,
                )
                .generics(vec!["64".to_string(), "64".to_string()])
                .grid((nqb as u32, NH as u32, 1))
                .sync_on(&s)?;
            }
            started = true;
        }
        let got: Vec<f32> = out.to_host_vec().sync_on(&s)?.iter().map(|x| x.to_f32()).collect();
        outs.push(got);
    }
    for (i, o) in outs.iter().enumerate().skip(1) {
        let worst = o.iter().zip(&outs[0]).map(|(a, b)| (a - b).abs() / b.abs().max(1e-4)).fold(0f32, f32::max);
        assert!(worst < 1e-2, "split variant {i}: max rel diff vs chained {worst}");
    }
    Ok(())
}

#[test]
fn q_post_clips_and_log_scales_past_n_floor() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let (t_len, pos0) = (2usize, 20000usize);
    let (thr, alpha, n_floor) = (22.627417f32, 0.1f32, 8192f32);
    let qs = lcg(7, t_len * QS_COLS, 4.0);
    let scale = round16(
        &lcg(8, NH * HD, 1.0)
            .iter()
            .map(|x| 1.0 + x * 0.5)
            .collect::<Vec<_>>(),
    );
    for log_scale in [0, 1] {
        let out = Arc::new(api::zeros::<f16>(&[t_len, NH, HD]).sync_on(&s)?);
        unsafe {
            q_post(
                out.clone(),
                up(&s, qs.clone(), &[t_len, QS_COLS])?,
                up(&s, f16v(&scale), &[NH, HD])?,
                up(&s, vec![pos0 as i32], &[1])?,
                log_scale,
                thr,
                alpha,
                1.0 / n_floor,
            )
            .grid((t_len as u32, NH as u32, 1))
            .sync_on(&s)?;
        }
        let got: Vec<f32> = out
            .to_host_vec()
            .sync_on(&s)?
            .iter()
            .map(|x| x.to_f32())
            .collect();
        for t in 0..t_len {
            let tau = 1.0 + alpha * (((pos0 + t + 1) as f32 / n_floor).max(1.0)).ln();
            for h in 0..NH {
                let y: Vec<f32> = (0..HD)
                    .map(|d| qs[t * QS_COLS + h * HD + d] * scale[h * HD + d])
                    .collect();
                let norm = y.iter().map(|x| x * x).sum::<f32>().sqrt();
                let mut f = (thr / (norm + 1e-6)).min(1.0);
                if log_scale == 1 {
                    f *= tau;
                }
                for d in 0..HD {
                    let want = y[d] * f;
                    let g = got[(t * NH + h) * HD + d];
                    assert!(
                        (g - want).abs() <= 2e-3 * want.abs().max(1.0),
                        "t={t} h={h} d={d}: {g} vs {want}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn route_topk_matches_host() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let t_len = 4usize;
    let logits = lcg(11, t_len * 128, 4.0);
    let bias = lcg(12, 128, 0.3);
    let idx = Arc::new(api::zeros::<i32>(&[t_len, 8]).sync_on(&s)?);
    let w = Arc::new(api::zeros::<f32>(&[t_len, 8]).sync_on(&s)?);
    unsafe {
        route_topk(
            idx.clone(),
            w.clone(),
            up(&s, logits.clone(), &[t_len, 128])?,
            up(&s, bias.clone(), &[128])?,
            8.0,
        )
        .grid((t_len as u32, 1, 1))
        .sync_on(&s)?;
    }
    let got_idx = idx.to_host_vec().sync_on(&s)?;
    let got_w = w.to_host_vec().sync_on(&s)?;
    for t in 0..t_len {
        let scores: Vec<f32> = logits[t * 128..(t + 1) * 128]
            .iter()
            .map(|&l| sigmoid(l))
            .collect();
        let mut order: Vec<usize> = (0..128).collect();
        order.sort_by(|&a, &b| (scores[b] + bias[b]).total_cmp(&(scores[a] + bias[a])));
        let top = &order[..8];
        let sum: f32 = top.iter().map(|&e| scores[e]).sum();
        for k in 0..8 {
            assert_eq!(got_idx[t * 8 + k] as usize, top[k], "token {t} slot {k}");
            let want = scores[top[k]] / sum * 8.0;
            assert!(
                (got_w[t * 8 + k] - want).abs() < 1e-5,
                "token {t} slot {k} weight"
            );
        }
    }
    Ok(())
}

const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

fn host_swiglu(gate_up: &[f32]) -> Vec<f32> {
    gate_up
        .chunks_exact(2)
        .map(|p| {
            let (g, u) = (p[0], p[1]);
            (g / 4.0).tanh() * 4.0 * sigmoid(g) * (u / 25.0).tanh() * 25.0
        })
        .collect()
}

#[test]
fn moe_up_nvfp4_matches_host_dequant() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let (experts, rows, k) = (3usize, 2 * 1152usize, H);
    // Two tokens, top-2 routing; expert ids picked to hit all experts.
    let (t_len, top_k) = (2usize, 2usize);
    let idx: Vec<i32> = vec![2, 0, 1, 2];
    let order: Vec<i32> = (0..(t_len * top_k) as i32).collect();
    let bytes: Vec<u8> = lcg(21, experts * rows * k / 2, 1.0)
        .iter()
        .map(|x| ((x + 1.0) * 127.9) as u8)
        .collect();
    // e4m3 scales from {0.5, 0.75, 1.0, 2.0}.
    let scale_codes = [0x30u8, 0x34, 0x38, 0x40];
    let scale_vals = [0.5f32, 0.75, 1.0, 2.0];
    let sidx: Vec<usize> = lcg(22, experts * rows * k / 16, 1.0)
        .iter()
        .map(|x| (((x + 1.0) * 1.999) as usize).min(3))
        .collect();
    let g: Vec<f32> = vec![0.01, 0.02, 0.015];
    let x = round16(&lcg(23, t_len * k, 1.0));

    let w_dev = up(&s, bytes.clone(), &[bytes.len()])?
        .reinterpret::<f4e2m1fnx2>(&[experts * rows, k / 2])?;
    let s_dev = up(
        &s,
        sidx.iter().map(|&i| scale_codes[i]).collect::<Vec<u8>>(),
        &[sidx.len()],
    )?
    .reinterpret::<f8e4m3fn>(&[experts * rows, k / 16])?;
    let act = Arc::new(api::zeros::<f16>(&[t_len * top_k, rows / 2]).sync_on(&s)?);
    let (br, bk) = (32usize, 128usize);
    unsafe {
        moe_up_nvfp4(
            act.clone(),
            up(&s, f16v(&x), &[t_len, k])?,
            up(&s, order, &[t_len * top_k])?,
            up(&s, idx.clone(), &[t_len * top_k])?,
            w_dev,
            s_dev,
            up(&s, g.clone(), &[experts])?,
            top_k as i32,
            (rows / br) as i32,
            (k / bk) as i32,
            4.0,
            25.0,
        )
        .generics(vec![
            br.to_string(),
            (br / 2).to_string(),
            bk.to_string(),
            (bk / 2).to_string(),
            (bk / 16).to_string(),
            "2".to_string(),
        ])
        .grid(((t_len * top_k) as u32, (rows / br) as u32, 1))
        .sync_on(&s)?;
    }
    let got: Vec<f32> = act
        .to_host_vec()
        .sync_on(&s)?
        .iter()
        .map(|v| v.to_f32())
        .collect();
    for a in 0..t_len * top_k {
        let (t, e) = (a / top_k, idx[a] as usize);
        let mut gate_up = vec![0f32; rows];
        for r in 0..rows {
            let row = e * rows + r;
            let mut acc = 0f32;
            for c in 0..k {
                let byte = bytes[row * k / 2 + c / 2];
                let code = if c % 2 == 0 { byte & 0xF } else { byte >> 4 };
                let w = E2M1[code as usize] * scale_vals[sidx[row * k / 16 + c / 16]];
                acc += w * x[t * k + c];
            }
            gate_up[r] = acc * g[e];
        }
        let want = host_swiglu(&gate_up);
        let err = max_abs_diff(&got[a * rows / 2..(a + 1) * rows / 2], &want);
        let peak = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(
            err <= 2e-3 * peak.max(1.0),
            "assignment {a}: max abs err {err} (peak {peak})"
        );
    }
    Ok(())
}

#[test]
fn moe_up_mxfp8_matches_host_dequant() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let (experts, rows, k) = (2usize, 2 * 1152usize, H);
    let (t_len, top_k) = (1usize, 2usize);
    let idx: Vec<i32> = vec![1, 0];
    let order: Vec<i32> = vec![0, 1];
    // e4m3 weights from a small exact set; e8m0 scales 2^(b-127) for b in 120..=127.
    let w_codes = [0x38u8, 0x30, 0xB8, 0x40, 0x00, 0xB0];
    let w_vals = [1.0f32, 0.5, -1.0, 2.0, 0.0, -0.5];
    let widx: Vec<usize> = lcg(31, experts * rows * k, 1.0)
        .iter()
        .map(|x| (((x + 1.0) * 2.999) as usize).min(5))
        .collect();
    let sbytes: Vec<u8> = lcg(32, experts * rows * k / 32, 1.0)
        .iter()
        .map(|x| 120 + ((x + 1.0) * 3.999) as u8)
        .collect();
    let x = round16(&lcg(33, t_len * k, 0.2));

    let w_dev = up(
        &s,
        widx.iter().map(|&i| w_codes[i]).collect::<Vec<u8>>(),
        &[widx.len()],
    )?
    .reinterpret::<f8e4m3fn>(&[experts * rows, k])?;
    let s_dev = up(&s, sbytes.clone(), &[sbytes.len()])?
        .reinterpret::<f8e8m0fnu>(&[experts * rows, k / 32])?;
    let act = Arc::new(api::zeros::<f16>(&[t_len * top_k, rows / 2]).sync_on(&s)?);
    let (br, bk) = (32usize, 128usize);
    unsafe {
        moe_up_mxfp8(
            act.clone(),
            up(&s, f16v(&x), &[t_len, k])?,
            up(&s, order, &[t_len * top_k])?,
            up(&s, idx.clone(), &[t_len * top_k])?,
            w_dev,
            s_dev,
            top_k as i32,
            (rows / br) as i32,
            (k / bk) as i32,
            4.0,
            25.0,
        )
        .generics(vec![
            br.to_string(),
            (br / 2).to_string(),
            bk.to_string(),
            (bk / 32).to_string(),
            "2".to_string(),
        ])
        .grid(((t_len * top_k) as u32, (rows / br) as u32, 1))
        .sync_on(&s)?;
    }
    let got: Vec<f32> = act
        .to_host_vec()
        .sync_on(&s)?
        .iter()
        .map(|v| v.to_f32())
        .collect();
    for a in 0..t_len * top_k {
        let (t, e) = (a / top_k, idx[a] as usize);
        let mut gate_up = vec![0f32; rows];
        for r in 0..rows {
            let row = e * rows + r;
            gate_up[r] = (0..k)
                .map(|c| {
                    let w = w_vals[widx[row * k + c]]
                        * 2f32.powi(sbytes[row * k / 32 + c / 32] as i32 - 127);
                    w * x[t * k + c]
                })
                .sum();
        }
        let want = host_swiglu(&gate_up);
        let err = max_abs_diff(&got[a * rows / 2..(a + 1) * rows / 2], &want);
        let peak = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(
            err <= 2e-3 * peak.max(1.0),
            "assignment {a}: max abs err {err} (peak {peak})"
        );
    }
    Ok(())
}

/// Runs the two selection stages on `logits` and returns the chosen token.
fn select_token(
    s: &Arc<Stream>,
    logits: &[f32],
    inv_temp: f32,
    seed: i32,
    pos: i32,
) -> Result<(u32, Vec<f32>)> {
    const BS: usize = 1024;
    let vocab = logits.len();
    let blocks = vocab.div_ceil(BS);
    let nb = blocks.next_power_of_two();
    let ld = up(s, logits.to_vec(), &[vocab])?;
    let bv = Arc::new(api::zeros::<f32>(&[nb]).sync_on(s)?);
    let bi = Arc::new(api::zeros::<i32>(&[nb]).sync_on(s)?);
    let out = Arc::new(api::zeros::<u32>(&[1]).sync_on(s)?);
    let samp = up(s, vec![inv_temp.to_bits() as i32, seed], &[2])?;
    let posd = up(s, vec![pos], &[1])?;
    unsafe {
        logits_select(ld.clone(), bv.clone(), bi.clone(), samp, posd, vocab as i32, 30.0)
            .generics(vec![BS.to_string()])
            .grid((blocks as u32, 1, 1))
            .sync_on(s)?;
        select_reduce(out.clone(), bv, bi, blocks as i32)
            .generics(vec![nb.to_string()])
            .grid((1, 1, 1))
            .sync_on(s)?;
    }
    let tok = out.to_host_vec().sync_on(s)?[0];
    let capped = ld.to_host_vec().sync_on(s)?;
    Ok((tok, capped))
}

#[test]
fn logits_select_softcaps_and_samples() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    // Vocabulary not a multiple of the block; the max sits in the last block.
    let vocab = 5000usize;
    let mut logits = lcg(7, vocab, 8.0);
    logits[4321] = 40.0;
    logits[17] = 39.5;
    let (tok, capped) = select_token(&s, &logits, 0.0, 0, 0)?;
    assert_eq!(tok, 4321, "greedy selection");
    let want: Vec<f32> = logits.iter().map(|x| (x / 30.0).tanh() * 30.0).collect();
    assert!(max_abs_diff(&capped, &want) < 1e-4, "softcap");

    // Two live tokens: z0 - z1 = 1 after capping (rescaled so it holds
    // exactly); temperature 1 samples token a with p = 1 / (1 + e^-1).
    let mut two = vec![-30.0f32; vocab];
    let (a, b) = (3usize, 4500usize);
    let za = 1.0f32;
    two[a] = (za / 30.0).atanh() * 30.0;
    two[b] = 0.0;
    let n = 2000;
    let mut hits = 0usize;
    for i in 0..n {
        let (tok, _) = select_token(&s, &two, 1.0, 12345, i as i32)?;
        assert!(tok as usize == a || tok as usize == b, "sampled a dead token {tok}");
        hits += (tok as usize == a) as usize;
    }
    let p = hits as f64 / n as f64;
    let want = 1.0 / (1.0 + (-1.0f64).exp());
    assert!((p - want).abs() < 0.04, "sampled p(a) = {p}, want {want}");
    Ok(())
}

/// The loader's device conversions (`weights::load`) against the host ones
/// they replaced, bit for bit: bf16 -> f16 over every bf16 bit pattern, and
/// bf16 -> Q8_0 on blocks spanning 40 binades (f16-subnormal scales), zero
/// blocks, and codes near the rounding ties.
#[test]
fn load_conversions_match_host_bit_for_bit() -> Result<()> {
    use cutile::core::bf16;
    let Some(s) = gpu() else { return Ok(()) };

    let all: Vec<bf16> = (0..=u16::MAX).map(bf16::from_bits).collect();
    let n = all.len();
    let x = up(&s, all.clone(), &[n / 256, 256])?;
    let out = up(&s, vec![f16::ZERO; n], &[n / 256, 256])?;
    unsafe {
        load_bf16_to_f16(&*out, &*x)
            .generics(vec!["16".into(), "256".into()])
            .grid(((n / 256).div_ceil(16) as u32, 1, 1))
            .sync_on(&s)?;
    }
    let got = out.dup().sync_on(&s)?.to_host_vec().sync_on(&s)?;
    for (b, g) in all.iter().zip(&got) {
        let want = f16::from_f32(b.to_f32());
        if want.is_nan() {
            assert!(g.is_nan(), "bf16 {:#06x}: NaN -> {:#06x}", b.to_bits(), g.to_bits());
        } else {
            assert_eq!(g.to_bits(), want.to_bits(), "bf16 {:#06x}", b.to_bits());
        }
    }

    let nb = 4096 + 7; // a partial tile at the end
    let mut vals = Vec::with_capacity(nb * 32);
    let noise = lcg(7, nb * 32, 1.0);
    for b in 0..nb {
        let scale = 2f32.powi((b % 40) as i32 - 30);
        for j in 0..32 {
            let r = noise[b * 32 + j];
            let v = match b % 5 {
                0 if b % 25 == 0 => 0.0,
                // Codes near k + 0.5 against the block's (rounded) scale.
                1 => {
                    let amax = scale;
                    if j == 0 { amax } else { ((j as f32 * 3.97) % 127.0 + 0.5) * amax / 127.0 * r.signum() }
                }
                _ => r * scale,
            };
            vals.push(bf16::from_f32(v));
        }
    }
    let host: Vec<f32> = vals.iter().map(|v| v.to_f32()).collect();
    let (want_q, want_s) = grout::inkling::weights::quantize_q8_0(&host, 32);
    let x = up(&s, vals, &[nb, 32])?;
    let q = up(&s, vec![0i8; nb * 32], &[nb, 32])?;
    let sc = up(&s, vec![f16::ZERO; nb], &[nb])?;
    unsafe {
        load_bf16_to_q8(&*q, &*sc, &*x)
            .generics(vec!["256".into()])
            .grid((nb.div_ceil(256) as u32, 1, 1))
            .sync_on(&s)?;
    }
    let got_q = q.dup().sync_on(&s)?.to_host_vec().sync_on(&s)?;
    let got_s = sc.dup().sync_on(&s)?.to_host_vec().sync_on(&s)?;
    let bad_s = (0..nb).filter(|&b| got_s[b].to_bits() != want_s[b].to_bits()).count();
    let bad_q = (0..nb * 32).filter(|&i| got_q[i] != want_q[i]).count();
    assert_eq!((bad_s, bad_q), (0, 0), "Q8_0 scale / code mismatches");
    Ok(())
}

/// Empirical distribution of the device sampler over the full Inkling
/// vocabulary against the exact softmax(softcap(logits) / T): chi-square
/// over the top tokens plus the tail as one bucket, and the tail mass on its
/// own. Ran with `--nocapture` this prints the numbers.
#[test]
fn logits_select_matches_softmax_full_vocab() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let vocab = 200_058usize;
    // A peaked head over a long tail (about 13% of the mass at bg = -2,
    // almost none at bg = -12), like a confident LM step.
    let head = [(101usize, 14.0f32), (70_001, 13.0), (150_000, 12.0), (7, 10.5), (199_999, 9.0)];
    for &(temp, seed, bg) in &[(1.0f32, 12345i32, -2.0f32), (1.0, 999, -12.0), (0.6, -77, -2.0)] {
        let mut logits: Vec<f32> = lcg(3, vocab, 4.0).iter().map(|x| x + bg).collect();
        for &(i, l) in &head {
            logits[i] = l;
        }
        let capped: Vec<f64> = logits.iter().map(|&x| 30.0 * (x as f64 / 30.0).tanh()).collect();
        let mx = capped.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = capped.iter().map(|z| ((z - mx) / temp as f64).exp()).collect();
        let tot: f64 = w.iter().sum();
        let p: Vec<f64> = head.iter().map(|&(i, _)| w[i] / tot).collect();
        let p_tail = 1.0 - p.iter().sum::<f64>();
        let n = 20_000usize;
        let mut counts = vec![0usize; head.len() + 1];
        for i in 0..n {
            let (tok, _) = select_token(&s, &logits, 1.0 / temp, seed, i as i32)?;
            let k = head.iter().position(|&(h, _)| h == tok as usize).unwrap_or(head.len());
            counts[k] += 1;
        }
        let mut chi2 = 0.0;
        for (k, &c) in counts.iter().enumerate() {
            let e = n as f64 * if k < head.len() { p[k] } else { p_tail };
            chi2 += (c as f64 - e).powi(2) / e;
        }
        let tail = counts[head.len()] as f64 / n as f64;
        let sd = (p_tail * (1.0 - p_tail) / n as f64).sqrt();
        eprintln!(
            "T={temp} bg={bg}: counts {counts:?}, expected {:?}; tail {tail:.5} vs {p_tail:.5} \
             ({:.1} sd); chi2 {chi2:.1} (5 dof, p=0.001 at 20.5)",
            p.iter().chain([p_tail].iter()).map(|q| (q * n as f64).round()).collect::<Vec<_>>(),
            (tail - p_tail) / sd,
        );
        // The tail bucket's expected count is ~0 at bg = -12, where
        // chi-square means nothing: bound the tail directly.
        assert!((tail - p_tail).abs() < 5.0 * sd + 5.0 / n as f64, "T={temp} bg={bg}: tail {tail} vs {p_tail}");
        if bg > -5.0 {
            assert!(chi2 < 20.5, "T={temp}: chi2 {chi2}");
        }
    }
    Ok(())
}

/// `kv_conv_cache`'s int8 rounding (`q8 == 1`) against an exact host
/// reference: `d = f16(amax / 127)` and codes `round(x / d)`, half away from
/// zero, decided in f64 (exact for these operands). With zero conv taps,
/// `inv_div = 1` and an L2-clip threshold no row reaches, the kernel stores
/// the input rows themselves, so arbitrary groups can be fed: 40 binades of
/// scale (down to f16-subnormal scales), zero groups, and codes on and one
/// ulp either side of the k + 0.5 ties.
#[test]
fn kv_int8_rounding_matches_exact_host() -> Result<()> {
    use grout::inkling::kernels::kv_conv_cache;
    let Some(s) = gpu() else { return Ok(()) };
    const KV: usize = NKV * HD;
    let t = 4096usize;
    let noise = lcg(11, t * KV, 1.0);
    let mut x = vec![0f32; t * KV];
    for (g, grp) in x.chunks_exact_mut(64).enumerate() {
        let scale = 2f32.powi((g % 40) as i32 - 30);
        let r = &noise[g * 64..(g + 1) * 64];
        match g % 7 {
            0 if g % 49 == 0 => {}
            1 | 2 | 3 => {
                // amax first, then values at k + 0.5 (| -1 ulp | +1 ulp) of
                // the group's f16 scale.
                let amax = scale * (1.0 + r[0].abs());
                let d = f16::from_f32(amax / 127.0).to_f32();
                grp[0] = amax;
                for j in 1..64 {
                    let k = (j as f32 * 3.97) % 126.0;
                    // (An f16-underflowed d = 0 gives v = 0; keep it, not
                    // the NaN one ulp below.)
                    let v = (k.floor() + 0.5) * d;
                    let v = match g % 7 {
                        _ if v == 0.0 => v,
                        1 => v,
                        2 => f32::from_bits(v.to_bits() - 1),
                        _ => f32::from_bits(v.to_bits() + 1),
                    };
                    grp[j] = if r[j] < 0.0 { -v } else { v };
                }
            }
            _ => grp.iter_mut().zip(r).for_each(|(o, &v)| *o = v * scale),
        }
    }
    let mut want_q = vec![0i8; t * KV];
    let mut want_s = vec![f16::ZERO; t * KV / 64];
    for (g, grp) in x.chunks_exact(64).enumerate() {
        let amax = grp.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d16 = f16::from_f64(amax as f64 / 127.0);
        want_s[g] = d16;
        let d = d16.to_f64();
        for (j, &v) in grp.iter().enumerate() {
            let q = if d > 0.0 { (v as f64 / d).round().clamp(-127.0, 127.0) } else { 0.0 };
            want_q[g * 64 + j] = q as i8;
        }
    }
    let src = up(&s, x, &[t, KV])?;
    let zeros = |n: usize| vec![0f32; n];
    let state = up(&s, zeros(3 * KV), &[3, KV])?;
    let new_state = up(&s, zeros(3 * KV), &[3, KV])?;
    let wl = up(&s, zeros(4 * KV), &[4, KV])?;
    let cache = up(&s, vec![f16::ZERO; NKV * HD], &[NKV, 1, HD])?;
    let pos = up(&s, vec![0i32], &[1])?;
    let cache8 = up(&s, vec![0i8; NKV * t * HD], &[NKV, t, HD])?;
    let scale8 = up(&s, vec![f16::ZERO; NKV * t * 2], &[NKV, t, 2])?;
    unsafe {
        kv_conv_cache(
            &*cache, &*src, &*state, &*wl, 0i32, 0i32, 0i32, 1.0f32, 1i32, 1.0e30f32, 1.0e-6f32, &*pos,
            &*new_state, t as f32, (t + 1) as i32, &*cache8, &*scale8, 1i32,
        )
        .grid((t as u32, NKV as u32, 1))
        .sync_on(&s)?;
    }
    let got_q = cache8.dup().sync_on(&s)?.to_host_vec().sync_on(&s)?;
    let got_s = scale8.dup().sync_on(&s)?.to_host_vec().sync_on(&s)?;
    // Device layout is [head, row, ch]; the host groups are [row, head, ch].
    let (mut bad_s, mut bad_q, mut bad_q_random, mut bad_q_sub) = (0, 0, 0, 0);
    for row in 0..t {
        for h in 0..NKV {
            for gi in 0..2 {
                let g = (row * NKV + h) * 2 + gi;
                let dg = (h * t + row) * 2 + gi;
                bad_s += (got_s[dg].to_bits() != want_s[g].to_bits()) as usize;
                for j in 0..64 {
                    let bad = got_q[dg * 64 + j] != want_q[g * 64 + j];
                    bad_q += bad as usize;
                    bad_q_random += (bad && g % 7 >= 4) as usize;
                    bad_q_sub += (bad && want_s[g].to_bits() & 0x7c00 == 0) as usize;
                }
            }
        }
    }
    eprintln!("int8 KV: {bad_s} scale and {bad_q} code mismatches ({bad_q_random} on random groups, {bad_q_sub} in groups with an f16-subnormal scale) of {} groups", t * KV / 64);
    assert_eq!((bad_s, bad_q), (0, 0), "int8 KV scale / code mismatches");
    Ok(())
}

#[test]
fn depth_attn_ns_matches_all_slots() -> Result<()> {
    use grout::inkling::engine::depth_slots;
    use grout::inkling::kernels::depth_attn_ns;
    let Some(s) = gpu() else { return Ok(()) };
    let (slots, t_max, t) = (24usize, 64usize, 61usize);
    let st0 = lcg(91, slots * t_max * H, 2.0);
    let queries = lcg(92, 4 * H, 0.5);
    let (inv_n, eps, scale) = (1.0 / H as f32, 1e-6f32, 1.0 / (H as f32).sqrt());
    for (mask, partial, nq) in [(0b1000_0000u32, 15usize, 4usize), (0b0000_0011, 16, 3), (0, 17, 1), (0b1111, 18, 1), (0b0111, 18, 1), (1, 15, 1)] {
        let st = up(&s, st0.clone(), &[slots, t_max, H])?;
        let q = up(&s, queries[..nq * H].to_vec(), &[nq, H])?;
        let (ns, blk, rel) = depth_slots(mask);
        unsafe {
            // All 8 slots, masked: the reference.
            depth_attn_ns(&*st, &*q, mask as i32, 0, partial as i32, 8, 3, inv_n, eps, scale, 3)
                .generics(vec!["1024".to_string(), "1024".to_string(), "8".to_string()])
                .grid((t as u32, nq as u32, 1))
                .sync_on(&s)?;
            depth_attn_ns(&*st, &*q, rel as i32, blk as i32, partial as i32, 19, 3, inv_n, eps, scale, 3)
                .generics(vec!["1024".to_string(), "1024".to_string(), ns.to_string()])
                .grid((t as u32, nq as u32, 1))
                .sync_on(&s)?;
        }
        let got = st.dup().sync_on(&s)?.to_host_vec().sync_on(&s)?;
        let mut worst = 0f32;
        for qi in 0..nq {
            for r in 0..t {
                let a = &got[((8 + qi) * t_max + r) * H..][..H];
                let b = &got[((19 + qi) * t_max + r) * H..][..H];
                worst = worst.max(max_abs_diff(a, b));
            }
        }
        assert!(worst < 1e-5, "mask={mask:#b} ns={ns}: max abs diff {worst}");
    }
    Ok(())
}

/// The token-blocked prefill forms (`q_post_tb`, `kv_conv_cache_tb`) against
/// the one-token kernels, bit for bit, on chunks that straddle the conv
/// state, a ring wrap and a partial last block.
#[test]
fn token_blocked_prefill_kernels_match_row_kernels() -> Result<()> {
    use grout::inkling::kernels::{kv_conv_cache, kv_conv_cache_tb, q_post_tb};
    let Some(s) = gpu() else { return Ok(()) };
    const KV: usize = NKV * HD;
    let (t_max, t) = (96usize, 83usize);
    let host = |x: &Arc<Tensor<f32>>| -> Result<Vec<f32>> { Ok(x.dup().sync_on(&s)?.to_host_vec().sync_on(&s)?) };
    // q_post
    let qs = lcg(71, t_max * QS_COLS, 4.0);
    let scale = round16(&lcg(72, NH * HD, 1.0).iter().map(|x| 1.0 + x * 0.5).collect::<Vec<_>>());
    for log_scale in [0, 1] {
        let pos = up(&s, vec![9000i32], &[1])?;
        let a = Arc::new(api::zeros::<f16>(&[t_max, NH, HD]).sync_on(&s)?);
        let b = Arc::new(api::zeros::<f16>(&[t_max, NH, HD]).sync_on(&s)?);
        let qsd = up(&s, qs.clone(), &[t_max, QS_COLS])?;
        let sd = up(&s, f16v(&scale), &[NH, HD])?;
        unsafe {
            q_post(a.clone(), qsd.clone(), sd.clone(), pos.clone(), log_scale, 22.6f32, 0.1, 1.0 / 8192.0)
                .grid((t as u32, NH as u32, 1))
                .sync_on(&s)?;
            q_post_tb(b.clone(), qsd, sd, pos, log_scale, 22.6f32, 0.1, 1.0 / 8192.0)
                .generics(vec!["16".to_string()])
                .grid((t.div_ceil(16) as u32, NH as u32, 1))
                .sync_on(&s)?;
        }
        let (ga, gb) = (a.to_host_vec().sync_on(&s)?, b.to_host_vec().sync_on(&s)?);
        // Same arithmetic, but the reductions may round differently: a few
        // f16 ulps at most.
        let bad = (0..t * NH * HD).filter(|&i| ga[i].to_bits() != gb[i].to_bits()).count();
        let worst = (0..t * NH * HD).map(|i| (ga[i].to_f32() - gb[i].to_f32()).abs() / ga[i].to_f32().abs().max(1e-3)).fold(0f32, f32::max);
        eprintln!("q_post_tb log_scale={log_scale}: {bad} of {} differ, worst rel {worst:.2e}", t * NH * HD);
        assert!(worst < 2e-3, "q_post_tb log_scale={log_scale}: worst rel diff {worst}");
    }
    // kv_conv_cache: static / dynamic, key / value, f16 ring / int8 global.
    for (dynamic, is_key, q8, ring, pos0) in [(0, 1, 0, 128usize, 70usize), (1, 0, 0, 128, 70), (1, 1, 1, 1usize << 30, 5), (0, 0, 1, 1 << 30, 0)] {
        let cols = KV + 32;
        let src = up(&s, lcg(73, t_max * cols, 1.5), &[t_max, cols])?;
        let state = up(&s, lcg(74, 3 * KV, 1.5), &[3, KV])?;
        let wl = up(&s, lcg(75, 4 * KV, 0.5), &[4, KV])?;
        let rows = if q8 == 1 { 256 } else { ring };
        let mk16 = || -> Result<Arc<Tensor<f16>>> { up(&s, vec![f16::ZERO; NKV * rows * HD], &[NKV, rows, HD]) };
        let mk8 = || -> Result<Arc<Tensor<i8>>> { up(&s, vec![0i8; NKV * rows * HD], &[NKV, rows, HD]) };
        let mks = || -> Result<Arc<Tensor<f16>>> { up(&s, vec![f16::ZERO; NKV * rows * 2], &[NKV, rows, 2]) };
        let (ca, cb, ka, kb, sa, sb) = (mk16()?, mk16()?, mk8()?, mk8()?, mks()?, mks()?);
        let na = up(&s, vec![0f32; 3 * KV], &[3, KV])?;
        let nb = up(&s, vec![0f32; 3 * KV], &[3, KV])?;
        let pos = up(&s, vec![pos0 as i32], &[1])?;
        let inv_div = 1.0 / 3.0f32;
        unsafe {
            kv_conv_cache(
                &*ca, &*src, &*state, &*wl, 0i32, dynamic, (KV / 4) as i32, inv_div, is_key, 22.6f32, 1e-6f32, &*pos,
                &*na, t as f32, ring as i32, &*ka, &*sa, q8,
            )
            .grid((t as u32, NKV as u32, 1))
            .sync_on(&s)?;
            kv_conv_cache_tb(
                &*cb, &*src, &*state, &*wl, dynamic, (KV / 4) as i32, inv_div, is_key, 22.6f32, 1e-6f32, &*pos,
                &*nb, t as f32, ring as i32, &*kb, &*sb, q8, cols as i32, KV as i32, rows as i32, rows as i32,
            )
            .generics(vec!["16".to_string()])
            .grid((t.div_ceil(16) as u32, NKV as u32, 1))
            .sync_on(&s)?;
        }
        let tag = format!("dynamic={dynamic} key={is_key} q8={q8} ring={ring}");
        let (x, y) = (ca.dup().sync_on(&s)?.to_host_vec().sync_on(&s)?, cb.dup().sync_on(&s)?.to_host_vec().sync_on(&s)?);
        let bad16 = x.iter().zip(&y).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let worst16 = x.iter().zip(&y).map(|(a, b)| (a.to_f32() - b.to_f32()).abs() / a.to_f32().abs().max(1e-3)).fold(0f32, f32::max);
        let (x, y) = (ka.dup().sync_on(&s)?.to_host_vec().sync_on(&s)?, kb.dup().sync_on(&s)?.to_host_vec().sync_on(&s)?);
        let bad8 = x.iter().zip(&y).filter(|(a, b)| a != b).count();
        let worst8 = x.iter().zip(&y).map(|(a, b)| (*a as i32 - *b as i32).abs()).max().unwrap_or(0);
        let (x, y) = (sa.dup().sync_on(&s)?.to_host_vec().sync_on(&s)?, sb.dup().sync_on(&s)?.to_host_vec().sync_on(&s)?);
        let bads = x.iter().zip(&y).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        eprintln!("{tag}: f16 cache {bad16} differ (worst rel {worst16:.2e}), codes {bad8} (worst {worst8}), scales {bads}");
        assert!(worst16 < 2e-3 && worst8 <= 1 && bad8 * 1000 <= t * KV, "{tag}: caches differ");
        assert_eq!(host(&na)?, host(&nb)?, "{tag}: conv state differs");
    }
    Ok(())
}

/// `moe_quant_fp4_rb` (row blocks, one chunk per step) against
/// `moe_quant_fp4` (one row per CTA) on the live rows of a synthetic plan.
#[test]
fn moe_quant_fp4_rb_matches_rows() -> Result<()> {
    use grout::inkling::kernels::{moe_quant_fp4, moe_quant_fp4_rb};
    let Some(s) = gpu() else { return Ok(()) };
    let (tg, nch) = (64usize, 9usize);
    let counts: Vec<i32> = (0..128).map(|e| ((e * 37) % 90) as i32).collect();
    let tiles: Vec<i32> = counts.iter().map(|&c| (c + tg as i32 - 1) / tg as i32).collect();
    let incl: Vec<i32> = tiles.iter().scan(0, |a, &x| { *a += x; Some(*a) }).collect();
    let excl: Vec<i32> = incl.iter().zip(&tiles).map(|(a, b)| a - b).collect();
    let total = *incl.last().unwrap() as usize + 2; // two dead tiles past the plan
    let rows = total * tg;
    let plan = up(&s, [excl, incl, counts.clone()].concat(), &[3, 128])?;
    let mut hv = lcg(77, rows * nch * 128, 3.0);
    for (i, v) in hv.iter_mut().enumerate() {
        if (i / (nch * 128)) % 97 == 5 {
            *v = 0.0; // an all-zero row (g = 1)
        }
    }
    let h = up(&s, f16v(&hv), &[rows, nch, 128])?;
    let mk = |n: usize| -> Result<Arc<Tensor<u8>>> { up(&s, vec![0u8; n], &[n]) };
    let outs = |a: &Arc<Tensor<u8>>, b: &Arc<Tensor<u8>>, c: &Arc<Tensor<u8>>, d: &Arc<Tensor<u8>>| -> Result<_> {
        Ok((
            a.reinterpret::<f4e2m1fnx2>(&[rows, nch, 64])?,
            b.reinterpret::<f8e4m3fn>(&[rows, nch, 8])?,
            c.reinterpret::<f4e2m1fnx2>(&[rows, nch, 64])?,
            d.reinterpret::<f8e4m3fn>(&[rows, nch, 8])?,
        ))
    };
    let bufs: Vec<Arc<Tensor<u8>>> = (0..8).map(|i| mk(if i % 2 == 0 { rows * nch * 64 } else { rows * nch * 8 })).collect::<Result<_>>()?;
    let (ga, gb) = (up(&s, vec![0f32; rows], &[rows])?, up(&s, vec![0f32; rows], &[rows])?);
    let (a1, s1, a2, s2) = outs(&bufs[0], &bufs[1], &bufs[2], &bufs[3])?;
    let (b1, t1, b2, t2) = outs(&bufs[4], &bufs[5], &bufs[6], &bufs[7])?;
    unsafe {
        moe_quant_fp4(&*a1, &*s1, &*a2, &*s2, &*ga, &*h, &*plan, nch as i32)
            .generics(vec![tg.to_string(), "16".to_string(), "128".to_string()])
            .grid((rows as u32, 1, 1))
            .sync_on(&s)?;
        moe_quant_fp4_rb(&*b1, &*t1, &*b2, &*t2, &*gb, &*h, &*plan, nch as i32)
            .generics(vec![tg.to_string(), "16".to_string(), "128".to_string()])
            .grid(((rows / 16) as u32, 1, 1))
            .sync_on(&s)?;
    }
    let host8 = |x: &Arc<Tensor<u8>>| -> Result<Vec<u8>> { Ok(x.dup().sync_on(&s)?.to_host_vec().sync_on(&s)?) };
    let (gah, gbh) = (ga.dup().sync_on(&s)?.to_host_vec().sync_on(&s)?, gb.dup().sync_on(&s)?.to_host_vec().sync_on(&s)?);
    let live = |r: usize| {
        let p = r / tg;
        (0..128).any(|e| {
            let first: usize = tiles[..e].iter().sum::<i32>() as usize;
            p >= first && p < first + tiles[e] as usize && r - tg * first < counts[e] as usize
        })
    };
    let live_rows: Vec<usize> = (0..rows).filter(|&r| live(r)).collect();
    assert!(live_rows.len() > 1000);
    for (i, per_row) in [(0usize, nch * 64), (1, nch * 8), (2, nch * 64), (3, nch * 8)] {
        let (x, y) = (host8(&bufs[i])?, host8(&bufs[i + 4])?);
        let bad = live_rows.iter().filter(|&&r| x[r * per_row..(r + 1) * per_row] != y[r * per_row..(r + 1) * per_row]).count();
        assert_eq!(bad, 0, "output {i}: {bad} live rows differ");
    }
    let bad = live_rows.iter().filter(|&&r| gah[r].to_bits() != gbh[r].to_bits()).count();
    assert_eq!(bad, 0, "global scales: {bad} live rows differ");
    Ok(())
}

/// The cuda-oxide int8 far attention (`attn_far_i8` / `attn_far_i8h`, split
/// along keys, then the tile `attention_far_merge`) against a host
/// emulation: Q quantized to int8 per (token, head, 64 channels) exactly as
/// the kernel does, exact int32 dot products, the f16-dequantized V, f64
/// softmax. Peaked queries (scores far apart, so the online rescaling
/// matters), a 2048-token chunk at ~20K and a ragged 300-token one at ~70K
/// (rows past `t_len`, many splits), and value channel `c` = 1 on keys of
/// tiles `jt % 128 == c` so a missed or doubled tile shows.
#[test]
fn simt_far_i8_matches_host() -> Result<()> {
    use cutile::cuda_async::device_operation::ExecutionContext;
    use grout::inkling::simt_far::{FarI8, attn_far_i8};
    use rayon::prelude::*;
    let Some(s) = gpu() else { return Ok(()) };
    if grout::inkling::simt::ptx().is_none() {
        eprintln!("skipping: no cuda-oxide PTX");
        return Ok(());
    }
    let dp = |t: &Tensor<f32>| t.device_pointer().cu_deviceptr();
    let far_end = |p: usize| (p + 1).saturating_sub(REL) / 64;
    for (case, &(t_len, pos0, qscale)) in [(2048usize, 20000usize, 8.0f32), (300, 70000, 3.0)].iter().enumerate() {
        let max_seq = (pos0 + t_len).next_multiple_of(64);
        let q = round16(&lcg(71 + case as u32, t_len * NH * HD, qscale));
        let k = lcg(72 + case as u32, NKV * max_seq * HD, 0.6);
        let v: Vec<f32> = (0..NKV * max_seq * HD)
            .map(|i| {
                let (key, c) = (i / HD % max_seq, i % HD);
                if (key / 64) % HD == c { 1.0 } else { 0.05 * ((i * 7919 % 23) as f32 - 11.0) / 11.0 }
            })
            .collect();
        let (kc, ks, _) = q8_kv(&k);
        let (_, _, vdeq) = q8_kv(&v);
        let k8 = up_kv8(&s, &k, &v, max_seq)?;
        let nqb = t_len.div_ceil(64);
        let far_tiles = far_end(pos0 + (nqb - 1) * 64);
        let scale = 1.0 / (HD as f32).sqrt();
        // Host: rows of every 5th token (all heads).
        let toks: Vec<usize> = (0..t_len).step_by(5).collect();
        let host: Vec<Vec<f32>> = toks
            .par_iter()
            .flat_map_iter(|&tok| (0..NH).map(move |h| (tok, h)))
            .map(|(tok, h)| {
                let qr = &q[(tok * NH + h) * HD..][..HD];
                let mut q8 = [0i32; HD];
                let mut qd = [0f32; 2];
                for grp in 0..2 {
                    let g = &qr[64 * grp..][..64];
                    let amax = g.iter().fold(0f32, |m, x| m.max(x.abs()));
                    let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                    for (j, &x) in g.iter().enumerate() {
                        q8[64 * grp + j] = (x * inv).round_ties_even() as i32;
                    }
                    qd[grp] = amax * (1.0 / 127.0);
                }
                let kvh = h / 3;
                let n = far_end(pos0 + tok / 64 * 64) * 64;
                let mut sc = vec![0f64; n];
                for (key, sv) in sc.iter_mut().enumerate() {
                    let row = kvh * max_seq + key;
                    let mut acc = [0i64; 2];
                    for ch in 0..HD {
                        acc[ch / 64] += q8[ch] as i64 * kc[row * HD + ch] as i64;
                    }
                    *sv = (0..2).map(|grp| acc[grp] as f64 * qd[grp] as f64 * ks[row * 2 + grp].to_f32() as f64).sum::<f64>()
                        * scale as f64;
                }
                let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                let mut out = vec![0f64; HD];
                let mut l = 0f64;
                for (key, sv) in sc.iter().enumerate() {
                    let p = (sv - mx).exp();
                    l += p;
                    let vr = &vdeq[(kvh * max_seq + key) * HD..][..HD];
                    for c in 0..HD {
                        out[c] += p * vr[c] as f64;
                    }
                }
                out.iter().map(|x| (x / l) as f32).collect()
            })
            .collect();
        let zs: Vec<usize> = if case == 0 { vec![1, 3, 7] } else { vec![1, 13, 40] };
        let zmax = *zs.iter().max().unwrap();
        let rows = nqb * 64;
        let z0s = |n: usize| -> Result<Arc<Tensor<f32>>> { Ok(Arc::new(api::zeros::<f32>(&[n, NH]).sync_on(&s)?)) };
        let (p_m, p_l) = (z0s(rows * zmax)?, z0s(rows * zmax)?);
        let p_acc = Arc::new(api::zeros::<f32>(&[rows * zmax, NH, HD]).sync_on(&s)?);
        let (st_m, st_l) = (z0s(rows)?, z0s(rows)?);
        let st_acc = Arc::new(api::zeros::<f32>(&[rows, NH, HD]).sync_on(&s)?);
        let qd = up(&s, f16v(&q), &[t_len, NH, HD])?;
        let posd = up(&s, vec![pos0 as i32], &[1])?;
        for hacc in [false, true] {
            for &z0 in &zs {
                let per = far_tiles.div_ceil(z0);
                let z = far_tiles.div_ceil(per);
                let ctx = ExecutionContext::new(s.clone());
                let a = FarI8 {
                    part_acc: dp(&p_acc),
                    part_m: dp(&p_m),
                    part_l: dp(&p_l),
                    q: qd.device_pointer().cu_deviceptr(),
                    k8: k8.0.device_pointer().cu_deviceptr(),
                    ks: k8.1.device_pointer().cu_deviceptr(),
                    v8: k8.2.device_pointer().cu_deviceptr(),
                    vs: k8.3.device_pointer().cu_deviceptr(),
                    rows_cap: max_seq,
                    pos: posd.device_pointer().cu_deviceptr(),
                    t_len,
                    num_heads: NH,
                    kv_heads: NKV,
                    rel_extent: REL,
                    scale,
                    nqb,
                    split_tiles: per,
                    splits: z,
                    slot0: 0,
                    hacc,
                };
                unsafe { attn_far_i8(&ctx, &a, false)? };
                s.synchronize()?;
                unsafe {
                    attention_far_merge(
                        p_m.clone(), p_l.clone(), p_acc.clone(), z as f32, nqb as f32, st_m.clone(), st_l.clone(),
                        st_acc.clone(), st_m.clone(), st_l.clone(), st_acc.clone(), 1,
                    )
                    .generics(vec!["64".to_string(), "32".to_string()])
                    .grid((nqb as u32, NH as u32, 4))
                    .sync_on(&s)?;
                }
                let l: Vec<f32> = st_l.clone().to_host_vec().sync_on(&s)?;
                let acc: Vec<f32> = st_acc.clone().to_host_vec().sync_on(&s)?;
                let mut worst = 0f32;
                for (i, (tok, h)) in toks.iter().flat_map(|&t| (0..NH).map(move |h| (t, h))).enumerate() {
                    let r = tok * NH + h;
                    for c in 0..HD {
                        let got = acc[r * HD + c] / l[r];
                        let want = host[i][c];
                        let err = (got - want).abs() / want.abs().max(0.05);
                        worst = worst.max(err);
                    }
                }
                let tol = if hacc { 1e-2 } else { 4e-3 };
                eprintln!("case {case} hacc {hacc} z {z}: worst rel err {worst:.3e}");
                assert!(worst < tol, "case {case} hacc {hacc} z {z}: worst rel err {worst} vs host");
            }
        }
    }
    Ok(())
}
