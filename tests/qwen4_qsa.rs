//! Qwen4 QSA (workstream B, PLAN G1): `qsa::qsa_core` against a host f64
//! reference of transformers' `Qwen4MoeTextAttention` + `Qwen4MoeTextQSAIndexer`
//! on synthetic projections: cache contents, dense (≤ 2051 tokens) == causal,
//! sparse top-k + tail, the group-closing self-visibility case, groups across
//! chunk boundaries (one-shot == chunked == T=1 decode), top-k at 16K groups
//! vs a host sort, score sub-blocks, and cache `len` handling. G2 (real layer
//! 3 vs the reference dumps) is `#[ignore]`d.
//!
//! Run: `gpu-run -m "qwen4 qsa tests" -M 6 -- <binary> --test-threads 1`.

use anyhow::{Result, anyhow};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream};
use cutile::tensor::{Reshape, Tensor, ToHostVec};
use grout::qwen4::config::{
    HEAD_DIM, HIDDEN, IDX_DIM, IDX_HEADS, IDX_PROJ_ROWS, IDX_RATIO, IDX_TOPK, NUM_HEADS, NUM_KV_HEADS, QSA_K0,
    QSA_PROJ_ROWS, QSA_V0, rope_inv_freq,
};
use grout::qwen4::StepBuf;
use grout::qwen4::qsa::{QsaCache, QsaNorms, QsaScratch, Selection, qsa_core, qsa_select, score_rows};
use rayon::prelude::*;
use std::sync::Arc;
use std::time::Instant;

const PR: usize = QSA_PROJ_ROWS;
const IR: usize = IDX_PROJ_ROWS;
const QW: usize = NUM_HEADS * HEAD_DIM; // 4096
const KQ: usize = IDX_TOPK; // 512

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

fn up<T: cutile::DType + Send + Sync + Clone + 'static>(s: &Arc<Stream>, v: Vec<T>, shape: &[usize]) -> Result<Arc<Tensor<T>>> {
    let t = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?;
    Ok(Arc::new(t.reshape(shape).map_err(|e| anyhow!("{e:?}"))?))
}

fn down<T: cutile::DType + Send + Sync + Clone + 'static>(s: &Arc<Stream>, t: &Arc<Tensor<T>>) -> Result<Vec<T>> {
    Ok(t.clone().to_host_vec().sync_on(s)?)
}

fn r16(x: f64) -> f64 {
    f16::from_f64(x).to_f64()
}

fn rel_l2(got: &[f64], want: &[f64]) -> f64 {
    let (mut e, mut n) = (0.0, 0.0);
    for (g, w) in got.iter().zip(want) {
        e += (g - w) * (g - w);
        n += w * w;
    }
    (e / n.max(1e-30)).sqrt()
}

/// Synthetic layer inputs for positions `0..n`: fused projection rows,
/// indexer rows and the four (+1 folded) norm weights.
struct Data {
    n: usize,
    proj: Vec<f32>,
    idx: Vec<f32>,
    qn: Vec<f32>,
    kn: Vec<f32>,
    iqn: Vec<f32>,
    ikn: Vec<f32>,
}

impl Data {
    /// `peak` scales the q norm weight (larger = more peaked attention).
    fn new(n: usize, seed: u32, peak: f32) -> Self {
        let w = |s: u32, len: usize, c: f32, a: f32| lcg(s, len, a).into_iter().map(|x| c + x).collect::<Vec<f32>>();
        Self {
            n,
            proj: lcg(seed, n * PR, 1.0),
            idx: lcg(seed + 1, n * IR, 1.0),
            qn: w(seed + 2, HEAD_DIM, peak, 0.5 * peak),
            kn: w(seed + 3, HEAD_DIM, 1.0, 0.5),
            iqn: w(seed + 4, IDX_DIM, 1.0, 0.5),
            ikn: w(seed + 5, IDX_DIM, 1.0, 0.5),
        }
    }
}

/// RMSNorm (f64 statistics of f32 inputs, eps 1e-6, folded weight).
fn rms(x: &[f32], w: &[f32]) -> Vec<f64> {
    let ms = x.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / x.len() as f64;
    let r = 1.0 / (ms + 1e-6).sqrt();
    x.iter().zip(w).map(|(&v, &w)| v as f64 * r * w as f64).collect()
}

/// NeoX RoPE on dims 0..64 (pairs i, i + 32); angle `f32(pos) * inv_freq[i]` in f32.
fn rope(x: &mut [f64], pos: usize, invf: &[f32; 32]) {
    for i in 0..32 {
        let th = ((pos as f32) * invf[i]) as f64;
        let (s, c) = th.sin_cos();
        let (a, b) = (x[i], x[i + 32]);
        x[i] = a * c - b * s;
        x[i + 32] = b * c + a * s;
    }
}

/// Host f64 reference of everything `qsa_core` computes. With `round16`,
/// the tensors grout stores in f16 (q, k, v, iq, pooled keys) are rounded.
struct Ref {
    q: Vec<f64>,  // [n, 16, 256]
    k: Vec<f64>,  // [n, 2, 256]
    v: Vec<f64>,  // [n, 2, 256]
    iq: Vec<f64>, // [n, 4, 128]
    pk: Vec<f64>, // [n / 4, 128]
    gate: Vec<f64>,
}

impl Ref {
    fn new(d: &Data, round16: bool) -> Self {
        let invf = rope_inv_freq();
        let n = d.n;
        let rd = |v: Vec<f64>| if round16 { v.into_iter().map(r16).collect() } else { v };
        let per_pos = |p: usize| {
            let row = &d.proj[p * PR..][..PR];
            let mut q = Vec::with_capacity(QW);
            let mut gate = Vec::with_capacity(QW);
            for h in 0..NUM_HEADS {
                let mut x = rms(&row[h * 512..][..256], &d.qn);
                rope(&mut x, p, &invf);
                q.extend(x);
                gate.extend(row[h * 512 + 256..][..256].iter().map(|&g| g as f64));
            }
            let mut k = Vec::with_capacity(2 * HEAD_DIM);
            let mut v = Vec::with_capacity(2 * HEAD_DIM);
            for kh in 0..NUM_KV_HEADS {
                let mut x = rms(&row[QSA_K0 + kh * 256..][..256], &d.kn);
                rope(&mut x, p, &invf);
                k.extend(x);
                v.extend(row[QSA_V0 + kh * 256..][..256].iter().map(|&x| x as f64));
            }
            let irow = &d.idx[p * IR..][..IR];
            let mut iq = Vec::with_capacity(512);
            for h in 0..IDX_HEADS {
                let mut x = rms(&irow[h * 128..][..128], &d.iqn);
                rope(&mut x, p, &invf);
                iq.extend(x);
            }
            (rd(q), gate, rd(k), rd(v), rd(iq))
        };
        let rows: Vec<_> = (0..n).into_par_iter().map(per_pos).collect();
        let mut r = Ref { q: vec![], k: vec![], v: vec![], iq: vec![], pk: vec![], gate: vec![] };
        for (q, g, k, v, iq) in rows {
            r.q.extend(q);
            r.gate.extend(g);
            r.k.extend(k);
            r.v.extend(v);
            r.iq.extend(iq);
        }
        for g in 0..n / 4 {
            // mean in f32 like the reference (`keys.float().mean`), then norm + rope at 4g.
            let mean: Vec<f32> = (0..128)
                .map(|c| (0..4).map(|j| d.idx[(4 * g + j) * IR + 512 + c]).sum::<f32>() * 0.25)
                .collect();
            let mut x = rms(&mean, &d.ikn);
            rope(&mut x, 4 * g, &invf);
            r.pk.extend(rd(x));
        }
        r
    }

    /// Indexer scores of position p over its visible groups.
    fn scores(&self, p: usize) -> Vec<f64> {
        let nv = (p + 1) / 4;
        (0..nv)
            .map(|g| {
                let k = &self.pk[g * 128..][..128];
                (0..4)
                    .map(|h| {
                        let q = &self.iq[(p * 4 + h) * 128..][..128];
                        q.iter().zip(k).map(|(a, b)| a * b).sum::<f64>().max(0.0)
                    })
                    .sum::<f64>()
                    / 128f64.sqrt()
            })
            .collect()
    }

    /// Top-512 ascending (ties: lowest ids).
    fn select(scores: &[f64]) -> Vec<usize> {
        let mut ids: Vec<usize> = (0..scores.len()).collect();
        if ids.len() > KQ {
            ids.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
            ids.truncate(KQ);
            ids.sort();
        }
        ids
    }

    /// Gated attention output of position p over `groups` + its tail.
    fn attend(&self, p: usize, groups: &[usize]) -> Vec<f64> {
        let nv = (p + 1) / 4;
        let keys: Vec<usize> = groups.iter().flat_map(|&g| 4 * g..4 * g + 4).chain(4 * nv..=p).collect();
        let mut out = vec![0f64; QW];
        for h in 0..NUM_HEADS {
            let kh = h / 8;
            let q = &self.q[(p * NUM_HEADS + h) * 256..][..256];
            let logits: Vec<f64> = keys
                .iter()
                .map(|&j| q.iter().zip(&self.k[(j * 2 + kh) * 256..][..256]).map(|(a, b)| a * b).sum::<f64>() / 16.0)
                .collect();
            let mx = logits.iter().cloned().fold(f64::MIN, f64::max);
            let w: Vec<f64> = logits.iter().map(|l| (l - mx).exp()).collect();
            let z: f64 = w.iter().sum();
            for d in 0..256 {
                let o: f64 = keys.iter().zip(&w).map(|(&j, w)| w * self.v[(j * 2 + kh) * 256 + d]).sum::<f64>() / z;
                let g = self.gate[p * QW + h * 256 + d];
                out[h * 256 + d] = o / (1.0 + (-g).exp());
            }
        }
        out
    }

    /// Causal (all keys <= p) output.
    fn causal(&self, p: usize) -> Vec<f64> {
        let groups: Vec<usize> = (0..(p + 1) / 4).collect();
        self.attend(p, &groups)
    }
}

/// Device side: one cache, scratch and norm weights.
struct Gpu {
    s: Arc<Stream>,
    cache: QsaCache,
    sc: QsaScratch,
    norms: [Arc<Tensor<f32>>; 4],
    t_max: usize,
}

struct ChunkOut {
    o: Vec<f32>,
    sel: Vec<i32>,
}

impl Gpu {
    fn new(s: &Arc<Stream>, d: &Data, t_max: usize, max_seq: usize) -> Result<Self> {
        Ok(Self {
            s: s.clone(),
            cache: QsaCache::new(s, max_seq)?,
            sc: QsaScratch::new(s, t_max, max_seq)?,
            norms: [
                up(s, d.qn.clone(), &[HEAD_DIM])?,
                up(s, d.kn.clone(), &[HEAD_DIM])?,
                up(s, d.iqn.clone(), &[IDX_DIM])?,
                up(s, d.ikn.clone(), &[IDX_DIM])?,
            ],
            t_max,
        })
    }

    /// Uploads rows `pos0..pos0 + t` of `d` as the projection outputs.
    fn load_rows(&mut self, d: &Data, pos0: usize, t: usize) -> Result<()> {
        let t = t.min(self.t_max);
        let mut proj = vec![0f32; self.t_max * PR];
        proj[..t * PR].copy_from_slice(&d.proj[pos0 * PR..(pos0 + t) * PR]);
        let mut idx = vec![0f32; self.t_max * IR];
        idx[..t * IR].copy_from_slice(&d.idx[pos0 * IR..(pos0 + t) * IR]);
        self.sc.proj = up(&self.s, proj, &[self.t_max, PR])?;
        self.sc.idx = up(&self.s, idx, &[self.t_max, IR])?;
        Ok(())
    }

    fn chunk(&mut self, d: &Data, pos0: usize, t: usize, mode: Selection) -> Result<ChunkOut> {
        self.load_rows(d, pos0, t)?;
        let ctx = ExecutionContext::new(self.s.clone());
        let norms = QsaNorms { q: &self.norms[0], k: &self.norms[1], iq: &self.norms[2], ik: &self.norms[3] };
        let sp = StepBuf::temp(&self.s, pos0, t)?;
        qsa_core(&ctx, &norms, &sp.dev, pos0, t, &mut self.cache, &self.sc, mode)?;
        self.s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
        drop(ctx);
        let o = down(&self.s, &self.sc.o16)?[..t * QW].iter().map(|x| x.to_f32()).collect();
        let sel = down(&self.s, &self.sc.sel)?[..t * KQ].to_vec();
        Ok(ChunkOut { o, sel })
    }

    /// Runs `chunks` (lengths) from the cache's current length; returns the
    /// outputs (and selections) of every position, concatenated.
    fn run(&mut self, d: &Data, chunks: &[usize], mode: Selection) -> Result<ChunkOut> {
        let mut all = ChunkOut { o: vec![], sel: vec![] };
        for &t in chunks {
            let pos0 = self.cache.len;
            let c = self.chunk(d, pos0, t, mode)?;
            assert_eq!(self.cache.len, pos0 + t);
            all.o.extend(c.o);
            all.sel.extend(c.sel);
        }
        Ok(all)
    }

    /// (K, V, pooled, tail) bits for positions `0..len`.
    fn cache_bits(&self) -> Result<(Vec<u16>, Vec<u16>, Vec<u16>, Vec<u32>)> {
        let (n, ms) = (self.cache.len, self.cache.max_seq());
        let bits = |v: Vec<f16>| v.into_iter().map(|x| x.to_bits()).collect::<Vec<u16>>();
        let k = bits(down(&self.s, &self.cache.k)?);
        let v = bits(down(&self.s, &self.cache.v)?);
        let rows = |c: &[u16]| (0..2).flat_map(|h| c[h * ms * 256..][..n * 256].to_vec()).collect::<Vec<u16>>();
        let pk = bits(down(&self.s, &self.cache.pooled)?)[..n / 4 * 128].to_vec();
        let tail = down(&self.s, &self.cache.ik_tail[self.cache.cur])?[..n % 4 * 128].iter().map(|x| x.to_bits()).collect();
        Ok((rows(&k), rows(&v), pk, tail))
    }
}


/// rel-L2 of the GPU outputs of `rows` (positions `pos[i]`, output row i)
/// against `want(p)`.
fn check_rows(o: &[f32], rows: &[usize], want: impl Fn(usize) -> Vec<f64> + Sync) -> f64 {
    let pairs: Vec<(Vec<f64>, Vec<f64>)> = rows
        .par_iter()
        .map(|&p| (o[p * QW..][..QW].iter().map(|&x| x as f64).collect(), want(p)))
        .collect();
    let got: Vec<f64> = pairs.iter().flat_map(|(g, _)| g.clone()).collect();
    let exp: Vec<f64> = pairs.iter().flat_map(|(_, w)| w.clone()).collect();
    rel_l2(&got, &exp)
}

fn sel_row(sel: &[i32], p: usize) -> Vec<usize> {
    sel[p * KQ..][..KQ].iter().filter(|&&g| g >= 0).map(|&g| g as usize).collect()
}

/// GPU selection of row p vs the host top-512 of `scores`: (mismatched
/// groups, worst |score − threshold| among them relative to the row's
/// largest score; the threshold is often ~0 just past 512 groups).
fn sel_vs_host(gsel: &[usize], scores: &[f64]) -> (usize, f64) {
    let hsel = Ref::select(scores);
    if gsel == hsel.as_slice() {
        return (0, 0.0);
    }
    let mut sorted = scores.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let tau = sorted[KQ - 1];
    let g: std::collections::BTreeSet<_> = gsel.iter().collect();
    let h: std::collections::BTreeSet<_> = hsel.iter().collect();
    let diff: Vec<usize> = g.symmetric_difference(&h).map(|&&x| x).collect();
    let worst = diff.iter().map(|&x| (scores[x] - tau).abs() / sorted[0].max(1e-12)).fold(0.0, f64::max);
    (diff.len(), worst)
}

/// Cache contents after chunked prefill (groups spanning chunk boundaries,
/// chunks shorter than a group) match the host: K (normed + roped), V,
/// pooled keys (mean of 4 raw keys, normed, roped at the group start), the
/// raw tail; and every output equals causal attention (dense regime).
#[test]
fn prep_cache_and_dense_output_match_host() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let d = Data::new(301, 11, 1.5);
    let mut g = Gpu::new(&s, &d, 256, 512)?;
    let out = g.run(&d, &[1, 2, 34, 1, 2, 64, 196, 1], Selection::Auto)?;
    assert_eq!((g.cache.len, g.cache.cur), (301, 0));
    let r = Ref::new(&d, false);
    let (k, v, pk, tail) = g.cache_bits()?;
    let close = |got: &[u16], want: &[f64], what: &str| {
        let worst = got
            .iter()
            .zip(want)
            .map(|(&b, &w)| (f16::from_bits(b).to_f64() - w).abs() / w.abs().max(1.0))
            .fold(0.0, f64::max);
        assert!(worst < 1.2e-3, "{what}: worst rel err {worst}");
        eprintln!("{what}: worst rel err {worst:.2e}");
    };
    // Host k/v are [n, 2, 256]; the cache is [2, n, 256].
    let kv_t = |x: &[f64]| (0..2).flat_map(|h| (0..d.n).flat_map(move |p| x[(p * 2 + h) * 256..][..256].to_vec())).collect::<Vec<f64>>();
    close(&k, &kv_t(&r.k), "K cache");
    close(&v, &kv_t(&r.v), "V cache");
    close(&pk, &r.pk, "pooled keys");
    let tail_want: Vec<u32> = (300..301).flat_map(|p| d.idx[p * IR + 512..][..128].iter().map(|x| x.to_bits())).collect();
    assert_eq!(tail, tail_want, "raw tail");
    let rows: Vec<usize> = (0..d.n).collect();
    let e = check_rows(&out.o, &rows, |p| r.causal(p));
    eprintln!("dense outputs vs host causal: rel-L2 {e:.2e}");
    assert!(e < 1e-3, "rel-L2 {e}");
    Ok(())
}

/// Up to 512 complete groups (≤ 2051 tokens) QSA is causal attention: the
/// forced top-k path picks every group (ascending, −1 padded) and matches
/// the dense path and the host.
#[test]
fn sparse_path_equals_causal_up_to_2051_tokens() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let d = Data::new(2051, 21, 1.0);
    let chunks = [2048, 3];
    let mut a = Gpu::new(&s, &d, 2048, 4096)?;
    let da = a.run(&d, &chunks, Selection::Auto)?;
    let mut b = Gpu::new(&s, &d, 2048, 4096)?;
    let sp = b.run(&d, &chunks, Selection::Sparse)?;
    for p in 0..d.n {
        let nv = (p + 1) / 4;
        let want: Vec<i32> = (0..KQ as i32).map(|g| if (g as usize) < nv { g } else { -1 }).collect();
        assert_eq!(&sp.sel[p * KQ..][..KQ], want.as_slice(), "sel row {p}");
    }
    let a64: Vec<f64> = da.o.iter().map(|&x| x as f64).collect();
    let b64: Vec<f64> = sp.o.iter().map(|&x| x as f64).collect();
    let e_ab = rel_l2(&b64, &a64);
    let r = Ref::new(&d, false);
    let rows: Vec<usize> = (0..d.n).step_by(7).chain(2040..2051).collect();
    let e = check_rows(&sp.o, &rows, |p| r.causal(p));
    eprintln!("sparse vs dense rel-L2 {e_ab:.2e}; sparse vs host causal {e:.2e}");
    assert!(e_ab < 2e-4 && e < 1e-3);
    Ok(())
}

/// RoPE at positions near 64K (f32 angles up to ~65000 rad): K rows and
/// pooled keys written by a chunk at pos0 = 65000 match the host.
#[test]
fn rope_at_large_positions() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let (t, pos0) = (64, 65_000);
    let d = Data::new(t, 71, 1.0);
    let mut g = Gpu::new(&s, &d, t, 65_536)?;
    g.load_rows(&d, 0, t)?;
    g.cache.len = pos0;
    let ctx = ExecutionContext::new(s.clone());
    let norms = QsaNorms { q: &g.norms[0], k: &g.norms[1], iq: &g.norms[2], ik: &g.norms[3] };
    let sp = StepBuf::temp(&g.s, pos0, t)?;
    qsa_core(&ctx, &norms, &sp.dev, pos0, t, &mut g.cache, &g.sc, Selection::Auto)?;
    s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
    drop(ctx);
    let invf = rope_inv_freq();
    let kc = down(&s, &g.cache.k)?;
    let pk = down(&s, &g.cache.pooled)?;
    let mut worst = 0f64;
    for i in 0..t {
        for kh in 0..2 {
            let mut x = rms(&d.proj[i * PR + QSA_K0 + kh * 256..][..256], &d.kn);
            rope(&mut x, pos0 + i, &invf);
            let got = &kc[(kh * 65_536 + pos0 + i) * 256..][..256];
            for c in 0..256 {
                worst = worst.max((got[c].to_f64() - x[c]).abs() / x[c].abs().max(1.0));
            }
        }
    }
    for gi in 0..t / 4 {
        let mean: Vec<f32> =
            (0..128).map(|c| (0..4).map(|j| d.idx[(4 * gi + j) * IR + 512 + c]).sum::<f32>() * 0.25).collect();
        let mut x = rms(&mean, &d.ikn);
        rope(&mut x, pos0 + 4 * gi, &invf);
        let got = &pk[(pos0 / 4 + gi) * 128..][..128];
        for c in 0..128 {
            worst = worst.max((got[c].to_f64() - x[c]).abs() / x[c].abs().max(1.0));
        }
    }
    eprintln!("K / pooled keys at pos ~65000: worst rel err {worst:.2e}");
    assert!(worst < 1.2e-3);
    Ok(())
}

/// Sparse regime (up to 700 groups): GPU top-k vs the host top-k of host
/// scores (exact up to near ties), and outputs vs the host attention over
/// the GPU's selection (plus tail).
#[test]
fn sparse_selection_and_output_match_host() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let d = Data::new(2800, 31, 2.0);
    let mut g = Gpu::new(&s, &d, 2048, 4096)?;
    let out = g.run(&d, &[2048, 752], Selection::Auto)?;
    let r16 = Ref::new(&d, true);
    let r = Ref::new(&d, false);
    let rows: Vec<usize> = (2048..2800).collect();
    // Selection vs the host on f16-rounded iq / pooled keys (what the GPU
    // multiplies): only true near ties may differ.
    let stats: Vec<(usize, f64, usize, f64)> = rows
        .par_iter()
        .map(|&p| {
            let gs = sel_row(&out.sel, p);
            assert_eq!(gs.len(), ((p + 1) / 4).min(KQ), "row {p} pick count");
            assert!(gs.windows(2).all(|w| w[0] < w[1]), "row {p} not ascending");
            let (m16, w16) = sel_vs_host(&gs, &r16.scores(p));
            let (m, w) = sel_vs_host(&gs, &r.scores(p));
            (m16, w16, m, w)
        })
        .collect();
    let (mis16, worst16) = stats.iter().fold((0, 0f64), |a, s| (a.0 + s.0, a.1.max(s.1)));
    let (mis, worst) = stats.iter().fold((0, 0f64), |a, s| (a.0 + s.2, a.1.max(s.3)));
    eprintln!(
        "selection over {} rows: vs f16-input host {mis16} groups differ (worst gap {worst16:.1e}); vs f64 host {mis} differ (worst gap {worst:.1e})",
        rows.len()
    );
    assert!(worst16 < 1e-5, "selection differs beyond near ties: {worst16}");
    assert!(worst < 2e-3, "selection vs f64 host beyond f16 near ties: {worst}");
    let check: Vec<usize> = rows.iter().cloned().step_by(5).chain(2795..2800).collect();
    let e = check_rows(&out.o, &check, |p| r.attend(p, &sel_row(&out.sel, p)));
    let e16 = check_rows(&out.o, &check, |p| r16.attend(p, &sel_row(&out.sel, p)));
    eprintln!("sparse outputs (GPU selection): rel-L2 vs f64 host {e:.2e}, vs f16-storage host {e16:.2e}");
    assert!(e < 1e-3, "rel-L2 {e}");
    // Sanity: the selection matters here (sparse != causal for late rows).
    let ec = check_rows(&out.o, &[2799], |p| r.causal(p));
    assert!(ec > 1e-2, "sparse output equals causal ({ec}): selection not exercised");
    Ok(())
}

/// RESEARCH §12.3: a query that closes its group has no tail and competes
/// for its own group; when the group scores low it does not attend to
/// itself (reference behaviour).
#[test]
fn group_closing_query_may_miss_itself() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut d = Data::new(2600, 41, 1.0);
    // Indexer: dims 64..128 (not roped) of every iq head get +u, every raw
    // ik +u, except the last group (2596..2599, closed by row 2599), -u:
    // its pooled key scores 0, all others > 0.
    let u = lcg(77, 64, 1.0);
    for p in 0..d.n {
        let sign = if p >= 2596 { -3.0 } else { 3.0 };
        for h in 0..4 {
            for c in 0..64 {
                d.idx[p * IR + h * 128 + 64 + c] = 3.0 * u[c];
            }
        }
        for c in 0..64 {
            d.idx[p * IR + 512 + 64 + c] = sign * u[c];
        }
    }
    let mut g = Gpu::new(&s, &d, 2048, 4096)?;
    let out = g.run(&d, &[2048, 552], Selection::Auto)?;
    let r = Ref::new(&d, false);
    let own = 2599 / 4;
    let gs = sel_row(&out.sel, 2599);
    assert_eq!(r.scores(2599)[own], 0.0);
    assert!(!gs.contains(&own), "row 2599 picked its own zero-score group");
    // Row 2598 (unfinished group) attends to 2596..2598 through the tail.
    assert!(!sel_row(&out.sel, 2598).contains(&own));
    let e = check_rows(&out.o, &[2599, 2598, 2597, 2596, 2595], |p| r.attend(p, &sel_row(&out.sel, p)));
    let with_self: Vec<usize> = {
        let mut v = gs.clone();
        v.push(own);
        v
    };
    let e_self = check_rows(&out.o, &[2599], |p| r.attend(p, &with_self));
    eprintln!("closing rows vs host {e:.2e}; vs a self-including selection {e_self:.2e}");
    assert!(e < 1e-3 && e_self > 1e-2);
    Ok(())
}

/// Groups spanning chunk boundaries: one-shot prefill, ragged chunks and
/// T=1 decode steps leave bit-identical caches and the same selections, and
/// outputs agree (decode uses split-K + merge).
#[test]
fn chunked_and_decode_match_one_shot() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let d = Data::new(2700, 51, 4.0);
    let mut a = Gpu::new(&s, &d, 2048, 4096)?;
    let oa = a.run(&d, &[2048, 652], Selection::Auto)?;
    let mut b = Gpu::new(&s, &d, 2048, 4096)?;
    let ob = b.run(&d, &[1001, 2, 1, 514, 1047, 135], Selection::Auto)?;
    // Decode: prefill 2580, then 120 single-token steps on a small scratch.
    let mut c = Gpu::new(&s, &d, 2048, 4096)?;
    let mut oc = c.run(&d, &[2048, 532], Selection::Auto)?;
    c.sc = QsaScratch::new(&s, 16, 4096)?;
    c.t_max = 16;
    let t0 = Instant::now();
    let od = c.run(&d, &[1; 120], Selection::Auto)?;
    eprintln!("120 decode steps (incl. uploads/downloads) {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    oc.o.extend(od.o);
    oc.sel.extend(od.sel);
    let (ca, cb, cc) = (a.cache_bits()?, b.cache_bits()?, c.cache_bits()?);
    assert!(ca == cb, "chunked cache differs from one-shot");
    assert!(ca == cc, "decode cache differs from one-shot");
    for p in 2052..2700 {
        let sa = sel_row(&oa.sel, p);
        assert_eq!(sa, sel_row(&ob.sel, p), "chunked sel row {p}");
        assert_eq!(sa, sel_row(&oc.sel, p), "decode sel row {p}");
    }
    let f = |v: &[f32]| v.iter().map(|&x| x as f64).collect::<Vec<f64>>();
    let (fa, fb, fc) = (f(&oa.o), f(&ob.o), f(&oc.o));
    let e_b = rel_l2(&fb, &fa);
    let e_c = rel_l2(&fc[2580 * QW..], &fa[2580 * QW..]);
    eprintln!("chunked vs one-shot rel-L2 {e_b:.2e}; decode vs prefill (last 120) {e_c:.2e}");
    assert!(e_b < 2e-4 && e_c < 5e-4);
    Ok(())
}

/// `qsa_topk` at 16K visible groups (64K context) against a host sort of the
/// GPU's own f32 scores (exact, ties to the lowest id); the scores against a
/// host f64 dot product of the same f16 inputs; massive ties and all-zero
/// rows.
#[test]
fn topk_at_16k_groups_matches_host_sort() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let max_seq = 65536;
    let groups = max_seq / IDX_RATIO;
    let t = 64;
    let pos0 = max_seq - t;
    let d = Data::new(1, 1, 1.0); // norms only
    let mut g = Gpu::new(&s, &d, t, max_seq)?;
    assert_eq!(g.sc.scores.shape()[0] as usize, 64);
    for case in 0..3 {
        let mut pk = lcg(600 + case, groups * 128, 1.0);
        let iq = lcg(700 + case, t * 512, 1.0);
        if case == 1 {
            // 40 distinct keys repeated: ties at the threshold.
            for gi in 0..groups {
                let src = (gi * 7919) % 40;
                let row: Vec<f32> = pk[src * 128..][..128].to_vec();
                pk[gi * 128..][..128].copy_from_slice(&row);
            }
        }
        if case == 2 {
            // Every key anti-aligned with every query on dims 64.. (and 0
            // elsewhere): all scores are 0, the lowest 512 ids win.
            for gi in 0..groups {
                for c in 0..128 {
                    pk[gi * 128 + c] = if c >= 64 { -0.5 } else { 0.0 };
                }
            }
        }
        let iq = if case == 2 {
            (0..t * 512).map(|i| if i % 128 >= 64 { 0.5 } else { 0.0 }).collect()
        } else {
            iq
        };
        let pk16: Vec<f16> = pk.iter().map(|&x| f16::from_f32(x)).collect();
        let iq16: Vec<f16> = iq.iter().map(|&x| f16::from_f32(x)).collect();
        g.cache.pooled = up(&s, pk16.clone(), &[groups, 128])?;
        g.sc.iq = up(&s, iq16.clone(), &[t, 512])?;
        let ctx = ExecutionContext::new(s.clone());
        let t0 = Instant::now();
        let sp = StepBuf::temp(&g.s, pos0, t)?;
        qsa_select(&ctx, &sp.dev, pos0, t, &g.cache, &g.sc)?;
        s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
        eprintln!("case {case}: scores + top-k, 64 rows x 16K groups: {:.2} ms", t0.elapsed().as_secs_f64() * 1e3);
        drop(ctx);
        let sel = down(&s, &g.sc.sel)?;
        let sc = down(&s, &g.sc.scores)?;
        let gw = groups;
        let worst = (0..t)
            .into_par_iter()
            .map(|r| {
                let nv = (pos0 + r + 1) / 4;
                let row = &sc[r * gw..][..nv];
                let mut ids: Vec<usize> = (0..nv).collect();
                ids.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
                ids.truncate(KQ);
                ids.sort();
                let got: Vec<usize> = sel[r * KQ..][..KQ].iter().map(|&x| x as usize).collect();
                assert_eq!(got, ids, "case {case} row {r}: top-k differs from the host sort");
                // Scores vs f64 of the same f16 inputs (spot-check 64 groups).
                let mut w = 0f64;
                for gi in (0..nv).step_by(nv / 64) {
                    let want = (0..4)
                        .map(|h| {
                            (0..128)
                                .map(|c| iq16[r * 512 + h * 128 + c].to_f64() * pk16[gi * 128 + c].to_f64())
                                .sum::<f64>()
                                .max(0.0)
                        })
                        .sum::<f64>()
                        / 128f64.sqrt();
                    w = w.max((row[gi] as f64 - want).abs() / want.abs().max(1.0));
                }
                w
            })
            .reduce(|| 0.0, f64::max);
        eprintln!("case {case}: scores vs f64 worst rel err {worst:.2e}");
        assert!(worst < 1e-5);
    }
    Ok(())
}

/// Score sub-blocks (a context long enough that the 128 MiB budget holds
/// fewer rows than the chunk) select the same groups as one block.
#[test]
fn score_subblocks_match_single_block() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let (t, pos0) = (600, 4000);
    let big = 262_144; // 65536 groups -> 512 score rows
    assert_eq!(score_rows(2048, big), 512);
    let d = Data::new(1, 2, 1.0);
    let groups = (pos0 + t) / 4;
    let pk: Vec<f16> = lcg(81, groups * 128, 1.0).iter().map(|&x| f16::from_f32(x)).collect();
    let iq: Vec<f16> = lcg(82, t * 512, 1.0).iter().map(|&x| f16::from_f32(x)).collect();
    let mut sels = vec![];
    for max_seq in [8192, big] {
        let mut g = Gpu::new(&s, &d, t, max_seq)?;
        let mut pkm = pk.clone();
        pkm.resize(max_seq / 4 * 128, f16::ZERO);
        g.cache.pooled = up(&s, pkm, &[max_seq / 4, 128])?;
        g.sc.iq = up(&s, iq.clone(), &[t, 512])?;
        let ctx = ExecutionContext::new(s.clone());
        let sp = StepBuf::temp(&g.s, pos0, t)?;
        qsa_select(&ctx, &sp.dev, pos0, t, &g.cache, &g.sc)?;
        s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
        drop(ctx);
        sels.push(down(&s, &g.sc.sel)?);
    }
    assert!(sels[0] == sels[1], "sub-blocked selection differs");
    Ok(())
}

/// `len` bookkeeping: chunks must start at `len`, may not pass `max_seq` or
/// `t_max`; `reset` empties the cache; a reset cache reproduces the first
/// run.
#[test]
fn cache_len_handling() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let d = Data::new(80, 61, 1.0);
    let mut g = Gpu::new(&s, &d, 32, 64)?;
    let first = g.run(&d, &[13, 19], Selection::Auto)?;
    assert_eq!((g.cache.len, g.cache.cur), (32, 0));
    assert!(g.chunk(&d, 31, 1, Selection::Auto).is_err(), "pos0 != len accepted");
    assert!(g.chunk(&d, 32, 33, Selection::Auto).is_err(), "t > t_max accepted");
    g.cache.len = 60;
    assert!(g.chunk(&d, 60, 5, Selection::Auto).is_err(), "pos0 + t > max_seq accepted");
    assert_eq!(g.cache.len, 60);
    g.cache.reset();
    assert_eq!((g.cache.len, g.cache.cur), (0, 0));
    let again = g.run(&d, &[13, 19], Selection::Auto)?;
    assert!(first.o == again.o, "reset cache does not reproduce the first run");
    g.run(&d, &[1, 1, 1], Selection::Auto)?;
    assert_eq!((g.cache.len, g.cache.cur), (35, 1));
    Ok(())
}

/// Timings of `qsa_core` (no projections): decode T=1 at 4K / 32K context
/// and a 2048-row prefill chunk at pos0 0 and 30K. Random data.
#[test]
#[ignore]
fn qsa_timings() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let max_seq = 34_816;
    let d = Data::new(2048, 91, 1.5);
    let mut g = Gpu::new(&s, &d, 2048, max_seq)?;
    let mut small = QsaScratch::new(&s, 16, max_seq)?;
    // Uploads chunk rows 0..t of `d` (any position: the data repeats).
    let time = |g: &mut Gpu, pos0: usize, t: usize, reps: usize| -> Result<f64> {
        let mut best = f64::MAX;
        for _ in 0..reps {
            g.cache.len = pos0;
            let ctx = ExecutionContext::new(g.s.clone());
            g.s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
            let t0 = Instant::now();
            let norms = QsaNorms { q: &g.norms[0], k: &g.norms[1], iq: &g.norms[2], ik: &g.norms[3] };
            let sp = StepBuf::temp(&g.s, pos0, t)?;
            qsa_core(&ctx, &norms, &sp.dev, pos0, t, &mut g.cache, &g.sc, Selection::Auto)?;
            g.s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
            best = best.min(t0.elapsed().as_secs_f64() * 1e3);
        }
        Ok(best)
    };
    g.load_rows(&d, 0, 2048)?;
    // Fill the cache to 32K + a bit with 2048-row chunks of the same data.
    let mut fill = Vec::new();
    for c in 0..17 {
        let ctx = ExecutionContext::new(s.clone());
        let t0 = Instant::now();
        let norms = QsaNorms { q: &g.norms[0], k: &g.norms[1], iq: &g.norms[2], ik: &g.norms[3] };
        let sp = StepBuf::temp(&s, c * 2048, 2048)?;
        qsa_core(&ctx, &norms, &sp.dev, c * 2048, 2048, &mut g.cache, &g.sc, Selection::Auto)?;
        s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
        fill.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    eprintln!("fill chunks (ms): {:?}", fill.iter().map(|x| (x * 10.0).round() / 10.0).collect::<Vec<_>>());
    let p0 = time(&mut g, 0, 2048, 3)?;
    let p30 = time(&mut g, 30_720, 2048, 3)?;
    std::mem::swap(&mut g.sc, &mut small);
    g.t_max = 16;
    g.load_rows(&d, 0, 1)?;
    let d4 = time(&mut g, 4096, 1, 20)?;
    let d32 = time(&mut g, 32_768, 1, 20)?;
    eprintln!("qsa_core: prefill 2048 @0 {p0:.2} ms, @30K {p30:.2} ms; decode T=1 @4K {d4:.3} ms, @32K {d32:.3} ms");
    // Stage breakdown (each stage alone, best of 20).
    let stage = |g: &Gpu, pos0: usize, t: usize, which: usize| -> Result<f64> {
        let mut best = f64::MAX;
        for _ in 0..20 {
            let ctx = ExecutionContext::new(g.s.clone());
            g.s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
            let t0 = Instant::now();
            let norms = QsaNorms { q: &g.norms[0], k: &g.norms[1], iq: &g.norms[2], ik: &g.norms[3] };
            let sp = StepBuf::temp(&g.s, pos0, t)?;
            match which {
                0 => grout::qwen4::qsa::qsa_prep_launch(&ctx, &norms, &sp.dev, pos0, t, &g.cache, &g.sc)?,
                1 => qsa_select(&ctx, &sp.dev, pos0, t, &g.cache, &g.sc)?,
                _ => grout::qwen4::qsa::qsa_attend_launch(&ctx, &sp.dev, pos0, t, &g.cache, &g.sc, false)?,
            }
            g.s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
            best = best.min(t0.elapsed().as_secs_f64() * 1e3);
        }
        Ok(best)
    };
    for (pos0, t) in [(4096, 1), (32_768, 1)] {
        eprintln!(
            "  T={t} @{pos0}: prep+pool {:.3} ms, scores+topk {:.3} ms, attend {:.3} ms",
            stage(&g, pos0, t, 0)?,
            stage(&g, pos0, t, 1)?,
            stage(&g, pos0, t, 2)?
        );
    }
    std::mem::swap(&mut g.sc, &mut small);
    g.t_max = 2048;
    g.load_rows(&d, 0, 2048)?;
    eprintln!(
        "  T=2048 @30720: prep+pool {:.3} ms, scores+topk {:.3} ms, attend {:.3} ms",
        stage(&g, 30_720, 2048, 0)?,
        stage(&g, 30_720, 2048, 1)?,
        stage(&g, 30_720, 2048, 2)?
    );
    Ok(())
}

/// G2: real layer 3 weights + the reference's `attn.m` → `attn.y_m16` and
/// `sel` (PLAN §3; needs E's `load_layer` / `linear_q8` and F's op dumps,
/// format in `src/qwen4/REFERENCE.md` / `scripts/qwen4_reference.py`).
/// `GROUT_QWEN4_MODEL` (RadixArk dir), `GROUT_QWEN4_OPS` (op dump dir).
#[test]
#[ignore]
fn g2_layer3_matches_reference() -> Result<()> {
    use grout::qwen4::config::Qwen4Config;
    use grout::qwen4::qsa::qsa_block;
    use grout::qwen4::weights::{Mixer, load_layer};
    use std::path::PathBuf;
    let Some(s) = gpu() else { return Ok(()) };
    let model = PathBuf::from(
        std::env::var("GROUT_QWEN4_MODEL").unwrap_or("/home/jason/src/hf_models/qwen4_35b_a3b_nvfp4".into()),
    );
    let ops = PathBuf::from(
        std::env::var("GROUT_QWEN4_OPS").unwrap_or("/home/jason/src/hf_models/qwen4_ref/ops_code3072_emu".into()),
    );
    let file = ops.join("L3.safetensors");
    if !file.exists() {
        eprintln!("skipping: no {}", file.display());
        return Ok(());
    }
    let bytes = std::fs::read(&file)?;
    let st = safetensors::SafeTensors::deserialize(&bytes)?;
    let f32s = |name: &str| -> Result<(Vec<f32>, Vec<usize>)> {
        let t = st.tensor(name)?;
        Ok((t.data().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(), t.shape().to_vec()))
    };
    let (m, shape) = f32s("attn.m")?;
    let (y_ref, _) = f32s("attn.y_m16")?;
    let st_sel = st.tensor("sel")?;
    let sel_ref: Vec<i32> = st_sel.data().chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
    let n = shape[0];
    let cfg = Qwen4Config::from_model_dir(&model)?;
    let lw = load_layer(&model, &cfg, 3, &s)?;
    let Mixer::Qsa(w) = &lw.mixer else { anyhow::bail!("layer 3 is not QSA") };
    let t_max = 2048;
    let max_seq = n.next_multiple_of(1024);
    let mut cache = QsaCache::new(&s, max_seq)?;
    let sc = QsaScratch::new(&s, t_max, max_seq)?;
    let y = up(&s, vec![0f32; t_max * HIDDEN], &[t_max, HIDDEN])?;
    let (mut y_all, mut sel_all, mut sparse_rows) = (vec![], vec![], vec![]);
    for pos0 in (0..n).step_by(t_max) {
        let t = t_max.min(n - pos0);
        let mut mh = vec![f16::ZERO; t_max * HIDDEN];
        for (i, x) in m[pos0 * HIDDEN..(pos0 + t) * HIDDEN].iter().enumerate() {
            mh[i] = f16::from_f32(*x);
        }
        let md = up(&s, mh, &[t_max, HIDDEN])?;
        let ctx = ExecutionContext::new(s.clone());
        let sp = StepBuf::temp(&s, pos0, t)?;
        qsa_block(&ctx, w, &md, &sp.dev, pos0, t, &mut cache, &sc, &y)?;
        s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
        drop(ctx);
        y_all.extend_from_slice(&down(&s, &y)?[..t * HIDDEN]);
        sel_all.extend_from_slice(&down(&s, &sc.sel)?[..t * KQ]);
        // A chunk whose last row sees <= 512 groups runs dense and leaves `sel` unwritten.
        if (pos0 + t) / 4 > KQ {
            sparse_rows.extend((pos0..pos0 + t).filter(|p| (p + 1) / 4 > KQ));
        }
    }
    let f = |v: &[f32]| v.iter().map(|&x| x as f64).collect::<Vec<f64>>();
    let (yg, yr) = (f(&y_all), f(&y_ref));
    let e = rel_l2(&yg, &yr);
    let dot: f64 = yg.iter().zip(&yr).map(|(a, b)| a * b).sum();
    let cos = dot / (yg.iter().map(|a| a * a).sum::<f64>().sqrt() * yr.iter().map(|a| a * a).sum::<f64>().sqrt());
    // Selection agreement on the sparse rows (dense chunks leave `sel` unwritten).
    let (mut agree, mut total) = (0usize, 0usize);
    for p in sparse_rows {
        let g: std::collections::BTreeSet<i32> = sel_all[p * KQ..][..KQ].iter().cloned().collect();
        let r: std::collections::BTreeSet<i32> = sel_ref[p * KQ..][..KQ].iter().cloned().collect();
        agree += g.intersection(&r).count();
        total += KQ;
    }
    eprintln!("G2 layer 3 ({n} tokens): y rel-L2 {e:.2e}, cosine {cos:.6}; sel agreement {agree}/{total}");
    assert!(e <= 3e-3 && cos >= 0.9999);
    if total > 0 {
        assert!(agree as f64 >= 0.995 * total as f64);
    }
    Ok(())
}
