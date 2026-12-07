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
use grout::qwen4::qsa::{
    KvFormat, QsaCache, QsaFormat, QsaNorms, QsaScratch, Selection, qsa_core, qsa_select, qsa_select_scored, score_rows,
};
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
        self.attend_kv(p, groups, &|j, kh| {
            (&self.k[(j * 2 + kh) * 256..][..256], &self.v[(j * 2 + kh) * 256..][..256])
        })
    }

    /// `attend` with K / V rows of position j, kv head kh from `kv(j, kh)`.
    #[allow(clippy::type_complexity)]
    fn attend_kv<'a>(&self, p: usize, groups: &[usize], kv: &dyn Fn(usize, usize) -> (&'a [f64], &'a [f64])) -> Vec<f64> {
        let nv = (p + 1) / 4;
        let keys: Vec<usize> = groups.iter().flat_map(|&g| 4 * g..4 * g + 4).chain(4 * nv..=p).collect();
        let mut out = vec![0f64; QW];
        for h in 0..NUM_HEADS {
            let kh = h / 8;
            let q = &self.q[(p * NUM_HEADS + h) * 256..][..256];
            let logits: Vec<f64> = keys
                .iter()
                .map(|&j| q.iter().zip(kv(j, kh).0).map(|(a, b)| a * b).sum::<f64>() / 16.0)
                .collect();
            let mx = logits.iter().cloned().fold(f64::MIN, f64::max);
            let w: Vec<f64> = logits.iter().map(|l| (l - mx).exp()).collect();
            let z: f64 = w.iter().sum();
            for d in 0..256 {
                let o: f64 = keys.iter().zip(&w).map(|(&j, w)| w * kv(j, kh).1[d]).sum::<f64>() / z;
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
        Self::with_fmt(s, d, t_max, max_seq, QsaFormat::F16)
    }

    fn with_fmt(s: &Arc<Stream>, d: &Data, t_max: usize, max_seq: usize, fmt: QsaFormat) -> Result<Self> {
        Ok(Self {
            s: s.clone(),
            cache: QsaCache::new(s, max_seq, fmt)?,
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
        let kv = bits(down(&self.s, &self.cache.kv)?);
        let rows = |w: usize| (0..2).flat_map(|h| kv[(w * 2 + h) * ms * 256..][..n * 256].to_vec()).collect::<Vec<u16>>();
        let pk = bits(down(&self.s, &self.cache.pooled)?)[..n / 4 * 128].to_vec();
        let tail = down(&self.s, &self.cache.ik_tail[self.cache.cur])?[..n % 4 * 128].iter().map(|x| x.to_bits()).collect();
        Ok((rows(0), rows(1), pk, tail))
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
    let kc = down(&s, &g.cache.kv)?;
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
        // The materialized path (its score rows are checked below), then
        // `qsa_select` (the streaming path at this depth): same selection.
        qsa_select_scored(&ctx, &sp.dev, pos0, t, &g.cache, &g.sc)?;
        s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
        eprintln!("case {case}: scores + top-k, 64 rows x 16K groups: {:.2} ms", t0.elapsed().as_secs_f64() * 1e3);
        let sel = down(&s, &g.sc.sel)?;
        let sc = down(&s, &g.sc.scores)?;
        qsa_select(&ctx, &sp.dev, pos0, t, &g.cache, &g.sc)?;
        s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
        drop(ctx);
        assert_eq!(down(&s, &g.sc.sel)?, sel, "case {case}: qsa_select differs from the materialized path");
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
    let mut cache = QsaCache::new(&s, max_seq, QsaFormat::F16)?;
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

// ---------------------------------------------------------------- KV formats

const E2M1: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Value of an e4m3fn byte.
fn e4m3_value(b: u8) -> f64 {
    let s = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0xf) as i32;
    let m = (b & 7) as f64;
    s * if e == 0 { m / 8.0 * 2f64.powi(-6) } else { (1.0 + m / 8.0) * 2f64.powi(e - 7) }
}

/// e4m3fn byte of `x`: round to nearest even, saturating at 448.
fn e4m3_rne(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80 } else { 0 };
    let a = x.abs() as f64;
    let lo = (0..=0x7eu8).rev().find(|&b| e4m3_value(b) <= a).unwrap_or(0);
    if lo == 0x7e {
        return sign | lo;
    }
    let hi = lo + 1;
    let (dl, dh) = (a - e4m3_value(lo), e4m3_value(hi) - a);
    sign | if dl < dh || (dl == dh && lo % 2 == 0) { lo } else { hi }
}

/// vLLM `_store_qat_row` of 16 values: (4-bit codes, scale byte).
fn nvfp4_host(x: &[f32]) -> ([u8; 16], u8) {
    let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let s = (amax * (1.0f32 / 6.0f32)).clamp(2f32.powi(-9), 448.0);
    let sb = e4m3_rne(s);
    let sf = e4m3_value(sb) as f32;
    let mut c = [0u8; 16];
    for (i, &v) in x.iter().enumerate() {
        let a = v.abs();
        let n = (a > 0.25 * sf) as u8
            + (a >= 0.75 * sf) as u8
            + (a > 1.25 * sf) as u8
            + (a >= 1.75 * sf) as u8
            + (a > 2.5 * sf) as u8
            + (a >= 3.5 * sf) as u8
            + (a > 5.0 * sf) as u8;
        c[i] = n | if v.is_sign_negative() { 8 } else { 0 };
    }
    (c, sb)
}

/// int8 rows of 64: (codes, f16 scale) as the kernel's exact rule.
fn int8_host(x: &[f32]) -> (Vec<i8>, f16) {
    let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let d16 = f16::from_f32(amax / 127.0);
    let d = d16.to_f64();
    let q = x.iter().map(|&v| if d > 0.0 { (v as f64 / d).round().clamp(-127.0, 127.0) as i8 } else { 0 }).collect();
    (q, d16)
}

/// Dequantized `[4, n, 256]` K/V (block w*2 + kvh) of a quantized cache.
fn dequant_cache(g: &Gpu) -> Result<Vec<f64>> {
    let (n, ms) = (g.cache.len, g.cache.max_seq());
    let mut out = vec![0f64; 4 * n * 256];
    match g.cache.fmt.kv {
        KvFormat::Int8 => {
            let c = down(&g.s, &g.cache.kv8)?;
            let d = down(&g.s, &g.cache.kv8s)?;
            for b in 0..4 {
                for p in 0..n {
                    for i in 0..256 {
                        out[(b * n + p) * 256 + i] =
                            r16(c[(b * ms + p) * 256 + i] as f64 * d[(b * ms + p) * 4 + i / 64].to_f64());
                    }
                }
            }
        }
        KvFormat::Nvfp4 => {
            let c = down(&g.s, &g.cache.kv4)?;
            let sc = down(&g.s, &g.cache.kv4s)?;
            for b in 0..4 {
                for p in 0..n {
                    for i in 0..256 {
                        let byte = c[(b * ms + p) * 128 + i / 2];
                        let code = if i % 2 == 0 { byte & 15 } else { byte >> 4 };
                        let mag = E2M1[(code & 7) as usize] * e4m3_value(sc[(b * ms + p) * 16 + i / 16]);
                        out[(b * n + p) * 256 + i] = if code & 8 != 0 { -mag } else { mag };
                    }
                }
            }
        }
        KvFormat::F16 => anyhow::bail!("not quantized"),
    }
    Ok(out)
}

fn fmt(kv: KvFormat, own: bool, indexer_fp8: bool) -> QsaFormat {
    QsaFormat { kv, own, indexer_fp8 }
}

/// V rows (raw projection f32, written by `qsa_prep` without further
/// arithmetic) with rounding-boundary cases; the cache bytes must equal a
/// host encoding bit for bit. K (normed + roped on the GPU in f32) is
/// checked against a host encoding of the host's K up to boundary flips.
#[test]
fn kv_quant_rounding_matches_exact_host() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let n = 1024;
    let mut d = Data::new(n, 5, 1.0);
    let noise = lcg(9, n * 512, 1.0);
    for kv in [KvFormat::Nvfp4, KvFormat::Int8] {
        let blk = if kv == KvFormat::Nvfp4 { 16 } else { 64 };
        // V columns QSA_V0 .. QSA_V0 + 512 of every row, in blocks.
        for p in 0..n {
            for b in 0..512 / blk {
                let gi = p * (512 / blk) + b;
                let r = &noise[gi * blk % (n * 512 - blk)..][..blk];
                let scale = 2f32.powi((gi % 48) as i32 - 30);
                let x = &mut d.proj[p * PR + QSA_V0 + b * blk..][..blk];
                match gi % 9 {
                    0 if gi % 81 == 0 => x.iter_mut().for_each(|v| *v = 0.0),
                    1 if gi % 27 == 1 => x.iter_mut().zip(r).for_each(|(v, &n)| *v = if n < 0.0 { -0.0 } else { 0.0 }),
                    2..=5 => {
                        // amax first, then values on the decision boundaries
                        // of its scale (exact, -1 ulp, +1 ulp).
                        let amax = scale * (1.0 + r[0].abs());
                        x[0] = if r[1] < 0.0 { -amax } else { amax };
                        let step = if kv == KvFormat::Nvfp4 {
                            e4m3_value(e4m3_rne((amax * (1.0f32 / 6.0)).clamp(2f32.powi(-9), 448.0))) as f32
                        } else {
                            f16::from_f32(amax / 127.0).to_f32()
                        };
                        const MID: [f32; 7] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];
                        for j in 1..blk {
                            let m = if kv == KvFormat::Nvfp4 { MID[j % 7] } else { ((j as f32 * 3.97) % 126.0).floor() + 0.5 };
                            let v = m * step;
                            let v = match gi % 9 {
                                _ if v == 0.0 => v,
                                2 | 3 => v,
                                4 => f32::from_bits(v.to_bits() - 1),
                                _ => f32::from_bits(v.to_bits() + 1),
                            };
                            x[j] = if r[j] < 0.0 { -v } else { v };
                        }
                    }
                    6 if kv == KvFormat::Nvfp4 => {
                        // amax * (1/6) on an e4m3 rounding midpoint.
                        let e = (gi % 14) as u8 + 9;
                        let mid = ((e4m3_value(e) + e4m3_value(e + 1)) / 2.0) as f32;
                        let mut amax = mid * 6.0;
                        for k in -8i32..=8 {
                            let a = f32::from_bits((mid * 6.0).to_bits().wrapping_add_signed(k));
                            if a * (1.0f32 / 6.0) == mid {
                                amax = a;
                                break;
                            }
                        }
                        x.iter_mut().zip(r).for_each(|(v, &n)| *v = n * amax * 0.9);
                        x[gi % blk] = amax;
                    }
                    _ => x.iter_mut().zip(r).for_each(|(v, &n)| *v = n * scale),
                }
            }
        }
        for own in [true, false] {
            let mut g = Gpu::with_fmt(&s, &d, n, n, fmt(kv, own, false))?;
            g.run(&d, &[n], Selection::Auto)?;
            let ms = g.cache.max_seq();
            let r = Ref::new(&d, false);
            // Host bytes of one 256-value row: (codes, scales) flattened.
            let host_row = |x: &[f32]| -> (Vec<u8>, Vec<u8>) {
                if kv == KvFormat::Nvfp4 {
                    let (mut c, mut sc) = (vec![], vec![]);
                    for b in x.chunks_exact(16) {
                        let (q, sb) = nvfp4_host(b);
                        c.extend((0..8).map(|i| q[2 * i] | (q[2 * i + 1] << 4)));
                        sc.push(sb);
                    }
                    (c, sc)
                } else {
                    let (mut c, mut sc) = (vec![], vec![]);
                    for b in x.chunks_exact(64) {
                        let (q, d16) = int8_host(b);
                        c.extend(q.iter().map(|&v| v as u8));
                        sc.extend(d16.to_bits().to_le_bytes());
                    }
                    (c, sc)
                }
            };
            let (codes, scales): (Vec<u8>, Vec<u8>) = if kv == KvFormat::Nvfp4 {
                (down(&s, &g.cache.kv4)?, down(&s, &g.cache.kv4s)?)
            } else {
                (
                    down(&s, &g.cache.kv8)?.iter().map(|&v| v as u8).collect(),
                    down(&s, &g.cache.kv8s)?.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect(),
                )
            };
            let (cw, sw) = if kv == KvFormat::Nvfp4 { (128, 16) } else { (256, 8) };
            let (mut kbad, mut ktot) = (0usize, 0usize);
            for p in 0..n {
                for kh in 0..2 {
                    let vin = &d.proj[p * PR + QSA_V0 + kh * 256..][..256];
                    let kin: Vec<f32> = r.k[(p * 2 + kh) * 256..][..256].iter().map(|&x| x as f32).collect();
                    for (w, x) in [(0usize, &kin[..]), (1, vin)] {
                        let row = (w * 2 + kh) * ms + p;
                        let (hc, hs) = host_row(x);
                        let (gc, gs) = (&codes[row * cw..][..cw], &scales[row * sw..][..sw]);
                        if w == 1 {
                            assert_eq!(gs, hs.as_slice(), "{kv:?} own={own}: V scales of row {p} head {kh}");
                            assert_eq!(gc, hc.as_slice(), "{kv:?} own={own}: V codes of row {p} head {kh}");
                        } else {
                            ktot += cw;
                            kbad += gc.iter().zip(&hc).filter(|(a, b)| a != b).count();
                        }
                    }
                }
            }
            eprintln!("{kv:?} own={own}: V bytes exact; K code bytes differing from a host encoding of f64 K: {kbad}/{ktot}");
            assert!((kbad as f64) < 2e-3 * ktot as f64);
        }
    }
    Ok(())
}

/// Quantized caches end to end (sparse regime, 2048 + 752 rows, then 40
/// T=1 decode steps): the selection equals the f16 cache's (the indexer
/// does not read K/V); outputs match host attention over the dequantized
/// cache bytes (`own`) or, for `own == false`, over exact keys of the
/// query's own chunk and dequantized earlier keys.
#[test]
fn quantized_kv_attention_matches_host() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let d = Data::new(2840, 33, 2.0);
    let r = Ref::new(&d, false);
    let r16k = Ref::new(&d, true);
    let chunks: Vec<usize> = [2048, 752].into_iter().chain(std::iter::repeat_n(1, 40)).collect();
    let run = |f: QsaFormat| -> Result<(Gpu, ChunkOut)> {
        let mut g = Gpu::with_fmt(&s, &d, 2048, 4096, f)?;
        let mut o = g.run(&d, &chunks[..2], Selection::Auto)?;
        g.sc = QsaScratch::new(&s, 16, 4096)?;
        g.t_max = 16;
        let od = g.run(&d, &chunks[2..], Selection::Auto)?;
        o.o.extend(od.o);
        o.sel.extend(od.sel);
        Ok((g, o))
    };
    let (_, base) = run(QsaFormat::F16)?;
    for (kv, own) in [(KvFormat::Nvfp4, true), (KvFormat::Nvfp4, false), (KvFormat::Int8, true), (KvFormat::Int8, false)] {
        let (g, o) = run(fmt(kv, own, false))?;
        assert!(o.sel == base.sel, "{kv:?}: selection differs from the f16 cache's");
        let dq = dequant_cache(&g)?;
        let n = g.cache.len;
        // Chunk start of position p for the exact own-chunk copy: prefill
        // chunks only (decode steps, t <= 4, read their own K/V from the cache).
        let start = |p: usize| if p < 2048 { 0 } else if p < 2800 { 2048 } else { usize::MAX };
        let check: Vec<usize> = (2048..2800).step_by(9).chain(2795..2840).collect();
        let e = check_rows(&o.o, &check, |p| {
            let cs = if own { usize::MAX } else { start(p) };
            r.attend_kv(p, &sel_row(&o.sel, p), &|j, kh| {
                if j >= cs {
                    (&r16k.k[(j * 2 + kh) * 256..][..256], &r16k.v[(j * 2 + kh) * 256..][..256])
                } else {
                    (&dq[(kh * n + j) * 256..][..256], &dq[((2 + kh) * n + j) * 256..][..256])
                }
            })
        });
        let eb = rel_l2(
            &o.o[2048 * QW..].iter().map(|&x| x as f64).collect::<Vec<_>>(),
            &base.o[2048 * QW..].iter().map(|&x| x as f64).collect::<Vec<_>>(),
        );
        eprintln!("{kv:?} own={own}: outputs vs host over the cache's values rel-L2 {e:.2e}; vs f16 cache {eb:.2e}");
        assert!(e < 1e-3, "rel-L2 {e}");
    }
    Ok(())
}

/// fp8 (e4m3) pooled indexer keys: bytes are the RNE e4m3 of the pooled key
/// (vs the host's f64 key: equal except near rounding midpoints); the
/// selection equals a host top-k of f16 iq × the GPU's e4m3 keys up to near
/// ties; outputs match host attention over the GPU selection.
#[test]
fn fp8_pooled_keys_and_selection() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let d = Data::new(2800, 31, 2.0);
    let mut g = Gpu::with_fmt(&s, &d, 2048, 4096, fmt(KvFormat::F16, true, true))?;
    let out = g.run(&d, &[2048, 752], Selection::Auto)?;
    let r = Ref::new(&d, false);
    let mut r8 = Ref::new(&d, true);
    let pk8 = down(&s, &g.cache.pooled8)?;
    let ng = d.n / 4;
    let mut bad = 0;
    for i in 0..ng * 128 {
        let want = e4m3_rne(r.pk[i] as f32);
        if pk8[i] != want {
            // Only a value within 1e-4 (relative) of a rounding midpoint may differ.
            let (a, b) = (e4m3_value(pk8[i]), e4m3_value(want));
            let mid = (a + b) / 2.0;
            assert!((r.pk[i] - mid).abs() <= 1e-4 * mid.abs().max(1e-3), "pooled[{i}] {} vs host {}", a, r.pk[i]);
            bad += 1;
        }
    }
    eprintln!("fp8 pooled keys: {bad}/{} bytes differ from the f64 host (midpoint flips)", ng * 128);
    r8.pk = pk8[..ng * 128].iter().map(|&b| e4m3_value(b)).collect();
    let rows: Vec<usize> = (2048..2800).collect();
    let stats: Vec<(usize, f64)> = rows.par_iter().map(|&p| sel_vs_host(&sel_row(&out.sel, p), &r8.scores(p))).collect();
    let (mis, worst) = stats.iter().fold((0, 0f64), |a, s| (a.0 + s.0, a.1.max(s.1)));
    eprintln!("fp8 selection vs host over the e4m3 keys: {mis} groups differ (worst gap {worst:.1e})");
    assert!(worst < 1e-5);
    let check: Vec<usize> = rows.iter().cloned().step_by(5).collect();
    let e = check_rows(&out.o, &check, |p| r.attend(p, &sel_row(&out.sel, p)));
    eprintln!("fp8 indexer outputs vs host over the GPU selection: rel-L2 {e:.2e}");
    assert!(e < 1e-3);
    Ok(())
}

/// Decode (T=1) `qsa_core` at depth: random pooled keys / K/V, the cache
/// length set to `depth` (no fill). Wall time of 200 back-to-back calls per
/// config (launch-bound below ~30 µs); run under nsys for kernel times.
/// `QSA_DEPTHS` (comma list, default 32768,131072,262144).
#[test]
#[ignore]
fn qsa_decode_depth_timings() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let depths: Vec<usize> = std::env::var("QSA_DEPTHS")
        .unwrap_or("32768,131072,262144".into())
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect();
    let d = Data::new(16, 93, 1.5);
    for &depth in &depths {
        let max_seq = depth + 64;
        // QSA_FMTS: ';'-separated "kv,indexer" pairs (default f16 and nvfp4:own+fp8).
        let fmts: Vec<QsaFormat> = std::env::var("QSA_FMTS").map_or_else(
            |_| vec![QsaFormat::F16, fmt(KvFormat::Nvfp4, true, true)],
            |v| {
                v.split(';')
                    .map(|p| {
                        let (kv, ix) = p.split_once(',').unwrap_or((p, "f16"));
                        QsaFormat::resolve(Some(kv), Some(ix)).unwrap()
                    })
                    .collect()
            },
        );
        for f in fmts {
            let mut g = Gpu::with_fmt(&s, &d, 16, max_seq, f)?;
            let groups = max_seq.div_ceil(4);
            let pk = lcg(5, groups * 128, 1.0);
            if f.indexer_fp8 {
                g.cache.pooled8 = up(&s, pk.iter().map(|&x| e4m3_rne(x)).collect(), &[groups, 128])?;
            } else {
                g.cache.pooled = up(&s, pk.iter().map(|&x| f16::from_f32(x)).collect(), &[groups, 128])?;
            }
            g.load_rows(&d, 0, 1)?;
            let sp = StepBuf::temp(&s, depth, 1)?;
            let ctx = ExecutionContext::new(s.clone());
            let norms = QsaNorms { q: &g.norms[0], k: &g.norms[1], iq: &g.norms[2], ik: &g.norms[3] };
            let mut wall = vec![];
            for rep in 0..3 {
                let n = if rep == 0 { 5 } else { 200 };
                s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
                let t0 = Instant::now();
                for _ in 0..n {
                    g.cache.len = depth;
                    qsa_core(&ctx, &norms, &sp.dev, depth, 1, &mut g.cache, &g.sc, Selection::Auto)?;
                }
                s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
                wall.push(t0.elapsed().as_secs_f64() * 1e6 / n as f64);
            }
            eprintln!("decode T=1 @{depth} ({f}): {:.1} / {:.1} us per call (200 back to back)", wall[1], wall[2]);
        }
    }
    Ok(())
}

/// Decode / verify selection (t <= 4: `qsa_topk_local` + `qsa_topk_merge`)
/// at 16K and 64K visible groups against a host sort of the GPU's own
/// scores (ties to the lowest id): random keys, 40 distinct keys (ties at
/// the threshold), all-zero scores (every candidate survives: the merge's
/// multi-tile path), and short rows (≤ 512 groups select all).
#[test]
fn decode_topk_matches_host_sort() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let d = Data::new(1, 1, 1.0);
    for (max_seq, t) in [(65536usize, 4usize), (262_144, 1), (65536, 3)] {
        let groups = max_seq / IDX_RATIO;
        let pos0 = max_seq - t;
        let mut g = Gpu::new(&s, &d, 16, max_seq)?;
        for case in 0..4 {
            let mut pk = lcg(800 + case, groups * 128, 1.0);
            if case == 3 {
                // Locality: scores grow with the group id (hot recent chunks).
                for gi in 0..groups {
                    let f = 0.25 + 3.0 * (gi as f32 / groups as f32).powi(4);
                    pk[gi * 128..][..128].iter_mut().for_each(|x| *x *= f);
                }
            }
            if case == 1 {
                for gi in 0..groups {
                    let src = (gi * 7919) % 40;
                    let row: Vec<f32> = pk[src * 128..][..128].to_vec();
                    pk[gi * 128..][..128].copy_from_slice(&row);
                }
            }
            if case == 2 {
                for gi in 0..groups {
                    for c in 0..128 {
                        pk[gi * 128 + c] = if c >= 64 { -0.5 } else { 0.0 };
                    }
                }
            }
            let iq: Vec<f32> = if case == 2 {
                (0..16 * 512).map(|i| if i % 128 >= 64 { 0.5 } else { 0.0 }).collect()
            } else {
                lcg(900 + case, 16 * 512, 1.0)
            };
            g.cache.pooled = up(&s, pk.iter().map(|&x| f16::from_f32(x)).collect(), &[groups, 128])?;
            g.sc.iq = up(&s, iq.iter().map(|&x| f16::from_f32(x)).collect(), &[16, 512])?;
            let ctx = ExecutionContext::new(s.clone());
            let sp = StepBuf::temp(&g.s, pos0, t)?;
            qsa_select(&ctx, &sp.dev, pos0, t, &g.cache, &g.sc)?;
            s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
            drop(ctx);
            let sel = down(&s, &g.sc.sel)?;
            let sc = down(&s, &g.sc.scores)?;
            for r in 0..t {
                let nv = (pos0 + r + 1) / 4;
                let row = &sc[r * groups..][..nv];
                let mut ids: Vec<usize> = (0..nv).collect();
                ids.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
                ids.truncate(KQ);
                ids.sort();
                let got: Vec<usize> = sel[r * KQ..][..KQ].iter().map(|&x| x as usize).collect();
                assert_eq!(got, ids, "max_seq {max_seq} case {case} row {r}: decode top-k differs from the host sort");
            }
            eprintln!("decode top-k max_seq {max_seq} t {t} case {case}: exact");
        }
        // Short context: <= 512 visible groups select all of them.
        let sp = StepBuf::temp(&g.s, 1000, 1)?;
        let ctx = ExecutionContext::new(s.clone());
        qsa_select(&ctx, &sp.dev, 1000, 1, &g.cache, &g.sc)?;
        s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
        drop(ctx);
        let sel = down(&s, &g.sc.sel)?;
        let want: Vec<i32> = (0..KQ as i32).map(|x| if x < 250 { x } else { -1 }).collect();
        assert_eq!(&sel[..KQ], want.as_slice());
    }
    Ok(())
}

/// Phase S verify blocks (agent M2): a chunk of `t` rows at `pos0` (t <= 4:
/// the split decode path; 8 / 16: n-gram blocks, the prefill path) against
/// `t` sequential T = 1 decode steps over the same positions, in the f16
/// cache and the default NVFP4 K/V + fp8 indexer. Chunks cross 4-token group
/// boundaries (the pooled key closes inside a block). Every block size up
/// to `SHORT_T_MAX` (split attend, own K/V read back from the cache) must
/// match decode exactly: cache bytes, selection, outputs.
#[test]
fn verify_blocks_match_sequential_decode() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let d = Data::new(2700, 61, 3.0);
    let blocks: [usize; 12] = [2, 3, 4, 1, 4, 3, 2, 4, 8, 16, 3, 4];
    let n_dec: usize = blocks.iter().sum();
    for f in [QsaFormat::F16, QsaFormat::NVFP4_FP8] {
        let run = |chunks: &[usize]| -> Result<(Gpu, ChunkOut)> {
            let mut g = Gpu::with_fmt(&s, &d, 2048, 4096, f)?;
            let _ = g.run(&d, &[2048, 531], Selection::Auto)?; // 2579: odd, mid-group
            g.sc = QsaScratch::new(&s, 16, 4096)?;
            g.t_max = 16;
            let o = g.run(&d, chunks, Selection::Auto)?;
            Ok((g, o))
        };
        let (gd, od) = run(&vec![1; n_dec])?;
        let (gv, ov) = run(&blocks)?;
        assert_eq!(gd.cache.len, gv.cache.len);
        if f.kv == KvFormat::F16 {
            assert!(gd.cache_bits()? == gv.cache_bits()?, "{f}: cache differs");
        } else {
            let n = gd.cache.len;
            let b = |g: &Gpu| -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
                let ms = g.cache.max_seq();
                let kv4 = down(&g.s, &g.cache.kv4)?;
                let kv4s = down(&g.s, &g.cache.kv4s)?;
                let pk8 = down(&g.s, &g.cache.pooled8)?[..n / 4 * 128].to_vec();
                let rows = |v: &[u8], w: usize| (0..4).flat_map(|h| v[h * ms * w..][..n * w].to_vec()).collect::<Vec<u8>>();
                Ok((rows(&kv4, 128), rows(&kv4s, 16), pk8))
            };
            assert!(b(&gd)? == b(&gv)?, "{f}: cache bytes differ");
        }
        let mut row0 = 0;
        let mut worst_small = 0f64;
        let mut worst_big = 0f64;
        for &t in &blocks {
            for i in row0..row0 + t {
                let p = 2579 + i;
                assert_eq!(sel_row(&od.sel, i), sel_row(&ov.sel, i), "{f}: t={t} row {i} (pos {p}) selection");
                let (a, b) = (&od.o[i * QW..(i + 1) * QW], &ov.o[i * QW..(i + 1) * QW]);
                let e = rel_l2(&b.iter().map(|&x| x as f64).collect::<Vec<_>>(), &a.iter().map(|&x| x as f64).collect::<Vec<_>>());
                if t <= 4 {
                    worst_small = worst_small.max(e);
                } else {
                    worst_big = worst_big.max(e);
                }
            }
            row0 += t;
        }
        eprintln!("{f}: verify blocks vs sequential decode: t<=4 rel-L2 {worst_small:.2e}, t in (8, 16) {worst_big:.2e}");
        assert!(worst_small == 0.0, "{f}: t <= 4 rows differ from decode ({worst_small:e})");
        assert!(worst_big == 0.0, "{f}: t > 4 rows differ from decode ({worst_big:e})");
    }
    Ok(())
}

/// Verify-block QSA cost at depth (agent M2): `qsa_core` for t rows at
/// `depth` (random pooled keys and K/V, cache length set, no fill), wall
/// time of 200 back-to-back calls, f16 and NVFP4 + fp8. `QSA_DEPTHS`
/// (default 4096,32768,131072), `QSA_ROWS` (default 1,2,3,4,8,16).
#[test]
#[ignore]
fn qsa_verify_depth_timings() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let env = |k: &str, d: &str| -> Vec<usize> {
        std::env::var(k).unwrap_or(d.into()).split(',').map(|x| x.parse().unwrap()).collect()
    };
    let depths = env("QSA_DEPTHS", "4096,32768,131072");
    let rows = env("QSA_ROWS", "1,2,3,4,8,16");
    let d = Data::new(16, 93, 1.5);
    eprintln!("| depth | format | {} |", rows.iter().map(|r| format!("t={r} us")).collect::<Vec<_>>().join(" | "));
    for &depth in &depths {
        let max_seq = depth + 64;
        for f in [QsaFormat::F16, QsaFormat::NVFP4_FP8] {
            let mut g = Gpu::with_fmt(&s, &d, 16, max_seq, f)?;
            let groups = max_seq.div_ceil(4);
            let pk = lcg(5, groups * 128, 1.0);
            if f.indexer_fp8 {
                g.cache.pooled8 = up(&s, pk.iter().map(|&x| e4m3_rne(x)).collect(), &[groups, 128])?;
            } else {
                g.cache.pooled = up(&s, pk.iter().map(|&x| f16::from_f32(x)).collect(), &[groups, 128])?;
            }
            g.load_rows(&d, 0, 16)?;
            let ctx = ExecutionContext::new(s.clone());
            let norms = QsaNorms { q: &g.norms[0], k: &g.norms[1], iq: &g.norms[2], ik: &g.norms[3] };
            let mut cells = vec![];
            for &t in &rows {
                let sp = StepBuf::temp(&s, depth, t)?;
                let mut best = f64::MAX;
                for rep in 0..3 {
                    let n = if rep == 0 { 5 } else { 200 };
                    s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
                    let t0 = Instant::now();
                    for _ in 0..n {
                        g.cache.len = depth;
                        qsa_core(&ctx, &norms, &sp.dev, depth, t, &mut g.cache, &g.sc, Selection::Auto)?;
                    }
                    s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
                    if rep > 0 {
                        best = best.min(t0.elapsed().as_secs_f64() * 1e6 / n as f64);
                    }
                }
                cells.push(format!("{best:.1}"));
            }
            eprintln!("| {depth} | {f} | {} |", cells.join(" | "));
        }
    }
    Ok(())
}

/// Agent I: the streaming prefill selection (`qsa::idx`: sub-maxima bound,
/// survivor filter, select; no score rows) picks exactly what the
/// materialized path (`qsa_select_scored`: `qsa_scores` + `qsa_topk`) picks,
/// ties to the lowest id included: random keys, 40 distinct keys repeated
/// (ties at τ), all-zero scores, locality-skewed rows, and clustered runs of
/// hot groups (many survivors per sub-maximum). Chunk shapes cover several
/// row sub-blocks, a row count that is not a multiple of 16, the fp8
/// indexer and S = 2..16 groups per sub-maximum. The last score sub-block of
/// the materialized path is also checked against a host sort.
#[test]
fn stream_select_matches_scored_path() -> Result<()> {
    use grout::qwen4::qsa::idx;
    let Some(s) = gpu() else { return Ok(()) };
    let d = Data::new(1, 1, 1.0); // norms only
    for (max_seq, t, ix8) in [(32768usize, 1536usize, false), (65536, 2011, true), (262_144, 512, false), (131_072, 768, true)] {
        let groups = max_seq / IDX_RATIO;
        let pos0 = max_seq - t;
        assert!(idx::applies(pos0, t), "the streaming path must apply at max_seq {max_seq}");
        let p = idx::plan((pos0 + t) / IDX_RATIO, t, score_rows(t, max_seq) * groups);
        eprintln!("max_seq {max_seq} t {t} fp8 {ix8}: {p:?}");
        let mut g = Gpu::with_fmt(&s, &d, t, max_seq, fmt(KvFormat::F16, false, ix8))?;
        for case in 0..5u32 {
            let mut pk = lcg(1100 + case, groups * 128, 1.0);
            if case == 1 {
                for gi in 0..groups {
                    let src = (gi * 7919) % 40;
                    let row: Vec<f32> = pk[src * 128..][..128].to_vec();
                    pk[gi * 128..][..128].copy_from_slice(&row);
                }
            }
            if case == 2 {
                for gi in 0..groups {
                    for c in 0..128 {
                        pk[gi * 128 + c] = if c >= 64 { -0.5 } else { 0.0 };
                    }
                }
            }
            if case == 3 {
                for gi in 0..groups {
                    let f = 0.25 + 3.0 * (gi as f32 / groups as f32).powi(4);
                    pk[gi * 128..][..128].iter_mut().for_each(|x| *x *= f);
                }
            }
            if case == 4 {
                // 24 runs of 64 hot groups: one hot sub-maximum hides up to S
                // survivors.
                for k in 0..24 {
                    let g0 = (k * 104_729) % (groups - 64);
                    for gi in g0..g0 + 64 {
                        pk[gi * 128..][..128].iter_mut().for_each(|x| *x *= 3.0);
                    }
                }
            }
            let iq: Vec<f32> = if case == 2 {
                (0..t * 512).map(|i| if i % 128 >= 64 { 0.5 } else { 0.0 }).collect()
            } else {
                lcg(1200 + case, t * 512, 1.0)
            };
            if ix8 {
                g.cache.pooled8 = up(&s, pk.iter().map(|&x| e4m3_rne(x)).collect(), &[groups, 128])?;
            } else {
                g.cache.pooled = up(&s, pk.iter().map(|&x| f16::from_f32(x)).collect(), &[groups, 128])?;
            }
            g.sc.iq = up(&s, iq.iter().map(|&x| f16::from_f32(x)).collect(), &[t, 512])?;
            let sp = StepBuf::temp(&g.s, pos0, t)?;
            let mut run = |stream: bool| -> Result<(Vec<i32>, f64, Vec<f32>)> {
                g.sc.sel = up(&s, vec![-7i32; t * KQ], &[t, KQ])?;
                let ctx = ExecutionContext::new(s.clone());
                s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
                let t0 = Instant::now();
                if stream {
                    qsa_select(&ctx, &sp.dev, pos0, t, &g.cache, &g.sc)?;
                } else {
                    qsa_select_scored(&ctx, &sp.dev, pos0, t, &g.cache, &g.sc)?;
                }
                s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                drop(ctx);
                Ok((down(&s, &g.sc.sel)?, ms, down(&s, &g.sc.scores)?))
            };
            // `surv`: the stream's work buffers (survivor keys of its last
            // sub-block), `sc`: the scored path's last score sub-block.
            let (a, ma, surv) = run(true)?;
            let (b, mb, sc) = run(false)?;
            eprintln!("  case {case}: stream {ma:.2} ms, scored {mb:.2} ms");
            for r in 0..t {
                assert_eq!(&a[r * KQ..][..KQ], &b[r * KQ..][..KQ], "max_seq {max_seq} case {case} row {r}: streaming selection differs");
            }
            // The scored path's last sub-block vs a host sort of its scores.
            let sb = g.sc.scores.shape()[0] as usize;
            let row0 = (t - 1) / sb * sb;
            // Every survivor key of the stream's last sub-block has the bits
            // of the scored path's score (bit-identical keys, not just the
            // same selection): rows both last sub-blocks hold.
            let (rs, ns, cap) = (p.rows_sb, idx::NS, p.cap);
            let nsb = t.div_ceil(rs);
            let even = t.div_ceil(nsb).next_multiple_of(32).min(rs);
            let srow0 = even * (nsb - 1);
            let sv: Vec<i32> = surv.iter().map(|x| x.to_bits() as i32).collect();
            let hdr = 1 + 2 * ns;
            let mut nk = 0usize;
            for r in srow0.max(row0)..t {
                let rl = r - srow0;
                if (pos0 + r + 1) / 4 <= KQ {
                    continue;
                }
                for k in 0..ns {
                    let (o, c) = (sv[rs + rl * ns + k] as usize, sv[rs * (1 + ns) + rl * ns + k] as usize);
                    for i in 0..c {
                        let key = sv[rs * hdr + rl * cap + o + i];
                        let id = sv[rs * (hdr + cap) + rl * cap + o + i] as usize;
                        let want = (sc[(r - row0) * groups + id].to_bits() as i32).max(0);
                        assert_eq!(key, want, "max_seq {max_seq} case {case} row {r} group {id}: survivor key bits differ");
                        nk += 1;
                    }
                }
            }
            eprintln!("  case {case}: {nk} survivor keys bit-equal");
            (row0..t).into_par_iter().step_by(7).for_each(|r| {
                let nv = (pos0 + r + 1) / 4;
                let row = &sc[(r - row0) * groups..][..nv];
                let mut ids: Vec<usize> = (0..nv).collect();
                ids.sort_by(|&x, &y| row[y].total_cmp(&row[x]).then(x.cmp(&y)));
                ids.truncate(KQ);
                ids.sort();
                let got: Vec<usize> = b[r * KQ..][..KQ].iter().map(|&x| x as usize).collect();
                assert_eq!(got, ids, "case {case} row {r}: top-k differs from the host sort");
            });
        }
    }
    Ok(())
}

/// Agent I: wall time of the streaming selection vs the materialized one
/// for a 2048-row chunk at 256K (tuning: `GROUT_QWEN4_IDX_*`), and the
/// survivor counts of the last sub-block. Random keys.
#[test]
#[ignore]
fn stream_select_timing() -> Result<()> {
    use grout::qwen4::qsa::idx;
    let Some(s) = gpu() else { return Ok(()) };
    let d = Data::new(1, 1, 1.0);
    let max_seq: usize = std::env::var("IDX_MAX_SEQ").ok().and_then(|v| v.parse().ok()).unwrap_or(264_192);
    let t = 2048;
    let groups = max_seq / IDX_RATIO;
    let pos0 = max_seq - t;
    let words = score_rows(t, max_seq) * groups;
    let p = idx::plan((pos0 + t) / IDX_RATIO, t, words);
    eprintln!("{p:?}");
    let mut g = Gpu::with_fmt(&s, &d, t, max_seq, fmt(KvFormat::F16, false, true))?;
    for case in [0u32, 4] {
        let mut pk = lcg(1100 + case, groups * 128, 1.0);
        if case == 4 {
            for k in 0..24 {
                let g0 = (k * 104_729) % (groups - 64);
                for gi in g0..g0 + 64 {
                    pk[gi * 128..][..128].iter_mut().for_each(|x| *x *= 3.0);
                }
            }
        }
        g.cache.pooled8 = up(&s, pk.iter().map(|&x| e4m3_rne(x)).collect(), &[groups, 128])?;
        g.sc.iq = up(&s, lcg(1200 + case, t * 512, 1.0).iter().map(|&x| f16::from_f32(x)).collect(), &[t, 512])?;
        let sp = StepBuf::temp(&g.s, pos0, t)?;
        for stream in [true, false] {
            let mut v = vec![];
            for _ in 0..if stream { 5 } else { 2 } {
                let ctx = ExecutionContext::new(s.clone());
                s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
                let t0 = Instant::now();
                if stream {
                    idx::select(&ctx, &sp.dev, pos0, t, &g.cache, &g.sc)?;
                } else {
                    qsa_select_scored(&ctx, &sp.dev, pos0, t, &g.cache, &g.sc)?;
                }
                s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
                v.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            eprintln!("case {case} {}: {:?} ms", if stream { "stream" } else { "scored" }, v.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>());
            if stream {
                let raw: Vec<i32> = down(&s, &g.sc.scores)?.iter().map(|x| x.to_bits() as i32).collect();
                let rs = p.rows_sb;
                let last = t - (t - 1) / rs * rs;
                let tot: Vec<i32> = (0..last).map(|r| raw[rs * 17 + r * 16..][..16].iter().sum()).collect();
                let mean = tot.iter().map(|&x| x as f64).sum::<f64>() / last as f64;
                eprintln!("  survivors per row (last sub-block, {last} rows): mean {mean:.0}, max {}", tot.iter().max().unwrap());
            }
        }
    }
    Ok(())
}
