//! Speculative sampling's verify selection (`sample_partial` +
//! `argmax_final`, `dspark_kernels.rs`) against exact host computations at
//! the full Inkling vocabulary. Needs a GPU only:
//!
//! ```text
//! gpu-run -m rejection -- cargo test --release --test inkling_rejection -- --nocapture --test-threads 1
//! ```
//!
//! The speculative loop accepts draft `x_{j+1}` iff verify row `j`'s sample
//! equals it, and emits row `k`'s sample at the first mismatch `k` (or the
//! last row's, the bonus, when every draft matched). For a deterministic
//! draft that is exact rejection sampling: accept with `p_j(x)`, else a draw
//! from `p_j` with `x` removed. These tests check the device side of it: the
//! accepted-length distribution, the replacement token's distribution and the
//! bonus, rows independent, plus the noise being the plain sampler's.

use anyhow::Result;
use cutile::api;
use cutile::cuda_async::device_operation::DeviceOp;
use cutile::cuda_core::{Context, Stream};
use cutile::tensor::{Reshape, Tensor, ToHostVec};
use cutile::tile_kernel::TileKernel;
use grout::inkling::dspark_kernels::{argmax_final, sample_partial};
use grout::inkling::kernels::{logits_select, select_reduce};
use std::sync::Arc;

const VOCAB: usize = 200_058;
const CAP: f32 = 30.0;
const BR: usize = 1024;
const NP: usize = 1024;
const ROWS: usize = 8;

fn gpu() -> Option<Arc<Stream>> {
    match Context::device_count() {
        Ok(n) if n > 0 => Some(Context::new(0).ok()?.new_stream().ok()?),
        _ => {
            eprintln!("skipping: no CUDA device");
            None
        }
    }
}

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
    Ok(Arc::new(t.reshape(shape).map_err(|e| anyhow::anyhow!("{e:?}"))?))
}

/// Device state for verify selection over `rows` fixed logit rows.
struct Verify {
    s: Arc<Stream>,
    rows: usize,
    logits: Arc<Tensor<f32>>,
    part_v: Arc<Tensor<f32>>,
    part_i: Arc<Tensor<i32>>,
    ids: Arc<Tensor<u32>>,
}

impl Verify {
    fn new(s: &Arc<Stream>, logits: &[f32], rows: usize) -> Result<Self> {
        let nb = VOCAB.div_ceil(BR);
        Ok(Self {
            s: s.clone(),
            rows,
            logits: up(s, logits.to_vec(), &[rows, VOCAB])?,
            part_v: Arc::new(api::zeros::<f32>(&[rows, nb]).sync_on(s)?),
            part_i: Arc::new(api::zeros::<i32>(&[rows, nb]).sync_on(s)?),
            ids: Arc::new(api::zeros::<u32>(&[rows]).sync_on(s)?),
        })
    }

    /// Each row's selection at `inv_temp` / `seed`, row 0 fed at `pos`.
    fn select(&self, inv_temp: f32, seed: i32, pos: i32) -> Result<Vec<u32>> {
        let s = &self.s;
        let nb = VOCAB.div_ceil(BR);
        let samp = up(s, vec![inv_temp.to_bits() as i32, seed], &[2])?;
        let posd = up(s, vec![pos], &[1])?;
        unsafe {
            sample_partial(
                self.part_v.clone(),
                self.part_i.clone(),
                self.logits.clone(),
                samp,
                posd,
                VOCAB as i32,
                CAP,
            )
            .generics(vec![BR.to_string()])
            .grid((self.rows as u32, nb as u32, 1))
            .sync_on(s)?;
            argmax_final(self.ids.clone(), self.part_v.clone(), self.part_i.clone(), nb as i32, 0i32)
                .generics(vec![NP.to_string()])
                .grid((self.rows as u32, 1, 1))
                .sync_on(s)?;
        }
        Ok(self.ids.clone().to_host_vec().sync_on(s)?)
    }
}

/// The plain decode sampler (`logits_select` + `select_reduce`) on one row.
fn plain_select(s: &Arc<Stream>, logits: &[f32], inv_temp: f32, seed: i32, pos: i32) -> Result<u32> {
    const BS: usize = 1024;
    let blocks = VOCAB.div_ceil(BS);
    let nb = blocks.next_power_of_two();
    let ld = up(s, logits.to_vec(), &[VOCAB])?;
    let bv = Arc::new(api::zeros::<f32>(&[nb]).sync_on(s)?);
    let bi = Arc::new(api::zeros::<i32>(&[nb]).sync_on(s)?);
    let out = Arc::new(api::zeros::<u32>(&[1]).sync_on(s)?);
    let samp = up(s, vec![inv_temp.to_bits() as i32, seed], &[2])?;
    let posd = up(s, vec![pos], &[1])?;
    unsafe {
        logits_select(ld, bv.clone(), bi.clone(), samp, posd, VOCAB as i32, CAP)
            .generics(vec![BS.to_string()])
            .grid((blocks as u32, 1, 1))
            .sync_on(s)?;
        select_reduce(out.clone(), bv, bi, blocks as i32)
            .generics(vec![nb.to_string()])
            .grid((1, 1, 1))
            .sync_on(s)?;
    }
    Ok(out.to_host_vec().sync_on(s)?[0])
}

/// Exact softmax(softcap(row) / T) in f64.
fn probs(row: &[f32], temp: f64) -> Vec<f64> {
    let capped: Vec<f64> = row.iter().map(|&x| CAP as f64 * (x as f64 / CAP as f64).tanh()).collect();
    let mx = capped.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = capped.iter().map(|z| ((z - mx) / temp).exp()).collect();
    let tot: f64 = w.iter().sum();
    w.into_iter().map(|x| x / tot).collect()
}

/// Row `r` of a verify block: a long tail at `bg` plus a few strong tokens,
/// different per row.
fn row_logits(r: usize, bg: f32) -> (Vec<f32>, Vec<usize>) {
    let mut row: Vec<f32> = lcg(100 + r as u32, VOCAB, 4.0).iter().map(|x| x + bg).collect();
    let head: Vec<usize> = (0..4).map(|i| (r * 7919 + i * 50_021 + 13) % VOCAB).collect();
    for (i, &t) in head.iter().enumerate() {
        row[t] = 12.5 - 1.3 * i as f32 - 0.2 * r as f32;
    }
    (row, head)
}

/// Pearson chi-square of `counts` against probabilities `p` over `n` draws.
fn chi2(counts: &[usize], p: &[f64], n: usize) -> f64 {
    counts
        .iter()
        .zip(p)
        .map(|(&c, &q)| {
            let e = q * n as f64;
            (c as f64 - e).powi(2) / e
        })
        .sum()
}

/// p = 0.001 critical values of chi-square by degrees of freedom.
fn chi2_crit(dof: usize) -> f64 {
    [10.83, 13.82, 16.27, 18.47, 20.52, 22.46, 24.32, 26.12, 27.88][dof - 1]
}

/// Greedy rows are the raw argmax; sampled rows use exactly the plain
/// sampler's noise at the row's position (so a speculative run reproduces a
/// plain run with the same seed, up to the verify path's logits).
#[test]
fn sample_partial_greedy_and_plain_noise() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let rows: Vec<Vec<f32>> = (0..ROWS).map(|r| row_logits(r, -2.0).0).collect();
    let v = Verify::new(&s, &rows.concat(), ROWS)?;
    let got = v.select(0.0, 5, 40)?;
    for (r, row) in rows.iter().enumerate() {
        let am = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0))).unwrap().0;
        assert_eq!(got[r] as usize, am, "greedy row {r}");
    }
    let (mut same, mut total) = (0, 0);
    for (inv_t, seeds) in [(1.0f32, 0..60), (1.0 / 0.6, 60..120)] {
        for seed in seeds {
            let pos = 1000 + 37 * seed;
            let got = v.select(inv_t, seed * 7919 - 3, pos)?;
            for (r, row) in rows.iter().enumerate() {
                let want = plain_select(&s, row, inv_t, seed * 7919 - 3, pos + r as i32)?;
                same += usize::from(got[r] == want);
                total += 1;
            }
        }
    }
    eprintln!("verify rows equal to the plain sampler at the same position: {same}/{total}");
    assert_eq!(same, total, "verify noise differs from logits_select");
    Ok(())
}

/// The speculative accept/replace rule on top of the device selection,
/// against the exact host distribution: accepted length
/// `P(k = j) = prod_{i<j} p_i(x_i) (1 - p_j(x_j))`, the replacement at row 0
/// ~ `p_0` without `x_0`, and the bonus ~ `p_last`, at T = 1 and 0.6.
#[test]
fn rejection_rule_matches_exact_distribution() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let n = 20_000usize;
    for &temp in &[1.0f64, 0.6] {
        let mut rows = Vec::new();
        let mut ps = Vec::new();
        let mut heads = Vec::new();
        for r in 0..ROWS {
            let (row, head) = row_logits(r, -2.0);
            ps.push(probs(&row, temp));
            rows.push(row);
            heads.push(head);
        }
        // Row j's draft is its top token, except row 2 drafts its second.
        let drafts: Vec<usize> = (0..ROWS - 1).map(|j| heads[j][usize::from(j == 2)]).collect();
        let v = Verify::new(&s, &rows.concat(), ROWS)?;
        let mut k_counts = vec![0usize; ROWS];
        // Row 0 replacement: head[1..4] then tail; bonus: head[0..4] then tail.
        let mut rep0 = vec![0usize; 4];
        let mut rep0_n = 0usize;
        let mut bonus = vec![0usize; 5];
        for i in 0..n {
            let got = v.select((1.0 / temp) as f32, 31 * i as i32 + 7, 500 + 3 * i as i32)?;
            let k = (0..ROWS - 1).find(|&j| got[j] as usize != drafts[j]).unwrap_or(ROWS - 1);
            k_counts[k] += 1;
            let tok = got[k] as usize;
            if k == 0 {
                assert_ne!(tok, drafts[0]);
                rep0_n += 1;
                rep0[heads[0][1..].iter().position(|&h| h == tok).unwrap_or(3)] += 1;
            }
            // The last row is always a sample from p_last whatever the
            // drafts did (independent rows).
            let b = got[ROWS - 1] as usize;
            bonus[heads[ROWS - 1].iter().position(|&h| h == b).unwrap_or(4)] += 1;
        }
        // Exact accepted-length distribution.
        let acc: Vec<f64> = (0..ROWS - 1).map(|j| ps[j][drafts[j]]).collect();
        let mut pk = Vec::new();
        let mut run = 1.0;
        for a in &acc {
            pk.push(run * (1.0 - a));
            run *= a;
        }
        pk.push(run);
        let c_k = chi2(&k_counts, &pk, n);
        // Row 0's residual: p_0 with the draft removed, renormalized.
        let rest = 1.0 - ps[0][drafts[0]];
        let mut pr: Vec<f64> = heads[0][1..].iter().map(|&h| ps[0][h] / rest).collect();
        pr.push(1.0 - pr.iter().sum::<f64>());
        let c_r = chi2(&rep0, &pr, rep0_n);
        let mut pb: Vec<f64> = heads[ROWS - 1].iter().map(|&h| ps[ROWS - 1][h]).collect();
        pb.push(1.0 - pb.iter().sum::<f64>());
        let c_b = chi2(&bonus, &pb, n);
        eprintln!(
            "T={temp}: accept probs {:?}\n  k counts {k_counts:?} expected {:?} chi2 {c_k:.1} (7 dof)\n  \
             row-0 replacement {rep0:?} of {rep0_n}, expected {:?} chi2 {c_r:.1} (3 dof)\n  \
             bonus {bonus:?} expected {:?} chi2 {c_b:.1} (4 dof)",
            acc.iter().map(|a| (a * 1000.0).round() / 1000.0).collect::<Vec<_>>(),
            pk.iter().map(|q| (q * n as f64).round()).collect::<Vec<_>>(),
            pr.iter().map(|q| (q * rep0_n as f64).round()).collect::<Vec<_>>(),
            pb.iter().map(|q| (q * n as f64).round()).collect::<Vec<_>>(),
        );
        assert!(c_k < chi2_crit(7), "T={temp}: accepted length chi2 {c_k}");
        assert!(c_r < chi2_crit(3), "T={temp}: replacement chi2 {c_r}");
        assert!(c_b < chi2_crit(4), "T={temp}: bonus chi2 {c_b}");
    }
    Ok(())
}
