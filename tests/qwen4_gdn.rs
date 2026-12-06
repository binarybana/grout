//! Qwen4 Gated DeltaNet (workstream A) against a host f64 reference.
//!
//! G1 (synthetic): `gdn_core` (conv + silu + l2norm + beta/g → scan →
//! gated norm) for T ∈ {1, 2, 63, 64, 65, 1000, 2048}, starting from zero and
//! from a random carried state; chunk splitting bit-identical to one call;
//! decay to zero (g → −∞) and beta ∈ {0, 1}. `gdn_block` end to end (with
//! Q8_0 projections) once `dense::linear_q8` exists.
//!
//! G2 (`#[ignore]`, real weights + reference dumps): see `g2_layers_0_2`.
//!
//! Run: build with `cargo test --release --no-run --test qwen4_gdn`, then
//! `gpu-run -m "qwen4 gdn tests" -M 6 -- <binary> --test-threads 1`.

use anyhow::{Result, anyhow};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream};
use cutile::tensor::{Reshape, Tensor, ToHostVec};
use grout::qwen4::config::{GDN_PROJ_ROWS, GDN_QKV, GDN_V_HEADS, GDN_Z, HIDDEN};
use grout::qwen4::gdn::{GdnCoreWeights, GdnScratch, GdnState, gdn_block, gdn_core};
use grout::qwen4::weights::GdnWeights;
use grout::qwen4::{Q8Weight, rows_view};
use rayon::prelude::*;
use std::sync::Arc;
use std::time::Instant;

const DK: usize = 128;
const DV: usize = 128;
const NV: usize = GDN_V_HEADS;
const SH: usize = DK * DV;
const T_MAX: usize = 2048;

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

fn down(s: &Arc<Stream>, t: &Arc<Tensor<f32>>) -> Result<Vec<f32>> {
    Ok(t.to_host_vec().sync_on(s)?)
}

fn down16(s: &Arc<Stream>, t: &Arc<Tensor<f16>>) -> Result<Vec<f32>> {
    Ok(t.to_host_vec().sync_on(s)?.iter().map(|x| x.to_f32()).collect())
}

/// ||a - b|| / ||b|| (b the reference); NaN anywhere in `a` gives +inf.
fn rel_l2(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    if a.iter().any(|x| !x.is_finite()) {
        return f64::INFINITY;
    }
    let (mut num, mut den) = (0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        num += (x as f64 - y) * (x as f64 - y);
        den += y * y;
    }
    if den == 0.0 { num.sqrt() } else { (num / den).sqrt() }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// Host copies of the small weights.
struct HostW {
    conv: Vec<f32>, // [4, 8192] lag-major
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    norm: Vec<f32>,
}

impl HostW {
    fn random(seed: u32) -> Self {
        let a = lcg(seed + 2, NV, 1.0);
        Self {
            conv: lcg(seed, 4 * GDN_QKV, 0.6),
            // A in [1, 16) as in the checkpoint's init range.
            a_log: a.iter().map(|&u| ((u + 1.0) * 7.5 + 1.0).ln()).collect(),
            dt_bias: lcg(seed + 3, NV, 2.0),
            norm: lcg(seed + 4, DV, 0.5).iter().map(|x| x + 1.0).collect(),
        }
    }
}

struct DevW {
    conv: Arc<Tensor<f32>>,
    a_log: Arc<Tensor<f32>>,
    dt_bias: Arc<Tensor<f32>>,
    norm: Arc<Tensor<f32>>,
}

impl DevW {
    fn new(s: &Arc<Stream>, h: &HostW) -> Result<Self> {
        Ok(Self {
            conv: up(s, h.conv.clone(), &[4, GDN_QKV])?,
            a_log: up(s, h.a_log.clone(), &[NV])?,
            dt_bias: up(s, h.dt_bias.clone(), &[NV])?,
            norm: up(s, h.norm.clone(), &[DV])?,
        })
    }
    fn core(&self) -> GdnCoreWeights<'_> {
        GdnCoreWeights { conv: &self.conv, a_log: &self.a_log, dt_bias: &self.dt_bias, norm: &self.norm }
    }
}

/// Host f64 GDN core with its own state.
#[derive(Clone)]
struct HostGdn {
    s: Vec<f64>,    // [32, 128k, 128v]
    conv: Vec<f32>, // [3, 8192], oldest first (pre-conv, exact copies)
}

/// Outputs of one host chunk.
struct HostOut {
    qkv: Vec<f64>,
    beta: Vec<f64>,
    g: Vec<f64>,
    o: Vec<f64>,
    o16: Vec<f64>,
}

impl HostGdn {
    fn zero() -> Self {
        Self { s: vec![0.0; NV * SH], conv: vec![0.0; 3 * GDN_QKV] }
    }

    fn run(&mut self, w: &HostW, proj: &[f32], t: usize) -> HostOut {
        let pr = |r: usize, c: usize| proj[r * GDN_PROJ_ROWS + c];
        // Conv + silu + l2norm.
        let mut qkv = vec![0f64; t * GDN_QKV];
        qkv.par_chunks_mut(GDN_QKV).enumerate().for_each(|(r, row)| {
            for (ch, out) in row.iter_mut().enumerate() {
                let mut acc = 0f64;
                for lag in 0..4 {
                    let x = if r >= lag {
                        pr(r - lag, ch)
                    } else {
                        self.conv[(3 + r - lag) * GDN_QKV + ch]
                    };
                    acc += w.conv[lag * GDN_QKV + ch] as f64 * x as f64;
                }
                *out = acc * sigmoid(acc);
            }
            for h in 0..32 {
                let v = &mut row[h * DK..(h + 1) * DK];
                let ss: f64 = v.iter().map(|x| x * x).sum();
                let mut inv = 1.0 / (ss + 1e-6).sqrt();
                if h < 16 {
                    inv /= (DK as f64).sqrt();
                }
                v.iter_mut().for_each(|x| *x *= inv);
            }
        });
        let mut beta = vec![0f64; t * NV];
        let mut g = vec![0f64; t * NV];
        for r in 0..t {
            for j in 0..NV {
                beta[r * NV + j] = sigmoid(pr(r, 12288 + j) as f64);
                let x = pr(r, 12320 + j) as f64 + w.dt_bias[j] as f64;
                g[r * NV + j] = -(w.a_log[j] as f64).exp() * softplus(x);
            }
        }
        // Scan per v-head.
        let heads: Vec<Vec<f64>> = self
            .s
            .par_chunks_mut(SH)
            .enumerate()
            .map(|(j, s)| {
                let qh = j / 2;
                let mut o = vec![0f64; t * DV];
                let mut kv = [0f64; DV];
                for r in 0..t {
                    let row = &qkv[r * GDN_QKV..];
                    let q = &row[qh * DK..][..DK];
                    let k = &row[2048 + qh * DK..][..DK];
                    let v = &row[4096 + j * DV..][..DV];
                    let d = g[r * NV + j].exp();
                    let b = beta[r * NV + j];
                    s.iter_mut().for_each(|x| *x *= d);
                    kv.iter_mut().for_each(|x| *x = 0.0);
                    for a in 0..DK {
                        for c in 0..DV {
                            kv[c] += s[a * DV + c] * k[a];
                        }
                    }
                    for a in 0..DK {
                        for c in 0..DV {
                            s[a * DV + c] += k[a] * b * (v[c] - kv[c]);
                        }
                    }
                    let oo = &mut o[r * DV..][..DV];
                    for a in 0..DK {
                        for c in 0..DV {
                            oo[c] += s[a * DV + c] * q[a];
                        }
                    }
                }
                o
            })
            .collect();
        let mut o = vec![0f64; t * GDN_Z];
        let mut o16 = vec![0f64; t * GDN_Z];
        for (j, ho) in heads.iter().enumerate() {
            for r in 0..t {
                let x = &ho[r * DV..][..DV];
                let ms: f64 = x.iter().map(|v| v * v).sum::<f64>() / DV as f64;
                let inv = 1.0 / (ms + 1e-6).sqrt();
                for c in 0..DV {
                    o[r * GDN_Z + j * DV + c] = x[c];
                    let z = pr(r, 8192 + j * DV + c) as f64;
                    o16[r * GDN_Z + j * DV + c] = w.norm[c] as f64 * x[c] * inv * sigmoid(z);
                }
            }
        }
        // Conv history: last 3 rows of cat(old, x).
        let mut all = self.conv.clone();
        for r in 0..t {
            all.extend((0..GDN_QKV).map(|c| pr(r, c)));
        }
        self.conv = all[all.len() - 3 * GDN_QKV..].to_vec();
        HostOut { qkv, beta, g, o, o16 }
    }
}

/// Synthetic pre-conv projection rows: qkv ±2, z ±3, b ±4, a ±4.
fn rand_proj(seed: u32, t: usize) -> Vec<f32> {
    let mut p = lcg(seed, t * GDN_PROJ_ROWS, 1.0);
    for r in 0..t {
        let row = &mut p[r * GDN_PROJ_ROWS..][..GDN_PROJ_ROWS];
        row[..8192].iter_mut().for_each(|x| *x *= 2.0);
        row[8192..12288].iter_mut().for_each(|x| *x *= 3.0);
        row[12288..].iter_mut().for_each(|x| *x *= 4.0);
    }
    p
}

struct Rig {
    s: Arc<Stream>,
    sc: GdnScratch,
    st: GdnState,
}

impl Rig {
    fn new(s: Arc<Stream>) -> Result<Self> {
        let sc = GdnScratch::new(&s, T_MAX, 4096)?;
        let st = GdnState::new(&s)?;
        Ok(Self { s, sc, st })
    }

    /// Sets the device state to the host state (into slot `cur`).
    fn load_state(&mut self, h: &HostGdn) -> Result<()> {
        let cur = self.st.cur;
        self.st.s[cur] = up(&self.s, h.s.iter().map(|&x| x as f32).collect(), &[NV, DK, DV])?;
        self.st.conv[cur] = up(&self.s, h.conv.clone(), &[3, GDN_QKV])?;
        Ok(())
    }

    fn core(&mut self, w: &DevW, proj: &Tensor<f32>, t: usize) -> Result<()> {
        let ctx = ExecutionContext::new(self.s.clone());
        gdn_core(&ctx, w.core(), proj, t, &mut self.st, &self.sc)?;
        self.s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
        Ok(())
    }

    fn state(&self) -> Result<(Vec<f32>, Vec<f32>)> {
        let cur = self.st.cur;
        Ok((down(&self.s, &self.st.s[cur])?, down(&self.s, &self.st.conv[cur])?))
    }
}

/// Device f32 state from a host f64 one (what the device is given).
fn round_state(h: &HostGdn) -> HostGdn {
    HostGdn { s: h.s.iter().map(|&x| x as f32 as f64).collect(), conv: h.conv.clone() }
}

/// Runs one chunk on device and host, checks every output; returns the
/// worst (o16, S) rel-L2.
fn check_chunk(rig: &mut Rig, dw: &DevW, hw: &HostW, host: &mut HostGdn, proj: &[f32], t: usize, tag: &str) -> Result<(f64, f64)> {
    let pd = up(&rig.s, proj.to_vec(), &[t, GDN_PROJ_ROWS])?;
    rig.core(dw, &pd, t)?;
    let want = host.run(hw, proj, t);
    let n = |cols: usize| t * cols;
    let qkv = down(&rig.s, &rig.sc.qkv)?;
    let beta = down(&rig.s, &rig.sc.beta)?;
    let g = down(&rig.s, &rig.sc.g)?;
    let o = down(&rig.s, &rig.sc.o)?;
    let o16 = down16(&rig.s, &rig.sc.o16)?;
    let (s, conv) = rig.state()?;
    let e_qkv = rel_l2(&qkv[..n(GDN_QKV)], &want.qkv);
    let e_beta = rel_l2(&beta[..n(NV)], &want.beta);
    // g below the f32 range is −inf on the device (exp(A_log) overflows):
    // require that, and compare the finite rest.
    let (mut gd, mut gh) = (Vec::new(), Vec::new());
    for (&d, &h) in g[..n(NV)].iter().zip(&want.g) {
        if h < -(f32::MAX as f64) {
            assert!(d == f32::NEG_INFINITY || (d as f64) < -1e30, "{tag} t={t}: g {d} for host {h:e}");
        } else {
            gd.push(d);
            gh.push(h);
        }
    }
    let e_g = rel_l2(&gd, &gh);
    let e_o = rel_l2(&o[..n(GDN_Z)], &want.o);
    let e_o16 = rel_l2(&o16[..n(GDN_Z)], &want.o16);
    let e_s = rel_l2(&s, &host.s);
    let conv_eq = conv == host.conv;
    println!(
        "{tag} t={t:5}: qkv {e_qkv:.2e} beta {e_beta:.2e} g {e_g:.2e} o {e_o:.2e} o16 {e_o16:.2e} S {e_s:.2e} conv {}",
        if conv_eq { "exact" } else { "DIFF" }
    );
    assert!(e_qkv <= 1e-5, "{tag} t={t}: qkv rel-L2 {e_qkv:e}");
    assert!(e_beta <= 1e-5 && e_g <= 1e-5, "{tag} t={t}: beta {e_beta:e} g {e_g:e}");
    assert!(e_o <= 1e-5, "{tag} t={t}: o rel-L2 {e_o:e}");
    assert!(e_o16 <= 1e-3, "{tag} t={t}: o16 rel-L2 {e_o16:e}");
    assert!(e_s <= 1e-5, "{tag} t={t}: S rel-L2 {e_s:e}");
    assert!(conv_eq, "{tag} t={t}: conv state differs");
    Ok((e_o16, e_s))
}

/// G1: every chunk length from a zero state, then a second chunk of the same
/// length on top of a random carried state (S and conv history).
#[test]
fn g1_lengths() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut rig = Rig::new(s)?;
    let hw = HostW::random(7);
    let dw = DevW::new(&rig.s, &hw)?;
    for (i, &t) in [1usize, 2, 63, 64, 65, 1000, 2048].iter().enumerate() {
        rig.st.reset(&rig.s)?;
        let mut host = HostGdn::zero();
        check_chunk(&mut rig, &dw, &hw, &mut host, &rand_proj(100 + i as u32, t), t, "zero ")?;
        // Random carried state.
        let mut host = HostGdn {
            s: lcg(200 + i as u32, NV * SH, 0.5).iter().map(|&x| x as f64).collect(),
            conv: lcg(300 + i as u32, 3 * GDN_QKV, 2.0),
        };
        rig.load_state(&host)?;
        host = round_state(&host);
        check_chunk(&mut rig, &dw, &hw, &mut host, &rand_proj(400 + i as u32, t), t, "carry")?;
    }
    Ok(())
}

/// G1: a 2048-token sequence as one call vs split 1 + 7 + 56 + 1 + 1 + 64 +
/// 127 + 1 + 1000 + 790: outputs, S and conv history bit-identical.
#[test]
fn g1_chunk_split_bit_identical() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut rig = Rig::new(s)?;
    let hw = HostW::random(11);
    let dw = DevW::new(&rig.s, &hw)?;
    let total = 2048;
    let proj = rand_proj(500, total);
    let pd = up(&rig.s, proj.clone(), &[total, GDN_PROJ_ROWS])?;
    rig.st.reset(&rig.s)?;
    rig.core(&dw, &pd, total)?;
    let whole_o16: Vec<f32> = down16(&rig.s, &rig.sc.o16)?[..total * GDN_Z].to_vec();
    let (whole_s, whole_conv) = rig.state()?;

    let splits = [1usize, 7, 56, 1, 1, 64, 127, 1, 1000, 790];
    assert_eq!(splits.iter().sum::<usize>(), total);
    rig.st.reset(&rig.s)?;
    let mut o16 = Vec::new();
    let mut r0 = 0;
    for &n in &splits {
        // SAFETY: `pd` outlives the view.
        let view = unsafe { rows_view(&pd, r0, n) };
        rig.core(&dw, &view, n)?;
        o16.extend_from_slice(&down16(&rig.s, &rig.sc.o16)?[..n * GDN_Z]);
        r0 += n;
    }
    let (split_s, split_conv) = rig.state()?;
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let o_diff = whole_o16.iter().zip(&o16).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    let s_diff = whole_s.iter().zip(&split_s).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    println!("split vs whole: o16 {o_diff} differing values, S {s_diff}, conv equal {}", whole_conv == split_conv);
    assert!(bits(&whole_o16) == bits(&o16), "o16 differs in {o_diff} values");
    assert!(bits(&whole_s) == bits(&split_s), "S differs in {s_diff} values");
    assert!(bits(&whole_conv) == bits(&split_conv), "conv state differs");
    Ok(())
}

/// G1 edge cases: per v-head decay to exactly zero (A_log = 100 → exp
/// overflows, g = −inf; A_log = 30 with a large `a` → g ≈ −1e14), and beta
/// pinned to 0 (b = −200) or 1 (b = +200), mixed across heads, over two
/// chunks with a random carried state.
#[test]
fn g1_edge_decay_beta() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut rig = Rig::new(s)?;
    let mut hw = HostW::random(13);
    for j in 0..NV {
        match j % 4 {
            0 => hw.a_log[j] = 100.0,
            1 => hw.a_log[j] = 30.0,
            _ => {}
        }
    }
    let dw = DevW::new(&rig.s, &hw)?;
    let mut host = HostGdn {
        s: lcg(600, NV * SH, 0.5).iter().map(|&x| x as f64).collect(),
        conv: lcg(601, 3 * GDN_QKV, 2.0),
    };
    rig.load_state(&host)?;
    host = round_state(&host);
    for (k, t) in [5usize, 64].into_iter().enumerate() {
        let mut proj = rand_proj(700 + k as u32, t);
        for r in 0..t {
            let row = &mut proj[r * GDN_PROJ_ROWS..][..GDN_PROJ_ROWS];
            for j in 0..NV {
                // beta: heads j % 8 in {0, 1, 2}: 0; {3, 4}: 1; rest random.
                match j % 8 {
                    0..=2 => row[12288 + j] = -200.0,
                    3 | 4 => row[12288 + j] = 200.0,
                    _ => {}
                }
                if j % 4 == 1 {
                    row[12320 + j] = 30.0;
                }
            }
        }
        check_chunk(&mut rig, &dw, &hw, &mut host, &proj, t, "edge ")?;
    }
    // Heads with g = −inf and beta = 0 must end with S == 0 exactly.
    let (s_dev, _) = rig.state()?;
    for j in [0usize, 8, 16, 24] {
        assert!(s_dev[j * SH..(j + 1) * SH].iter().all(|&x| x == 0.0), "head {j} not zeroed");
    }
    Ok(())
}

/// Host Q8_0 dequantization of a random weight, plus the `Q8Weight`.
fn q8_weight(s: &Arc<Stream>, seed: u32, rows: usize, cols: usize, scale: f32) -> Result<(Q8Weight, Vec<f32>)> {
    let w = lcg(seed, rows * cols, scale);
    let (q, sc) = grout::inkling::weights::quantize_q8_0(&w, cols);
    let deq: Vec<f32> = q.iter().enumerate().map(|(i, &c)| c as f32 * sc[i / 32].to_f32()).collect();
    let qw = Q8Weight { q: up(s, q, &[rows, cols])?, s: up(s, sc, &[rows, cols / 32])?, rows, cols };
    Ok((qw, deq))
}

/// `gdn_block` end to end with Q8_0 projections (skips while
/// `dense::linear_q8` is a stub).
#[test]
fn g1_block_with_projections() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut rig = Rig::new(s.clone())?;
    let hw = HostW::random(17);
    let dw = DevW::new(&s, &hw)?;
    let (proj, proj_h) = q8_weight(&s, 800, GDN_PROJ_ROWS, HIDDEN, 0.05)?;
    let (out_proj, out_h) = q8_weight(&s, 801, HIDDEN, GDN_Z, 0.03)?;
    let w = GdnWeights {
        proj,
        conv: dw.conv.clone(),
        a_log: dw.a_log.clone(),
        dt_bias: dw.dt_bias.clone(),
        norm: dw.norm.clone(),
        out_proj,
    };
    let y = up(&s, vec![0f32; T_MAX * HIDDEN], &[T_MAX, HIDDEN])?;
    let mut host = HostGdn::zero();
    for (k, t) in [1usize, 9, 300].into_iter().enumerate() {
        let m: Vec<f32> = lcg(900 + k as u32, T_MAX * HIDDEN, 1.0).iter().map(|&x| f16::from_f32(x).to_f32()).collect();
        let md = up(&s, m.iter().map(|&x| f16::from_f32(x)).collect::<Vec<_>>(), &[T_MAX, HIDDEN])?;
        let ctx = ExecutionContext::new(s.clone());
        match gdn_block(&ctx, &w, &md, t, &mut rig.st, &rig.sc, &y) {
            Err(e) if e.to_string().contains("unimplemented") => {
                eprintln!("skipping: {e}");
                return Ok(());
            }
            r => r?,
        }
        s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
        drop(ctx);
        // Host: proj = W·m (f64), core, y = Wo·round16(o16).
        let p: Vec<f32> = (0..t * GDN_PROJ_ROWS)
            .into_par_iter()
            .map(|i| {
                let (r, o) = (i / GDN_PROJ_ROWS, i % GDN_PROJ_ROWS);
                let wr = &proj_h[o * HIDDEN..][..HIDDEN];
                let mr = &m[r * HIDDEN..][..HIDDEN];
                wr.iter().zip(mr).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() as f32
            })
            .collect();
        let out = host.run(&hw, &p, t);
        let o16: Vec<f64> = out.o16.iter().map(|&x| f16::from_f32(x as f32).to_f32() as f64).collect();
        let want: Vec<f64> = (0..t * HIDDEN)
            .into_par_iter()
            .map(|i| {
                let (r, o) = (i / HIDDEN, i % HIDDEN);
                let wr = &out_h[o * GDN_Z..][..GDN_Z];
                wr.iter().zip(&o16[r * GDN_Z..][..GDN_Z]).map(|(&a, &b)| a as f64 * b).sum()
            })
            .collect();
        let got = &down(&s, &y)?[..t * HIDDEN];
        let e = rel_l2(got, &want);
        println!("block t={t}: y rel-L2 {e:.2e}");
        assert!(e <= 3e-3, "block t={t}: y rel-L2 {e:e}");
    }
    Ok(())
}

/// One layer's core (`gdn_core`, no projections) at t = 1 and t = 2048,
/// median of repeated launches. `--ignored --nocapture`.
#[test]
#[ignore]
fn bench_core() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut rig = Rig::new(s.clone())?;
    let hw = HostW::random(19);
    let dw = DevW::new(&s, &hw)?;
    let pd = up(&s, rand_proj(1000, T_MAX), &[T_MAX, GDN_PROJ_ROWS])?;
    for (t, reps) in [(1usize, 200usize), (2048, 10)] {
        rig.core(&dw, &pd, t)?; // JIT + warm
        let mut times = Vec::new();
        for _ in 0..reps {
            let t0 = Instant::now();
            rig.core(&dw, &pd, t)?;
            times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("gdn_core t={t}: median {:.3} ms (min {:.3})", times[reps / 2], times[0]);
    }
    Ok(())
}

/// Little-endian bf16 / f16 / f32 tensor data as f32.
fn st_f32(v: &safetensors::tensor::TensorView<'_>) -> Vec<f32> {
    use safetensors::Dtype;
    let d = v.data();
    match v.dtype() {
        Dtype::BF16 => d.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect(),
        Dtype::F16 => d.chunks_exact(2).map(|b| f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32()).collect(),
        Dtype::F32 => d.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
        t => panic!("unexpected dtype {t:?}"),
    }
}

/// A checkpoint tensor by name, via `model.safetensors.index.json`.
fn ckpt_tensor(dir: &std::path::Path, name: &str) -> Result<Vec<f32>> {
    let idx: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("model.safetensors.index.json"))?)?;
    let shard = idx["weight_map"][name].as_str().ok_or_else(|| anyhow!("{name} not in the index"))?;
    let f = std::fs::File::open(dir.join(shard))?;
    // SAFETY: read-only map of a checkpoint nobody writes during the test.
    let map = unsafe { memmap2::Mmap::map(&f)? };
    let st = safetensors::SafeTensors::deserialize(&map)?;
    Ok(st_f32(&st.tensor(name)?))
}

/// Q8_0 round trip of a row-major `[rows, cols]` weight (what grout stores
/// and the emulated reference uses).
fn q8_round(w: &[f32], cols: usize) -> Vec<f32> {
    let (q, s) = grout::inkling::weights::quantize_q8_0(w, cols);
    q.iter().enumerate().map(|(i, &c)| c as f32 * s[i / 32].to_f32()).collect()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    for (x, y) in a.chunks_exact(16).zip(b.chunks_exact(16)) {
        for i in 0..16 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum()
}

/// `out[t, r] = w[r, :] · x[t, :]` on the host (rayon, f32).
fn host_linear(w: &[f32], rows: usize, x: &[f32], t: usize) -> Vec<f32> {
    let k = x.len() / t;
    let mut out = vec![0f32; t * rows];
    out.par_chunks_mut(rows).enumerate().for_each(|(r, o)| {
        let xr = &x[r * k..][..k];
        for (i, v) in o.iter_mut().enumerate() {
            *v = dot(&w[i * k..][..k], xr);
        }
    });
    out
}

/// G2: real layer-0 and layer-2 GDN weights (Q8_0-rounded like grout) and
/// the emulated reference's op dumps (`src/qwen4/REFERENCE.md` in the
/// reference workspace): `f16(attn.m)` → y vs `attn.y_m16`, gate rel-L2 ≤
/// 3e-3 and cosine ≥ 0.9999. The projections run on the host (test-local,
/// f32) until `dense::linear_q8` lands; the device runs `gdn_core` as one
/// prefill chunk of T − 64 rows plus 64 single-token decode steps.
///
/// `GROUT_QWEN4_MODEL` = the RadixArk checkpoint dir (GDN weights are BF16
/// there), `GROUT_QWEN4_REF` = an op-dump dir (`.../qwen4_ref/ops_wt1538_emu`)
/// or its parent (then `ops_wt1538_emu` is used).
#[test]
#[ignore]
fn g2_layers_0_2() -> Result<()> {
    let (Ok(model), Ok(refdir)) = (std::env::var("GROUT_QWEN4_MODEL"), std::env::var("GROUT_QWEN4_REF")) else {
        eprintln!("skipping: set GROUT_QWEN4_MODEL and GROUT_QWEN4_REF");
        return Ok(());
    };
    let Some(s) = gpu() else { return Ok(()) };
    let model = std::path::PathBuf::from(model);
    let mut refdir = std::path::PathBuf::from(refdir);
    if !refdir.join("index.json").exists() {
        refdir = refdir.join("ops_wt1538_emu");
    }
    for l in [0usize, 2] {
        let p = |n: &str| format!("model.language_model.layers.{l}.linear_attn.{n}");
        let mut w_in = Vec::with_capacity(GDN_PROJ_ROWS * HIDDEN);
        for n in ["in_proj_qkv.weight", "in_proj_z.weight", "in_proj_b.weight", "in_proj_a.weight"] {
            w_in.extend(q8_round(&ckpt_tensor(&model, &p(n))?, HIDDEN));
        }
        assert_eq!(w_in.len(), GDN_PROJ_ROWS * HIDDEN);
        let w_out = q8_round(&ckpt_tensor(&model, &p("out_proj.weight"))?, GDN_Z);
        let conv = ckpt_tensor(&model, &p("conv1d.weight"))?; // [8192, 1, 4]
        let mut lag = vec![0f32; 4 * GDN_QKV];
        for c in 0..GDN_QKV {
            for (l4, row) in lag.chunks_exact_mut(GDN_QKV).enumerate() {
                row[c] = conv[c * 4 + 3 - l4];
            }
        }
        let hw = HostW {
            conv: lag,
            a_log: ckpt_tensor(&model, &p("A_log"))?,
            dt_bias: ckpt_tensor(&model, &p("dt_bias"))?,
            norm: ckpt_tensor(&model, &p("norm.weight"))?,
        };
        let dw = DevW::new(&s, &hw)?;

        let f = std::fs::File::open(refdir.join(format!("L{l}.safetensors")))?;
        // SAFETY: read-only map of a finished dump.
        let map = unsafe { memmap2::Mmap::map(&f)? };
        let st = safetensors::SafeTensors::deserialize(&map)?;
        let m: Vec<f32> = st_f32(&st.tensor("attn.m")?).iter().map(|&x| f16::from_f32(x).to_f32()).collect();
        let y_ref: Vec<f64> = st_f32(&st.tensor("attn.y_m16")?).iter().map(|&x| x as f64).collect();
        let t = m.len() / HIDDEN;
        anyhow::ensure!(t <= T_MAX, "dump has {t} rows > {T_MAX}");

        let t0 = Instant::now();
        let proj = host_linear(&w_in, GDN_PROJ_ROWS, &m, t);
        let host_s = t0.elapsed().as_secs_f64();
        let pd = up(&s, proj, &[t, GDN_PROJ_ROWS])?;
        let mut rig = Rig::new(s.clone())?;
        let mut o16 = Vec::with_capacity(t * GDN_Z);
        let pre = t.saturating_sub(64);
        let mut r0 = 0;
        for n in std::iter::once(pre).chain(std::iter::repeat_n(1, t - pre)) {
            // SAFETY: `pd` outlives the view.
            let view = unsafe { rows_view(&pd, r0, n) };
            rig.core(&dw, &view, n)?;
            o16.extend(down16(&s, &rig.sc.o16)?[..n * GDN_Z].iter().map(|&x| x));
            r0 += n;
        }
        let y = host_linear(&w_out, HIDDEN, &o16, t);
        let e = rel_l2(&y, &y_ref);
        let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
        for (&a, &b) in y.iter().zip(&y_ref) {
            ab += a as f64 * b;
            aa += a as f64 * a as f64;
            bb += b * b;
        }
        let cos = ab / (aa * bb).sqrt();
        let mut rows: Vec<f64> = (0..t).map(|r| rel_l2(&y[r * HIDDEN..][..HIDDEN], &y_ref[r * HIDDEN..][..HIDDEN])).collect();
        let dec = rel_l2(&y[pre * HIDDEN..], &y_ref[pre * HIDDEN..]);
        rows.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "L{l} T={t}: y rel-L2 {e:.2e} cos {cos:.7} | per-row median {:.2e} max {:.2e} | decode tail {dec:.2e} (host proj {host_s:.1}s)",
            rows[t / 2],
            rows[t - 1]
        );
        assert!(e <= 3e-3 && cos >= 0.9999, "L{l}: rel-L2 {e:e} cos {cos}");
    }
    Ok(())
}
