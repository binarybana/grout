//! Two-term FP4 prefill (`glimmer::fp4x2`, `--arith w4a4x2`). Kernels against host references on synthetic data (a GPU, no
//! checkpoint); the engine on real weights (`real_*`; `GLIMMER_REQUIRE=1` turns a missing checkpoint into a failure).
//! `gpu-run -m "glimmer fp4x2" -M 12 -- <test binary> --nocapture --test-threads 1`.

use anyhow::{Result, ensure};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream};
use cutile::tensor::{Tensor, ToHostVec};
use grout::dense_fp4::{Nvfp4Weight, gemm_nvfp4};
use grout::glimmer::backend::{Backend, BackendOptions};
use grout::glimmer::config::*;
use grout::glimmer::engine::{BlockKind, BlockOpts, Engine, EngineOptions, MlpPrefill, Policy, ProbeT, read_into};
use grout::glimmer::fp4x2::{self, Codes, LARGE, RowTile, SMALL};
use grout::glimmer::{kernels as k, weights};
use grout::nemotron_decision::dequant::{E2M1, e4m3_to_f32, f32_to_e4m3};
use grout::server::glimmer_worker::GlimmerBackend;
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::sync::Arc;

fn setup() -> Option<Arc<Stream>> {
    match Context::device_count() {
        Ok(n) if n > 0 => Some(Context::new(0).ok()?.new_stream().ok()?),
        _ => {
            weights::skip("no CUDA device");
            None
        }
    }
}

fn up<T: cutile::DType>(s: &Arc<Stream>, v: Vec<T>) -> Result<Tensor<T>> {
    Ok(api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?)
}

fn view<A: cutile::DType, T: cutile::DType>(b: &Tensor<A>, off: usize, shape: &[usize], stride: usize) -> Tensor<T> {
    let st = if shape.len() == 2 { vec![stride as i32, 1] } else { vec![1] };
    unsafe { Tensor::borrow_raw_parts(b.device_pointer().cu_deviceptr() + off as u64, b.context().clone(), shape.iter().map(|&d| d as i32).collect(), st) }
}

fn down<T: cutile::DType>(s: &Arc<Stream>, t: &Tensor<T>) -> Result<Vec<T>> {
    let n: usize = t.shape().iter().map(|&d| d as usize).product();
    Ok(Arc::new(view::<T, T>(t, 0, &[n], 1)).to_host_vec().sync_on(s)?)
}

fn randn(r: &mut StdRng) -> f32 {
    let (a, b): (f32, f32) = (r.gen_range(1e-7..1.0), r.gen_range(0.0..1.0));
    (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
}

/// Nearest e2m1 code, ties to even, of a value already clamped to ±6.
fn e2m1(v: f32) -> u8 {
    let a = v.abs();
    let (mut best, mut bd) = (0usize, f32::MAX);
    for (i, &m) in E2M1[..8].iter().enumerate() {
        let d = (a - m).abs();
        if d < bd || (d == bd && i % 2 == 0) {
            (best, bd) = (i, d);
        }
    }
    best as u8 | if best > 0 && v < 0.0 { 8 } else { 0 }
}

struct Row {
    g: f32,
    /// Term 1 then term 2.
    codes: [Vec<u8>; 2],
    scales: [Vec<u8>; 2],
}

/// The recipe of the module docs on one row, in f32.
fn quant_host(x: &[f16]) -> Row {
    let am = x.iter().fold(0f32, |a, v| a.max(v.to_f32().abs()));
    let g = if am / 2688.0 > 0.0 { am / 2688.0 } else { 1.0 };
    let ig = 1.0 / g;
    let mut o = Row { g, codes: Default::default(), scales: Default::default() };
    for b in x.chunks_exact(16) {
        let mut v: Vec<f32> = b.iter().map(|v| v.to_f32() * ig).collect();
        for t in 0..2 {
            let m = v.iter().fold(0f32, |a, x| a.max(x.abs()));
            let sc = f32_to_e4m3((m * 0.166_666_67).min(448.0));
            let s = e4m3_to_f32(sc);
            let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
            for x in v.iter_mut() {
                let c = e2m1((*x * inv).clamp(-6.0, 6.0));
                o.codes[t].push(c);
                *x -= E2M1[c as usize] * s;
            }
            o.scales[t].push(sc);
        }
    }
    o
}

impl Row {
    fn term(&self, t: usize, j: usize) -> f64 {
        E2M1[self.codes[t][j] as usize] as f64 * e4m3_to_f32(self.scales[t][j / 16]) as f64 * self.g as f64
    }

    fn value(&self, j: usize) -> f64 {
        self.term(0, j) + self.term(1, j)
    }
}

fn nib(c: u8) -> u8 {
    if c & 7 == 0 { 0 } else { c & 15 }
}

/// Device buffers of codes, filled with 0xff (NaN scales): rows a kernel does not write must not matter.
struct Buf {
    c: Tensor<u8>,
    s: Tensor<u8>,
    g: Tensor<f32>,
}

impl Buf {
    fn new(s: &Arc<Stream>, cap: usize, kk: usize) -> Result<Self> {
        Ok(Self { c: up(s, vec![0xffu8; cap * kk])?, s: up(s, vec![0xffu8; cap * kk / 8])?, g: up(s, vec![f32::NAN; cap])? })
    }

    fn codes(&self, cap: usize, kk: usize) -> Codes {
        Codes { codes: view(&self.c, 0, &[cap, kk], kk), scales: view(&self.s, 0, &[cap, kk / 8], kk / 8), gs: view(&self.g, 0, &[cap], 1), cap, k: kk }
    }

    fn check(&self, s: &Arc<Stream>, what: &str, rows: &[Row], kk: usize) -> Result<()> {
        let (c, sc, g) = (down(s, &self.c)?, down(s, &self.s)?, down(s, &self.g)?);
        for (i, h) in rows.iter().enumerate() {
            ensure!(g[i].to_bits() == h.g.to_bits(), "{what}: row scale {i}: {} vs {}", g[i], h.g);
            for t in 0..2 {
                let o = i * kk / 8 + t * kk / 16;
                ensure!(sc[o..o + kk / 16] == h.scales[t][..], "{what}: block scales of row {i}, term {t}");
                for j in 0..kk {
                    let b = c[i * kk + t * kk / 2 + j / 2];
                    let got = nib(if j % 2 == 0 { b } else { b >> 4 });
                    ensure!(got == h.codes[t][j], "{what}: row {i} term {t} column {j}: code {got} vs {}", h.codes[t][j]);
                }
            }
        }
        Ok(())
    }
}

/// Normal values with the cases that can go wrong: outliers, blocks far below the row's maximum, zero blocks, a zero
/// row, rows at both ends of f16.
fn inputs(r: &mut StdRng, rows: usize, kk: usize) -> Vec<f16> {
    let mut x = Vec::with_capacity(rows * kk);
    for i in 0..rows {
        let row = match i % 9 {
            3 => 6e-8,
            4 => 15000.0,
            5 => 0.0,
            _ => 1.0,
        };
        for j in 0..kk {
            let block = match j / 16 % 7 {
                2 => 1e-3,
                3 => 1e-5,
                4 => 0.0,
                _ => 1.0,
            };
            let spike = if j == 7 * i % kk && i % 9 < 3 { 60.0 } else { 1.0 };
            let v = randn(r) * row * block * spike;
            x.push(f16::from_f32(v.clamp(-65504.0, 65504.0)));
        }
    }
    x
}

#[test]
fn quantizer_matches_host() -> Result<()> {
    let Some(s) = setup() else { return Ok(()) };
    let ctx = ExecutionContext::new(s.clone());
    let mut r = StdRng::seed_from_u64(1);
    for kk in [Q_WIDTH, HIDDEN, INTER] {
        let cap = 128;
        let x = inputs(&mut r, cap, kk);
        let host: Vec<Row> = x.chunks_exact(kk).map(quant_host).collect();
        let dx = up(&s, x)?;
        for t in [17, 64, 100] {
            for rt in [fp4x2::QUANT, RowTile { br: 4, occ: 0 }] {
                let b = Buf::new(&s, cap, kk)?;
                fp4x2::quantize(&ctx, &b.codes(cap, kk), &view(&dx, 0, &[cap, kk], kk), t, rt)?;
                b.check(&s, &format!("K {kk}, {t} rows, {rt:?}"), &host[..t], kk)?;
            }
        }
    }
    Ok(())
}

/// The fused norm: the residual and the codes of the plain kernel followed by the quantizer, bit for bit.
#[test]
fn fused_norm_matches_plain() -> Result<()> {
    let Some(s) = setup() else { return Ok(()) };
    let ctx = ExecutionContext::new(s.clone());
    let mut r = StdRng::seed_from_u64(2);
    let (cap, h) = (2048usize, HIDDEN);
    let mut rnd = |sd: f32, n: usize| -> Vec<f32> { (0..n).map(|i| randn(&mut r) * sd * if i / h % 5 == 4 { 1e-3 } else { 1.0 }).collect() };
    let mut yv = rnd(3.0, cap * h);
    yv[2 * h..3 * h].fill(0.0);
    let (y, h0) = (up(&s, yv)?, up(&s, rnd(10.0, cap * h))?);
    let (wa, wb) = (up(&s, rnd(1.0, h))?, up(&s, rnd(1.0, h))?);
    let f = |b: &Tensor<f32>| view::<f32, f32>(b, 0, &[cap, h], h);
    let ones = up(&s, vec![1f32; cap])?;
    for t in [17, 64, 100, 2047] {
        let (h1, h2, x) = (up(&s, vec![0f32; cap * h])?, up(&s, vec![0f32; cap * h])?, up(&s, vec![f16::ZERO; cap * h])?);
        let xv: Tensor<f16> = view(&x, 0, &[cap, h], h);
        let (a, b) = (Buf::new(&s, cap, h)?, Buf::new(&s, cap, h)?);
        k::post_add_pre(&ctx, &f(&h1), &xv, &f(&h0), &f(&y), &ones, &wa, &wb, t)?;
        fp4x2::quantize(&ctx, &a.codes(cap, h), &xv, t, fp4x2::QUANT)?;
        fp4x2::post_add_pre_quantize(&ctx, &f(&h2), &b.codes(cap, h), &f(&h0), &f(&y), &wa, &wb, t, fp4x2::NORM_QUANT)?;
        let same = |a: Vec<f32>, b: Vec<f32>, n: usize| a[..n].iter().zip(&b[..n]).all(|(x, y)| x.to_bits() == y.to_bits());
        ensure!(same(down(&s, &h1)?, down(&s, &h2)?, t * h), "{t} rows: residual");
        ensure!(same(down(&s, &a.g)?, down(&s, &b.g)?, t), "{t} rows: row scales");
        ensure!(down(&s, &a.c)?[..t * h] == down(&s, &b.c)?[..t * h] && down(&s, &a.s)?[..t * h / 8] == down(&s, &b.s)?[..t * h / 8], "{t} rows: codes");
        // And the plain one is the host's.
        let xs = down(&s, &x)?;
        let host: Vec<Row> = xs.chunks_exact(h).take(t.min(40)).map(quant_host).collect();
        b.check(&s, &format!("fused, {t} rows"), &host, h)?;
    }
    Ok(())
}

/// The GEMM on these codes against the f64 product of the same operands, for every tile, with tails; all tiles give the
/// same bits, into a strided output whose other columns stay untouched. The tensor cores accumulate with a small bias towards
/// zero that grows with the chain (TODO.md, SIMT), so the limit is relative: at most twice the worst error of the
/// established one-term kernel (`dense_fp4::gemm_nvfp4`) on term 1 of the same operands, whose chain is half as long.
#[test]
fn gemm_matches_host() -> Result<()> {
    let Some(s) = setup() else { return Ok(()) };
    let ctx = ExecutionContext::new(s.clone());
    let mut r = StdRng::seed_from_u64(3);
    let (n, ldc, g2) = (256usize, 384usize, 2.3e-4f32);
    for kk in [Q_WIDTH, HIDDEN, INTER] {
        let cap = 2048;
        // Rows repeat with period 128, so the host needs 128 of them.
        let base = inputs(&mut r, 128, kk);
        let host: Vec<Row> = base.chunks_exact(kk).map(quant_host).collect();
        let dx = up(&s, base.iter().copied().cycle().take(cap * kk).collect::<Vec<_>>())?;
        let wc: Vec<u8> = (0..n * kk / 2).map(|_| r.r#gen()).collect();
        let ws: Vec<u8> = (0..n * kk / 16).map(|_| r.gen_range(0..0x7f)).collect();
        let (dc, ds) = (up(&s, wc.clone())?, up(&s, ws.clone())?);
        let w = Nvfp4Weight { codes: view(&dc, 0, &[n, kk / 2], kk / 2), scales: view(&ds, 0, &[n, kk / 16], kk / 16), n, k: kk };
        let wv = |a: usize, j: usize| {
            let b = wc[a * kk / 2 + j / 2];
            E2M1[(if j % 2 == 0 { b & 15 } else { b >> 4 }) as usize] as f64 * e4m3_to_f32(ws[a * kk / 16 + j / 16]) as f64 * g2 as f64
        };
        let mut want = vec![(0f64, 0f64); 128 * n];
        let mut want1 = vec![(0f64, 0f64); 128 * n];
        for a in 0..n {
            let col: Vec<f64> = (0..kk).map(|j| wv(a, j)).collect();
            for (i, h) in host.iter().enumerate() {
                want[i * n + a] = (0..kk).fold((0.0, 0.0), |(v, m), j| {
                    let p = h.value(j) * col[j];
                    (v + p, m + p.abs())
                });
                want1[i * n + a] = (0..kk).fold((0.0, 0.0), |(v, m), j| {
                    let p = h.term(0, j) * col[j];
                    (v + p, m + p.abs())
                });
            }
        }
        let one = {
            let b = Buf::new(&s, cap, kk)?;
            fp4x2::quantize(&ctx, &b.codes(cap, kk), &view(&dx, 0, &[cap, kk], kk), 128, fp4x2::QUANT)?;
            // Term 1's columns, packed as that kernel wants them.
            let (c, sc) = (down(&s, &b.c)?, down(&s, &b.s)?);
            let half = |v: &[u8], w: usize| v.chunks_exact(w).take(128).flat_map(|r| r[..w / 2].to_vec()).collect::<Vec<u8>>();
            let (c1, s1) = (up(&s, half(&c, kk))?, up(&s, half(&sc, kk / 8))?);
            let out = up(&s, vec![0f32; 128 * n])?;
            gemm_nvfp4(&ctx, &view(&out, 0, &[128, n], n), &view(&c1, 0, &[128, kk / 2], kk / 2), &view(&s1, 0, &[128, kk / 16], kk / 16), &w, g2, false)?;
            let o = down(&s, &out)?;
            o.iter().zip(&want1).enumerate().filter(|(_, (_, w))| w.1 > 0.0).fold(0f64, |a, (i, (&v, w))| a.max((v as f64 * host[i / n].g as f64 - w.0).abs() / w.1))
        };
        let (mut worst, mut biased) = (0f64, 0f64);
        for t in [17, 64, 100, 2047] {
            let b = Buf::new(&s, cap, kk)?;
            let q = b.codes(cap, kk);
            fp4x2::quantize(&ctx, &q, &view(&dx, 0, &[cap, kk], kk), t, fp4x2::QUANT)?;
            let mut first: Option<Vec<f32>> = None;
            for tl in SMALL.iter().map(|x| x.0).chain([LARGE]) {
                let out = up(&s, vec![-7f32; cap * ldc])?;
                fp4x2::gemm(&ctx, &view(&out, 128 * 4, &[cap, n], ldc), &q, &w, g2, t, tl)?;
                let o = down(&s, &out)?;
                let mut live = Vec::with_capacity(t * n);
                for i in 0..t {
                    ensure!(o[i * ldc..i * ldc + 128].iter().all(|&v| v == -7.0), "columns outside the view");
                    live.extend_from_slice(&o[i * ldc + 128..(i + 1) * ldc]);
                }
                for (i, &v) in live.iter().enumerate() {
                    let (x, m) = want[i / n % 128 * n + i % n];
                    let e = if m > 0.0 { (v as f64 - x) / m } else { v.abs() as f64 };
                    ensure!(v.is_finite(), "K {kk}, {t} rows, {tl:?}: row {} column {}: {v}", i / n, i % n);
                    worst = worst.max(e.abs());
                    biased += e / (t * n) as f64;
                }
                match &first {
                    None => first = Some(live),
                    Some(f) => ensure!(f.iter().zip(&live).all(|(a, b)| a.to_bits() == b.to_bits()), "K {kk}, {t} rows: {tl:?} gives other bits"),
                }
            }
        }
        println!("gemm K {kk}: worst error {worst:.2e} of the sum of magnitudes (mean {:.1e}); one term, the existing kernel: {one:.2e}", biased / 12.0);
        ensure!(worst <= 2.0 * one && worst < 1e-5, "K {kk}: {worst:.2e} against {one:.2e}");
    }
    Ok(())
}

fn prompt() -> Option<(std::path::PathBuf, Vec<u32>)> {
    let dir = weights::test_checkpoint()?;
    let Ok(f) = std::fs::read(weights::test_reference_dir().join("text/p9000.safetensors")) else {
        weights::skip("no reference prompt p9000");
        return None;
    };
    let st = safetensors::SafeTensors::deserialize(&f).ok()?;
    Some((dir, st.tensor("input_ids").ok()?.data().chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u32).collect()))
}

fn kl(a: &[f32], b: &[f32]) -> f64 {
    let ls = |v: &[f32]| {
        let m = v.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
        let z = v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln() + m;
        v.iter().map(|&x| x as f64 - z).collect::<Vec<_>>()
    };
    let (p, q) = (ls(a), ls(b));
    p.iter().zip(&q).map(|(a, b)| a.exp() * (a - b)).sum()
}

fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Input errors per projection on real activations against the emulation's (REFERENCE.md §9); probes change no bit; step
/// blocks after one and the same prefill have the bits of `fast`; chunked against one-shot prefill.
#[test]
fn real_engine() -> Result<()> {
    let Some((dir, ids)) = prompt() else { return Ok(()) };
    let opts = EngineOptions { max_seq: 8192, chunk: 4096, policy: Policy::parse("w4a4x2")?, kv: Some("f16".into()), ..Default::default() };
    let mut e = Engine::load(&dir, &opts)?;
    let s = e.stream().clone();

    let t = 300;
    e.prefill(&ids[..t])?;
    let plain = e.read_logits(0, t)?;
    e.reset();
    let mut err: std::collections::BTreeMap<String, (f64, f64)> = Default::default();
    let mut probe = |_l: usize, name: &str, p: ProbeT| -> Result<()> {
        let (ProbeT::F16(x), true) = (p, ["input_norm", "attn_gated", "pre_ff_norm", "down_in"].contains(&name)) else { return Ok(()) };
        let kk = x.shape()[1] as usize;
        let mut h = vec![f16::ZERO; t * kk];
        read_into(&s, x, 0, &mut h)?;
        let a = err.entry(name.to_string()).or_default();
        for row in h.chunks_exact(kk).step_by(7) {
            let q = quant_host(row);
            for (j, v) in row.iter().enumerate() {
                let v = v.to_f32() as f64;
                a.0 += (q.value(j) - v).powi(2);
                a.1 += v * v;
            }
        }
        Ok(())
    };
    e.forward_block(&ids[..t], BlockKind::Prefill, &mut BlockOpts { probe: Some(&mut probe), ..Default::default() })?;
    e.commit(t)?;
    ensure!(same(&plain, &e.read_logits(0, t)?), "a probed block (plain norms) has other bits than the fused one");
    for (name, (d, n)) in &err {
        let r = (d / n).sqrt();
        println!("input error of {name}: {r:.4}");
        ensure!(r < 0.0115, "{name}: {r}");
    }

    // Steps: the same cache, both policies.
    let snap = e.len();
    let mut runs = Vec::new();
    for p in ["w4a4x2", "fast"] {
        e.policy = Policy::parse(p)?;
        let mut v = Vec::new();
        for c in ids[t..t + 33].chunks(16) {
            e.forward_block(c, BlockKind::Step, &mut BlockOpts::default())?;
            v.extend(e.read_logits(0, c.len())?);
            e.commit(c.len())?;
        }
        runs.push(v);
        e.kv_mut().truncate(snap)?;
    }
    ensure!(same(&runs[0], &runs[1]), "step blocks differ between the policies");

    // Partitions.
    e.policy = Policy::parse("w4a4x2")?;
    let last = |e: &mut Engine, cuts: &[usize]| -> Result<Vec<f32>> {
        e.reset();
        let mut p = 0;
        for &c in cuts {
            e.prefill(&ids[p..c])?;
            p = c;
        }
        e.last_logits()
    };
    let mut kls = Vec::new();
    for n in [700usize, 2047, 2049, 4096] {
        let one = last(&mut e, &[n])?;
        ensure!(same(&one, &last(&mut e, &[n])?), "not reproducible at {n}");
        for cuts in [vec![n / 2, n], vec![17, 100, n], vec![n - 17, n]] {
            let k = kl(&one, &last(&mut e, &cuts)?);
            println!("{n} rows in one block against {cuts:?}: KL {k:.2e}");
            kls.push(k);
        }
    }
    let mean = kls.iter().sum::<f64>() / kls.len() as f64;
    println!("mean KL between partitions {mean:.2e}");
    ensure!(mean <= 1e-3, "partitions: mean KL {mean:.2e}");
    // The memory comes back at a synchronization some time after the drop; the next test plans with what is free.
    let free = || grout::qwen4::memlog::free_mib().unwrap_or(0.0);
    let want = free() + 14000.0;
    drop(e);
    for _ in 0..1000 {
        s.synchronize().map_err(|e| anyhow::anyhow!("sync: {e:?}"))?;
        if free() > want {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    Ok(())
}

/// After the server's warmup no prompt length compiles anything or looks up a new kernel. `GLIMMER_TRELLIS`: with these MLPs.
#[test]
fn real_no_compilation_after_warmup() -> Result<()> {
    let Some((dir, ids)) = prompt() else { return Ok(()) };
    let opts = BackendOptions { max_seq: Some(20000), chunk: Some(8192), policy: Policy::parse("w4a4x2")?, snapshots: 0, warmup: true, trellis_mlp: std::env::var_os("GLIMMER_TRELLIS").map(Into::into), ..Default::default() };
    ensure!(opts.policy.mlp_prefill == MlpPrefill::W4A4x2, "policy");
    let mut b = Backend::load(&dir, opts)?;
    let (n0, f0) = (cutile::tile_kernel::jit_compile_count(), grout::glimmer::simt_gemv::functions_loaded());
    for n in [1, 15, 17, 40, 63, 64, 65, 130, 200, 400, 513, 700, 1000, 1025, 1500, 2048, 3001, 4096, 5000, 8192] {
        for p0 in [0, 37, 1000] {
            b.reset()?;
            if p0 > 0 {
                b.prefill(&ids[..p0], &[], 0)?;
            }
            b.prefill(&ids.iter().copied().cycle().take(n).collect::<Vec<_>>(), &[], 0)?;
            b.generate(None, 3, &[], &mut |_| true)?;
            let d = cutile::tile_kernel::jit_compile_count() - n0;
            ensure!(d == 0, "{n} tokens after {p0}: {d} kernels compiled");
            let f = grout::glimmer::simt_gemv::functions_loaded() - f0;
            ensure!(f == 0, "{n} tokens after {p0}: {f} kernels looked up");
        }
    }
    Ok(())
}
