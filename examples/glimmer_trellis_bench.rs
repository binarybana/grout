//! Correctness verification + RTX 5090 speed benchmark for parameterized
//! packed `3inst` trellis MMA GEMV (`R ∈ {5, 6, 7}`) vs NVFP4 (`4.5 bpw`).

use std::io::BufRead;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{CudaContext, Stream};
use cutile::prelude::{Reshape, ToHostVec};
use cutile::tensor::Tensor;
use grout::cuda_graph_cond::PlainGraph;
use grout::glimmer::config::{HIDDEN, INTER};
use grout::glimmer::simt_gemv::{self, Kind, Out};
use grout::glimmer::trellis::{
    BLOCK_LEN, CodebookKind, PackedTrellisWeight, STEPS, TrellisSpec, TrellisWeight, build_codebook,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn verify_one(stream: &Arc<Stream>, l: usize, r: usize, k: usize) -> Result<()> {
    let spec = TrellisSpec::new(l, r)?;
    let (cb0, cb1, _) = build_codebook(spec, CodebookKind::ThreeInst);
    let m = 256usize;
    let nb = m * (k / BLOCK_LEN);
    let mut rng = StdRng::seed_from_u64((l * 100 + r) as u64);
    let syms: Vec<u8> = (0..nb * STEPS).map(|_| rng.gen_range(0..(1u8 << r))).collect();
    let init_states: Vec<i32> = (0..nb).map(|_| rng.gen_range(0..(1i32 << (l - r)))).collect();
    let scales: Vec<f16> = (0..nb).map(|_| f16::from_f32(rng.gen_range(0.01f32..0.05f32))).collect();

    // CPU reference weights [m, k]
    let mut w_cpu = vec![0.0f32; m * k];
    let st_mask = (1usize << (l - r)) - 1;
    let e_mask = (1usize << l) - 1;
    for row in 0..m {
        for b in 0..(k / BLOCK_LEN) {
            let bi = row * (k / BLOCK_LEN) + b;
            let mut st = init_states[bi] as usize;
            let sc = scales[bi].to_f32();
            for s in 0..STEPS {
                let sym = syms[bi * STEPS + s] as usize;
                let edge = ((st << r) | sym) & e_mask;
                st = edge & st_mask;
                w_cpu[row * k + b * BLOCK_LEN + 2 * s] = cb0[edge] * sc;
                w_cpu[row * k + b * BLOCK_LEN + 2 * s + 1] = cb1[edge] * sc;
            }
        }
    }

    let pw = PackedTrellisWeight::from_host_unpacked(stream, m, k, spec, &syms, &init_states, &scales)?;
    let max_nr = 16usize;
    let x_host: Vec<f16> = (0..max_nr * k).map(|_| f16::from_f32(rng.gen_range(-1.0f32..1.0f32))).collect();
    let x_dev = cutile::api::copy_host_vec_to_device(&Arc::new(x_host.clone()))
        .sync_on(stream)
        .map_err(|e| anyhow!("{e:?}"))?
        .reshape(&[max_nr, k])
        .map_err(|e| anyhow!("{e:?}"))?;

    let ctx = ExecutionContext::new(stream.clone());
    // The packed dequantization against the unpacked one, bit for bit, also from row offsets, one of them inside a tile.
    let tw = TrellisWeight::from_host(stream, m, k, spec, syms.clone(), init_states.clone(), scales.clone())?;
    for (r0, rows) in [(0, m), (m / 4, m / 2), (3, 13)] {
        let bits = |packed: bool| -> Result<Vec<u16>> {
            let t: Tensor<f16> = cutile::api::zeros(&[rows * (k / BLOCK_LEN), BLOCK_LEN]).sync_on(stream).map_err(|e| anyhow!("{e:?}"))?;
            if packed {
                unsafe { pw.dequant_rows(&ctx, t.device_pointer().cu_deviceptr(), r0, rows)? };
            } else {
                tw.dequant_rows_to_f16(&ctx, &t, r0, rows)?;
            }
            let v: Vec<f16> = t.to_host_vec().sync_on(stream).map_err(|e| anyhow!("{e:?}"))?;
            Ok(v.iter().map(|x| x.to_bits()).collect())
        };
        let (a, b) = (bits(true)?, bits(false)?);
        let bad = a.iter().zip(&b).filter(|(x, y)| x != y).count();
        ensure!(bad == 0 && a.iter().any(|&x| x != 0), "DEQUANT L={l} R={r} K={k} rows {r0}+{rows}: {bad} of {} differ", a.len());
    }
    let (mut plain1, mut sw1): (Vec<f32>, Vec<f16>) = Default::default();
    for &nr in &[1usize, 4, 8, 9, 16] {
        // Plain mode
        let out_plain: Tensor<f32> = cutile::api::zeros(&[max_nr, m]).sync_on(stream).map_err(|e| anyhow!("{e:?}"))?;
        pw.project(&ctx, &x_dev, nr, Out::Plain(&out_plain), false)?;
        let got: Vec<f32> = out_plain.to_host_vec().sync_on(stream).map_err(|e| anyhow!("{e:?}"))?;
        if nr == 1 {
            plain1 = got[..m].to_vec();
        }
        ensure!(got[..m].iter().zip(&plain1).all(|(a, b)| a.to_bits() == b.to_bits()), "PLAIN L={l} R={r} K={k}: row 0 of {nr} differs from 1 row");
        let (mut max_abs, mut err_ss, mut ref_ss) = (0.0f32, 0.0f64, 0.0f64);
        for q in 0..nr {
            for row in 0..m {
                let mut ref_v = 0.0f32;
                for j in 0..k {
                    ref_v += w_cpu[row * k + j] * x_host[q * k + j].to_f32();
                }
                let g = got[q * m + row];
                let d = g - ref_v;
                max_abs = max_abs.max(d.abs());
                err_ss += (d as f64) * (d as f64);
                ref_ss += (ref_v as f64) * (ref_v as f64);
            }
        }
        let rel_l2 = (err_ss / ref_ss.max(1e-30)).sqrt();
        ensure!(rel_l2 < 1e-3, "PLAIN L={l} R={r} nr={nr} rel_l2={rel_l2:.3e} max_abs={max_abs:.3e}");

        // SwiGlu mode
        let out_sw: Tensor<f16> = cutile::api::zeros(&[max_nr, m / 2]).sync_on(stream).map_err(|e| anyhow!("{e:?}"))?;
        pw.project(&ctx, &x_dev, nr, Out::SwiGlu(&out_sw), false)?;
        let got_sw: Vec<f16> = out_sw.to_host_vec().sync_on(stream).map_err(|e| anyhow!("{e:?}"))?;
        if nr == 1 {
            sw1 = got_sw[..m / 2].to_vec();
        }
        ensure!(got_sw[..m / 2].iter().zip(&sw1).all(|(a, b)| a.to_bits() == b.to_bits()), "SWIGLU L={l} R={r} K={k}: row 0 of {nr} differs from 1 row");
        let (mut max_abs_sw, mut err_sw, mut ref_sw) = (0.0f32, 0.0f64, 0.0f64);
        for q in 0..nr {
            for row in 0..(m / 2) {
                let (mut vg, mut vu) = (0.0f32, 0.0f32);
                for j in 0..k {
                    let xv = x_host[q * k + j].to_f32();
                    vg += w_cpu[row * k + j] * xv;
                    vu += w_cpu[(m / 2 + row) * k + j] * xv;
                }
                let ref_v = (vg / (1.0 + (-vg).exp())) * vu;
                let g = got_sw[q * (m / 2) + row].to_f32();
                let d = g - ref_v;
                max_abs_sw = max_abs_sw.max(d.abs());
                err_sw += (d as f64) * (d as f64);
                ref_sw += (ref_v as f64) * (ref_v as f64);
            }
        }
        let rel_l2_sw = (err_sw / ref_sw.max(1e-30)).sqrt();
        ensure!(rel_l2_sw < 2e-3, "SWIGLU L={l} R={r} nr={nr} rel_l2={rel_l2_sw:.3e} max_abs={max_abs_sw:.3e}");
    }
    println!(
        "  PASS L={l:2} R={r} K={k} ({:.3} bpw packed): dequant bit-exact, Plain & SwiGlu verified for nr=1,4,8,9,16, row bits independent of nr",
        pw.effective_bpw()
    );
    Ok(())
}

/// SM clock (MHz) and board power (W), sampled by a background `nvidia-smi`.
struct Sampler {
    child: std::process::Child,
    samples: Arc<Mutex<Vec<(Instant, f64, f64)>>>,
}

impl Sampler {
    fn start() -> Result<Self> {
        let mut child = std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=clocks.sm,power.draw.instant", "--format=csv,noheader,nounits", "-lms", "20"])
            .stdout(std::process::Stdio::piped())
            .spawn()
            .context("nvidia-smi")?;
        let out = child.stdout.take().context("nvidia-smi stdout")?;
        let samples: Arc<Mutex<Vec<_>>> = Default::default();
        let sink = samples.clone();
        std::thread::spawn(move || {
            for line in std::io::BufReader::new(out).lines().map_while(Result::ok) {
                let mut f = line.split(',').map(|v| v.trim().parse::<f64>().unwrap_or(f64::NAN));
                if let (Some(c), Some(p)) = (f.next(), f.next()) {
                    sink.lock().unwrap().push((Instant::now(), c, p));
                }
            }
        });
        Ok(Self { child, samples })
    }

    fn mean(&self, t0: Instant, t1: Instant) -> (f64, f64) {
        let s = self.samples.lock().unwrap();
        let hit: Vec<_> = s.iter().rev().take_while(|v| v.0 >= t0).filter(|v| v.0 <= t1).collect();
        let n = hit.len() as f64;
        (hit.iter().map(|v| v.1).sum::<f64>() / n, hit.iter().map(|v| v.2).sum::<f64>() / n)
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct BenchOpts {
    rounds: usize,
    /// Launches per timing, at least.
    iters: usize,
    /// `L.R` formats to run; empty = all.
    only: Vec<(usize, usize)>,
    nrs: Vec<usize>,
    /// Extra kernels `glm_t3_l{L}_r{R}_<mode>_w{W}_n{N}_b{NB}[_r{RM}]<suffix>@<warps>`, timed next to the engine's choice.
    extra: Vec<String>,
    sampler: Option<Sampler>,
}

fn field(name: &str, tag: char) -> Option<usize> {
    name.split('_').find_map(|p| p.strip_prefix(tag).and_then(|v| v.parse().ok()))
}

/// Random weights of one projection in every format. Launch `i` takes copy `i % copies`, over 400 MB in all: the engine
/// reads each matrix once per step, from DRAM, while the 96 MB L2 would hold most single matrices.
struct Shape {
    label: &'static str,
    m: usize,
    k: usize,
    swiglu: bool,
    nvfp4: Vec<Tensor<u32>>,
    trellis: Vec<Vec<PackedTrellisWeight>>,
}

const NV_G2: f32 = 0.005;

impl Shape {
    fn new(stream: &Arc<Stream>, label: &'static str, m: usize, k: usize, swiglu: bool, o: &BenchOpts) -> Result<Self> {
        let mut rng = StdRng::seed_from_u64(7);
        let upload = |host: Vec<u32>| -> Result<Vec<Tensor<u32>>> {
            let copies = 400_000_000usize.div_ceil(host.len() * 4) + 1;
            let host = Arc::new(host);
            (0..copies).map(|_| cutile::api::copy_host_vec_to_device(&host).sync_on(stream).map_err(|e| anyhow!("{e:?}"))).collect()
        };
        let nv = m * (k / 2 + k / 16) / 4;
        let nvfp4 = upload((0..nv).map(|i| if i < m * k / 8 { rng.r#gen() } else { 0x3a3c_3b39 }).collect())?;
        let mut trellis = Vec::new();
        for &(l, r) in &[(16usize, 7usize), (12, 6), (16, 6), (14, 5)] {
            if !o.only.is_empty() && !o.only.contains(&(l, r)) {
                continue;
            }
            let spec = TrellisSpec::new(l, r)?;
            let w_words = grout::glimmer::trellis::packed_words_per_block(spec)?;
            let nb = m * (k / BLOCK_LEN);
            let syms: Vec<u8> = (0..nb * STEPS).map(|_| rng.gen_range(0..(1u8 << r))).collect();
            let init = vec![1i32; nb];
            let scales = vec![f16::from_f32(0.02); nb];
            let host = PackedTrellisWeight::pack_host(m, k, spec, &syms, &init, &scales)?;
            let set = upload(host)?;
            trellis.push(set.into_iter().map(|d| PackedTrellisWeight { n: m, k, spec, w_words, smax: 1.0, data: Arc::new(d) }).collect());
        }
        Ok(Self { label, m, k, swiglu, nvfp4, trellis })
    }

    fn nvfp4_bytes(&self) -> usize {
        self.m * (self.k / 2 + self.k / 16)
    }

    fn run_nvfp4(&self, ctx: &ExecutionContext, i: usize, x: &Tensor<f16>, nr: usize, out: u64) -> Result<()> {
        let (m, k) = (self.m, self.k);
        let kind = if self.swiglu { Kind::SwiGlu } else { Kind::Plain };
        let g = simt_gemv::geometry(kind, k, nr);
        let w = self.nvfp4[i % self.nvfp4.len()].device_pointer().cu_deviceptr();
        let (s, x) = (w + (m * k / 2) as u64, x.device_pointer().cu_deviceptr());
        // SAFETY: the tensors outlive the launches.
        unsafe { simt_gemv::launch_raw(ctx, &g.name(kind), out, x, w, s, NV_G2, m, k, nr, (0.0, 0.0), g.ctas(m), g.warps, false) }
    }
}

/// `(name, weight bytes per launch, rows, graph)`.
type Case = (String, usize, usize, PlainGraph);

/// Projections per graph.
const NODES: usize = 24;

/// Times every case once per round, in forward then backward order.
fn run_cases(stream: &Arc<Stream>, label: &str, per: usize, o: &BenchOpts, cases: &[Case]) -> Result<()> {
    let reps = o.iters.div_ceil(NODES);
    let mut res = vec![Vec::new(); cases.len()];
    for round in 0..o.rounds {
        for j in 0..cases.len() {
            let i = if round % 2 == 0 { j } else { cases.len() - 1 - j };
            let g = &cases[i].3;
            // SAFETY: every buffer of the graphs is alive.
            unsafe { g.launch(stream)? };
            stream.synchronize().map_err(|e| anyhow!("{e:?}"))?;
            let t0 = Instant::now();
            for _ in 0..reps {
                unsafe { g.launch(stream)? };
            }
            stream.synchronize().map_err(|e| anyhow!("{e:?}"))?;
            let t1 = Instant::now();
            let (mhz, w) = o.sampler.as_ref().map_or((f64::NAN, f64::NAN), |s| s.mean(t0, t1));
            res[i].push(((t1 - t0).as_secs_f64() * 1e6 / (reps * NODES / per) as f64, mhz, w));
        }
    }
    println!("\n=== {label} === us per launch: median [min..max] of {} rounds, GB/s of the median, SM clock range, mean power", o.rounds);
    for (c, r) in cases.iter().zip(&res) {
        let sorted = |f: fn(&(f64, f64, f64)) -> f64| {
            let mut v: Vec<f64> = r.iter().map(f).filter(|v| v.is_finite()).collect();
            v.sort_by(f64::total_cmp);
            v
        };
        let (t, f, p) = (sorted(|v| v.0), sorted(|v| v.1), sorted(|v| v.2));
        println!(
            "{label} nr={:<2} {:<34} {:7.1} [{:6.1}..{:6.1}] {:5.0} GB/s {:5.0}-{:4.0} MHz {:4.0} W",
            c.2, c.0, t[t.len() / 2], t[0], t[t.len() - 1], c.1 as f64 / (t[t.len() / 2] * 1e3),
            f.first().unwrap_or(&f64::NAN), f.last().unwrap_or(&f64::NAN), p.iter().sum::<f64>() / p.len() as f64,
        );
    }
    Ok(())
}

/// Each projection alone, then the engine's alternation of gate|up and down, in CUDA graphs as in the engine.
fn bench(stream: &Arc<Stream>, o: &BenchOpts) -> Result<()> {
    let e = |e| anyhow!("{e:?}");
    let shapes = [
        Shape::new(stream, "gate_up", 2 * INTER, HIDDEN, true, o)?,
        Shape::new(stream, "down", HIDDEN, INTER, false, o)?,
    ];
    let mut rng = StdRng::seed_from_u64(8);
    let mut act = |k: usize| -> Result<Tensor<f16>> {
        let x: Vec<f16> = (0..16 * k).map(|_| f16::from_f32(rng.gen_range(-1.0f32..1.0))).collect();
        let t = cutile::api::copy_host_vec_to_device(&Arc::new(x)).sync_on(stream).map_err(e)?;
        t.reshape(&[16, k]).map_err(|e| anyhow!("{e:?}"))
    };
    let (xh, xi) = (act(HIDDEN)?, act(INTER)?);
    let out16: Tensor<f16> = cutile::api::zeros(&[16, INTER]).sync_on(stream).map_err(e)?;
    let out32: Tensor<f32> = cutile::api::zeros(&[16, HIDDEN]).sync_on(stream).map_err(e)?;
    let (p16, p32) = (out16.device_pointer().cu_deviceptr(), out32.device_pointer().cu_deviceptr());

    for sh in &shapes {
        let (x, outp) = if sh.swiglu { (&xh, p16) } else { (&xi, p32) };
        let out = if sh.swiglu { Out::SwiGlu(&out16) } else { Out::Plain(&out32) };
        let mut cases: Vec<Case> = Vec::new();
        for &nr in &o.nrs {
            let g = PlainGraph::capture(stream, |c| (0..NODES).try_for_each(|i| sh.run_nvfp4(c, i, x, nr, outp)))?;
            cases.push(("NVFP4".into(), sh.nvfp4_bytes(), nr, g));
            for set in &sh.trellis {
                let pw = &set[0];
                pw.preload(sh.swiglu)?;
                let g = PlainGraph::capture(stream, |c| (0..NODES).try_for_each(|i| set[i % set.len()].project(c, x, nr, out, false)))?;
                cases.push((format!("L={} R={}", pw.spec.l, pw.spec.r), pw.byte_len(), nr, g));
                for ex in &o.extra {
                    let (name, warps) = ex.split_once('@').context("extra kernel without @warps")?;
                    let warps: usize = warps.parse()?;
                    let Some(rest) = name.strip_prefix(&format!("glm_t3_l{}_r{}_", pw.spec.l, pw.spec.r)) else { continue };
                    let (w, nt, rm) = (field(rest, 'w').context("w")?, field(rest, 'n').context("n")?, field(rest, 'r').unwrap_or(1));
                    if rest.starts_with("swiglu") != sh.swiglu || nr > nt * 8 || (nr <= 8 && nt == 2) {
                        continue;
                    }
                    let ctas = sh.m.div_ceil(16 * rm * warps / w);
                    simt_gemv::function(name)?;
                    let g = PlainGraph::capture(stream, |c| {
                        (0..NODES).try_for_each(|i| unsafe {
                            let w = set[i % set.len()].data.device_pointer().cu_deviceptr();
                            simt_gemv::launch_trellis_raw(c, name, outp, x.device_pointer().cu_deviceptr(), w, sh.m, sh.k, nr, ctas, warps, false)
                        })
                    })?;
                    cases.push((format!("  {rest}@{warps}"), pw.byte_len(), nr, g));
                }
            }
        }
        run_cases(stream, sh.label, 1, o, &cases)?;
    }

    let mut cases: Vec<Case> = Vec::new();
    let [gu, dn] = &shapes;
    for &nr in &o.nrs {
        let g = PlainGraph::capture(stream, |c| {
            (0..NODES / 2).try_for_each(|i| {
                gu.run_nvfp4(c, i, &xh, nr, p16)?;
                dn.run_nvfp4(c, i, &out16, nr, p32)
            })
        })?;
        cases.push(("NVFP4".into(), gu.nvfp4_bytes() + dn.nvfp4_bytes(), nr, g));
        for (a, b) in gu.trellis.iter().zip(&dn.trellis) {
            let g = PlainGraph::capture(stream, |c| {
                (0..NODES / 2).try_for_each(|i| {
                    a[i % a.len()].project(c, &xh, nr, Out::SwiGlu(&out16), false)?;
                    b[i % b.len()].project(c, &out16, nr, Out::Plain(&out32), false)
                })
            })?;
            cases.push((format!("L={} R={}", a[0].spec.l, a[0].spec.r), a[0].byte_len() + b[0].byte_len(), nr, g));
        }
    }
    run_cases(stream, "mlp", 2, o, &cases)
}

/// Prints a hash of the output bits of [`PackedTrellisWeight::project`] for the engine's matrix shapes with random symbols,
/// states, scales and activations (equal for two builds with bit-equal kernels: `GROUT_SIMT_PTX` swaps the kernels), and
/// checks every `--extra` kernel against it.
fn bits(stream: &Arc<Stream>, o: &BenchOpts) -> Result<()> {
    let e = |e| anyhow!("{e:?}");
    let ctx = ExecutionContext::new(stream.clone());
    for &(l, r) in &[(14usize, 5usize), (16, 6), (16, 7)] {
        if !o.only.is_empty() && !o.only.contains(&(l, r)) {
            continue;
        }
        let spec = TrellisSpec::new(l, r)?;
        for (label, m, k, swiglu) in [("gate_up", 2 * INTER, HIDDEN, true), ("down", HIDDEN, INTER, false)] {
            let mut rng = StdRng::seed_from_u64((l * 100 + r) as u64);
            let nb = m * (k / BLOCK_LEN);
            let syms: Vec<u8> = (0..nb * STEPS).map(|_| rng.gen_range(0..(1u8 << r))).collect();
            let init: Vec<i32> = (0..nb).map(|_| rng.gen_range(0..(1i32 << (l - r)))).collect();
            let scales: Vec<f16> = (0..nb).map(|_| f16::from_f32(rng.gen_range(0.001f32..0.05))).collect();
            let pw = PackedTrellisWeight::from_host_unpacked(stream, m, k, spec, &syms, &init, &scales)?;
            let xh: Vec<f16> = (0..16 * k).map(|_| f16::from_f32(rng.gen_range(-1.0f32..1.0).powi(3))).collect();
            let x = cutile::api::copy_host_vec_to_device(&Arc::new(xh)).sync_on(stream).map_err(e)?;
            let x: Tensor<f16> = x.reshape(&[16, k]).map_err(|e| anyhow!("{e:?}"))?;
            let cols = if swiglu { m / 2 } else { m };
            let mut row0 = None;
            for nr in [1usize, 4, 8, 9, 16] {
                let run = |f: &dyn Fn(Out, u64) -> Result<()>| -> Result<Vec<u32>> {
                    if swiglu {
                        let t: Tensor<f16> = cutile::api::zeros(&[16, cols]).sync_on(stream).map_err(e)?;
                        f(Out::SwiGlu(&t), t.device_pointer().cu_deviceptr())?;
                        let v: Vec<f16> = t.to_host_vec().sync_on(stream).map_err(e)?;
                        Ok(v.iter().map(|v| v.to_bits() as u32).collect())
                    } else {
                        let t: Tensor<f32> = cutile::api::zeros(&[16, cols]).sync_on(stream).map_err(e)?;
                        f(Out::Plain(&t), t.device_pointer().cu_deviceptr())?;
                        let v: Vec<f32> = t.to_host_vec().sync_on(stream).map_err(e)?;
                        Ok(v.iter().map(|v| v.to_bits()).collect())
                    }
                };
                let a = run(&|out, _| pw.project(&ctx, &x, nr, out, false))?;
                let hash = a.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &v| (h ^ v as u64).wrapping_mul(0x100_0000_01b3));
                let nonzero = a.iter().filter(|v| **v != 0).count();
                ensure!(nonzero > nr * cols / 2 && a[nr * cols..].iter().all(|v| *v == 0), "L={l} R={r} {label} nr={nr}: {nonzero} values");
                let first = row0.get_or_insert_with(|| a[..cols].to_vec());
                ensure!(a[..cols] == first[..], "L={l} R={r} {label}: row 0 of {nr} differs from 1 row");
                println!("bits L={l} R={r} {label} nr={nr:<2} {hash:016x} ({nonzero} nonzero)");
                for ex in &o.extra {
                    let (name, warps) = ex.split_once('@').context("extra kernel without @warps")?;
                    let Some(rest) = name.strip_prefix(&format!("glm_t3_l{l}_r{r}_")) else { continue };
                    let (w, nt, rm) = (field(rest, 'w').context("w")?, field(rest, 'n').context("n")?, field(rest, 'r').unwrap_or(1));
                    if rest.starts_with("swiglu") != swiglu || nr > nt * 8 {
                        continue;
                    }
                    let warps: usize = warps.parse()?;
                    let (wp, xp) = (pw.data.device_pointer().cu_deviceptr(), x.device_pointer().cu_deviceptr());
                    let b = run(&|_, p| unsafe {
                        simt_gemv::launch_trellis_raw(&ctx, name, p, xp, wp, m, k, nr, m.div_ceil(16 * rm * warps / w), warps, false)
                    })?;
                    let bad = a.iter().zip(&b).filter(|(a, b)| a != b).count();
                    println!("  {} {rest}@{warps}: {bad} differ", if bad == 0 { "same" } else { "DIFF" });
                }
            }
        }
    }
    Ok(())
}

/// `[--no-verify] [--no-bench] [--bits] [--rounds N] [--iters N] [--only L.R,..] [--nr 1,16] [--extra kernel@warps,..]`
fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |f: &str| args.iter().any(|a| a == f);
    let val = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).map(String::as_str);
    let list = |f: &str| val(f).unwrap_or("").split(',').filter(|s| !s.is_empty()).map(str::to_string).collect::<Vec<_>>();
    let mut o = BenchOpts {
        rounds: val("--rounds").map_or(Ok(6), str::parse)?,
        iters: val("--iters").map_or(Ok(1000), str::parse)?,
        only: Vec::new(),
        nrs: list("--nr").iter().map(|s| s.parse()).collect::<Result<_, _>>()?,
        extra: list("--extra"),
        sampler: None,
    };
    for s in list("--only") {
        let (l, r) = s.split_once('.').context("--only L.R")?;
        o.only.push((l.parse()?, r.parse()?));
    }
    if o.nrs.is_empty() {
        o.nrs = vec![1, 4, 8, 16];
    }
    let ctx = CudaContext::new(0).context("CudaContext::new(0)")?;
    // Not the default stream: it cannot be captured.
    let stream = ctx.new_stream().map_err(|e| anyhow!("{e:?}"))?;

    if !flag("--no-verify") {
        println!("=== Verifying packed 3inst oxide-kernels MMA GEMV (Plain + SwiGlu) ===");
        for &(l, r) in &[(14, 5), (12, 6), (16, 6), (16, 7)] {
            // K = 512, gate|up's, and down's: the last has kernels of its own.
            for k in [512, HIDDEN, INTER] {
                verify_one(&stream, l, r, k)?;
            }
        }
    }
    if flag("--bits") {
        bits(&stream, &o)?;
    }
    if !flag("--no-bench") {
        o.sampler = Sampler::start().inspect_err(|e| eprintln!("no clock log: {e:#}")).ok();
        bench(&stream, &o)?;
    }
    Ok(())
}
