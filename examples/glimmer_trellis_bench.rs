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
use grout::glimmer::fp8;
use grout::glimmer::simt_gemv::{self, Kind, Out};
use grout::glimmer::trellis::{
    BLOCK_LEN, CodebookKind, FusedGeom, PackedTrellisWeight, STEPS, TrellisSpec, TrellisWeight, build_codebook,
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

/// What follows the unpacking of a slice.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Then {
    Nothing,
    /// The FP8 GEMM for this many rows.
    Gemm(usize),
}

/// FP8 prefill's unpacking (`dequant_rows_fp8`) by slice size: all weights of `copies` MLPs, over 400 MB packed, slice after
/// slice through one staging buffer, each slice alone or followed by the GEMM. Times are scaled to the model's 52 layers.
/// Compare kernels (`GROUT_SIMT_PTX`) in separate processes: `evict_last` lines stay in L2 and help or hurt the next case.
fn bench_unpack(stream: &Arc<Stream>, o: &BenchOpts, mbs: &[usize], thens: &[Then], shapes: &[String]) -> Result<()> {
    fn e<E: std::fmt::Debug>(e: E) -> anyhow::Error {
        anyhow!("{e:?}")
    }
    let mut rng = StdRng::seed_from_u64(9);
    let (l, r) = *o.only.first().unwrap_or(&(16, 6));
    let spec = TrellisSpec::new(l, r)?;
    let copies = 400_000_000usize.div_ceil(3 * HIDDEN * INTER * r / 16);
    let mut random = |n: usize, k: usize| -> Result<PackedTrellisWeight> {
        let nb = n * k / BLOCK_LEN;
        let syms: Vec<u8> = (0..nb * STEPS).map(|_| rng.gen_range(0..(1u8 << r))).collect();
        let init: Vec<i32> = (0..nb).map(|_| rng.gen_range(0..(1i32 << (l - r)))).collect();
        let scales: Vec<f16> = (0..nb).map(|_| f16::from_f32(rng.gen_range(0.004f32..0.04))).collect();
        PackedTrellisWeight::from_host_unpacked(stream, n, k, spec, &syms, &init, &scales)
    };
    let mlps: Vec<[PackedTrellisWeight; 2]> =
        (0..copies).map(|_| Ok([random(2 * INTER, HIDDEN)?, random(HIDDEN, INTER)?])).collect::<Result<_>>()?;
    let cap = thens.iter().map(|t| if let Then::Gemm(t) = t { t.next_multiple_of(128) } else { 128 }).max().unwrap_or(128);
    // Views of raw memory: the types of the GEMM's arguments.
    let raw = |bytes: usize| -> Result<Tensor<u32>> { cutile::api::zeros(&[bytes / 4]).sync_on(stream).map_err(e) };
    fn view<T: cutile::DType>(b: &Tensor<u32>, off: usize, shape: &[usize], stride: &[usize]) -> Tensor<T> {
        let v = |x: &[usize]| x.iter().map(|&d| d as i32).collect();
        unsafe { Tensor::borrow_raw_parts(b.device_pointer().cu_deviceptr() + off as u64, b.context().clone(), v(shape), v(stride)) }
    }
    let stage = raw(mbs.iter().max().context("no slice size")? * 1_000_000 + 8_000_000)?;
    let (codes, gs, out) = (raw(cap * INTER)?, raw(cap * 4)?, raw(cap * 2 * INTER * 4)?);
    let stp = stage.device_pointer().cu_deviceptr();
    let xs: Vec<f16> = (0..cap * INTER).map(|_| f16::from_f32(rng.gen_range(-1.0f32..1.0))).collect();
    let xs = cutile::api::copy_host_vec_to_device(&Arc::new(xs)).sync_on(stream).map_err(e)?;
    let x = |k: usize| unsafe {
        Tensor::<f16>::borrow_raw_parts(xs.device_pointer().cu_deviceptr(), xs.context().clone(), vec![cap as i32, k as i32], vec![k as i32, 1])
    };

    for shape in shapes {
        let pick: &[usize] = match shape.as_str() {
            "gate_up" => &[0],
            "down" => &[1],
            _ => &[0, 1],
        };
        for &then in thens {
            // `(name, launches, graph)`.
            let mut cases: Vec<(String, usize, PlainGraph)> = Vec::new();
            for &mb in mbs {
                // Counted twice: the eager pass and the capture.
                let mut launches = 0;
                let mut record = |c: &ExecutionContext| -> Result<()> {
                    for w in mlps.iter().flat_map(|m| pick.iter().map(|&i| &m[i])) {
                        let q = fp8::Codes { codes: view(&codes, 0, &[cap, w.k], &[w.k, 1]), gs: view(&gs, 0, &[cap], &[1]), cap, k: w.k };
                        let step = (mb * 1_000_000 / w.k).next_multiple_of(128).min(w.n);
                        for r0 in (0..w.n).step_by(step) {
                            let n = step.min(w.n - r0);
                            launches += 1;
                            // SAFETY: every buffer outlives the graphs.
                            unsafe { w.dequant_rows_fp8(c, stp, r0, n)? };
                            match then {
                                Then::Nothing => {}
                                Then::Gemm(t) => {
                                    let o = view::<f32>(&out, r0 * 4, &[cap, n], &[w.n, 1]);
                                    fp8::gemm(c, &o, &q, &view(&stage, 0, &[n, w.k], &[w.k, 1]), w.fp8_alpha(), t, fp8::tile(t, n, w.k))?;
                                }
                            }
                        }
                    }
                    Ok(())
                };
                // Once eagerly: nothing may compile or load inside a capture.
                let ctx = ExecutionContext::new(stream.clone());
                if let Then::Gemm(t) = then {
                    for k in [HIDDEN, INTER] {
                        let q = fp8::Codes { codes: view(&codes, 0, &[cap, k], &[k, 1]), gs: view(&gs, 0, &[cap], &[1]), cap, k };
                        fp8::quantize(&ctx, &q, &x(k), t)?;
                    }
                }
                record(&ctx)?;
                stream.synchronize().map_err(e)?;
                drop(ctx);
                let g = PlainGraph::capture(stream, &mut record)?;
                cases.push((format!("{mb:3} MB"), launches / 2, g));
            }
            let reps = o.iters.max(1);
            let mut res = vec![Vec::new(); cases.len()];
            for round in 0..o.rounds {
                for j in 0..cases.len() {
                    let i = if round % 2 == 0 { j } else { cases.len() - 1 - j };
                    // SAFETY: every buffer of the graphs is alive.
                    unsafe { cases[i].2.launch(stream)? };
                    stream.synchronize().map_err(e)?;
                    let t0 = Instant::now();
                    for _ in 0..reps {
                        unsafe { cases[i].2.launch(stream)? };
                    }
                    stream.synchronize().map_err(e)?;
                    res[i].push(t0.elapsed().as_secs_f64() * 1e3 * 52.0 / (reps * copies) as f64);
                }
            }
            println!("\n=== L={l} R={r} {shape}, unpack then {then:?} === ms per 52 layers: median [min..max] of {} rounds", o.rounds);
            for ((name, launches, _), t) in cases.iter().zip(&mut res) {
                t.sort_by(f64::total_cmp);
                println!("{shape:<7} {:<12} {name} {:7.2} [{:6.2}..{:6.2}]  {} slices/layer", format!("{then:?}"), t[t.len() / 2], t[0], t[t.len() - 1], launches / copies);
            }
        }
    }
    Ok(())
}

/// `--fused 48,128 [--geoms n2_m8_w8_s2_b2,..] [--shape gate_up,down,mlp]`: the fused FP8 kernels against the staged path
/// (unpack + GEMM, sliced and tiled by [`fp8::plan`] as in the engine) on the model's shapes, random weights of `copies` MLPs
/// over 400 MB. ms per 52 layers, activation quantization not included. Also counts the values that differ from staged.
fn bench_fused(stream: &Arc<Stream>, o: &BenchOpts, ts: &[usize], geoms: &[FusedGeom], shapes: &[String]) -> Result<()> {
    fn e<E: std::fmt::Debug>(e: E) -> anyhow::Error {
        anyhow!("{e:?}")
    }
    let mut rng = StdRng::seed_from_u64(9);
    let (l, r) = *o.only.first().unwrap_or(&(16, 6));
    let spec = TrellisSpec::new(l, r)?;
    let copies = 400_000_000usize.div_ceil(3 * HIDDEN * INTER * r / 16);
    let mut random = |n: usize, k: usize| -> Result<PackedTrellisWeight> {
        let nb = n * k / BLOCK_LEN;
        let syms: Vec<u8> = (0..nb * STEPS).map(|_| rng.gen_range(0..(1u8 << r))).collect();
        let init: Vec<i32> = (0..nb).map(|_| rng.gen_range(0..(1i32 << (l - r)))).collect();
        let scales: Vec<f16> = (0..nb).map(|_| f16::from_f32(rng.gen_range(0.004f32..0.04))).collect();
        PackedTrellisWeight::from_host_unpacked(stream, n, k, spec, &syms, &init, &scales)
    };
    let mlps: Vec<[PackedTrellisWeight; 2]> =
        (0..copies).map(|_| Ok([random(2 * INTER, HIDDEN)?, random(HIDDEN, INTER)?])).collect::<Result<_>>()?;
    let cap = ts.iter().max().context("no --fused rows")?.next_multiple_of(128);
    let raw = |bytes: usize| -> Result<Tensor<u32>> { cutile::api::zeros(&[bytes / 4]).sync_on(stream).map_err(e) };
    fn view<T: cutile::DType>(b: &Tensor<u32>, off: usize, shape: &[usize], stride: &[usize]) -> Tensor<T> {
        let v = |x: &[usize]| x.iter().map(|&d| d as i32).collect();
        unsafe { Tensor::borrow_raw_parts(b.device_pointer().cu_deviceptr() + off as u64, b.context().clone(), v(shape), v(stride)) }
    }
    let stage_bytes = 2 * grout::glimmer::engine::STAGE_ELEMS;
    let stage = raw(stage_bytes)?;
    let (codes, gs, out, out2) = (raw(cap * INTER)?, raw(cap * 4)?, raw(cap * 2 * INTER * 4)?, raw(cap * 2 * INTER * 4)?);
    let xs: Vec<f16> = (0..cap * INTER).map(|_| f16::from_f32(rng.gen_range(-1.0f32..1.0))).collect();
    let xs = cutile::api::copy_host_vec_to_device(&Arc::new(xs)).sync_on(stream).map_err(e)?;
    let x = |k: usize| unsafe {
        Tensor::<f16>::borrow_raw_parts(xs.device_pointer().cu_deviceptr(), xs.context().clone(), vec![cap as i32, k as i32], vec![k as i32, 1])
    };
    for g in geoms {
        mlps[0][0].preload_fused(*g)?;
    }
    for shape in shapes {
        let pick: &[usize] = match shape.as_str() {
            "gate_up" => &[0],
            "down" => &[1],
            _ => &[0, 1],
        };
        for &t in ts {
            // `None`: staged.
            let arms: Vec<Option<FusedGeom>> = std::iter::once(None).chain(geoms.iter().copied().map(Some)).collect();
            let record = |c: &ExecutionContext, arm: Option<FusedGeom>, dst: &Tensor<u32>, only: Option<usize>| -> Result<()> {
                for (ci, m) in mlps.iter().enumerate() {
                    if only.is_some_and(|o| o != ci) {
                        continue;
                    }
                    for w in pick.iter().map(|&i| &m[i]) {
                        let q = fp8::Codes { codes: view(&codes, 0, &[cap, w.k], &[w.k, 1]), gs: view(&gs, 0, &[cap], &[1]), cap, k: w.k };
                        match arm {
                            None => {
                                let (step, tl) = fp8::plan(t, w.n, w.k, stage_bytes);
                                for r0 in (0..w.n).step_by(step) {
                                    let n = step.min(w.n - r0);
                                    unsafe { w.dequant_rows_fp8(c, stage.device_pointer().cu_deviceptr(), r0, n)? };
                                    let o = view::<f32>(dst, r0 * 4, &[cap, n], &[w.n, 1]);
                                    fp8::gemm(c, &o, &q, &view(&stage, 0, &[n, w.k], &[w.k, 1]), w.fp8_alpha(), t, tl)?;
                                }
                            }
                            Some(g) => unsafe {
                                w.fused_fp8(c, dst.device_pointer().cu_deviceptr(), w.n, codes.device_pointer().cu_deviceptr(), gs.device_pointer().cu_deviceptr(), t, g)?
                            },
                        }
                    }
                }
                Ok(())
            };
            let ctx = ExecutionContext::new(stream.clone());
            for k in [HIDDEN, INTER] {
                if pick.iter().any(|&i| mlps[0][i].k == k) {
                    let q = fp8::Codes { codes: view(&codes, 0, &[cap, k], &[k, 1]), gs: view(&gs, 0, &[cap], &[1]), cap, k };
                    // Both matrices of a pick use the same quantized buffer: quantize the last one's K.
                    fp8::quantize(&ctx, &q, &x(k), t)?;
                }
            }
            // Bits: staged vs each fused geometry, copy 0, last matrix of the pick.
            let w = &mlps[0][*pick.last().unwrap()];
            let mut diffs = Vec::new();
            record(&ctx, None, &out, Some(0))?;
            stream.synchronize().map_err(e)?;
            let a: Vec<f32> = view::<f32>(&out, 0, &[t * w.n], &[1]).to_host_vec().sync_on(stream).map_err(e)?;
            for arm in &arms[1..] {
                record(&ctx, *arm, &out2, Some(0))?;
                stream.synchronize().map_err(e)?;
                let b: Vec<f32> = view::<f32>(&out2, 0, &[t * w.n], &[1]).to_host_vec().sync_on(stream).map_err(e)?;
                diffs.push(a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count());
            }
            for arm in &arms {
                record(&ctx, *arm, &out, None)?;
            }
            stream.synchronize().map_err(e)?;
            drop(ctx);
            let graphs: Vec<PlainGraph> = arms.iter().map(|&arm| PlainGraph::capture(stream, |c| record(c, arm, &out, None))).collect::<Result<_>>()?;
            let reps = o.iters.max(1);
            let mut res = vec![Vec::new(); arms.len()];
            for round in 0..o.rounds {
                for j in 0..arms.len() {
                    let i = if round % 2 == 0 { j } else { arms.len() - 1 - j };
                    unsafe { graphs[i].launch(stream)? };
                    stream.synchronize().map_err(e)?;
                    let t0 = Instant::now();
                    for _ in 0..reps {
                        unsafe { graphs[i].launch(stream)? };
                    }
                    stream.synchronize().map_err(e)?;
                    res[i].push(t0.elapsed().as_secs_f64() * 1e3 * 52.0 / (reps * copies) as f64);
                }
            }
            println!("\n=== L={l} R={r} {shape} t={t} === ms per 52 layers: median [min..max] of {} rounds", o.rounds);
            for (i, (arm, v)) in arms.iter().zip(&mut res).enumerate() {
                v.sort_by(f64::total_cmp);
                let name = arm.map_or("staged".to_string(), |g| format!("fused n{}_m{}_w{}_s{}_b{}", g.rn, g.mt, g.warps, g.stages, g.nb));
                let d = if i == 0 { String::new() } else { format!("  {} of {} differ from staged", diffs[i - 1], a.len()) };
                println!("{shape:<7} t={t:<4} {name:<28} {:7.2} [{:6.2}..{:6.2}]{d}", v[v.len() / 2], v[0], v[v.len() - 1]);
            }
        }
    }
    Ok(())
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

/// `--unpack 24,48 [--then nothing,48,512] [--shape gate_up,down,mlp]`: [`bench_unpack`] instead.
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
    let fused: Vec<usize> = list("--fused").iter().map(|s| s.parse()).collect::<Result<_, _>>()?;
    if !fused.is_empty() {
        let geoms = if list("--geoms").is_empty() {
            grout::glimmer::trellis::FUSED.iter().map(|x| x.1).collect()
        } else {
            list("--geoms").iter().map(|s| FusedGeom::parse(s)).collect::<Result<Vec<_>>>()?
        };
        let sh = list("--shape");
        return bench_fused(&stream, &o, &fused, &geoms, &if sh.is_empty() { vec!["gate_up".into(), "down".into()] } else { sh });
    }
    let mbs = list("--unpack").iter().map(|s| s.parse()).collect::<Result<Vec<usize>, _>>()?;
    if !mbs.is_empty() {
        let thens = list("--then").iter().map(|s| Ok(match s.as_str() { "nothing" => Then::Nothing, t => Then::Gemm(t.parse()?) })).collect::<Result<Vec<_>>>()?;
        let or = |v: Vec<String>, d: &str| if v.is_empty() { vec![d.to_string()] } else { v };
        return bench_unpack(&stream, &o, &mbs, &thens, &or(list("--shape"), "mlp"));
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
