//! Qwen4 MoE block (workstream C) against a host f64 reference on synthetic
//! NVFP4 experts (gate G1), plus an ignored real-layer check (G2).
//!
//! The router and shared-expert projections are `dense`'s (workstream E); here
//! a test-local `DenseOps` computes them on the host in f64 from the same f16 /
//! Q8_0 weights (rounding the result to f32, as a device GEMV would), so the
//! reference sees exactly the logits the routing kernel sees.
//!
//! Run (built outside the GPU lock):
//!   build-run cargo test --release --no-run --test qwen4_moe
//!   gpu-run -m "qwen4 moe tests" -M 6 -- target/release/deps/qwen4_moe-* --test-threads 1
//! Timings: add `--ignored moe_timings --nocapture`.

use anyhow::{Result, anyhow, ensure};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::bytemuck::AnyBitPattern;
use cutile::cuda_core::{Context, Stream, memcpy_dtoh_async, memcpy_htod_async};
use cutile::tensor::{Reshape, Tensor};
use grout::inkling::weights::quantize_q8_0;
use grout::qwen4::config::{HIDDEN, MOE_INTER, NUM_EXPERTS, ROUTER_ROWS, ROUTER_SHARED, SHARED_INTER, TOP_K};
use grout::qwen4::moe::{self, DenseOps, MoePath, MoeScratch};
use grout::qwen4::weights::{MoeWeights, Nvfp4Experts};
use grout::qwen4::{D, Q8Weight, dptr};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

fn gpu() -> Option<Arc<Stream>> {
    match Context::device_count() {
        Ok(n) if n > 0 => Some(Context::new(0).ok()?.new_stream().ok()?),
        _ => {
            eprintln!("skipping: no CUDA device");
            None
        }
    }
}

/// xorshift64* stream.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in [-a, a).
    fn uni(&mut self, a: f32) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * a
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        let mut v = vec![0u8; n];
        for c in v.chunks_mut(8) {
            let r = self.next().to_le_bytes();
            c.copy_from_slice(&r[..c.len()]);
        }
        v
    }
}

fn e2m1(code: u8) -> f32 {
    let v = E2M1[(code & 7) as usize];
    if code & 8 != 0 { -v } else { v }
}

fn e4m3(b: u8) -> f32 {
    let (s, e, m) = (b >> 7, ((b >> 3) & 0xF) as i32, (b & 7) as f32);
    let v = if e == 0 { m / 8.0 * 2f32.powi(-6) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) };
    if s == 1 { -v } else { v }
}

fn upload<T: cutile::DType + Send + Sync + Clone + 'static>(s: &Arc<Stream>, v: Vec<T>, shape: &[usize]) -> Result<D<T>> {
    let t = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?;
    Ok(Arc::new(t.reshape(shape).map_err(|e| anyhow!("{e:?}"))?))
}

fn upload_u8_as<T: cutile::DType + AnyBitPattern>(s: &Arc<Stream>, v: Vec<u8>, shape: &[usize]) -> Result<D<T>> {
    let n = v.len();
    upload(s, v, &[n])?.reinterpret::<T>(shape).map_err(|e| anyhow!("{e:?}"))
}

fn download<T: Copy + Default>(s: &Arc<Stream>, t: &Tensor<T>, n: usize) -> Result<Vec<T>>
where
    T: cutile::DType,
{
    let mut v = vec![T::default(); n];
    unsafe { memcpy_dtoh_async(v.as_mut_ptr(), dptr(t), n, s) }.map_err(|e| anyhow!("{e:?}"))?;
    s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
    Ok(v)
}

fn upload_into<T: cutile::DType>(s: &Arc<Stream>, t: &Tensor<T>, v: &[T]) -> Result<()> {
    unsafe { memcpy_htod_async(dptr(t), v.as_ptr(), v.len(), s) }.map_err(|e| anyhow!("{e:?}"))?;
    s.synchronize().map_err(|e| anyhow!("{e:?}"))
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}

fn rel_l2(got: &[f32], want: &[f64]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        num += (*g as f64 - w).powi(2);
        den += w * w;
    }
    (num / den.max(1e-300)).sqrt()
}

/// Host copy of a Q8_0 weight, dequantized per block scale.
struct HostQ8 {
    q: Vec<i8>,
    s: Vec<f32>,
    rows: usize,
    cols: usize,
}

impl HostQ8 {
    /// `out[r] = Σ_c w[r, c] x[c]` in f64.
    fn matvec(&self, x: &[f64]) -> Vec<f64> {
        (0..self.rows)
            .into_par_iter()
            .map(|r| {
                let mut acc = 0f64;
                for b in 0..self.cols / 32 {
                    let mut d = 0f64;
                    for c in b * 32..(b + 1) * 32 {
                        d += self.q[r * self.cols + c] as f64 * x[c];
                    }
                    acc += d * self.s[r * self.cols / 32 + b] as f64;
                }
                acc
            })
            .collect()
    }
}

/// Synthetic layer: host copies plus the device `MoeWeights`.
struct Synth {
    w13: Vec<u8>,
    s13: Vec<u8>,
    g13: Vec<f32>,
    w2: Vec<u8>,
    s2: Vec<u8>,
    g2: Vec<f32>,
    router: Vec<f32>,
    sh_gu: HostQ8,
    sh_down: HostQ8,
    dev: MoeWeights,
}

/// Random e4m3 scale codes, values 2^-3 .. 3.75.
fn scale_codes(rng: &mut Rng, n: usize) -> Vec<u8> {
    (0..n)
        .map(|_| {
            let r = rng.next();
            let e = 4 + (r % 5) as u8;
            let m = ((r >> 8) % 8) as u8;
            (e << 3) | m
        })
        .collect()
}

fn q8_weight(s: &Arc<Stream>, w: &[f32], rows: usize, cols: usize) -> Result<(Q8Weight, HostQ8)> {
    let (q, sc) = quantize_q8_0(w, cols);
    let host = HostQ8 { q: q.clone(), s: sc.iter().map(|v| v.to_f32()).collect(), rows, cols };
    let dev = Q8Weight { q: upload(s, q, &[rows, cols])?, s: upload(s, sc, &[rows, cols / 32])?, rows, cols };
    Ok((dev, host))
}

impl Synth {
    fn new(s: &Arc<Stream>, seed: u64) -> Result<Self> {
        let mut rng = Rng::new(seed);
        let (e, i2, h, i) = (NUM_EXPERTS, 2 * MOE_INTER, HIDDEN, MOE_INTER);
        let w13 = rng.bytes(e * i2 * h / 2);
        let s13 = scale_codes(&mut rng, e * i2 * h / 16);
        // Gate and up factors differ per expert (checks the g13 [E, 2] layout).
        let g13: Vec<f32> = (0..2 * e).map(|j| if j % 2 == 0 { 0.010 } else { 0.016 } * (1.0 + 0.5 * rng.uni(1.0))).collect();
        let w2 = rng.bytes(e * h * i / 2);
        let s2 = scale_codes(&mut rng, e * h * i / 16);
        let g2: Vec<f32> = (0..e).map(|_| 0.006 * (1.0 + 0.5 * rng.uni(1.0))).collect();
        let mut router: Vec<f32> = (0..ROUTER_ROWS * h)
            .map(|_| f16::from_f32(rng.uni(0.08)).to_f32())
            .collect();
        router[(ROUTER_SHARED + 1) * h..].fill(0.0);
        let gu: Vec<f32> = (0..2 * SHARED_INTER * h).map(|_| rng.uni(0.05)).collect();
        let dn: Vec<f32> = (0..h * SHARED_INTER).map(|_| rng.uni(0.05)).collect();
        let (gu_dev, sh_gu) = q8_weight(s, &gu, 2 * SHARED_INTER, h)?;
        let (dn_dev, sh_down) = q8_weight(s, &dn, h, SHARED_INTER)?;
        let dev = MoeWeights {
            router: upload(s, router.iter().map(|&v| f16::from_f32(v)).collect(), &[ROUTER_ROWS, h])?,
            experts: Nvfp4Experts {
                w13: upload_u8_as(s, w13.clone(), &[e * i2, h / 2])?,
                s13: upload_u8_as(s, s13.clone(), &[e * i2, h / 16])?,
                g13: upload(s, g13.clone(), &[e, 2])?,
                w2: upload_u8_as(s, w2.clone(), &[e * h, i / 2])?,
                s2: upload_u8_as(s, s2.clone(), &[e * h, i / 16])?,
                g2: upload(s, g2.clone(), &[e])?,
            },
            shared_gate_up: gu_dev,
            shared_down: dn_dev,
        };
        Ok(Self { w13, s13, g13, w2, s2, g2, router, sh_gu, sh_down, dev })
    }

    /// Router logits of `m` rows (f64 dot of f16 values, rounded to f32).
    fn logits(&self, m: &[f32], t: usize) -> Vec<f32> {
        (0..t * ROUTER_ROWS)
            .into_par_iter()
            .map(|j| {
                let (r, c) = (j / ROUTER_ROWS, j % ROUTER_ROWS);
                let mut acc = 0f64;
                for k in 0..HIDDEN {
                    acc += self.router[c * HIDDEN + k] as f64 * m[r * HIDDEN + k] as f64;
                }
                acc as f32
            })
            .collect()
    }

    /// Decoded expert `e`: (w13 rows `[1024, 2048]`, w2 rows `[2048, 512]`),
    /// without the per-expert factors.
    fn decode(&self, e: usize) -> (Vec<f32>, Vec<f32>) {
        let dec = |w: &[u8], s: &[u8], row0: usize, rows: usize, k: usize| -> Vec<f32> {
            let mut out = vec![0f32; rows * k];
            for r in 0..rows {
                let row = row0 + r;
                for c in 0..k {
                    let byte = w[row * k / 2 + c / 2];
                    let code = if c % 2 == 0 { byte & 0xF } else { byte >> 4 };
                    out[r * k + c] = e2m1(code) * e4m3(s[row * k / 16 + c / 16]);
                }
            }
            out
        };
        (
            dec(&self.w13, &self.s13, e * 2 * MOE_INTER, 2 * MOE_INTER, HIDDEN),
            dec(&self.w2, &self.s2, e * HIDDEN, HIDDEN, MOE_INTER),
        )
    }
}

/// Host routing as transformers: softmax over 256 (fp32 logits), top 8,
/// renormalized; ties to the lower id. Returns (ids, weights) per token.
fn host_route(logits: &[f32], t: usize) -> Vec<([usize; 8], [f64; 8])> {
    (0..t)
        .map(|r| {
            let l = &logits[r * ROUTER_ROWS..r * ROUTER_ROWS + NUM_EXPERTS];
            let mut ord: Vec<usize> = (0..NUM_EXPERTS).collect();
            ord.sort_by(|&a, &b| l[b].partial_cmp(&l[a]).unwrap().then(a.cmp(&b)));
            let m = l.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v as f64));
            let z: f64 = l.iter().map(|&v| (v as f64 - m).exp()).sum();
            let p: Vec<f64> = ord[..8].iter().map(|&e| (l[e] as f64 - m).exp() / z).collect();
            let sp: f64 = p.iter().sum();
            let mut ids = [0usize; 8];
            let mut w = [0f64; 8];
            for k in 0..8 {
                ids[k] = ord[k];
                w[k] = p[k] / sp;
            }
            (ids, w)
        })
        .collect()
}

/// f64 MoE output `[t, HIDDEN]` of f16-valued input rows `m`.
/// f32 -> bf16 -> f32, round to nearest even.
fn bf16_round(x: f32) -> f32 {
    let b = x.to_bits();
    let r = b.wrapping_add(0x7FFF + ((b >> 16) & 1));
    f32::from_bits(r & 0xFFFF_0000)
}

/// Nearest of the ascending `vals` (codes 0..n), ties to the even code.
fn round_to(vals: &[f32], x: f32) -> usize {
    let i = vals.partition_point(|&v| v < x);
    if i == 0 {
        return 0;
    }
    if i == vals.len() {
        return vals.len() - 1;
    }
    let (lo, hi) = (x - vals[i - 1], vals[i] - x);
    if lo < hi || (lo == hi && (i - 1) % 2 == 0) { i - 1 } else { i }
}

/// f32 -> e4m3fn, round to nearest even (positive inputs <= 448).
fn to_e4m3(x: f32) -> f32 {
    static V: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    let v = V.get_or_init(|| (0u8..0x7F).map(e4m3).collect());
    v[round_to(v, x)]
}

/// f32 -> E2M1 (magnitude, round to nearest even, saturating at 6).
fn to_e2m1(x: f32) -> f32 {
    let m = E2M1[round_to(&E2M1, x.abs().min(6.0))];
    if x < 0.0 { -m } else { m }
}

/// Host mirror of the device's two-term FP4 rounding of one row
/// (`moe_pack_fp4` / `moe_quant_fp4_rb`, f32 arithmetic in the same order):
/// the dequantized values `g * (q1 s1 + q2 s2)`.
fn fp4_two_term(x: &[f32]) -> Vec<f64> {
    let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let g = if amax == 0.0 { 1.0 } else { amax / (6.0f32 * 448.0) };
    let invg = 1.0f32 / g;
    let term = |v: &[f32]| -> (Vec<f32>, f32) {
        let bm = v.iter().fold(0f32, |m, a| m.max(a.abs()));
        let scf = to_e4m3(bm * 0.16666667f32);
        let inv = if scf > 0.0 { 1.0 / scf } else { 0.0 };
        (v.iter().map(|&a| to_e2m1((a * inv).clamp(-6.0, 6.0))).collect(), scf)
    };
    let mut out = Vec::with_capacity(x.len());
    for b in x.chunks(16) {
        let v: Vec<f32> = b.iter().map(|&a| a * invg).collect();
        let (c1, s1) = term(&v);
        let r: Vec<f32> = v.iter().zip(&c1).map(|(a, c)| a - c * s1).collect();
        let (c2, s2) = term(&r);
        for k in 0..b.len() {
            out.push(g as f64 * (c1[k] as f64 * s1 as f64 + c2[k] as f64 * s2 as f64));
        }
    }
    out
}

/// f64 MoE output `[t, HIDDEN]` of f16-valued input rows `m`; `w4a4`
/// mirrors the grouped path (two-term FP4 inputs to both expert products,
/// f16 SwiGLU output between them, bf16 expert outputs).
fn host_moe(sy: &Synth, m: &[f32], t: usize, logits: &[f32]) -> Vec<f64> {
    host_moe_impl(sy, m, t, logits, false)
}

fn host_moe_impl(sy: &Synth, m: &[f32], t: usize, logits: &[f32], w4a4: bool) -> Vec<f64> {
    let routes = host_route(logits, t);
    let xq: Vec<Vec<f64>> = (0..t)
        .map(|r| {
            let x = &m[r * HIDDEN..(r + 1) * HIDDEN];
            if w4a4 { fp4_two_term(x) } else { x.iter().map(|&v| v as f64).collect() }
        })
        .collect();
    let mut by_expert: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    for (r, (ids, _)) in routes.iter().enumerate() {
        for k in 0..8 {
            by_expert.entry(ids[k]).or_default().push((r, k));
        }
    }
    let outs: Mutex<HashMap<(usize, usize), Vec<f64>>> = Mutex::new(HashMap::new());
    by_expert.par_iter().for_each(|(&e, list)| {
        let (w13, w2) = sy.decode(e);
        let (gg, gu, gd) = (sy.g13[2 * e] as f64, sy.g13[2 * e + 1] as f64, sy.g2[e] as f64);
        for &(r, k) in list {
            let x = &xq[r];
            let dot = |row: &[f32]| row.iter().zip(x).map(|(a, b)| *a as f64 * b).sum::<f64>();
            let h: Vec<f64> = (0..MOE_INTER)
                .map(|i| {
                    let g = gg * dot(&w13[2 * i * HIDDEN..(2 * i + 1) * HIDDEN]);
                    let u = gu * dot(&w13[(2 * i + 1) * HIDDEN..(2 * i + 2) * HIDDEN]);
                    silu(g) * u
                })
                .collect();
            let h = if w4a4 {
                let h16: Vec<f32> = h.iter().map(|&v| f16::from_f64(v).to_f32()).collect();
                fp4_two_term(&h16)
            } else {
                h
            };
            let o: Vec<f64> = (0..HIDDEN)
                .map(|j| gd * w2[j * MOE_INTER..(j + 1) * MOE_INTER].iter().zip(&h).map(|(a, b)| *a as f64 * b).sum::<f64>())
                .collect();
            // The grouped path stores expert outputs as bf16.
            let o = if w4a4 { o.into_iter().map(|v| bf16_round(v as f32) as f64).collect() } else { o };
            outs.lock().unwrap().insert((r, k), o);
        }
    });
    let outs = outs.into_inner().unwrap();
    let mut y = vec![0f64; t * HIDDEN];
    y.par_chunks_mut(HIDDEN).enumerate().for_each(|(r, yr)| {
        let x: Vec<f64> = m[r * HIDDEN..(r + 1) * HIDDEN].iter().map(|&v| v as f64).collect();
        let gu = sy.sh_gu.matvec(&x);
        let a: Vec<f64> = (0..SHARED_INTER).map(|i| silu(gu[2 * i]) * gu[2 * i + 1]).collect();
        let sh = sy.sh_down.matvec(&a);
        let gate = sigmoid(logits[r * ROUTER_ROWS + ROUTER_SHARED] as f64);
        let (_, w) = &routes[r];
        for j in 0..HIDDEN {
            let mut acc = gate * sh[j];
            for k in 0..8 {
                acc += w[k] * outs[&(r, k)][j];
            }
            yr[j] = acc;
        }
    });
    y
}

/// Host `DenseOps`: f64 products of the host copies, rounded to f32 and
/// copied into `out`. `bias` is added to the routed logits (skewed routing).
struct HostDense<'a> {
    sy: &'a Synth,
    bias: Option<Vec<f32>>,
}

impl HostDense<'_> {
    fn q8_for(&self, w: &Q8Weight) -> &HostQ8 {
        if dptr(&w.q) == dptr(&self.sy.dev.shared_gate_up.q) { &self.sy.sh_gu } else { &self.sy.sh_down }
    }
}

impl DenseOps for HostDense<'_> {
    fn linear_q8(&self, ctx: &ExecutionContext, w: &Q8Weight, x: &Tensor<f16>, t: usize, out: &Tensor<f32>) -> Result<()> {
        let s = ctx.get_cuda_stream();
        let hq = self.q8_for(w);
        let xs = download(s, x, t * hq.cols)?;
        let res: Vec<f32> = (0..t)
            .flat_map(|r| {
                let xr: Vec<f64> = xs[r * hq.cols..(r + 1) * hq.cols].iter().map(|v| v.to_f64()).collect();
                hq.matvec(&xr).into_iter().map(|v| v as f32)
            })
            .collect();
        upload_into(s, out, &res)
    }
    fn linear_f16(
        &self,
        ctx: &ExecutionContext,
        _w: &Tensor<f16>,
        rows: usize,
        x: &Tensor<f16>,
        t: usize,
        out: &Tensor<f32>,
    ) -> Result<()> {
        ensure!(rows == ROUTER_ROWS);
        let s = ctx.get_cuda_stream();
        let m: Vec<f32> = download(s, x, t * HIDDEN)?.iter().map(|v| v.to_f32()).collect();
        let mut l = self.sy.logits(&m, t);
        if let Some(b) = &self.bias {
            for r in 0..t {
                for e in 0..NUM_EXPERTS {
                    l[r * ROUTER_ROWS + e] += b[r * NUM_EXPERTS + e];
                }
            }
        }
        upload_into(s, out, &l)
    }
}

/// `DenseOps` that leaves the outputs untouched (kernel timings only).
struct NoDense;

impl DenseOps for NoDense {
    fn linear_q8(&self, _: &ExecutionContext, _: &Q8Weight, _: &Tensor<f16>, _: usize, _: &Tensor<f32>) -> Result<()> {
        Ok(())
    }
    fn linear_f16(&self, _: &ExecutionContext, _: &Tensor<f16>, _: usize, _: &Tensor<f16>, _: usize, _: &Tensor<f32>) -> Result<()> {
        Ok(())
    }
}

/// Random f16-valued block inputs `[t, HIDDEN]` (returned as f32 and device f16).
fn inputs(s: &Arc<Stream>, seed: u64, t: usize, t_max: usize) -> Result<(Vec<f32>, D<f16>)> {
    let mut rng = Rng::new(seed);
    let m: Vec<f32> = (0..t * HIDDEN).map(|_| f16::from_f32(rng.uni(1.0)).to_f32()).collect();
    let mut dev = vec![f16::from_f32(0.0); t_max * HIDDEN];
    for (d, v) in dev.iter_mut().zip(&m) {
        *d = f16::from_f32(*v);
    }
    Ok((m, upload(s, dev, &[t_max, HIDDEN])?))
}

struct Run {
    y: Vec<f32>,
    logits: Vec<f32>,
    idx: Vec<i32>,
}

fn run(s: &Arc<Stream>, d: &dyn DenseOps, sy: &Synth, m: &D<f16>, t: usize, sc: &MoeScratch, y: &D<f32>, path: MoePath) -> Result<Run> {
    let ctx = ExecutionContext::new(s.clone());
    moe::moe_block_with(d, &ctx, &sy.dev, m, t, sc, y, path)?;
    s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
    Ok(Run {
        y: download(s, y, t * HIDDEN)?,
        logits: download(s, &sc.logits, t * ROUTER_ROWS)?,
        idx: download(s, &sc.topk_idx, t * TOP_K)?,
    })
}

#[test]
fn route_top8_ties_order_and_weights() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let t = 8usize;
    let sc = MoeScratch::new(&s, t, 0)?;
    let mut rng = Rng::new(7);
    let mut l = vec![0f32; t * ROUTER_ROWS];
    for r in 0..t {
        let row = &mut l[r * ROUTER_ROWS..r * ROUTER_ROWS + NUM_EXPERTS];
        match r {
            0 => row.iter_mut().for_each(|v| *v = rng.uni(3.0)),
            // All equal: the eight lowest ids, uniform weights.
            1 => row.fill(0.25),
            // A tie straddling the cut: ten experts share the max.
            2 => {
                row.iter_mut().for_each(|v| *v = rng.uni(1.0));
                for e in [250, 3, 77, 128, 9, 200, 31, 64, 100, 255] {
                    row[e] = 5.0;
                }
            }
            // Large magnitudes (no overflow: only top-8 differences are exponentiated).
            3 => row.iter_mut().for_each(|v| *v = rng.uni(90.0)),
            // All negative, ties inside the top 8 and at the cut.
            4 => {
                row.iter_mut().for_each(|v| *v = -10.0 + rng.uni(1.0));
                for (k, e) in [5usize, 6, 7, 8, 200, 201, 202, 203, 204].iter().enumerate() {
                    row[*e] = -1.0 - (k / 3) as f32;
                }
            }
            // Distinct values one ulp apart.
            5 => {
                let mut v = 1.0f32;
                for e in (0..NUM_EXPERTS).rev() {
                    row[e] = v;
                    v = f32::from_bits(v.to_bits() + 1);
                }
            }
            _ => row.iter_mut().for_each(|v| *v = rng.uni(0.5) - r as f32),
        }
        l[r * ROUTER_ROWS + ROUTER_SHARED] = rng.uni(2.0);
    }
    upload_into(&s, &sc.logits, &l)?;
    let ctx = ExecutionContext::new(s.clone());
    moe::route(&ctx, &sc, t)?;
    let idx = download(&s, &sc.topk_idx, t * TOP_K)?;
    let w = download(&s, &sc.topk_w, t * TOP_K)?;
    let want = host_route(&l, t);
    for r in 0..t {
        let got_ids: Vec<usize> = idx[r * 8..r * 8 + 8].iter().map(|&v| v as usize).collect();
        assert_eq!(got_ids, want[r].0.to_vec(), "row {r} ids");
        for k in 0..8 {
            let (g, h) = (w[r * 8 + k] as f64, want[r].1[k]);
            assert!((g - h).abs() <= 2e-6, "row {r} k {k}: weight {g} vs {h}");
        }
    }
    assert_eq!(&idx[8..16], &[0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(&idx[16..24], &[3, 9, 31, 64, 77, 100, 128, 200]);
    Ok(())
}

/// G1: GEMV path (exact weight decode, f16 activations) vs host f64.
#[test]
fn gemv_path_matches_host_f64() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let sy = Synth::new(&s, 1)?;
    let t_max = 128;
    let sc = MoeScratch::new(&s, t_max, 0)?;
    let y = Arc::new(api::zeros::<f32>(&[t_max, HIDDEN]).sync_on(&s)?);
    let d = HostDense { sy: &sy, bias: None };
    for (i, &t) in [1usize, 2, 7, 16, 33, 100].iter().enumerate() {
        let (m, md) = inputs(&s, 100 + i as u64, t, t_max)?;
        let got = run(&s, &d, &sy, &md, t, &sc, &y, MoePath::Gemv)?;
        let want = host_moe(&sy, &m, t, &got.logits);
        let err = rel_l2(&got.y, &want);
        let routes = host_route(&got.logits, t);
        for r in 0..t {
            let ids: Vec<usize> = got.idx[r * 8..r * 8 + 8].iter().map(|&v| v as usize).collect();
            assert_eq!(ids, routes[r].0.to_vec(), "t {t} row {r}: routing");
        }
        let worst = (0..t)
            .map(|r| rel_l2(&got.y[r * HIDDEN..(r + 1) * HIDDEN], &want[r * HIDDEN..(r + 1) * HIDDEN]))
            .fold(0f64, f64::max);
        eprintln!("gemv t={t}: rel-L2 {err:.3e}, worst row {worst:.3e}");
        assert!(err <= 1e-3, "t {t}: rel-L2 {err}");
    }
    Ok(())
}

/// Two-term FP4 activations (grouped path) vs the GEMV path (and host), with
/// uniform and skewed routing (hot experts span many 64-row tiles).
#[test]
fn grouped_path_matches_gemv_within_w4a4() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let sy = Synth::new(&s, 2)?;
    let t_max = 2048;
    let sc = MoeScratch::new(&s, t_max, 0)?;
    let y = Arc::new(api::zeros::<f32>(&[t_max, HIDDEN]).sync_on(&s)?);
    let mut rng = Rng::new(9);
    for (i, &(t, skew)) in [(1usize, false), (32, false), (100, false), (100, true), (513, false), (2048, false), (2048, true)]
        .iter()
        .enumerate()
    {
        // Skew: 3/4 of the tokens put experts 5, 6, 200..205 on top.
        let bias = skew.then(|| {
            let mut b = vec![0f32; t * NUM_EXPERTS];
            for r in 0..t {
                if rng.next() % 4 != 0 {
                    for e in [5, 6, 200, 201, 202, 203, 204, 205] {
                        b[r * NUM_EXPERTS + e] = 30.0;
                    }
                }
            }
            b
        });
        let d = HostDense { sy: &sy, bias };
        let (m, md) = inputs(&s, 200 + i as u64, t, t_max)?;
        let gemv = run(&s, &d, &sy, &md, t, &sc, &y, MoePath::Gemv)?;
        // Poison the expert outputs (NaN as f32 and bf16) so a row the
        // combine reads but nothing wrote shows.
        unsafe {
            cutile::cuda_core::memset_d8_async(dptr(&sc.pad_out), 0xFF, moe::pad_rows(t_max) * HIDDEN * 2, &s)
                .map_err(|e| anyhow!("{e:?}"))?;
        }
        let grp = run(&s, &d, &sy, &md, t, &sc, &y, MoePath::Grouped)?;
        assert_eq!(gemv.idx, grp.idx, "t {t}: routing differs between runs");
        let g64: Vec<f64> = gemv.y.iter().map(|&v| v as f64).collect();
        let err = rel_l2(&grp.y, &g64);
        let worst = (0..t)
            .map(|r| rel_l2(&grp.y[r * HIDDEN..(r + 1) * HIDDEN], &g64[r * HIDDEN..(r + 1) * HIDDEN]))
            .fold(0f64, f64::max);
        let (host, emu) = if t <= 100 {
            (
                rel_l2(&grp.y, &host_moe(&sy, &m, t, &grp.logits)),
                rel_l2(&grp.y, &host_moe_impl(&sy, &m, t, &grp.logits, true)),
            )
        } else {
            (f64::NAN, f64::NAN)
        };
        eprintln!(
            "grouped t={t} skew={skew}: vs gemv rel-L2 {err:.3e} (worst row {worst:.3e}), vs host {host:.3e}, vs W4A4-emulating host {emu:.3e}"
        );
        // The tensor-core path itself is exact up to accumulation order and
        // rare rounding ties: against a host that rounds the activations the
        // same way it must agree as tightly as the GEMV path does.
        assert!(!(emu > 1e-3), "t {t}: grouped vs W4A4-emulating host {emu}");
        assert!(grp.y.iter().all(|v| v.is_finite()), "t {t}: non-finite output (unwritten expert row?)");
        // Two-term FP4 rounding of each expert input costs ~1% rel-L2 (the
        // second term leaves ~1/10 of the first's ~10%); two roundings in a row.
        // (bf16 expert outputs add ~1.5e-3 on top, in quadrature.)
        assert!(err <= 2.5e-2, "t {t}: grouped vs gemv rel-L2 {err}");
        assert!(worst <= 4e-2, "t {t}: worst row {worst}");
    }
    Ok(())
}

/// The default prefill grouped path, W4A16 (`MoePath::Auto` from 32 rows):
/// exact weight decode and f16 activations, like the GEMV path, so it must
/// agree with it to accumulation order, with uniform and skewed routing.
#[test]
fn w4a16_path_matches_gemv() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    if !moe::w4a16_enabled() || moe::grouped_min() > 32 {
        eprintln!("W4A16 off or GROUT_QWEN4_MOE_GROUPED_MIN > 32: skipped");
        return Ok(());
    }
    let sy = Synth::new(&s, 2)?;
    let t_max = 2048;
    let sc = MoeScratch::new(&s, t_max, 0)?;
    let y = Arc::new(api::zeros::<f32>(&[t_max, HIDDEN]).sync_on(&s)?);
    let mut rng = Rng::new(11);
    for (i, &(t, skew)) in [(32usize, false), (100, true), (513, false), (2048, false), (2048, true)].iter().enumerate() {
        let bias = skew.then(|| {
            let mut b = vec![0f32; t * NUM_EXPERTS];
            for r in 0..t {
                if rng.next() % 4 != 0 {
                    for e in [5, 6, 200, 201, 202, 203, 204, 205] {
                        b[r * NUM_EXPERTS + e] = 30.0;
                    }
                }
            }
            b
        });
        let d = HostDense { sy: &sy, bias };
        let (_m, md) = inputs(&s, 300 + i as u64, t, t_max)?;
        let gemv = run(&s, &d, &sy, &md, t, &sc, &y, MoePath::Gemv)?;
        // Poison the per-assignment rows the W4A16 down kernel scatters into.
        unsafe {
            cutile::cuda_core::memset_d8_async(dptr(&sc.expert_out), 0xFF, t * 8 * HIDDEN * 4, &s).map_err(|e| anyhow!("{e:?}"))?;
        }
        let w = run(&s, &d, &sy, &md, t, &sc, &y, MoePath::Auto)?;
        assert_eq!(gemv.idx, w.idx, "t {t}: routing differs between runs");
        let g64: Vec<f64> = gemv.y.iter().map(|&v| v as f64).collect();
        let err = rel_l2(&w.y, &g64);
        let worst = (0..t)
            .map(|r| rel_l2(&w.y[r * HIDDEN..(r + 1) * HIDDEN], &g64[r * HIDDEN..(r + 1) * HIDDEN]))
            .fold(0f64, f64::max);
        eprintln!("w4a16 t={t} skew={skew}: vs gemv rel-L2 {err:.3e} (worst row {worst:.3e})");
        assert!(w.y.iter().all(|v| v.is_finite()), "t {t}: non-finite output (unwritten expert row?)");
        // Measured 4-7e-5 (worst row <= 2.9e-4): f32 accumulation order only.
        assert!(err <= 5e-4, "t {t}: w4a16 vs gemv rel-L2 {err}");
        assert!(worst <= 2e-3, "t {t}: worst row {worst}");
    }
    Ok(())
}

/// Per-layer MoE kernel time (router GEMV and shared projections excluded:
/// they are `dense`'s). `--ignored moe_timings --nocapture`.
#[test]
#[ignore]
fn moe_timings() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let sy = Synth::new(&s, 3)?;
    let t_max = 2048;
    let sc = MoeScratch::new(&s, t_max, 0)?;
    let y = Arc::new(api::zeros::<f32>(&[t_max, HIDDEN]).sync_on(&s)?);
    let (_, md) = inputs(&s, 5, t_max, t_max)?;
    // Realistic routing: logits from the synthetic router.
    let hd = HostDense { sy: &sy, bias: None };
    let ctx = ExecutionContext::new(s.clone());
    hd.linear_f16(&ctx, &sy.dev.router, ROUTER_ROWS, &md, t_max, &sc.logits)?;
    // `QWEN4_MOE_TIMING_T=1,2048` limits the chunk lengths.
    let ts: Vec<usize> = std::env::var("QWEN4_MOE_TIMING_T")
        .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or_else(|_| vec![1, 4, 8, 16, 32, 64, 128, 512, 2048]);
    for &t in &ts {
        for path in [MoePath::Gemv, MoePath::Grouped] {
            let iters = if t >= 512 { 10 } else { 100 };
            for _ in 0..5 {
                moe::moe_block_with(&NoDense, &ctx, &sy.dev, &md, t, &sc, &y, path)?;
            }
            s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
            let t0 = Instant::now();
            for _ in 0..iters {
                moe::moe_block_with(&NoDense, &ctx, &sy.dev, &md, t, &sc, &y, path)?;
            }
            s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            eprintln!("moe t={t:5} {path:?}: {us:9.1} us/layer");
        }
    }
    Ok(())
}

/// G2: layer 0's MoE on the real weights vs the reference dump
/// (`GROUT_QWEN4_MODEL` = NVFP4 checkpoint dir, `GROUT_QWEN4_REF` = op dump
/// dir from `scripts/qwen4_reference.py --dump-ops`, emulated weights, or its
/// parent):
/// `mlp.y_m16` (the reference block applied to f16-rounded `mlp.m`) vs
/// grout's `moe_block` on f16 `mlp.m`. Needs E's `weights::load_layer` and
/// `dense`.
#[test]
#[ignore]
fn g2_layer0_mlp_matches_reference() -> Result<()> {
    use grout::qwen4::config::Qwen4Config;
    let Some(s) = gpu() else { return Ok(()) };
    let (Ok(model), Ok(refdir)) = (std::env::var("GROUT_QWEN4_MODEL"), std::env::var("GROUT_QWEN4_REF")) else {
        eprintln!("skipping: set GROUT_QWEN4_MODEL and GROUT_QWEN4_REF");
        return Ok(());
    };
    let model = std::path::PathBuf::from(model);
    // The op-dump dir, or its parent (then `ops_wt1538_emu`), as in the GDN G2.
    let mut refdir = std::path::PathBuf::from(refdir);
    if !refdir.join("index.json").exists() {
        refdir = refdir.join("ops_wt1538_emu");
    }
    let bytes = std::fs::read(refdir.join("L0.safetensors"))?;
    let st = safetensors::SafeTensors::deserialize(&bytes)?;
    let f32s = |name: &str| -> Result<(Vec<f32>, Vec<usize>)> {
        let v = st.tensor(name)?;
        ensure!(v.dtype() == safetensors::Dtype::F32, "{name}: {:?}", v.dtype());
        Ok((v.data().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(), v.shape().to_vec()))
    };
    let (m, shape) = f32s("mlp.m")?;
    let (want, _) = f32s("mlp.y_m16")?;
    let t_all = shape[0];
    let cfg = Qwen4Config::from_model_dir(&model)?;
    let lw = grout::qwen4::weights::load_layer(&model, &cfg, 0, &s)?;
    let t_max = 2048;
    let sc = MoeScratch::new(&s, t_max, 0)?;
    let y = Arc::new(api::zeros::<f32>(&[t_max, HIDDEN]).sync_on(&s)?);
    for path in [MoePath::Gemv, MoePath::Grouped] {
        let mut got = Vec::with_capacity(t_all * HIDDEN);
        for c0 in (0..t_all).step_by(t_max) {
            let t = (t_all - c0).min(t_max);
            let mut dev = vec![f16::from_f32(0.0); t_max * HIDDEN];
            for (d, v) in dev.iter_mut().zip(&m[c0 * HIDDEN..(c0 + t) * HIDDEN]) {
                *d = f16::from_f32(*v);
            }
            let md = upload(&s, dev, &[t_max, HIDDEN])?;
            let ctx = ExecutionContext::new(s.clone());
            moe::moe_block_with(&moe::Dense, &ctx, &lw.moe, &md, t, &sc, &y, path)?;
            got.extend(download(&s, &y, t * HIDDEN)?);
        }
        let w64: Vec<f64> = want.iter().map(|&v| v as f64).collect();
        let err = rel_l2(&got, &w64);
        let dot: f64 = got.iter().zip(&w64).map(|(a, b)| *a as f64 * b).sum();
        let ng: f64 = got.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
        let nw: f64 = w64.iter().map(|b| b * b).sum::<f64>().sqrt();
        let cos = dot / (ng * nw);
        let mut rows: Vec<f64> = (0..t_all)
            .map(|r| rel_l2(&got[r * HIDDEN..(r + 1) * HIDDEN], &w64[r * HIDDEN..(r + 1) * HIDDEN]))
            .collect();
        rows.sort_by(|a, b| a.partial_cmp(b).unwrap());
        eprintln!(
            "G2 L0 mlp {path:?}: T={t_all} rel-L2 {err:.3e} cos {cos:.6} median row {:.3e} max row {:.3e}",
            rows[t_all / 2],
            rows[t_all - 1]
        );
        if path == MoePath::Gemv {
            assert!(err <= 3e-3 && cos >= 0.9999, "G2 gemv: rel-L2 {err}, cos {cos}");
        } else {
            assert!(err <= 1.5e-2, "G2 grouped: rel-L2 {err}");
        }
    }
    Ok(())
}
