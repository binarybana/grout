//! The Nemotron-Decision layer-major engine on small synthetic weights
//! (hidden 1024, 8 q / 2 kv heads, inter 2048, 2 layers) against a host f64
//! reference that rounds to f16 where the engine does (norm output, Q/K/V,
//! attention output, SiLU-mul output, fake-quantized inputs).
//!
//! - lengths 1, 63, 64, 65, 200 (fmha EVEN_K and partial tiles) with small
//!   chunks (QKV 48, MLP 32 rows: several chunks + partial ones);
//! - chunk-size invariance (whole-read chunks vs small chunks);
//! - emulated-mode plumbing with a test "quantizer" (`out = f16(x · s)`)
//!   and deliberately unequal per-part input scales (q ≠ k = v, gate ≠ up,
//!   NVFP4 vs FP8 with the same scale value), so a wrong group or a missing
//!   split shows up as a large error;
//! - readout (final norm + candidate rows + softmax) vs the host.
//!
//! Run under the GPU lock: `gpu-run -m "nemo engine test" -M 8 -- <test binary>`.

use anyhow::{Result, anyhow};
use cutile::api;
use cutile::core::{bf16, f16};
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;
use grout::nemotron_decision::engine::{
    ActQuant, ActQuantizer, ArithMode, EmbedRef, Engine, EngineConfig, LayerRef, LinearData, LinearRef, PartRef, WeightsRef,
};
use grout::nemotron_decision::memplan::{Chunks, Dims};
use grout::nemotron_decision::readout::{ReadoutQuestion, readout};
use grout::nemotron_decision::rope::RopeParams;
use rayon::prelude::*;
use std::sync::Arc;

#[cutile::module]
mod nemo_engine_test_kernels {
    use cutile::core::*;

    /// `out = f16(x · s)`, rows of BC-wide tiles. Grid: (rows, k / BC, 1).
    #[cutile::entry(print_ir = false)]
    unsafe fn test_scale_f16<const BC: i32>(out: &Tensor<f16, { [-1, -1] }>, x: &Tensor<f16, { [-1, -1] }>, s: f32) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let xt: Tile<f16, { [1, BC] }> = x.partition(const_shape![1, BC]).load([pid.0, pid.1]);
        let xf: Tile<f32, { [1, BC] }> = convert_tile(xt);
        let y: Tile<f32, { [1, BC] }> = xf * s.broadcast(const_shape![1, BC]);
        let y16: Tile<f16, { [1, BC] }> = convert_tile(y);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, BC]) };
        op.store(y16, [pid.0, pid.1]);
    }
}

struct ScaleQuant;

impl ActQuantizer for ScaleQuant {
    fn fake_quant(&self, ctx: &ExecutionContext, out: &Tensor<f16>, x: &Tensor<f16>, act: ActQuant) -> Result<()> {
        let s = match act {
            ActQuant::None => 1.0,
            ActQuant::Nvfp4 { input_scale } => input_scale,
            ActQuant::Fp8 { input_scale } => input_scale * 0.5,
        };
        let (rows, k) = (x.shape()[0] as u32, x.shape()[1] as usize);
        unsafe {
            nemo_engine_test_kernels::test_scale_f16(out, x, s).generics(vec!["256".into()]).grid((rows, (k / 256) as u32, 1)).execute(ctx)
        }
        .map_err(|e| anyhow!("test_scale_f16: {e:?}"))?;
        Ok(())
    }
}

fn host_scale(act: ActQuant) -> f32 {
    match act {
        ActQuant::None => 1.0,
        ActQuant::Nvfp4 { input_scale } => input_scale,
        ActQuant::Fp8 { input_scale } => input_scale * 0.5,
    }
}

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

fn up<T: cutile::DType + Send + Sync + Clone + 'static>(s: &Arc<Stream>, v: Vec<T>) -> Result<Arc<Tensor<T>>> {
    Ok(Arc::new(api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?))
}

fn r16(x: f64) -> f64 {
    f16::from_f64(x).to_f64()
}

const DIMS: Dims = Dims { hidden: 1024, nq: 8, nkv: 2, inter: 2048, layers: 2, vocab: 512 };
const D: usize = 128;

/// Host copy of one linear: f16 weights (as f64) + parts.
struct HLin {
    w: Vec<f64>,
    n: usize,
    k: usize,
    parts: Vec<PartRef>,
}

struct HLayer {
    attn_norm: Vec<f32>,
    qkv: HLin,
    o: HLin,
    mlp_norm: Vec<f32>,
    gate_up: HLin,
    down: HLin,
}

struct Synth {
    embed: Vec<f32>,
    layers: Vec<HLayer>,
    final_norm: Vec<f32>,
    head: Vec<f32>,
}

fn lin(seed: u32, n: usize, k: usize, parts: Vec<PartRef>) -> HLin {
    let a = (3.0f32 / k as f32).sqrt();
    let w = lcg(seed, n * k, a).iter().map(|&v| f16::from_f32(v).to_f64()).collect();
    HLin { w, n, k, parts }
}

fn synth(unequal: bool) -> Synth {
    let d = DIMS;
    let (qr, kr) = (d.nq * D, d.nkv * D);
    let sc = |v: f32| if unequal { v } else { 1.0 };
    let layers = (0..d.layers)
        .map(|l| {
            let s = 100 * (l as u32 + 1);
            let norm = |seed| lcg(seed, d.hidden, 0.3).iter().map(|v| 1.0 + v).collect::<Vec<f32>>();
            HLayer {
                attn_norm: norm(s + 1),
                qkv: lin(
                    s + 2,
                    qr + 2 * kr,
                    d.hidden,
                    vec![
                        PartRef { name: "q", rows: 0..qr, act: ActQuant::Nvfp4 { input_scale: sc(0.75) } },
                        PartRef { name: "k", rows: qr..qr + kr, act: ActQuant::Nvfp4 { input_scale: sc(1.25) } },
                        PartRef { name: "v", rows: qr + kr..qr + 2 * kr, act: ActQuant::Nvfp4 { input_scale: sc(1.25) } },
                    ],
                ),
                o: lin(s + 3, d.hidden, qr, vec![PartRef { name: "o", rows: 0..d.hidden, act: ActQuant::Fp8 { input_scale: sc(1.5) * 2.0 } }]),
                mlp_norm: norm(s + 4),
                gate_up: lin(
                    s + 5,
                    2 * d.inter,
                    d.hidden,
                    vec![
                        PartRef { name: "gate", rows: 0..d.inter, act: ActQuant::Fp8 { input_scale: sc(1.5) * 2.0 } },
                        // Same value as gate's scale but NVFP4: a different group.
                        PartRef { name: "up", rows: d.inter..2 * d.inter, act: ActQuant::Nvfp4 { input_scale: sc(1.5) * 2.0 } },
                    ],
                ),
                down: lin(s + 6, d.hidden, d.inter, vec![PartRef { name: "down", rows: 0..d.hidden, act: ActQuant::Nvfp4 { input_scale: sc(0.5) } }]),
            }
        })
        .collect();
    let embed = lcg(7, d.vocab * d.hidden, 1.0).iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
    Synth {
        embed,
        layers,
        final_norm: lcg(9, d.hidden, 0.3).iter().map(|v| 1.0 + v).collect(),
        head: lcg(11, d.vocab * d.hidden, 0.05).iter().map(|&v| bf16::from_f32(v).to_f32()).collect(),
    }
}

/// Uploads `m` and builds the engine's view of it.
fn upload(s: &Arc<Stream>, m: &Synth) -> Result<WeightsRef> {
    let mut keep: Vec<Arc<dyn std::any::Any + Send + Sync>> = Vec::new();
    let ptr_f32 = |v: &[f32], keep: &mut Vec<Arc<dyn std::any::Any + Send + Sync>>| -> Result<u64> {
        let t = up(s, v.to_vec())?;
        let p = t.device_pointer().cu_deviceptr();
        keep.push(t);
        Ok(p)
    };
    let lin_ref = |h: &HLin, keep: &mut Vec<Arc<dyn std::any::Any + Send + Sync>>| -> Result<LinearRef> {
        let t = up(s, h.w.iter().map(|&v| f16::from_f64(v)).collect::<Vec<f16>>())?;
        let p = t.device_pointer().cu_deviceptr();
        keep.push(t);
        Ok(LinearRef { data: LinearData::F16(p), n: h.n, k: h.k, parts: h.parts.clone() })
    };
    let mut layers = Vec::new();
    for l in &m.layers {
        layers.push(LayerRef {
            attn_norm: ptr_f32(&l.attn_norm, &mut keep)?,
            qkv: lin_ref(&l.qkv, &mut keep)?,
            o: lin_ref(&l.o, &mut keep)?,
            mlp_norm: ptr_f32(&l.mlp_norm, &mut keep)?,
            gate_up: lin_ref(&l.gate_up, &mut keep)?,
            down: lin_ref(&l.down, &mut keep)?,
        });
    }
    let e = up(s, m.embed.iter().map(|&v| bf16::from_f32(v)).collect::<Vec<bf16>>())?;
    let embed = e.device_pointer().cu_deviceptr();
    keep.push(e);
    Ok(WeightsRef { dims: DIMS, rms_eps: 1e-5, embed: EmbedRef::Device(embed), layers, keepalive: keep })
}

fn rms_f16(x: &[f64], w: &[f32]) -> Vec<f64> {
    let ss: f64 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (ss / x.len() as f64 + 1e-5).sqrt();
    x.iter().zip(w).map(|(&v, &wv)| r16(v * inv * wv as f64)).collect()
}

/// `out[t, n] = Σ_k in_p[t, k] · W[n, k]` where `in_p` is `x` fake-quantized
/// by the part's scale in emulated mode.
fn host_linear(x: &[f64], t: usize, l: &HLin, emulated: bool) -> Vec<f64> {
    let mut out = vec![0f64; t * l.n];
    for p in &l.parts {
        let s = if emulated { host_scale(p.act) as f64 } else { 1.0 };
        let xin: Vec<f64> = if s == 1.0 { x.to_vec() } else { x.iter().map(|&v| r16(v * s)).collect() };
        let rows: Vec<usize> = p.rows.clone().collect();
        let cols: Vec<Vec<f64>> = rows
            .par_iter()
            .map(|&n| (0..t).map(|i| xin[i * l.k..(i + 1) * l.k].iter().zip(&l.w[n * l.k..(n + 1) * l.k]).map(|(a, b)| a * b).sum()).collect())
            .collect();
        for (ri, &n) in rows.iter().enumerate() {
            for i in 0..t {
                out[i * l.n + n] = cols[ri][i];
            }
        }
    }
    out
}

/// Host forward: the last layer's residual `[t, hidden]`.
fn host_forward(m: &Synth, ids: &[u32], emulated: bool) -> Vec<f64> {
    let d = DIMS;
    let t = ids.len();
    let h = d.hidden;
    let rope = RopeParams::default();
    let (cos, sin, qs) = rope.tables(t);
    let mut x: Vec<f64> = ids.iter().flat_map(|&id| m.embed[id as usize * h..][..h].iter().map(|&v| v as f64)).collect();
    let (qr, kr) = (d.nq * D, d.nkv * D);
    let width = qr + 2 * kr;
    for l in &m.layers {
        let xn: Vec<f64> = (0..t).flat_map(|i| rms_f16(&x[i * h..(i + 1) * h], &l.attn_norm)).collect();
        let qkv = host_linear(&xn, t, &l.qkv, emulated);
        // Rope (f32 result rounded to f16).
        let mut q = vec![0f64; t * qr];
        let mut k = vec![0f64; t * kr];
        let mut v = vec![0f64; t * kr];
        for i in 0..t {
            let c: Vec<f64> = cos[i * 64..(i + 1) * 64].iter().map(|&v| v as f64).collect();
            let s: Vec<f64> = sin[i * 64..(i + 1) * 64].iter().map(|&v| v as f64).collect();
            for hh in 0..d.nq + 2 * d.nkv {
                let src = &qkv[i * width + hh * D..][..D];
                let y = if hh < d.nq + d.nkv {
                    grout::nemotron_decision::rope::rope_ref_f64(src, &c, &s, if hh < d.nq { qs[i] as f64 } else { 1.0 })
                } else {
                    src.to_vec()
                };
                for dd in 0..D {
                    let val = r16(y[dd]);
                    if hh < d.nq {
                        q[i * qr + hh * D + dd] = val;
                    } else if hh < d.nq + d.nkv {
                        k[i * kr + (hh - d.nq) * D + dd] = val;
                    } else {
                        v[i * kr + (hh - d.nq - d.nkv) * D + dd] = val;
                    }
                }
            }
        }
        // Bidirectional attention.
        let scale = 1.0 / (D as f64).sqrt();
        let att: Vec<f64> = (0..t)
            .into_par_iter()
            .flat_map_iter(|i| {
                let mut row = vec![0f64; qr];
                for hh in 0..d.nq {
                    let kh = hh / (d.nq / d.nkv);
                    let qv = &q[i * qr + hh * D..][..D];
                    let sc: Vec<f64> = (0..t).map(|j| qv.iter().zip(&k[j * kr + kh * D..][..D]).map(|(a, b)| a * b).sum::<f64>() * scale).collect();
                    let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let e: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                    let den: f64 = e.iter().sum();
                    for dd in 0..D {
                        let acc: f64 = (0..t).map(|j| e[j] * v[j * kr + kh * D + dd]).sum();
                        row[hh * D + dd] = r16(acc / den);
                    }
                }
                row
            })
            .collect();
        let o = host_linear(&att, t, &l.o, emulated);
        for (a, b) in x.iter_mut().zip(&o) {
            *a += b;
        }
        let xn: Vec<f64> = (0..t).flat_map(|i| rms_f16(&x[i * h..(i + 1) * h], &l.mlp_norm)).collect();
        let gu = host_linear(&xn, t, &l.gate_up, emulated);
        let hid: Vec<f64> = (0..t)
            .flat_map(|i| {
                let r = &gu[i * 2 * d.inter..(i + 1) * 2 * d.inter];
                (0..d.inter).map(move |j| {
                    let g = r[j];
                    r16(g / (1.0 + (-g).exp()) * r[d.inter + j])
                })
            })
            .collect();
        let dn = host_linear(&hid, t, &l.down, emulated);
        for (a, b) in x.iter_mut().zip(&dn) {
            *a += b;
        }
    }
    x
}

fn compare(name: &str, got: &[f32], want: &[f64]) -> (f64, f64) {
    let (mut e2, mut r2, mut emax) = (0f64, 0f64, 0f64);
    for (&g, &w) in got.iter().zip(want) {
        let e = g as f64 - w;
        e2 += e * e;
        r2 += w * w;
        emax = emax.max(e.abs());
    }
    let rel = (e2 / r2).sqrt();
    eprintln!("{name}: rel_rms {rel:.2e} max_abs {emax:.2e}");
    (rel, emax)
}

fn ids_for(t: usize) -> Vec<u32> {
    let mut ids: Vec<u32> = lcg(t as u32 + 3, t, 1.0).iter().map(|v| ((v + 1.0) * 255.0) as u32 % DIMS.vocab as u32).collect();
    ids[t - 1] = 100;
    ids
}

fn engine(s: &Arc<Stream>, m: &Synth, mode: ArithMode, chunks: Chunks) -> Result<Engine> {
    let w = upload(s, m)?;
    let cfg = EngineConfig { max_seq: 256, chunks, mode, prealloc: false, native_fuse: true, attn: Default::default() };
    let q: Option<Box<dyn ActQuantizer>> = if mode == ArithMode::Emulated { Some(Box::new(ScaleQuant)) } else { None };
    Engine::new(s, w, &RopeParams::default(), q, cfg)
}

#[test]
fn engine_matches_host_dequant() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let m = synth(false);
    let mut e = engine(&s, &m, ArithMode::DequantF16, Chunks { qkv: 48, mlp: 32 })?;
    let mut e_whole = engine(&s, &m, ArithMode::DequantF16, Chunks { qkv: 8192, mlp: 4096 })?;
    for t in [1usize, 63, 64, 65, 200] {
        let ids = ids_for(t);
        let all: Vec<usize> = (0..t).collect();
        e.forward(&ids, None)?;
        let got = e.read_rows(&all)?;
        let want = host_forward(&m, &ids, false);
        let (rel, _) = compare(&format!("dequant T={t}"), &got, &want);
        assert!(rel < 5e-3, "T={t}: rel_rms {rel}");
        // Chunk-size invariance.
        e_whole.forward(&ids, None)?;
        let got2 = e_whole.read_rows(&all)?;
        let want2: Vec<f64> = got.iter().map(|&v| v as f64).collect();
        let (rel2, _) = compare(&format!("chunk 48/32 vs whole T={t}"), &got2, &want2);
        assert!(rel2 < 1e-3, "T={t}: chunk noise {rel2}");
    }
    Ok(())
}

#[test]
fn engine_emulated_unequal_scales() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let m = synth(true);
    let mut e = engine(&s, &m, ArithMode::Emulated, Chunks { qkv: 48, mlp: 32 })?;
    for t in [65usize, 130] {
        let ids = ids_for(t);
        let all: Vec<usize> = (0..t).collect();
        let dump = e.forward(&ids, Some(&[0, t - 1]))?.unwrap();
        let got = e.read_rows(&all)?;
        let want = host_forward(&m, &ids, true);
        let (rel, _) = compare(&format!("emulated T={t}"), &got, &want);
        assert!(rel < 5e-3, "T={t}: rel_rms {rel}");
        // The dump's last layer equals the residual rows.
        assert_eq!(dump.layers.len(), DIMS.layers);
        assert_eq!(&dump.layers[DIMS.layers - 1][DIMS.hidden..], &got[(t - 1) * DIMS.hidden..t * DIMS.hidden]);
        // The quantizer matters: the dequant-mode host differs a lot.
        let plain = host_forward(&m, &ids, false);
        let (rel_plain, _) = compare(&format!("emulated vs plain host T={t}"), &got, &plain);
        assert!(rel_plain > 5e-2, "scales had no effect ({rel_plain})");
    }
    Ok(())
}

#[test]
fn readout_matches_host() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let m = synth(false);
    let mut e = engine(&s, &m, ArithMode::DequantF16, Chunks { qkv: 64, mlp: 64 })?;
    let t = 77;
    let mut ids = ids_for(t);
    ids[40] = 100;
    e.forward(&ids, None)?;
    let head = |id: u32| -> Result<Vec<f32>> { Ok(m.head[id as usize * DIMS.hidden..][..DIMS.hidden].to_vec()) };
    let qs = vec![
        ReadoutQuestion { row: t - 1, label_ids: vec![32, 33, 34], temperature: 1.0 },
        ReadoutQuestion { row: 40, label_ids: (40..80).collect(), temperature: 0.5 },
    ];
    let got = readout(&e, &ids, &qs, &m.final_norm, &head)?;
    let x = host_forward(&m, &ids, false);
    let h = DIMS.hidden;
    for (q, g) in qs.iter().zip(&got) {
        let xr = &x[q.row * h..(q.row + 1) * h];
        let ss: f64 = xr.iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss / h as f64 + 1e-5).sqrt();
        let hn: Vec<f64> = xr.iter().zip(&m.final_norm).map(|(v, w)| v * inv * *w as f64).collect();
        let logits: Vec<f64> = q.label_ids.iter().map(|&id| hn.iter().zip(&m.head[id as usize * h..][..h]).map(|(a, b)| a * *b as f64).sum()).collect();
        let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let ex: Vec<f64> = logits.iter().map(|l| ((l - mx) / q.temperature as f64).exp()).collect();
        let den: f64 = ex.iter().sum();
        for (i, (&gl, &wl)) in g.logits.iter().zip(&logits).enumerate() {
            assert!((gl as f64 - wl).abs() < 2e-2 * wl.abs().max(1.0), "row {} logit {i}: {gl} vs {wl}", q.row);
            let wp = ex[i] / den;
            assert!((g.probs[i] as f64 - wp).abs() < 5e-3, "row {} prob {i}: {} vs {wp}", q.row, g.probs[i]);
        }
        let ps: f32 = g.probs.iter().sum();
        assert!((ps - 1.0).abs() < 1e-5);
    }
    // A readout row that is not token 100 is rejected.
    let bad = vec![ReadoutQuestion { row: 3, label_ids: vec![1], temperature: 1.0 }];
    assert!(readout(&e, &ids, &bad, &m.final_norm, &head).is_err() || ids[3] == 100);
    Ok(())
}

#[test]
fn cancel_between_layers() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let m = synth(false);
    let mut e = engine(&s, &m, ArithMode::DequantF16, Chunks { qkv: 64, mlp: 64 })?;
    let ids = ids_for(100);
    // Cancelled before the first layer.
    let r = e.forward_cancellable(&ids, None, &|| true);
    assert!(r.unwrap_err().downcast_ref::<grout::nemotron_decision::engine::Cancelled>().is_some());
    assert!(e.read_rows(&[0]).is_err(), "rows of a cancelled read must not be readable");
    // Cancelled after the first layer (the per-layer path: dump rows).
    let calls = std::cell::Cell::new(0);
    let r = e.forward_cancellable(&ids, Some(&[0]), &|| {
        calls.set(calls.get() + 1);
        calls.get() > 1
    });
    assert!(r.unwrap_err().downcast_ref::<grout::nemotron_decision::engine::Cancelled>().is_some());
    assert_eq!(calls.get(), 2);
    // The engine still runs reads afterwards, identically.
    e.forward(&ids, None)?;
    let a = e.read_rows(&[99])?;
    let head = |id: u32| -> Result<Vec<f32>> { Ok(m.head[id as usize * DIMS.hidden..][..DIMS.hidden].to_vec()) };
    let qs = vec![ReadoutQuestion { row: 99, label_ids: vec![5, 6], temperature: 1.0 }];
    let logits = e.run_read(&ids, &qs, &m.final_norm, &head, &|| false)?;
    assert_eq!(e.read_rows(&[99])?, a);
    assert_eq!(logits.len(), 1);
    assert_eq!(logits[0].len(), 2);
    Ok(())
}
