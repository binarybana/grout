//! `nemotron_decision::dequant` kernels and the weights loader against a host
//! decode of rows read straight from the safetensors (bit-exact).
//!
//! - `dequant_modules`: one NVFP4 and one FP8 module of each projection kind
//!   (q, k, o, gate, down; attention layer 20 vs 0, MLP layer 20 vs 33),
//!   rows first / last / 30 pseudo-random. Also counts how often ModelOpt's
//!   eager order `f16(code * (e4m3 * g2))` differs from the plan order
//!   `f16((code * e4m3) * g2)` (information; both kernels are checked against
//!   their own host order).
//! - `loader_fused_rows`: `weights::load_with` on layers 19..23 (NVFP4 attn
//!   19-21, FP8 attn 22; NVFP4 MLP) checks fused q|k|v and gate|up row
//!   placement, part metadata and input groups, plus the norms.
//!
//! Needs the checkpoint (`GROUT_NEMO_MODEL`, default
//! `../hf_models/nemotron_decision_8b_nvfp4`; skips otherwise). Run under the GPU lock:
//! `gpu-run -m "nemo dequant test" -M 8 -- <test binary> --test-threads 1`.

use anyhow::{Result, anyhow};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream, f4e2m1fnx2, f8e4m3fn};
use cutile::tensor::{Reshape, Tensor, ToHostVec};
use grout::nemotron_decision::config::{DecisionConfig, QuantAlgo};
use grout::nemotron_decision::dequant::{fp8_row_host, fp8_to_f16, nvfp4_row_host, nvfp4_to_f16_order};
use grout::nemotron_decision::weights::{self, ArithMode, Checkpoint, LoadOptions, QuantFormat};
use std::sync::Arc;

/// The checkpoint (`GROUT_NEMO_MODEL`, default `../hf_models/nemotron_decision_8b_nvfp4`).
fn dir() -> std::path::PathBuf {
    grout::nemotron_decision::eval::model_dir()
}

fn setup() -> Option<Arc<Stream>> {
    if !&dir().join("model.safetensors").exists() {
        eprintln!("skipping: no checkpoint at {}", dir().display());
        return None;
    }
    match Context::device_count() {
        Ok(n) if n > 0 => Some(Context::new(0).ok()?.new_stream().ok()?),
        _ => {
            eprintln!("skipping: no CUDA device");
            None
        }
    }
}

fn up_u8(s: &Arc<Stream>, v: &[u8]) -> Result<Arc<Tensor<u8>>> {
    let n = v.len();
    let t = api::copy_host_vec_to_device(&Arc::new(v.to_vec())).sync_on(s)?;
    Ok(Arc::new(t.reshape(&[n]).map_err(|e| anyhow!("{e:?}"))?))
}

/// `base`'s bytes viewed as `T` with `shape`.
fn view<T: cutile::DType>(s: &Arc<Stream>, base: &Tensor<u8>, shape: &[usize]) -> Tensor<T> {
    let shape: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
    let strides = if shape.len() == 2 { vec![shape[1], 1] } else { vec![1] };
    unsafe { Tensor::borrow_raw_parts(base.device_pointer().cu_deviceptr(), s.context().clone(), shape, strides) }
}

fn rows_to_check(n: usize) -> Vec<usize> {
    let mut r: Vec<usize> = vec![0, n - 1];
    let mut x = 0x9e3779b9u32;
    for _ in 0..30 {
        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        r.push((x as usize) % n);
    }
    r
}

fn bits(v: &[f16]) -> Vec<u16> {
    v.iter().map(|h| h.to_bits()).collect()
}

#[test]
fn dequant_modules() -> Result<()> {
    let Some(s) = setup() else { return Ok(()) };
    let ck = Checkpoint::open(&dir())?;
    let cfg = DecisionConfig::load(&dir())?;
    let ctx = ExecutionContext::new(s.clone());
    let cases = [
        (20, "self_attn.q_proj"),
        (0, "self_attn.q_proj"),
        (20, "self_attn.k_proj"),
        (0, "self_attn.k_proj"),
        (20, "self_attn.o_proj"),
        (0, "self_attn.o_proj"),
        (20, "mlp.gate_proj"),
        (33, "mlp.gate_proj"),
        (20, "mlp.down_proj"),
        (33, "mlp.down_proj"),
        (4, "mlp.up_proj"),
    ];
    let mut kinds = std::collections::HashSet::new();
    for (l, sub) in cases {
        let module = format!("model.layers.{l}.{sub}");
        let algo = cfg.algo(l, sub)?;
        let w = ck.info(&format!("{module}.weight"))?.clone();
        let n = w.shape[0];
        let k = if algo == QuantAlgo::Nvfp4 { w.shape[1] * 2 } else { w.shape[1] };
        let fmt = ck.proj_format(&module, algo, n, k)?;
        kinds.insert((sub, algo));
        let wb = ck.bytes(&format!("{module}.weight"))?;
        let wd = up_u8(&s, wb)?;
        let rows = rows_to_check(n);
        match fmt {
            QuantFormat::Nvfp4 { weight_scale_2, .. } => {
                let sb = ck.bytes(&format!("{module}.weight_scale"))?;
                let sd = up_u8(&s, sb)?;
                let wt: Tensor<f4e2m1fnx2> = view(&s, &wd, &[n, k / 2]);
                let st: Tensor<f8e4m3fn> = view(&s, &sd, &[n, k / 16]);
                let mut eager_diff = 0usize;
                for scale_first in [false, true] {
                    let out = Arc::new(api::zeros::<f16>(&[n, k]).sync_on(&s)?);
                    nvfp4_to_f16_order(&ctx, &out, &wt, &st, weight_scale_2, scale_first)?;
                    let got = out.clone().to_host_vec().sync_on(&s)?;
                    for &r in &rows {
                        let want = nvfp4_row_host(&wb[r * k / 2..(r + 1) * k / 2], &sb[r * k / 16..(r + 1) * k / 16], weight_scale_2, scale_first);
                        let g = &got[r * k..(r + 1) * k];
                        if bits(g) != bits(&want) {
                            let j = (0..k).find(|&j| g[j].to_bits() != want[j].to_bits()).unwrap();
                            panic!("{module} (scale_first {scale_first}) row {r} col {j}: got {} want {}", g[j], want[j]);
                        }
                        if !scale_first {
                            let other = nvfp4_row_host(&wb[r * k / 2..(r + 1) * k / 2], &sb[r * k / 16..(r + 1) * k / 16], weight_scale_2, true);
                            eager_diff += want.iter().zip(&other).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                        }
                    }
                }
                eprintln!(
                    "{module}: NVFP4 [{n}, {k}] g2 {weight_scale_2:e}: {} rows bit-exact (both orders); plan vs eager order differ in {eager_diff} of {} values",
                    rows.len(),
                    rows.len() * k
                );
            }
            QuantFormat::Fp8 { weight_scale, .. } => {
                let wt: Tensor<f8e4m3fn> = view(&s, &wd, &[n, k]);
                let out = Arc::new(api::zeros::<f16>(&[n, k]).sync_on(&s)?);
                fp8_to_f16(&ctx, &out, &wt, weight_scale)?;
                let got = out.clone().to_host_vec().sync_on(&s)?;
                let mut f16_scale_diff = 0usize;
                for &r in &rows {
                    let want = fp8_row_host(&wb[r * k..(r + 1) * k], weight_scale);
                    let g = &got[r * k..(r + 1) * k];
                    if bits(g) != bits(&want) {
                        let j = (0..k).find(|&j| g[j].to_bits() != want[j].to_bits()).unwrap();
                        panic!("{module} row {r} col {j}: got {} want {}", g[j], want[j]);
                    }
                    // ModelOpt eager FP8 dequant to f16 rounds the scale first.
                    let ws16 = f16::from_f32(weight_scale).to_f32();
                    f16_scale_diff += wb[r * k..(r + 1) * k]
                        .iter()
                        .zip(&want)
                        .filter(|(b, w)| f16::from_f32(grout::nemotron_decision::dequant::e4m3_to_f32(**b) * ws16).to_bits() != w.to_bits())
                        .count();
                }
                eprintln!(
                    "{module}: FP8 [{n}, {k}] ws {weight_scale:e}: {} rows bit-exact; f16-rounded-scale variant differs in {f16_scale_diff} of {} values",
                    rows.len(),
                    rows.len() * k
                );
            }
            QuantFormat::Bf16 => unreachable!(),
        }
    }
    // One NVFP4 and one FP8 module of each kind.
    for sub in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj"] {
        assert!(kinds.contains(&(sub, QuantAlgo::Nvfp4)) && kinds.contains(&(sub, QuantAlgo::Fp8)), "{sub}");
    }
    Ok(())
}

/// Host decode of `module` row `r` with its checkpoint format.
fn host_row(ck: &Checkpoint, module: &str, fmt: QuantFormat, k: usize, r: usize) -> Result<Vec<f16>> {
    let wb = ck.bytes(&format!("{module}.weight"))?;
    Ok(match fmt {
        QuantFormat::Nvfp4 { weight_scale_2, .. } => {
            let sb = ck.bytes(&format!("{module}.weight_scale"))?;
            nvfp4_row_host(
                &wb[r * k / 2..(r + 1) * k / 2],
                &sb[r * k / 16..(r + 1) * k / 16],
                weight_scale_2,
                grout::nemotron_decision::dequant::NVFP4_SCALE_FIRST,
            )
        }
        QuantFormat::Fp8 { weight_scale, .. } => fp8_row_host(&wb[r * k..(r + 1) * k], weight_scale),
        QuantFormat::Bf16 => unreachable!(),
    })
}

#[test]
fn loader_fused_rows() -> Result<()> {
    let Some(s) = setup() else { return Ok(()) };
    let opts = LoadOptions { mode: ArithMode::DequantF16, layers: Some(19..23), embed_on_host: true, ..Default::default() };
    let w = weights::load_with(&dir(), &s, &opts)?;
    eprintln!("{}", w.stats.summary());
    eprint!("{}", w.format_table());
    let ck = Checkpoint::open(&dir())?;
    assert_eq!(w.layers.len(), 4);
    for lw in &w.layers {
        let l = lw.index;
        let lins = [(&lw.qkv, vec!["q", "k", "v"]), (&lw.o, vec!["o"]), (&lw.gate_up, vec!["gate", "up"]), (&lw.down, vec!["down"])];
        for (lin, names) in lins {
            assert_eq!(lin.parts.iter().map(|p| p.name).collect::<Vec<_>>(), names);
            assert_eq!(lin.parts.last().unwrap().rows.end, lin.n);
            // This checkpoint: one input group per fused Linear.
            assert_eq!(lin.input_groups().len(), 1, "layer {l}: {:?}", lin.input_groups());
            let host = lin.f16().expect("f16 weight").clone().to_host_vec().sync_on(&s)?;
            for p in &lin.parts {
                let sub = match p.name {
                    "q" | "k" | "v" | "o" => format!("self_attn.{}_proj", p.name),
                    n => format!("mlp.{n}_proj"),
                };
                let module = format!("model.layers.{l}.{sub}");
                let algo = w.cfg.algo(l, &sub)?;
                assert_eq!(p.format.algo(), algo, "{module}");
                assert_eq!(p.format, ck.proj_format(&module, algo, p.rows.len(), lin.k)?);
                let nr = p.rows.len();
                for r in [0, nr / 2 + 7, nr - 1] {
                    let want = host_row(&ck, &module, p.format, lin.k, r)?;
                    let fr = p.rows.start + r;
                    let got = &host[fr * lin.k..(fr + 1) * lin.k];
                    assert_eq!(bits(got), bits(&want), "{module} row {r} (fused row {fr})");
                }
            }
        }
        let n = lw.attn_norm.clone().to_host_vec().sync_on(&s)?;
        assert_eq!(n, ck.bf16_vec(&format!("model.layers.{l}.input_layernorm.weight"), 4096)?);
    }
    assert_eq!(w.layers[3].qkv.parts[0].format.label(), "fp8"); // layer 22 attention
    assert_eq!(w.layers[0].qkv.parts[0].format.label(), "nvfp4");
    // lm_head rows straight from the mmap.
    let lm = &w.lm_head;
    let r = lm.row_f32(100);
    let raw = ck.bytes("lm_head.weight")?;
    let b = &raw[100 * 4096 * 2..];
    assert_eq!(r[1].to_bits(), (u16::from_le_bytes([b[2], b[3]]) as u32) << 16);
    assert_eq!(lm.dot(100, &vec![1.0; 4096]), r.iter().sum::<f32>());
    Ok(())
}

/// The loader's separate NVFP4 scale pass (used when a checkpoint stores a
/// `weight_scale` after its weight) gives bit-identical weights to the
/// single in-file-order pass.
#[test]
fn loader_separate_scale_pass() -> Result<()> {
    let Some(s) = setup() else { return Ok(()) };
    let load = |separate| {
        let opts = LoadOptions { layers: Some(19..21), embed_on_host: true, separate_scale_pass: separate, ..Default::default() };
        weights::load_with(&dir(), &s, &opts)
    };
    let (a, b) = (load(false)?, load(true)?);
    for (la, lb) in a.layers.iter().zip(&b.layers) {
        for (x, y) in [(&la.qkv, &lb.qkv), (&la.o, &lb.o), (&la.gate_up, &lb.gate_up), (&la.down, &lb.down)] {
            let hx = x.f16().expect("f16 weight").clone().to_host_vec().sync_on(&s)?;
            let hy = y.f16().expect("f16 weight").clone().to_host_vec().sync_on(&s)?;
            assert!(bits(&hx) == bits(&hy), "layer {} {}: weights differ between load passes", la.index, x.parts[0].name);
        }
    }
    Ok(())
}

/// The P0 oracle's decoded weight rows (`quant_detail/weights.safetensors`:
/// rows {0, 1, 2, N/2, N-2, N-1} of l0 q / l0 down / l33 down (FP8) and l20
/// q / k / down (NVFP4)) vs the device dequant of the full checkpoint module,
/// bit-exact; also checks the dump's raw bytes are the checkpoint's.
#[test]
fn oracle_weight_rows() -> Result<()> {
    let p = &grout::nemotron_decision::eval::ref_dir().join("quant_detail/weights.safetensors");
    let Ok(bytes) = std::fs::read(p) else {
        eprintln!("skipping: no {}", p.display());
        return Ok(());
    };
    let Some(s) = setup() else { return Ok(()) };
    let st = safetensors::SafeTensors::deserialize(&bytes)?;
    let ck = Checkpoint::open(&dir())?;
    let cfg = DecisionConfig::load(&dir())?;
    let ctx = ExecutionContext::new(s.clone());
    let mut mods: Vec<String> = st.names().iter().filter_map(|n| n.strip_suffix(".deq_f16").map(str::to_string)).collect();
    mods.sort();
    for m in &mods {
        let (l, proj) = m.split_once('.').unwrap();
        let l: usize = l.trim_start_matches('l').parse()?;
        let sub = if proj.starts_with("down") || proj.starts_with("gate") || proj.starts_with("up") {
            format!("mlp.{proj}")
        } else {
            format!("self_attn.{proj}")
        };
        let module = format!("model.layers.{l}.{sub}");
        let algo = cfg.algo(l, &sub)?;
        let rows: Vec<usize> = st.tensor(&format!("{m}.rows"))?.data().chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap()) as usize).collect();
        let want = st.tensor(&format!("{m}.deq_f16"))?;
        let k = want.shape()[1];
        let want: Vec<u16> = want.data().chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        let wb = ck.bytes(&format!("{module}.weight"))?;
        let n = ck.info(&format!("{module}.weight"))?.shape[0];
        let fmt = ck.proj_format(&module, algo, n, k)?;
        let wd = up_u8(&s, wb)?;
        let out = Arc::new(api::zeros::<f16>(&[n, k]).sync_on(&s)?);
        match fmt {
            QuantFormat::Nvfp4 { weight_scale_2, .. } => {
                let raw = st.tensor(&format!("{m}.packed_u8"))?.data();
                for (i, &r) in rows.iter().enumerate() {
                    assert_eq!(&raw[i * k / 2..(i + 1) * k / 2], &wb[r * k / 2..(r + 1) * k / 2], "{m} raw row {r}");
                }
                let sd = up_u8(&s, ck.bytes(&format!("{module}.weight_scale"))?)?;
                let wt: Tensor<f4e2m1fnx2> = view(&s, &wd, &[n, k / 2]);
                let stt: Tensor<f8e4m3fn> = view(&s, &sd, &[n, k / 16]);
                nvfp4_to_f16_order(&ctx, &out, &wt, &stt, weight_scale_2, grout::nemotron_decision::dequant::NVFP4_SCALE_FIRST)?;
            }
            QuantFormat::Fp8 { weight_scale, .. } => {
                let raw = st.tensor(&format!("{m}.weight_e4m3_bits"))?.data();
                for (i, &r) in rows.iter().enumerate() {
                    assert_eq!(&raw[i * k..(i + 1) * k], &wb[r * k..(r + 1) * k], "{m} raw row {r}");
                }
                let wt: Tensor<f8e4m3fn> = view(&s, &wd, &[n, k]);
                fp8_to_f16(&ctx, &out, &wt, weight_scale)?;
            }
            QuantFormat::Bf16 => unreachable!(),
        }
        let got = out.clone().to_host_vec().sync_on(&s)?;
        let mut bad = 0;
        for (i, &r) in rows.iter().enumerate() {
            bad += (0..k).filter(|&j| got[r * k + j].to_bits() != want[i * k + j]).count();
        }
        eprintln!("oracle {m} ({}, [{n}, {k}]) rows {rows:?}: {bad} mismatches", fmt.label());
        assert_eq!(bad, 0, "{m}");
    }
    assert_eq!(mods.len(), 6);
    Ok(())
}
