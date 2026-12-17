//! `nemotron_decision::quant_emu` fake-quant kernels against the host
//! reference, bit-exact, on synthetic activations with the edge cases of the
//! contract: all-zero blocks, e4m3 scale underflow (block -> 0), e4m3
//! subnormal block scales, f16 subnormal inputs, exact E2M1 / e4m3 rounding
//! ties, scale and code saturation, signed zeros, and a row count that is
//! not a multiple of the kernel's row tile.
//!
//! Run under the GPU lock: `gpu-run -m "nemo quant emu test" -M 6 -- <test binary>`.

use anyhow::{Result, anyhow};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream};
use cutile::tensor::{Reshape, Tensor, ToHostVec};
use grout::nemotron_decision::dequant::{E2M1, e4m3_to_f32};
use grout::nemotron_decision::quant_emu::{
    ActQuant, fake_quant, fake_quant_fp8_host, fake_quant_nvfp4_host, fp8_value_host, nvfp4_block_host,
};
use std::sync::Arc;

fn gpu() -> Option<Arc<Stream>> {
    match Context::device_count() {
        Ok(n) if n > 0 => Some(Context::new(0).ok()?.new_stream().ok()?),
        _ => {
            eprintln!("skipping: no CUDA device");
            None
        }
    }
}

fn up(s: &Arc<Stream>, v: Vec<f16>, shape: &[usize]) -> Result<Arc<Tensor<f16>>> {
    let t = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?;
    Ok(Arc::new(t.reshape(shape).map_err(|e| anyhow!("{e:?}"))?))
}

fn lcg(seed: u32, n: usize) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2654435761).wrapping_add(12345);
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            (x >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
}

const K: usize = 4096;
const ROWS: usize = 37;

/// `[ROWS, K]` activations: rows of Gaussian-ish values at varying
/// magnitudes, then special blocks written over the first rows.
fn activations(gs: f32) -> Vec<f16> {
    let r = lcg(7, ROWS * K);
    let mut x: Vec<f32> = (0..ROWS * K)
        .map(|i| {
            let row = i / K;
            // Heavy-ish tails: cube some values; row magnitude 1e-3 .. 30.
            let mag = 10f32.powf(-3.0 + 4.5 * row as f32 / ROWS as f32);
            let v = r[i];
            mag * if i % 13 == 0 { v * v * v * 20.0 } else { v }
        })
        .collect();
    let blk = |x: &mut Vec<f32>, b: usize, vals: &[f32]| {
        for (j, v) in vals.iter().enumerate() {
            x[b * 16 + j] = *v;
        }
    };
    // Block 0: all zeros (incl. -0).
    blk(&mut x, 0, &[0.0, -0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0, 0.0, 0.0]);
    // Block 1: exact E2M1 ties with block scale = gs (amax = 6 * gs -> e4m3 1.0).
    let t = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, 0.0];
    blk(&mut x, 1, &t.map(|v| v * gs));
    // Block 2: tiny values -> e4m3 underflow -> whole block zero.
    blk(&mut x, 2, &[gs * 1e-4; 16]);
    // Block 3: e4m3 subnormal scale (amax / 6gs = 0.01).
    let v3: Vec<f32> = (0..16).map(|j| 0.06 * gs * (j as f32 - 7.5) / 7.5).collect();
    blk(&mut x, 3, &v3);
    // Block 4: saturating scale (amax / 6gs >> 448) and codes.
    let v4: Vec<f32> = (0..16).map(|j| if j == 3 { 6.0e4 } else { 448.0 * 6.0 * gs * (j as f32) / 4.0 }).collect();
    blk(&mut x, 4, &v4);
    // Block 5: f16 subnormal inputs.
    let v5: Vec<f32> = (0..16).map(|j| (j as f32 - 8.0) * 3.0e-7).collect();
    blk(&mut x, 5, &v5);
    // Block 6: e4m3 scale tie: amax / 6gs = 1.0625 (halfway 1.0 / 1.125).
    let mut v6 = [0.5 * gs; 16];
    v6[0] = 1.0625 * 6.0 * gs;
    blk(&mut x, 6, &v6);
    x.iter().map(|&v| f16::from_f32(v)).collect()
}

fn check(s: &Arc<Stream>, q: ActQuant, x: &[f16], want: &[f16]) -> Result<()> {
    let ctx = ExecutionContext::new(s.clone());
    let xd = up(s, x.to_vec(), &[ROWS, K])?;
    let out = up(s, vec![f16::NAN; ROWS * K], &[ROWS, K])?;
    fake_quant(&ctx, q, &xd, &out, ROWS)?;
    let got = out.clone().to_host_vec().sync_on(s)?;
    let mut bad = 0;
    for i in 0..ROWS * K {
        if got[i].to_bits() != want[i].to_bits() {
            if bad < 8 {
                eprintln!("{q:?}: [{}, {}] x {} got {} want {}", i / K, i % K, x[i], got[i], want[i]);
            }
            bad += 1;
        }
    }
    assert_eq!(bad, 0, "{q:?}: {bad} mismatches");
    Ok(())
}

#[test]
fn nvfp4_fake_quant_matches_host() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    // Power-of-two gs makes block 1 an exact tie set; the others are
    // checkpoint input scales (layers 33 qkv, 20 gate_up, 33 gate_up).
    for gs in [2f32.powi(-6), 0.016_555_06, 0.007_347_47, 0.179_687_5] {
        let x = activations(gs);
        let want = fake_quant_nvfp4_host(&x, K, gs);
        // Contract checks on the host reference itself.
        let b1: Vec<f32> = x[16..32].iter().map(|v| v.to_f32()).collect();
        if gs == 2f32.powi(-6) {
            let blk = nvfp4_block_host(&b1, gs);
            assert_eq!(e4m3_to_f32(blk.scale_e4m3), 1.0);
            let q: Vec<f32> = blk.codes.iter().map(|&c| E2M1[c as usize]).collect();
            assert_eq!(q, [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0, -0.0, -1.0, -1.0, -2.0, -2.0, -4.0, -4.0, 0.0]);
        }
        assert!(want[32..48].iter().all(|v| v.to_bits() == 0), "underflow block must be +0");
        assert!(want[0..16].iter().all(|v| v.to_bits() == 0), "zero block must be +0");
        check(&s, ActQuant::Nvfp4 { input_scale: gs }, &x, &want)?;
        let nz = want.iter().filter(|v| v.to_f32() != 0.0).count();
        eprintln!("nvfp4 gs {gs:e}: {} values bit-exact ({nz} nonzero)", want.len());
    }
    Ok(())
}

#[test]
fn fp8_fake_quant_matches_host() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    for is in [1.0f32, 0.029_854_912, 0.003_557_478, 0.179_687_5] {
        let mut x = activations(is);
        // e4m3 ties (with input_scale 1: scale = inv = 1) and saturation.
        let specials = [1.0625f32, 1.1875, -1.0625, 448.0, 464.0, 1000.0, -1000.0, 2f32.powi(-10), 3.0 * 2f32.powi(-10), -0.0];
        for (j, v) in specials.iter().enumerate() {
            x[K + j] = f16::from_f32(v * is);
        }
        let want = fake_quant_fp8_host(&x, is);
        if is == 1.0 {
            assert_eq!(fp8_value_host(1.0625, 1.0).1.to_f32(), 1.0);
            assert_eq!(fp8_value_host(1.1875, 1.0).1.to_f32(), 1.25);
            assert_eq!(fp8_value_host(1000.0, 1.0).1.to_f32(), 448.0);
            assert_eq!(fp8_value_host(2f32.powi(-10), 1.0).0, 0);
        }
        check(&s, ActQuant::Fp8 { input_scale: is }, &x, &want)?;
        eprintln!("fp8 input_scale {is:e}: {} values bit-exact", want.len());
    }
    Ok(())
}

// ---- P0 oracle (Gate 1a pieces) ---------------------------------------------------

fn vectors_path() -> std::path::PathBuf {
    std::env::var_os("NEMO_QUANT_VECTORS").map(Into::into).unwrap_or_else(|| {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/nemotron_decision/quant_vectors.json")
    })
}

use grout::nemotron_decision::quant_emu::nvfp4_block_host as block_host;
use std::path::Path;

/// One launch of `fake_quant` on a single row (padded with zeros to 256).
fn device_row(s: &Arc<Stream>, q: ActQuant, x: &[f16]) -> Result<Vec<f16>> {
    let k = x.len().next_multiple_of(256);
    let mut xv = x.to_vec();
    xv.resize(k, f16::from_f32(0.0));
    let ctx = ExecutionContext::new(s.clone());
    let xd = up(s, xv, &[1, k])?;
    let out = up(s, vec![f16::NAN; k], &[1, k])?;
    fake_quant(&ctx, q, &xd, &out, 1)?;
    let got = out.clone().to_host_vec().sync_on(s)?;
    Ok(got[..x.len()].to_vec())
}

/// `testdata/nemotron_decision/quant_vectors.json` (agent Q's frozen edge
/// cases): codes, block scales and outputs, host and device, bit-exact.
/// Skips if the file is absent (set `NEMO_QUANT_VECTORS` to point at it).
#[test]
fn oracle_quant_vectors() -> Result<()> {
    let p = vectors_path();
    let Ok(text) = std::fs::read_to_string(&p) else {
        eprintln!("skipping: no {}", p.display());
        return Ok(());
    };
    let Some(s) = gpu() else { return Ok(()) };
    let v: serde_json::Value = serde_json::from_str(&text)?;
    let u = |c: &serde_json::Value, k: &str| -> Vec<u64> {
        c[k].as_array().map(|a| a.iter().map(|x| x.as_u64().unwrap()).collect()).unwrap_or_default()
    };
    let mut n = 0;
    for c in v["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let is = f32::from_bits(c["input_scale_bits"].as_u64().unwrap() as u32);
        let x: Vec<f16> = u(c, "x_f16_bits").iter().map(|&b| f16::from_bits(b as u16)).collect();
        let want: Vec<u16> = u(c, "xq_f16_bits").iter().map(|&b| b as u16).collect();
        match c["fmt"].as_str().unwrap() {
            "NVFP4" => {
                let codes = u(c, "codes");
                let scales = u(c, "block_scale_e4m3_bits");
                for (b, blk) in x.chunks(16).enumerate() {
                    let xf: Vec<f32> = blk.iter().map(|h| h.to_f32()).collect();
                    let hb = block_host(&xf, is);
                    assert_eq!(hb.scale_e4m3 as u64, scales[b], "{name} block {b} scale");
                    for j in 0..16 {
                        assert_eq!(hb.codes[j] as u64, codes[b * 16 + j], "{name} [{}] code", b * 16 + j);
                        assert_eq!(hb.y[j].to_bits(), want[b * 16 + j], "{name} [{}] host xq", b * 16 + j);
                    }
                }
                let got = device_row(&s, ActQuant::Nvfp4 { input_scale: is }, &x)?;
                assert_eq!(got.iter().map(|h| h.to_bits()).collect::<Vec<_>>(), want, "{name} device");
            }
            "FP8" => {
                let codes = u(c, "codes_e4m3_bits");
                for (j, h) in x.iter().enumerate() {
                    let (code, y) = fp8_value_host(h.to_f32(), is);
                    assert_eq!(code as u64, codes[j], "{name} [{j}] code (x {h})");
                    assert_eq!(y.to_bits(), want[j], "{name} [{j}] host xq");
                }
                let got = device_row(&s, ActQuant::Fp8 { input_scale: is }, &x)?;
                assert_eq!(got.iter().map(|h| h.to_bits()).collect::<Vec<_>>(), want, "{name} device");
            }
            f => panic!("unknown fmt {f}"),
        }
        n += 1;
    }
    eprintln!("quant_vectors: {n} cases bit-exact (codes, block scales, host + device outputs)");
    Ok(())
}

/// Real activations from the oracle (`quant_detail/card_example_emulated`,
/// T = 132, layers 0 (FP8) and 20 (NVFP4)): device fake-quant of `x16` vs the
/// oracle's `xq16`, host codes / block scales vs `act_codes*`.
#[test]
fn oracle_card_activations() -> Result<()> {
    let p = Path::new("/home/jason/src/hf_models/nemotron_decision_ref/quant_detail/card_example_emulated.safetensors");
    let Ok(bytes) = std::fs::read(p) else {
        eprintln!("skipping: no {}", p.display());
        return Ok(());
    };
    let Some(s) = gpu() else { return Ok(()) };
    let st = safetensors::SafeTensors::deserialize(&bytes)?;
    let f32s = |name: &str| -> Result<(Vec<f32>, Vec<usize>)> {
        let t = st.tensor(name)?;
        Ok((t.data().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(), t.shape().to_vec()))
    };
    let mut modules: Vec<String> =
        st.names().iter().filter_map(|n| n.strip_suffix(".xq16").map(str::to_string)).collect();
    modules.sort();
    let ctx = ExecutionContext::new(s.clone());
    for m in &modules {
        let (x, shape) = f32s(&format!("{m}.x16"))?;
        let (xq, _) = f32s(&format!("{m}.xq16"))?;
        let is = f32s(&format!("{m}.input_scale"))?.0[0];
        let (rows, k) = (shape[0], shape[1]);
        let x16: Vec<f16> = x.iter().map(|&v| f16::from_f32(v)).collect();
        assert!(x16.iter().zip(&x).all(|(h, v)| h.to_f32() == *v || v.is_nan()), "{m}: x16 not f16-exact");
        let nvfp4 = st.names().iter().any(|n| *n == format!("{m}.act_codes"));
        let q = if nvfp4 { ActQuant::Nvfp4 { input_scale: is } } else { ActQuant::Fp8 { input_scale: is } };
        let xd = up(&s, x16.clone(), &[rows, k])?;
        let out = up(&s, vec![f16::NAN; rows * k], &[rows, k])?;
        fake_quant(&ctx, q, &xd, &out, rows)?;
        let got = out.clone().to_host_vec().sync_on(&s)?;
        let bad = got.iter().zip(&xq).filter(|(g, w)| g.to_bits() != f16::from_f32(**w).to_bits()).count();
        // Host codes / scales.
        let mut code_bad = 0usize;
        let mut scale_bad = 0usize;
        if nvfp4 {
            let codes = st.tensor(&format!("{m}.act_codes"))?.data().to_vec();
            let scales = st.tensor(&format!("{m}.act_block_scale_e4m3_bits"))?.data().to_vec();
            let mut buf = [0f32; 16];
            for (b, blk) in x16.chunks_exact(16).enumerate() {
                for (o, h) in buf.iter_mut().zip(blk) {
                    *o = h.to_f32();
                }
                let hb = block_host(&buf, is);
                scale_bad += (hb.scale_e4m3 != scales[b]) as usize;
                code_bad += hb.codes.iter().zip(&codes[b * 16..b * 16 + 16]).filter(|(a, b)| a != b).count();
            }
        } else {
            let codes = st.tensor(&format!("{m}.act_codes_e4m3_bits"))?.data().to_vec();
            code_bad = x16.iter().zip(&codes).filter(|(h, c)| fp8_value_host(h.to_f32(), is).0 != **c).count();
        }
        eprintln!(
            "{m}: {} [{rows}, {k}] input_scale {is:e}: xq mismatches {bad}, code mismatches {code_bad}, block-scale mismatches {scale_bad}",
            if nvfp4 { "NVFP4" } else { "FP8" }
        );
        assert_eq!((bad, code_bad, scale_bad), (0, 0, 0), "{m}");
    }
    assert!(modules.len() >= 14, "expected layer 0 and 20 projections, got {modules:?}");
    Ok(())
}
