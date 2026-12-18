//! `grout::dense_fp4` (PLAN_NEMOTRON_DECISION §3 P4, Gate 4 kernel level):
//! - the NVFP4 / FP8 activation quantizers produce bit-exact codes and block
//!   scales vs `nemotron_decision::quant_emu`'s host reference (synthetic edge
//!   cases, `testdata/nemotron_decision/quant_vectors.json`, and the P0
//!   oracle's real layer 0 / 20 activations);
//! - the NVFP4 / FP8 GEMMs equal the f16 cuBLAS GEMM (`gemm_f16_f32out`,
//!   f32 accumulate) on the identical dequantized operands within
//!   accumulation-order noise (rel-L2 <= 2e-5), on synthetic data with tails
//!   (M % tile != 0), zero blocks, saturated codes/scales, strided output and
//!   the accumulate (beta = 1) epilogue, and on real checkpoint weights
//!   (layer 20 NVFP4, layer 0 FP8) with real activations; plus the
//!   difference to the contract-emulated GEMM (f16-rounded operands) and to
//!   the oracle's projection outputs.
//!
//! Run under the GPU lock:
//! `gpu-run -m "nemo fp4 gemm test" -M 8 -- <test binary> --test-threads 1`.

use anyhow::{Result, anyhow};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream, f4e2m1fnx2, f8e4m3fn};
use cutile::tensor::{Reshape, Tensor, ToHostVec};
use grout::dense_fp4::{self, Fp8Weight, Nvfp4Weight};
use grout::nemotron_decision::dequant::{E2M1, e4m3_to_f32};
use grout::nemotron_decision::quant_emu::{fp8_value_host, nvfp4_block_host};
use std::path::Path;
use std::sync::Arc;

/// The checkpoint file (`GROUT_NEMO_MODEL`) and the oracle's card capture (`GROUT_NEMO_REF`).
fn ckpt() -> std::path::PathBuf {
    grout::nemotron_decision::eval::model_dir().join("model.safetensors")
}
fn card() -> std::path::PathBuf {
    grout::nemotron_decision::eval::ref_dir().join("quant_detail/card_pipeline_emulated.safetensors")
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

fn up<T: cutile::DType>(s: &Arc<Stream>, v: Vec<T>, shape: &[usize]) -> Result<Arc<Tensor<T>>> {
    let t = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?;
    Ok(Arc::new(t.reshape(shape).map_err(|e| anyhow!("{e:?}"))?))
}

/// `base`'s bytes viewed as `T` `[rows, cols]` (contiguous).
fn as_t<T: cutile::DType>(s: &Arc<Stream>, base: &Tensor<u8>, rows: usize, cols: usize) -> Tensor<T> {
    unsafe {
        Tensor::borrow_raw_parts(
            base.device_pointer().cu_deviceptr(),
            s.context().clone(),
            vec![rows as i32, cols as i32],
            vec![cols as i32, 1],
        )
    }
}

fn dptr<T: cutile::DType>(t: &Tensor<T>) -> u64 {
    t.device_pointer().cu_deviceptr()
}

fn host<T: cutile::DType + Default + Clone>(s: &Arc<Stream>, t: &Arc<Tensor<T>>) -> Result<Vec<T>> {
    Ok(t.clone().to_host_vec().sync_on(s)?)
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
}

fn rel_l2(got: &[f32], want: &[f32]) -> (f64, f64) {
    let (mut num, mut den, mut maxabs) = (0f64, 0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        let d = (*g as f64) - (*w as f64);
        num += d * d;
        den += (*w as f64) * (*w as f64);
        maxabs = maxabs.max(d.abs());
    }
    ((num / den.max(1e-300)).sqrt(), maxabs)
}

/// Device NVFP4 quantization of f16 `x [m, k]`: (codes one per element with
/// the sign in bit 3, block scale bytes).
fn device_quant_nvfp4(s: &Arc<Stream>, x: &[f16], m: usize, k: usize, is: f32, f32_input: bool) -> Result<(Vec<u8>, Vec<u8>)> {
    let ctx = ExecutionContext::new(s.clone());
    let cb = up(s, vec![0xAAu8; m * k / 2], &[m * k / 2])?;
    let sb = up(s, vec![0xAAu8; m * k / 16], &[m * k / 16])?;
    let codes = as_t::<f4e2m1fnx2>(s, &cb, m, k / 2);
    let scales = as_t::<f8e4m3fn>(s, &sb, m, k / 16);
    if f32_input {
        let xd = up(s, x.iter().map(|h| h.to_f32()).collect::<Vec<f32>>(), &[m, k])?;
        dense_fp4::quantize_nvfp4_f32(&ctx, &xd, is, &codes, &scales)?;
    } else {
        let xd = up(s, x.to_vec(), &[m, k])?;
        dense_fp4::quantize_nvfp4(&ctx, &xd, is, &codes, &scales)?;
    }
    let cbh = host(s, &cb)?;
    let mut c = Vec::with_capacity(m * k);
    for b in cbh {
        c.push(b & 0xF);
        c.push(b >> 4);
    }
    Ok((c, host(s, &sb)?))
}

/// Host reference (quant_emu) codes and scales.
fn host_quant_nvfp4(x: &[f16], is: f32) -> (Vec<u8>, Vec<u8>) {
    let mut c = Vec::with_capacity(x.len());
    let mut sc = Vec::with_capacity(x.len() / 16);
    let mut buf = [0f32; 16];
    for blk in x.chunks_exact(16) {
        for (o, h) in buf.iter_mut().zip(blk) {
            *o = h.to_f32();
        }
        let b = nvfp4_block_host(&buf, is);
        sc.push(b.scale_e4m3);
        c.extend_from_slice(&b.codes);
    }
    (c, sc)
}

fn count_diff(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

/// Synthetic `[rows, k]` activations with the contract's edge-case blocks.
fn activations(rows: usize, k: usize, gs: f32, seed: u64) -> Vec<f16> {
    let mut r = Rng(seed);
    let mut x: Vec<f32> = (0..rows * k)
        .map(|i| {
            let row = i / k;
            let mag = 10f32.powf(-3.0 + 4.5 * row as f32 / rows as f32);
            let v = r.unit();
            mag * if i % 13 == 0 { v * v * v * 20.0 } else { v }
        })
        .collect();
    let mut blk = |b: usize, vals: &[f32]| {
        for (j, v) in vals.iter().enumerate() {
            x[b * 16 + j] = *v;
        }
    };
    blk(0, &[0.0, -0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.0, 0.0, 0.0]);
    let t = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, -0.01];
    blk(1, &t.map(|v| v * gs));
    blk(2, &[gs * 1e-4; 16]);
    blk(3, &(0..16).map(|j| 0.06 * gs * (j as f32 - 7.5) / 7.5).collect::<Vec<_>>());
    blk(4, &(0..16).map(|j| if j == 3 { 6.0e4 } else { 448.0 * 6.0 * gs * (j as f32) / 4.0 }).collect::<Vec<_>>());
    blk(5, &(0..16).map(|j| (j as f32 - 8.0) * 3.0e-7).collect::<Vec<_>>());
    let mut v6 = [0.5 * gs; 16];
    v6[0] = 1.0625 * 6.0 * gs;
    blk(6, &v6);
    x.iter().map(|&v| f16::from_f32(v)).collect()
}

#[test]
fn nvfp4_quantizer_matches_quant_emu() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let (rows, k) = (37usize, 4096usize);
    for gs in [2f32.powi(-6), 0.016_555_06, 0.007_347_47, 0.179_687_5] {
        let x = activations(rows, k, gs, 7);
        let (hc, hs) = host_quant_nvfp4(&x, gs);
        for f32_input in [false, true] {
            let (dc, ds) = device_quant_nvfp4(&s, &x, rows, k, gs, f32_input)?;
            let (bc, bs) = (count_diff(&dc, &hc), count_diff(&ds, &hs));
            if bc + bs > 0 {
                for i in (0..dc.len()).filter(|&i| dc[i] != hc[i]).take(8) {
                    eprintln!("gs {gs}: [{}, {}] x {} code dev {} host {} (scale dev {:#x} host {:#x})", i / k, i % k, x[i], dc[i], hc[i], ds[i / 16], hs[i / 16]);
                }
            }
            assert_eq!((bc, bs), (0, 0), "gs {gs} f32_input {f32_input}: code / scale mismatches");
        }
        eprintln!("nvfp4 quantizer gs {gs:e}: {} codes + {} scales bit-exact (f16 and f32 inputs)", hc.len(), hs.len());
    }
    Ok(())
}

#[test]
fn fp8_quantizer_matches_quant_emu() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let (rows, k) = (37usize, 4096usize);
    let ctx = ExecutionContext::new(s.clone());
    for is in [1.0f32, 0.029_854_912, 0.003_557_478, 21.0] {
        let mut x = activations(rows, k, is, 9);
        let specials = [1.0625f32, 1.1875, -1.0625, 448.0, 464.0, 1000.0, -1000.0, 2f32.powi(-10), 3.0 * 2f32.powi(-10), -0.0];
        for (j, v) in specials.iter().enumerate() {
            x[k + j] = f16::from_f32(v * is);
        }
        let want: Vec<u8> = x.iter().map(|h| fp8_value_host(h.to_f32(), is).0).collect();
        let xd = up(&s, x.clone(), &[rows, k])?;
        let cb = up(&s, vec![0xAAu8; rows * k], &[rows * k])?;
        dense_fp4::quantize_fp8(&ctx, &xd, is, &as_t::<f8e4m3fn>(&s, &cb, rows, k))?;
        let got = host(&s, &cb)?;
        assert_eq!(count_diff(&got, &want), 0, "input_scale {is}");
    }
    Ok(())
}

/// `testdata/nemotron_decision/quant_vectors.json` NVFP4 / FP8 cases (padded
/// with zero blocks to a multiple of `QBK`): codes and scales bit-exact.
#[test]
fn quantizers_oracle_vectors() -> Result<()> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/nemotron_decision/quant_vectors.json");
    let Ok(text) = std::fs::read_to_string(&p) else {
        eprintln!("skipping: no {}", p.display());
        return Ok(());
    };
    let Some(s) = gpu() else { return Ok(()) };
    let ctx = ExecutionContext::new(s.clone());
    let v: serde_json::Value = serde_json::from_str(&text)?;
    let u = |c: &serde_json::Value, k: &str| -> Vec<u64> {
        c[k].as_array().map(|a| a.iter().map(|x| x.as_u64().unwrap()).collect()).unwrap_or_default()
    };
    let mut n = 0;
    for c in v["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let is = f32::from_bits(c["input_scale_bits"].as_u64().unwrap() as u32);
        let mut x: Vec<f16> = u(c, "x_f16_bits").iter().map(|&b| f16::from_bits(b as u16)).collect();
        let len = x.len();
        let k = len.next_multiple_of(dense_fp4::QBK);
        x.resize(k, f16::from_f32(0.0));
        match c["fmt"].as_str().unwrap() {
            "NVFP4" => {
                let (dc, ds) = device_quant_nvfp4(&s, &x, 1, k, is, false)?;
                let codes: Vec<u8> = u(c, "codes").iter().map(|&v| v as u8).collect();
                let scales: Vec<u8> = u(c, "block_scale_e4m3_bits").iter().map(|&v| v as u8).collect();
                assert_eq!(&dc[..len], &codes[..], "{name} codes");
                assert_eq!(&ds[..len / 16], &scales[..], "{name} scales");
            }
            "FP8" => {
                let xd = up(&s, x.clone(), &[1, k])?;
                let cb = up(&s, vec![0xAAu8; k], &[k])?;
                dense_fp4::quantize_fp8(&ctx, &xd, is, &as_t::<f8e4m3fn>(&s, &cb, 1, k))?;
                let got = host(&s, &cb)?;
                let codes: Vec<u8> = u(c, "codes_e4m3_bits").iter().map(|&v| v as u8).collect();
                assert_eq!(&got[..len], &codes[..], "{name} codes");
            }
            f => panic!("unknown fmt {f}"),
        }
        n += 1;
    }
    eprintln!("quant_vectors: {n} cases bit-exact");
    Ok(())
}

// ---- GEMMs --------------------------------------------------------------------

/// Random NVFP4 operand `[rows, k]`: (packed bytes, scale bytes). Block
/// `zero_every`-th scales are 0, a few blocks are saturated (codes ±6, scale 448).
fn rand_nvfp4(r: &mut Rng, rows: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    let packed: Vec<u8> = (0..rows * k / 2).map(|_| r.next() as u8).collect();
    let mut sc: Vec<u8> = (0..rows * k / 16).map(|_| 0x28 + (r.next() % 40) as u8).collect();
    let mut packed = packed;
    for b in 0..rows * k / 16 {
        match r.next() % 17 {
            0 => sc[b] = 0,
            1 => {
                sc[b] = 0x7e; // 448
                for j in 0..8 {
                    packed[b * 8 + j] = if r.next() % 2 == 0 { 0x77 } else { 0xff };
                }
            }
            2 => sc[b] = 0x01 + (r.next() % 7) as u8, // e4m3 subnormal
            _ => {}
        }
    }
    (packed, sc)
}

/// `f16(code * e4m3(scale) * g)` for every element (exact when `g` is a
/// power of two and the result is in f16 range).
fn deq_nvfp4(packed: &[u8], sc: &[u8], k: usize, g: f32) -> Vec<f16> {
    let mut out = Vec::with_capacity(packed.len() * 2);
    for (i, b) in packed.iter().enumerate() {
        let s = e4m3_to_f32(sc[i * 2 / 16]);
        let _ = k;
        out.push(f16::from_f32(E2M1[(b & 0xF) as usize] * s * g));
        out.push(f16::from_f32(E2M1[(b >> 4) as usize] * s * g));
    }
    out
}

struct Nv {
    _cb: Arc<Tensor<u8>>,
    _sb: Arc<Tensor<u8>>,
    codes: Tensor<f4e2m1fnx2>,
    scales: Tensor<f8e4m3fn>,
}

fn up_nvfp4(s: &Arc<Stream>, packed: &[u8], sc: &[u8], rows: usize, k: usize) -> Result<Nv> {
    let cb = up(s, packed.to_vec(), &[packed.len()])?;
    let sb = up(s, sc.to_vec(), &[sc.len()])?;
    let codes = as_t(s, &cb, rows, k / 2);
    let scales = as_t(s, &sb, rows, k / 16);
    Ok(Nv { _cb: cb, _sb: sb, codes, scales })
}

impl Nv {
    fn weight(&self, s: &Arc<Stream>, n: usize, k: usize) -> Nvfp4Weight {
        Nvfp4Weight { codes: as_t(s, &self._cb, n, k / 2), scales: as_t(s, &self._sb, n, k / 16), n, k }
    }
}

/// cuBLAS f16 reference `[m, n] = x16 · w16ᵀ` (f32), times `alpha`.
fn cublas_ref(s: &Arc<Stream>, w16: &[f16], x16: &[f16], m: usize, n: usize, k: usize, alpha: f32) -> Result<Vec<f32>> {
    let ctx = ExecutionContext::new(s.clone());
    let wd = up(s, w16.to_vec(), &[n, k])?;
    let xd = up(s, x16.to_vec(), &[m, k])?;
    let od = up(s, vec![0f32; m * n], &[m, n])?;
    unsafe { dense_fp4::cublas_f16_f32out(&ctx, dptr(&wd), dptr(&xd), dptr(&od), n, m, k, n)? };
    Ok(host(s, &od)?.iter().map(|v| v * alpha).collect())
}

#[test]
fn nvfp4_gemm_synthetic() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let ctx = ExecutionContext::new(s.clone());
    let (n, k) = (384usize, 1024usize);
    let mut r = Rng(0x1234_5678_9abc);
    let (wp, wsc) = rand_nvfp4(&mut r, n, k);
    let ws2 = 2f32.powi(-3);
    let w16 = deq_nvfp4(&wp, &wsc, k, ws2);
    let wn = up_nvfp4(&s, &wp, &wsc, n, k)?;
    for m in [1usize, 37, 128, 200, 333] {
        let (xp, xsc) = rand_nvfp4(&mut r, m, k);
        let is = 2f32.powi(-4);
        let x16 = deq_nvfp4(&xp, &xsc, k, is);
        let xn = up_nvfp4(&s, &xp, &xsc, m, k)?;
        let want = cublas_ref(&s, &w16, &x16, m, n, k, 1.0)?;
        let w = wn.weight(&s, n, k);
        // Plain store.
        let od = up(&s, vec![f32::NAN; m * n], &[m, n])?;
        dense_fp4::gemm_nvfp4(&ctx, &od, &xn.codes, &xn.scales, &w, is * ws2, false)?;
        let got = host(&s, &od)?;
        let (rl, ma) = rel_l2(&got, &want);
        eprintln!("nvfp4 gemm m {m}: rel-L2 {rl:.2e} max abs {ma:.2e}");
        assert!(rl <= 2e-5 && got.iter().all(|v| v.is_finite()), "m {m}: rel-L2 {rl}");
        // Accumulate into a prefilled, strided output (ldc = n + 64, column offset 32).
        let ldc = n + 64;
        let prev: Vec<f32> = (0..m * ldc).map(|_| r.unit() * 100.0).collect();
        let ob = up(&s, prev.clone(), &[m * ldc])?;
        let ov: Tensor<f32> = unsafe {
            Tensor::borrow_raw_parts(dptr(&ob) + 32 * 4, s.context().clone(), vec![m as i32, n as i32], vec![ldc as i32, 1])
        };
        dense_fp4::gemm_nvfp4(&ctx, &ov, &xn.codes, &xn.scales, &w, is * ws2, true)?;
        let got = host(&s, &ob)?;
        let mut acc_got = Vec::new();
        let mut acc_want = Vec::new();
        for i in 0..m {
            for j in 0..ldc {
                let g = got[i * ldc + j];
                if j < 32 || j >= 32 + n {
                    assert_eq!(g.to_bits(), prev[i * ldc + j].to_bits(), "untouched column [{i}, {j}]");
                } else {
                    acc_got.push(g - prev[i * ldc + j]);
                    acc_want.push(want[i * n + j - 32]);
                }
            }
        }
        let (rl2, _) = rel_l2(&acc_got, &acc_want);
        eprintln!("nvfp4 gemm acc m {m}: rel-L2 {rl2:.2e} (incl. prev rounding)");
        assert!(rl2 <= 1e-4, "acc m {m}: rel-L2 {rl2}");
    }
    Ok(())
}

#[test]
fn fp8_gemm_synthetic() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let ctx = ExecutionContext::new(s.clone());
    let (n, k) = (256usize, 1024usize);
    let mut r = Rng(0x55aa_1234);
    let rand_e4m3 = |r: &mut Rng, len: usize| -> Vec<u8> {
        (0..len)
            .map(|i| {
                let b = r.next() as u8;
                let b = if b & 0x7f == 0x7f { b & 0xfe } else { b };
                if i % 97 == 0 { 0x7e | (b & 0x80) } else { b } // saturated 448
            })
            .collect()
    };
    let wc = rand_e4m3(&mut r, n * k);
    let w16: Vec<f16> = wc.iter().map(|&b| f16::from_f32(e4m3_to_f32(b))).collect();
    let wb = up(&s, wc.clone(), &[n * k])?;
    let w = Fp8Weight { codes: as_t(&s, &wb, n, k), n, k };
    for m in [1usize, 77, 128, 300] {
        let xc = rand_e4m3(&mut r, m * k);
        let x16: Vec<f16> = xc.iter().map(|&b| f16::from_f32(e4m3_to_f32(b))).collect();
        let xb = up(&s, xc, &[m * k])?;
        let want = cublas_ref(&s, &w16, &x16, m, n, k, 0.25)?;
        let od = up(&s, vec![f32::NAN; m * n], &[m, n])?;
        dense_fp4::gemm_fp8(&ctx, &od, &as_t(&s, &xb, m, k), &w, 0.25, false)?;
        let got = host(&s, &od)?;
        let (rl, ma) = rel_l2(&got, &want);
        eprintln!("fp8 gemm m {m}: rel-L2 {rl:.2e} max abs {ma:.2e}");
        assert!(rl <= 2e-5, "m {m}: rel-L2 {rl}");
        let prev: Vec<f32> = (0..m * n).map(|_| r.unit()).collect();
        let ob = up(&s, prev.clone(), &[m, n])?;
        dense_fp4::gemm_fp8(&ctx, &ob, &as_t(&s, &xb, m, k), &w, 0.25, true)?;
        let got = host(&s, &ob)?;
        let d: Vec<f32> = got.iter().zip(&prev).map(|(g, p)| g - p).collect();
        let (rl2, _) = rel_l2(&d, &want);
        assert!(rl2 <= 1e-4, "acc m {m}: rel-L2 {rl2}");
    }
    Ok(())
}

// ---- Real checkpoint weights + oracle activations -------------------------------

fn f32_vec(t: &safetensors::tensor::TensorView) -> Vec<f32> {
    t.data().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

/// Layer 20 (NVFP4) q/k/v/o/gate/up/down with the oracle's real T = 132
/// activations: native quantizer codes/scales vs the oracle; native GEMM vs
/// cuBLAS on the identical (exact) operands, vs the contract-emulated f16
/// GEMM, and vs the oracle's `y`.
#[test]
fn nvfp4_gemm_real_layer20() -> Result<()> {
    let (Ok(ck), Ok(card)) = (std::fs::File::open(ckpt()), std::fs::read(card())) else {
        eprintln!("skipping: no checkpoint / oracle dump");
        return Ok(());
    };
    let Some(s) = gpu() else { return Ok(()) };
    let ctx = ExecutionContext::new(s.clone());
    let mm = unsafe { memmap2::Mmap::map(&ck)? };
    let st = safetensors::SafeTensors::deserialize(&mm)?;
    let cd = safetensors::SafeTensors::deserialize(&card)?;
    for m in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"] {
        let p = format!("model.layers.20.{m}");
        let wt = st.tensor(&format!("{p}.weight"))?;
        let (n, k) = (wt.shape()[0], wt.shape()[1] * 2);
        let wp = wt.data().to_vec();
        let wsc = st.tensor(&format!("{p}.weight_scale"))?.data().to_vec();
        let ws2 = f32_vec(&st.tensor(&format!("{p}.weight_scale_2"))?)[0];
        let is = f32_vec(&st.tensor(&format!("{p}.input_scale"))?)[0];
        let is_oracle = f32_vec(&cd.tensor(&format!("{p}.input_scale"))?)[0];
        assert_eq!(is.to_bits(), is_oracle.to_bits(), "{p} input_scale");
        let x: Vec<f32> = f32_vec(&cd.tensor(&format!("{p}.x16"))?);
        let xq: Vec<f32> = f32_vec(&cd.tensor(&format!("{p}.xq16"))?);
        let y_or: Vec<f32> = f32_vec(&cd.tensor(&format!("{p}.y"))?);
        let rows = x.len() / k;
        let x16: Vec<f16> = x.iter().map(|&v| f16::from_f32(v)).collect();

        // Quantizer vs oracle codes / scales.
        let (dc, ds) = device_quant_nvfp4(&s, &x16, rows, k, is, false)?;
        let oc = cd.tensor(&format!("{p}.act_codes"))?.data().to_vec();
        let os = cd.tensor(&format!("{p}.act_block_scale_e4m3_bits"))?.data().to_vec();
        let (bc, bs) = (count_diff(&dc, &oc), count_diff(&ds, &os));

        // Native GEMM.
        let wn = up_nvfp4(&s, &wp, &wsc, n, k)?;
        let w = wn.weight(&s, n, k);
        let mut packed = vec![0u8; rows * k / 2];
        for (i, pb) in packed.iter_mut().enumerate() {
            *pb = dc[2 * i] | (dc[2 * i + 1] << 4);
        }
        let xn = up_nvfp4(&s, &packed, &ds, rows, k)?;
        let od = up(&s, vec![f32::NAN; rows * n], &[rows, n])?;
        let alpha = is * ws2;
        dense_fp4::gemm_nvfp4(&ctx, &od, &xn.codes, &xn.scales, &w, alpha, false)?;
        let got = host(&s, &od)?;

        // (a) identical operands: f16(code * S) both sides (exact), alpha after.
        let want_exact = cublas_ref(&s, &deq_nvfp4(&wp, &wsc, k, 1.0), &deq_nvfp4(&packed, &ds, k, 1.0), rows, n, k, alpha)?;
        let (rl_exact, _) = rel_l2(&got, &want_exact);
        // (b) contract-emulated f16 GEMM: f16(code*S*ws2) weights, oracle xq16.
        let xq16: Vec<f16> = xq.iter().map(|&v| f16::from_f32(v)).collect();
        let want_emu = cublas_ref(&s, &deq_nvfp4(&wp, &wsc, k, ws2), &xq16, rows, n, k, 1.0)?;
        let (rl_emu, _) = rel_l2(&got, &want_emu);
        let (rl_or, _) = rel_l2(&got, &y_or);
        let (rl_emu_or, _) = rel_l2(&want_emu, &y_or);
        eprintln!(
            "{p} [{rows}x{k}] -> {n}: codes/scales mismatches {bc}/{bs}; rel-L2 native vs exact-operand cuBLAS {rl_exact:.2e}, vs emulated f16 {rl_emu:.2e}, vs oracle y {rl_or:.2e} (emulated f16 vs oracle y {rl_emu_or:.2e})"
        );
        assert_eq!((bc, bs), (0, 0), "{p}: quantizer differs from the oracle");
        assert!(rl_exact <= 2e-5, "{p}: rel-L2 vs exact-operand cuBLAS {rl_exact}");
        assert!(rl_emu <= 2e-3 && rl_or <= 2e-3, "{p}: native vs emulated {rl_emu} / oracle {rl_or}");
    }
    Ok(())
}

/// Layer 0 (FP8) projections with the oracle's real activations.
#[test]
fn fp8_gemm_real_layer0() -> Result<()> {
    let (Ok(ck), Ok(card)) = (std::fs::File::open(ckpt()), std::fs::read(card())) else {
        eprintln!("skipping: no checkpoint / oracle dump");
        return Ok(());
    };
    let Some(s) = gpu() else { return Ok(()) };
    let ctx = ExecutionContext::new(s.clone());
    let mm = unsafe { memmap2::Mmap::map(&ck)? };
    let st = safetensors::SafeTensors::deserialize(&mm)?;
    let cd = safetensors::SafeTensors::deserialize(&card)?;
    for m in ["self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj"] {
        let p = format!("model.layers.0.{m}");
        let wt = st.tensor(&format!("{p}.weight"))?;
        let (n, k) = (wt.shape()[0], wt.shape()[1]);
        let wc = wt.data().to_vec();
        let wsc = f32_vec(&st.tensor(&format!("{p}.weight_scale"))?)[0];
        let is = f32_vec(&st.tensor(&format!("{p}.input_scale"))?)[0];
        let x: Vec<f32> = f32_vec(&cd.tensor(&format!("{p}.x16"))?);
        let xq: Vec<f32> = f32_vec(&cd.tensor(&format!("{p}.xq16"))?);
        let y_or: Vec<f32> = f32_vec(&cd.tensor(&format!("{p}.y"))?);
        let oc = cd.tensor(&format!("{p}.act_codes_e4m3_bits"))?.data().to_vec();
        let rows = x.len() / k;
        let x16: Vec<f16> = x.iter().map(|&v| f16::from_f32(v)).collect();
        let xd = up(&s, x16, &[rows, k])?;
        let ab = up(&s, vec![0u8; rows * k], &[rows * k])?;
        let a = as_t::<f8e4m3fn>(&s, &ab, rows, k);
        dense_fp4::quantize_fp8(&ctx, &xd, is, &a)?;
        let ac = host(&s, &ab)?;
        let bc = count_diff(&ac, &oc);
        let wb = up(&s, wc.clone(), &[n * k])?;
        let w = Fp8Weight { codes: as_t(&s, &wb, n, k), n, k };
        let od = up(&s, vec![f32::NAN; rows * n], &[rows, n])?;
        dense_fp4::gemm_fp8(&ctx, &od, &a, &w, is * wsc, false)?;
        let got = host(&s, &od)?;
        let e = |c: &[u8]| -> Vec<f16> { c.iter().map(|&b| f16::from_f32(e4m3_to_f32(b))).collect() };
        let want_exact = cublas_ref(&s, &e(&wc), &e(&ac), rows, n, k, is * wsc)?;
        let w16: Vec<f16> = wc.iter().map(|&b| f16::from_f32(e4m3_to_f32(b) * wsc)).collect();
        let xq16: Vec<f16> = xq.iter().map(|&v| f16::from_f32(v)).collect();
        let want_emu = cublas_ref(&s, &w16, &xq16, rows, n, k, 1.0)?;
        let (rl_exact, _) = rel_l2(&got, &want_exact);
        let (rl_emu, _) = rel_l2(&got, &want_emu);
        let (rl_or, _) = rel_l2(&got, &y_or);
        eprintln!(
            "{p} [{rows}x{k}] -> {n}: code mismatches {bc}; rel-L2 native vs exact-operand cuBLAS {rl_exact:.2e}, vs emulated f16 {rl_emu:.2e}, vs oracle y {rl_or:.2e}"
        );
        assert_eq!(bc, 0, "{p}: FP8 codes differ from the oracle");
        assert!(rl_exact <= 2e-5, "{p}: {rl_exact}");
        assert!(rl_emu <= 2e-3 && rl_or <= 2e-3, "{p}: native vs emulated {rl_emu} / oracle {rl_or}");
    }
    Ok(())
}

/// Fused SwiGLU + quantize vs the host (`f16(silu(g) * u)` in f32, then the
/// quant_emu reference). The device SiLU uses cuTile's approximate division
/// (as the engine's `nemo_silu_mul`), so a few f16 values may differ by an
/// ulp from the host; the codes / scales must agree almost everywhere.
#[test]
fn silu_mul_quantize_matches_host() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let ctx = ExecutionContext::new(s.clone());
    let (rows, inter) = (77usize, 1024usize);
    let mut r = Rng(42);
    let gu: Vec<f32> = (0..rows * 2 * inter).map(|i| r.unit() * if i % 31 == 0 { 12.0 } else { 3.0 }).collect();
    let h16: Vec<f16> = (0..rows * inter)
        .map(|i| {
            let (row, j) = (i / inter, i % inter);
            let g = gu[row * 2 * inter + j];
            let u = gu[row * 2 * inter + inter + j];
            f16::from_f32(g / (1.0 + (-g).exp()) * u)
        })
        .collect();
    let gud = up(&s, gu, &[rows, 2 * inter])?;
    for is in [0.05f32, 0.6786] {
        let (hc, hs) = host_quant_nvfp4(&h16, is);
        let cb = up(&s, vec![0xAAu8; rows * inter / 2], &[rows * inter / 2])?;
        let sb = up(&s, vec![0xAAu8; rows * inter / 16], &[rows * inter / 16])?;
        dense_fp4::silu_mul_quantize_nvfp4(&ctx, &gud, is, &as_t(&s, &cb, rows, inter / 2), &as_t(&s, &sb, rows, inter / 16))?;
        let mut dc = Vec::new();
        for b in host(&s, &cb)? {
            dc.push(b & 0xF);
            dc.push(b >> 4);
        }
        let ds = host(&s, &sb)?;
        let (bc, bs) = (count_diff(&dc, &hc), count_diff(&ds, &hs));
        eprintln!("silu-mul nvfp4 is {is}: code mismatches {bc} / {}, scale mismatches {bs} / {}", hc.len(), hs.len());
        assert!(bc * 1000 <= hc.len() && bs * 1000 <= hs.len());
        let ab = up(&s, vec![0u8; rows * inter], &[rows * inter])?;
        dense_fp4::silu_mul_quantize_fp8(&ctx, &gud, is, &as_t(&s, &ab, rows, inter))?;
        let want: Vec<u8> = h16.iter().map(|h| fp8_value_host(h.to_f32(), is).0).collect();
        let b8 = count_diff(&host(&s, &ab)?, &want);
        eprintln!("silu-mul fp8 is {is}: code mismatches {b8} / {}", want.len());
        assert!(b8 * 1000 <= want.len());
    }
    Ok(())
}

/// Fused RMSNorm + quantize (review 2.7.2) vs the host: `f16(w · x ·
/// rsqrt(mean(x²) + eps))` in f32, then the quant_emu
/// reference. The device reduction order differs from the host's, so a few
/// f16 values may differ by an ulp; codes / scales must agree almost
/// everywhere. (Bit identity with the engine's unfused RMSNorm -> quantizer
/// path: `dense_fp4_bench --rms`, and Gate 4 outputs are bit-identical.)
#[test]
fn rms_quantize_matches_host() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let ctx = ExecutionContext::new(s.clone());
    let (rows, h) = (37usize, 4096usize);
    let eps = 1e-5f32;
    let mut r = Rng(7);
    let x: Vec<f32> = (0..rows * h).map(|i| r.unit() * (1.0 + (i / h) as f32) * if i % 509 == 0 { 30.0 } else { 1.0 }).collect();
    let w: Vec<f32> = (0..h).map(|i| 0.4 + (i % 11) as f32 * 0.09).collect();
    let mut y16 = Vec::with_capacity(rows * h);
    for row in x.chunks_exact(h) {
        let ss: f32 = row.iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss * (1.0 / h as f32) + eps).sqrt();
        y16.extend(row.iter().zip(&w).map(|(v, g)| f16::from_f32(v * inv * g)));
    }
    let xd = up(&s, x, &[rows, h])?;
    let wd = up(&s, w, &[h])?;
    for is in [0.0123f32, 0.6786] {
        let (hc, hs) = host_quant_nvfp4(&y16, is);
        let cb = up(&s, vec![0xAAu8; rows * h / 2], &[rows * h / 2])?;
        let sb = up(&s, vec![0xAAu8; rows * h / 16], &[rows * h / 16])?;
        dense_fp4::rms_quantize_nvfp4(&ctx, &xd, &wd, eps, is, &as_t(&s, &cb, rows, h / 2), &as_t(&s, &sb, rows, h / 16))?;
        let mut dc = Vec::new();
        for b in host(&s, &cb)? {
            dc.push(b & 0xF);
            dc.push(b >> 4);
        }
        let (bc, bs) = (count_diff(&dc, &hc), count_diff(&host(&s, &sb)?, &hs));
        eprintln!("rms nvfp4 is {is}: code mismatches {bc} / {}, scale mismatches {bs} / {}", hc.len(), hs.len());
        assert!(bc * 1000 <= hc.len() && bs * 1000 <= hs.len());
        let ab = up(&s, vec![0u8; rows * h], &[rows * h])?;
        dense_fp4::rms_quantize_fp8(&ctx, &xd, &wd, eps, is, &as_t(&s, &ab, rows, h))?;
        let want: Vec<u8> = y16.iter().map(|v| fp8_value_host(v.to_f32(), is).0).collect();
        let b8 = count_diff(&host(&s, &ab)?, &want);
        eprintln!("rms fp8 is {is}: code mismatches {b8} / {}", want.len());
        assert!(b8 * 1000 <= want.len());
    }
    Ok(())
}

/// Regression test for the beta = 1 epilogue (review 4.4.2): the `_acc`
/// kernels load and store the same f32 output tile in one cuTile kernel, a
/// pattern that intermittently corrupted a few elements of an unrelated
/// cuTile kernel (memory note "cutile-perf-pitfalls": O(1) errors, different
/// elements each run). At an engine shape (8192 x 4096 output, 2048 CTAs,
/// the O / down residual update) and with both CTA orders, every element of
/// `prev + acc` must equal `prev` plus the stored (beta = 0) product of the
/// same kernel family up to one rounding, over repeated launches and over a
/// chain of accumulations into the same buffer.
#[test]
fn acc_epilogue_stress() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let ctx = ExecutionContext::new(s.clone());
    let (m, n, k) = (8192usize, 4096usize, 4096usize);
    let mut r = Rng(0x0acc_5eed);
    let (wp, wsc) = rand_nvfp4(&mut r, n, k);
    let wn = up_nvfp4(&s, &wp, &wsc, n, k)?;
    let w4 = wn.weight(&s, n, k);
    let (xp, xsc) = rand_nvfp4(&mut r, m, k);
    let xn = up_nvfp4(&s, &xp, &xsc, m, k)?;
    let w8b = up(&s, (0..n * k).map(|_| (r.next() as u8) & 0x77).collect::<Vec<u8>>(), &[n * k])?;
    let w8 = Fp8Weight { codes: as_t(&s, &w8b, n, k), n, k };
    let x8b = up(&s, (0..m * k).map(|_| (r.next() as u8) & 0x77).collect::<Vec<u8>>(), &[m * k])?;
    let x8 = as_t::<f8e4m3fn>(&s, &x8b, m, k);
    let prev: Vec<f32> = (0..m * n).map(|_| r.unit() * 50.0).collect();
    let alpha = 2f32.powi(-4);
    for (fmt, gm) in [("nvfp4", 0usize), ("nvfp4", 16), ("fp8", 0), ("fp8", 16)] {
        let run = |out: &Tensor<f32>, acc: bool| -> Result<()> {
            if fmt == "nvfp4" {
                let t = dense_fp4::Tiles { gm, ..dense_fp4::NVFP4_TILES };
                dense_fp4::gemm_nvfp4_tiles(&ctx, out, &xn.codes, &xn.scales, &w4, alpha, acc, t)
            } else {
                let t = dense_fp4::Tiles { gm, ..dense_fp4::FP8_TILES };
                dense_fp4::gemm_fp8_tiles(&ctx, out, &x8, &w8, alpha, acc, t)
            }
        };
        let sd = up(&s, vec![f32::NAN; m * n], &[m, n])?;
        run(&sd, false)?;
        let st = host(&s, &sd)?;
        assert!(st.iter().all(|v| v.is_finite()), "{fmt}: non-finite product");
        let ob = up(&s, prev.clone(), &[m, n])?;
        // Repeated single accumulations (fresh `prev` each time) ...
        for rep in 0..6 {
            if rep > 0 {
                unsafe { cutile::cuda_core::memcpy_htod_async(dptr(&ob), prev.as_ptr(), m * n, &s) }.map_err(|e| anyhow!("{e:?}"))?;
            }
            run(&ob, true)?;
            let got = host(&s, &ob)?;
            let bad: Vec<usize> = (0..m * n)
                .filter(|&i| (got[i] - (prev[i] + st[i])).abs() > 1e-6 * (prev[i].abs() + st[i].abs()) + 1e-30)
                .collect();
            assert!(
                bad.is_empty(),
                "{fmt} gm {gm} rep {rep}: {} corrupted elements, first [{}] = {} want {}",
                bad.len(),
                bad[0],
                got[bad[0]],
                prev[bad[0]] + st[bad[0]]
            );
        }
        // ... and a chain of accumulations into the same buffer.
        unsafe { cutile::cuda_core::memcpy_htod_async(dptr(&ob), prev.as_ptr(), m * n, &s) }.map_err(|e| anyhow!("{e:?}"))?;
        let chain = 5;
        for _ in 0..chain {
            run(&ob, true)?;
        }
        let got = host(&s, &ob)?;
        let worst = (0..m * n)
            .map(|i| ((got[i] - (prev[i] + chain as f32 * st[i])).abs() / (prev[i].abs() + chain as f32 * st[i].abs() + 1e-30)) as f64)
            .fold(0.0, f64::max);
        eprintln!("acc stress {fmt} gm {gm}: 6 x {m}x{n} single accumulations exact to 1 rounding; chain of {chain}: worst rel {worst:.2e}");
        assert!(worst <= 1e-5, "{fmt} gm {gm}: chain worst rel {worst}");
    }
    Ok(())
}

/// G1 (PLAN_SHORT_READ_LATENCY): the small-`M` GEMM tiles only re-tile the
/// output (each element is the same chain of K-tile MMAs), so every small
/// tile and the dispatched choice ([`dense_fp4::gemm_tiles`]) must give
/// exactly the bits of the default 128x128 tile, with the store and the
/// accumulate (beta = 1) epilogue, at aligned and odd `M` and at the engine's
/// narrow shapes (o / down / qkv / a 1024-row part).
#[test]
fn small_m_tiles_bit_identical() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let ctx = ExecutionContext::new(s.clone());
    let mut r = Rng(0x5a11_0f_7e57);
    let ms = [1usize, 37, 128, 140, 200, 256, 512, 1024];
    let mmax = *ms.iter().max().unwrap();
    let mut checked = 0;
    for (n, k) in [(4096usize, 4096usize), (6144, 4096), (4096, 14336), (1024, 4096)] {
        let (wp, wsc) = rand_nvfp4(&mut r, n, k);
        let wn = up_nvfp4(&s, &wp, &wsc, n, k)?;
        let w4 = wn.weight(&s, n, k);
        let (xp, xsc) = rand_nvfp4(&mut r, mmax, k);
        let w8b = up(&s, (0..n * k).map(|_| (r.next() as u8) & 0x77).collect::<Vec<u8>>(), &[n * k])?;
        let w8 = Fp8Weight { codes: as_t(&s, &w8b, n, k), n, k };
        let x8b = up(&s, (0..mmax * k).map(|_| (r.next() as u8) & 0x77).collect::<Vec<u8>>(), &[mmax * k])?;
        let prev: Vec<f32> = (0..mmax * n).map(|_| r.unit() * 50.0).collect();
        for &m in &ms {
            let xn = up_nvfp4(&s, &xp[..m * k / 2], &xsc[..m * k / 16], m, k)?;
            let x8 = as_t::<f8e4m3fn>(&s, &x8b, m, k);
            for fp4 in [true, false] {
                let def = if fp4 { dense_fp4::NVFP4_TILES } else { dense_fp4::FP8_TILES };
                let bk = def.bk;
                let lats: &[usize] = if fp4 { &[2, 3] } else { &[4] };
                let mut cands: Vec<Option<dense_fp4::Tiles>> = vec![None]; // None = dispatched (gemm_nvfp4 / gemm_fp8)
                for (bm, bn) in [(64usize, 64usize), (64, 128), (128, 64)] {
                    for &lat in lats {
                        cands.push(Some(dense_fp4::Tiles { bm, bn, bk, lat, gm: 0 }));
                    }
                }
                // The built-in rule's small tiles (BK 256 NVFP4 / BK 128 FP8) and other tuned shapes.
                let small = if fp4 { dense_fp4::NVFP4_SMALL } else { dense_fp4::FP8_SMALL };
                cands.extend(small.iter().map(|&(t, _)| Some(t)));
                cands.push(Some(dense_fp4::Tiles { bm: 64, bn: 128, bk: 2 * bk, lat: if fp4 { 2 } else { 5 }, gm: 8 }));
                cands.push(Some(dense_fp4::Tiles { bm: 128, bn: 64, bk: 2 * bk, lat: 3, gm: 16 }));
                for acc in [false, true] {
                    let run = |t: Option<dense_fp4::Tiles>| -> Result<Vec<f32>> {
                        let init = if acc { prev[..m * n].to_vec() } else { vec![f32::NAN; m * n] };
                        let od = up(&s, init, &[m, n])?;
                        match (fp4, t) {
                            (true, None) => dense_fp4::gemm_nvfp4(&ctx, &od, &xn.codes, &xn.scales, &w4, 0.0625, acc)?,
                            (true, Some(t)) => dense_fp4::gemm_nvfp4_tiles(&ctx, &od, &xn.codes, &xn.scales, &w4, 0.0625, acc, t)?,
                            (false, None) => dense_fp4::gemm_fp8(&ctx, &od, &x8, &w8, 0.25, acc)?,
                            (false, Some(t)) => dense_fp4::gemm_fp8_tiles(&ctx, &od, &x8, &w8, 0.25, acc, t)?,
                        }
                        host(&s, &od)
                    };
                    let want = run(Some(def))?;
                    assert!(want.iter().all(|v| v.is_finite()), "{n}x{k} m {m}: non-finite reference");
                    for &t in &cands {
                        let got = run(t)?;
                        let bad = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                        assert_eq!(
                            bad,
                            0,
                            "{} {n}x{k} m {m} acc {acc} tiles {:?} (dispatched {:?}): {bad} elements differ from 128x128",
                            if fp4 { "nvfp4" } else { "fp8" },
                            t,
                            dense_fp4::gemm_tiles(fp4, m, n, k)
                        );
                        checked += 1;
                    }
                }
            }
        }
    }
    // The dispatch really switches at short reads (else this test proves nothing).
    assert_ne!(dense_fp4::gemm_tiles(true, 128, 4096, 14336), dense_fp4::NVFP4_TILES);
    assert_ne!(dense_fp4::gemm_tiles(false, 128, 4096, 4096), dense_fp4::FP8_TILES);
    assert_eq!(dense_fp4::gemm_tiles(true, 8192, 4096, 14336), dense_fp4::NVFP4_TILES);
    eprintln!("small-M tiles: {checked} GEMMs bit-identical to 128x128");
    Ok(())
}

/// G2: the quantizer CTA tile only partitions rows / columns, so every tile
/// (and the dispatched one) writes the bytes of the default `QBR x QBK` tile:
/// standalone NVFP4 / FP8 quantizers (K = 4096) and the fused SwiGLU ones
/// (I = 14336), at aligned and odd `M`.
#[test]
fn quant_tiles_bit_identical() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let ctx = ExecutionContext::new(s.clone());
    let (qb, qk) = (dense_fp4::QBR, dense_fp4::QBK);
    let tiles: [(usize, usize); 12] =
        [(0, 0), (qb, qk), (32, 256), (16, 256), (8, 256), (16, 128), (16, 512), (8, 128), (32, 512), (16, 1024), (32, 128), (128, 256)];
    let ms = [1usize, 37, 128, 140, 200, 256, 512, 1024];
    let mmax = *ms.iter().max().unwrap();
    let (k, inter) = (4096usize, 14336usize);
    let mut r = Rng(0x9a_7e57);
    let x: Vec<f16> = activations(mmax, k, 0.05, 99);
    let xd = up(&s, x, &[mmax, k])?;
    let gu: Vec<f32> = (0..mmax * 2 * inter).map(|i| r.unit() * if i % 31 == 0 { 12.0 } else { 3.0 }).collect();
    let gud = up(&s, gu, &[mmax * 2 * inter])?;
    let mut checked = 0;
    for &m in &ms {
        let xv: Tensor<f16> = unsafe { Tensor::borrow_raw_parts(dptr(&xd), s.context().clone(), vec![m as i32, k as i32], vec![k as i32, 1]) };
        let guv: Tensor<f32> =
            unsafe { Tensor::borrow_raw_parts(dptr(&gud), s.context().clone(), vec![m as i32, 2 * inter as i32], vec![2 * inter as i32, 1]) };
        for is in [0.0123f32, 0.6786] {
            // (name, cols, NVFP4?, silu?)
            for (name, kk, fp4, silu) in [("quant nvfp4", k, true, false), ("quant fp8", k, false, false), ("silu nvfp4", inter, true, true), ("silu fp8", inter, false, true)] {
                let run = |(br, bk): (usize, usize)| -> Result<Vec<u8>> {
                    let len = if fp4 { m * kk / 2 + m * kk / 16 } else { m * kk };
                    let b = up(&s, vec![0xAAu8; len], &[len])?;
                    let off = (m * kk / 2) as u64;
                    let sc: Tensor<f8e4m3fn> =
                        unsafe { Tensor::borrow_raw_parts(dptr(&b) + off, s.context().clone(), vec![m as i32, (kk / 16) as i32], vec![(kk / 16) as i32, 1]) };
                    let auto = br == 0;
                    match (fp4, silu) {
                        (true, false) if auto => dense_fp4::quantize_nvfp4(&ctx, &xv, is, &as_t(&s, &b, m, kk / 2), &sc)?,
                        (true, false) => dense_fp4::quantize_nvfp4_tiles(&ctx, &xv, is, &as_t(&s, &b, m, kk / 2), &sc, br, bk)?,
                        (false, false) if auto => dense_fp4::quantize_fp8(&ctx, &xv, is, &as_t(&s, &b, m, kk))?,
                        (false, false) => dense_fp4::quantize_fp8_tiles(&ctx, &xv, is, &as_t(&s, &b, m, kk), br, bk)?,
                        (true, true) if auto => dense_fp4::silu_mul_quantize_nvfp4(&ctx, &guv, is, &as_t(&s, &b, m, kk / 2), &sc)?,
                        (true, true) => dense_fp4::silu_mul_quantize_nvfp4_tiles(&ctx, &guv, is, &as_t(&s, &b, m, kk / 2), &sc, br, bk)?,
                        (false, true) if auto => dense_fp4::silu_mul_quantize_fp8(&ctx, &guv, is, &as_t(&s, &b, m, kk))?,
                        (false, true) => dense_fp4::silu_mul_quantize_fp8_tiles(&ctx, &guv, is, &as_t(&s, &b, m, kk), br, bk)?,
                    }
                    host(&s, &b)
                };
                let want = run((qb, qk))?;
                for &t in &tiles[..] {
                    let got = run(t)?;
                    let bad = count_diff(&got, &want);
                    assert_eq!(bad, 0, "{name} m {m} is {is} tile {t:?}: {bad} bytes differ from {qb}x{qk}");
                    checked += 1;
                }
            }
        }
    }
    eprintln!("quantizer tiles: {checked} runs bit-identical to {qb}x{qk}");
    Ok(())
}

// ---- Gate 4 at model level (native engine vs the emulated P0 oracle) ----------

mod gate4 {
    use super::*;
    use grout::nemotron_decision::engine::Engine;
    use grout::nemotron_decision::memplan::Chunks;
    use grout::nemotron_decision::eval::{RefDump, err_rows};
    use grout::nemotron_decision::weights::{self, ArithMode, LoadOptions};


    fn engine() -> Result<Engine> {
        grout::model::enable_jit_disk_cache();
        let s = Context::new(0).map_err(|e| anyhow!("{e:?}"))?.new_stream().map_err(|e| anyhow!("{e:?}"))?;
        let w = Arc::new(weights::load_with(&grout::nemotron_decision::eval::model_dir(), &s, &LoadOptions { mode: ArithMode::Native, ..Default::default() })?);
        Engine::for_weights(&s, &w, 4096, Chunks::default(), false)
    }

    fn tolerances() -> serde_json::Value {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/nemotron_decision/quant_tolerances.json");
        serde_json::from_str(&std::fs::read_to_string(p).expect("quant_tolerances.json")).unwrap()
    }

    /// Every projection of layers 0 (FP8) and 20 (NVFP4) through the native
    /// engine path on the oracle's f16 inputs, vs the emulated oracle's `y`.
    /// The difference is the f16 rounding of the emulated operands (native
    /// multiplies exact codes x block scales), ~2-4e-4 rel-L2; the bound is
    /// 1e-3. (Identical-operand parity, <= 2e-5, is `nvfp4_gemm_real_layer20`
    /// / `fp8_gemm_real_layer0`.)
    #[test]
    #[ignore]
    fn gate4_projections() -> Result<()> {
        let mut eng = engine()?;
        let d = RefDump::open(&card())?;
        let mut worst = 0f64;
        for l in [0usize, 20] {
            for (module, part) in [
                ("self_attn.q_proj", "q"),
                ("self_attn.k_proj", "k"),
                ("self_attn.v_proj", "v"),
                ("self_attn.o_proj", "o"),
                ("mlp.gate_proj", "gate"),
                ("mlp.up_proj", "up"),
                ("mlp.down_proj", "down"),
            ] {
                let key = format!("model.layers.{l}.{module}");
                let (x, xs) = d.f32(&format!("{key}.x16"))?;
                let x16: Vec<f16> = x.iter().map(|&v| f16::from_f32(v)).collect();
                let (y, _) = eng.project(l, part, &x16)?;
                let (yw, ys) = d.f32(&format!("{key}.y"))?;
                let e = err_rows(&y, &yw, ys[1]);
                println!("native L{l} {part}: [{}x{}] y rel-L2 vs emulated oracle {:.2e}, worst row {:.2e}", xs[0], xs[1], e.rel_rms, e.max_row_rel);
                worst = worst.max(e.rel_rms);
            }
        }
        assert!(worst <= 1e-3, "worst projection rel-L2 {worst}");
        Ok(())
    }

    /// Teacher-forced layers 0, 3, 20, 22, 33 (native engine) vs the
    /// emulated oracle, within the emulated mode's frozen tolerances.
    #[test]
    #[ignore]
    fn gate4_single_layers() -> Result<()> {
        let tol = tolerances();
        let t = &tol["single_layer_teacher_forced"]["emulated"];
        let (tr, trow) = (t["tol_rel_l2"].as_f64().unwrap(), t["tol_row_rel_max"].as_f64().unwrap());
        let mut eng = engine()?;
        for case in ["card_pipeline", "card_example"] {
            let p = grout::nemotron_decision::eval::ref_dir().join(format!("quant_detail/{case}_emulated.safetensors"));
            if !p.exists() {
                continue;
            }
            let d = RefDump::open(&p)?;
            for l in [0usize, 3, 20, 22, 33] {
                let inp = if l == 0 { "embed_full".to_string() } else { format!("layer_{}_hidden_full", l - 1) };
                let outk = format!("layer_{l}_hidden_full");
                if !d.has(&inp) || !d.has(&outk) {
                    continue;
                }
                let (x, _) = d.f32(&inp)?;
                let got = eng.layer_teacher_forced(l, &x)?;
                let e = err_rows(&got, &d.f32(&outk)?.0, 4096);
                let line = format!("native {case} layer {l}: rel-L2 {:.2e} (tol {tr:.1e}) worst row {:.2e} (tol {trow:.1e})", e.rel_rms, e.max_row_rel);
                println!("{line}");
                assert!(e.rel_rms <= tr && e.max_row_rel <= trow, "{line}");
            }
        }
        Ok(())
    }
}
