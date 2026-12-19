//! Glimmer dense W4A16 projections and residual glue (`glimmer::simt_gemv`):
//! parity with an f64 host reference and with staged dequant + cuBLAS, and bit
//! identity of every activation row across block sizes 1..16, positions in
//! the block, and eager / graph execution. SIMT tests skip (with a message)
//! without the cuda-oxide PTX; the real-weight test skips without the
//! checkpoint (`GLIMMER_NVFP4_DIR`, default `../hf_models/muse_glimmer_1_5_nvfp4`);
//! `GLIMMER_REQUIRE=1` makes a skip a failure. The PDL cases launch with PDL
//! only under `GROUT_GLIMMER_SIMT_PDL=1`: run the file both ways.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Result, anyhow};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, IntoResult, Stream, f4e2m1fnx2, f8e4m3fn, sys as cu};
use cutile::tensor::{Reshape, Tensor};
use grout::glimmer::simt_gemv::{self as sg, Out, W4};
use grout::nemotron_decision::dequant::{E2M1, e4m3_to_f32, nvfp4_to_f16};

#[path = "../src/cublas.rs"]
#[allow(dead_code)]
mod cublas;

/// `(name, m, k)`; gate_up and lm_head at reduced row counts (the kernels'
/// arithmetic does not see m), except in the real-weight test.
const SHAPES: [(&str, usize, usize); 5] =
    [("qkvg", 8704, 6656), ("o", 6656, 4096), ("gate_up", 4096, 6656), ("down", 6656, 19968), ("lm_head", 3136, 6656)];
const MULT: f32 = 0.196_116_14;
const CAP: f32 = 20.0;

type T<E> = Arc<Tensor<E>>;

fn e<E: std::fmt::Debug>(e: E) -> anyhow::Error {
    anyhow!("{e:?}")
}

/// Reports a skipped test; a failure with `GLIMMER_REQUIRE=1`.
fn skip(why: &str) {
    assert!(std::env::var("GLIMMER_REQUIRE").map_or(true, |v| v != "1"), "GLIMMER_REQUIRE=1, but {why}");
    eprintln!("skipping: {why}");
}

fn gpu() -> Option<Arc<Stream>> {
    match Context::device_count() {
        Ok(n) if n > 0 => Some(Context::new(0).ok()?.new_stream().ok()?),
        _ => {
            skip("no CUDA device");
            None
        }
    }
}

fn simt_gpu() -> Option<Arc<Stream>> {
    if grout::inkling::simt::ptx().is_none() {
        skip("no cuda-oxide PTX");
        return None;
    }
    gpu()
}

fn dptr<E: cutile::DType>(t: &Tensor<E>) -> u64 {
    t.device_pointer().cu_deviceptr()
}

fn up<E: cutile::DType + Send + Sync + Clone + 'static>(s: &Arc<Stream>, v: Vec<E>, shape: &[usize]) -> Result<T<E>> {
    let t = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?;
    Ok(Arc::new(t.reshape(shape).map_err(e)?))
}

fn down<E: cutile::DType + Default + Clone>(s: &Arc<Stream>, t: &Tensor<E>) -> Result<Vec<E>> {
    s.synchronize().map_err(e)?;
    let n = t.size();
    let mut v = vec![E::default(); n];
    unsafe { cu::cuMemcpyDtoH_v2(v.as_mut_ptr().cast(), dptr(t), n * size_of::<E>()).result() }.map_err(e)?;
    Ok(v)
}

/// Every byte 0xff: NaN in f16 and f32, so unwritten outputs show.
fn poison<E: cutile::DType>(s: &Arc<Stream>, t: &Tensor<E>) -> Result<()> {
    s.synchronize().map_err(e)?;
    unsafe { cu::cuMemsetD8_v2(dptr(t), 0xff, t.size() * size_of::<E>()).result() }.map_err(e)?;
    // The memset is not ordered with `s` and may return before it is done.
    unsafe { cu::cuCtxSynchronize().result() }.map_err(e)
}

fn rng(seed: u64, n: usize) -> impl Iterator<Item = u32> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n).map(move |_| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 32) as u32
    })
}

/// Roughly normal values (sum of 4 uniforms) times `scale`.
fn normal(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let u: Vec<u32> = rng(seed, 4 * n).collect();
    u.chunks(4).map(|c| c.iter().map(|&v| v as f32 / u32::MAX as f32 - 0.5).sum::<f32>() * 1.732 * scale).collect()
}

struct Weight {
    codes: Vec<u8>,
    scales: Vec<u8>,
    g2: f32,
    m: usize,
    k: usize,
    dc: T<f4e2m1fnx2>,
    ds: T<f8e4m3fn>,
}

impl Weight {
    fn new(s: &Arc<Stream>, codes: Vec<u8>, scales: Vec<u8>, g2: f32, m: usize, k: usize) -> Result<Self> {
        assert_eq!((codes.len(), scales.len()), (m * k / 2, m * k / 16));
        let dc = up(s, codes.clone(), &[m, k / 2])?.reinterpret::<f4e2m1fnx2>(&[m, k / 2]).map_err(e)?;
        let ds = up(s, scales.clone(), &[m, k / 16])?.reinterpret::<f8e4m3fn>(&[m, k / 16]).map_err(e)?;
        Ok(Weight { codes, scales, g2, m, k, dc, ds })
    }

    /// Random codes; scales over every finite non-negative e4m3 code,
    /// subnormals and zero included.
    fn random(s: &Arc<Stream>, m: usize, k: usize) -> Result<Self> {
        let codes = rng(m as u64, m * k / 8).flat_map(|v| v.to_le_bytes()).collect();
        let scales = rng(k as u64 + 7, m * k / 16).map(|v| (v % 0x7f) as u8).collect();
        Weight::new(s, codes, scales, 1.0 / 2688.0, m, k)
    }

    fn w4(&self) -> W4<'_> {
        W4 { codes: &self.dc, scales: &self.ds, g2: self.g2 }
    }

    /// `(sum_j w x, sum_j |w x|)` of row `r` in f64.
    fn dot(&self, r: usize, x: &[f16]) -> (f64, f64) {
        let (c, sc) = (&self.codes[r * self.k / 2..], &self.scales[r * self.k / 16..]);
        let (mut y, mut a) = (0.0f64, 0.0f64);
        for (j, v) in x.iter().enumerate() {
            let b = c[j / 2];
            let w = E2M1[(if j % 2 == 0 { b & 0xf } else { b >> 4 }) as usize];
            let p = w as f64 * e4m3_to_f32(sc[j / 16]) as f64 * self.g2 as f64 * v.to_f64();
            y += p;
            a += p.abs();
        }
        (y, a)
    }
}

/// Rows to check against the host: all if few, else a spread of `n`.
fn pick(m: usize, n: usize) -> Vec<usize> {
    (0..n.min(m)).map(|i| i * (m - 1) / (n.min(m) - 1).max(1)).collect()
}

/// Runs `x[rows]` through `project_with` and returns the raw output bits of
/// `nr` rows. `kind`: 0 plain, 1 SwiGLU, 2 logits. Rows past `nr` must stay
/// untouched.
fn run(s: &Arc<Stream>, w: &Weight, xh: &[f16], nr: usize, kind: u32, simt: bool, pdl: bool) -> Result<Vec<u32>> {
    let x = up(s, xh[..nr * w.k].to_vec(), &[nr, w.k])?;
    let ctx = ExecutionContext::new(s.clone());
    let spare = 1;
    let bits: Vec<u32> = if kind == 1 {
        let o = Arc::new(api::zeros::<f16>(&[nr + spare, w.m / 2]).sync_on(s)?);
        poison(s, &o)?;
        sg::project_with(&ctx, w.w4(), &x, nr, Out::SwiGlu(&o), pdl, simt)?;
        down(s, &o)?.iter().map(|v| v.to_bits() as u32).collect()
    } else {
        let o = Arc::new(api::zeros::<f32>(&[nr + spare, w.m]).sync_on(s)?);
        poison(s, &o)?;
        let out = if kind == 0 { Out::Plain(&o) } else { Out::Logits { out: &o, mult: MULT, cap: CAP } };
        sg::project_with(&ctx, w.w4(), &x, nr, out, pdl, simt)?;
        down(s, &o)?.iter().map(|v| v.to_bits()).collect()
    };
    let cols = bits.len() / (nr + spare);
    let poisoned = if kind == 1 { 0xffff } else { u32::MAX };
    assert!(bits[nr * cols..].iter().all(|&b| b == poisoned), "wrote past row {nr}");
    assert!(bits[..nr * cols].iter().all(|&b| b != poisoned), "left outputs unwritten at {nr} rows");
    Ok(bits[..nr * cols].to_vec())
}

fn kind_of(name: &str) -> u32 {
    match name {
        "gate_up" => 1,
        "lm_head" => 2,
        _ => 0,
    }
}

fn silu(v: f64) -> f64 {
    v / (1.0 + (-v).exp())
}

/// Max error of `nr` output rows against f64, in units of the dot product's
/// own scale `sum |w x|`, propagated through the epilogue (its own rounding
/// allowed for).
fn host_error(w: &Weight, xh: &[f16], nr: usize, kind: u32, bits: &[u32]) -> f64 {
    let cols = bits.len() / nr;
    let mut worst = 0.0f64;
    for q in 0..nr {
        let x = &xh[q * w.k..(q + 1) * w.k];
        for r in pick(cols, 48) {
            let b = bits[q * cols + r];
            let err = match kind {
                1 => {
                    let got = f16::from_bits(b as u16).to_f64();
                    let ((g, ga), (u, ua)) = (w.dot(r, x), w.dot(r + w.m / 2, x));
                    let want = silu(g) * u;
                    // |silu'| <= 1.1; f16 rounding 2^-11 relative, 2^-25 absolute.
                    let round = want.abs() * 2f64.powi(-11) + 2f64.powi(-25);
                    ((got - want).abs() - round).max(0.0) / (1.1 * ga * u.abs() + silu(g).abs() * ua).max(1e-30)
                }
                2 => {
                    let (y, a) = w.dot(r, x);
                    let t = (y * MULT as f64 / CAP as f64).tanh();
                    // The dot's error through tanh' plus 3 ulps at the cap (6e-6).
                    (f32::from_bits(b) as f64 - CAP as f64 * t).abs() / (a * MULT as f64 * (1.0 - t * t) + 6.0)
                }
                _ => {
                    let (y, a) = w.dot(r, x);
                    (f32::from_bits(b) as f64 - y).abs() / a
                }
            };
            worst = worst.max(err);
        }
    }
    worst
}

/// f32 accumulation of exact products: a few ulps of `sum |w x|`.
const TOL: f64 = 1e-6;

fn parity(s: &Arc<Stream>, simt: bool) -> Result<()> {
    for (name, m, k) in SHAPES {
        let w = Weight::random(s, m, k)?;
        let xh: Vec<f16> = normal(3, 16 * k, 1.0).into_iter().map(f16::from_f32).collect();
        for nr in [1usize, 3, 16] {
            let bits = run(s, &w, &xh, nr, kind_of(name), simt, simt)?;
            let err = host_error(&w, &xh, nr, kind_of(name), &bits);
            println!("{name} [{m}, {k}] nr {nr} simt {simt}: max err {err:.2e}");
            assert!(err < TOL, "{name} nr {nr}: {err:e}");
        }
    }
    Ok(())
}

/// Every row of every block size equals that row computed alone.
fn identity(s: &Arc<Stream>, simt: bool, sizes: &[usize]) -> Result<()> {
    for (name, m, k) in SHAPES {
        let w = Weight::random(s, m, k)?;
        let kind = kind_of(name);
        let xh: Vec<f16> = normal(5, 16 * k, 1.0).into_iter().map(f16::from_f32).collect();
        let alone: Vec<Vec<u32>> =
            (0..16).map(|q| run(s, &w, &xh[q * k..(q + 1) * k], 1, kind, simt, simt)).collect::<Result<_>>()?;
        for &nr in sizes {
            let bits = run(s, &w, &xh, nr, kind, simt, simt)?;
            let cols = bits.len() / nr;
            for q in 0..nr {
                let diff = (0..cols).filter(|&c| bits[q * cols + c] != alone[q][c]).count();
                assert_eq!(diff, 0, "{name} nr {nr} row {q}: {diff} of {cols} outputs differ from nr = 1");
            }
        }
        // The same activation row at every position of a 16-row block.
        let rep: Vec<f16> = (0..16).flat_map(|_| xh[..k].to_vec()).collect();
        let bits = run(s, &w, &rep, 16, kind, simt, simt)?;
        for q in 0..16 {
            assert!(bits[q * alone[0].len()..][..alone[0].len()] == alone[0][..], "{name}: position {q} changes the bits");
        }
        println!("{name} [{m}, {k}]: bit-identical for nr {sizes:?} and all positions (simt {simt})");
    }
    Ok(())
}

#[test]
fn simt_matches_host() -> Result<()> {
    let Some(s) = simt_gpu() else { return Ok(()) };
    parity(&s, true)
}

#[test]
fn simt_rows_bit_identical() -> Result<()> {
    let Some(s) = simt_gpu() else { return Ok(()) };
    identity(&s, true, &(1..=16).collect::<Vec<_>>())
}

#[test]
fn tile_fallback_matches_host_and_is_bit_identical() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    parity(&s, false)?;
    identity(&s, false, &[2, 7, 16])
}

// ---- Glue -------------------------------------------------------------------

const HID: usize = sg::GLUE_HID;

/// The comparison above is sensitive: another split of K (`W = 8` for `W = 4`)
/// changes some bits, but only within the tolerance.
#[test]
fn another_k_split_changes_bits() -> Result<()> {
    let Some(s) = simt_gpu() else { return Ok(()) };
    let (m, k) = (8704usize, 6656usize);
    let w = Weight::random(&s, m, k)?;
    let xh: Vec<f16> = normal(5, k, 1.0).into_iter().map(f16::from_f32).collect();
    let a = run(&s, &w, &xh, 1, 0, true, true)?;
    let x = up(&s, xh.clone(), &[1, k])?;
    let o = Arc::new(api::zeros::<f32>(&[1, m]).sync_on(&s)?);
    let ctx = ExecutionContext::new(s.clone());
    let (op, xp, cp, sp) = (dptr(&o), dptr(&x), dptr(&w.dc), dptr(&w.ds));
    unsafe { sg::launch_raw(&ctx, "glm_w4_plain_w8_n1_b2", op, xp, cp, sp, w.g2, m, k, 1, (0.0, 0.0), m / 16, 8, true)? };
    let b: Vec<u32> = down(&s, &o)?.iter().map(|v| v.to_bits()).collect();
    let diff = a.iter().zip(&b).filter(|(a, b)| a != b).count();
    println!("W = 8 against W = 4: {diff} of {m} outputs differ");
    assert!(diff > 0 && host_error(&w, &xh, 1, 0, &b) < TOL);
    Ok(())
}

/// Fails with what differs: output, positions, values.
fn same_glue(what: &str, got: &(Vec<u32>, Vec<u16>), h: &[u32], u: &[u16]) -> Result<()> {
    let dh: Vec<usize> = (0..h.len()).filter(|&i| got.0[i] != h[i]).collect();
    let du: Vec<usize> = (0..u.len()).filter(|&i| got.1[i] != u[i]).collect();
    if dh.is_empty() && du.is_empty() {
        return Ok(());
    }
    let poison = du.iter().filter(|&&i| got.1[i] == 0xffff).count();
    let hv: Vec<_> = dh.iter().take(4).map(|&i| (i, f32::from_bits(got.0[i]), f32::from_bits(h[i]))).collect();
    let uv: Vec<_> = du.iter().take(4).map(|&i| (i, f16::from_bits(got.1[i]), f16::from_bits(u[i]))).collect();
    Err(anyhow!(
        "{what}: h differs at {} (last {:?}), u at {} (last {:?}; {poison} still poisoned); (index, got, want) h {hv:?} u {uv:?}",
        dh.len(), dh.last(), du.len(), du.last()
    ))
}

/// Runs the glue on `nr` rows; returns the bits of `(h, u)`.
fn run_glue(s: &Arc<Stream>, h: &[f32], y: Option<&[f32]>, wp: &[f32], wn: &[f32], nr: usize) -> Result<(Vec<u32>, Vec<u16>)> {
    let hd = up(s, h[..nr * HID].to_vec(), &[nr, HID])?;
    let yd = y.map(|y| up(s, y[..nr * HID].to_vec(), &[nr, HID])).transpose()?;
    let (wpd, wnd) = (up(s, wp.to_vec(), &[HID])?, up(s, wn.to_vec(), &[HID])?);
    let u = Arc::new(api::zeros::<f16>(&[nr, HID]).sync_on(s)?);
    poison(s, &u)?;
    let ctx = ExecutionContext::new(s.clone());
    sg::glue(&ctx, &hd, &u, yd.as_ref().map(|y| (&**y, &*wpd, 1e-8)), &wnd, 1e-5, nr, true)?;
    Ok((down(s, &hd)?.iter().map(|v| v.to_bits()).collect(), down(s, &u)?.iter().map(|v| v.to_bits()).collect()))
}

#[test]
fn glue_matches_host_and_is_bit_identical() -> Result<()> {
    let Some(s) = simt_gpu() else { return Ok(()) };
    let h = normal(11, 16 * HID, 3.0);
    let y = normal(12, 16 * HID, 0.02);
    let wp: Vec<f32> = normal(13, HID, 0.3).iter().map(|v| 1.0 + v).collect();
    let wn: Vec<f32> = normal(14, HID, 0.3).iter().map(|v| 1.0 + v).collect();
    for with_y in [true, false] {
        let yo = with_y.then_some(&y[..]);
        let (hb, ub) = run_glue(&s, &h, yo, &wp, &wn, 16)?;
        let (mut eh, mut eu) = (0.0f64, 0.0f64);
        for q in 0..16 {
            let row = |v: &[f32]| -> Vec<f64> { v[q * HID..(q + 1) * HID].iter().map(|&v| v as f64).collect() };
            let mut hr = row(&h);
            if with_y {
                let yr = row(&y);
                let inv = (yr.iter().map(|v| v * v).sum::<f64>() / HID as f64 + 1e-8).sqrt().recip();
                for j in 0..HID {
                    hr[j] += yr[j] * inv * wp[j] as f64;
                }
            }
            let inv = (hr.iter().map(|v| v * v).sum::<f64>() / HID as f64 + 1e-5).sqrt().recip();
            for j in 0..HID {
                eh = eh.max((f32::from_bits(hb[q * HID + j]) as f64 - hr[j]).abs() / hr[j].abs().max(1.0));
                let want = hr[j] * inv * wn[j] as f64;
                let got = f16::from_bits(ub[q * HID + j]).to_f64();
                // Beyond f16's half ulp.
                eu = eu.max((got - want).abs() - want.abs() * 2f64.powi(-11) - 2f64.powi(-25));
            }
        }
        println!("glue residual {with_y}: h err {eh:.2e}, u err past f16 rounding {eu:.2e}");
        assert!(eh < 1e-6 && eu < 2e-6);
        for nr in 1..=16 {
            let got = run_glue(&s, &h, yo, &wp, &wn, nr)?;
            same_glue(&format!("residual {with_y}, {nr} rows"), &got, &hb[..nr * HID], &ub[..nr * HID])?;
        }
        for q in 0..16 {
            let r = q * HID..(q + 1) * HID;
            let got = run_glue(&s, &h[r.clone()], yo.map(|y| &y[r.clone()]), &wp, &wn, 1)?;
            same_glue(&format!("residual {with_y}, row {q} alone"), &got, &hb[r.clone()], &ub[r])?;
        }
    }
    Ok(())
}

/// The sequence of the test above, 200 times over: 3400 glue launches.
#[test]
fn glue_repeats_exactly() -> Result<()> {
    let Some(s) = simt_gpu() else { return Ok(()) };
    let (h, y) = (normal(11, 16 * HID, 3.0), normal(12, 16 * HID, 0.02));
    let (wp, wn) = (normal(13, HID, 1.0), normal(14, HID, 1.0));
    let (hb, ub) = run_glue(&s, &h, Some(&y), &wp, &wn, 16)?;
    for i in 0..200 {
        for (q, nr) in (0..16).map(|q| (q, 1)).chain([(0, 16)]) {
            let r = q * HID..(q + nr) * HID;
            let got = run_glue(&s, &h[r.clone()], Some(&y[r.clone()]), &wp, &wn, nr)?;
            same_glue(&format!("round {i}, row {q} of {nr}"), &got, &hb[r.clone()], &ub[r])?;
        }
    }
    Ok(())
}

/// The glue right behind a projection that writes its `y`, 500 times with and
/// without PDL: an ordering error would show as a run that differs.
#[test]
fn glue_behind_projection_is_stable() -> Result<()> {
    let Some(s) = simt_gpu() else { return Ok(()) };
    sg::preload()?;
    let dn = Weight::random(&s, HID, 4096)?;
    let w = up(&s, normal(13, HID, 0.3).iter().map(|v| 1.0 + v).collect::<Vec<f32>>(), &[HID])?;
    for nr in [1usize, 16] {
        let h0 = normal(11, nr * HID, 3.0);
        let x = up(&s, normal(12, nr * 4096, 1.0).into_iter().map(f16::from_f32).collect::<Vec<_>>(), &[nr, 4096])?;
        let mut base: Option<(Vec<u32>, Vec<u16>)> = None;
        for pdl in [false, true] {
            let mut differ = 0;
            for _ in 0..500 {
                let h = up(&s, h0.clone(), &[nr, HID])?;
                let y = api::zeros::<f32>(&[nr, HID]).sync_on(&s)?;
                let u = api::zeros::<f16>(&[nr, HID]).sync_on(&s)?;
                poison(&s, &y)?;
                poison(&s, &u)?;
                let ctx = ExecutionContext::new(s.clone());
                sg::project(&ctx, dn.w4(), &x, nr, Out::Plain(&y), pdl)?;
                sg::glue(&ctx, &h, &u, Some((&y, &w, 1e-8)), &w, 1e-5, nr, pdl)?;
                let got = (
                    down(&s, &h)?.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
                    down(&s, &u)?.iter().map(|v| v.to_bits()).collect::<Vec<u16>>(),
                );
                differ += (*base.get_or_insert_with(|| got.clone()) != got) as usize;
            }
            println!("projection + glue, nr {nr}, pdl {}: {differ} of 500 runs differ", pdl && sg::pdl_on());
            assert_eq!(differ, 0);
        }
    }
    Ok(())
}

// ---- A decode step's launches, eager against graph -----------------------------

/// Layer 0's input norm, two layers (no attention: `o` reads a fixed
/// input) and the softcapped head: every kernel `project` / `glue` launches in a step.
#[test]
fn step_eager_equals_graph_with_pdl() -> Result<()> {
    let Some(s) = simt_gpu() else { return Ok(()) };
    sg::preload()?;
    let qw = Weight::random(&s, 8704, 6656)?;
    let ow = Weight::random(&s, 6656, 4096)?;
    let gu = Weight::random(&s, 39936, 6656)?;
    let dn = Weight::random(&s, 6656, 19968)?;
    let hw = Weight::random(&s, 3136, 6656)?;
    let (wp, wn) = (up(&s, vec![0.9f32; HID], &[HID])?, up(&s, vec![1.1f32; HID], &[HID])?);
    for nr in [1usize, 5, 8, 9, 16] {
        let h0 = normal(21, nr * HID, 1.0);
        let a0: Vec<f16> = normal(22, nr * 4096, 1.0).into_iter().map(f16::from_f32).collect();
        let go = |pdl: bool, graph: bool| -> Result<Vec<Vec<u32>>> {
            let h = up(&s, h0.clone(), &[nr, HID])?;
            let a = up(&s, a0.clone(), &[nr, 4096])?;
            let u = api::zeros::<f16>(&[nr, HID]).sync_on(&s)?;
            let q = api::zeros::<f32>(&[nr, 8704]).sync_on(&s)?;
            let act = api::zeros::<f16>(&[nr, 19968]).sync_on(&s)?;
            let y = api::zeros::<f32>(&[nr, HID]).sync_on(&s)?;
            let lg = api::zeros::<f32>(&[nr, 3136]).sync_on(&s)?;
            let ctx = ExecutionContext::new(s.clone());
            if graph {
                unsafe { s.begin_capture(cu::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_RELAXED) }.map_err(e)?;
            }
            sg::glue(&ctx, &h, &u, None, &wn, 1e-5, nr, pdl)?;
            for _ in 0..2 {
                sg::project(&ctx, qw.w4(), &u, nr, Out::Plain(&q), pdl)?;
                sg::project(&ctx, ow.w4(), &a, nr, Out::Plain(&y), pdl)?;
                sg::glue(&ctx, &h, &u, Some((&y, &wp, 1e-8)), &wn, 1e-5, nr, pdl)?;
                sg::project(&ctx, gu.w4(), &u, nr, Out::SwiGlu(&act), pdl)?;
                sg::project(&ctx, dn.w4(), &act, nr, Out::Plain(&y), pdl)?;
                sg::glue(&ctx, &h, &u, Some((&y, &wp, 1e-8)), &wn, 1e-5, nr, pdl)?;
            }
            sg::project(&ctx, hw.w4(), &u, nr, Out::Logits { out: &lg, mult: MULT, cap: CAP }, pdl)?;
            if graph {
                let g = unsafe { s.end_capture() }.map_err(e)?;
                let mut ex = std::mem::MaybeUninit::<cu::CUgraphExec>::uninit();
                unsafe {
                    cu::cuGraphInstantiateWithFlags(ex.as_mut_ptr(), g, 0).result().map_err(e)?;
                    cu::cuGraphLaunch(ex.assume_init(), s.cu_stream()).result().map_err(e)?;
                    s.synchronize().map_err(e)?;
                    cu::cuGraphExecDestroy(ex.assume_init()).result().map_err(e)?;
                    cu::cuGraphDestroy(g).result().map_err(e)?;
                }
            }
            let bits = |v: Vec<f32>| v.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
            let uv = down(&s, &u)?.iter().map(|v| v.to_bits() as u32).collect();
            Ok(vec![bits(down(&s, &h)?), uv, bits(down(&s, &q)?), bits(down(&s, &lg)?)])
        };
        let base = go(false, false)?;
        assert!(base.iter().all(|b| b.iter().any(|&v| v != 0)), "nr {nr}: an output stayed zero");
        for (pdl, graph) in [(true, false), (false, true), (true, true)] {
            assert!(go(pdl, graph)? == base, "nr {nr} pdl {pdl} graph {graph} differs from plain eager");
        }
    }
    Ok(())
}

// ---- Real weights --------------------------------------------------------------

/// The named modules' weights stacked by row.
fn load_real(s: &Arc<Stream>, dir: &std::path::Path, names: &[String], k: usize) -> Result<Weight> {
    let index: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("model.safetensors.index.json"))?)?;
    let get = |n: &str| -> Result<Vec<u8>> {
        let f = index["weight_map"][n].as_str().ok_or_else(|| anyhow!("{n} not in the index"))?;
        let map = unsafe { memmap2::Mmap::map(&std::fs::File::open(dir.join(f))?)? };
        Ok(safetensors::SafeTensors::deserialize(&map)?.tensor(n)?.data().to_vec())
    };
    let (mut c, mut sc, mut g) = (Vec::new(), Vec::new(), Vec::new());
    for n in names {
        c.extend(get(&format!("{n}.weight"))?);
        sc.extend(get(&format!("{n}.weight_scale"))?);
        g.push(f32::from_le_bytes(get(&format!("{n}.weight_scale_2"))?[..4].try_into()?));
    }
    assert!(g.iter().all(|v| v == &g[0]), "fused modules with different weight_scale_2: {g:?}");
    let m = c.len() / (k / 2);
    Weight::new(s, c, sc, g[0], m, k)
}

#[test]
fn real_weights_match_host_and_staged_cublas() -> Result<()> {
    let Some(s) = simt_gpu() else { return Ok(()) };
    let dir = PathBuf::from(std::env::var("GLIMMER_NVFP4_DIR").unwrap_or("../hf_models/muse_glimmer_1_5_nvfp4".into()));
    if !dir.join("model.safetensors.index.json").is_file() {
        skip(&format!("no checkpoint at {}", dir.display()));
        return Ok(());
    }
    for layer in [0usize, 30, 51] {
        let p = |n: &str| format!("model.language_model.layers.{layer}.{n}");
        let mut mods = vec![
            ("qkvg", ["q", "k", "v", "gate"].map(|n| p(&format!("self_attn.{n}_proj"))).to_vec(), 6656),
            ("o", vec![p("self_attn.o_proj")], 4096),
            ("gate_up", ["gate", "up"].map(|n| p(&format!("mlp.{n}_proj"))).to_vec(), 6656),
            ("down", vec![p("mlp.down_proj")], 19968),
        ];
        if layer == 0 {
            mods.push(("lm_head", vec!["lm_head".into()], 6656));
        }
        for (name, names, k) in mods {
            let w = load_real(&s, &dir, &names, k)?;
            let kind = kind_of(name);
            let xh: Vec<f16> = normal(31 + layer as u64, 16 * k, 1.0).into_iter().map(f16::from_f32).collect();
            let b16 = run(&s, &w, &xh, 16, kind, true, true)?;
            let err = host_error(&w, &xh, 16, kind, &b16);
            assert!(err < TOL, "layer {layer} {name}: {err:e}");
            let cols = b16.len() / 16;
            for q in 0..16 {
                let b1 = run(&s, &w, &xh[q * k..(q + 1) * k], 1, kind, true, true)?;
                assert!(b1[..] == b16[q * cols..][..cols], "layer {layer} {name}: row {q} of 16 differs from decode");
            }
            for nr in 2..16 {
                let b = run(&s, &w, &xh, nr, kind, true, true)?;
                assert!(b[..] == b16[..nr * cols], "layer {layer} {name}: {nr} rows differ from decode");
            }
            // Staged f16 dequant + cuBLAS: each weight rounded to f16 first.
            let mut staged = String::new();
            if name != "lm_head" {
                let f = Arc::new(api::zeros::<f16>(&[w.m, k]).sync_on(&s)?);
                let o = Arc::new(api::zeros::<f32>(&[16, w.m]).sync_on(&s)?);
                let x = up(&s, xh.clone(), &[16, k])?;
                let ctx = ExecutionContext::new(s.clone());
                nvfp4_to_f16(&ctx, &f, &w.dc, &w.ds, w.g2)?;
                unsafe { cublas::gemm_f16_f32out_raw(&ctx, dptr(&f), dptr(&x), dptr(&o), w.m, 16, k)? };
                let st = down(&s, &o)?;
                let plain = run(&s, &w, &xh, 16, 0, true, true)?;
                let (mut d, mut n) = (0.0f64, 0.0f64);
                for (a, b) in plain.iter().zip(&st) {
                    d += (f32::from_bits(*a) as f64 - *b as f64).powi(2);
                    n += (*b as f64).powi(2);
                }
                let rel = (d / n).sqrt();
                staged = format!(", vs staged cuBLAS rel L2 {rel:.2e}");
                assert!(rel < 1e-3, "layer {layer} {name}: staged rel L2 {rel:e}");
            }
            println!("layer {layer} {name} [{}, {k}]: host err {err:.2e}{staged}", w.m);
        }
    }
    Ok(())
}
