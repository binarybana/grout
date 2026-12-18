//! FP8 attention (`nemotron_decision::fmha_fp8`, review 2.7.3) on small shapes:
//! - the Q/K/V quantizers' e4m3 codes and e8m0 scales are bit-exact vs a
//!   host model (odd lengths, blocks of very different magnitude, zero
//!   blocks); with the Hadamard rotation at most 0.1% of the Q/K codes may
//!   differ (f32 sum order);
//! - the attention output (plain and block-masked kernels) vs an f64 host
//!   reference over the same quantized Q/K/V, within the P-quantization
//!   error, and (informative) vs unquantized attention;
//! - the masked kernel with a dense (accuracy) plan equals the plain one bit
//!   for bit; packed layouts follow `MaskPlan::allowed`.
//!
//! `gpu-run -m "nemo fmha fp8 tests" -M 6 -- target/release/deps/nemo_fmha_fp8-*`

use anyhow::{Result, anyhow};
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream, f8e4m3fn, f8e8m0fnu};
use cutile::tensor::{Reshape, Tensor};
use grout::nemotron_decision::fmha_fp8::{self, DS, Qkv8, launch_fmha_fp8, launch_fmha_fp8_masked, launch_quant};
use grout::nemotron_decision::fmha_masked::{DeviceMask, MaskPlan};
use grout::nemotron_decision::prompt::{Layout, MaskLayout};
use std::sync::Arc;

const D: usize = 128;

/// All finite non-negative e4m3 values by code (0x00..=0x7e).
fn e4m3_table() -> Vec<f32> {
    (0u8..0x7f)
        .map(|c| {
            let e = (c >> 3) as i32;
            let m = (c & 7) as f32;
            if e == 0 { m / 8.0 * 2f32.powi(-6) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) }
        })
        .collect()
}

/// e4m3 code of `x` (|x| <= 448), round to nearest, ties to even code.
fn e4m3_code(tab: &[f32], x: f32) -> u8 {
    let a = x.abs();
    let i = tab.partition_point(|&v| v < a);
    let c = if i == 0 {
        0
    } else if i >= tab.len() {
        tab.len() - 1
    } else {
        let (lo, hi) = (tab[i - 1], tab[i]);
        if a - lo < hi - a {
            i - 1
        } else if hi - a < a - lo {
            i
        } else if (i - 1) % 2 == 0 {
            i - 1
        } else {
            i
        }
    } as u8;
    // The sign survives underflow to zero (-0 = 0x80), as in the device conversion.
    if x.is_sign_negative() { c | 0x80 } else { c }
}

fn e4m3_val(tab: &[f32], c: u8) -> f32 {
    let v = tab[(c & 0x7f) as usize];
    if c & 0x80 != 0 { -v } else { v }
}

/// e8m0 scale code for a block max (as the kernel: `max(amax, 1e-30) ·
/// f32(1/448)` rounded up to a power of two).
fn e8m0_code(amax: f32) -> u8 {
    let f = amax.max(1e-30) * 0.002232142857f32;
    let mut e = f.log2().floor() as i32;
    while 2f32.powi(e) < f {
        e += 1;
    }
    while e > -127 && 2f32.powi(e - 1) >= f {
        e -= 1;
    }
    (e + 127) as u8
}

fn e8m0_val(c: u8) -> f32 {
    2f32.powi(c as i32 - 127)
}

/// Quantizes one block: codes, scale code.
fn quant_block(tab: &[f32], x: &[f32]) -> (Vec<u8>, u8) {
    let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let sc = e8m0_code(amax);
    let inv = 1.0 / e8m0_val(sc);
    (x.iter().map(|&v| e4m3_code(tab, (v * inv).clamp(-448.0, 448.0))).collect(), sc)
}

struct Case {
    t: usize,
    nq: usize,
    nkv: usize,
    q: Vec<f16>,
    k: Vec<f16>,
    v: Vec<f16>,
}

fn rnd(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

fn make(t: usize, nq: usize, nkv: usize, seed: u64) -> Case {
    let mut s = seed;
    // Very different magnitudes per 32-dim block (each needs its own scale),
    // a per-channel K bias, a zero V block and a V magnitude ramp over tokens.
    let blk = [0.01f32, 1.0, 30.0, 0.3];
    let kbias: Vec<f32> = (0..D).map(|_| rnd(&mut s) * 2.0).collect();
    let q = (0..t * nq * D).map(|i| f16::from_f32(rnd(&mut s) * blk[(i % D) / 32] * 0.2)).collect();
    let k = (0..nkv * t * D).map(|i| f16::from_f32((rnd(&mut s) + kbias[i % D] * 0.3) * blk[(i % D) / 32] * 0.2)).collect();
    let v = (0..nkv * t * D)
        .map(|i| {
            let tok = (i / D) % t;
            let ch = i % D;
            if (64..96).contains(&ch) && tok < 32 {
                f16::from_f32(0.0)
            } else {
                f16::from_f32(rnd(&mut s) * (1.0 + tok as f32 / 16.0) * blk[(ch / 32 + 1) % 4])
            }
        })
        .collect();
    Case { t, nq, nkv, q, k, v }
}

fn up(s: &Arc<Stream>, v: &[f16], shape: &[usize]) -> Result<Tensor<f16>> {
    let d = api::copy_host_vec_to_device(&Arc::new(v.to_vec())).sync_on(s)?;
    d.reshape(shape).map_err(|e| anyhow!("{e:?}"))
}

fn as_t<T: cutile::DType>(b: &Tensor<u8>, shape: &[usize]) -> Tensor<T> {
    let mut st = vec![1i32; shape.len()];
    for i in (0..shape.len() - 1).rev() {
        st[i] = st[i + 1] * shape[i + 1] as i32;
    }
    unsafe { Tensor::borrow_raw_parts(b.device_pointer().cu_deviceptr(), b.context().clone(), shape.iter().map(|&x| x as i32).collect(), st) }
}

/// Device outputs of one case.
struct Out {
    /// Q codes, Q scales, K codes, K scales, V codes, V scales (bytes).
    kv: Vec<Vec<u8>>,
    /// Plain FP8 kernel.
    plain: Vec<f16>,
    /// Masked FP8 kernel with `layout` (`None` = accuracy, one dense group).
    masked: Vec<f16>,
}

fn run(s: &Arc<Stream>, c: &Case, layout: Option<&MaskLayout>, rotate: bool) -> Result<(Out, MaskPlan)> {
    let had = up(s, &fmha_fp8::hadamard(), &[D, D])?;
    let q = up(s, &c.q, &[c.t, c.nq, D])?;
    let k = up(s, &c.k, &[c.nkv, c.t, D])?;
    let v = up(s, &c.v, &[c.nkv, c.t, D])?;
    let (nq, nkv, t) = (c.nq, c.nkv, c.t);
    let sz = fmha_fp8::qkv8_bytes(t, nq, nkv);
    // Poisoned (0xff = NaN codes) so unwritten bytes would show.
    let mk = |n: usize| -> Result<Tensor<u8>> { Ok(api::full(0xffu8, &[n]).sync_on(s)?) };
    let bufs: Vec<Tensor<u8>> = sz.iter().map(|&n| mk(n)).collect::<Result<_>>()?;
    let q8: Tensor<f8e4m3fn> = as_t(&bufs[0], &[t, nq, D]);
    let qs: Tensor<f8e8m0fnu> = as_t(&bufs[1], &[t, nq, DS]);
    let k8: Tensor<f8e4m3fn> = as_t(&bufs[2], &[nkv, t, D]);
    let ks: Tensor<f8e8m0fnu> = as_t(&bufs[3], &[nkv, t, DS]);
    let v8: Tensor<f8e4m3fn> = as_t(&bufs[4], &[nkv, t, D]);
    let vs: Tensor<f8e8m0fnu> = as_t(&bufs[5], &[nkv, t.div_ceil(32), D]);
    let ops = Qkv8 { t, q8: &q8, qs: &qs, k8: &k8, ks: &ks, v8: &v8, vs: &vs, had: &had, rotate };
    let tp = t.next_multiple_of(fmha_fp8::BM);
    let o1 = api::zeros::<f16>(&[tp, nq, D]).sync_on(s)?;
    let o2 = api::zeros::<f16>(&[tp, nq, D]).sync_on(s)?;
    let scale = 1.0 / (D as f32).sqrt();
    let plan = MaskPlan::single(t, layout)?;
    {
        let ctx = ExecutionContext::new(s.clone());
        let mask = DeviceMask::upload(&ctx, &plan)?;
        launch_quant(&ctx, &ops, &q, &k, &v, nq, nkv)?;
        launch_fmha_fp8(&ctx, &o1, &ops, nq, nkv, scale)?;
        launch_fmha_fp8_masked(&ctx, &o2, &ops, &mask, nq, nkv, scale)?;
        s.synchronize()?;
    }
    let lens = [t * nq * D, t * nq * DS, nkv * t * D, nkv * t * DS, nkv * t * D, nkv * t.div_ceil(32) * D];
    let mut bytes = Vec::new();
    for i in 0..6 {
        let b = Arc::new(as_t::<u8>(&bufs[i], &[lens[i]]));
        bytes.push(api::copy_device_to_host_vec(&b).sync_on(s)?);
    }
    let plain = api::copy_device_to_host_vec(&Arc::new(o1)).sync_on(s)?;
    let masked = api::copy_device_to_host_vec(&Arc::new(o2)).sync_on(s)?;
    Ok((Out { kv: bytes, plain, masked }, plan))
}

/// Host-quantized Q/K/V in the device layout: Q codes, Q scales, K codes,
/// K scales, V codes, V scales (`qin` / `kin`: Q / K values to quantize).
fn host_qkv(tab: &[f32], c: &Case, qin: &[f32], kin: &[f32]) -> Vec<Vec<u8>> {
    let (t, nkv) = (c.t, c.nkv);
    let mut qc = vec![0u8; qin.len()];
    let mut qs = vec![0u8; qin.len() / 32];
    for (o, x) in qin.chunks(32).enumerate() {
        let (cd, sc) = quant_block(tab, x);
        qc[o * 32..(o + 1) * 32].copy_from_slice(&cd);
        qs[o] = sc;
    }
    let mut kc = vec![0u8; nkv * t * D];
    let mut ks = vec![0u8; nkv * t * DS];
    let mut vc = vec![0u8; nkv * t * D];
    let nb = t.div_ceil(32);
    let mut vs = vec![0u8; nkv * nb * D];
    for h in 0..nkv {
        for j in 0..t {
            for b in 0..DS {
                let o = (h * t + j) * D + b * 32;
                let x: Vec<f32> = kin[o..o + 32].to_vec();
                let (cd, sc) = quant_block(tab, &x);
                kc[o..o + 32].copy_from_slice(&cd);
                ks[(h * t + j) * DS + b] = sc;
            }
        }
        for blk in 0..nb {
            let toks: Vec<usize> = (blk * 32..((blk + 1) * 32).min(t)).collect();
            for ch in 0..D {
                let x: Vec<f32> = toks.iter().map(|&j| c.v[(h * t + j) * D + ch].to_f32()).collect();
                let (cd, sc) = quant_block(tab, &x);
                for (i, &j) in toks.iter().enumerate() {
                    vc[(h * t + j) * D + ch] = cd[i];
                }
                vs[(h * nb + blk) * D + ch] = sc;
            }
        }
    }
    vec![qc, qs, kc, ks, vc, vs]
}

type Val<'a> = &'a dyn Fn(usize) -> f64;

/// Rows of `x` (`[n, D]` f16) times the Hadamard matrix (f64 sums, as f32).
fn rotate_rows(x: &[f16]) -> Vec<f32> {
    let h = fmha_fp8::hadamard();
    let mut out = vec![0f32; x.len()];
    for (r, row) in x.chunks(D).enumerate() {
        for j in 0..D {
            out[r * D + j] = (0..D).map(|d| row[d].to_f32() as f64 * h[d * D + j].to_f32() as f64).sum::<f64>() as f32;
        }
    }
    out
}

/// f64 attention of one (row, head) over the keys `allowed(r, j)`;
/// `qv`/`kv`/`vv` give operand values; scores are divided by `sdiv`.
#[allow(clippy::too_many_arguments)]
fn attn_row(c: &Case, r: usize, h: usize, allowed: &dyn Fn(usize, usize) -> bool, qv: Val, kv: Val, vv: Val, sdiv: f64) -> Vec<f64> {
    let kvh = h / (c.nq / c.nkv);
    let scale = 1.0 / (D as f64).sqrt() / sdiv;
    let keys: Vec<usize> = (0..c.t).filter(|&j| allowed(r, j)).collect();
    let sc: Vec<f64> = keys
        .iter()
        .map(|&j| (0..D).map(|d| qv((r * c.nq + h) * D + d) * kv((kvh * c.t + j) * D + d)).sum::<f64>() * scale)
        .collect();
    let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let p: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
    let den: f64 = p.iter().sum();
    (0..D).map(|d| keys.iter().zip(&p).map(|(&j, p)| p * vv((kvh * c.t + j) * D + d)).sum::<f64>() / den).collect()
}

fn check(t: usize, nq: usize, nkv: usize, seed: u64, layout: Option<&MaskLayout>, rotate: bool) -> Result<()> {
    let tab = e4m3_table();
    let s = Context::new(0)?.new_stream()?;
    let c = make(t, nq, nkv, seed);
    let (dev, plan) = run(&s, &c, layout, rotate)?;
    let (kin, qin): (Vec<f32>, Vec<f32>) = if rotate {
        (rotate_rows(&c.k), rotate_rows(&c.q))
    } else {
        (c.k.iter().map(|v| v.to_f32()).collect(), c.q.iter().map(|v| v.to_f32()).collect())
    };
    let want = host_qkv(&tab, &c, &qin, &kin);
    for (i, name) in ["Q codes", "Q scales", "K codes", "K scales", "V codes", "V scales"].iter().enumerate() {
        let bad = dev.kv[i].iter().zip(&want[i]).filter(|(a, b)| a != b).count();
        let first = dev.kv[i].iter().zip(&want[i]).position(|(a, b)| a != b);
        // Rotated Q/K: the device's f32 sums (tensor-core order) may round
        // differently from the host's f64 sums, moving a value across a
        // rounding boundary now and then.
        let allowed = if rotate && i < 4 { want[i].len() / 1000 } else { 0 };
        assert!(
            bad <= allowed,
            "t={t} rotate={rotate}: {name}: {bad} mismatches (first at {first:?}: dev {:?} host {:?})",
            first.map(|f| dev.kv[i][f]),
            first.map(|f| want[i][f])
        );
    }
    // Dequantized operands of the host model.
    let qd = |i: usize| e4m3_val(&tab, want[0][i]) as f64 * e8m0_val(want[1][i / 32]) as f64;
    let kd = |i: usize| e4m3_val(&tab, want[2][i]) as f64 * e8m0_val(want[3][i / 32]) as f64;
    let vd = |i: usize| {
        let (h, rem) = (i / (c.t * D), i % (c.t * D));
        let (j, ch) = (rem / D, rem % D);
        e4m3_val(&tab, want[4][i]) as f64 * e8m0_val(want[5][(h * t.div_ceil(32) + j / 32) * D + ch]) as f64
    };
    let qf = |i: usize| c.q[i].to_f32() as f64;
    let kf = |i: usize| c.k[i].to_f32() as f64;
    let vf = |i: usize| c.v[i].to_f32() as f64;
    let dense = |_: usize, _: usize| true;
    let masked = |i: usize, j: usize| plan.allowed(i, j);
    // (err², ref²): plain vs quantized ref, masked vs quantized masked ref,
    // plain vs exact, masked vs exact masked.
    let mut e = [[0f64; 2]; 4];
    let rows: Vec<usize> = (0..t).step_by(7).chain([t - 1]).collect();
    for &r in &rows {
        for h in 0..nq {
            let sd = if rotate { D as f64 } else { 1.0 };
            let rq = attn_row(&c, r, h, &dense, &qd, &kd, &vd, sd);
            let rqm = attn_row(&c, r, h, &masked, &qd, &kd, &vd, sd);
            let rx = attn_row(&c, r, h, &dense, &qf, &kf, &vf, 1.0);
            let rxm = attn_row(&c, r, h, &masked, &qf, &kf, &vf, 1.0);
            for d in 0..D {
                let i = (r * nq + h) * D + d;
                let (g1, g2) = (dev.plain[i].to_f32() as f64, dev.masked[i].to_f32() as f64);
                for (k, (g, w)) in [(g1, rq[d]), (g2, rqm[d]), (g1, rx[d]), (g2, rxm[d])].into_iter().enumerate() {
                    e[k][0] += (g - w).powi(2);
                    e[k][1] += w * w;
                }
            }
        }
    }
    let rel = |k: usize| (e[k][0] / e[k][1]).sqrt();
    let lname = layout.map_or("accuracy".to_string(), |m| format!("{:?}", m.decision_attention_layout));
    eprintln!(
        "t={t} nq={nq} nkv={nkv} {lname} rotate={rotate}: vs quantized ref: plain {:.2e}, masked {:.2e}; vs exact: plain {:.2e}, masked {:.2e}",
        rel(0),
        rel(1),
        rel(2),
        rel(3)
    );
    // The kernels differ from the quantized-operand reference only by the
    // e4m3 rounding of P (relative 2^-4 per element) and f16 output rounding.
    assert!(rel(0) < 2e-2, "plain vs quantized reference: rel-L2 {:.3e}", rel(0));
    assert!(rel(1) < 2e-2, "masked vs quantized reference: rel-L2 {:.3e}", rel(1));
    // Informative bound (these synthetic logits are very peaked).
    assert!(rel(2) < 0.25 && rel(3) < 0.25, "vs exact: {:.3e} {:.3e}", rel(2), rel(3));
    let n = t * nq * D;
    assert!(dev.plain[..n].iter().chain(&dev.masked[..n]).all(|x| x.to_f32().is_finite()), "non-finite output");
    if layout.is_none() {
        // One dense group: the masked kernel walks the same tiles in the
        // same order with the same arithmetic as the plain one.
        let diff = (0..n).filter(|&i| dev.plain[i].to_bits() != dev.masked[i].to_bits()).count();
        assert_eq!(diff, 0, "t={t}: masked (accuracy plan) differs from plain in {diff} of {n} values");
    }
    Ok(())
}

fn layout(state: usize, blocks: &[usize], all: bool) -> MaskLayout {
    let mut qb = Vec::new();
    let mut s = state;
    for &b in blocks {
        qb.push((s, s + b));
        s += b;
    }
    MaskLayout {
        decision_attention_layout: if all { Layout::StateSeesAllQuestions } else { Layout::StateSeesNoQuestions },
        state_length: state,
        question_blocks: qb,
        state_reads_questions: all,
    }
}

#[test]
fn fp8_attention_t64() -> Result<()> {
    check(64, 8, 2, 1, None, false)?;
    check(64, 8, 2, 1, None, true)
}

#[test]
fn fp8_attention_t200() -> Result<()> {
    check(200, 8, 2, 2, None, false)?;
    check(200, 8, 2, 2, None, true)
}

#[test]
fn fp8_attention_t333_gqa4() -> Result<()> {
    check(333, 16, 4, 3, None, false)?;
    check(333, 16, 4, 3, None, true)
}

#[test]
fn fp8_attention_t1031() -> Result<()> {
    check(1031, 4, 1, 4, None, false)?;
    check(1031, 4, 1, 4, None, true)
}

#[test]
fn fp8_attention_packed_no_questions() -> Result<()> {
    let m = layout(150, &[40, 70, 9, 64], false);
    check(333, 8, 2, 5, Some(&m), false)?;
    check(333, 8, 2, 5, Some(&m), true)
}

#[test]
fn fp8_attention_packed_all_questions() -> Result<()> {
    let m = layout(200, &[65, 3, 100], true);
    check(368, 8, 2, 6, Some(&m), false)?;
    check(368, 8, 2, 6, Some(&m), true)
}

/// The engine's capacity views (`qkv8_shapes`, `fmha_masked::kv_cap_view`:
/// rows rounded up so the JIT key does not depend on the length) give the
/// exact-length launch's outputs bit for bit, with NaN in every K/V row past
/// `t` (stale arena data) and in the unwritten operand bytes.
fn check_capacity(t: usize, nq: usize, nkv: usize, seed: u64, layout: Option<&MaskLayout>, gap: usize) -> Result<()> {
    let s = Context::new(0)?.new_stream()?;
    let c = make(t, nq, nkv, seed);
    let (exact, _) = run(&s, &c, layout, true)?;
    let had = up(&s, &fmha_fp8::hadamard(), &[D, D])?;
    let tp = t.next_multiple_of(fmha_fp8::BM);
    // Q: zero padding rows (as the engine); K/V: head stride t + gap rows, NaN
    // between heads and after the last one.
    let mut q = c.q.clone();
    q.resize(tp * nq * D, f16::from_f32(0.0));
    let q = up(&s, &q, &[tp, nq, D])?;
    let hs = (t + gap) * D;
    let nan = f16::from_bits(0xffff);
    let lay = |x: &[f16]| -> Vec<f16> {
        let mut o = vec![nan; nkv * hs + tp * D];
        for h in 0..nkv {
            o[h * hs..h * hs + t * D].copy_from_slice(&x[h * t * D..(h + 1) * t * D]);
        }
        o
    };
    let (kb, vb) = (lay(&c.k), lay(&c.v));
    let kb = up(&s, &kb, &[kb.len()])?;
    let vb = up(&s, &vb, &[vb.len()])?;
    let k = unsafe { grout::nemotron_decision::fmha_masked::kv_cap_view(&kb, nkv, t, hs) };
    let v = unsafe { grout::nemotron_decision::fmha_masked::kv_cap_view(&vb, nkv, t, hs) };
    assert!(k.shape()[1] as usize >= tp && k.shape()[1] as usize % fmha_fp8::BM == 0, "capacity view rows");
    let sh = fmha_fp8::qkv8_shapes(t, nq, nkv);
    let sz = fmha_fp8::qkv8_bytes(t, nq, nkv);
    let bufs: Vec<Tensor<u8>> = sz.iter().map(|&n| Ok(api::full(0xffu8, &[n]).sync_on(&s)?)).collect::<Result<_>>()?;
    let q8: Tensor<f8e4m3fn> = as_t(&bufs[0], &sh[0]);
    let qs: Tensor<f8e8m0fnu> = as_t(&bufs[1], &sh[1]);
    let k8: Tensor<f8e4m3fn> = as_t(&bufs[2], &sh[2]);
    let ks: Tensor<f8e8m0fnu> = as_t(&bufs[3], &sh[3]);
    let v8: Tensor<f8e4m3fn> = as_t(&bufs[4], &sh[4]);
    let vs: Tensor<f8e8m0fnu> = as_t(&bufs[5], &sh[5]);
    let ops = Qkv8 { t, q8: &q8, qs: &qs, k8: &k8, ks: &ks, v8: &v8, vs: &vs, had: &had, rotate: true };
    let o1 = api::zeros::<f16>(&[tp, nq, D]).sync_on(&s)?;
    let o2 = api::zeros::<f16>(&[tp, nq, D]).sync_on(&s)?;
    let scale = 1.0 / (D as f32).sqrt();
    let plan = MaskPlan::single(t, layout)?;
    {
        let ctx = ExecutionContext::new(s.clone());
        let mask = DeviceMask::upload(&ctx, &plan)?;
        launch_quant(&ctx, &ops, &q, &k, &v, nq, nkv)?;
        launch_fmha_fp8(&ctx, &o1, &ops, nq, nkv, scale)?;
        launch_fmha_fp8_masked(&ctx, &o2, &ops, &mask, nq, nkv, scale)?;
        s.synchronize()?;
    }
    let plain = api::copy_device_to_host_vec(&Arc::new(o1)).sync_on(&s)?;
    let masked = api::copy_device_to_host_vec(&Arc::new(o2)).sync_on(&s)?;
    let n = t * nq * D;
    for (name, got, want) in [("plain", &plain, &exact.plain), ("masked", &masked, &exact.masked)] {
        let diff = (0..n).filter(|&i| got[i].to_bits() != want[i].to_bits()).count();
        assert_eq!(diff, 0, "t={t} gap={gap} {name}: capacity views differ from exact views in {diff} of {n} values");
    }
    Ok(())
}

#[test]
fn fp8_attention_capacity_views_are_bit_identical() -> Result<()> {
    // gap = t rounded up to 64 - t: the engine's K/V layout (disjoint capacity views).
    for (t, gap) in [(64, 0), (200, 0), (200, 77), (200, 56), (1031, 0), (1031, 13), (1031, 57)] {
        check_capacity(t, 8, 2, 7, None, gap)?;
    }
    let m = layout(150, &[40, 70, 9, 64], false);
    check_capacity(333, 8, 2, 8, Some(&m), 0)?;
    check_capacity(333, 8, 2, 8, Some(&m), 40)?;
    check_capacity(333, 8, 2, 8, Some(&m), 51)
}
