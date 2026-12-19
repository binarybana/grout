//! Prefill attention over the NVFP4 cache through `attn::KvExpand`: the decoded rows, chunk boundaries, several passes,
//! and that the engine's aliased scratch is dead memory.
//!
//! Run: `gpu-run -m "glimmer expand tests" -M 10 -- <binary> --test-threads 1`.

mod glimmer_util;

use anyhow::Result;
use cutile::core::f16;
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::cuda_core::{Stream, memset_d8_async};
use glimmer_util::*;
use grout::glimmer::attn::*;
use grout::glimmer::engine::{BlockKind, BlockOpts, Engine, EngineOptions, Policy, ProbeT};
use grout::glimmer::kv::*;
use grout::qwen4::dptr;
use std::sync::Arc;

const OWN: &str = "nvfp4,own";
const FP8: &str = "nvfp4,own,fp8";

fn e4m3(b: u8) -> f32 {
    let (s, e, m) = (if b & 0x80 != 0 { -1.0 } else { 1.0 }, ((b >> 3) & 15) as i32, (b & 7) as f32);
    s * if e == 0 { m / 8.0 * 2f32.powi(-6) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) }
}

/// Nearest e4m3 code of `|x| <= 448`, ties to even.
fn to_e4m3(x: f32) -> u8 {
    let a = x.abs();
    let ulp = 2f32.powi((a.max(2f32.powi(-6)).log2().floor() as i32).max(-6) - 3);
    let v = (a as f64 / ulp as f64).round_ties_even() * ulp as f64;
    let b = (0u8..0x7f).find(|&b| e4m3(b) as f64 == v).unwrap_or_else(|| panic!("{x}: {v} is no e4m3 value"));
    b | if x.is_sign_negative() { 0x80 } else { 0 }
}

/// The least power of two `>= amax / 448` as an e8m0 byte, and its value.
fn e8m0(amax: f32) -> (u8, f32) {
    let x = amax.max(1e-30) * 0.002232142857f32;
    let mut e = x.log2().floor() as i32 - 1;
    while 2f32.powi(e) < x {
        e += 1;
    }
    ((e + 127) as u8, 2f32.powi(e))
}

/// Codes and scale of one MXFP8 block.
fn mx8_block(v: &[f32]) -> (Vec<u8>, u8) {
    let (b, s) = e8m0(v.iter().fold(0.0, |a, x| a.max(x.abs())));
    (v.iter().map(|x| to_e4m3((x / s).clamp(-448.0, 448.0))).collect(), b)
}

/// One K / V window of the device: `[K, V][head]`, codes `[rows * 128]` and scales (K `[rows * 4]`, V `[rows / 32 * 128]`).
type Window = [[(Vec<u8>, Vec<u8>); 2]; 2];

fn window(s: &Arc<Stream>, f: &Fp8, n: usize) -> Result<Window> {
    let mut w = Window::default();
    for h in 0..2 {
        let at = |base: u64, row: usize| base + (h * f.rows * row) as u64;
        w[0][h] = (read(s, at(dptr(&f.k8), 128), n * 128)?, read(s, at(dptr(&f.ks), 4), n * 4)?);
        w[1][h] = (read(s, at(dptr(&f.v8), 128), n * 128)?, read(s, at(dptr(&f.vs), 4), n * 4)?);
    }
    Ok(w)
}

/// What [`window`] must hold for K / V rows `x[kv * 2 + head]`, whole multiples of 32 rows.
fn host_window(x: &[Vec<f32>; 4]) -> Window {
    let mut w = Window::default();
    for h in 0..2 {
        for row in x[h].chunks(32) {
            let (c, s) = mx8_block(row);
            w[0][h].0.extend(c);
            w[0][h].1.push(s);
        }
        for b in x[2 + h].chunks(32 * 128) {
            let cols: Vec<(Vec<u8>, u8)> = (0..128).map(|c| mx8_block(&(0..32).map(|r| b[r * 128 + c]).collect::<Vec<_>>())).collect();
            w[1][h].0.extend((0..32 * 128).map(|i| cols[i % 128].0[i / 128]));
            w[1][h].1.extend(cols.iter().map(|c| c.1));
        }
    }
    w
}

fn same_window(got: &Window, want: &Window, what: &str) {
    for (i, (g, w)) in got.iter().flatten().zip(want.iter().flatten()).enumerate() {
        assert!(g.0.len() == w.0.len() && g.1.len() == w.1.len(), "{what}: sizes");
        if let Some(j) = (0..g.0.len()).find(|&j| g.0[j] != w.0[j]) {
            panic!("{what}: part {i} row {} channel {}: code {:02x}, host {:02x}", j / 128, j % 128, g.0[j], w.0[j]);
        }
        if let Some(j) = (0..g.1.len()).find(|&j| g.1[j] != w.1[j]) {
            panic!("{what}: part {i} scale {j}: {:02x}, host {:02x}", g.1[j], w.1[j]);
        }
    }
}

/// Committed tiles: every code byte under every scale byte (zero, smallest and largest included), neighbours of very
/// different size; bit for bit, at aligned sources, and nothing written past them.
#[test]
fn fp8_expansion_equals_host() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let rig = Rig::new(&s, cfg(4096, 2048, FP8), 1, AttnPath::Fast)?;
    let (l, f) = (&rig.kv.layers[1], rig.x.as_ref().unwrap().fp8().unwrap());
    let rnd = |i: usize| ((i as u64).wrapping_mul(0x9e3779b97f4a7c15) >> 53) as u8;
    let n = 4 * l.rows;
    let mut codes: Vec<u8> = (0..n * 64).map(rnd).collect();
    // Finite scales; rows 2048.. keep theirs within a factor of 4, so that codes are dense in the normal range too.
    let mut scales: Vec<u8> = (0..n * 8).map(|i| if i / 8 % l.rows < 2048 { (rnd(i + 12345) & 0x7f).min(0x7e) } else { 0x38 + (rnd(i + 12345) & 15) }).collect();
    for sc in 0..127 {
        for r in 0..4 {
            scales[(sc * 4 + r) * 8..][..8].fill(sc as u8);
            (0..64).for_each(|c| codes[(sc * 4 + r) * 64 + c] = (r * 64 + c) as u8);
        }
    }
    // An all-zero tile.
    for b in 0..4 {
        codes[(b * l.rows + 1024) * 64..][..64 * 64].fill(0);
    }
    write(&s, dptr(&l.kv4), &codes)?;
    write(&s, dptr(&l.kv4s), &scales)?;
    let x = rig.x.as_ref().unwrap();
    for (from, to) in [(0usize, 4096usize), (128, 1024), (2048, 4096), (960, 1088)] {
        fill(&s, dptr(&f.k8), 0x5a, x.bytes())?;
        {
            let ctx = ExecutionContext::new(s.clone());
            quant_fp8(&ctx, &rig.kv, 1, f, from, to)?;
            sync(&s)?;
        }
        let rows: [Vec<f32>; 4] = std::array::from_fn(|b| {
            (from * 128..to * 128)
                .map(|i| {
                    let i = b * l.rows * 128 + i;
                    nvfp4_value((codes[i / 2] >> (4 * (i % 2))) & 15, scales[i / 16]) as f32
                })
                .collect()
        });
        let n = to - from;
        let got = window(&s, f, (n + 64).min(f.rows))?;
        let cut = |w: &Window, a: usize, b: usize| -> Window { w.clone().map(|k| k.map(|(c, s)| (c[a * 128..b * 128].to_vec(), s[a * 4..b * 4].to_vec()))) };
        same_window(&cut(&got, 0, n), &host_window(&rows), &format!("{from}..{to}"));
        let rest = cut(&got, n, (n + 64).min(f.rows));
        assert!(rest.iter().flatten().all(|(c, s)| c.iter().chain(s).all(|&b| b == 0x5a)), "{from}..{to}: rows past the end written");
        println!("{from}..{to}: exact");
    }
    Ok(())
}

/// Softmax attention of query codes over a window in f64, its operands as the device holds them, `P` rounded to e4m3 at
/// 2^-8 below the running maximum of the 128-key tiles as in the kernel; times the gate.
fn fp8_reference(q: &[f64], gate: &[f32], w: &Window, kvh: usize, p: usize) -> Vec<f64> {
    let [k, v] = [0, 1].map(|i| &w[i][kvh]);
    let sc = |b: u8| 2f64.powi(b as i32 - 127);
    let score = |j: usize| -> f64 {
        (0..128).map(|c| q[c] * e4m3(k.0[j * 128 + c]) as f64 * sc(k.1[j * 4 + c / 32])).sum::<f64>() * 3.87 / 128f64.sqrt()
    };
    let (mut m, mut l, mut acc) = (f64::MIN, 0.0, vec![0.0f64; 128]);
    for t in (0..=p).step_by(FP8_TILE) {
        let s: Vec<f64> = (t..(t + FP8_TILE).min(p + 1)).map(score).collect();
        let m1 = s.iter().cloned().fold(m, f64::max);
        let a = if m == f64::MIN { 0.0 } else { (m - m1).exp() };
        (l, m) = (l * a, m1);
        acc.iter_mut().for_each(|x| *x *= a);
        for (i, s) in s.iter().enumerate() {
            let x = (s - m).exp();
            l += x;
            let x = e4m3(to_e4m3((x * 256.0) as f32)) as f64 / 256.0;
            if x != 0.0 {
                let j = t + i;
                (0..128).for_each(|c| acc[c] += x * e4m3(v.0[j * 128 + c]) as f64 * sc(v.1[j / 32 * 128 + c]));
            }
        }
    }
    acc.iter().zip(gate).map(|(a, &g)| a / l / (1.0 + (-g as f64).exp())).collect()
}

/// Whole attention calls at aligned and unaligned starts and ends: the K / V window is the host's quantization of the rows
/// it was made of (merged in the tile that holds `pos0`, zeros behind the block), Q that of the f16 queries, and the output
/// follows the f64 model of the same arithmetic. Poison in every stale cache row and in the whole scratch.
#[test]
fn fp8_attention_equals_reference() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let host = HostRef::new(1, 1, false, 4161 + 2048);
    let (mut worst, mut exact, mut count) = (0.0f64, 0.0f64, 0usize);
    for t in [17usize, 95, 1000, 2048] {
        let mut f8 = Rig::new(&s, cfg(4161 + t, t.max(64), FP8), 1, AttnPath::Fast)?;
        let mut f16r = Rig::new(&s, cfg(4161 + t, t.max(64), OWN), 1, AttnPath::Fast)?;
        for pos0 in [0usize, 1, 31, 33, 64, 127, 128, 1057, 4161] {
            for r in [&mut f8, &mut f16r] {
                r.feed(pos0, t.max(64))?;
                r.poison(0)?;
            }
            let x = f8.x.as_ref().unwrap();
            fill(&s, dptr(x.tensor()), 0xff, x.bytes())?;
            let out = f8.block(t, 0)?.swap_remove(1);
            f16r.block(t, 0)?;
            let n = (pos0 + t).next_multiple_of(FP8_TILE);
            let f = f8.x.as_ref().unwrap().fp8().unwrap();
            let got = window(&s, f, n)?;
            // The staged rows: committed ones decoded, the block's own exact.
            let (mixed, sr) = (pos0 / 64 * 64, f.stage.shape()[1] as usize);
            let stage: Vec<f16> = read(&s, dptr(&f.stage), 4 * sr * 128)?;
            let rows: [Vec<f32>; 4] = std::array::from_fn(|b| {
                let mut v = vec![0.0f32; n * 128];
                for p in 0..pos0 + t {
                    let r = &host.rows[p];
                    let (q, e) = if b < 2 { (&r.kq[b], &r.k[b]) } else { (&r.vq[b - 2], &r.v[b - 2]) };
                    let want = if p < pos0 { q } else { e };
                    let dst = &mut v[p * 128..][..128];
                    if p < mixed {
                        dst.iter_mut().zip(want).for_each(|(d, &w)| *d = w as f32);
                    } else {
                        dst.iter_mut().zip(&stage[(b * sr + p - mixed) * 128..][..128]).for_each(|(d, x)| *d = x.to_f32());
                        assert!(dst.iter().zip(want).all(|(d, w)| (*d as f64 - w).abs() <= 2e-3 * w.abs().max(1e-3)), "{t} at {pos0}: staged row {p}");
                    }
                }
                v
            });
            same_window(&got, &host_window(&rows), &format!("{t} rows at {pos0}"));
            // Queries.
            let q16: Vec<f16> = read(&s, dptr(&f16r.sc.q), t * Q_DIM)?;
            let cap = f8.sc.q.shape()[0] as usize;
            let qc: Vec<u8> = read(&s, dptr(&f8.sc.q), t * Q_DIM)?;
            let qs: Vec<u8> = read(&s, dptr(&f8.sc.q) + (cap * Q_DIM) as u64, t * 128)?;
            // They are quantized from f32, so a value that f16 rounds onto a tie may go either way.
            let mut ties = 0;
            for (i, b) in q16.chunks(32).enumerate() {
                let b: Vec<f32> = b.iter().map(|x| x.to_f32()).collect();
                let (c, e) = mx8_block(&b);
                let d = &qc[i * 32..][..32];
                if c == d && e == qs[i] {
                    continue;
                }
                let v = |c: u8, s: u8| e4m3(c) * 2f32.powi(s as i32 - 127);
                for j in 0..32 {
                    let (host, dev) = (v(c[j], e), v(d[j], qs[i]));
                    assert!(
                        (dev - b[j]).abs() <= (host - b[j]).abs() + b[j].abs() * 2f32.powi(-10),
                        "{t} at {pos0}: query row {} block {} channel {j}: {} is {dev}, host {host}", i / 128, i % 128, b[j]
                    );
                    ties += (host != dev) as usize;
                }
            }
            // One f16 in 128 is a tie between e4m3 values; half of them go the other way.
            assert!(ties <= t * Q_DIM / 200, "{t} at {pos0}: {ties} query codes differ");
            for r in (0..t).step_by((t / 6).max(1) | 1).chain([t - 1]) {
                let gate = &proj_row(1, 1, pos0 + r)[Q_DIM + 512..];
                let mut want = Vec::new();
                for h in 0..32 {
                    let q: Vec<f64> = (0..128).map(|c| e4m3(qc[r * Q_DIM + h * 128 + c]) as f64 * 2f64.powi(qs[r * 128 + h * 4 + c / 32] as i32 - 127)).collect();
                    want.extend(fp8_reference(&q, &gate[h * 128..][..128], &got, h / 16, pos0 + r));
                }
                worst = worst.max(rel_l2(&out[r], &want));
                exact += rel_l2(&out[r], &host.out(pos0 + r, 2048, true, pos0)).powi(2);
                count += 1;
                assert!(rel_l2(&out[r], &want) < 2e-3, "{t} rows at {pos0}: row {r}: rel L2 {:.2e} to the reference", rel_l2(&out[r], &want));
            }
        }
        println!("{t} rows: operands exact; output so far at most {worst:.2e} from the f64 model, {:.2e} rms from exact attention", (exact / count as f64).sqrt());
    }
    Ok(())
}

/// Saturating the block's own rows: zero, tiny and huge values in K and V give finite outputs and the host's codes.
#[test]
fn fp8_extreme_rows() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut rig = Rig::new(&s, cfg(4096, 256, FP8), 1, AttnPath::Fast)?;
    rig.feed(40, 40)?;
    let mut rows: Vec<f32> = (40..240).flat_map(|p| proj_row(1, 1, p)).collect();
    for (r, row) in rows.chunks_mut(QKVG_ROWS).enumerate() {
        let f = match r / 25 {
            0 => 0.0,
            1 => 1e-7,
            2 => 1e-4,
            3 => 5e3, // up to 5e4, near the largest f16
            _ => [1e-6, 1.0, 1e3, 0.0][r % 4],
        };
        row[Q_DIM + 256..Q_DIM + 512].iter_mut().for_each(|x| *x *= f);
        if r / 25 == 5 {
            row[Q_DIM..Q_DIM + 256].iter_mut().enumerate().for_each(|(c, x)| *x *= if c % 32 == 0 { 1e4 } else { 1e-3 });
        }
        if r / 25 == 6 {
            row[Q_DIM..Q_DIM + 256].fill(0.0);
        }
    }
    let out = rig.raw_block(1, &rows)?;
    assert!(out.iter().flatten().all(|v| v.is_finite()));
    let f = rig.x.as_ref().unwrap().fp8().unwrap();
    let sr = f.stage.shape()[1] as usize;
    let stage: Vec<f16> = read(&s, dptr(&f.stage), 4 * sr * 128)?;
    // pos0 = 40: everything is staged.
    let x: [Vec<f32>; 4] = std::array::from_fn(|b| (0..256 * 128).map(|i| if i / 128 < 240 { stage[b * sr * 128 + i].to_f32() } else { 0.0 }).collect());
    let max = x[2].iter().fold(0.0f32, |a, v| a.max(v.abs()));
    assert!(max > 1e4 && x[2].iter().any(|v| *v != 0.0 && v.abs() < 1e-6), "the inputs are not extreme: {max}");
    same_window(&window(&s, f, 256)?, &host_window(&x), "extreme rows");
    Ok(())
}

fn fill(s: &Arc<Stream>, p: u64, byte: u8, n: usize) -> Result<()> {
    // SAFETY: the caller passes `n` live bytes.
    unsafe { memset_d8_async(p, byte, n, s) }.map_err(|e| anyhow::anyhow!("{e:?}"))?;
    sync(s)
}

/// Every code byte under every scale byte, as the host decodes them, bit for bit; nothing past the last whole tile.
#[test]
fn expansion_equals_host_decode() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let rig = Rig::new(&s, KvConfig { expand: true, ..cfg(4096, 2048, OWN) }, 1, AttnPath::Fast)?;
    let (l, x) = (&rig.kv.layers[1], rig.x.as_ref().unwrap());
    // Bytes of a multiplicative sequence; the first rows hold each scale (0 and the smallest and largest ones included)
    // with all 256 code bytes.
    let rnd = |i: usize| ((i as u64).wrapping_mul(0x9e3779b97f4a7c15) >> 53) as u8;
    let n = 4 * l.rows;
    let mut codes: Vec<u8> = (0..n * 64).map(rnd).collect();
    let mut scales: Vec<u8> = (0..n * 8).map(|i| rnd(i + 12345) & 0x7f).collect();
    for sc in 0..128 {
        for r in 0..4 {
            scales[(sc * 4 + r) * 8..][..8].fill(sc as u8);
            (0..64).for_each(|c| codes[(sc * 4 + r) * 64 + c] = (r * 64 + c) as u8);
        }
    }
    write(&s, dptr(&l.kv4), &codes)?;
    write(&s, dptr(&l.kv4s), &scales)?;
    for (from, to) in [(0, 4096), (0, 1), (0, 64), (0, 65), (128, 1000), (2048, 4095), (64, 64)] {
        fill(&s, dptr(x.tensor()), 0x5a, x.rows() * KvExpand::ROW_BYTES)?;
        {
            let ctx = ExecutionContext::new(s.clone());
            expand(&ctx, &rig.kv, 1, x, from, to)?;
            sync(&s)?;
        }
        let got: Vec<u16> = read(&s, dptr(x.tensor()), 4 * x.rows() * 128)?;
        let live = (to - from).next_multiple_of(64);
        let mut nan = 0;
        for b in 0..4 {
            for r in 0..x.rows() {
                let g = &got[(b * x.rows() + r) * 128..][..128];
                if r >= live {
                    assert!(g.iter().all(|&v| v == 0x5a5a), "{from}..{to}: row {r} of block {b} written");
                    continue;
                }
                let src = b * l.rows + from + r;
                for (c, &v) in g.iter().enumerate() {
                    let sc = scales[src * 8 + c / 16];
                    let code = (codes[src * 64 + c / 2] >> (4 * (c % 2))) & 15;
                    if sc == 0x7f {
                        nan += 1;
                        assert!(f16::from_bits(v).is_nan(), "{from}..{to}: scale 7f, code {code}: {v:04x}");
                    } else {
                        let w = f16::from_f64(nvfp4_value(code, sc));
                        assert_eq!(v, w.to_bits(), "{from}..{to}: block {b} row {r} channel {c}: code {code} scale {sc:02x}");
                    }
                }
            }
        }
        println!("{from}..{to}: exact ({nan} NaN)");
    }
    Ok(())
}

/// Chunks at aligned and unaligned starts behind poisoned stale rows and a poisoned scratch: several passes give the bits
/// of one, and the error against the f64 reference is no larger than the older path's.
#[test]
fn chunk_boundaries_and_passes() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let starts = [0usize, 1, 63, 64, 65, 8257];
    let host = HostRef::new(1, 1, false, 8257 + 8192);
    // Sums of squared relative errors, new and old path, over all cases.
    let (mut all, mut rows) = ([0.0f64; 2], 0usize);
    for t in [17usize, 64, 2047, 2048, 8192] {
        let c = KvConfig { expand: true, ..cfg(8257 + t, t.max(64), OWN) };
        let mut new = Rig::new(&s, c.clone(), 1, AttnPath::Fast)?;
        let mut old = Rig::new(&s, KvConfig { expand: false, ..c.clone() }, 1, AttnPath::Fast)?;
        for (i, pos0) in starts.into_iter().enumerate() {
            new.feed(pos0, t.max(64))?;
            old.feed(pos0, t.max(64))?;
            let run = |r: &mut Rig, limit: Option<usize>| -> Result<Vec<Vec<f16>>> {
                r.poison(0)?;
                if let Some(x) = &mut r.x {
                    x.set_limit(limit)?;
                    fill(&s, dptr(x.tensor()), 0x7e, x.rows() * KvExpand::ROW_BYTES)?;
                }
                Ok(r.block(t, 0)?.swap_remove(1))
            };
            let a = run(&mut new, None)?;
            assert!(a.iter().flatten().all(|v| v.is_finite()), "{t} rows at {pos0}");
            let least = (t + 64).next_multiple_of(64);
            let room = new_rows(&c);
            for limit in [least, least + 64, 2 * least, 4096 + least].into_iter().filter(|&l| l <= room) {
                assert!(bits(&run(&mut new, Some(limit))?) == bits(&a), "{t} rows at {pos0} in passes of {limit}");
            }
            let b = run(&mut old, None)?;
            let (mut e, mut n) = ([0.0f64; 2], 0);
            let step = (t / 40).max(1) | 1;
            for r in (0..t).step_by(step).chain([t - 1]) {
                let w = host.out(pos0 + r, 2048, true, pos0);
                for (e, o) in e.iter_mut().zip([&a, &b]) {
                    let d = rel_l2(&o[r], &w);
                    assert!(d < 1e-3, "{t} rows at {pos0}: row {r} rel L2 {d:.2e}");
                    *e += d * d;
                }
                n += 1;
            }
            println!("{t:>5} rows at {pos0:>5} (case {i}): rms rel L2 new {:.3e} old {:.3e}", (e[0] / n as f64).sqrt(), (e[1] / n as f64).sqrt());
            (all[0] += e[0], all[1] += e[1], rows += n);
        }
    }
    let [a, b] = all.map(|e| (e / rows as f64).sqrt());
    println!("all {rows} rows: rms rel L2 new {a:.4e} old {b:.4e}, ratio {:.4}", a / b);
    assert!(a <= b * 1.01, "the expanded path is less accurate: {a:.4e} against {b:.4e}");
    Ok(())
}

/// The same for the MXFP8 path, where the f16 one is the yardstick: several passes give the bits of one, a poisoned scratch
/// changes nothing, and another chunk of a local layer in between neither.
#[test]
fn fp8_chunk_boundaries_and_passes() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    for t in [17usize, 64, 2047, 2048, 8192] {
        let c = cfg(8257 + t, t.max(64), FP8);
        let mut new = Rig::new(&s, c.clone(), 1, AttnPath::Fast)?;
        let mut old = Rig::new(&s, KvConfig { fp8: false, ..c.clone() }, 1, AttnPath::Fast)?;
        for pos0 in [0usize, 1, 63, 64, 65, 127, 129, 8257] {
            new.feed(pos0, t.max(64))?;
            old.feed(pos0, t.max(64))?;
            let run = |r: &mut Rig, limit: Option<usize>, byte: u8, pattern: usize| -> Result<Vec<Vec<f16>>> {
                r.poison(pattern)?;
                if let Some(x) = &mut r.x {
                    x.set_limit(limit)?;
                    fill(&s, dptr(x.tensor()), byte, x.bytes())?;
                }
                Ok(r.block(t, 0)?.swap_remove(1))
            };
            let a = run(&mut new, None, 0xff, 0)?;
            assert!(a.iter().flatten().all(|v| v.is_finite()), "{t} rows at {pos0}");
            assert!(bits(&run(&mut new, None, 0, 2)?) == bits(&a), "{t} rows at {pos0}: depends on stale memory");
            let least = (t + 64).next_multiple_of(64);
            let mut n = 0;
            for limit in [least, least + 64, 2 * least, 4096 + least].into_iter().filter(|&l| l <= new_rows(&c)) {
                assert!(bits(&run(&mut new, Some(limit), 0x7e, 1)?) == bits(&a), "{t} rows at {pos0} in passes of {limit}");
                n += 1;
            }
            let b = run(&mut old, None, 0x7e, 0)?;
            let d: f64 = a.iter().zip(&b).map(|(a, b)| rel_l2(a, &b.iter().map(|x| x.to_f64()).collect::<Vec<_>>()).powi(2)).sum();
            let d = (d / t as f64).sqrt();
            println!("{t:>5} rows at {pos0:>5}: {n} pass lengths identical, rms rel L2 to f16 attention {d:.3e}");
            // These keys give scores of standard deviation 3.87 over thousands of random values: rounding Q (0.027) and K (0.024)
            // moves each weight by 0.036 x 3.87 = 14%, independently.
            assert!(d < 0.16, "{t} rows at {pos0}: {d:.2e} from f16 attention");
        }
    }
    Ok(())
}

/// Real Q / K / V at up to 294,912 keys (`GLIMMER_LONG_DUMPS`: directory of `scripts/glimmer_long_attn.py dump`): errors of
/// the attention output against exact f16 attention over exact K / V, which must be those its `probe` emulated
/// (`probe.json` there), layer by layer. `GLIMMER_LONG_LAYER`: one of them.
#[test]
fn fp8_errors_on_real_dumps() -> Result<()> {
    let Some(dir) = std::env::var_os("GLIMMER_LONG_DUMPS") else {
        println!("GLIMMER_LONG_DUMPS not set: skipped");
        return Ok(());
    };
    let Some(s) = gpu() else { return Ok(()) };
    const ENDS: [usize; 8] = [8192, 16384, 24576, 32768, 122_880, 131_072, 286_720, 294_912];
    const T: usize = 2048;
    let only: Option<usize> = std::env::var("GLIMMER_LONG_LAYER").ok().map(|v| v.parse().unwrap());
    let mut sums = vec![[[0.0f64; 2]; 2]; ENDS.len()];
    const LAYERS: [usize; 5] = [3, 15, 27, 39, 51];
    let probe: serde_json::Value = serde_json::from_slice(&std::fs::read(std::path::Path::new(&dir).join("probe.json"))?)?;
    let expected = |end: usize, mode: &str, layer: usize| -> f64 {
        let e = probe.as_array().unwrap().iter().find(|e| e["end"] == end && e["mode"] == mode).unwrap();
        e["layers"][LAYERS.iter().position(|&l| l == layer).unwrap()].as_f64().unwrap()
    };
    for layer in LAYERS.into_iter().filter(|l| only.is_none_or(|o| o == *l)) {
        let data = std::fs::read(std::path::Path::new(&dir).join(format!("L{layer}.safetensors")))?;
        let st = safetensors::SafeTensors::deserialize(&data)?;
        let half = |d: &[u8], i: usize| f16::from_bits(u16::from_le_bytes([d[2 * i], d[2 * i + 1]])).to_f32();
        let (k, v) = (st.tensor("k")?, st.tensor("v")?);
        let n = k.shape()[1];
        assert_eq!(k.shape(), &[2, n, 128]);
        let mut rigs = Vec::new();
        for fmt in ["f16", OWN, FP8] {
            let mut c = cfg(n, T, fmt);
            c.kinds = vec![LayerKind::Global];
            rigs.push(Rig::new(&s, c, 1, AttnPath::Fast)?);
        }
        for a in (0..n).step_by(T) {
            let at = ENDS.iter().position(|&e| e == a + T);
            let q = match at {
                Some(i) => Some(st.tensor(&format!("q{}", ENDS[i]))?),
                None => None,
            };
            let mut rows = vec![0.0f32; T * QKVG_ROWS];
            for (r, row) in rows.chunks_mut(QKVG_ROWS).enumerate() {
                for h in 0..2 {
                    for c in 0..128 {
                        row[Q_DIM + h * 128 + c] = half(k.data(), (h * n + a + r) * 128 + c);
                        row[Q_DIM + 256 + h * 128 + c] = half(v.data(), (h * n + a + r) * 128 + c);
                    }
                }
                // Open gates.
                row[Q_DIM + 512..].fill(60.0);
                if let (Some(q), 0) = (&q, r % 8) {
                    (0..Q_DIM).for_each(|i| row[i] = half(q.data(), (i / 128 * (T / 8) + r / 8) * 128 + i % 128));
                }
            }
            let outs = rigs.iter_mut().map(|r| r.raw_block(0, &rows)).collect::<Result<Vec<_>>>()?;
            let Some(i) = at else { continue };
            let mut line = format!("layer {layer:>2} {:>6} keys:", ENDS[i]);
            for (m, name, mode) in [(1, "NVFP4 KV", "NVFP4 KV, exact attn"), (2, "NVFP4 KV + MXFP8 attention", "KV4, mx8 const")] {
                let (mut e, mut sq) = (0.0, 0.0);
                for r in (0..T).step_by(8) {
                    for (x, w) in outs[m][r].iter().zip(&outs[0][r]) {
                        e += (x.to_f64() - w.to_f64()).powi(2);
                        sq += w.to_f64().powi(2);
                    }
                }
                (sums[i][m - 1][0] += e, sums[i][m - 1][1] += sq);
                let (got, want) = ((e / sq).sqrt(), expected(ENDS[i], mode, layer));
                line += &format!("  {name} {got:.4} (emulated {want:.4})");
                assert!((got / want - 1.0).abs() < 0.05, "{line}");
            }
            println!("{line}");
        }
    }
    for (e, s) in ENDS.iter().zip(&sums) {
        let f = |x: [f64; 2]| (x[0] / x[1]).sqrt();
        println!("pooled {e:>6} keys: NVFP4 KV {:.4}, with MXFP8 attention {:.4}", f(s[0]), f(s[1]));
    }
    Ok(())
}

fn new_rows(c: &KvConfig) -> usize {
    c.max_seq.next_multiple_of(64).max(c.t_max.next_multiple_of(64) + 64)
}

/// The engine's scratch lies over buffers of the MLP: NaN in all of it before every layer's attention changes nothing,
/// padding rows included, and passes cut short give the same bits. Real weights, 8 layers.
#[test]
fn engine_scratch_is_dead_memory() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    drop(s);
    let dir = std::path::PathBuf::from("../hf_models/muse_glimmer_1_5_nvfp4");
    if !dir.join("config.json").exists() {
        grout::glimmer::weights::skip("no checkpoint");
        return Ok(());
    }
    for (arith, fmt) in [("fast", OWN), ("w4a4", OWN), ("w4a4x2", OWN), ("fast", FP8), ("w4a4", FP8), ("w4a4x2", FP8)] {
        let opts = EngineOptions { max_seq: 8192, chunk: 2048, policy: Policy::parse(arith)?, layers: Some(0..8), kv: Some(fmt.into()), ..Default::default() };
        let mut e = Engine::load(&dir, &opts)?;
        let st = e.stream().clone();
        let bytes = e.expansion_bytes();
        assert!(bytes > 100 << 20, "no expansion scratch");
        let mut run = |probed: bool, poison: bool, limit: Option<usize>| -> Result<Vec<u32>> {
            e.reset();
            e.limit_pass(limit)?;
            let mut swiglu: Option<(u64, usize)> = None;
            let mut res = Vec::new();
            for t in [2048usize, 1003, 17, 1999] {
                let ids: Vec<u32> = (e.len()..e.len() + t).map(|p| ((p * 7919 + 13) % 199_000) as u32).collect();
                let mut probe = |_: usize, name: &str, p: ProbeT| -> Result<()> {
                    match p {
                        ProbeT::F16(x) if name == "down_in" => swiglu = Some((dptr(x), x.shape().iter().map(|&d| d as usize).product::<usize>() * 2)),
                        ProbeT::F32(x) if name == "qkvg" && poison => {
                            let cap = x.shape()[0] as usize;
                            // The MLP's part of the projection buffer, `y` and the staged weights.
                            fill(&st, dptr(x) + (cap * QKVG_ROWS * 4) as u64, 0xff, bytes)?;
                            if let Some((p, n)) = swiglu {
                                fill(&st, p, 0xff, n)?;
                            }
                        }
                        _ => {}
                    }
                    Ok(())
                };
                let mut opts = BlockOpts::default();
                if probed {
                    opts.probe = Some(&mut probe);
                }
                e.forward_block(&ids, BlockKind::Prefill, &mut opts)?;
                res.extend(e.read_logits(t - 17, 17)?.iter().map(|v| v.to_bits()));
                e.commit(t)?;
            }
            let last = res.iter().map(|&b| f32::from_bits(b)).find(|v| !v.is_finite());
            assert!(last.is_none(), "{arith}: non-finite logits");
            Ok(res)
        };
        let want = run(true, false, None)?;
        // Without probes `w4a4x2` quantizes in the norms, so its codes reach the scratch by another way.
        assert!(run(false, false, None)? == want, "{arith} {fmt}: probes changed the logits");
        assert!(run(true, true, None)? == want, "{arith} {fmt}: a poisoned scratch changed the logits");
        assert!(run(true, true, Some(2112))? == want, "{arith} {fmt}: several passes changed the logits");
        println!("{arith} {fmt}: {} logits identical with a poisoned scratch, in one pass and in several", want.len());
    }
    Ok(())
}
