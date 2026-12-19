//! Prefill attention over the NVFP4 cache through `attn::KvExpand`: the decoded rows, chunk boundaries, several passes,
//! and that the engine's aliased scratch is dead memory.
//!
//! Run: `gpu-run -m "glimmer expand tests" -M 10 -- <binary> --test-threads 1`.

mod glimmer_util;

use anyhow::{Context as _, Result};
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
    for arith in ["fast", "w4a4", "w4a4x2"] {
        let opts = EngineOptions { max_seq: 8192, chunk: 2048, policy: Policy::parse(arith)?, layers: Some(0..8), kv: Some(OWN.into()), ..Default::default() };
        let mut e = Engine::load(&dir, &opts)?;
        let st = e.stream().clone();
        let rows = e.one_pass_rows().context("no expansion scratch")?;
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
                            fill(&st, dptr(x) + (cap * QKVG_ROWS * 4) as u64, 0xff, rows * KvExpand::ROW_BYTES)?;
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
        assert!(run(false, false, None)? == want, "{arith}: probes changed the logits");
        assert!(run(true, true, None)? == want, "{arith}: a poisoned scratch changed the logits");
        assert!(run(true, true, Some(2112))? == want, "{arith}: several passes changed the logits");
        println!("{arith}: {} logits identical with a poisoned scratch, in one pass and in several", want.len());
    }
    Ok(())
}
