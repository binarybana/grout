//! `glimmer::attn` against a host f64 reference, and its block-size invariance.
//!
//! Run: `gpu-run -m "glimmer attn tests" -M 8 -- <binary> --test-threads 1`.

mod glimmer_util;

use anyhow::Result;
use glimmer_util::*;
use grout::cuda_graph_cond::PlainGraph;
use grout::glimmer::attn::*;

/// Relative L2 allowed against the f64 reference: P is rounded to f16 and the output is f16 (measured <= 4e-4).
const TOL: f64 = 1e-3;
const FORMATS: [&str; 3] = ["f16", "nvfp4", "nvfp4,own"];

fn check(r: &HostRef, out: &[Vec<f16>], first: usize, ps: &[usize], nv: bool, exact_from: impl Fn(usize) -> usize, what: &str) {
    let mut worst = (0.0f64, 0);
    for &p in ps {
        let e = rel_l2(&out[p - first], &r.out(p, 2048, nv, exact_from(p)));
        if e > worst.0 || e.is_nan() {
            worst = (e, p);
        }
    }
    println!("{what}: worst rel L2 {:.2e} at {}", worst.0, worst.1);
    assert!(worst.0 < TOL, "{what}: rel L2 {:.3e} at position {}", worst.0, worst.1);
}

use cutile::core::f16;

/// Prefill in several partitions: every one matches the reference at sampled rows around the window and wrap points.
#[test]
fn prefill_matches_reference() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let n = 8400;
    let hosts = [HostRef::new(1, 0, true, n), HostRef::new(1, 1, false, n)];
    let ps: Vec<usize> =
        [0, 1, 15, 63, 64, 700, 2046, 2047, 2048, 2049, 2111, 4094, 4095, 4096, 4097, 6143, 6144, 8191, 8192, 8193, n - 1].to_vec();
    for fmt in FORMATS {
        for chunk in [2048, 1000, 300, 4096] {
            let mut rig = Rig::new(&s, cfg(n, chunk, fmt), 1, AttnPath::Reference)?;
            let out = rig.feed(n, chunk)?;
            let nv = fmt != "f16";
            let own = move |p: usize| if fmt == "nvfp4,own" { p / chunk * chunk } else { usize::MAX };
            check(&hosts[0], &out[0], 0, &ps, false, own, &format!("local {fmt} chunk {chunk}"));
            check(&hosts[1], &out[1], 0, &ps, nv, own, &format!("global {fmt} chunk {chunk}"));
        }
    }
    Ok(())
}

fn paths() -> Vec<AttnPath> {
    vec![AttnPath::Reference, AttnPath::Fast]
}

/// Serial decode == one block of M rows, bit for bit, for every M and at window / wrap / tile boundaries: outputs and
/// the cache rows written.
#[test]
fn rows_do_not_depend_on_block_size() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    for path in paths() {
        for fmt in ["f16", "nvfp4"] {
            for base in [0, 1, 50, 2040, 4090, 8180] {
                let mut rig = Rig::new(&s, cfg(8400, 2048, fmt), 2, path)?;
                rig.feed(base, 2048)?;
                let end = base + 16;
                let mut serial = vec![Vec::new(); 2];
                for _ in base..end {
                    for (a, b) in serial.iter_mut().zip(rig.block(1, 1)?) {
                        a.extend(b);
                    }
                }
                let caches = [rig.cache(0, base..end)?, rig.cache(1, base..end)?];
                for m in 1..=16 {
                    for off in [16 - m, 0] {
                        rig.feed(end, 16)?;
                        rig.kv.truncate(base + off)?;
                        let b = rig.block(m, m)?;
                        for layer in 0..2 {
                            assert!(
                                bits(&b[layer]) == bits(&serial[layer][off..off + m]),
                                "{path:?} {fmt} layer {layer}: {m} rows at {} differ from serial",
                                base + off
                            );
                            let want = &caches[layer];
                            let got = rig.cache(layer, base..base + off + m)?;
                            for (g, w) in got.chunks(off + m).zip(want.chunks(16)) {
                                assert!(g == &w[..off + m], "{path:?} {fmt} layer {layer}: cache after {m} rows");
                            }
                        }
                    }
                }
            }
            println!("{path:?} {fmt}: M = 1..16 bit-identical to serial decode");
        }
    }
    Ok(())
}

/// Decode / verify blocks against the reference, on both paths.
#[test]
fn blocks_match_reference() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let n = 8400;
    let hosts = [HostRef::new(3, 0, true, n), HostRef::new(3, 1, false, n)];
    for path in paths() {
        for fmt in FORMATS {
            for (base, m) in [(0, 1), (0, 16), (63, 3), (2040, 16), (2047, 1), (2048, 1), (4090, 13), (8191, 2), (8384, 16)] {
                let mut rig = Rig::new(&s, cfg(n, 2048, fmt), 3, path)?;
                rig.feed(base, 2048)?;
                let out = rig.block(m, m)?;
                let ps: Vec<usize> = (base..base + m).collect();
                let own = move |_| if fmt == "nvfp4,own" { base } else { usize::MAX };
                check(&hosts[0], &out[0], base, &ps, false, own, &format!("{path:?} local {fmt} {base}+{m}"));
                check(&hosts[1], &out[1], base, &ps, fmt != "f16", own, &format!("{path:?} global {fmt} {base}+{m}"));
            }
        }
    }
    Ok(())
}

/// Cache contents against the host encode: f16 exactly rounded K / V up to 1 ulp (sin / cos, rsqrt), NVFP4 V codes
/// and scales exactly.
#[test]
fn cache_contents_match_reference() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let n = 2200;
    let host = HostRef::new(4, 1, false, n);
    let mut rig = Rig::new(&s, cfg(n, 2048, "nvfp4"), 4, AttnPath::Reference)?;
    rig.feed(n, 777)?;
    let rows = rig.cache(1, 0..n)?;
    let (codes, scales) = rows.split_at(4 * n);
    let mut k_diff = 0usize;
    for b in 0..4 {
        for p in 0..n {
            let (c, sc) = (&codes[b * n + p], &scales[b * n + p]);
            let got: Vec<f64> = (0..128).map(|i| nvfp4_value((c[i / 2] >> (4 * (i % 2))) & 15, sc[i / 16])).collect();
            let want = if b < 2 { &host.rows[p].kq[b] } else { &host.rows[p].vq[b - 2] };
            if b < 2 {
                // K went through rsqrt: a value on a rounding boundary may fall either way.
                k_diff += got.iter().zip(want).filter(|(g, w)| g != w).count();
            } else {
                assert!(&got == want, "V head {} position {p}", b - 2);
            }
        }
    }
    println!("NVFP4 V exact; K: {k_diff} of {} channels differ from the host encode", 2 * n * 128);
    assert!(k_diff < 2 * n * 128 / 10_000);
    Ok(())
}

/// A graph captured at one position replays bit-identically to eager launches at every later one (tile, window and
/// wrap boundaries crossed), for decode and verify blocks.
#[test]
fn graph_replay_equals_eager() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    preload()?;
    for path in paths() {
        for fmt in ["f16", "nvfp4"] {
            for t in [1, 5, 16] {
                let c = cfg(9000, 2048, fmt);
                let (mut eager, mut rig) = (Rig::new(&s, c.clone(), 6, path)?, Rig::new(&s, c, 6, path)?);
                // Captured with an empty cache.
                rig.kv.begin_block(t)?;
                let graphs = (0..2)
                    .map(|l| PlainGraph::capture(&s, |ctx| rig.record(ctx, l, t)))
                    .collect::<Result<Vec<_>>>()?;
                rig.kv.rollback()?;
                for base in [0, 60, 2040, 4090, 8185] {
                    eager.feed(base, 2048)?;
                    rig.feed(base, 2048)?;
                    let want = eager.block(t, t)?;
                    let pos0 = rig.kv.begin_block(t)?;
                    rig.step.set_chunk(&s, pos0, t)?;
                    for l in 0..2 {
                        rig.load(l, pos0..pos0 + t)?;
                        // SAFETY: every buffer belongs to `rig`.
                        unsafe { graphs[l].launch(&s)? };
                        sync(&s)?;
                        assert!(bits(&rig.out_rows(t)?) == bits(&want[l]), "{path:?} {fmt} layer {l}: {t} rows at {base}");
                    }
                    rig.kv.commit(t)?;
                }
            }
        }
    }
    Ok(())
}

/// The last rows of a 1M-token global cache (element offsets past 2^29, bytes past 2^30 per layer): a needle at the
/// far end and one at position 0 are both found, on both paths and formats.
#[test]
fn one_million_positions() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let n = 1 << 20;
    for path in paths() {
        for fmt in ["f16", "nvfp4"] {
            for t in [1, 16, 64] {
                let mut rig = Rig::new(&s, cfg(n, 2048, fmt), 8, path)?;
                // Zero K and V everywhere except one needle: K = +-1 pattern, V = 2.
                let pat: Vec<f32> = (0..128).map(|i| if (i * 7) % 5 < 2 { 1.0 } else { -1.0 }).collect();
                let mut row = vec![0.0f32; QKVG_ROWS];
                for h in 0..32 {
                    row[h * 128..][..128].copy_from_slice(&pat);
                }
                row[Q_DIM + 512..].fill(40.0);
                let mut needle = row.clone();
                for h in 0..2 {
                    needle[Q_DIM + h * 128..][..128].copy_from_slice(&pat);
                    needle[Q_DIM + 256 + h * 128..][..128].fill(2.0);
                }
                for at in [0, n - t - 1] {
                    rig.kv.reset();
                    zero_cache(&rig, 1)?;
                    while rig.kv.len() < at {
                        let b = 2048.min(at - rig.kv.len());
                        rig.kv.begin_block(b)?;
                        rig.kv.commit(b)?;
                    }
                    rig.raw_block(1, &needle)?;
                    while rig.kv.len() < n - t {
                        let b = 2048.min(n - t - rig.kv.len());
                        rig.kv.begin_block(b)?;
                        rig.kv.commit(b)?;
                    }
                    let out = rig.raw_block(1, &row.repeat(t))?;
                    // Score of the needle: 3.87 * sqrt(128) = 43.8 nats against 1M zeros (13.9): weight 1 - 1e-13.
                    for (r, o) in out.iter().enumerate() {
                        assert!(o.iter().all(|x| (x.to_f32() - 2.0).abs() < 0.01), "{path:?} {fmt} t {t}: needle at {at}, row {r}: {:?}", &o[..4]);
                    }
                }
            }
            println!("{path:?} {fmt}: needles at 0 and 1M found");
        }
    }
    Ok(())
}
