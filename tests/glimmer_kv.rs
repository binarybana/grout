//! Transactional KV (`glimmer::kv`) on the device: rejected, expired and previous-sequence rows never reach a result,
//! and cuts / snapshots continue bit-identically. Host-only state tests are in `src/glimmer/kv.rs`.
//!
//! Run: `gpu-run -m "glimmer kv tests" -M 8 -- <binary> --test-threads 1`.

mod glimmer_util;

use anyhow::Result;
use cutile::core::f16;
use cutile::cuda_core::Stream;
use glimmer_util::*;
use grout::glimmer::attn::*;
use grout::glimmer::kv::*;
use std::sync::Arc;

const PATHS: [AttnPath; 2] = [AttnPath::Reference, AttnPath::Fast];
const FORMATS: [&str; 3] = ["f16", "nvfp4", "nvfp4,own"];
/// Seed of the rejected drafts' history.
const OTHER: u64 = 99;

type Out = Vec<Vec<Vec<f16>>>;

fn same(a: &Out, b: &Out) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| bits(x) == bits(y))
}

fn rig_at(s: &Arc<Stream>, fmt: &str, path: AttnPath, n: usize) -> Result<Rig> {
    let mut r = Rig::new(s, cfg(9000, 2048, fmt), 5, path)?;
    r.feed(n, 2048)?;
    Ok(r)
}

/// Every stale row holds NaN / inf / 65504 before each step; results must equal a clean run's. Covers rows older than
/// the window (positions past 2048), rejected rows and never-written rows.
#[test]
fn poisoned_stale_rows_have_no_effect() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    for path in PATHS {
        for fmt in FORMATS {
            for (i, base) in [0, 5, 2040, 2047, 2048, 4088, 4095, 4096, 6143, 8185, 8192].into_iter().enumerate() {
                let mut clean = rig_at(&s, fmt, path, base)?;
                let mut dirty = rig_at(&s, fmt, path, base)?;
                for (k, (t, keep)) in [(1, 1), (16, 3), (1, 1), (7, 0), (2, 2), (100, 100)].into_iter().enumerate() {
                    dirty.poison(i + k)?;
                    let (a, b) = (clean.block(t, keep)?, dirty.block(t, keep)?);
                    assert!(same(&a, &b), "{path:?} {fmt}: block {t} at {} + step {k} read a stale row", base);
                }
            }
        }
    }
    Ok(())
}

/// Reject after every prefix length of a 16-row draft, then continue with shorter blocks: equal to a run that never
/// drafted. The rejected rows come from another history, then are poisoned.
#[test]
fn rejection_at_every_position() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    for path in PATHS {
        for fmt in ["f16", "nvfp4"] {
            for base in [2040, 4090, 8186] {
                let mut plain = rig_at(&s, fmt, path, base)?;
                let want = plain.feed(base + 40, 1)?;
                let mut r = rig_at(&s, fmt, path, base)?;
                for keep in 0..=16 {
                    r.kv.truncate(base)?;
                    // The accepted prefix is the true history, the rest is not: commit `keep`, then write the wrong rows.
                    if keep > 0 {
                        r.block(keep, keep)?;
                    }
                    r.seed = OTHER;
                    r.block(16, 0)?;
                    r.seed = 5;
                    if keep % 2 == 1 {
                        r.poison(keep)?;
                    }
                    let mut at = keep;
                    for t in [1, 1, 2, 5] {
                        let got = r.block(t, t)?;
                        for l in 0..2 {
                            assert!(
                                bits(&got[l]) == bits(&want[l][at..at + t]),
                                "{path:?} {fmt} layer {l}: {t} rows at {} after keeping {keep} of 16",
                                base + at
                            );
                        }
                        at += t;
                    }
                }
            }
        }
    }
    Ok(())
}

/// A partially accepted block (rows `< keep` committed from the block itself) continues like plain decode.
#[test]
fn partial_commit_continues_like_serial() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    for path in PATHS {
        let mut plain = rig_at(&s, "nvfp4", path, 4090)?;
        let want = plain.feed(4090 + 20, 1)?;
        for keep in 0..=16 {
            let mut r = rig_at(&s, "nvfp4", path, 4090)?;
            let b = r.block(16, keep)?;
            assert_eq!(r.kv.len(), 4090 + keep);
            r.poison(keep)?;
            let c = r.block(3, 3)?;
            for l in 0..2 {
                assert!(bits(&b[l]) == bits(&want[l][..16]), "{path:?} layer {l} draft rows");
                assert!(bits(&c[l]) == bits(&want[l][keep..keep + 3]), "{path:?} layer {l} after keeping {keep}");
            }
        }
    }
    Ok(())
}

/// A new sequence after `reset` equals one in a fresh state, with the old sequence's rows left in place or poisoned.
#[test]
fn reset_starts_clean() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    for path in PATHS {
        for fmt in FORMATS {
            let mut fresh = Rig::new(&s, cfg(9000, 2048, fmt), 7, path)?;
            let want = [fresh.block(1, 1)?, fresh.block(16, 16)?, fresh.block(2048, 2048)?, fresh.block(1, 1)?];
            for poison in [false, true] {
                let mut r = rig_at(&s, fmt, path, 5000)?;
                r.kv.reset();
                r.seed = 7;
                for (w, t) in want.iter().zip([1, 16, 2048, 1]) {
                    if poison {
                        r.poison(t)?;
                    }
                    assert!(same(w, &r.block(t, t)?), "{path:?} {fmt} poison {poison}: block of {t} after reset");
                }
            }
        }
    }
    Ok(())
}

/// Snapshots resume bit-identically after the ring moved on by any phase, from both places and scopes.
#[test]
fn snapshot_resume_is_bit_identical() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    for fmt in ["f16", "nvfp4"] {
        for n in [1, 700, 2047, 2048, 3001, 4096, 4500] {
            let mut r = rig_at(&s, fmt, AttnPath::Fast, n)?;
            let (local, full) = (r.kv.snapshot(&s, Place::Device, Scope::Local)?, r.kv.snapshot(&s, Place::Host, Scope::Full)?);
            let live = n.min(2047);
            assert_eq!(local.bytes(), live * 1024);
            assert_eq!(full.bytes(), live * 1024 + n * r.kv.config().bytes_per_token());
            let want = [r.block(1, 1)?, r.block(9, 9)?, r.block(64, 64)?];
            // Ring phases other than the snapshot's, up to more than a whole ring later.
            for extra in [0, 37, 2048, 4200] {
                for (snap, name) in [(&local, "local"), (&full, "full")] {
                    r.feed(n + 74 + extra, 2048)?;
                    assert!(r.kv.can_restore(snap));
                    r.kv.restore(&s, snap)?;
                    assert_eq!(r.kv.len(), n);
                    r.poison(extra)?;
                    for (w, t) in want.iter().zip([1, 9, 64]) {
                        assert!(same(w, &r.block(t, t)?), "{fmt} {name} snapshot at {n}, {extra} later: block of {t}");
                    }
                }
            }
            // Another history over the same positions: only the full snapshot survives, and it restores everything.
            r.kv.reset();
            r.seed = OTHER;
            r.feed(5000, 2048)?;
            r.seed = 5;
            assert!(!r.kv.can_restore(&local) && r.kv.restore(&s, &local).is_err());
            r.kv.restore(&s, &full)?;
            for (w, t) in want.iter().zip([1, 9, 64]) {
                assert!(same(w, &r.block(t, t)?), "{fmt} full snapshot at {n} over another history: block of {t}");
            }
        }
    }
    Ok(())
}

/// Cheap cuts: `truncate` (no copies) continues bit-identically wherever `can_truncate` allows it.
#[test]
fn truncate_is_bit_identical() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let mut r = rig_at(&s, "f16", AttnPath::Fast, 3000)?;
    let want = r.block(16, 16)?;
    r.feed(5048, 2048)?;
    // The ring is 4096 rows; the highest position written is 5047, so a cut to n needs n - 2047 >= 952.
    assert!(r.kv.can_truncate(3000) && !r.kv.can_truncate(2998) && r.kv.can_truncate(0));
    r.kv.truncate(3000)?;
    r.poison(0)?;
    assert!(same(&want, &r.block(16, 16)?));
    Ok(())
}

/// Prefill partitions: chunks below / at / above the window and a chunk larger than it (t_max 5000) give the bits of
/// one shot, except the rows of a last chunk of <= 16 rows, which run on the small-block tiles: those agree to f16
/// output noise.
#[test]
fn prefill_partitions_agree() -> Result<()> {
    let Some(s) = gpu() else { return Ok(()) };
    let n = 5000;
    for fmt in ["f16", "nvfp4"] {
        let mut one = Rig::new(&s, cfg(n, n, fmt), 5, AttnPath::Reference)?;
        let want = one.feed(n, n)?;
        for chunk in [64, 100, 512, 2048, 2049, 3000, 4999] {
            let mut r = Rig::new(&s, cfg(n, chunk, fmt), 5, AttnPath::Reference)?;
            let got = r.feed(n, chunk)?;
            let last = (n - 1) / chunk * chunk;
            let small = if n - last <= BLOCK_MAX { last } else { n };
            for l in 0..2 {
                let mut tail = 0.0f64;
                for p in 0..n {
                    let w: Vec<f64> = want[l][p].iter().map(|x| x.to_f64()).collect();
                    if p < small {
                        assert!(got[l][p] == want[l][p], "{fmt} layer {l} chunk {chunk}: row {p} differs from one shot");
                    } else {
                        tail = tail.max(rel_l2(&got[l][p], &w));
                    }
                }
                println!("{fmt} layer {l} chunk {chunk}: identical below {small}, rel L2 after {tail:.1e}");
                assert!(tail < 1e-4);
            }
        }
    }
    Ok(())
}
