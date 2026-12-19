//! Review: random KV operations against serial decode. Attention only (no checkpoint), then the whole engine.
//! `gpu-long -m "glimmer review soak" -M 14 -- <binary> --nocapture --test-threads 1`

mod glimmer_util;

use anyhow::Result;
use glimmer_util::*;
use grout::glimmer::attn::*;
use grout::glimmer::engine::{BlockKind, BlockOpts, Engine, EngineOptions, Policy};
use grout::glimmer::kv::*;
use rand::{Rng, SeedableRng, rngs::StdRng};

const N: usize = 4600;

/// Every block of up to 16 rows must have the bits serial decode has at the same positions, whatever happened before.
#[test]
fn attention_random_ops() -> Result<()> {
    let Some(s) = gpu() else { panic!("no GPU") };
    for fmt in ["f16", "nvfp4", "nvfp4,own"] {
        // Serial truth in a ring that never wraps.
        let mut plain = Rig::new(&s, cfg(N + 64, N, fmt), 5, AttnPath::Fast)?;
        let want = plain.feed(N, 1)?;
        for t_max in [1usize, 2, 16, 64, 100, 2048] {
            let mut g = StdRng::seed_from_u64(t_max as u64);
            let mut r = Rig::new(&s, cfg(N + 64, t_max, fmt), 5, AttnPath::Fast)?;
            let mut snaps: Vec<KvSnapshot> = Vec::new();
            let (mut bad, mut checked, mut first) = (0, 0, None);
            let mut kinds = [0usize; 6];
            // Start around the window edge.
            r.feed(2030, t_max)?;
            for _ in 0..500 {
                let len = r.kv.len();
                let op = g.gen_range(0..12);
                if len + t_max.max(16) > N || op == 0 {
                    // Back by a cut, a snapshot or a reset.
                    let n = len.saturating_sub(g.gen_range(1..400));
                    if let Some(i) = (0..snaps.len()).find(|_| g.gen_bool(0.5)).filter(|&i| r.kv.can_restore(&snaps[i])) {
                        r.kv.restore(&s, &snaps[i])?;
                        kinds[0] += 1;
                    } else if r.kv.can_truncate(n) {
                        r.kv.truncate(n)?;
                        kinds[1] += 1;
                    } else if len + t_max.max(16) > N {
                        r.kv.reset();
                        r.feed(g.gen_range(1..2100), t_max)?;
                        kinds[2] += 1;
                    }
                } else if op == 1 {
                    let scope = if g.gen_bool(0.5) { Scope::Local } else { Scope::Full };
                    snaps.push(r.kv.snapshot(&s, if g.gen_bool(0.5) { Place::Device } else { Place::Host }, scope)?);
                    if snaps.len() > 4 {
                        snaps.remove(0);
                    }
                    kinds[3] += 1;
                } else if op == 2 {
                    // A rejected block of another history.
                    let t = g.gen_range(1..=t_max);
                    r.seed = 99;
                    r.block(t, 0)?;
                    r.seed = 5;
                    kinds[4] += 1;
                } else if op == 3 && t_max > 16 {
                    let t = g.gen_range(17..=t_max);
                    r.block(t, t)?;
                    kinds[5] += 1;
                } else {
                    let t = g.gen_range(1..=t_max.min(16));
                    let out = r.block(t, g.gen_range(0..=t))?;
                    for l in 0..2 {
                        checked += 1;
                        if bits(&out[l]) != bits(&want[l][len..len + t]) {
                            bad += 1;
                            first.get_or_insert((l, len, t));
                        }
                    }
                }
            }
            println!("{fmt} t_max {t_max}: {checked} blocks checked, {bad} differ (first {first:?}); restore/cut/reset/snap/reject/prefill {kinds:?}");
            assert_eq!(bad, 0);
        }
    }
    Ok(())
}

/// `GLIMMER_REVIEW_KV` and `GLIMMER_REVIEW_CHUNK` replace f16 and 2048.
fn kv_and_chunk() -> Result<(String, usize)> {
    let kv = std::env::var("GLIMMER_REVIEW_KV").unwrap_or_else(|_| "f16".into());
    let chunk = std::env::var("GLIMMER_REVIEW_CHUNK").map_or(Ok(2048), |v| v.parse())?;
    println!("{kv} global KV, chunk {chunk}");
    Ok((kv, chunk))
}

/// Cuts inside prefill chunks and at their edges. What was behind the cut must leave no trace: two contexts that are equal
/// up to the cut and differ after it, in blocks of the same lengths, must continue with the same bits, by step blocks and by
/// a prefill chunk that itself crosses an edge. The distance to a cold prefill that ends at the cut (other block shapes, so
/// not the same bits) is printed.
#[test]
fn cuts_inside_and_at_the_edges_of_chunks() -> Result<()> {
    let dir = grout::glimmer::weights::test_checkpoint().expect("checkpoint");
    let (kv, chunk) = kv_and_chunk()?;
    let total = if chunk > 4096 { chunk + 900 } else { 3 * chunk + 300 };
    let opts = EngineOptions { max_seq: 16384, chunk, policy: Policy::parse("fast")?, kv: Some(kv), ..Default::default() };
    let mut e = Engine::load(&dir, &opts)?;
    let tok = grout::tok::load(&dir.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("{e}"))?;
    let words: Vec<&str> = "river stone lantern quiet seven market glass winter engine paper orange silver window thunder garden".split(' ').collect();
    let mut g = StdRng::seed_from_u64(11);
    let text = (0..total + 400).map(|_| words[g.gen_range(0..words.len())]).collect::<Vec<_>>().join(" ");
    use grout::tok::TokenizerExt;
    let ids = tok.encode_ids(&text, false).map_err(|e| anyhow::anyhow!("{e}"))?;
    let edge = (total / chunk) * chunk;
    let mut cuts = vec![edge - 1, edge, edge + 1, edge + 16, edge + 17, total - 1];
    cuts.extend([edge - 15, edge - 16, edge - 17].into_iter().filter(|&c| c > edge - chunk));
    cuts.extend((0..6).map(|_| g.gen_range(edge - chunk.min(1800)..total)));
    let (mut rows, mut skipped, mut bad, mut worst, mut flips) = (0, 0, Vec::new(), 0f64, 0);
    for &cut in &cuts {
        let mut got: Vec<Vec<Vec<f32>>> = Vec::new();
        for arm in 0..3 {
            let mut x = ids[..total].to_vec();
            if arm == 1 {
                x[cut..].iter_mut().enumerate().for_each(|(i, t)| *t = 1000 + (i as u32 * 37) % 90_000);
            }
            e.reset();
            e.prefill(if arm == 2 { &x[..cut] } else { &x })?;
            if arm < 2 {
                if !e.kv().can_truncate(cut) {
                    skipped += 1;
                    break;
                }
                e.kv_mut().truncate(cut)?;
            }
            let mut out = Vec::new();
            for &t in &ids[cut..cut + 3] {
                e.decode(t)?;
                out.push(e.last_logits()?);
            }
            e.forward_block(&ids[cut + 3..cut + 14], BlockKind::Step, &mut BlockOpts::default())?;
            e.commit(11)?;
            out.push(e.last_logits()?);
            // Back to the cut, then one prefill on top.
            e.kv_mut().truncate(cut)?;
            e.prefill(&ids[cut..cut + 300])?;
            out.push(e.last_logits()?);
            got.push(out);
        }
        if got.len() < 3 {
            continue;
        }
        for i in 0..got[0].len() {
            rows += 1;
            if got[0][i].iter().zip(&got[1][i]).any(|(a, b)| a.to_bits() != b.to_bits()) {
                bad.push((cut, i));
            }
            let lp = |v: &[f32]| {
                let m = v.iter().fold(f32::MIN, |a, &b| a.max(b)) as f64;
                let z = v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln() + m;
                v.iter().map(|&x| x as f64 - z).collect::<Vec<_>>()
            };
            let (p, q) = (lp(&got[2][i]), lp(&got[0][i]));
            worst = worst.max(p.iter().zip(&q).map(|(a, b)| a.exp() * (a - b)).sum());
            let top = |v: &[f64]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
            flips += usize::from(top(&p) != top(&q));
        }
    }
    println!("{} cuts ({skipped} need a snapshot), {rows} logits rows: {} depend on what was behind the cut {bad:?}; against a cold prefill to the cut: worst KL {worst:.1e}, top-1 differs {flips}", cuts.len(), bad.len());
    assert!(bad.is_empty() && rows >= 30);
    Ok(())
}

/// The engine: random step blocks, taps, logits reads in any order, rejections, snapshots and cuts against serial decode.
#[test]
fn engine_random_ops() -> Result<()> {
    let dir = grout::glimmer::weights::test_checkpoint().expect("checkpoint");
    let (kv, chunk) = kv_and_chunk()?;
    let opts = EngineOptions { max_seq: 8192, chunk, policy: Policy::parse("fast")?, kv: Some(kv), ..Default::default() };
    let mut e = Engine::load(&dir, &opts)?;
    assert!(e.rows_independent());
    let s = e.stream().clone();
    let ids: Vec<u32> = (0..4200).map(|i| ((i * 7919 + 13) % 150_000) as u32).collect();
    const V: usize = 202_048;
    let hash = |v: &[f32]| v.iter().fold(0xcbf29ce484222325u64, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x100000001b3));
    for start in [1960usize, 4000] {
        e.reset();
        e.prefill(&ids[..start])?;
        let base = e.kv().snapshot(&s, Place::Device, Scope::Full)?;
        let mut want = Vec::new();
        for p in start..start + 180 {
            e.decode(ids[p])?;
            want.push(hash(&e.last_logits()?));
        }
        e.kv_mut().restore(&s, &base)?;
        let mut g = StdRng::seed_from_u64(start as u64);
        let (mut checked, mut bad) = (0, 0);
        let free0 = grout::qwen4::memlog::free_mib();
        let mut free_mid = None;
        for k in 0..1500 {
            if k == 300 {
                free_mid = grout::qwen4::memlog::free_mib();
            }
            let len = e.len();
            if len + 16 > start + 180 || g.gen_range(0..20) == 0 {
                let n = start + g.gen_range(0..=len - start);
                if g.gen_bool(0.5) && e.kv().can_truncate(n) { e.kv_mut().truncate(n)? } else { e.kv_mut().restore(&s, &base)? }
                continue;
            }
            let t = g.gen_range(1..=16);
            let taps: &[usize] = [&[][..], &[1, 13, 25, 37, 49], &[51]][g.gen_range(0..3)];
            if g.gen_range(0..6) == 0 {
                let kind = if g.gen_bool(0.3) { BlockKind::Prefill } else { BlockKind::Step };
                e.forward_block(&vec![ids[3]; t], kind, &mut BlockOpts { taps, ..Default::default() })?;
                e.rollback()?;
                continue;
            }
            e.forward_block(&ids[len..len + t], BlockKind::Step, &mut BlockOpts { taps, ..Default::default() })?;
            for _ in 0..2 {
                let r0 = g.gen_range(0..t);
                let n = g.gen_range(1..=t - r0);
                for (i, row) in e.read_logits(r0, n)?.chunks(V).enumerate() {
                    checked += 1;
                    bad += (hash(row) != want[len - start + r0 + i]) as usize;
                }
            }
            e.commit(g.gen_range(0..=t))?;
        }
        println!("engine from {start}: {checked} logits rows checked, {bad} differ from serial; free MiB {free0:?} -> {free_mid:?} -> {:?}", grout::qwen4::memlog::free_mib());
        assert_eq!(bad, 0);
    }
    Ok(())
}
