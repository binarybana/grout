//! Fingerprints of an engine run, to compare two builds: hashes of logits and cache rows over step blocks (decode,
//! verify) and prefill chunks of a fixed pseudo-random token sequence.
//!
//! `gpu-run -m "glimmer bits" -M 10 -- target/release/examples/glimmer_bits [model dir] [KV formats] [chunk]`
//!
//! `steps` lines feed blocks of 1..=16 rows only and must not change when only prefill changes. `prefill` lines follow
//! them in the same context, `after` is a step block on top of the prefilled cache.

use anyhow::Result;
use grout::glimmer::config::VOCAB;
use grout::glimmer::engine::{BlockKind, BlockOpts, Engine, EngineOptions, Policy, read_into};
use grout::glimmer::kv::KV_BLOCKS;
use std::path::PathBuf;

fn fnv(h: &mut u64, b: impl IntoIterator<Item = u64>) {
    for x in b {
        *h = (*h ^ x).wrapping_mul(0x100000001b3).rotate_left(5);
    }
}

/// Every cache row of positions `0..n` the next query can see.
fn cache_hash(e: &Engine, n: usize) -> Result<u64> {
    let mut h = 0xcbf29ce484222325u64;
    for l in &e.kv().layers {
        let rows: Vec<usize> = if l.kind == grout::glimmer::kv::LayerKind::Local { (n.saturating_sub(2047)..n).map(|p| p % l.rows).collect() } else { (0..n).collect() };
        let mut f = vec![half(0); l.kv.shape().iter().product::<i32>() as usize];
        let (mut c, mut s) = (vec![0u8; l.kv4.shape().iter().product::<i32>() as usize], vec![0u8; l.kv4s.shape().iter().product::<i32>() as usize]);
        read_into(e.stream(), &l.kv, 0, &mut f)?;
        read_into(e.stream(), &l.kv4, 0, &mut c)?;
        read_into(e.stream(), &l.kv4s, 0, &mut s)?;
        for b in 0..KV_BLOCKS {
            for &r in &rows {
                let r = b * l.rows + r;
                if l.format == grout::glimmer::kv::KvFormat::F16 {
                    fnv(&mut h, f[r * 128..][..128].iter().map(|x| x.to_bits() as u64));
                } else {
                    fnv(&mut h, c[r * 64..][..64].iter().chain(&s[r * 8..][..8]).map(|&x| x as u64));
                }
            }
        }
    }
    Ok(h)
}

fn half(b: u16) -> cutile::core::f16 {
    cutile::core::f16::from_bits(b)
}

fn main() -> Result<()> {
    let arg = |i: usize, d: &str| std::env::args().nth(i).unwrap_or(d.into());
    let model = PathBuf::from(arg(1, "../hf_models/muse_glimmer_1_5_nvfp4"));
    let chunk: usize = arg(3, "2048").parse()?;
    for fmt in arg(2, "f16 nvfp4,own").split(' ') {
        let opts = EngineOptions { max_seq: 12288, chunk, policy: Policy::parse("fast")?, kv: Some(fmt.into()), ..Default::default() };
        let mut e = Engine::load(&model, &opts)?;
        let ids = |p: usize| ((p * 7919 + 13) % 199_000) as u32;
        let run = |e: &mut Engine, t: usize, kind: BlockKind, h: &mut u64| -> Result<()> {
            let x: Vec<u32> = (e.len()..e.len() + t).map(ids).collect();
            e.forward_block(&x, kind, &mut BlockOpts::default())?;
            let r0 = t - t.min(16);
            let l = e.read_logits(r0, t - r0)?;
            assert_eq!(l.len(), (t - r0) * VOCAB);
            fnv(h, l.iter().map(|v| v.to_bits() as u64));
            e.commit(t)
        };
        let mut h = 0xcbf29ce484222325u64;
        for i in 0..70 {
            run(&mut e, 1 + (i * 5) % 16, BlockKind::Step, &mut h)?;
        }
        println!("{fmt} steps   {:>6} tokens: logits {h:016x} cache {:016x}", e.len(), cache_hash(&e, e.len())?);
        for t in [2048, 17, 1000, 2048] {
            let mut h = 0xcbf29ce484222325u64;
            run(&mut e, t.min(chunk), BlockKind::Prefill, &mut h)?;
            println!("{fmt} prefill {:>6} tokens: logits {h:016x} cache {:016x}", e.len(), cache_hash(&e, e.len())?);
        }
        let mut h = 0xcbf29ce484222325u64;
        run(&mut e, 16, BlockKind::Step, &mut h)?;
        println!("{fmt} after   {:>6} tokens: logits {h:016x} cache {:016x}", e.len(), cache_hash(&e, e.len())?);
    }
    Ok(())
}
