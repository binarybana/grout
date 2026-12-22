//! Gate of the parked sessions on real weights: a session brought back from host memory gives the bits of one that was
//! never parked (logits and the next 200 tokens, at the cuts of tests/glimmer_backend.rs), also after it was parked
//! again, from a device snapshot, and with the drafter's tokens per round unchanged. With the drafter the turns verify
//! draft siblings, and every park after a turn follows rounds that committed a sibling path.
//!
//! Needs the checkpoint and `muse_glimmer_ref/text/p9000`; skips otherwise, or fails with `GLIMMER_REQUIRE=1`.
//! `gpu-run -m "glimmer sessions" -M 16 -- <test binary> --nocapture --test-threads 1`

use anyhow::{Context as _, Result, anyhow, ensure};
use grout::glimmer::backend::{Backend, BackendOptions, draft_choice};
use grout::glimmer::disk::Faults;
use grout::glimmer::engine::Policy;
use grout::glimmer::spec::{self, Mode};
use grout::glimmer::weights;
use grout::qwen4::memlog;
use grout::server::glimmer_worker::GlimmerBackend;
use safetensors::SafeTensors;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

fn inputs() -> Result<Option<(PathBuf, Vec<u32>)>> {
    let Some(dir) = weights::test_checkpoint().filter(|_| weights::fast_path()) else { return Ok(None) };
    let Ok(f) = std::fs::File::open(weights::test_reference_dir().join("text/p9000.safetensors")) else {
        weights::skip("no reference prompt p9000");
        return Ok(None);
    };
    let map = unsafe { memmap2::Mmap::map(&f) }?;
    let st = SafeTensors::deserialize(&map)?;
    let t = st.tensor("input_ids")?;
    Ok(Some((dir, t.data().chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u32).collect())))
}

fn trellis() -> Option<PathBuf> {
    std::env::var_os("GLIMMER_TRELLIS").map(PathBuf::from)
}

fn unload(b: Backend) -> Result<()> {
    let stream = b.engine().stream().clone();
    let free = || memlog::free_mib().context("free device memory");
    let want = free()? + (b.engine().weights.stats.device_bytes() >> 20) as f64 * 0.98;
    drop(b);
    let t = Instant::now();
    loop {
        stream.synchronize().map_err(|e| anyhow!("stream sync: {e:?}"))?;
        if free()? >= want {
            return Ok(());
        }
        ensure!(t.elapsed().as_secs() < 20, "device memory not freed");
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Not under /tmp: the disk tier refuses a tmpfs.
fn disk_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("target/test-session-disk")
}

fn load(dir: &Path, kv: &str, drafter: bool, session_mib: usize, disk_mib: usize) -> Result<Backend> {
    let policy = Policy::parse("fast")?;
    let drafter = if drafter { draft_choice(dir, Some(true), None, policy)? } else { None };
    let opts = BackendOptions {
        max_seq: Some(12288),
        chunk: Some(2048),
        kv: Some(kv.into()),
        policy,
        snapshots: 320 << 20,
        session_mib: Some(session_mib),
        session_disk_mib: disk_mib,
        session_dir: Some(disk_dir()),
        warmup: true,
        drafter,
        trellis_mlp: trellis(),
        ..Default::default()
    };
    Backend::load(dir, opts)
}

/// One turn's result: logits after the prompt, 200 greedy tokens, tokens per round.
struct Turn {
    logits: Vec<f32>,
    tokens: Vec<u32>,
    rate: f64,
    /// Rounds that committed a sibling path.
    sibs: usize,
}

const NEW: usize = 200;

fn turn(b: &mut Backend, suffix: &[u32]) -> Result<Turn> {
    let mut policy = spec::Policy::new(if b.drafter().is_some() { Mode::Adaptive } else { Mode::Plain }, true);
    policy.set_siblings(4);
    b.set_policy(policy);
    b.prefill(suffix, &[], 0)?;
    let logits = b.engine().last_logits()?;
    let mut tokens = Vec::new();
    b.generate(None, NEW, &[], &mut |t| {
        tokens.push(t);
        true
    })?;
    ensure!(tokens.len() == NEW, "{} tokens", tokens.len());
    let st = b.spec_stats();
    Ok(Turn { logits, tokens, rate: st.map_or(0.0, |s| s.tokens_per_round()), sibs: st.map_or(0, |s| s.sib_hits) })
}

struct Check {
    what: String,
    /// Every load reads the file: the RAM copies are dropped first.
    cold: bool,
    parks: usize,
    parks_after_siblings: usize,
    seen: usize,
    bad: Vec<String>,
}

impl Check {
    fn same(&mut self, case: &str, want: &Turn, got: &Turn) {
        self.seen += 1;
        let bits = want.logits.iter().zip(&got.logits).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let text = want.tokens.iter().zip(&got.tokens).position(|(a, b)| a != b);
        if bits != 0 || text.is_some() || want.rate != got.rate || want.sibs != got.sibs {
            let line = format!(
                "{} {case}: {bits} logits differ, first other token {text:?}, tok/round {:.3} / {:.3}, siblings taken {} / {}",
                self.what, want.rate, got.rate, want.sibs, got.sibs
            );
            println!("{line}");
            self.bad.push(line);
        }
    }
}

/// Counts the parks that follow a turn and those whose turn committed sibling paths: the others (predictable text,
/// where no draft position is uncertain) say nothing about siblings.
fn after_turn(c: &mut Check, t: &Turn, what: &str) {
    c.parks += 1;
    c.parks_after_siblings += usize::from(t.sibs > 0);
    println!("{what}: {} sibling paths committed before the park, {:.2} tokens per round", t.sibs, t.rate);
}

fn feed(b: &mut Backend, ids: &[u32]) -> Result<()> {
    for c in ids.chunks(b.prefill_chunk()) {
        b.prefill(c, &[], 0)?;
    }
    Ok(())
}

/// Another conversation over the whole context: global rows, rings and the drafter's context are all overwritten.
fn disturb(b: &mut Backend, junk: &[u32]) -> Result<()> {
    b.reset()?;
    feed(b, &junk[..7000])?;
    b.generate(None, 40, &[], &mut |_| true)?;
    Ok(())
}

fn load_back(b: &mut Backend, cold: bool, id: u64, pos: usize) -> Result<()> {
    if cold {
        b.drop_parked_ram();
    }
    b.restore_parked(id, pos)
}

fn cases(b: &mut Backend, what: String, cold: bool, ids: &[u32]) -> Result<Vec<String>> {
    let junk: Vec<u32> = ids.iter().rev().copied().collect();
    let mut c = Check { what, cold, parks: 0, parks_after_siblings: 0, seen: 0, bad: Vec::new() };
    for cut in [500, 2047, 2048, 2049, 4095, 4096, 4097, 6100] {
        let (s1, s2, s3) = (&ids[cut..cut + 300], &ids[cut + 300..cut + 400], &ids[cut + 600..cut + 700]);
        // Never parked.
        b.reset()?;
        feed(b, &ids[..cut])?;
        let r1 = turn(b, s1)?;
        let r2 = turn(b, s2)?;
        b.reset()?;
        feed(b, &ids[..cut])?;
        let r3 = turn(b, s3)?;
        let r32 = turn(b, s2)?;

        // Parked at the cut, loaded, parked again after a turn, loaded at both positions.
        b.reset()?;
        feed(b, &ids[..cut])?;
        let id = b.park(None, &[], &[])?.context("no room")?.id;
        disturb(b, &junk)?;
        load_back(b, c.cold, id, cut)?;
        ensure!(b.pos() == cut && b.tokens() == &ids[..cut], "restored context");
        let t = turn(b, s1)?;
        c.same(&format!("cut {cut}: restored"), &r1, &t);
        after_turn(&mut c, &t, &format!("cut {cut}: re-park"));
        let end = b.pos();
        let p = b.park(Some(id), &[], &[cut])?.context("no room")?;
        ensure!(p.rings == [cut, end], "ring copies {:?}", p.rings);
        disturb(b, &junk)?;
        load_back(b, c.cold, id, end)?;
        c.same(&format!("cut {cut}: the turn after, re-parked"), &r2, &turn(b, s2)?);
        disturb(b, &junk)?;
        load_back(b, c.cold, id, cut)?;
        let t = turn(b, s3)?;
        c.same(&format!("cut {cut}: another turn from the cut"), &r3, &t);
        after_turn(&mut c, &t, &format!("cut {cut}: rewrite park"));
        // The global rows above the cut were rewritten: parking must copy them again.
        let end = b.pos();
        let p = b.park(Some(id), &[], &[cut])?.context("no room")?;
        ensure!(p.rings == [cut, end], "ring copies {:?}", p.rings);
        disturb(b, &junk)?;
        load_back(b, c.cold, id, end)?;
        c.same(&format!("cut {cut}: after the rewrite"), &r32, &turn(b, s2)?);
        b.free_parked(id);

        // The prompt's end from a device snapshot, after the rings moved past it.
        b.reset()?;
        feed(b, &ids[..cut])?;
        let snap = b.snapshot()?;
        let t = turn(b, s1)?;
        after_turn(&mut c, &t, &format!("cut {cut}: snapshot park"));
        let p = b.park(None, &[snap], &[])?.context("no room")?;
        b.free_snapshot(snap);
        ensure!(p.rings == [cut, b.pos()], "ring copies {:?}", p.rings);
        disturb(b, &junk)?;
        load_back(b, c.cold, p.id, cut)?;
        c.same(&format!("cut {cut}: from a snapshot"), &r3, &turn(b, s3)?);
        b.free_parked(p.id);
        println!("{}: cut {cut} done, {} comparisons, {} bad", c.what, c.seen, c.bad.len());
    }
    println!("{}: {} of {} parks followed sibling paths", c.what, c.parks_after_siblings, c.parks);
    ensure!(b.drafter().is_none() || 2 * c.parks_after_siblings >= c.parks, "too few parks after sibling paths");
    Ok(c.bad)
}

/// `ram` and `disk` MiB of session budget.
fn run(kv: &str, drafter: bool, ram: usize, disk: usize, cold: bool) -> Result<()> {
    let Some((dir, ids)) = inputs()? else { return Ok(()) };
    let mut b = load(&dir, kv, drafter, ram, disk)?;
    ensure!(b.drafter().is_some() == drafter, "drafter");
    let bad = cases(&mut b, format!("{kv} drafter {drafter}, {ram} MiB RAM, {disk} MiB disk, cold {cold}"), cold, &ids)?;
    unload(b)?;
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    Ok(())
}

#[test]
fn sessions_f16() -> Result<()> {
    run("f16", false, 2048, 0, false)
}

#[test]
fn sessions_f16_drafter() -> Result<()> {
    run("f16", true, 2048, 0, false)
}

#[test]
fn sessions_nvfp4() -> Result<()> {
    run("nvfp4,own", false, 2048, 0, false)
}

#[test]
fn sessions_nvfp4_drafter() -> Result<()> {
    run("nvfp4,own", true, 2048, 0, false)
}

/// The disk tier, every load from the file: the gate of the RAM tier, with less RAM than one session takes.
#[test]
fn sessions_disk_f16_drafter_cold() -> Result<()> {
    run("f16", true, 64, 2048, true)
}

#[test]
fn sessions_disk_nvfp4_drafter_cold() -> Result<()> {
    run("nvfp4,own", true, 64, 2048, true)
}

/// Loads that take some pages from RAM and the rest from the file.
#[test]
fn sessions_disk_nvfp4_mixed() -> Result<()> {
    run("nvfp4,own", false, 160, 2048, false)
}

/// Failures of the disk tier: a session that cannot be read back fails to load and nothing else happens, a disk that
/// cannot be written leaves parking in RAM.
#[test]
fn sessions_disk_faults() -> Result<()> {
    let Some((dir, ids)) = inputs()? else { return Ok(()) };
    let mut b = load(&dir, "nvfp4,own", true, 160, 1024)?;
    let prompt = &ids[3000..3100];
    feed(&mut b, &ids[..3000])?;
    let first = turn(&mut b, prompt)?;
    let same = |b: &mut Backend| -> Result<bool> {
        let got = turn(b, prompt)?;
        Ok(got.tokens == first.tokens && got.logits.iter().zip(&first.logits).all(|(a, b)| a.to_bits() == b.to_bits()))
    };
    b.reset()?;
    feed(&mut b, &ids[..3000])?;
    let id = b.park(None, &[], &[])?.context("no room")?.id;
    b.drop_parked_ram();
    for faults in [Faults { read: true, ..Default::default() }, Faults { corrupt: true, ..Default::default() }] {
        b.set_disk_faults(faults);
        let e = b.restore_parked(id, 3000).unwrap_err();
        println!("{faults:?}: {e:#}");
        b.set_disk_faults(Faults::default());
        // What the worker does next: the context is read again.
        b.reset()?;
        feed(&mut b, &ids[..3000])?;
        ensure!(same(&mut b)?, "after {faults:?}");
    }
    b.restore_parked(id, 3000)?;
    ensure!(same(&mut b)?, "the file was fine");
    b.free_parked(id);

    // Full disk: the session stays in RAM.
    b.set_disk_faults(Faults { write: true, ..Default::default() });
    b.reset()?;
    feed(&mut b, &ids[..3000])?;
    let id = b.park(None, &[], &[])?.context("no room")?.id;
    b.drop_parked_ram();
    disturb(&mut b, &ids.iter().rev().copied().collect::<Vec<_>>())?;
    b.restore_parked(id, 3000)?;
    ensure!(same(&mut b)?, "parked with a full disk");
    // Another that RAM cannot hold as well is refused, not half parked.
    b.reset()?;
    feed(&mut b, &ids[..8000])?;
    ensure!(!b.park_fits(None, Some(id), &[], &[]) && b.park(None, &[], &[])?.is_none(), "over the RAM budget with a full disk");
    b.restore_parked(id, 3000)?;
    ensure!(same(&mut b)?, "after the refusal");
    unload(b)
}

/// What does not fit is refused and leaves what is parked alone.
#[test]
fn sessions_budget() -> Result<()> {
    let Some((dir, ids)) = inputs()? else { return Ok(()) };
    // Room for one session of a few thousand tokens.
    let mut b = load(&dir, "nvfp4,own", true, 160, 0)?;
    feed(&mut b, &ids[..3000])?;
    let first = turn(&mut b, &ids[3000..3100])?;
    b.reset()?;
    feed(&mut b, &ids[..3000])?;
    let id = b.park(None, &[], &[])?.context("no room for one")?.id;
    b.reset()?;
    feed(&mut b, &ids[4000..8000])?;
    ensure!(b.park_fits(None, None, &[], &[]), "4000 tokens fit in an empty pool");
    ensure!(b.park(None, &[], &[])?.is_none(), "two sessions in 160 MiB");
    b.restore_parked(id, 3000)?;
    let got = turn(&mut b, &ids[3000..3100])?;
    ensure!(got.tokens == first.tokens, "the parked session changed");
    // Its own update does not fit either once it has grown far enough.
    feed(&mut b, &ids[4000..8000])?;
    ensure!(!b.park_fits(Some(id), None, &[], &[3000]) && b.park(Some(id), &[], &[3000])?.is_none(), "grown past the budget");
    b.restore_parked(id, 3000)?;
    ensure!(turn(&mut b, &ids[3000..3100])?.tokens == first.tokens, "changed by a refused update");
    unload(b)
}
