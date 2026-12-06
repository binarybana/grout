//! Qwen4 prefix snapshots (PLAN_NEXT §F.2): restoring a snapshot and
//! continuing must be bit-identical to running the same feeds from an empty
//! cache (last-row logits and greedy / seeded replies), with the decode
//! graphs, the MTP draft layer and its verify rings in between. Full-model
//! loads, so every test is `#[ignore]`d:
//!
//! ```text
//! cargo test --release --no-run --test qwen4_snap
//! gpu-run -m "qwen4 snapshots" -M 26 -- <binary> --ignored --test-threads 1 --nocapture
//! ```
//!
//! "The same feeds": a prefill's chunk boundaries change its numerics, so the
//! reference replays the restored state's history segment by segment
//! (`prefill_prompt` of each prefix, which feeds exactly that segment) and
//! then the new prompt.
//!
//! - `api_*`: `snapshot` / `restore` directly, around plain graph decode and
//!   (MTP) speculative decode, with and without a feed after the restore.
//! - `sessions_*`: server-shaped turns through `prefill_prompt` and the
//!   server's marks (`snap_marks`): regenerate the last turn (greedy and
//!   seeded), edit a user message mid-conversation, branch back to the
//!   original conversation, a new session with the same system prompt, and
//!   an interior snapshot of a long prompt.
//!
//! `GROUT_QWEN4_MODEL` (default the RadixArk dir); KV format from
//! `GROUT_QWEN4_KV` / `GROUT_QWEN4_INDEXER` (default nvfp4 / fp8).

use anyhow::{Result, ensure};
use grout::inkling::engine::SamplingParams;
use grout::qwen4::Qwen4Engine;
use grout::qwen4::engine::{LoadOpts, Resume, SnapMark};
use grout::server::qwen_parse::QwenSpecial;
use grout::server::qwen_worker::{MarkIds, snap_marks};
use std::path::PathBuf;
use std::time::Instant;

fn model_dir() -> PathBuf {
    PathBuf::from(std::env::var("GROUT_QWEN4_MODEL").unwrap_or("/home/jason/src/hf_models/qwen4_35b_a3b_nvfp4".into()))
}

fn load(mtp: bool) -> Result<Qwen4Engine> {
    let t0 = Instant::now();
    let mode = if mtp { grout::qwen4::engine::MtpMode::On } else { grout::qwen4::engine::MtpMode::Off };
    let opts = LoadOpts { mtp: mode, snapshots: 6, ..LoadOpts::from_env()? };
    let mut e = Qwen4Engine::load_with(&model_dir(), 24_576, 2048, opts)?;
    e.set_deterministic(true);
    println!("engine loaded in {:.1}s (mtp {mtp}, QSA {})", t0.elapsed().as_secs_f64(), e.qsa_format());
    Ok(e)
}

fn bits_hash(v: &[f32]) -> u64 {
    v.iter().fold(0xcbf29ce484222325u64, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x100000001b3))
}

/// A reply as the server decodes it: the first token from the prompt's
/// logits, then speculative decoding when the MTP layer is in step, else
/// plain steps (decode graphs). The last token is not fed.
fn reply(e: &mut Qwen4Engine, n: usize) -> Result<Vec<u32>> {
    let stops = e.config().stop_ids().to_vec();
    e.clear_generated();
    let first = e.next_token()?;
    let mut out = vec![first];
    if stops.contains(&first) || n == 1 {
        return Ok(out);
    }
    if e.spec_enabled() && e.mtp_ready() {
        let (more, _) = e.decode_spec(first, n - 1, |_| true)?;
        out.extend(more);
        return Ok(out);
    }
    while out.len() < n {
        e.feed(&[*out.last().unwrap()])?;
        let t = e.next_token()?;
        out.push(t);
        if stops.contains(&t) {
            break;
        }
    }
    Ok(out)
}

/// (logits hash after the prompt, reply).
type Turn = (u64, Vec<u32>);

fn finish(e: &mut Qwen4Engine, n: usize) -> Result<Turn> {
    let h = bits_hash(&e.logits()?);
    Ok((h, reply(e, n)?))
}

fn text(path: &str, from: usize, chars: usize) -> String {
    let s = std::fs::read_to_string(format!("{}/{path}", env!("CARGO_MANIFEST_DIR"))).unwrap();
    s.chars().skip(from).take(chars).collect()
}

struct Chat {
    marks: MarkIds,
    sys: Vec<u32>,
    genp: Vec<u32>,
    end: Vec<u32>,
}

impl Chat {
    fn new(e: &Qwen4Engine) -> Result<Self> {
        let sp = QwenSpecial::from_tokenizer(e.tokenizer())?;
        let sys = format!(
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nYou are a coding agent. Project notes:\n{}<|im_end|>\n",
            text("src/qwen4/engine.rs", 0, 7000)
        );
        Ok(Self {
            marks: MarkIds::new(e.tokenizer(), &sp)?,
            sys: e.encode(&sys)?,
            genp: e.encode("<|im_start|>assistant\n<think>\n")?,
            end: e.encode("<|im_end|>\n")?,
        })
    }

    fn user(&self, e: &Qwen4Engine, u: &str) -> Result<Vec<u32>> {
        e.encode(&format!("<|im_start|>user\n{u}<|im_end|>\n"))
    }

    /// `prev` (a prompt) + its reply (without a stop token) + `<|im_end|>\n`.
    fn after(&self, prev: &[u32], reply: &[u32], stops: &[u32]) -> Vec<u32> {
        let r: Vec<u32> = reply.iter().copied().filter(|t| !stops.contains(t)).collect();
        [prev, &r[..], &self.end[..]].concat()
    }

    fn marks(&self, ids: &[u32]) -> Vec<SnapMark> {
        snap_marks(ids, &self.marks)
    }

    /// Where the generation prompt of `ids` starts.
    fn turn(&self, ids: &[u32]) -> usize {
        ids.len() - self.genp.len()
    }
}

/// `prefill_prompt` with the server's marks, then a reply.
fn turn(e: &mut Qwen4Engine, c: &Chat, ids: &[u32], n: usize) -> Result<(Resume, Turn)> {
    let p = e.prefill_prompt(ids, &c.marks(ids))?;
    println!("  {:?}: fed {}, took {:?}, restore {:.2} ms; snapshots {:?} (staged {:?})", p.resume, p.fed, p.taken, p.restore_ms, e.snapshot_positions(), e.staged_snapshot());
    Ok((p.resume, finish(e, n)?))
}

/// The reference: from an empty cache, each of `prefixes` as one
/// `prefill_prompt` (no marks), then `ids` with the server's marks.
fn reference(e: &mut Qwen4Engine, c: &Chat, prefixes: &[&[u32]], ids: &[u32], n: usize) -> Result<Turn> {
    e.reset()?;
    for p in prefixes {
        e.prefill_prompt(p, &[])?;
    }
    let p = e.prefill_prompt(ids, &c.marks(ids))?;
    ensure!(!matches!(p.resume, Resume::Restore(_)), "reference restored: {:?}", p.resume);
    finish(e, n)
}

fn same(label: &str, got: &Turn, want: &Turn) -> Result<()> {
    let eq = got == want;
    println!("{label}: logits {} reply {} ({} tokens) {}", if got.0 == want.0 { "==" } else { "!=" }, if got.1 == want.1 { "==" } else { "!=" }, got.1.len(), if eq { "OK" } else { "MISMATCH" });
    if !eq {
        println!("  got  {:?}\n  want {:?}", got.1, want.1);
    }
    ensure!(eq, "{label}: restored run differs from the reference");
    Ok(())
}

/// `snapshot` / `restore` around graph decode and speculative decode.
fn api(e: &mut Qwen4Engine) -> Result<()> {
    let a: Vec<u32> = e.encode(&text("src/qwen4/gdn.rs", 0, 6000))?;
    let b: Vec<u32> = e.encode(&text("src/qwen4/qsa.rs", 0, 1500))?;
    let n = 40;
    // Reference: A, B.
    e.set_sampling(None);
    e.reset()?;
    e.feed(&a)?;
    e.feed(&b)?;
    let want_ab = finish(e, n)?;
    // Reference: A then its reply (greedy, then seeded).
    e.reset()?;
    e.feed(&a)?;
    let want_a = finish(e, n)?;
    let seeded = SamplingParams { temperature: 1.0, top_k: 20, top_p: 0.95, min_p: 0.0, seed: Some(11) };
    e.set_sampling(Some(seeded));
    e.reset()?;
    e.feed(&a)?;
    let want_as = finish(e, n)?;
    e.set_sampling(None);

    // Snapshot after A; decode through the graphs / spec loop; back to A.
    e.reset()?;
    e.feed(&a)?;
    e.snapshot(false)?;
    let got = finish(e, n)?;
    same("api: reply after snapshot", &got, &want_a)?;
    // More plain graph steps on top (MTP goes stale).
    for &t in &got.1[..8] {
        e.feed(&[t])?;
        e.next_token()?;
    }
    e.restore(a.len())?;
    ensure!(e.pos() == a.len());
    same("api: restore (device copy), reply again", &finish(e, n)?, &want_a)?;
    e.set_sampling(Some(seeded));
    e.restore(a.len())?;
    same("api: restore, seeded reply", &finish(e, n)?, &want_as)?;
    e.set_sampling(None);
    e.restore(a.len())?;
    e.feed(&b)?;
    // A newer snapshot takes the staging buffer.
    e.snapshot(false)?;
    ensure!(e.staged_snapshot() == Some(a.len() + b.len()), "staged {:?}", e.staged_snapshot());
    same("api: restore, feed B, reply", &finish(e, n)?, &want_ab)?;
    // A from its pinned host slot (drops B's snapshot).
    e.restore(a.len())?;
    ensure!(e.snapshot_positions() == vec![a.len()], "B's snapshot not dropped: {:?}", e.snapshot_positions());
    ensure!(e.staged_snapshot().is_none());
    same("api: restore from pinned host, reply", &finish(e, n)?, &want_a)?;
    e.restore(a.len())?;
    e.feed(&b)?;
    same("api: restore from host, feed B, reply", &finish(e, n)?, &want_ab)?;
    Ok(())
}

fn sessions(e: &mut Qwen4Engine) -> Result<()> {
    let c = Chat::new(e)?;
    let stops = e.config().stop_ids().to_vec();
    let n = 40;
    let u1 = c.user(e, &format!("Explain this code briefly:\n{}", text("src/qwen4/hc.rs", 0, 2500)))?;
    let u2 = c.user(e, &format!("Now this one:\n{}", text("src/qwen4/ple.rs", 0, 2500)))?;
    let u2x = c.user(e, &format!("Now this one:\n{}", text("src/qwen4/moe.rs", 0, 2500)))?;
    let u3 = c.user(e, "Which of the two is simpler? One sentence.")?;
    e.set_sampling(None);
    e.reset()?;

    println!("turn 1");
    let p1 = [&c.sys[..], &u1, &c.genp].concat();
    let (r, t1) = turn(e, &c, &p1, n)?;
    ensure!(r == Resume::Reset, "{r:?}");
    ensure!(e.pinned_snapshot() == Some(c.sys.len()), "pinned {:?}", e.pinned_snapshot());
    println!("turn 2");
    let p2 = [&c.after(&p1, &t1.1, &stops)[..], &u2, &c.genp].concat();
    let (r, t2) = turn(e, &c, &p2, n)?;
    ensure!(r == Resume::Append(p1.len() + t1.1.len() - 1), "{r:?}");

    // Regenerate the last turn (greedy): the snapshot at its generation
    // prompt (the most recent: on the device), the same reply.
    println!("regenerate turn 2");
    let (r, again) = turn(e, &c, &p2, n)?;
    ensure!(r == Resume::Restore(c.turn(&p2)), "{r:?}");
    same("regenerate (greedy)", &again, &t2)?;
    // Seeded sampling, twice.
    let seeded = SamplingParams { temperature: 1.0, top_k: 20, top_p: 0.95, min_p: 0.0, seed: Some(5) };
    e.set_sampling(Some(seeded));
    let (_, s1) = turn(e, &c, &p2, n)?;
    let (r, s2) = turn(e, &c, &p2, n)?;
    ensure!(r == Resume::Restore(c.turn(&p2)), "{r:?}");
    same("regenerate (seeded)", &s2, &s1)?;
    e.set_sampling(None);
    let (_, t2) = turn(e, &c, &p2, n)?;

    println!("turn 3");
    let p3 = [&c.after(&p2, &t2.1, &stops)[..], &u3, &c.genp].concat();
    let (r, t3) = turn(e, &c, &p3, n)?;
    ensure!(matches!(r, Resume::Append(_)), "{r:?}");

    // Edit the turn-2 user message: back to turn 1's generation prompt.
    println!("edit turn 2's user message");
    let p2x = [&c.after(&p1, &t1.1, &stops)[..], &u2x, &c.genp].concat();
    let (r, got) = turn(e, &c, &p2x, n)?;
    ensure!(r == Resume::Restore(c.turn(&p1)), "{r:?}");
    let want = reference(e, &c, &[&c.sys[..], &p1[..c.turn(&p1)]], &p2x, n)?;
    same("edit mid-conversation", &got, &want)?;

    // Branch back: the original turn 3 (diverges from the edit inside turn
    // 2): turn 1's snapshot again. Restore on the engine that ran the edit.
    println!("branch back to the original turn 3");
    e.reset()?;
    turn(e, &c, &p1, n)?;
    turn(e, &c, &p2x, n)?;
    let (r, got) = turn(e, &c, &p3, n)?;
    ensure!(r == Resume::Restore(c.turn(&p1)), "{r:?}");
    let want = reference(e, &c, &[&c.sys[..], &p1[..c.turn(&p1)]], &p3, n)?;
    same("branch", &got, &want)?;
    // The reference of the full original conversation agrees on turn 3's
    // reply only up to chunking; not compared. Turn 3 again: its own
    // snapshot now.
    let (r, again) = turn(e, &c, &p3, n)?;
    ensure!(r == Resume::Restore(c.turn(&p3)), "{r:?}");
    same("branch, regenerate", &again, &got)?;
    drop(t3);

    // A new session with the same system prompt: the pinned snapshot.
    println!("new session");
    e.reset()?;
    turn(e, &c, &p1, n)?;
    let q1 = [&c.sys[..], &c.user(e, "Say hello in French.")?, &c.genp].concat();
    let (r, got) = turn(e, &c, &q1, n)?;
    ensure!(r == Resume::Restore(c.sys.len()), "{r:?}");
    let want = reference(e, &c, &[&c.sys[..]], &q1, n)?;
    same("new session (pinned prefix)", &got, &want)?;

    // Interior snapshot of a long prompt (every 8192 fed tokens), then a
    // prompt that diverges past it.
    println!("long prompt");
    let long = [&c.sys[..], &c.user(e, &text("src/qwen4/qsa.rs", 0, 60_000))?].concat();
    let s0 = c.sys.len();
    ensure!(long.len() > s0 + 13_000, "long prompt {} tokens", long.len());
    let l1 = [&long[..s0 + 13_000], &c.genp].concat();
    let l2 = [&long[..s0 + 12_000], &c.user(e, "Stop.")?, &c.genp].concat();
    e.reset()?;
    turn(e, &c, &l1, n)?;
    let interior = c.sys.len() + 8192;
    ensure!(e.snapshot_positions().contains(&interior), "{:?}", e.snapshot_positions());
    let (r, got) = turn(e, &c, &l2, n)?;
    ensure!(r == Resume::Restore(interior), "{r:?}");
    let want = reference(e, &c, &[&c.sys[..], &long[..interior]], &l2, n)?;
    same("interior snapshot", &got, &want)?;
    Ok(())
}

#[test]
#[ignore]
fn api_mtp_off() -> Result<()> {
    api(&mut load(false)?)
}

#[test]
#[ignore]
fn api_mtp_on() -> Result<()> {
    api(&mut load(true)?)
}

#[test]
#[ignore]
fn sessions_mtp_off() -> Result<()> {
    sessions(&mut load(false)?)
}

#[test]
#[ignore]
fn sessions_mtp_on() -> Result<()> {
    sessions(&mut load(true)?)
}
