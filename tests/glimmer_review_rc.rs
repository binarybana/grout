//! Independent review of the release candidate (round 3): the worker, the real engine, the drafter and the vision tower in
//! one process, as `grout-server` wires them. Needs the checkpoint, the drafter and a GPU; one configuration per process:
//! `REVIEW_CFG=image,mtp gpu-run -m "..." -M 12 -- <test binary> --ignored --nocapture --test-threads 1 <test>`

use anyhow::{Context as _, Result, anyhow, ensure};
use cutile::cuda_core::{Context, Stream, memset_d8_async};
use cutile::tensor::Tensor;
use grout::glimmer::backend::{Backend, BackendOptions, ImageRows, draft_choice};
use grout::glimmer::engine::Policy;
use grout::glimmer::{images, vision, weights};
use grout::inkling::engine::SamplingParams;
use grout::qwen4::{dptr, memlog};
use grout::server::glimmer_parse::{GlimmerSpecial, ToolSchemas};
use grout::server::glimmer_worker::{GlimmerBackend, GlimmerJob, PromptImage, Resume, Worker, WorkerOptions};
use grout::server::template::ChatTemplate;
use grout::server::worker::{Event, Stats};
use grout::tok::{Tokenizer, TokenizerExt as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::time::{Duration, Instant};

/// The real tower; with `poison` set, the rows are NaN (what an overflow in the tower would hand on).
struct Rows(images::Tower, Arc<AtomicBool>);

impl ImageRows for Rows {
    fn prepare(&mut self, i: &[PromptImage], cancelled: &dyn Fn() -> bool) -> Result<()> {
        self.0.prepare(i, cancelled)
    }
    fn encode(&mut self, s: &Arc<Stream>, i: &[PromptImage]) -> Result<Tensor<f32>> {
        let t = self.0.encode(s, i)?;
        if self.1.load(SeqCst) {
            let n = t.shape().iter().map(|&d| d as usize).product::<usize>() * 4;
            // SAFETY: the whole buffer; 0x7fffffff is a NaN, 0xff.. too.
            unsafe { memset_d8_async(dptr(&t), 0xff, n, s) }.map_err(|e| anyhow!("{e:?}"))?;
            s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
        }
        Ok(t)
    }
    fn release(&mut self) {
        self.0.release()
    }
}

struct Rig {
    tok: Arc<Tokenizer>,
    sp: GlimmerSpecial,
    template: ChatTemplate,
    b: Backend,
    poison: Arc<AtomicBool>,
    image: bool,
    mtp: bool,
}

/// What ends a job early.
#[derive(Clone, Copy, PartialEq)]
enum Cut {
    No,
    /// The client hangs up after this many tokens,
    Tokens(usize),
    /// or this long after the start.
    After(Duration),
    /// A stop string after this many tokens.
    Enough(usize),
}

struct Out {
    tokens: Vec<u32>,
    stats: Option<Stats>,
    error: Option<String>,
}

fn fixture(n: &str) -> Vec<u8> {
    std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/glimmer/vision").join(n)).unwrap()
}

fn rig() -> Result<Rig> {
    let dir: PathBuf = weights::test_checkpoint().context("no checkpoint")?;
    let cfg = std::env::var("REVIEW_CFG").unwrap_or_else(|_| "image,mtp".into());
    let (image, mtp) = (cfg.contains("image"), cfg.contains("mtp"));
    let policy = Policy::parse("fast")?;
    let poison = Arc::new(AtomicBool::new(false));
    let opts = BackendOptions {
        policy,
        // `REVIEW_KV=nvfp4`: the server's `nvfp4,own`.
        kv: grout::glimmer::memplan::kv_choice(std::env::var("REVIEW_KV").ok().as_deref(), &policy)?,
        // `REVIEW_MAX_SEQ`: a number, or `auto` (the longest that fits).
        max_seq: match std::env::var("REVIEW_MAX_SEQ").as_deref() {
            Err(_) => BackendOptions::default().max_seq,
            Ok("auto") => None,
            Ok(n) => Some(n.parse()?),
        },
        snapshots: 320 << 20,
        warmup: true,
        drafter: if mtp { draft_choice(&dir, Some(true), None, policy)? } else { None },
        images: image.then(|| (Box::new(Rows(images::Tower::new(dir.clone()), poison.clone())) as _, images::bytes(8192))),
        ..Default::default()
    };
    let b = Backend::load(&dir, opts)?;
    let tok = Arc::new(grout::tok::load(&dir.join("tokenizer.json")).map_err(|e| anyhow!("{e}"))?);
    let sp = GlimmerSpecial::from_tokenizer(&tok)?;
    Ok(Rig { sp, template: ChatTemplate::from_model_dir(&dir)?, tok, b, poison, image, mtp })
}

impl Rig {
    fn worker(&self, prefix_cache: bool) -> Worker {
        Worker::new(self.tok.clone(), self.sp.clone(), WorkerOptions { prefix_cache, snapshot_budget: 320 << 20, park: Default::default() })
    }

    fn prompt(&self, pictures: &[&str], text: &str) -> Result<(Vec<u32>, Vec<PromptImage>)> {
        let mut parts = vec![serde_json::json!({"type": "image"}); pictures.len()];
        parts.push(serde_json::json!({"type": "text", "text": text}));
        let ctx = serde_json::json!({"messages": [{"role": "user", "content": parts}], "add_generation_prompt": true, "reasoning_effort": "low", "bos_token": "<|begin_of_text|>"});
        let ids = self.tok.encode_ids(&self.template.render(ctx.as_object().unwrap())?, false).map_err(|e| anyhow!("{e}"))?;
        let files: Vec<_> = pictures.iter().map(|p| fixture(p)).collect();
        let grids = files.iter().map(|f| vision::probe_image(f, vision::MAX_IMAGE_TOKENS)).collect::<Result<Vec<_>>>()?;
        let (ids, at) = vision::expand_images(&ids, &grids)?;
        let mut k = 0;
        let images = files.into_iter().zip(&grids).map(|(f, g)| {
            k += g.tokens();
            PromptImage { start: at[k - g.tokens()], tokens: g.tokens(), bytes: Arc::new(f) }
        });
        Ok((ids, images.collect()))
    }

    fn run(&mut self, w: &mut Worker, (ids, images): &(Vec<u32>, Vec<PromptImage>), n: usize, seed: Option<u64>, cut: Cut) -> Result<Out> {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let enough = Arc::new(AtomicBool::new(false));
        let e2 = enough.clone();
        let client = std::thread::spawn(move || {
            let mut o = Out { tokens: vec![], stats: None, error: None };
            if let Cut::After(d) = cut {
                std::thread::sleep(d);
                return o;
            }
            while let Some(e) = rx.blocking_recv() {
                match e {
                    Event::Token(t) => o.tokens.push(t),
                    Event::Done(s) => o.stats = Some(s),
                    Event::Error(e) => o.error = Some(e),
                }
                match cut {
                    Cut::Tokens(n) if o.tokens.len() >= n => return o,
                    Cut::Enough(n) if o.tokens.len() >= n => e2.store(true, SeqCst),
                    _ => {}
                }
            }
            o
        });
        let job = GlimmerJob {
            ids: ids.clone(),
            forced: vec![],
            images: images.clone(),
            max_new_tokens: n,
            sampling: seed.map(|s| SamplingParams { temperature: 1.0, top_k: 64, top_p: 0.95, min_p: 0.0, seed: Some(s) }),
            schemas: Arc::new(ToolSchemas::from_tools(&[])),
            bad_input: Arc::default(),
            events: tx,
            enough,
            queued: Instant::now(),
        };
        w.run(&mut self.b, job);
        let o = client.join().unwrap();
        // Worker, token list, cache and drafter in step after every job, whatever ended it.
        ensure!(w.history() == self.b.tokens() && self.b.tokens().len() == self.b.pos(), "worker {}, backend {}, cache {}", w.history().len(), self.b.tokens().len(), self.b.pos());
        if let Some(d) = self.b.drafter() {
            ensure!(d.len() == self.b.pos(), "drafter {}, cache {}", d.len(), self.b.pos());
        }
        Ok(o)
    }

    fn text(&self, t: &[u32]) -> String {
        self.tok.decode_ids(t, false).unwrap()
    }
}

fn filler(words: usize, seed: u64) -> String {
    let list: Vec<&str> = "river stone lantern quiet seven market glass winter engine paper orange silver window thunder garden copper letter island velvet rocket morning shadow violin harbor".split(' ').collect();
    let mut x = seed;
    (0..words).map(|_| {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        list[(x >> 33) as usize % list.len()]
    }).collect::<Vec<_>>().join(" ")
}

/// Jobs that end in every way, in random order; then the same cold request must give the same text as on a fresh server.
/// The least free device memory seen while they run is held against the plan.
#[test]
#[ignore = "GPU, real weights"]
fn state_and_memory_after_mixed_jobs() -> Result<()> {
    let mut r = rig()?;
    let plan = r.b.plan().clone();
    let (stop, low) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicU64::new(u64::MAX)));
    let (s2, l2) = (stop.clone(), low.clone());
    let poll = std::thread::spawn(move || {
        let c = Context::new(0).unwrap();
        c.bind_to_thread().unwrap();
        while !s2.load(SeqCst) {
            l2.fetch_min(memlog::free_mib().unwrap() as u64, SeqCst);
            std::thread::sleep(Duration::from_millis(2));
        }
    });
    let cold = [r.prompt(&[], &format!("Continue this list of words: {}", filler(60, 3)))?, r.prompt(&[], &format!("Continue this list of words: {}", filler(2600, 4)))?];
    let check = |r: &mut Rig| -> Result<Vec<Vec<u32>>> {
        let mut w = r.worker(false);
        cold.iter().map(|p| Ok(r.run(&mut w, p, 48, Some(9), Cut::No)?.tokens)).collect()
    };
    let want = check(&mut r)?;
    ensure!(want.iter().all(|t| t.len() >= 20), "replies too short");
    let long = r.prompt(&[], &format!("Summarise: {}", filler(14_000, 1)))?;
    let mut w = r.worker(true);
    let mut x = std::env::var("REVIEW_SEED").map_or(5u64, |s| s.parse().unwrap());
    let pictures: [&[&str]; 4] = [&["max.png", "max.png", "max.png"], &["red.png"], &["photo.jpg", "max.png"], &["wide.png", "tall.png"]];
    let (t0, mut jobs, mut kinds) = (Instant::now(), 0, [0usize; 5]);
    while t0.elapsed() < Duration::from_secs(22) {
        let mut rnd = |n: usize| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 33) as usize % n
        };
        let p = match rnd(6) {
            0 => long.clone(),
            1 | 2 if r.image => {
                let i = if jobs < 3 { 0 } else { rnd(4) };
                r.prompt(pictures[i], "What is this?")?
            }
            k => r.prompt(&[], &format!("Tell me a story with these words: {}", filler([5, 300, 900, 3000][(k + jobs) % 4], k as u64)))?,
        };
        let cut = [Cut::No, Cut::Tokens(1 + rnd(40)), Cut::After(Duration::from_millis(rnd(700) as u64)), Cut::Enough(1 + rnd(40)), Cut::No][rnd(5)];
        let o = r.run(&mut w, &p, [1, 17, 90][rnd(3)], (rnd(2) == 0).then_some(jobs as u64), cut)?;
        ensure!(o.error.is_none(), "{:?}", o.error);
        // Half the time a next turn on top, which needs the state the job left.
        if rnd(2) == 0 {
            let mut next = p.clone();
            next.0.extend(&o.tokens);
            next.0.extend(r.tok.encode_ids("<|eot|><|start|>user<|message|>And then?<|eot|><|start|>assistant", false).map_err(|e| anyhow!("{e}"))?);
            let o = r.run(&mut w, &next, 30, None, Cut::No)?;
            ensure!(o.error.is_none(), "{:?}", o.error);
            kinds[match w.last_resume { Resume::Append(_) => 1, Resume::Truncate(_) => 2, Resume::Restore(_) => 3, Resume::Reset => 4, Resume::Parked(_) => unreachable!("no parking here") }] += 1;
        }
        jobs += 1;
    }
    let seen = low.load(SeqCst);
    let got = check(&mut r)?;
    stop.store(true, SeqCst);
    poll.join().unwrap();
    let (free, total, spare) = (plan.free as f64 / 1048576.0, plan.total() as f64 / 1048576.0, plan.item("spare") as f64 / 1048576.0);
    println!(
        "image {} drafter {}: context {}, {} KV, chunk {}; planned {:.0} MiB without the spare, used at most {:.0}; {jobs} jobs, second turns append/cut/restore/reset {:?}, snapshots {:?}",
        r.image, r.mtp, plan.max_seq, plan.kv, plan.chunk, total - spare, free - seen as f64, &kinds[1..], w.snapshot_positions()
    );
    ensure!(got == want, "a cold request gives another text after the mixed jobs:\n{:?}\n{:?}", r.text(&want[0]), r.text(&got[0]));
    ensure!(free - seen as f64 <= total - spare, "more memory than planned");
    Ok(())
}

/// Same token ids, another picture: never the old one's cache.
#[test]
#[ignore = "GPU, real weights"]
fn same_ids_with_another_picture() -> Result<()> {
    let mut r = rig()?;
    let q = "Which single colour fills this picture? Answer with one word.";
    let (red, white, black) = (r.prompt(&["red.png"], q)?, r.prompt(&["white.png"], q)?, r.prompt(&["black.png"], q)?);
    ensure!(red.0 == white.0 && red.0 == black.0 && red.1[0].bytes != white.1[0].bytes, "the fixtures do not collide");
    let mut w = r.worker(true);
    for (p, name) in [(&red, "red"), (&white, "white"), (&black, "black"), (&red, "red"), (&red, "red"), (&white, "white")] {
        let o = r.run(&mut w, p, 200, None, Cut::No)?;
        let t = r.text(&o.tokens).to_lowercase();
        let answer = t.rsplit("<|message|>").next().unwrap().to_string();
        println!("{name}: cached {} of {}, {answer:?}", o.stats.context("no stats")?.cached_tokens, p.0.len());
        ensure!(answer.contains(name), "asked about {name}: {t:?}");
    }
    Ok(())
}

/// A context that held NaN is an error for its own request only: nothing of it may reach the next one.
#[test]
#[ignore = "GPU, real weights"]
fn review_nan_context_does_not_outlive_its_request() -> Result<()> {
    let mut r = rig()?;
    let cold = [r.prompt(&[], "Name three rivers.")?, r.prompt(&["red.png"], "Which colour is this?")?, r.prompt(&[], &filler(3000, 8))?];
    let mut w = r.worker(true);
    let want: Vec<_> = cold.iter().map(|p| Ok(r.run(&mut w, p, 40, None, Cut::No)?.tokens)).collect::<Result<_>>()?;
    r.poison.store(true, SeqCst);
    let o = r.run(&mut w, &r.prompt(&["max.png"], "What is this?")?, 40, None, Cut::No)?;
    r.poison.store(false, SeqCst);
    println!("poisoned request: {:?}, {} tokens", o.error, o.tokens.len());
    ensure!(o.error.is_some(), "NaN logits gave a reply: {:?}", r.text(&o.tokens));
    let mut bad = vec![];
    for (i, p) in cold.iter().enumerate() {
        let o = r.run(&mut w, p, 40, None, Cut::No)?;
        println!("after it, request {i}: error {:?}, text equal {}", o.error, o.tokens == want[i]);
        if o.tokens != want[i] {
            bad.push(i);
        }
    }
    ensure!(bad.is_empty(), "requests {bad:?} after the poisoned one fail or differ");
    Ok(())
}
