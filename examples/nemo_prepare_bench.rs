//! CPU microbench of `Preparer::prepare` (Nemotron-Decision request -> prepared reads) at short read lengths.
//!
//!     cargo run --release --example nemo_prepare_bench -- [model_dir] [reps]
//!
//! Requests are shaped like `scripts/decision_bench.py` (one noul question, a filler-text state) with the filler
//! calibrated to T = 128 / 256 / 512 / 1024 prepared tokens, plus a "varied" state of the same length cut from a
//! source file (`GROUT_PREPARE_BENCH_TEXT`, default: this repo's `src/nemotron_decision/prompt.rs`), so word
//! caches see realistic text too, and "distinct" states: up to 512 different windows of that file, cycled, so the
//! word caches are mostly cold (set `GROUT_PREPARE_BENCH_TEXT` to a large file, e.g. wikitext). Prints the median and p10 of `reps` timed calls per request (single thread).
use grout::nemotron_decision::prompt::Preparer;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::time::Instant;

/// Same allocator as grout-decision with the `mimalloc` feature.
#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

const WORDS: &str = "the service report customer said that order was late and team will check status again today \
                     system error after update payment failed for account user asked about refund policy while network";

fn filler(n_words: usize) -> String {
    let w: Vec<&str> = WORDS.split_whitespace().collect();
    (0..n_words).map(|i| w[(i * 7 + i / 5) % w.len()]).collect::<Vec<_>>().join(" ")
}

fn request(log: String) -> Value {
    json!({
        "state": {"ticket": "bench", "log": log},
        "questions": {"urgent": {"type": "noul", "instructions": "Does this ticket need urgent attention?"}},
    })
}

fn len_of(p: &Preparer, req: &Value) -> usize {
    p.prepare(req, None).unwrap().iter().map(|r| r.ids.len()).sum()
}

/// Largest request built by `make(n)` whose prepared length is <= `target` (n bisected).
fn calibrate(p: &Preparer, target: usize, max_n: usize, make: &dyn Fn(usize) -> Value) -> (Value, usize) {
    let (mut lo, mut hi) = (1usize, max_n);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if len_of(p, &make(mid)) <= target { lo = mid } else { hi = mid - 1 }
    }
    let r = make(lo);
    let n = len_of(p, &r);
    (r, n)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(args.get(1).map_or("/home/jason/src/hf_models/nemotron_decision_8b_nvfp4", |s| s.as_str()));
    let reps: usize = args.get(2).map_or(2000, |s| s.parse().unwrap());
    let t0 = Instant::now();
    let p = Preparer::load(&dir).unwrap();
    println!("Preparer::load {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    let src = std::env::var("GROUT_PREPARE_BENCH_TEXT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/nemotron_decision/prompt.rs"));
    let text = std::fs::read_to_string(&src).unwrap();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    for target in [128usize, 256, 512, 1024] {
        let filler_req = calibrate(&p, target, 4 * target, &|n| request(filler(n)));
        let varied_req = calibrate(&p, target, 8 * target, &|n| {
            let end = chars.get(n).map_or(text.len(), |c| c.0);
            request(text[..end].to_string())
        });
        // "distinct": `reps` different windows of the source text (same char count as "varied"), so the
        // tokenizer's word caches see mostly new words, as with real traffic.
        let n_chars = varied_req.0["state"]["log"].as_str().unwrap().chars().count();
        let distinct: Vec<Value> = (0..reps.min(512))
            .map(|k| {
                let a = (k * 7919 * 13) % chars.len().saturating_sub(n_chars + 1).max(1);
                let end = chars.get(a + n_chars).map_or(text.len(), |c| c.0);
                request(text[chars[a].0..end].to_string())
            })
            .collect();
        let n_distinct = len_of(&p, &distinct[0]);
        for (kind, reqs, n) in [
            ("filler", vec![filler_req.0], filler_req.1),
            ("varied", vec![varied_req.0], varied_req.1),
            ("distinct", distinct, n_distinct),
        ] {
            for req in reqs.iter().take(50) {
                std::hint::black_box(p.prepare(req, None).unwrap());
            }
            let mut t: Vec<f64> = (0..reps)
                .map(|k| {
                    let req = &reqs[(k + 50) % reqs.len()];
                    let t0 = Instant::now();
                    std::hint::black_box(p.prepare(req, None).unwrap());
                    t0.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            t.sort_by(f64::total_cmp);
            println!(
                "T={target:<5} {kind:<8} len {n:<5} prepare median {:.4} ms  p10 {:.4} ms  p90 {:.4} ms",
                t[t.len() / 2],
                t[t.len() / 10],
                t[t.len() * 9 / 10]
            );
        }
    }
}
