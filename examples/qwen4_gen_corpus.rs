//! Model-derived token counts for the MTP hot-vocabulary head
//! (`examples/qwen4_hot_vocab.rs --generated DIR`): the draft head has to
//! cover the tokens the model itself emits, so this samples the model's
//! replies to a fixed set of prompts (code in many languages, chat, prose,
//! structured output, a few non-English) and writes each reply's token ids
//! to `OUT/NNNN.ids` (u32 LE). The prompts avoid the topics of the
//! speculative-decoding gate sets (`testdata/spec_prompts*.json`) and
//! `qwen4_bench --spec`'s tasks.
//!
//! ```text
//! gpu-run -m "qwen4 gen corpus" -M 18 -- target/release/examples/qwen4_gen_corpus --out DIR [-n 512] [--limit N]
//! ```
//! Sampling: Qwen's thinking defaults (T 1.0, top-k 20, top-p 0.95),
//! `--samples` replies per prompt, alternating thinking off / on (`high`).

use anyhow::Result;
use clap::Parser;
use grout::inkling::engine::SamplingParams;
use grout::qwen4::Qwen4Engine;
use grout::qwen4::engine::{LoadOpts, MtpMode};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "../hf_models/qwen4_35b_a3b_nvfp4")]
    model: PathBuf,
    #[arg(long)]
    out: PathBuf,
    /// Tokens per reply.
    #[arg(short = 'n', long, default_value_t = 512)]
    n: usize,
    /// At most this many prompts.
    #[arg(long)]
    limit: Option<usize>,
    /// Replies per prompt (seeds `1000 * prompt + sample`).
    #[arg(long, default_value_t = 2)]
    samples: usize,
}

const LANGS: [&str; 12] =
    ["Python", "Rust", "Go", "JavaScript", "TypeScript", "C++", "Java", "C#", "Kotlin", "Ruby", "Haskell", "Lua"];
const CODE_TASKS: [&str; 16] = [
    "an LRU cache with get and put in O(1)",
    "a function that tokenizes arithmetic expressions and evaluates them with operator precedence",
    "a rate limiter using the token bucket algorithm",
    "a function that merges overlapping intervals",
    "Dijkstra's shortest path on an adjacency list, with a small example graph",
    "a thread-safe bounded queue",
    "a command-line tool that counts word frequencies in a text file and prints the top 20",
    "a function that validates and normalizes email addresses",
    "a trie with insert, search and prefix listing",
    "a simple HTTP JSON API client with retries and exponential backoff",
    "a matrix multiplication routine and a benchmark harness for it",
    "a function that computes the Levenshtein distance between two strings",
    "an event emitter with on, off and emit",
    "a parser for INI configuration files",
    "a topological sort that reports cycles",
    "unit tests for a function that formats durations like 1h 5m 3s",
];
const MISC_CODE: [&str; 12] = [
    "Write a Dockerfile and a docker-compose.yml for a web app with a PostgreSQL database and a Redis cache.",
    "Write a GitHub Actions workflow that runs tests on three operating systems and caches dependencies.",
    "Write a Makefile for a C project with src/, include/ and tests/ directories, with debug and release targets.",
    "Write a JSON Schema for a product catalog entry with variants, prices in several currencies and inventory counts.",
    "Write SQL queries over an orders table to compute monthly revenue, the top 5 customers and a 7-day moving average.",
    "Write a regular expression that matches ISO 8601 timestamps and explain each part.",
    "Write a YAML Kubernetes deployment and service for a stateless API with health checks and resource limits.",
    "Write an nginx config that serves a static site, proxies /api to a backend and enables gzip.",
    "Refactor this Python into idiomatic code and explain the changes:\n\nresult = []\nfor i in range(len(items)):\n    if items[i] != None:\n        if items[i].active == True:\n            result.append(items[i].name.upper())\n",
    "Explain what this shell pipeline does, step by step: find . -name '*.log' -mtime +7 -print0 | xargs -0 gzip -9",
    "Write a git pre-commit hook that runs a formatter and blocks the commit when files change.",
    "Write a small CSS stylesheet for a responsive three-column card grid that collapses to one column on phones.",
];
const CHAT: [&str; 24] = [
    "How do I prepare for a technical interview in two weeks?",
    "What should I look for when buying a used bicycle?",
    "Explain the difference between stocks, bonds and index funds.",
    "How does public key cryptography work? Keep it intuitive.",
    "What are good habits for getting better sleep?",
    "Compare electric cars and hybrids for someone who drives 40 km a day.",
    "How do I politely ask my manager for a raise?",
    "What is the difference between machine learning and statistics?",
    "Plan a vegetarian dinner party menu for six people.",
    "How do noise-cancelling headphones work?",
    "What are the pros and cons of working remotely?",
    "Explain how a mortgage amortization schedule works with a small example.",
    "Why do cats purr?",
    "How do I start learning to play the piano as an adult?",
    "What is a black hole, and what happens at the event horizon?",
    "Give me tips for writing a clear bug report.",
    "How should I store fresh herbs so they last longer?",
    "Explain the CAP theorem with examples of real databases.",
    "What are the main causes of inflation?",
    "Suggest a weekly workout plan for a beginner with no equipment.",
    "How does a compiler differ from an interpreter?",
    "What should I pack for a week-long hiking trip?",
    "Explain how DNS resolution works from typing a URL to getting an IP address.",
    "How can a small team run effective code reviews?",
];
const PROSE: [&str; 20] = [
    "Write a short story about a robot who learns to garden.",
    "Write a poem about the sea at night.",
    "Write an essay on how cities changed after the invention of the elevator.",
    "Describe a thunderstorm over a desert from the point of view of a lizard.",
    "Write a fairy tale about a clockmaker and a stolen hour.",
    "Write a letter from a soldier in 1916 to his sister.",
    "Write a product description for a handmade ceramic teapot.",
    "Write the opening chapter of a mystery set on a night train across Europe.",
    "Write a eulogy for a beloved village baker.",
    "Write a speech for a high school graduation about curiosity.",
    "Describe the life cycle of a star in vivid, poetic language.",
    "Write a short story told entirely through text messages between two old friends.",
    "Write a travel journal entry about arriving in Marrakech.",
    "Write an op-ed arguing that public libraries matter more than ever.",
    "Write a children's story about a shy dragon who wants to make friends.",
    "Write a monologue for a chess grandmaster before the final game of a championship.",
    "Write a review of an imaginary jazz album.",
    "Write a short history of the bicycle.",
    "Write a science fiction story about the first city on Mars losing contact with Earth.",
    "Write a reflective essay on the value of boredom.",
];
const OTHER: [&str; 12] = [
    "Solve step by step: a train leaves at 9:40 going 84 km/h; another leaves the same station at 10:10 going 105 km/h on the same track. When does the second catch the first?",
    "Prove that the square root of 2 is irrational.",
    "Return a JSON object with fields name, age, skills (array) and address (object) for a fictional software engineer. Only JSON.",
    "Convert this list into a Markdown table with columns Item, Qty, Price: apples 3 at 0.50, bread 1 at 2.20, milk 2 at 1.10, cheese 1 at 4.75.",
    "用中文解释一下什么是量子计算，以及它和传统计算的区别。",
    "请写一首关于春天的现代诗。",
    "Explica en español cómo funciona la fotosíntesis.",
    "Écris un court poème sur Paris sous la pluie.",
    "Erkläre auf Deutsch, wie ein Kühlschrank funktioniert.",
    "日本の四季について短い文章を書いてください。",
    "Summarize the plot of Hamlet in one paragraph, then list its main themes.",
    "Translate into French and German: The meeting has been moved to Thursday at three o'clock.",
];

fn prompts() -> Vec<String> {
    let mut p = Vec::new();
    for (i, t) in CODE_TASKS.iter().enumerate() {
        // Two languages per task, spread over the list.
        for j in 0..2 {
            let lang = LANGS[(i * 5 + j * 7) % LANGS.len()];
            p.push(format!("Write {t} in {lang}, with comments and a short usage example."));
        }
    }
    p.extend(MISC_CODE.iter().map(|s| s.to_string()));
    p.extend(CHAT.iter().map(|s| s.to_string()));
    p.extend(PROSE.iter().map(|s| s.to_string()));
    p.extend(OTHER.iter().map(|s| s.to_string()));
    p
}

fn main() -> Result<()> {
    let args = Args::parse();
    std::fs::create_dir_all(&args.out)?;
    let opts = LoadOpts { mtp: MtpMode::Auto, ..LoadOpts::from_env()? };
    let mut e = Qwen4Engine::load_with(&args.model, 8192, 2048, opts)?;
    let all = prompts();
    let n_prompts = args.limit.unwrap_or(all.len()).min(all.len());
    let (t0, mut total) = (Instant::now(), 0usize);
    for (i, p) in all.iter().take(n_prompts).enumerate() {
        for s in 0..args.samples {
            let effort = if (i + s) % 2 == 0 { "off" } else { "high" };
            let ids = e.encode(&e.render_prompt(p, effort))?;
            let seed = Some((1000 * i + s) as u64);
            e.set_sampling(Some(SamplingParams { temperature: 1.0, top_k: 20, top_p: 0.95, min_p: 0.0, seed }));
            let out = e.generate_spec_streaming(&ids, args.n, |_| true)?;
            let mut f = std::fs::File::create(args.out.join(format!("{i:04}_{s}.ids")))?;
            for &t in &out.token_ids {
                f.write_all(&t.to_le_bytes())?;
            }
            total += out.token_ids.len();
            eprintln!("[{i:3}/{n_prompts}] {effort:4} {} tokens, {:.0} t/s", out.token_ids.len(), out.decode_tps());
        }
    }
    eprintln!("{total} tokens from {n_prompts} prompts in {:.0}s", t0.elapsed().as_secs_f64());
    Ok(())
}
