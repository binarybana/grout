//! Writes `src/qwen4/hot_vocab.bits`, the token set of the MTP draft
//! layer's hot-vocabulary head (PLAN_NEXT §S.2; `qwen4::mtp::HOT_VOCAB`
//! tokens, a bitmap over `VOCAB`, bit `i % 8` of byte `i / 8`).
//!
//! ```text
//! target/release/examples/qwen4_hot_vocab [--model DIR] [--corpora DIR] [--out FILE] [--size N] \
//!     [--generated DIR] --extra ~/.cargo/registry/src --extra /usr/lib64/python3.14 --extra /usr/share/doc
//! ```
//! The checked-in file (2026-12-06, agent S2): that command with `--size 65536
//! --generated ~/.cache/grout-q4/mtp2/gen/ids` (117K tokens of the model's own
//! sampled replies to the 100 prompts of `examples/qwen4_gen_corpus.rs`, 2
//! seeds each, `-n 640`), 40 MiB per extra tree. Ranking: (0) counts in the
//! generated replies (`--generated`); (1) token counts over every `*.txt` in `--corpora` (tokenized
//! raw), minus the first `--holdout` tokens of `wikitext2_test.txt` and
//! `grout_code.txt` (the gate / KL texts start at offset 0), ties to the
//! lower id; (2) tokens only the `--extra` trees show, by their counts there;
//! every added (special) token; (3) the lowest remaining ids (BPE merge
//! order is a frequency prior) until `HOT_VOCAB`. CPU only.
//!
//! Held-out miss rate on generated replies (sets built from the even prompts,
//! measured on the odd ones): 64K 3.1% overall, 0.8% code / 1.9% chat / 2.6%
//! prose, ~40% CJK (the spec loop's full-head fallback covers that); the old
//! 32K corpora set: 9.1% (6-8% on English).
//! M1's 32K set, misses on the MTP gate sequences: code1536
//! 1.2%, wt1536 7.8%, code3072 1.5% (corpora only, low-id fill: 1.1 / 6.8 /
//! 1.9%; the 32K lowest ids: 8.4 / 11.0 / 8.2%).

use anyhow::{Context, Result, anyhow, ensure};
use clap::Parser;
use grout::qwen4::config::VOCAB;
use grout::qwen4::mtp::HOT_VOCAB;
use std::path::PathBuf;
use grout::tok::TokenizerExt;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "../hf_models/qwen4_35b_a3b_nvfp4")]
    model: PathBuf,
    #[arg(long, default_value = "../hf_models/corpora")]
    corpora: PathBuf,
    #[arg(long, default_value = "src/qwen4/hot_vocab.bits")]
    out: PathBuf,
    #[arg(long, default_value_t = 16_384)]
    holdout: usize,
    /// Extra local text trees (code / docs), each sampled up to
    /// `--extra-mb` MiB of `.rs .py .md .txt .rst .c .h` files (paths
    /// containing "grout" are skipped: the code gate text is grout's source).
    #[arg(long)]
    extra: Vec<PathBuf>,
    #[arg(long, default_value_t = 40)]
    extra_mb: usize,
    /// Hot set size (a multiple of 1024; the engine takes any size through
    /// `GROUT_QWEN4_MTP_HOT_FILE`).
    #[arg(long, default_value_t = HOT_VOCAB)]
    size: usize,
    /// Tier 0: token-id files of the model's own replies (`*.ids`, u32 LE;
    /// `examples/qwen4_gen_corpus.rs`), ranked before the corpora.
    #[arg(long)]
    generated: Option<PathBuf>,
}

fn walk(dir: &std::path::Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut v: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
    v.sort();
    for p in v {
        if p.to_string_lossy().contains("grout") || p.is_symlink() {
            continue;
        }
        if p.is_dir() {
            walk(&p, out);
        } else if p.extension().is_some_and(|x| ["rs", "py", "md", "txt", "rst", "c", "h"].iter().any(|e| x == *e)) {
            out.push(p);
        }
    }
}

/// Up to `cap` bytes of files of `dir`, spread over the tree (a fixed
/// stride through the sorted list).
fn sample(dir: &std::path::Path, cap: usize) -> Vec<String> {
    let mut files = Vec::new();
    walk(dir, &mut files);
    let sizes: Vec<u64> = files.iter().map(|f| f.metadata().map(|m| m.len()).unwrap_or(0)).collect();
    let total: u64 = sizes.iter().filter(|&&s| s < 1 << 20).sum();
    let stride = (total as f64 / cap as f64).max(1.0);
    let (mut acc, mut next, mut out, mut got) = (0.0f64, 0.0f64, Vec::new(), 0usize);
    for (f, &s) in files.iter().zip(&sizes) {
        if s >= 1 << 20 {
            continue;
        }
        if acc >= next {
            if let Ok(t) = std::fs::read_to_string(f) {
                got += t.len();
                out.push(t);
            }
            next = acc + stride * s as f64;
        }
        acc += s as f64;
        if got >= cap {
            break;
        }
    }
    out
}

fn main() -> Result<()> {
    let args = Args::parse();
    let tp = ["tokenizer-compat/tokenizer.json", "tokenizer.json"]
        .iter()
        .map(|f| args.model.join(f))
        .find(|p| p.exists())
        .context("no tokenizer.json")?;
    let tok = grout::tok::load(&tp).map_err(|e| anyhow!("{e}"))?;
    let hot_n = args.size;
    ensure!(hot_n > 0 && hot_n % 1024 == 0 && hot_n < VOCAB, "--size {hot_n}");
    let mut count0 = vec![0u64; VOCAB];
    let mut total0 = 0usize;
    if let Some(dir) = &args.generated {
        let mut files: Vec<_> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "ids"))
            .collect();
        files.sort();
        for f in &files {
            let b = std::fs::read(f)?;
            for c in b.chunks_exact(4) {
                let i = u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize;
                if i < VOCAB {
                    count0[i] += 1;
                    total0 += 1;
                }
            }
        }
        eprintln!("{}: {} files, {total0} generated tokens, {} distinct", dir.display(), files.len(), count0.iter().filter(|&&c| c > 0).count());
    }
    let mut count = vec![0u64; VOCAB];
    let mut files: Vec<_> = std::fs::read_dir(&args.corpora)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "txt"))
        .collect();
    files.sort();
    let mut total = 0usize;
    for f in &files {
        let text = std::fs::read_to_string(f)?;
        let ids = tok.encode_ids(text.as_str(), false).map_err(|e| anyhow!("{e}"))?;
        let name = f.file_name().unwrap().to_string_lossy();
        let skip = if name == "wikitext2_test.txt" || name == "grout_code.txt" { args.holdout.min(ids.len()) } else { 0 };
        for &i in &ids[skip..] {
            count[i as usize] += 1;
        }
        total += ids.len() - skip;
        eprintln!("{name}: {} tokens, {skip} held out", ids.len());
    }
    // Tier 2: the extra trees only rank tokens the corpora never showed.
    let mut count2 = vec![0u64; VOCAB];
    for d in &args.extra {
        let texts = sample(d, args.extra_mb << 20);
        let bytes: usize = texts.iter().map(|t| t.len()).sum();
        let enc = tok.encode(texts, &tokenizers::EncodeOptions::no_specials()).wait().map_err(|e| anyhow!("{e}"))?;
        let mut n = 0;
        for e in &enc {
            for &i in e.ids() {
                count2[i as usize] += 1;
            }
            n += e.ids().len();
        }
        eprintln!("{}: {} files, {:.1} MiB, {n} tokens", d.display(), enc.len(), bytes as f64 / (1 << 20) as f64);
    }
    let mut ranked: Vec<usize> = (0..VOCAB).filter(|&i| count0[i] > 0 || count[i] > 0 || count2[i] > 0).collect();
    ranked.sort_by_key(|&i| {
        (count0[i] == 0, std::cmp::Reverse(count0[i]), count[i] == 0, std::cmp::Reverse(count[i]), std::cmp::Reverse(count2[i]), i)
    });
    let seen = ranked.len();
    let mut hot = vec![false; VOCAB];
    let mut n = 0;
    for &i in ranked.iter().take(hot_n) {
        hot[i] = true;
        n += 1;
    }
    let special: Vec<u32> = tok.added_tokens().iter().map(|(i, _)| *i).filter(|&i| (i as usize) < VOCAB).collect();
    fn add(hot: &mut [bool], i: usize, n: &mut usize) {
        if !hot[i] {
            hot[i] = true;
            *n += 1;
        }
    }
    for &i in &special {
        add(&mut hot, i as usize, &mut n);
    }
    // Specials may have pushed past hot_n: drop the rarest seen tokens.
    let mut r = ranked.len().min(hot_n);
    while n > hot_n {
        r -= 1;
        if !special.contains(&(ranked[r] as u32)) {
            hot[ranked[r]] = false;
            n -= 1;
        }
    }
    for i in 0..VOCAB {
        if n == hot_n {
            break;
        }
        add(&mut hot, i, &mut n);
    }
    ensure!(n == hot_n, "{n} hot tokens");
    let covered: u64 = (0..VOCAB).filter(|&i| hot[i]).map(|i| count[i]).sum();
    let mut bits = vec![0u8; VOCAB.div_ceil(8)];
    for i in (0..VOCAB).filter(|&i| hot[i]) {
        bits[i / 8] |= 1 << (i % 8);
    }
    std::fs::write(&args.out, &bits)?;
    if total0 > 0 {
        let c0: u64 = (0..VOCAB).filter(|&i| hot[i]).map(|i| count0[i]).sum();
        eprintln!("generated tokens covered: {:.3}%", 100.0 * c0 as f64 / total0 as f64);
    }
    eprintln!(
        "{total} corpus tokens, {seen} distinct; {hot_n} hot ({} specials) cover {:.3}% of the counted tokens; wrote {}",
        special.len(),
        100.0 * covered as f64 / total.max(1) as f64,
        args.out.display()
    );
    Ok(())
}
