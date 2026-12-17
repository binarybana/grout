//! Option-probability KL / top-1 of the Nemotron-Decision engine over the
//! test set against a reference dump directory (Gate 1a with a same-mode
//! oracle dump, Gate 1b against `bf16`).
//!
//! ```text
//! cargo build --release --example nemo_kld
//! gpu-run -m "nemo kld" -M 12 -- target/release/examples/nemo_kld \
//!     [--model DIR] [--mode dequant|emulated|native] [--ref bf16|dequant_f16|emulated|<dir>] \
//!     [--prepared-dir DIR] [--cases a,b,..] [--max-len N] [--layers] [--chunk N | --chunk-qkv N --chunk-mlp N] \
//!     [--max-seq N] [--attn f16|fp8] [--json OUT]
//! ```
//! Per read: tokens, seconds, KL(ref ‖ grout) per question, max |Δp|, max
//! |Δlogit|, top-1 agreement; with `--layers` also the embedding / per-layer
//! sampled-row errors and the final-norm row error. Summary: mean / max KL,
//! max |Δp|, top-1 agreement over all questions.

use anyhow::{Context as _, Result, anyhow, bail};
use grout::nemotron_decision::engine::Engine;
use grout::nemotron_decision::fmha_fp8::AttnPrecision;
use grout::nemotron_decision::memplan::Chunks;
use grout::nemotron_decision::eval::{self, RefDump, compare_read};
use grout::nemotron_decision::weights::{self, ArithMode, LoadOptions};
use std::path::PathBuf;
use std::sync::Arc;

fn main() -> Result<()> {
    let mut model = eval::model_dir();
    let mut mode = ArithMode::DequantF16;
    let mut refdir: Option<PathBuf> = None;
    let mut prepared = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/nemotron_decision/prepared"));
    let mut cases: Option<Vec<String>> = None;
    let mut max_len = 131072usize;
    let mut layers = false;
    let mut chunks = Chunks::from_env();
    let mut max_seq = 131072usize;
    let mut json_out: Option<PathBuf> = None;
    let mut attn = AttnPrecision::from_env()?;
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let mut val = || it.next().with_context(|| format!("{k} needs a value"));
        match k.as_str() {
            "--model" => model = PathBuf::from(val()?),
            "--mode" => {
                mode = match val()?.as_str() {
                    "dequant" | "dequant_f16" => ArithMode::DequantF16,
                    "emulated" => ArithMode::Emulated,
                    "native" => ArithMode::Native,
                    o => bail!("--mode {o}"),
                }
            }
            "--ref" => {
                let v = val()?;
                refdir = Some(if v.contains('/') { PathBuf::from(v) } else { eval::ref_dir().join(v) });
            }
            "--prepared-dir" => prepared = PathBuf::from(val()?),
            "--cases" => cases = Some(val()?.split(',').map(String::from).collect()),
            "--max-len" => max_len = val()?.parse()?,
            "--layers" => layers = true,
            "--chunk" => {
                let c: usize = val()?.parse()?;
                chunks = Chunks { qkv: c, mlp: c };
            }
            "--chunk-qkv" => chunks.qkv = val()?.parse()?,
            "--chunk-mlp" => chunks.mlp = val()?.parse()?,
            "--max-seq" => max_seq = val()?.parse()?,
            "--json" => json_out = Some(PathBuf::from(val()?)),
            "--attn" => attn = AttnPrecision::parse(&val()?)?,
            o => bail!("unknown argument {o}"),
        }
    }
    let refdir = refdir.unwrap_or_else(|| eval::ref_dir().join("bf16"));
    // Cases: those with a prepared file and a dump.
    let mut names: Vec<String> = match cases {
        Some(c) => c,
        None => {
            let mut v: Vec<String> = std::fs::read_dir(&refdir)
                .with_context(|| format!("{}", refdir.display()))?
                .filter_map(|e| e.ok()?.file_name().into_string().ok())
                .filter_map(|f| f.strip_suffix(".safetensors").map(|s| s.split("__r").next().unwrap().to_string()))
                .collect();
            v.sort();
            v.dedup();
            v
        }
    };
    names.retain(|n| eval::prepared_path(&prepared, n).is_some());
    eprintln!("{} cases, ref {}, mode {mode:?}, attn {}, chunks {chunks:?}", names.len(), refdir.display(), attn.name());

    grout::model::enable_jit_disk_cache();
    let ctx = cutile::cuda_core::Context::new(0).map_err(|e| anyhow!("CUDA init: {e:?}"))?;
    let stream = ctx.new_stream().map_err(|e| anyhow!("stream: {e:?}"))?;
    let opts = LoadOptions { mode, ..Default::default() };
    let w = Arc::new(weights::load_with(&model, &stream, &opts)?);
    let mut eng = Engine::for_weights_attn(&stream, &w, max_seq, chunks, false, attn)?;
    let final_w: Vec<f32> = {
        use cutile::cuda_async::device_operation::DeviceOp;
        cutile::api::copy_device_to_host_vec(&w.final_norm).sync_on(&stream).map_err(|e| anyhow!("{e:?}"))?
    };
    let head = |id: u32| -> Result<Vec<f32>> { Ok(w.lm_head.row_f32(id as usize)) };

    let (mut kls, mut max_dp, mut agree, mut nq) = (Vec::new(), 0f64, 0usize, 0usize);
    let mut rows_json = Vec::new();
    for name in &names {
        let case = eval::load_prepared(&eval::prepared_path(&prepared, name).unwrap())?;
        for (ri, r) in case.reads.iter().enumerate() {
            if r.ids.len() > max_len || r.ids.len() > max_seq {
                continue;
            }
            if r.has_mask || !r.positions_are_iota() {
                continue;
            }
            let Some(dp) = RefDump::find(&refdir, name, ri, case.reads.len()) else { continue };
            let dump = RefDump::open(&dp)?;
            let c = compare_read(&mut eng, r, &dump, &final_w, &head, layers)?;
            let mut line = format!("{name} r{ri} T={} {:.3}s", c.tokens, c.seconds);
            for (qi, p) in c.probs.iter().enumerate() {
                kls.push(p.kl);
                max_dp = max_dp.max(p.max_dp);
                agree += p.top1_agree as usize;
                nq += 1;
                line += &format!(
                    " | q{qi} KL {:.3e} max|dp| {:.2e} max|dlogit| {:.3} top1 {}",
                    p.kl,
                    p.max_dp,
                    p.max_dlogit,
                    if p.top1_agree { "ok" } else { "DIFF" }
                );
            }
            if let Some(f) = c.final_norm {
                line += &format!(" | final_norm rel {:.2e}", f.rel_rms);
            }
            if let Some(e) = c.embed {
                line += &format!(" | embed rel {:.1e}", e.rel_rms);
            }
            if !c.layers.is_empty() {
                let worst = c.layers.iter().enumerate().max_by(|a, b| a.1.rel_rms.total_cmp(&b.1.rel_rms)).unwrap();
                line += &format!(
                    " | layers: L0 rel {:.2e}, L{} rel {:.2e} (worst L{} {:.2e}, max row {:.2e})",
                    c.layers[0].rel_rms,
                    c.layers.len() - 1,
                    c.layers.last().unwrap().rel_rms,
                    worst.0,
                    worst.1.rel_rms,
                    c.layers.iter().map(|e| e.max_row_rel).fold(0.0, f64::max)
                );
            }
            println!("{line}");
            rows_json.push(serde_json::json!({
                "case": name, "read": ri, "tokens": c.tokens, "seconds": c.seconds,
                "kl": c.probs.iter().map(|p| p.kl).collect::<Vec<_>>(),
                "max_dp": c.probs.iter().map(|p| p.max_dp).collect::<Vec<_>>(),
                "max_dlogit": c.probs.iter().map(|p| p.max_dlogit).collect::<Vec<_>>(),
                "top1": c.probs.iter().map(|p| p.top1_agree).collect::<Vec<_>>(),
                "probs": c.probs.iter().map(|p| &p.got).collect::<Vec<_>>(),
                "ref_probs": c.probs.iter().map(|p| &p.want).collect::<Vec<_>>(),
                "final_norm_rel": c.final_norm.map(|e| e.rel_rms),
                "layer_rel": c.layers.iter().map(|e| e.rel_rms).collect::<Vec<_>>(),
                "layer_max_row_rel": c.layers.iter().map(|e| e.max_row_rel).collect::<Vec<_>>(),
            }));
        }
    }
    let mean = kls.iter().sum::<f64>() / kls.len().max(1) as f64;
    let maxk = kls.iter().cloned().fold(0.0, f64::max);
    println!(
        "SUMMARY mode={mode:?} attn={} ref={} chunks={}/{} questions={nq} mean KL {mean:.3e} max KL {maxk:.3e} max |dp| {max_dp:.3e} top-1 {agree}/{nq}",
        attn.name(),
        refdir.display(),
        chunks.qkv,
        chunks.mlp
    );
    if let Some(p) = json_out {
        let v = serde_json::json!({
            "mode": format!("{mode:?}"), "attn": attn.name(), "ref": refdir, "chunks": [chunks.qkv, chunks.mlp],
            "mean_kl": mean, "max_kl": maxk, "max_dp": max_dp, "top1": agree, "questions": nq, "reads": rows_json,
        });
        std::fs::write(&p, serde_json::to_string_pretty(&v)?)?;
    }
    Ok(())
}
