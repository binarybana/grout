//! Gates 1a / 1b of the Nemotron-Decision engine against the P0 reference
//! dumps (needs the NVFP4 checkpoint and `/home/jason/src/hf_models/nemotron_decision_ref`;
//! tolerances from `testdata/nemotron_decision/quant_tolerances.json`, REFERENCE_QUANT.md §5/§6).
//!
//! - `gate1a_projections`: every projection of layers 0 (FP8) and 20 (NVFP4) on the oracle's
//!   own f16 operands (`quant_detail/card_pipeline_<mode>`): y rel-L2 ≤ 2e-5, max|Δ|/row-max
//!   ≤ 1e-4; emulated `xq16` bit-exact.
//! - `gate1a_single_layers`: teacher-forced layers 0, 3, 20, 22, 33, both modes.
//! - `gate1a_dequant_end_to_end`: every fixture read ≤ `GROUT_NEMO_MAX_LEN` (default 32768) vs
//!   `dequant_f16/`: per-layer sampled-row rel-L2, final-norm rows, logits, probs, KL, top-1.
//! - `gate1a_emulated_set`: set-level KL mean / median and top-1 vs `emulated/`.
//! - `gate1b_bf16`: KL / top-1 vs `bf16/` for both modes, plus a QKV/MLP chunk-size noise control
//!   (dequant, chunk 1024 vs default) that must stay far below the BF16 drift.
//!
//! ```text
//! cargo test --release --no-run --test nemo_reference
//! gpu-run -m "nemo gates" -M 12 -- target/release/deps/nemo_reference-* --ignored --test-threads 1 --nocapture
//! ```

use anyhow::{Result, anyhow};
use cutile::core::f16;
use cutile::cuda_async::device_operation::DeviceOp;
use cutile::cuda_core::{Context, Stream};
use grout::nemotron_decision::engine::Engine;
use grout::nemotron_decision::memplan::Chunks;
use grout::nemotron_decision::readout::{self, ReadCompare, RefDump, compare_read, err_rows};
use grout::nemotron_decision::weights::{self, ArithMode, DecisionWeights, LoadOptions};
use std::path::PathBuf;
use std::sync::Arc;

fn model_dir() -> PathBuf {
    PathBuf::from(std::env::var("GROUT_NEMO_MODEL").unwrap_or("/home/jason/src/hf_models/nemotron_decision_8b_nvfp4".into()))
}

fn ref_root() -> PathBuf {
    PathBuf::from(std::env::var("GROUT_NEMO_REF").unwrap_or("/home/jason/src/hf_models/nemotron_decision_ref".into()))
}

fn prepared_dir() -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/nemotron_decision/prepared"))
}

fn max_len() -> usize {
    std::env::var("GROUT_NEMO_MAX_LEN").ok().and_then(|v| v.parse().ok()).unwrap_or(32768)
}

fn tolerances() -> serde_json::Value {
    let p = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/nemotron_decision/quant_tolerances.json");
    serde_json::from_str(&std::fs::read_to_string(p).expect("quant_tolerances.json")).unwrap()
}

fn stream() -> Arc<Stream> {
    grout::model::enable_jit_disk_cache();
    Context::new(0).unwrap().new_stream().unwrap()
}

struct Model {
    s: Arc<Stream>,
    w: Arc<DecisionWeights>,
    final_w: Vec<f32>,
}

fn load(mode: ArithMode) -> Result<Model> {
    let s = stream();
    let w = Arc::new(weights::load_with(&model_dir(), &s, &LoadOptions { mode, ..Default::default() })?);
    let final_w = cutile::api::copy_device_to_host_vec(&w.final_norm).sync_on(&s).map_err(|e| anyhow!("{e:?}"))?;
    Ok(Model { s, w, final_w })
}

/// Every accuracy-layout fixture read with a dump in `<ref>/<sub>`, up to `max_len` tokens.
fn run_set(m: &Model, sub: &str, chunks: Chunks, layers: bool) -> Result<Vec<(String, usize, ReadCompare)>> {
    let dir = ref_root().join(sub);
    let mut names: Vec<String> = std::fs::read_dir(&dir)?
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter_map(|f| f.strip_suffix(".safetensors").map(|s| s.split("__r").next().unwrap().to_string()))
        .collect();
    names.sort();
    names.dedup();
    let mut eng = Engine::for_weights(&m.s, &m.w, max_len().min(131072), chunks, false)?;
    let head = |id: u32| -> Result<Vec<f32>> { Ok(m.w.lm_head.row_f32(id as usize)) };
    let mut out = Vec::new();
    for name in names {
        let Some(pp) = readout::prepared_path(&prepared_dir(), &name) else { continue };
        let case = readout::load_prepared(&pp)?;
        for (ri, r) in case.reads.iter().enumerate() {
            if r.ids.len() > max_len() || r.has_mask || !r.positions_are_iota() {
                continue;
            }
            let Some(dp) = RefDump::find(&dir, &name, ri, case.reads.len()) else { continue };
            let c = compare_read(&mut eng, r, &RefDump::open(&dp)?, &m.final_w, &head, layers)?;
            out.push((name.clone(), ri, c));
        }
    }
    eprintln!("{sub}: {} reads", out.len());
    Ok(out)
}

struct SetStats {
    n: usize,
    kl_mean: f64,
    kl_median: f64,
    kl_max: f64,
    top1: f64,
    max_dp: f64,
}

fn stats(rs: &[(String, usize, ReadCompare)]) -> SetStats {
    let mut kls: Vec<f64> = rs.iter().flat_map(|r| r.2.probs.iter().map(|p| p.kl.max(0.0))).collect();
    let top: usize = rs.iter().flat_map(|r| r.2.probs.iter()).filter(|p| p.top1_agree).count();
    let max_dp = rs.iter().flat_map(|r| r.2.probs.iter()).map(|p| p.max_dp).fold(0.0, f64::max);
    kls.sort_by(f64::total_cmp);
    let n = kls.len();
    SetStats {
        n,
        kl_mean: kls.iter().sum::<f64>() / n.max(1) as f64,
        kl_median: if n > 0 { kls[n / 2] } else { 0.0 },
        kl_max: kls.last().copied().unwrap_or(0.0),
        top1: top as f64 / n.max(1) as f64,
        max_dp,
    }
}

fn print_stats(label: &str, s: &SetStats) {
    println!(
        "{label}: questions {} KL mean {:.3e} median {:.3e} max {:.3e} top-1 {:.2}% max|dp| {:.3e}",
        s.n,
        s.kl_mean,
        s.kl_median,
        s.kl_max,
        s.top1 * 100.0,
        s.max_dp
    );
}

#[test]
#[ignore]
fn gate1a_projections() -> Result<()> {
    let tol = tolerances();
    let tr = tol["projection_output_identical_operands"]["tol_rel_l2"].as_f64().unwrap();
    let tm = tol["projection_output_identical_operands"]["tol_max_abs_over_row_absmax"].as_f64().unwrap();
    for (mode, sub) in [(ArithMode::DequantF16, "dequant_f16"), (ArithMode::Emulated, "emulated")] {
        let m = load(mode)?;
        let mut eng = Engine::for_weights(&m.s, &m.w, 4096, Chunks::default(), false)?;
        let d = RefDump::open(&ref_root().join(format!("quant_detail/card_pipeline_{sub}.safetensors")))?;
        for l in [0usize, 20] {
            for (module, part) in [
                ("self_attn.q_proj", "q"),
                ("self_attn.k_proj", "k"),
                ("self_attn.v_proj", "v"),
                ("self_attn.o_proj", "o"),
                ("mlp.gate_proj", "gate"),
                ("mlp.up_proj", "up"),
                ("mlp.down_proj", "down"),
            ] {
                let key = format!("model.layers.{l}.{module}");
                if !d.has(&format!("{key}.x16")) {
                    continue;
                }
                let (x, xs) = d.f32(&format!("{key}.x16"))?;
                let x16: Vec<f16> = x.iter().map(|&v| f16::from_f32(v)).collect();
                let (y, xq) = eng.project(l, part, &x16)?;
                let (yw, ys) = d.f32(&format!("{key}.y"))?;
                let n = ys[1];
                let e = err_rows(&y, &yw, n);
                // max |Δ| / row max |y|.
                let mut mrel = 0f64;
                for (g, w) in y.chunks(n).zip(yw.chunks(n)) {
                    let amax = w.iter().fold(0f32, |a, v| a.max(v.abs())) as f64;
                    let md = g.iter().zip(w).map(|(a, b)| (a - b).abs() as f64).fold(0.0, f64::max);
                    mrel = mrel.max(md / amax.max(1e-30));
                }
                let mut line = format!("{sub} L{l} {part}: [{}x{}] y rel-L2 {:.2e} max|d|/rowmax {:.2e}", xs[0], xs[1], e.rel_rms, mrel);
                assert!(e.rel_rms <= tr && mrel <= tm, "{line}");
                if let Some(xq) = xq {
                    let (xqw, _) = d.f32(&format!("{key}.xq16"))?;
                    let diff = xq.iter().zip(&xqw).filter(|(a, b)| a.to_f32().to_bits() != b.to_bits()).count();
                    line += &format!(" xq16 mismatches {diff}/{}", xq.len());
                    assert_eq!(diff, 0, "{line}");
                }
                println!("{line}");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore]
fn gate1a_single_layers() -> Result<()> {
    let tol = tolerances();
    for (mode, sub) in [(ArithMode::DequantF16, "dequant_f16"), (ArithMode::Emulated, "emulated")] {
        let t = &tol["single_layer_teacher_forced"][sub];
        let (tr, trow) = (t["tol_rel_l2"].as_f64().unwrap(), t["tol_row_rel_max"].as_f64().unwrap());
        let m = load(mode)?;
        let mut eng = Engine::for_weights(&m.s, &m.w, 4096, Chunks::default(), false)?;
        for case in ["card_pipeline", "card_example"] {
            let p = ref_root().join(format!("quant_detail/{case}_{sub}.safetensors"));
            if !p.exists() {
                continue;
            }
            let d = RefDump::open(&p)?;
            for l in [0usize, 3, 20, 22, 33] {
                let inp = if l == 0 { "embed_full".to_string() } else { format!("layer_{}_hidden_full", l - 1) };
                let outk = format!("layer_{l}_hidden_full");
                if !d.has(&inp) || !d.has(&outk) {
                    continue;
                }
                let (x, _) = d.f32(&inp)?;
                let got = eng.layer_teacher_forced(l, &x)?;
                let e = err_rows(&got, &d.f32(&outk)?.0, 4096);
                let line = format!("{sub} {case} layer {l}: rel-L2 {:.2e} (tol {tr:.1e}) worst row {:.2e} (tol {trow:.1e})", e.rel_rms, e.max_row_rel);
                println!("{line}");
                assert!(e.rel_rms <= tr && e.max_row_rel <= trow, "{line}");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore]
fn gate1a_dequant_end_to_end() -> Result<()> {
    let tol = tolerances();
    let t = &tol["dequant_f16"];
    let layer_tol: Vec<f64> = t["layer_rel_l2_tolerance"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let fn_tol = t["final_norm_rel_l2"]["tol"].as_f64().unwrap();
    let lg_tol = t["option_logit_max_abs"]["tol"].as_f64().unwrap();
    let p_tol = t["option_prob_max_abs"]["tol"].as_f64().unwrap();
    let kl_tol = t["kl_per_question"]["tol"].as_f64().unwrap();
    let m = load(ArithMode::DequantF16)?;
    let rs = run_set(&m, "dequant_f16", Chunks::default(), true)?;
    let mut fails = Vec::new();
    let mut worst_layer_ratio = 0f64;
    let (mut wfn, mut wlg) = (0f64, 0f64);
    for (name, ri, c) in &rs {
        for (l, e) in c.layers.iter().enumerate() {
            worst_layer_ratio = worst_layer_ratio.max(e.rel_rms / layer_tol[l]);
            if e.rel_rms > layer_tol[l] {
                fails.push(format!("{name} r{ri} layer {l} rel {:.2e} > {:.2e}", e.rel_rms, layer_tol[l]));
            }
        }
        if let Some(f) = c.final_norm {
            wfn = wfn.max(f.rel_rms);
            if f.rel_rms > fn_tol {
                fails.push(format!("{name} r{ri} final norm {:.2e}", f.rel_rms));
            }
        }
        for (qi, p) in c.probs.iter().enumerate() {
            wlg = wlg.max(p.max_dlogit);
            let mut w = p.want.clone();
            w.sort_by(|a, b| b.total_cmp(a));
            let margin = if w.len() > 1 { (w[0] - w[1]) as f64 } else { 1.0 };
            if p.max_dlogit > lg_tol || p.max_dp > p_tol || p.kl > kl_tol || (!p.top1_agree && margin > 0.02) {
                fails.push(format!(
                    "{name} r{ri} q{qi}: dlogit {:.3e} dp {:.3e} KL {:.3e} top1 {} (margin {margin:.3})",
                    p.max_dlogit, p.max_dp, p.kl, p.top1_agree
                ));
            }
        }
    }
    let s = stats(&rs);
    print_stats("gate 1a dequant vs dequant_f16 oracle", &s);
    println!("worst layer rel / tolerance {worst_layer_ratio:.3}; worst final-norm rel {wfn:.2e} (tol {fn_tol:.1e}); worst |dlogit| {wlg:.3e} (tol {lg_tol})");
    for f in &fails {
        println!("FAIL {f}");
    }
    assert!(fails.is_empty(), "{} gate 1a dequant failures", fails.len());
    Ok(())
}

#[test]
#[ignore]
fn gate1a_emulated_set() -> Result<()> {
    let tol = tolerances();
    let t = &tol["emulated"]["set_level"];
    let m = load(ArithMode::Emulated)?;
    let rs = run_set(&m, "emulated", Chunks::default(), false)?;
    let s = stats(&rs);
    print_stats("gate 1a emulated vs emulated oracle (set level)", &s);
    assert!(s.kl_mean <= t["tol_kl_mean"].as_f64().unwrap(), "KL mean");
    assert!(s.kl_median <= t["tol_kl_median"].as_f64().unwrap(), "KL median");
    assert!(s.top1 >= t["tol_top1_min"].as_f64().unwrap(), "top-1");
    Ok(())
}

/// BF16 quality thresholds (REFERENCE_QUANT.md §6: the oracle's own drift is dequant KL mean
/// 0.0092 / top-1 99.0%, emulated 0.0120 / 96.0%): grout must land within 1.5x of the oracle's
/// KL mean and at most 2 points lower top-1. The chunk noise control must stay below 1% of the
/// BF16 drift.
#[test]
#[ignore]
fn gate1b_bf16() -> Result<()> {
    for (mode, kl_lim, top_lim) in [(ArithMode::DequantF16, 0.0092 * 1.5, 0.97), (ArithMode::Emulated, 0.0120 * 1.5, 0.94)] {
        let m = load(mode)?;
        let rs = run_set(&m, "bf16", Chunks::default(), false)?;
        let s = stats(&rs);
        print_stats(&format!("gate 1b {mode:?} vs bf16"), &s);
        assert!(s.kl_mean <= kl_lim && s.top1 >= top_lim, "{mode:?} vs BF16 outside the oracle's drift");
        if mode == ArithMode::DequantF16 {
            // Noise control: chunk 1024 vs default chunks, grout vs grout.
            let rs2 = run_set(&m, "bf16", Chunks { qkv: 1024, mlp: 1024 }, false)?;
            let s2 = stats(&rs2);
            print_stats("gate 1b dequant chunk 1024 vs bf16", &s2);
            let mut kls = Vec::new();
            for (a, b) in rs.iter().zip(&rs2) {
                for (p, q) in a.2.probs.iter().zip(&b.2.probs) {
                    kls.push(readout::kl(&p.got, &q.got).max(0.0));
                }
            }
            let mean = kls.iter().sum::<f64>() / kls.len().max(1) as f64;
            let max = kls.iter().cloned().fold(0.0, f64::max);
            println!("chunk noise control (dequant, chunk 1024 vs 8192/4096): KL mean {mean:.3e} max {max:.3e}");
            assert!(mean < 0.01 * s.kl_mean.max(1e-6), "chunk noise {mean:.3e} vs drift {:.3e}", s.kl_mean);
        }
    }
    Ok(())
}
