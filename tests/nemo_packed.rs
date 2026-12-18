//! Nemotron-Decision packed mode (P5): block-mask attention plan + kernel.
//!
//! CPU: `MaskPlan` tile classification vs brute force (all layouts, batches).
//! GPU: `fmha_block_masked` vs an f64 host reference on small shapes covering
//! accuracy, state_sees_no_questions, state_sees_all_questions and a
//! block-diagonal batch. Run with
//! `gpu-run -m "nemo packed tests" -M 6 -- target/release/deps/nemo_packed-*`.

use anyhow::Result;
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::Context;
use cutile::tensor::{Reshape, Tensor};
use grout::nemotron_decision::fmha_masked::{CAP_ALIGN, DeviceMask, MaskPlan, TILE, kv_cap_view, launch_fmha_block_masked, zero_kv_tails};
use grout::nemotron_decision::prompt::{Layout, MaskLayout};
use std::sync::Arc;

fn layout(state: usize, blocks: &[usize], all: bool) -> MaskLayout {
    let mut qb = Vec::new();
    let mut s = state;
    for &b in blocks {
        qb.push((s, s + b));
        s += b;
    }
    MaskLayout {
        decision_attention_layout: if all { Layout::StateSeesAllQuestions } else { Layout::StateSeesNoQuestions },
        state_length: state,
        question_blocks: qb,
        state_reads_questions: all,
    }
}

fn total(m: &MaskLayout) -> usize {
    m.question_blocks.last().unwrap().1
}

/// The plan's predicate equals `MaskLayout::allowed` (and block-diagonal
/// across reads), and its tile classes equal brute force.
fn check_plan(reads: &[(usize, Option<&MaskLayout>)]) {
    let plan = MaskPlan::batched(reads).unwrap();
    let t = plan.t;
    // Predicate vs MaskLayout::allowed.
    let mut offs = Vec::new();
    let mut o = 0;
    for &(n, _) in reads {
        offs.push(o);
        o += n;
    }
    assert_eq!(o, t);
    let read_of = |i: usize| offs.partition_point(|&x| x <= i) - 1;
    for i in 0..t {
        for j in 0..t {
            let (ri, rj) = (read_of(i), read_of(j));
            let want = ri == rj
                && match reads[ri].1 {
                    None => true,
                    Some(m) => m.allowed(i - offs[ri], j - offs[rj]),
                };
            assert_eq!(plan.allowed(i, j), want, "allowed({i},{j})");
        }
    }
    // Tile classes vs brute force: the descriptor walks every visible tile
    // and masks every walked tile that is not full; stats match.
    let nt = plan.t_pad / TILE;
    let mut visible = 0;
    let mut partial = 0;
    let mut runs = 0;
    for qt in 0..nt {
        let mut prev = 0u8;
        for kt in 0..nt {
            let (mut any, mut all) = (false, true);
            for i in qt * TILE..((qt + 1) * TILE).min(t) {
                for j in kt * TILE..(kt + 1) * TILE {
                    let a = j < t && plan.allowed(i, j);
                    any |= a;
                    all &= a;
                }
            }
            let want: u8 = if qt * TILE >= t || !any { 0 } else if all { 1 } else { 2 };
            if qt * TILE < t {
                let (walked, masked) = plan.desc_class(qt, kt);
                assert!(want == 0 || walked, "desc misses q tile {qt} k tile {kt}");
                assert!(!walked || want == 1 || masked, "desc walks q {qt} k {kt} (class {want}) unmasked");
            }
            visible += (want != 0) as usize;
            partial += (want == 2) as usize;
            runs += (want != 0 && want != prev) as usize;
            prev = want;
        }
    }
    assert_eq!(plan.stats.visible, visible);
    assert_eq!(plan.stats.partial, partial);
    assert_eq!(plan.stats.runs, runs);
}

#[test]
fn plan_matches_brute_force() {
    let none = layout(70, &[80, 80, 70], false);
    let all = layout(70, &[80, 80, 70], true);
    let tiny = layout(130, &[20, 7, 64, 33, 1, 100], false);
    let tiny_all = layout(130, &[20, 7, 64, 33, 1, 100], true);
    let aligned = layout(128, &[64, 128, 64], false);
    check_plan(&[(200, None)]);
    check_plan(&[(256, None)]);
    check_plan(&[(total(&none), Some(&none))]);
    check_plan(&[(total(&all), Some(&all))]);
    check_plan(&[(total(&tiny), Some(&tiny))]);
    check_plan(&[(total(&tiny_all), Some(&tiny_all))]);
    check_plan(&[(total(&aligned), Some(&aligned))]);
    check_plan(&[(130, None), (total(&none), Some(&none)), (50, None), (total(&tiny_all), Some(&tiny_all))]);
    check_plan(&[(64, None), (64, None), (1, None), (127, None)]);
}

#[test]
fn plan_density_realistic() {
    // State 8K + 8 questions x 200: the no-questions layout visits ~state^2 +
    // questions x (state + own), not T^2.
    let m = layout(8192, &[200; 8], false);
    let p = MaskPlan::single(total(&m), Some(&m)).unwrap();
    let s = p.stats;
    eprintln!("8K+8x200 none: {s:?} density {:.3}", s.density());
    assert!(s.density() < 0.90);
    let m = layout(8192, &[200; 8], true);
    let p = MaskPlan::single(total(&m), Some(&m)).unwrap();
    eprintln!("8K+8x200 all: {:?} density {:.3}", p.stats, p.stats.density());
}

// ---------------------------------------------------------------------------------------------------- GPU

const D: usize = 128;
const NQ: usize = 8;
const NKV: usize = 2;

fn rand_f16(n: usize, seed: u64, a: f32) -> Vec<f16> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let u = (x >> 40) as f32 / (1u64 << 24) as f32;
            f16::from_f32((u * 2.0 - 1.0) * a)
        })
        .collect()
}

fn upload(ctx: &ExecutionContext, v: Vec<f16>, shape: &[usize]) -> Result<Tensor<f16>> {
    let d = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(ctx.get_cuda_stream())?;
    Ok(d.reshape(shape).map_err(|e| anyhow::anyhow!("{e:?}"))?)
}

fn gpu_case(ctx: &ExecutionContext, name: &str, reads: &[(usize, Option<&MaskLayout>)], seed: u64) -> Result<()> {
    let plan = MaskPlan::batched(reads)?;
    let t = plan.t;
    let qh = rand_f16(t * NQ * D, seed, 2.0);
    let kh = rand_f16(NKV * t * D, seed + 1, 2.0);
    let vh = rand_f16(NKV * t * D, seed + 2, 1.0);
    let q = upload(ctx, qh.clone(), &[t, NQ, D])?;
    let k = upload(ctx, kh.clone(), &[NKV, t, D])?;
    let v = upload(ctx, vh.clone(), &[NKV, t, D])?;
    // NaN-filled: every row, padding included, must be written.
    let out = upload(ctx, vec![f16::NAN; plan.t_pad * NQ * D], &[plan.t_pad, NQ, D])?;
    let dm = DeviceMask::upload(ctx, &plan)?;
    let scale = 1.0 / (D as f32).sqrt();
    launch_fmha_block_masked(ctx, &out, &q, &k, &v, &dm, NQ, NKV, scale)?;
    ctx.get_cuda_stream().synchronize()?;
    let got: Vec<f16> = api::copy_device_to_host_vec(&Arc::new(out)).sync_on(ctx.get_cuda_stream())?;
    // The engine's capacity views (rows rounded up to `CAP_ALIGN`, one JIT
    // variant for every length): bit-identical rows < t, with NaN in every
    // K/V row past t (stale arena data; head stride t, as the engine's
    // contiguous K/V, t + 37 and t rounded up as the engine's layout, with NaN
    // gaps) cleared by `zero_kv_tails`.
    for gap in [0usize, 37, plan.t_pad - t] {
        let tp = plan.t_pad;
        let mut qc = qh.clone();
        qc.resize(tp * NQ * D, f16::from_f32(0.0));
        let qc = upload(ctx, qc, &[tp, NQ, D])?;
        let hs = (t + gap) * D;
        let lay = |x: &[f16]| -> Vec<f16> {
            let mut o = vec![f16::NAN; NKV * hs + tp * D];
            for h in 0..NKV {
                o[h * hs..h * hs + t * D].copy_from_slice(&x[h * t * D..(h + 1) * t * D]);
            }
            o
        };
        let (kb, vb) = (lay(&kh), lay(&vh));
        let (kn, vn) = (kb.len(), vb.len());
        let (kb, vb) = (upload(ctx, kb, &[kn])?, upload(ctx, vb, &[vn])?);
        // As the engine, once per packed forward: stale (here NaN) rows of the views past t -> 0.
        for b in [&kb, &vb] {
            zero_kv_tails(b, NKV, t, hs, ctx.get_cuda_stream())?;
        }
        let kc = unsafe { kv_cap_view(&kb, NKV, t, hs) };
        let vc = unsafe { kv_cap_view(&vb, NKV, t, hs) };
        assert!(kc.shape()[1] as usize >= t.next_multiple_of(CAP_ALIGN) && kc.shape()[1] as usize % CAP_ALIGN == 0);
        let out2 = upload(ctx, vec![f16::NAN; tp * NQ * D], &[tp, NQ, D])?;
        launch_fmha_block_masked(ctx, &out2, &qc, &kc, &vc, &dm, NQ, NKV, scale)?;
        ctx.get_cuda_stream().synchronize()?;
        let got2: Vec<f16> = api::copy_device_to_host_vec(&Arc::new(out2)).sync_on(ctx.get_cuda_stream())?;
        let n = t * NQ * D;
        let diff = (0..n).filter(|&i| got[i].to_bits() != got2[i].to_bits()).count();
        assert_eq!(diff, 0, "{name} gap {gap}: capacity views differ from exact views in {diff} of {n} values");
    }

    let (mut emax, mut e2, mut r2) = (0f64, 0f64, 0f64);
    for i in 0..t {
        for h in 0..NQ {
            let kvh = h / (NQ / NKV);
            let qr: Vec<f64> = (0..D).map(|d| qh[(i * NQ + h) * D + d].to_f64()).collect();
            let mut sc = Vec::new();
            for j in 0..t {
                if plan.allowed(i, j) {
                    let kr = &kh[(kvh * t + j) * D..(kvh * t + j + 1) * D];
                    let dot: f64 = (0..D).map(|d| qr[d] * kr[d].to_f64()).sum();
                    sc.push((j, dot * scale as f64));
                }
            }
            let mx = sc.iter().map(|x| x.1).fold(f64::NEG_INFINITY, f64::max);
            let mut den = 0f64;
            let mut acc = vec![0f64; D];
            for &(j, s) in &sc {
                let p = (s - mx).exp();
                den += p;
                for d in 0..D {
                    acc[d] += p * vh[(kvh * t + j) * D + d].to_f64();
                }
            }
            for d in 0..D {
                let want = acc[d] / den;
                let g = got[(i * NQ + h) * D + d].to_f64();
                assert!(g.is_finite(), "{name}: non-finite at row {i} head {h}");
                emax = emax.max((g - want).abs());
                e2 += (g - want).powi(2);
                r2 += want.powi(2);
            }
        }
    }
    // Padding rows see no key. Their output is unused (and on full tiles,
    // which skip the mask, it is a plain mean of V), but where every walked
    // tile of their q tile is masked they are the kernel's only rows with no
    // allowed key: those must come out exactly 0 (review 1.1; the old -1e30
    // running-max floor let masked scores become the max, giving a mean of V).
    let nt = plan.t_pad / TILE;
    let all_masked = t % TILE != 0
        && (0..nt).all(|kt| {
            let (w, m) = plan.desc_class(t / TILE, kt);
            !w || m
        });
    if all_masked {
        for i in t..plan.t_pad {
            for x in &got[i * NQ * D..(i + 1) * NQ * D] {
                assert!(x.to_bits() == 0, "{name}: padding row {i} (no allowed key) = {x}");
            }
        }
        eprintln!("{name}: {} key-less padding rows are 0", plan.t_pad - t);
    }
    let rel = (e2 / r2).sqrt();
    eprintln!("{name}: T={t} stats={:?} max_abs={emax:.2e} rel_rms={rel:.2e}", plan.stats);
    assert!(emax < 2e-2 && rel < 5e-3, "{name}: max_abs {emax} rel {rel}");
    Ok(())
}

fn have_gpu() -> bool {
    matches!(Context::device_count(), Ok(n) if n > 0)
}

#[test]
fn block_masked_attention_matches_reference() -> Result<()> {
    if !have_gpu() {
        eprintln!("skipping: no CUDA device");
        return Ok(());
    }
    grout::model::enable_jit_disk_cache();
    let stream = Context::new(0)?.new_stream()?;
    let ctx = ExecutionContext::new(stream);
    let none = layout(70, &[80, 80, 70], false);
    let all = layout(70, &[80, 80, 70], true);
    let tiny = layout(130, &[20, 7, 64, 33, 1, 100], false);
    let tiny_all = layout(130, &[20, 7, 64, 33, 1, 100], true);
    let aligned = layout(128, &[64, 128, 64], false);
    gpu_case(&ctx, "accuracy_200", &[(200, None)], 1)?;
    gpu_case(&ctx, "accuracy_256", &[(256, None)], 2)?;
    gpu_case(&ctx, "none", &[(total(&none), Some(&none))], 3)?;
    gpu_case(&ctx, "all", &[(total(&all), Some(&all))], 4)?;
    gpu_case(&ctx, "tiny_none", &[(total(&tiny), Some(&tiny))], 5)?;
    gpu_case(&ctx, "tiny_all", &[(total(&tiny_all), Some(&tiny_all))], 6)?;
    gpu_case(&ctx, "aligned", &[(total(&aligned), Some(&aligned))], 7)?;
    gpu_case(
        &ctx,
        "batch_mixed",
        &[(130, None), (total(&none), Some(&none)), (50, None), (total(&tiny_all), Some(&tiny_all))],
        8,
    )?;
    gpu_case(&ctx, "batch_short", &[(64, None), (64, None), (1, None), (127, None), (300, None)], 9)?;
    // Review 1.1: q tile 1 holds rows of both reads; it walks k tiles 0..5 in
    // order, so the second read's rows meet a fully masked tile (k tile 0)
    // before any allowed key.
    let reads: &[(usize, Option<&MaskLayout>)] = &[(100, None), (200, None)];
    let plan = MaskPlan::batched(reads)?;
    let (walked, _) = plan.desc_class(1, 0);
    assert!(walked && (0..TILE).all(|j| !plan.allowed(127, j)), "case does not cover a leading masked tile");
    gpu_case(&ctx, "leading_masked_tile", reads, 10)?;
    // Two straddling q tiles (rows 64..127: reads 0|1; 192..255: reads 1|2).
    gpu_case(&ctx, "leading_masked_tile_b", &[(70, None), (130, None), (3, None)], 11)?;
    Ok(())
}

// ---------------------------------------------------------------------------------------------------- Gate 5
//
// Needs the NVFP4 checkpoint and the packed reference dumps
// (`scripts/nemotron_decision_packed_reference.py`). Run:
// `gpu-run -m "nemo gate 5" -M 12 -- target/release/deps/nemo_packed-* --ignored gate5 --test-threads 1 --nocapture`

use grout::nemotron_decision::engine::Engine;
use grout::nemotron_decision::memplan::Chunks;
use grout::nemotron_decision::packed::PackedBatch;
use grout::nemotron_decision::prompt::PreparedRead;
use grout::nemotron_decision::eval::{self, RefDump, err_rows};
use grout::nemotron_decision::readout;
use grout::nemotron_decision::weights::{self, ArithMode, DecisionWeights, LoadOptions};
use std::path::PathBuf;

fn ref_root() -> PathBuf {
    eval::ref_dir()
}

fn td(sub: &str) -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/nemotron_decision")).join(sub)
}

/// Packed cases: agent P's shared-layout fixtures + the large `prepared_packed/` set.
const PACKED_CASES: &[(&str, &str)] = &[
    ("prepared", "card_pipeline_throughput"),
    ("prepared", "card_pipeline_all_questions"),
    ("prepared", "tp_20_questions"),
    ("prepared", "tp_all_questions_multi"),
    ("prepared", "tp_long_state_4q"),
    ("prepared", "tp_multi_question"),
    ("prepared_packed", "pk_1k_4q_none"),
    ("prepared_packed", "pk_1k_4q_all"),
    ("prepared_packed", "pk_8k_8q_none"),
    ("prepared_packed", "pk_8k_8q_all"),
    ("prepared_packed", "pk_24k_32q_none"),
    ("prepared_packed", "pk_24k_32q_all"),
];

fn load_read(dir: &str, name: &str) -> Result<PreparedRead> {
    let p = eval::prepared_path(&td(dir), name).ok_or_else(|| anyhow::anyhow!("{name}: no prepared file"))?;
    let v = eval::read_json(&p)?;
    let reads = v["reads"].as_array().unwrap();
    assert_eq!(reads.len(), 1, "{name}: one shared read expected");
    Ok(serde_json::from_value(reads[0].clone())?)
}

struct Model {
    s: Arc<cutile::cuda_core::Stream>,
    w: Arc<DecisionWeights>,
    final_w: Vec<f32>,
}

fn load_model(mode: ArithMode) -> Result<Model> {
    grout::model::enable_jit_disk_cache();
    let s = Context::new(0)?.new_stream()?;
    let dir = eval::model_dir();
    let w = Arc::new(weights::load_with(&dir, &s, &LoadOptions { mode, ..Default::default() })?);
    let final_w = api::copy_device_to_host_vec(&w.final_norm).sync_on(&s).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    Ok(Model { s, w, final_w })
}

struct QRes {
    name: String,
    got: Vec<f32>,
    got_logits: Vec<f32>,
    want: Vec<f32>,
    want_logits: Vec<f32>,
}

/// Runs every packed case; returns per-question results vs `<ref>/<sub>` and per-case layer errors.
fn run_packed_set(m: &Model, sub: &str, layers: bool) -> Result<(Vec<QRes>, Vec<(String, Vec<f64>, f64)>)> {
    let mut eng = Engine::for_weights(&m.s, &m.w, 32768, Chunks::default(), false)?;
    let head = |id: u32| -> Result<Vec<f32>> { Ok(m.w.lm_head.row_f32(id as usize)) };
    let h = eng.dims.hidden;
    let mut qres = Vec::new();
    let mut lres = Vec::new();
    for &(dir, name) in PACKED_CASES {
        let read = load_read(dir, name)?;
        let Some(dp) = RefDump::find(&ref_root().join(sub), name, 0, 1) else {
            eprintln!("{name}: no {sub} dump, skipped");
            continue;
        };
        let dump = RefDump::open(&dp)?;
        let ids = dump.i64("ids")?;
        assert!(ids.iter().zip(&read.ids).all(|(&a, &b)| a == b as i64) && ids.len() == read.ids.len(), "{name}: ids");
        let pos = dump.i64("positions")?;
        assert!(pos.iter().zip(&read.positions).all(|(&a, &b)| a == b as i64), "{name}: positions");
        let b = PackedBatch::new(&[&read])?;
        let sample: Vec<usize> = dump.i64("sample_rows")?.iter().map(|&r| r as usize).collect();
        let t0 = std::time::Instant::now();
        let fd = eng.forward_packed(&b, if layers { Some(&sample) } else { None }, &|| false)?;
        let scores = readout::readout(&eng, &b.ids, &b.readout, &m.final_w, &head)?;
        let secs = t0.elapsed().as_secs_f64();
        let mut lerr = Vec::new();
        if let Some(fd) = fd {
            for (l, got) in fd.layers.iter().enumerate() {
                lerr.push(err_rows(got, &dump.f32(&format!("layer_{l}_hidden"))?.0, h).rel_rms);
            }
        }
        let fnw = dump.f32("final_norm")?.0;
        let fng: Vec<f32> = scores.iter().flat_map(|s| s.hidden.iter().copied()).collect();
        let fn_err = err_rows(&fng, &fnw, h).rel_rms;
        eprintln!("{name} [{sub}]: T={} {secs:.2}s final_norm rel {fn_err:.2e} worst layer rel {:.2e}", b.len(), lerr.iter().cloned().fold(0.0, f64::max));
        lres.push((name.to_string(), lerr, fn_err));
        if let Ok(path) = std::env::var("GROUT_NEMO_DUMP_LOGITS") {
            // Bit-identity checks across builds: one line per question, logits as f32 bits.
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
            for (qi, s) in scores.iter().enumerate() {
                let bits: Vec<String> = s.logits.iter().map(|v| format!("{:08x}", v.to_bits())).collect();
                writeln!(f, "{sub} {name} q{qi} {}", bits.join(" "))?;
            }
        }
        for (qi, s) in scores.iter().enumerate() {
            qres.push(QRes {
                name: format!("{name} q{qi}"),
                got: s.probs.clone(),
                got_logits: s.logits.clone(),
                want: dump.f32(&format!("option_probs_f32_{qi}"))?.0,
                want_logits: dump.f32(&format!("option_logits_f32_{qi}"))?.0,
            });
        }
    }
    Ok((qres, lres))
}

fn summarize(label: &str, qs: &[QRes]) -> (f64, f64, f64) {
    let mut kls: Vec<f64> = qs.iter().map(|q| eval::kl(&q.want, &q.got).max(0.0)).collect();
    let top = qs.iter().filter(|q| eval::argmax(&q.want) == eval::argmax(&q.got)).count() as f64 / qs.len().max(1) as f64;
    let mdp = qs.iter().flat_map(|q| q.got.iter().zip(&q.want).map(|(a, b)| (a - b).abs() as f64)).fold(0.0, f64::max);
    kls.sort_by(f64::total_cmp);
    let mean = kls.iter().sum::<f64>() / kls.len().max(1) as f64;
    println!(
        "{label}: questions {} KL mean {mean:.3e} median {:.3e} max {:.3e} top-1 {:.2}% max|dp| {mdp:.3e}",
        qs.len(),
        kls.get(kls.len() / 2).copied().unwrap_or(0.0),
        kls.last().copied().unwrap_or(0.0),
        top * 100.0
    );
    (mean, top, mdp)
}

/// Gate 5: packed-mode probabilities vs the same-mode (dequant_f16) packed oracle within the P0
/// dequant tolerances, and vs the BF16 packed run as quality. Not compared with accuracy mode.
#[test]
#[ignore]
fn gate5_packed_vs_oracle() -> Result<()> {
    let tol: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(td("quant_tolerances.json"))?)?;
    let t = &tol["dequant_f16"];
    let layer_tol: Vec<f64> = t["layer_rel_l2_tolerance"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let fn_tol = t["final_norm_rel_l2"]["tol"].as_f64().unwrap();
    let lg_tol = t["option_logit_max_abs"]["tol"].as_f64().unwrap();
    let p_tol = t["option_prob_max_abs"]["tol"].as_f64().unwrap();
    let kl_tol = t["kl_per_question"]["tol"].as_f64().unwrap();
    let m = load_model(ArithMode::DequantF16)?;
    let (qs, ls) = run_packed_set(&m, "dequant_f16_packed", true)?;
    let mut fails = Vec::new();
    let mut worst = 0f64;
    for (name, lerr, fe) in &ls {
        for (l, &e) in lerr.iter().enumerate() {
            worst = worst.max(e / layer_tol[l]);
            if e > layer_tol[l] {
                fails.push(format!("{name} layer {l} rel {e:.2e} > {:.2e}", layer_tol[l]));
            }
        }
        if *fe > fn_tol {
            fails.push(format!("{name} final norm {fe:.2e}"));
        }
    }
    let mut wlg = 0f64;
    for q in &qs {
        let dl = q.got_logits.iter().zip(&q.want_logits).map(|(a, b)| (a - b).abs() as f64).fold(0.0, f64::max);
        let dp = q.got.iter().zip(&q.want).map(|(a, b)| (a - b).abs() as f64).fold(0.0, f64::max);
        let kl = eval::kl(&q.want, &q.got);
        wlg = wlg.max(dl);
        let mut w = q.want.clone();
        w.sort_by(|a, b| b.total_cmp(a));
        let margin = (w[0] - w[1]) as f64;
        let top_ok = eval::argmax(&q.want) == eval::argmax(&q.got) || margin <= 0.02;
        if dl > lg_tol || dp > p_tol || kl > kl_tol || !top_ok {
            fails.push(format!("{}: dlogit {dl:.3e} dp {dp:.3e} KL {kl:.3e} top1_ok {top_ok}", q.name));
        }
    }
    summarize("gate 5 packed dequant vs dequant_f16_packed oracle", &qs);
    println!("worst layer rel / tolerance {worst:.3}; worst |dlogit| {wlg:.3e} (tol {lg_tol})");
    let (qb, _) = run_packed_set(&m, "bf16_packed", false)?;
    let (kl_mean, top, _) = summarize("gate 5 quality: packed dequant vs bf16_packed", &qb);
    for f in &fails {
        println!("FAIL {f}");
    }
    assert!(fails.is_empty(), "{} gate 5 failures", fails.len());
    // Quality bar relative to the oracle's own drift on the same packed set (as gate 1b):
    // KL mean within 1.5x of the dequant oracle vs BF16, top-1 at most 2 points lower.
    assert_eq!(qs.len(), qb.len());
    let okl: Vec<f64> = qs.iter().zip(&qb).map(|(o, b)| eval::kl(&b.want, &o.want).max(0.0)).collect();
    let okl_mean = okl.iter().sum::<f64>() / okl.len().max(1) as f64;
    let otop = qs.iter().zip(&qb).filter(|(o, b)| eval::argmax(&o.want) == eval::argmax(&b.want)).count() as f64 / qs.len() as f64;
    println!("oracle drift (dequant_f16_packed vs bf16_packed): KL mean {okl_mean:.3e} top-1 {:.2}%", otop * 100.0);
    assert!(kl_mean <= 1.5 * okl_mean && top >= otop - 0.02, "packed quality vs BF16: KL mean {kl_mean:.3e} top-1 {top:.3}");
    Ok(())
}

/// Multi-read batching as the server runs it (`Engine::run_batch`: reads of different requests, accuracy and
/// shared-state layouts mixed, unaligned lengths, aligned to the attention tile in the batch): every read's
/// logits equal the same read run alone, bit for bit, in native mode (the server default), in any batch order.
/// `GROUT_NEMO_BATCH_MODE=dequant-f16|emulated` reports the difference in that mode instead (cuBLAS picks
/// shape-dependent kernels, so f16 modes are not expected to be bit-identical).
#[test]
#[ignore = "needs the checkpoint and the GPU"]
fn multi_read_batch_matches_single_reads() -> Result<()> {
    let mode_s = std::env::var("GROUT_NEMO_BATCH_MODE").unwrap_or_else(|_| "native".into());
    let mode = grout::nemotron_decision::server::engine_exec::EngineExecConfig::parse_mode(&mode_s)?;
    let mut reads: Vec<(String, PreparedRead)> = Vec::new();
    for name in [
        "card_pipeline", "multi_question", "len_00127", "len_00193", "raw_len_00065", "floats_json", "syn_choice_1k",
        "choice_256_options", "tp_all_questions_multi", "card_pipeline_all_questions", "tp_20_questions", "len_08193",
    ] {
        let p = eval::prepared_path(&td("prepared"), name).ok_or_else(|| anyhow::anyhow!("{name}: no prepared file"))?;
        let v = eval::read_json(&p)?;
        for (i, r) in v["reads"].as_array().unwrap().iter().enumerate() {
            reads.push((format!("{name}#{i}"), serde_json::from_value(r.clone())?));
        }
    }
    let total: usize = reads.iter().map(|r| r.1.ids.len().next_multiple_of(TILE)).sum();
    let m = load_model(mode)?;
    let mut eng = Engine::for_weights(&m.s, &m.w, total.max(8192), Chunks::default(), false)?;
    let head = |id: u32| -> Result<Vec<f32>> { Ok(m.w.lm_head.row_f32(id as usize)) };
    let never = || false;
    let single: Vec<Vec<Vec<f32>>> =
        reads.iter().map(|(_, r)| eng.run_prepared(r, &m.final_w, &head, &never)).collect::<Result<_>>()?;
    let fwd: Vec<&PreparedRead> = reads.iter().map(|r| &r.1).collect();
    let rev: Vec<&PreparedRead> = fwd.iter().rev().copied().collect();
    let got_fwd = eng.run_batch(&fwd, &m.final_w, &head, &never)?;
    let mut got_rev = eng.run_batch(&rev, &m.final_w, &head, &never)?;
    got_rev.reverse();
    let mut worst = 0f32;
    let mut differ = Vec::new();
    for (i, (name, _)) in reads.iter().enumerate() {
        for got in [&got_fwd[i], &got_rev[i]] {
            let d = got.iter().flatten().zip(single[i].iter().flatten()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert_eq!(got.len(), single[i].len(), "{name}: question count");
            worst = worst.max(d);
            if got != &single[i] {
                differ.push(name.clone());
            }
        }
    }
    eprintln!(
        "{mode_s}: {} reads ({} questions, {total} aligned tokens) batched vs alone: max |dlogit| {worst:.2e}, {} of {} differ",
        reads.len(),
        single.iter().map(|q| q.len()).sum::<usize>(),
        differ.len(),
        2 * reads.len()
    );
    if mode == ArithMode::Native {
        assert!(differ.is_empty(), "batched logits differ from single reads: {differ:?}");
    }
    Ok(())
}
