//! Prototype benchmark for weight-only block-Viterbi trellis quantization (Rust cuTile) on Muse Glimmer 1.5.
//!
//! Usage (under gpu-run):
//!   scripts/gpu-run -m "trellis selftest" -M 12 -- target/release/examples/glimmer_trellis --selftest
//!   scripts/gpu-run -m "trellis sweep"    -M 12 -- target/release/examples/glimmer_trellis --sweep --rows 256

use anyhow::{Context, Result, ensure};
use clap::Parser;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::CudaContext;
use cutile::prelude::ToHostVec;
use grout::glimmer::config::{HIDDEN, INTER, LAYERS};
use grout::glimmer::trellis::{
    BLOCK_LEN, CodebookKind, PackedTrellisReader, ReconStats, RhtMode, ScaleMode, Take, TrellisFileWriter, TrellisQuantizer, TrellisSpec,
    TrellisWeight, apply_rht_forward, apply_rht_inverse_f16, build_codebook, make_block_candidates, num_candidates,
    viterbi_block_cpu,
};
use grout::nemotron_decision::weights::Checkpoint;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    /// Path to BF16 Muse Glimmer 1.5 checkpoint.
    #[arg(long, default_value = "../hf_models/muse_glimmer_1_5_bf16")]
    bf16: PathBuf,
    /// Run CPU vs GPU bit-exact selftest on synthetic Gaussian blocks + RHT roundtrip test.
    #[arg(long)]
    selftest: bool,
    /// Run a parameter sweep on real Glimmer 1.5 MLP weights (3inst everywhere + RHT ablation).
    #[arg(long)]
    sweep: bool,
    /// Decoder layer index to inspect.
    #[arg(long, default_value_t = 0)]
    layer: usize,
    /// Matrix name inside mlp: gate_proj | up_proj | down_proj.
    #[arg(long, default_value = "gate_proj")]
    proj: String,
    /// Number of output rows to quantize (0 = full matrix).
    #[arg(long, default_value_t = 256)]
    rows: usize,
    /// Trellis window length L (12, 14, or 16).
    #[arg(long, default_value_t = 12)]
    l: usize,
    /// Bits per V=2 transition R (4=2.0, 5=2.5, 6=3.0, 7=3.5 bpw).
    #[arg(long, default_value_t = 5)]
    r: usize,
    /// Codebook: 3inst | gaussian.
    #[arg(long, default_value = "3inst")]
    codebook: String,
    /// Scale mode: amax | rms | topk | topk_rms | smart5.
    #[arg(long, default_value = "smart5")]
    scale: String,
    /// k for topk / topk_rms scale search.
    #[arg(long, default_value_t = 8)]
    topk: usize,
    /// RHT mode: none | k128 | k512 | 2d256.
    #[arg(long, default_value = "none")]
    rht: String,
    /// Disable free initial trellis state (start at state 0).
    #[arg(long)]
    fixed_init: bool,
    /// Disable closed-form L2 scale refinement after Viterbi.
    #[arg(long)]
    no_refine: bool,
    /// Max blocks per GPU chunk.
    #[arg(long, default_value_t = 4096)]
    chunk_blocks: usize,
    /// Quantize all 52 layers' MLP (gate_up + down) with 3inst and write to this path.
    #[arg(long)]
    quantize_all: Option<PathBuf>,
    /// Rewrite this file of `--quantize-all` in the packed format, which loads faster and is smaller, to `--out`. No GPU.
    #[arg(long, requires = "out")]
    pack: Option<PathBuf>,
    /// Write a file with the matrices of this packed file, except those of `--take`, to `--out`. Copies bytes. No GPU.
    #[arg(long, requires = "out")]
    splice: Option<PathBuf>,
    /// Matrices for `--splice` from another packed file, `FILE@gate_up|down|mlp:LAYERS`, e.g. `r6.trellis@gate_up:5-47`. Repeatable, later ones win.
    #[arg(long)]
    take: Vec<Take>,
    #[arg(long)]
    out: Option<PathBuf>,
}

fn parse_codebook(s: &str) -> Result<CodebookKind> {
    match s {
        "3inst" => Ok(CodebookKind::ThreeInst),
        "gaussian" => Ok(CodebookKind::Gaussian),
        _ => anyhow::bail!("unknown codebook `{s}` (expected 3inst | gaussian)"),
    }
}

fn parse_scale(s: &str, k: usize) -> Result<ScaleMode> {
    match s {
        "amax" => Ok(ScaleMode::Amax),
        "rms" => Ok(ScaleMode::Rms),
        "topk" => Ok(ScaleMode::TopK(k)),
        "topk_rms" => Ok(ScaleMode::TopKPlusRms(k)),
        "smart5" => Ok(ScaleMode::Smart5),
        _ => anyhow::bail!("unknown scale mode `{s}` (expected amax | rms | topk | topk_rms | smart5)"),
    }
}

fn parse_rht(s: &str) -> Result<RhtMode> {
    match s {
        "none" => Ok(RhtMode::None),
        "k128" => Ok(RhtMode::K128),
        "k512" => Ok(RhtMode::K512),
        "2d256" => Ok(RhtMode::TwoD256),
        _ => anyhow::bail!("unknown rht `{s}` (expected none | k128 | k512 | 2d256)"),
    }
}

fn rht_label(m: RhtMode) -> &'static str {
    match m {
        RhtMode::None => "none",
        RhtMode::K128 => "k128",
        RhtMode::K512 => "k512",
        RhtMode::TwoD256 => "2d256",
    }
}

fn gaussian_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1: f64 = rng.r#gen::<f64>().max(1e-12);
        let u2: f64 = rng.r#gen::<f64>();
        let r = (-2.0 * u1.ln()).sqrt();
        let th = 2.0 * std::f64::consts::PI * u2;
        out.push((r * th.cos() * 0.02) as f32);
        if out.len() < n {
            out.push((r * th.sin() * 0.02) as f32);
        }
    }
    out
}

fn run_selftest(stream: &std::sync::Arc<cutile::cuda_core::Stream>) -> Result<()> {
    println!("=== Selftest: RHT roundtrip + GPU cuTile vs CPU reference ===");
    // 1. RHT orthonormality roundtrip check
    let w_rht = gaussian_vec(256 * 512, 123);
    for m in [RhtMode::K128, RhtMode::K512, RhtMode::TwoD256] {
        let fwd = apply_rht_forward(&w_rht, 256, 512, m)?;
        let fwd_f16: Vec<cutile::core::f16> = fwd.iter().map(|&v| cutile::core::f16::from_f32(v)).collect();
        let back = apply_rht_inverse_f16(&fwd_f16, 256, 512, m)?;
        let max_err = w_rht
            .iter()
            .zip(back.iter())
            .map(|(a, b)| (a - b.to_f32()).abs())
            .fold(0.0f32, f32::max);
        ensure!(max_err < 1e-4, "RHT {m:?} roundtrip max_err={max_err}");
        println!("  PASS RHT {m:?} roundtrip max_err={max_err:.2e}");
    }

    // 2. Viterbi GPU vs CPU check
    let w = gaussian_vec(16 * BLOCK_LEN, 42);
    for &(l, r) in &[(12, 4), (12, 5), (12, 6), (14, 5)] {
        let kind = CodebookKind::ThreeInst;
        let spec = TrellisSpec::new(l, r)?;
        let (cb0, cb1, c_max) = build_codebook(spec, kind);
        let mode = ScaleMode::TopKPlusRms(6);
        let nc = num_candidates(mode);
        let q = TrellisQuantizer::new(stream.clone(), spec, kind, true, true, 16, nc)?;
        let gpu = q.quantize_chunk(&w, mode)?;

        for b in 0..16 {
            let blk = &w[b * BLOCK_LEN..(b + 1) * BLOCK_LEN];
            let mut cands = vec![0.0f32; nc];
            make_block_candidates(blk, mode, c_max, &mut cands);
            let mut best_s = cands[0];
            let mut best_m = f32::INFINITY;
            for &s in &cands {
                let (m, _, _, _, _) = viterbi_block_cpu(blk, s, spec, &cb0, &cb1, true, true);
                if m < best_m {
                    best_m = m;
                    best_s = s;
                }
            }
            let (_, _, _, _, recon_c) = viterbi_block_cpu(blk, best_s, spec, &cb0, &cb1, true, true);
            let recon_g = &gpu.recon[b * BLOCK_LEN..(b + 1) * BLOCK_LEN];
            let max_diff = recon_c
                .iter()
                .zip(recon_g.iter())
                .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
                .fold(0.0f32, f32::max);
            ensure!(max_diff < 1e-4, "L={l} R={r} 3inst blk={b}: max_diff={max_diff}");
        }
        let st = ReconStats::compute(&w, &gpu.recon, spec.bpw_total(true));
        // Also verify on-device `trellis_3inst_to_f16` dequant matches `gpu.recon` bit-for-bit!
        let tw = TrellisWeight::from_host(stream, 16, BLOCK_LEN, spec, gpu.syms.clone(), gpu.init_states.clone(), gpu.scales.clone())?;
        let out_dev = cutile::api::zeros::<cutile::core::f16>(&[16, BLOCK_LEN]).sync_on(stream).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let ctx = ExecutionContext::new(stream.clone());
        tw.dequant_rows_to_f16(&ctx, &out_dev, 0, 16)?;
        let dec_h: Vec<cutile::core::f16> = out_dev.to_host_vec().sync_on(stream).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let dec_max = dec_h.iter().zip(gpu.recon.iter()).map(|(a, b)| (a.to_f32() - b.to_f32()).abs()).fold(0.0f32, f32::max);
        ensure!(dec_max < 1e-5, "L={l} R={r} trellis_3inst_to_f16 mismatch max={dec_max}");
        println!(
            "  PASS L={l:2} R={r} ({:.1} bpw) 3inst: SNR={:.2} dB (Shannon {:.2} dB, gap {:.2} dB), dequant_err={dec_max:.2e}",
            spec.bpw_codes(),
            st.snr_db,
            st.shannon_db,
            st.shannon_db - st.snr_db
        );
    }
    Ok(())
}

/// Software NVFP4 (e2m1 + e4m3 per 16) reference on a flat f32 slice for SNR comparison.
fn nvfp4_stats(w: &[f32]) -> ReconStats {
    const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let amax_t = w.iter().map(|x| x.abs()).fold(0.0f32, f32::max).max(1e-12);
    let g2 = amax_t / (6.0 * 448.0);
    let mut recon = Vec::with_capacity(w.len());
    for blk in w.chunks_exact(16) {
        let amax_b = blk.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let s_raw = (amax_b / (6.0 * g2)).clamp(2.0f32.powi(-9), 448.0);
        let exp = s_raw.log2().floor();
        let step = 2.0f32.powf(exp - 3.0);
        let s_q = (s_raw / step).round() * step;
        let denom = (s_q * g2).max(1e-30);
        for &v in blk {
            let mag = (v.abs() / denom).min(6.0);
            let mut best = 0.0f32;
            let mut best_d = f32::INFINITY;
            for &c in &E2M1 {
                let d = (mag - c).abs();
                if d < best_d {
                    best_d = d;
                    best = c;
                }
            }
            let signed = if v < 0.0 { -best } else { best };
            recon.push(cutile::core::f16::from_f32(signed * denom));
        }
    }
    ReconStats::compute(w, &recon, 4.5)
}

fn load_mlp_slice(bf16_dir: &PathBuf, layer: usize, proj: &str, max_rows: usize) -> Result<(Vec<f32>, usize, usize)> {
    let ck = Checkpoint::open(bf16_dir).with_context(|| format!("open {}", bf16_dir.display()))?;
    let name = format!("model.language_model.layers.{layer}.mlp.{proj}.weight");
    let info = ck.info(&name)?;
    ensure!(info.shape.len() == 2, "{name}: expected 2D, got {:?}", info.shape);
    let (n_full, k) = (info.shape[0], info.shape[1]);
    let n = if max_rows == 0 || max_rows > n_full { n_full } else { max_rows };
    let hr = ck.host_rows(&name, n_full, k)?;
    let mut out = vec![0.0f32; n * k];
    for r in 0..n {
        hr.row_into(r, &mut out[r * k..(r + 1) * k]);
    }
    Ok((out, n, k))
}

#[allow(clippy::too_many_arguments)]
fn run_one(
    stream: &std::sync::Arc<cutile::cuda_core::Stream>,
    w_orig: &[f32],
    rows: usize,
    cols: usize,
    spec: TrellisSpec,
    kind: CodebookKind,
    mode: ScaleMode,
    rht: RhtMode,
    free_init: bool,
    refine: bool,
    chunk_blocks: usize,
) -> Result<(ReconStats, f64)> {
    let nc = num_candidates(mode);
    let nb_total = w_orig.len() / BLOCK_LEN;
    let cb = chunk_blocks.min(nb_total).max(1);
    let q = TrellisQuantizer::new(stream.clone(), spec, kind, free_init, refine, cb, nc)?;
    let t0 = Instant::now();
    let w_work = apply_rht_forward(w_orig, rows, cols, rht)?;
    let mut recon_rot = Vec::with_capacity(w_orig.len());
    for off in (0..nb_total).step_by(cb) {
        let take = cb.min(nb_total - off);
        let out = q.quantize_chunk(&w_work[off * BLOCK_LEN..(off + take) * BLOCK_LEN], mode)?;
        recon_rot.extend_from_slice(&out.recon);
    }
    let recon_orig = apply_rht_inverse_f16(&recon_rot, rows, cols, rht)?;
    let dt = t0.elapsed().as_secs_f64();
    let stats = ReconStats::compute(w_orig, &recon_orig, spec.bpw_total(free_init));
    Ok((stats, dt))
}

fn quantize_matrix_streaming(
    q: &TrellisQuantizer,
    w: &[f32],
    mode: ScaleMode,
) -> Result<(Vec<u8>, Vec<i32>, Vec<cutile::core::f16>, ReconStats)> {
    let nb_total = w.len() / BLOCK_LEN;
    let cb = q.chunk_blocks.min(nb_total).max(1);
    let mut syms = Vec::with_capacity(nb_total * 64);
    let mut init_states = Vec::with_capacity(nb_total);
    let mut scales = Vec::with_capacity(nb_total);
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    let mut max_e = 0.0f32;
    for off in (0..nb_total).step_by(cb) {
        let take = cb.min(nb_total - off);
        let slice = &w[off * BLOCK_LEN..(off + take) * BLOCK_LEN];
        let out = q.quantize_chunk(slice, mode)?;
        syms.extend_from_slice(&out.syms);
        init_states.extend_from_slice(&out.init_states);
        scales.extend_from_slice(&out.scales);
        for (&orig, &rec) in slice.iter().zip(out.recon.iter()) {
            let d = orig - rec.to_f32();
            sig += (orig as f64) * (orig as f64);
            err += (d as f64) * (d as f64);
            max_e = max_e.max(d.abs());
        }
    }
    let bpw_total = q.spec.bpw_total(q.free_init);
    let snr_db = 10.0 * (sig / err.max(1e-30)).log10();
    let rel_l2 = (err / sig.max(1e-30)).sqrt();
    let shannon_db = 20.0 * (2.0f64).log10() * bpw_total;
    Ok((
        syms,
        init_states,
        scales,
        ReconStats { num_weights: w.len(), snr_db, rel_l2, max_abs_err: max_e, shannon_db },
    ))
}

fn quantize_all_layers(
    stream: &std::sync::Arc<cutile::cuda_core::Stream>,
    bf16_dir: &PathBuf,
    out_path: &PathBuf,
    spec: TrellisSpec,
    mode: ScaleMode,
    free_init: bool,
    refine: bool,
    chunk_blocks: usize,
) -> Result<()> {
    let ck = Checkpoint::open(bf16_dir).with_context(|| format!("open {}", bf16_dir.display()))?;
    let nc = num_candidates(mode);
    let q = TrellisQuantizer::new(stream.clone(), spec, CodebookKind::ThreeInst, free_init, refine, chunk_blocks, nc)?;
    let mut writer = TrellisFileWriter::create(out_path, spec, LAYERS)?;
    let t_all = Instant::now();
    println!(
        "Quantizing all {LAYERS} Glimmer 1.5 MLP layers (3inst, L={}, R={} / {:.1} bpw, eff {:.3}, mode={mode:?}) -> {}",
        spec.l,
        spec.r,
        spec.bpw_codes(),
        spec.bpw_total(free_init),
        out_path.display()
    );
    let mut gate_up = vec![0.0f32; 2 * INTER * HIDDEN];
    let mut down = vec![0.0f32; HIDDEN * INTER];
    for l in 0..LAYERS {
        let tl = Instant::now();
        let g_name = format!("model.language_model.layers.{l}.mlp.gate_proj.weight");
        let u_name = format!("model.language_model.layers.{l}.mlp.up_proj.weight");
        let d_name = format!("model.language_model.layers.{l}.mlp.down_proj.weight");
        let hg = ck.host_rows(&g_name, INTER, HIDDEN)?;
        let hu = ck.host_rows(&u_name, INTER, HIDDEN)?;
        let hd = ck.host_rows(&d_name, HIDDEN, INTER)?;
        for r in 0..INTER {
            hg.row_into(r, &mut gate_up[r * HIDDEN..(r + 1) * HIDDEN]);
            hu.row_into(r, &mut gate_up[(INTER + r) * HIDDEN..(INTER + r + 1) * HIDDEN]);
        }
        for r in 0..HIDDEN {
            hd.row_into(r, &mut down[r * INTER..(r + 1) * INTER]);
        }
        let (gs, gi, gsc, gst) = quantize_matrix_streaming(&q, &gate_up, mode)?;
        writer.write_matrix(2 * INTER, HIDDEN, &gs, &gi, &gsc)?;
        let (ds, di, dsc, dst) = quantize_matrix_streaming(&q, &down, mode)?;
        writer.write_matrix(HIDDEN, INTER, &ds, &di, &dsc)?;
        println!(
            "  layer {:2}/{LAYERS}: gate_up SNR={:.2} dB (rel {:.4}) | down SNR={:.2} dB (rel {:.4}) | {:.1}s (total {:.0}s)",
            l + 1,
            gst.snr_db,
            gst.rel_l2,
            dst.snr_db,
            dst.rel_l2,
            tl.elapsed().as_secs_f64(),
            t_all.elapsed().as_secs_f64()
        );
    }
    writer.finish()?;
    println!("Done in {:.1}s -> {}", t_all.elapsed().as_secs_f64(), out_path.display());
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(args.take.is_empty() || args.splice.is_some(), "--take goes with --splice");
    if let (Some(src), Some(dst)) = (args.pack.as_ref().or(args.splice.as_ref()), &args.out) {
        ensure!(args.pack.is_none() || args.splice.is_none(), "--pack or --splice");
        let t0 = Instant::now();
        if args.pack.is_some() {
            grout::glimmer::trellis::pack_file(src, dst)?;
        } else {
            PackedTrellisReader::splice(src, &args.take)?.write(dst)?;
        }
        println!("{}: {:.2} GB in {:.1} s", dst.display(), std::fs::metadata(dst)?.len() as f64 / 1e9, t0.elapsed().as_secs_f64());
        return Ok(());
    }
    let ctx = CudaContext::new(0).context("CudaContext::new(0)")?;
    let stream = ctx.default_stream();

    if args.selftest {
        run_selftest(&stream)?;
        if !args.sweep && args.quantize_all.is_none() {
            return Ok(());
        }
    }

    if let Some(out_path) = &args.quantize_all {
        let spec = TrellisSpec::new(args.l, args.r)?;
        let mode = parse_scale(&args.scale, args.topk)?;
        return quantize_all_layers(
            &stream,
            &args.bf16,
            out_path,
            spec,
            mode,
            !args.fixed_init,
            !args.no_refine,
            args.chunk_blocks,
        );
    }

    if args.sweep {
        for proj in ["gate_proj", "down_proj"] {
            let (w, n, k) = load_mlp_slice(&args.bf16, args.layer, proj, args.rows)?;
            let nb = w.len() / BLOCK_LEN;
            let nv = nvfp4_stats(&w);
            println!(
                "\n=== Layer {} mlp.{proj} [{n} x {k}] ({nb} blocks of {BLOCK_LEN}, codebook=3inst) ===",
                args.layer
            );
            println!(
                "  NVFP4 baseline (4.500 bpw): SNR = {:5.2} dB (Shannon {:5.2}, gap {:4.2} dB), rel_l2 = {:.4}, max_err = {:.5}",
                nv.snr_db,
                nv.shannon_db,
                nv.shannon_db - nv.snr_db,
                nv.rel_l2,
                nv.max_abs_err
            );
            println!(
                "  {:>2} {:>3} {:>5} {:>6} {:>10} {:>7} {:>7} {:>6} {:>7} {:>8} {:>7}",
                "L", "bpw", "eff", "rht", "scale", "SNR dB", "Shan dB", "gap", "rel_l2", "max_err", "time_s"
            );

            let configs: Vec<(usize, usize, RhtMode, ScaleMode, &str)> = vec![
                // RHT ablation at L=12, 2.5 bpw with 3inst
                (12, 5, RhtMode::None, ScaleMode::TopKPlusRms(8), "topk8+rms"),
                (12, 5, RhtMode::K128, ScaleMode::TopKPlusRms(8), "topk8+rms"),
                (12, 5, RhtMode::K512, ScaleMode::TopKPlusRms(8), "topk8+rms"),
                (12, 5, RhtMode::TwoD256, ScaleMode::TopKPlusRms(8), "topk8+rms"),
                // RHT ablation at L=14, 2.5 & 3.0 bpw
                (14, 5, RhtMode::None, ScaleMode::TopKPlusRms(8), "topk8+rms"),
                (14, 5, RhtMode::K512, ScaleMode::TopKPlusRms(8), "topk8+rms"),
                (14, 5, RhtMode::TwoD256, ScaleMode::TopKPlusRms(8), "topk8+rms"),
                (14, 6, RhtMode::None, ScaleMode::TopKPlusRms(8), "topk8+rms"),
                (14, 6, RhtMode::TwoD256, ScaleMode::TopKPlusRms(8), "topk8+rms"),
                // L=16 across 2.5 / 3.0 / 3.5 bpw with 3inst (none vs 2d256)
                (16, 5, RhtMode::None, ScaleMode::TopKPlusRms(8), "topk8+rms"),
                (16, 5, RhtMode::TwoD256, ScaleMode::TopKPlusRms(8), "topk8+rms"),
                (16, 6, RhtMode::None, ScaleMode::TopKPlusRms(8), "topk8+rms"),
                (16, 6, RhtMode::TwoD256, ScaleMode::TopKPlusRms(8), "topk8+rms"),
                (16, 7, RhtMode::None, ScaleMode::TopKPlusRms(8), "topk8+rms"),
                (16, 7, RhtMode::TwoD256, ScaleMode::TopKPlusRms(8), "topk8+rms"),
            ];

            for (l, r, rht, mode, label) in configs {
                let spec = TrellisSpec::new(l, r)?;
                let cb_chunk = if l == 16 { 512 } else if l == 14 { 1024 } else { args.chunk_blocks };
                let (st, dt) = run_one(
                    &stream,
                    &w,
                    n,
                    k,
                    spec,
                    CodebookKind::ThreeInst,
                    mode,
                    rht,
                    !args.fixed_init,
                    !args.no_refine,
                    cb_chunk,
                )?;
                println!(
                    "  {:>2} {:>3.1} {:>5.3} {:>6} {:>10} {:>7.2} {:>7.2} {:>6.2} {:>7.4} {:>8.5} {:>7.2}",
                    l,
                    spec.bpw_codes(),
                    spec.bpw_total(!args.fixed_init),
                    rht_label(rht),
                    label,
                    st.snr_db,
                    st.shannon_db,
                    st.shannon_db - st.snr_db,
                    st.rel_l2,
                    st.max_abs_err,
                    dt
                );
            }
        }
        return Ok(());
    }

    let spec = TrellisSpec::new(args.l, args.r)?;
    let kind = parse_codebook(&args.codebook)?;
    let mode = parse_scale(&args.scale, args.topk)?;
    let rht = parse_rht(&args.rht)?;
    let (w, n, k) = load_mlp_slice(&args.bf16, args.layer, &args.proj, args.rows)?;
    let (st, dt) = run_one(
        &stream,
        &w,
        n,
        k,
        spec,
        kind,
        mode,
        rht,
        !args.fixed_init,
        !args.no_refine,
        args.chunk_blocks,
    )?;
    let nv = nvfp4_stats(&w);
    println!(
        "Layer {} mlp.{} [{n} x {k}]: L={} R={} ({:.1} bpw, eff {:.3}) {:?} rht={} -> SNR={:.2} dB (Shannon {:.2}, gap {:.2} dB), rel_l2={:.4}, max_err={:.5}, {:.2}s (NVFP4 4.5 bpw: SNR={:.2} dB, rel_l2={:.4})",
        args.layer,
        args.proj,
        args.l,
        args.r,
        spec.bpw_codes(),
        spec.bpw_total(!args.fixed_init),
        kind,
        rht_label(rht),
        st.snr_db,
        st.shannon_db,
        st.shannon_db - st.snr_db,
        st.rel_l2,
        st.max_abs_err,
        dt,
        nv.snr_db,
        nv.rel_l2,
    );
    Ok(())
}
