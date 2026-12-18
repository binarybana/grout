//! Runs Nemotron-Decision reads with the layer-major engine: prepared reads
//! from a fixture (option probabilities out; packed layouts run as one
//! block-masked forward), or synthetic reads of given
//! lengths (benchmark: latency, reads/s, device memory).
//!
//! ```text
//! cargo build --release --example nemo_run
//! gpu-run -m "nemo run" -M 12 -- target/release/examples/nemo_run \
//!     [--model DIR] [--mode native|dequant|emulated] [--max-seq N] [--chunk-qkv N] [--chunk-mlp N] \
//!     [--host-embed] [--prealloc] [--attn f16|fp8] \
//!     (--prepared FILE.json[.gz] [--read I] | --bench 1024,8192,65536,131072 [--repeat N])
//! ```
//! `--mode` defaults to native, like `grout-decision`. `GROUT_MEMLOG=1` prints device memory at each stage. Bench reads are
//! random ids (fixed seed) ending in the readout token; timing is the
//! forward + readout wall time after a warm-up read of the same length.

use anyhow::{Context as _, Result, anyhow, bail};
use grout::nemotron_decision::engine::Engine;
use grout::nemotron_decision::fmha_fp8::AttnPrecision;
use grout::nemotron_decision::memplan::{self, Chunks, GIB};
use grout::nemotron_decision::prompt::PreparedRead;
use grout::nemotron_decision::eval;
use grout::nemotron_decision::readout::{self, ReadoutQuestion, readout};
use grout::nemotron_decision::weights::{self, ArithMode, LoadOptions};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

struct Args {
    model: PathBuf,
    mode: ArithMode,
    max_seq: usize,
    chunks: Chunks,
    host_embed: bool,
    prealloc: bool,
    prepared: Option<PathBuf>,
    read: Option<usize>,
    bench: Vec<usize>,
    repeat: usize,
    attn: AttnPrecision,
}

fn parse() -> Result<Args> {
    let mut a = Args {
        model: eval::model_dir(),
        mode: ArithMode::Native,
        max_seq: 131072,
        chunks: Chunks::from_env(),
        host_embed: false,
        prealloc: false,
        prepared: None,
        read: None,
        bench: vec![],
        repeat: 3,
        attn: AttnPrecision::from_env()?,
    };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let mut val = || it.next().with_context(|| format!("{k} needs a value"));
        match k.as_str() {
            "--model" => a.model = PathBuf::from(val()?),
            "--mode" => {
                a.mode = match val()?.as_str() {
                    "dequant" | "dequant_f16" | "dequant-f16" => ArithMode::DequantF16,
                    "emulated" => ArithMode::Emulated,
                    "native" => ArithMode::Native,
                    o => bail!("--mode {o}: native | dequant | emulated"),
                }
            }
            "--max-seq" => a.max_seq = val()?.parse()?,
            "--chunk-qkv" => a.chunks.qkv = val()?.parse()?,
            "--chunk-mlp" => a.chunks.mlp = val()?.parse()?,
            "--chunk" => {
                let c: usize = val()?.parse()?;
                a.chunks = Chunks { qkv: c, mlp: c };
            }
            "--host-embed" => a.host_embed = true,
            "--prealloc" => a.prealloc = true,
            "--prepared" => a.prepared = Some(PathBuf::from(val()?)),
            "--read" => a.read = Some(val()?.parse()?),
            "--bench" => a.bench = val()?.split(',').map(|s| s.parse()).collect::<Result<_, _>>()?,
            "--repeat" => a.repeat = val()?.parse()?,
            "--attn" => a.attn = AttnPrecision::parse(&val()?)?,
            o => bail!("unknown argument {o}"),
        }
    }
    Ok(a)
}

fn used_gib() -> f64 {
    let (mut f, mut t) = (0usize, 0usize);
    unsafe { cutile::cuda_core::sys::cuMemGetInfo_v2(&mut f, &mut t) };
    (t - f) as f64 / GIB
}

fn main() -> Result<()> {
    let a = parse()?;
    grout::model::enable_jit_disk_cache();
    let ctx = cutile::cuda_core::Context::new(0).map_err(|e| anyhow!("CUDA init: {e:?}"))?;
    let stream = ctx.new_stream().map_err(|e| anyhow!("stream: {e:?}"))?;
    memplan::memlog("start");
    let t0 = Instant::now();
    let opts = LoadOptions { mode: a.mode, embed_on_host: a.host_embed, ..Default::default() };
    let w = Arc::new(weights::load_with(&a.model, &stream, &opts)?);
    eprintln!("{}", w.stats.summary());
    eprintln!("load {:.1} s; device used {:.2} GiB", t0.elapsed().as_secs_f64(), used_gib());
    memplan::memlog("weights");
    let mut eng = Engine::for_weights_attn(&stream, &w, a.max_seq, a.chunks, a.prealloc, a.attn)?;
    memplan::memlog("engine");
    let final_w: Vec<f32> = {
        use cutile::cuda_async::device_operation::DeviceOp;
        cutile::api::copy_device_to_host_vec(&w.final_norm).sync_on(&stream).map_err(|e| anyhow!("{e:?}"))?
    };
    let head = |id: u32| -> Result<Vec<f32>> { Ok(w.lm_head.row_f32(id as usize)) };
    let mut peak_used = used_gib();

    if let Some(p) = &a.prepared {
        let case = eval::load_prepared(p)?;
        for (ri, r) in case.reads.iter().enumerate() {
            if a.read.is_some_and(|x| x != ri) {
                continue;
            }
            if r.has_mask || !r.positions_are_iota() {
                // Packed layout (P5): one block-masked forward with explicit positions.
                let v = eval::read_json(p)?;
                let pr: PreparedRead = serde_json::from_value(v["reads"][ri].clone())?;
                let t1 = Instant::now();
                let logits = eng.run_prepared(&pr, &final_w, &head, &|| false)?;
                let dt = t1.elapsed().as_secs_f64();
                peak_used = peak_used.max(used_gib());
                for (q, l) in r.questions.iter().zip(&logits) {
                    let probs = readout::softmax_t(l, q.temperature);
                    println!(
                        "{} read {ri} q{} ({}, {}) packed: tokens {} probs {:?} logits {:?} ({:.3} s)",
                        case.name,
                        q.index,
                        q.name,
                        q.kind,
                        r.ids.len(),
                        probs,
                        l,
                        dt
                    );
                }
                continue;
            }
            let qs = r.readout_questions()?;
            let t1 = Instant::now();
            eng.forward(&r.ids, None)?;
            let scores = readout(&eng, &r.ids, &qs, &final_w, &head)?;
            let dt = t1.elapsed().as_secs_f64();
            peak_used = peak_used.max(used_gib());
            for (q, s) in r.questions.iter().zip(&scores) {
                println!(
                    "{} read {ri} q{} ({}, {}): tokens {} probs {:?} logits {:?} ({:.3} s)",
                    case.name,
                    q.index,
                    q.name,
                    q.kind,
                    r.ids.len(),
                    s.probs,
                    s.logits,
                    dt
                );
            }
        }
    }

    let mut rng = 0x2545F4914F6CDD1Du64;
    for &len in &a.bench {
        let mut ids: Vec<u32> = (0..len)
            .map(|_| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                1000 + (rng % 100_000) as u32
            })
            .collect();
        ids[len - 1] = readout::READOUT_TOKEN;
        let qs = vec![ReadoutQuestion { row: len - 1, label_ids: vec![1065, 1066, 1067, 1068], temperature: 1.0 }];
        let tw = Instant::now();
        let jit0 = cutile::tile_kernel::jit_compile_count();
        eng.forward(&ids, None)?;
        readout(&eng, &ids, &qs, &final_w, &head)?;
        let warm = tw.elapsed().as_secs_f64();
        let jit = cutile::tile_kernel::jit_compile_count() - jit0;
        peak_used = peak_used.max(used_gib());
        let mut times = Vec::new();
        for _ in 0..a.repeat {
            let t1 = Instant::now();
            // The server's path (forward + readout, `Engine::run_read`).
            let s = eng.run_read(&ids, &qs, &final_w, &head, &|| false)?;
            times.push(t1.elapsed().as_secs_f64());
            std::hint::black_box(s);
        }
        peak_used = peak_used.max(used_gib());
        times.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let med = times[times.len() / 2];
        println!(
            "BENCH mode={:?} T={len} median {:.5} s (min {:.5} max {:.5}, n={}) reads/s {:.3} tok/s {:.0} warm {:.2} s (jit +{}); arena {:.3} GiB; device used {:.2} GiB",
            a.mode,
            med,
            times[0],
            times[times.len() - 1],
            times.len(),
            1.0 / med,
            len as f64 / med,
            warm,
            jit,
            eng.arena_bytes() as f64 / GIB,
            used_gib()
        );
        if memplan::memlog_enabled() {
            print!("{}", memplan::plan_table(&eng.dims, len, a.chunks, a.mode, eng.fused_swiglu(), a.max_seq, eng.cfg.attn));
        }
    }
    println!("peak device used (sampled after reads) {peak_used:.2} GiB; load peak {:.2} GiB", (w.stats.device_total - w.stats.free_peak) as f64 / GIB);
    Ok(())
}
