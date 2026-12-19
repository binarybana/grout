use anyhow::{Context, Result, bail};
use clap::Parser;
use grout::inkling::InklingEngine;
use grout::inkling::dspark::MtpMode;
use grout::inkling::engine::SamplingParams;
use grout::model::Qwen3Engine;
use grout::qwen4::Qwen4Engine;
use std::path::{Path, PathBuf};

#[derive(Parser, Debug)]
#[command(author, version, about = "Qwen3, Inkling-2-Mini, Qwen4 and Muse Glimmer inference engine on cutile-rs")]
struct Args {
    /// Checkpoint directory, or a Hugging Face repo id (e.g.
    /// thinkingmachines/Inkling-2-Mini) already in the HF cache.
    #[arg(long)]
    model: PathBuf,

    /// The prompt, or `@PATH` to read it from a file (long prompts: one
    /// argument is capped at 128 KiB).
    #[arg(long)]
    prompt: String,

    #[arg(long, default_value_t = 128)]
    max_new_tokens: usize,

    /// Context length in tokens; Qwen4 also takes `auto` (the largest
    /// multiple of 1024 that fits next to the reserve, up to 1M; env
    /// `GROUT_QWEN4_AUTO_CAP` lowers the bound).
    #[arg(long, value_parser = grout::qwen4::engine::parse_max_seq)]
    max_seq_len: Option<usize>,

    /// Qwen4 QSA K/V cache: f16, int8 or nvfp4, optionally `:own` (the
    /// chunk's own rows also read back quantized). Default:
    /// `GROUT_QWEN4_KV`, else nvfp4. Muse Glimmer: format of the global
    /// layers' KV cache: nvfp4 (default, also as auto) or f16. nvfp4 costs
    /// +0.006 to +0.009 nats/token on long decodes against f16, which is over
    /// the +0.005 its quality gate allowed; f16 avoids that and takes 3.6x
    /// the memory per token.
    #[arg(long)]
    kv_dtype: Option<String>,

    /// Qwen4 pooled indexer keys: f16 or fp8 (e4m3). Default:
    /// `GROUT_QWEN4_INDEXER`, else fp8.
    #[arg(long)]
    indexer_dtype: Option<String>,

    #[arg(long, default_value_t = false)]
    sample: bool,

    #[arg(long, default_value_t = false)]
    raw_prompt: bool,

    #[arg(long, default_value_t = false)]
    device_argmax: bool,

    #[arg(long, default_value_t = false)]
    profile: bool,

    /// Discarded warmup generations before the measured run. The first
    /// generate() pays JIT compile + decode-graph capture (~0.85s of cold
    /// prefill), which otherwise lands in the reported prompt t/s. The
    /// default 1 warmup makes the reported t/s reflect steady state; set 0
    /// to see cold-start numbers.
    #[arg(long, default_value_t = 1)]
    warmup_reps: usize,

    /// Thinking effort for the chat template. Inkling: none, minimal, low,
    /// medium, high, xhigh, max, or a number in [0, 0.99]. Qwen4: off, low,
    /// high, xhigh.
    #[arg(long, default_value = "high")]
    reasoning_effort: String,

    /// Inkling and Qwen4: prefill chunk size (tokens per forward pass; also
    /// sizes the activation buffers, about 2 GB at 4096 for Inkling).
    /// Default 4096 (Inkling); Qwen4: 4096 when an explicit context fits at
    /// it, else 2048 (`GROUT_QWEN4_AUTO_CHUNK=0`: 2048).
    #[arg(long)]
    prefill_chunk: Option<usize>,

    /// Inkling only: sampling temperature (with --sample).
    #[arg(long, default_value_t = 1.0)]
    temperature: f32,

    /// Inkling only: top-k cutoff for sampling (0 disables).
    #[arg(long, default_value_t = 0)]
    top_k: usize,

    /// Inkling only: nucleus cutoff for sampling.
    #[arg(long, default_value_t = 1.0)]
    top_p: f32,

    /// Inkling only: min-p cutoff for sampling (0 disables).
    #[arg(long, default_value_t = 0.0)]
    min_p: f32,

    /// Inkling only: sampling seed (default: random).
    #[arg(long)]
    seed: Option<u64>,

    /// Inkling only: require speculative decoding with the checkpoint's
    /// DSpark draft head (`mtp.safetensors`), greedy or plain temperature
    /// sampling (exact rejection sampling); ignored with top-k / top-p /
    /// min-p. On by default when the file exists and fits in device memory.
    /// Qwen4: require the MTP draft layer (speculative decoding, greedy and
    /// sampled); on by default when it fits next to --max-seq-len.
    #[arg(long, overrides_with = "no_mtp")]
    mtp: bool,

    /// Plain decoding, without the draft head (Inkling: DSpark; Qwen4: MTP).
    #[arg(long, overrides_with = "mtp")]
    no_mtp: bool,

    /// Inkling and Qwen4: reproducible speculative decoding. The draft policy
    /// prices rounds from a fixed cost table instead of measured times, so
    /// the output depends only on the prompt, sampling settings, seed and
    /// --max-seq-len / --prefill-chunk; unseeded sampling uses seed 0. Also
    /// `GROUT_INKLING_DETERMINISTIC=1`.
    #[arg(long)]
    deterministic: bool,

    /// Muse Glimmer: `w4a4x2` (default: prefill with activations as a sum
    /// of two FP4 terms and MXFP8 attention over NVFP4 KV, 2-3x as fast as
    /// W4A16 and within the quality gate), `fast` (W4A16 and f16 attention),
    /// `reference` (W4A16 through plain kernels; what correctness is judged
    /// on), or `w4a4` (opt-in:
    /// W4A4 MLPs in prefill, which fails the quality gate: KL against BF16
    /// 1.28x / 1.23x W4A16's with static / dynamic activation scales, loss
    /// +0.0079 / +0.0051 nats/token; the limits are 1.15x and 0.005).
    #[arg(long, default_value = grout::glimmer::engine::ARITH_DEFAULT)]
    arith: String,

    /// Qwen4: an image file (PNG, JPEG, GIF, WebP) placed before the
    /// prompt text; repeatable. Loads the vision tower (~1.3 GiB).
    #[arg(long)]
    image: Vec<PathBuf>,

    /// Qwen4: largest image in LM tokens (32 x 32 pixels each); larger
    /// images are downscaled. Default 1024.
    /// Muse-Glimmer: the same in tokens of 28 x 28 pixels, at most 4096 (the default).
    #[arg(long)]
    image_max_tokens: Option<usize>,
}

fn model_type(model_dir: &Path) -> Result<String> {
    let path = model_dir.join("config.json");
    let text = std::fs::read_to_string(&path).with_context(|| format!("failed to read {}", path.display()))?;
    let v: serde_json::Value = serde_json::from_str(&text).with_context(|| format!("failed to parse {}", path.display()))?;
    Ok(v.get("model_type").and_then(|m| m.as_str()).unwrap_or("").to_string())
}

/// Named levels from Inkling's chat template (`effort_map`).
fn parse_reasoning_effort(raw: &str) -> Result<f32> {
    Ok(match raw.trim() {
        "none" => 0.0,
        "minimal" => 0.1,
        "low" => 0.2,
        "medium" => 0.7,
        "high" => 0.9,
        "xhigh" | "max" => 0.99,
        other => other.parse::<f32>().with_context(|| format!("unknown reasoning effort `{other}`"))?,
    })
}

fn run_inkling(args: &Args) -> Result<()> {
    let max_seq = args.max_seq_len.filter(|&n| n != grout::qwen4::engine::MAX_SEQ_AUTO).unwrap_or(65536);
    let mut engine = InklingEngine::load(&args.model, max_seq, args.prefill_chunk.unwrap_or(4096))?;
    engine.set_chat_template_enabled(!args.raw_prompt);
    engine.set_reasoning_effort(parse_reasoning_effort(&args.reasoning_effort)?)?;
    if args.deterministic {
        engine.set_deterministic(true);
    }
    if args.sample {
        engine.set_sampling(Some(SamplingParams {
            temperature: args.temperature,
            top_k: args.top_k,
            top_p: args.top_p,
            min_p: args.min_p,
            seed: args.seed.or(engine.deterministic().then_some(0)),
        }));
    }
    if args.device_argmax || args.profile {
        eprintln!("note: --device-argmax and --profile apply to the Qwen3 engine only");
    }
    let mtp = MtpMode::from_flags(args.mtp, args.no_mtp);
    if args.sample && (args.top_k > 0 || args.top_p < 1.0 || args.min_p > 0.0) {
        if mtp == MtpMode::On {
            eprintln!("note: --mtp applies to greedy and plain temperature sampling; ignored with top-k / top-p / min-p");
        }
    } else {
        if engine.load_mtp_mode(mtp)? {
            // JIT, graphs and the round costs the draft policy starts from.
            let ids = engine.encode(&engine.render_prompt("Hello"))?;
            engine.warm_spec_graphs(&ids)?;
        }
    }
    println!("Loaded Inkling-2-Mini from {}", engine.model_dir().display());
    println!("Prompt: {}", short_prompt(&args.prompt));
    println!("Generating {} tokens...", args.max_new_tokens);
    let warmup_tokens = args.max_new_tokens.min(8);
    for _ in 0..args.warmup_reps {
        let _ = engine.generate(&args.prompt, warmup_tokens)?;
    }
    let out = engine.generate(&args.prompt, args.max_new_tokens)?;
    println!();
    println!("{}", out.text);
    println!(
        "t/s: {:.2} prompt, {:.2} decode (prompt_tokens={}, generated_tokens={}, prompt_s={:.3}, decode_s={:.3})",
        out.prompt_tps(),
        out.decode_tps(),
        out.prompt_tokens,
        out.token_ids.len(),
        out.prompt_elapsed.as_secs_f64(),
        out.decode_elapsed.as_secs_f64(),
    );
    if let Some(len) = out.mean_accepted_len() {
        println!(
            "mtp: {} rounds, {:.2} tokens/round ({} of {} drafts accepted)",
            out.spec_rounds,
            len,
            out.spec_accepted,
            out.spec_rounds * grout::inkling::dspark::DRAFT_TOKENS,
        );
        println!("{}", out.spec.summary(out.decode_elapsed.as_secs_f64()));
    }
    Ok(())
}

fn run_qwen4(args: &Args) -> Result<()> {
    use grout::qwen4::engine::{MAX_SEQ, T_AUTO};
    let max_seq = args.max_seq_len.unwrap_or(MAX_SEQ);
    // Qwen4: MTP speculative decoding is on when the draft layer fits
    // (`--mtp` requires it, `--no-mtp` turns it off; else
    // `GROUT_QWEN4_MTP=1|0|auto`, default auto).
    use grout::qwen4::engine::LoadOpts;
    let mut opts = LoadOpts::from_env()?;
    opts.qsa = grout::qwen4::qsa::QsaFormat::resolve(args.kv_dtype.as_deref(), args.indexer_dtype.as_deref())?;
    opts.mtp = LoadOpts::mtp_from_flags(args.mtp, args.no_mtp)?;
    let max_tokens = args.image_max_tokens.unwrap_or(grout::qwen4::engine::VISION_TOKENS_DEFAULT);
    let images = args
        .image
        .iter()
        .map(|p| {
            let bytes = std::fs::read(p).with_context(|| format!("failed to read {}", p.display()))?;
            grout::qwen4::vision::prepare_image(&bytes, grout::qwen4::vision::max_pixels_for(max_tokens))
                .with_context(|| format!("image {}", p.display()))
        })
        .collect::<Result<Vec<_>>>()?;
    if !images.is_empty() {
        opts.vision_tokens = max_tokens;
    }
    let mut engine = Qwen4Engine::load_with(&args.model, max_seq, args.prefill_chunk.unwrap_or(T_AUTO), opts)?;
    engine.set_deterministic(args.deterministic);
    if args.sample {
        engine.set_sampling(Some(SamplingParams {
            temperature: args.temperature,
            top_k: args.top_k,
            top_p: args.top_p,
            min_p: args.min_p,
            seed: args.seed.or(args.deterministic.then_some(0)),
        }));
    }
    let prompt = if args.raw_prompt {
        args.prompt.clone()
    } else {
        // Images first, then the text (one `<|image_pad|>` per image,
        // expanded below; `--raw-prompt` must carry its own placeholders).
        let marks: String = images.iter().map(|_| "<|vision_start|><|image_pad|><|vision_end|>").collect();
        engine.render_prompt(&format!("{marks}{}", args.prompt), &args.reasoning_effort)
    };
    let grids: Vec<_> = images.iter().map(|i| i.grid).collect();
    let ids = grout::qwen4::engine::expand_image_pads(&engine.encode(&prompt)?, &grids)?;
    println!("Loaded Qwen4 from {}", engine.model_dir().display());
    println!("Prompt: {}", short_prompt(&args.prompt));
    for (p, g) in args.image.iter().zip(&grids) {
        println!("Image: {} ({}x{} patches, {} tokens)", p.display(), g.gh, g.gw, g.tokens());
    }
    println!("Generating {} tokens...", args.max_new_tokens);
    for _ in 0..args.warmup_reps {
        if !images.is_empty() {
            engine.queue_images(images.clone())?;
        }
        let _ = engine.generate_ids(&ids, args.max_new_tokens.min(8))?;
    }
    if !images.is_empty() {
        engine.queue_images(images.clone())?;
    }
    let out = engine.generate_ids(&ids, args.max_new_tokens)?;
    println!();
    println!("{}", out.text);
    println!(
        "t/s: {:.2} prompt, {:.2} decode (prompt_tokens={}, generated_tokens={}, prompt_s={:.3}, decode_s={:.3})",
        out.prompt_tps(),
        out.decode_tps(),
        out.prompt_tokens,
        out.token_ids.len(),
        out.prompt_elapsed.as_secs_f64(),
        out.decode_elapsed.as_secs_f64(),
    );
    if let Some(st) = &out.spec {
        println!("{}", st.line());
    }
    Ok(())
}

fn run_glimmer(args: &Args) -> Result<()> {
    use grout::glimmer::engine::{CHUNK_AUTO, DEFAULT_MAX_SEQ, EngineOptions, GlimmerModel, Policy};
    use grout::glimmer::vision::MAX_IMAGE_TOKENS;
    for (on, flag) in [(args.device_argmax, "--device-argmax"), (args.profile, "--profile"), (args.mtp, "--mtp")] {
        if on {
            eprintln!("note: {flag} is not supported for Muse Glimmer here; ignored");
        }
    }
    let image_cap = args.image_max_tokens.unwrap_or(MAX_IMAGE_TOKENS);
    anyhow::ensure!(
        (1..=MAX_IMAGE_TOKENS).contains(&image_cap),
        "--image-max-tokens {image_cap}: Muse-Glimmer takes 1 to {MAX_IMAGE_TOKENS} tokens per image"
    );
    let images = args
        .image
        .iter()
        .map(|p| {
            let bytes = std::fs::read(p).with_context(|| format!("failed to read image {}", p.display()))?;
            grout::glimmer::vision::prepare_image(&bytes, image_cap).with_context(|| format!("image {}", p.display()))
        })
        .collect::<Result<Vec<_>>>()?;
    let grids: Vec<_> = images.iter().map(|i| i.grid).collect();
    let policy = Policy::parse(&args.arith)?;
    let opts = EngineOptions {
        max_seq: args.max_seq_len.unwrap_or(DEFAULT_MAX_SEQ),
        chunk: args.prefill_chunk.unwrap_or(CHUNK_AUTO),
        policy,
        kv: args.kv_dtype.as_deref().map(|k| grout::glimmer::engine::user_kv_format(k, &policy)).transpose()?,
        reserve: grout::glimmer::vision_encoder::VisionEncoder::total_bytes(&grids),
        ..Default::default()
    };
    if opts.policy.mlp_prefill.one_term() {
        eprintln!("warning: {}", grout::glimmer::engine::W4A4_HELP);
    }
    let mut m = GlimmerModel::load(&args.model, &opts)?;
    // Images go before the text, one `<|patch|>` each (written by the template; --raw-prompt places its own).
    let prompt = if args.raw_prompt { args.prompt.clone() } else { m.render_image_prompt(images.len(), &args.prompt, &args.reasoning_effort)? };
    let mut ids = m.encode(&prompt)?;
    let mut embeds = None;
    if !images.is_empty() {
        let (expanded, positions) = grout::glimmer::vision::expand_images(&ids, &grids)?;
        ids = expanded;
        // The tower's memory is freed before generation.
        let t = std::time::Instant::now();
        let rows = grout::glimmer::vision_encoder::VisionEncoder::load(&args.model, m.engine.stream())?.encode_all(&images)?;
        println!("Encoded {} image(s), {} tokens in {:.2} s (tower load included)", images.len(), positions.len(), t.elapsed().as_secs_f64());
        embeds = Some(grout::glimmer::engine::EmbedOverride { positions, rows });
    }
    // With --sample: the CLI's values, where the checkpoint's generation_config.json fills in unset cutoffs.
    let sampling = args.sample.then(|| SamplingParams {
        temperature: args.temperature,
        top_k: if args.top_k == 0 { m.generation.top_k } else { args.top_k },
        top_p: if args.top_p >= 1.0 { m.generation.top_p } else { args.top_p },
        min_p: args.min_p,
        seed: args.seed.or(args.deterministic.then_some(0)),
    });
    let f16 = m.engine.kv().config().format == grout::glimmer::kv::KvFormat::F16;
    for l in grout::glimmer::engine::quality_notes(if f16 { "f16" } else { "nvfp4" }, m.engine.policy.mlp_prefill) {
        eprintln!("{l}");
    }
    println!("Loaded Muse Glimmer from {} (arith {}, max_seq {})", m.dir.display(), args.arith, m.engine.max_seq());
    println!("Prompt: {}", short_prompt(&args.prompt));
    println!("Generating {} tokens...", args.max_new_tokens);
    let stop = m.generation.eos_token_id.clone();
    for _ in 0..args.warmup_reps {
        m.engine.reset();
        m.engine.generate(&ids, args.max_new_tokens.min(8), sampling.as_ref(), &stop, &mut |_| true)?;
    }
    m.engine.reset();
    let (mut rest, mut head_s) = (&ids[..], std::time::Duration::ZERO);
    if embeds.is_some() {
        let t = std::time::Instant::now();
        // `generate` feeds plain tokens: run everything but the last token (always text) with the image rows first.
        let (head, last) = ids.split_at(ids.len() - 1);
        m.engine.prefill_with(head, embeds.as_ref(), &[], &mut |_, _, _| Ok(()))?;
        rest = last;
        head_s = t.elapsed();
    }
    let mut out = m.engine.generate(rest, args.max_new_tokens, sampling.as_ref(), &stop, &mut |_| true)?;
    out.prompt_tokens = ids.len();
    out.prompt += head_s;
    println!();
    // Special tokens stay visible: they carry the recipient headers (`to=self`, `to=user`).
    println!("{}", m.decode_text(&out.tokens, false)?);
    println!(
        "t/s: {:.2} prompt, {:.2} decode (prompt_tokens={}, generated_tokens={}, prompt_s={:.3}, decode_s={:.3})",
        out.prompt_tps(),
        out.decode_tps(),
        out.prompt_tokens,
        out.tokens.len(),
        out.prompt.as_secs_f64(),
        out.decode.as_secs_f64(),
    );
    Ok(())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let mut args = Args::parse();
    args.model = grout::hf_cache::resolve_model_arg(&args.model)?;
    if let Some(path) = args.prompt.strip_prefix('@') {
        args.prompt = std::fs::read_to_string(path).with_context(|| format!("failed to read the prompt file {path}"))?;
    }
    match model_type(&args.model)?.as_str() {
        "inkling2_loop" => return run_inkling(&args),
        "qwen4_moe" => return run_qwen4(&args),
        "muse_glimmer" => return run_glimmer(&args),
        "qwen3" | "" => {}
        other => bail!("unsupported model_type `{other}` (expected qwen3, inkling2_loop, qwen4_moe or muse_glimmer)"),
    }
    let mut engine = Qwen3Engine::load(&args.model, args.max_seq_len).await?;
    engine.set_sampling_enabled(args.sample);
    engine.set_chat_template_enabled(!args.raw_prompt);
    engine.set_device_argmax_enabled(args.device_argmax);
    engine.set_profile_enabled(args.profile);

    println!("Loaded model from {}", engine.model_dir().display());
    println!("Prompt: {}", short_prompt(&args.prompt));
    println!("Generating {} tokens...", args.max_new_tokens);

    // Warmup (discarded): the first generate() pays JIT compile + decode-graph
    // capture, which would otherwise pollute the reported prompt t/s. A few
    // decode tokens are enough to JIT the prefill path and capture/replay the
    // decode graph, so cap warmup length to keep it cheap. --warmup-reps 0 opts out.
    let warmup_tokens = args.max_new_tokens.min(8);
    for _ in 0..args.warmup_reps {
        let _ = engine.generate(&args.prompt, warmup_tokens).await?;
    }

    let output = engine.generate(&args.prompt, args.max_new_tokens).await?;
    println!();
    println!("{}", output.text);
    println!(
        "t/s: {:.2} prompt, {:.2} decode phase, {:.2} end-to-end (prompt_tokens={}, generated_tokens={}, prompt_s={:.3}, decode_s={:.3}, total_s={:.3})",
        output.prompt_tps(),
        output.decode_phase_tps(),
        output.total_tps(),
        output.prompt_tokens,
        output.generated_tokens,
        output.prompt_elapsed.as_secs_f64(),
        output.decode_elapsed.as_secs_f64(),
        output.total_elapsed.as_secs_f64(),
    );
    if let Some(report) = output.profile_report {
        println!();
        println!("{report}");
    }
    Ok(())
}

/// The prompt for the log line: whole up to 400 characters, else its ends.
fn short_prompt(p: &str) -> String {
    let n = p.chars().count();
    if n <= 400 {
        return p.to_string();
    }
    let head: String = p.chars().take(200).collect();
    let tail: String = p.chars().skip(n - 200).collect();
    format!("{head} [... {} chars ...] {tail}", n - 400)
}
