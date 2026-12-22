//! `grout-server`: OpenAI-compatible chat-completions server for
//! Inkling-2-Mini, Qwen4-35B-A3B and Muse-Glimmer-1.5-30B (streaming, tool calls, reasoning,
//! prefix caching). The checkpoint's `model_type` picks the path:
//! `qwen4_moe` runs `server::qwen_http`, `muse_glimmer` runs
//! `server::glimmer_http`, anything else Inkling's.

use anyhow::{Context, Result, anyhow};
use clap::Parser;
use grout::inkling::dspark::MtpMode;
use grout::inkling::engine::{KvDtype, SamplingParams};
use grout::server::encoder::PromptEncoder;
use grout::server::http::{AppState, router};
use grout::server::parse::SpecialTokens;
use grout::server::template::ChatTemplate;
use grout::server::worker::{self, WorkerConfig};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

#[derive(Parser, Debug)]
#[command(author, version, about = "OpenAI-compatible server for Inkling-2-Mini, Qwen4 and Muse Glimmer on cutile-rs")]
struct Args {
    /// Checkpoint directory, or the repo id thinkingmachines/Inkling-2-Mini
    /// if it is in the Hugging Face cache (see `grout-download`).
    #[arg(long)]
    model: PathBuf,

    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    #[arg(long, default_value_t = 8080)]
    port: u16,

    /// Model id reported by /v1/models (requests may name any model).
    /// Default: inkling-2-mini, qwen4-35b-a3b or muse-glimmer-1.5-30b, by
    /// checkpoint.
    #[arg(long)]
    model_name: Option<String>,

    /// Context length. Global-attention layers keep every position (16.5
    /// KiB per token with the int8 KV cache, 32 KiB with f16); sliding-window
    /// layers keep fixed rings (~0.8 GiB), so 131072 needs about 2.8 GiB of
    /// KV in int8 (4.8 GiB in f16). Past ~600K the 32 GB card runs out.
    /// Default 65536 (Inkling), 32768 (Qwen4: ~6 KiB per token of nvfp4 KV;
    /// the load fails with a message when it doesn't fit). Qwen4 also takes
    /// `auto`: the largest multiple of 1024 that fits next to the reserve,
    /// up to 1M (`GROUT_QWEN4_AUTO_CAP` lowers the bound). Muse Glimmer:
    /// default 131072 (3.7 KiB per token with nvfp4 KV, 13 with f16), or
    /// `auto`: the longest context that fits with the `--kv-dtype`.
    #[arg(long, value_parser = grout::qwen4::engine::parse_max_seq)]
    max_seq_len: Option<usize>,

    /// Global-attention KV cache format. Inkling: int8 (codes plus an f16
    /// scale per 64 values; about the accuracy of f16 on top of the Q8_0
    /// weights) or f16; default `GROUT_INKLING_KV` if set, else int8;
    /// sliding-window rings are always f16. Qwen4 (QSA layers): f16, int8 or
    /// nvfp4, optionally `:own` (the chunk's own rows also read back
    /// quantized); default `GROUT_QWEN4_KV` if set, else nvfp4. Per token and
    /// QSA layer (K/V + indexer key) f16 2112 B, int8 1120 B, nvfp4 640 B,
    /// nvfp4 + fp8 indexer 608 B (the default), so `--max-seq-len auto`
    /// reaches ~2x (int8) / ~3.5x (nvfp4) the f16 context. Muse Glimmer:
    /// nvfp4 (default, also as auto) or f16. nvfp4 costs +0.006 to +0.009
    /// nats/token on long decodes against f16, which is over the +0.005 its
    /// quality gate allowed; f16 avoids that and takes 3.6x the memory per
    /// token.
    #[arg(long)]
    kv_dtype: Option<String>,

    /// Qwen4 pooled indexer keys: f16 or fp8 (e4m3). Default
    /// `GROUT_QWEN4_INDEXER` if set, else fp8.
    #[arg(long)]
    indexer_dtype: Option<String>,

    /// Prefill chunk size (tokens per forward pass; also sizes the activation
    /// buffers, about 2 GB at 4096). Default 4096 (Inkling), 2048 (Qwen4),
    /// the largest of 8192 .. 1024 that fits (Muse Glimmer).
    #[arg(long)]
    prefill_chunk: Option<usize>,

    /// Require the DSpark draft head (`mtp.safetensors`): fail to start
    /// without it. By default it is loaded when the file exists and fits in
    /// device memory next to the KV caches (the draft's context K/V is 4.5
    /// KiB per token, so very long `--max-seq-len` turns it off with a log
    /// line: past ~250K on a 32 GB card with ~4 GB of desktop use, ~320K
    /// with `--prefill-chunk 2048`; `GROUT_INKLING_MTP_RESERVE_MIB` sets the
    /// device memory it keeps spare, default 768). Speculation applies to greedy and plain temperature requests
    /// (no top-k / top-p / min-p), sampled ones by exact rejection sampling,
    /// and falls back to plain decoding where rounds don't pay. Qwen4: the
    /// MTP draft layer, on by default when it fits next to --max-seq-len
    /// (`auto` then picks the largest context that fits with it). Muse
    /// Glimmer: the DFlash-2 drafter in `<model>_assistant` (or
    /// `--draft-model`), on by default when it is there and fits; any
    /// sampling settings; the text is the same with and without it.
    #[arg(long, overrides_with = "no_mtp")]
    mtp: bool,

    /// Don't load the draft head: plain decoding only.
    #[arg(long, overrides_with = "mtp")]
    no_mtp: bool,

    /// Muse Glimmer: the drafter's checkpoint (a directory or a Hugging Face
    /// id), instead of `<model>_assistant`. Fails if it can't be loaded.
    #[arg(long)]
    draft_model: Option<PathBuf>,

    /// Reproducible output: the speculative draft policy prices rounds from
    /// a fixed cost table instead of measured round times, so a request's
    /// output depends only on its prompt, sampling settings and seed (plus
    /// --max-seq-len, --prefill-chunk, and the prefix it resumes from, see
    /// --no-prefix-cache). Requests without a seed use seed 0. Also
    /// `GROUT_INKLING_DETERMINISTIC=1`.
    #[arg(long, default_value_t = false)]
    deterministic: bool,

    /// Default sampling temperature when a request sets none (0 is greedy).
    /// The checkpoint's generation_config.json uses 1.0. Inkling default
    /// 1.0; Qwen4 defaults per reasoning mode (thinking 1.0, off 0.7; the
    /// flag overrides both).
    #[arg(long)]
    temperature: Option<f32>,

    /// Default top-p when a request sets none. Inkling default 1.0; Qwen4
    /// 0.95 thinking / 0.8 off.
    #[arg(long)]
    top_p: Option<f32>,

    /// Default top-k when a request sets none (0 disables). Inkling
    /// default 0; Qwen4 20.
    #[arg(long)]
    top_k: Option<usize>,

    /// Default min-p when a request sets none (0 disables).
    #[arg(long)]
    min_p: Option<f32>,

    /// Qwen4 only: default presence penalty when a request sets none
    /// (Qwen4 default 0 thinking / 1.5 with reasoning off).
    #[arg(long)]
    presence_penalty: Option<f32>,

    /// Default thinking effort when a request sets none (none, minimal, low,
    /// medium, high, xhigh, max, or a number in [0, 0.99]). Unset leaves the
    /// template's default (Inkling 0.9; Qwen4 high, which takes off, low,
    /// high, xhigh and maps the other names onto them; Muse-Glimmer xhigh,
    /// which takes low, medium, high, xhigh and cannot turn reasoning off:
    /// none and minimal are low).
    #[arg(long)]
    reasoning_effort: Option<String>,

    /// Muse Glimmer only: `w4a4x2` (default: prefill with two-term FP4
    /// activations and MXFP8 attention over NVFP4 KV, 2-3x as fast as W4A16
    /// and within the quality gate), `fast` (W4A16 and f16 attention),
    /// `reference` (W4A16 through the slow reference kernels) or `w4a4` (opt-in: NVFP4 activations in the prefill MLPs,
    /// no faster and measurably worse).
    #[arg(long, default_value = grout::glimmer::engine::ARITH_DEFAULT)]
    arith: String,

    /// Muse Glimmer only: a trellis file (written by `examples/glimmer_trellis --quantize-all
    /// --importance`, then `--pack`; `--splice` mixes bitrates) whose MLPs replace the checkpoint's
    /// NVFP4 ones (`run_glimmer.sh` passes `mlp_l16_r7_hm.trellis` by default). The importance-weighted
    /// files save 1.8 (L16 R7), 3.0 (L16 R6) or 4.2 GiB (L14 R5) of device memory and decode faster;
    /// KL against BF16 0.064, 0.083 and 0.123 against NVFP4's 0.068 (src/glimmer/TRELLIS.md §5e).
    /// Not with `--arith w4a4`.
    #[arg(long, value_name = "FILE")]
    trellis_mlp: Option<PathBuf>,

    /// Re-prefill the whole prompt on every request.
    #[arg(long, default_value_t = false)]
    no_prefix_cache: bool,

    /// Skip warming prefill kernels for every chunk-length regime at
    /// startup (~90 s); the first request of each new regime then pays a
    /// 1-3 s JIT compile instead.
    #[arg(long, default_value_t = false)]
    skip_prefill_warmup: bool,

    /// Log every rendered prompt and raw model output.
    #[arg(long, default_value_t = false)]
    verbose: bool,

    /// Accept image input: the template renders one placeholder per image
    /// part (`image_url`, `input_image`, `image`), the server expands it
    /// into the image's LM tokens and encodes the image on the engine thread.
    /// Only `data:<mime>;base64,` URLs are supported. The vision encoder is
    /// loaded before the language engine so its memory is accounted for
    /// (Muse Glimmer: with the first image, into memory planned for it).
    #[arg(long, default_value_t = false)]
    image: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    let mut args = Args::parse();
    args.model = grout::hf_cache::resolve_model_arg(&args.model)?;
    anyhow::ensure!(args.trellis_mlp.is_none() || model_type(&args.model)? == "muse_glimmer", "--trellis-mlp is for Muse Glimmer only");
    if model_type(&args.model)? == "qwen4_moe" {
        return run_qwen4(args).await;
    }
    if matches!(model_type(&args.model)?.as_str(), "muse_glimmer") {
        return run_glimmer(args).await;
    }
    let template = ChatTemplate::from_model_dir(&args.model)?;
    let tok_path = args.model.join("tokenizer.json");
    let tokenizer = Arc::new(
        grout::tok::load(&tok_path).map_err(|e| anyhow!("failed to load {}: {e}", tok_path.display()))?,
    );
    let special = SpecialTokens::from_tokenizer(&tokenizer)?;
    let default_effort = args.reasoning_effort.as_deref().map(|e| match e.trim().parse::<f64>() {
        Ok(x) => serde_json::json!(x),
        Err(_) => serde_json::json!(e.trim()),
    });
    let default_sampling = SamplingParams {
        temperature: args.temperature.unwrap_or(1.0),
        top_k: args.top_k.unwrap_or(0),
        top_p: args.top_p.unwrap_or(1.0),
        min_p: args.min_p.unwrap_or(0.0),
        seed: None,
    };
    let model_name = args.model_name.clone().unwrap_or_else(|| "inkling-2-mini".into());
    if args.indexer_dtype.is_some() {
        eprintln!("grout-server: --indexer-dtype is a Qwen4 option; ignored for Inkling");
    }
    let max_seq_len = args.max_seq_len.filter(|&n| n != grout::qwen4::engine::MAX_SEQ_AUTO).unwrap_or(65536);
    let prefill_chunk = args.prefill_chunk.unwrap_or(4096);

    let jobs = worker::spawn(
        WorkerConfig {
            model_dir: args.model.clone(),
            max_seq: max_seq_len,
            prefill_chunk,
            kv_dtype: KvDtype::resolve(args.kv_dtype.as_deref().map(str::parse::<KvDtype>).transpose()?)?,
            mtp: MtpMode::from_flags(args.mtp, args.no_mtp),
            prefix_cache: !args.no_prefix_cache,
            deterministic: args.deterministic,
            prefill_warmup: !args.skip_prefill_warmup,
            image: args.image,
        },
        special.clone(),
    )?;

    let state = Arc::new(AppState {
        jobs: Mutex::new(jobs),
        encoder: PromptEncoder::new(tokenizer.clone()),
        tokenizer,
        template,
        special,
        model_id: model_name.clone(),
        max_seq: max_seq_len,
        default_effort,
        default_sampling,
        verbose: args.verbose,
        image_on: args.image,
    });
    let addr = format!("{}:{}", args.host, args.port);
    let listener = tokio::net::TcpListener::bind(&addr).await.with_context(|| format!("failed to bind {addr}"))?;
    eprintln!("grout-server: serving {model_name} on http://{addr}/v1");
    axum::serve(listener, router(state))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}

fn model_type(model_dir: &std::path::Path) -> Result<String> {
    let path = model_dir.join("config.json");
    let text = std::fs::read_to_string(&path).with_context(|| format!("failed to read {}", path.display()))?;
    let v: serde_json::Value = serde_json::from_str(&text).with_context(|| format!("failed to parse {}", path.display()))?;
    Ok(v.get("model_type").and_then(|m| m.as_str()).unwrap_or("").to_string())
}

/// The Qwen4 server (`server::qwen_http`): QSA cache format from `--kv-dtype` / `--indexer-dtype`; images with `--image` (`GROUT_IMAGE_MAX_TOKENS`, default 1024).
async fn run_qwen4(args: Args) -> Result<()> {
    use grout::qwen4::engine::{MAX_SEQ, T_MAX};
    use grout::server::qwen_http::{QwenServeConfig, SamplingOverrides, serve};
    if args.deterministic {
        eprintln!("grout-server: --deterministic: set GROUT_QWEN4_DETERMINISTIC=1 for Qwen4");
    }
    // Qwen4 MTP speculative decoding: on when it fits (checkpoint S).
    let mtp = grout::qwen4::engine::LoadOpts::mtp_from_flags(args.mtp, args.no_mtp)?;
    let qsa_fmt = grout::qwen4::qsa::QsaFormat::resolve(args.kv_dtype.as_deref(), args.indexer_dtype.as_deref())?;
    serve(QwenServeConfig {
        addr: format!("{}:{}", args.host, args.port),
        model_name: args.model_name.clone().unwrap_or_else(|| "qwen4-35b-a3b".into()),
        max_seq: args.max_seq_len.unwrap_or(MAX_SEQ),
        prefill_chunk: args.prefill_chunk.unwrap_or(T_MAX),
        qsa_fmt,
        prefix_cache: !args.no_prefix_cache,
        prefill_warmup: !args.skip_prefill_warmup,
        verbose: args.verbose,
        default_effort: args.reasoning_effort.clone(),
        overrides: SamplingOverrides {
            temperature: args.temperature,
            top_p: args.top_p,
            top_k: args.top_k,
            min_p: args.min_p,
            presence_penalty: args.presence_penalty,
        },
        mtp,
        vision_tokens: if args.image { grout::server::image::max_image_tokens() } else { 0 },
        model_dir: args.model,
    })
    .await
}

/// The Muse-Glimmer-1.5 server (`server::glimmer_http` over
/// `glimmer::backend`).
async fn run_glimmer(args: Args) -> Result<()> {
    use grout::glimmer::backend::{Backend, BackendOptions, DEFAULT_CONTEXT, draft_choice};
    use grout::glimmer::engine::{CHUNKS, Policy, W4A4_HELP};
    use grout::glimmer::images;
    use grout::server::glimmer_http::{GlimmerServeConfig, SamplingOverrides, serve};
    if args.presence_penalty.is_some() {
        eprintln!("grout-server: --presence-penalty has no effect for Muse-Glimmer");
    }
    let policy = Policy::parse(&args.arith)?;
    if policy.mlp_prefill.one_term() {
        eprintln!("grout-server: warning: {W4A4_HELP}");
    }
    let draft_model = args.draft_model.as_deref().map(grout::hf_cache::resolve_model_arg).transpose()?;
    let opts = BackendOptions {
        max_seq: match args.max_seq_len {
            None => Some(DEFAULT_CONTEXT),
            Some(grout::qwen4::engine::MAX_SEQ_AUTO) => None,
            n => n,
        },
        chunk: args.prefill_chunk,
        kv: grout::glimmer::memplan::kv_choice(args.kv_dtype.as_deref(), &policy)?,
        policy,
        trellis_mlp: args.trellis_mlp,
        snapshots: if args.no_prefix_cache { 0 } else { grout::server::glimmer_worker::snapshot_budget_from_env()? },
        session_mib: if args.no_prefix_cache { Some(0) } else { grout::glimmer::memplan::env_mib("GROUT_GLIMMER_SESSION_MIB")? },
        session_disk_mib: if args.no_prefix_cache { 0 } else { grout::glimmer::memplan::env_mib("GROUT_GLIMMER_SESSION_DISK_MIB")?.unwrap_or(0) },
        session_dir: None,
        deterministic: args.deterministic,
        warmup: !args.skip_prefill_warmup,
        drafter: draft_choice(&args.model, args.mtp.then_some(true).or(args.no_mtp.then_some(false)), draft_model, policy)?,
        images: args.image.then(|| (Box::new(images::Tower::new(args.model.clone())) as _, images::bytes(args.prefill_chunk.unwrap_or(CHUNKS[0])))),
    };
    let cfg = GlimmerServeConfig {
        model_dir: args.model.clone(),
        addr: format!("{}:{}", args.host, args.port),
        model_name: args.model_name.clone().unwrap_or_else(|| "muse-glimmer-1.5-30b".into()),
        prefix_cache: !args.no_prefix_cache,
        verbose: args.verbose,
        default_effort: args.reasoning_effort.clone(),
        overrides: SamplingOverrides { temperature: args.temperature, top_p: args.top_p, top_k: args.top_k, min_p: args.min_p },
        image_probe: args.image.then(|| std::sync::Arc::new(images::tokens) as _),
    };
    let dir = args.model;
    serve(cfg, move || Ok(Box::new(Backend::load(&dir, opts)?) as _)).await
}
