//! `grout-server`: OpenAI-compatible chat-completions server for
//! Inkling-2-Mini (streaming, tool calls, reasoning, prefix caching).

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
use tokenizers::Tokenizer;

#[derive(Parser, Debug)]
#[command(author, version, about = "OpenAI-compatible server for Inkling-2-Mini on cutile-rs")]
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
    #[arg(long, default_value = "inkling-2-mini")]
    model_name: String,

    /// Context length. Global-attention layers keep every position (16.5
    /// KiB per token with the int8 KV cache, 32 KiB with f16); sliding-window
    /// layers keep fixed rings (~0.8 GiB), so 131072 needs about 2.8 GiB of
    /// KV in int8 (4.8 GiB in f16). Past ~600K the 32 GB card runs out.
    #[arg(long, default_value_t = 65536)]
    max_seq_len: usize,

    /// Global-attention KV cache format: int8 (codes plus an f16 scale per
    /// 64 values; about the accuracy of f16 on top of the Q8_0 weights) or
    /// f16. Default: `GROUT_INKLING_KV` if set, else int8. Sliding-window
    /// rings are always f16.
    #[arg(long)]
    kv_dtype: Option<KvDtype>,

    /// Prefill chunk size (tokens per forward pass; also sizes the activation
    /// buffers, about 2 GB at 4096).
    #[arg(long, default_value_t = 4096)]
    prefill_chunk: usize,

    /// Require the DSpark draft head (`mtp.safetensors`): fail to start
    /// without it. By default it is loaded when the file exists and fits in
    /// device memory next to the KV caches (the draft's context K/V is 4.5
    /// KiB per token, so very long `--max-seq-len` turns it off with a log
    /// line: past ~250K on a 32 GB card with ~4 GB of desktop use, ~320K
    /// with `--prefill-chunk 2048`; `GROUT_INKLING_MTP_RESERVE_MIB` sets the
    /// device memory it keeps spare, default 768). Speculation applies to greedy and plain temperature requests
    /// (no top-k / top-p / min-p), sampled ones by exact rejection sampling,
    /// and falls back to plain decoding where rounds don't pay.
    #[arg(long, overrides_with = "no_mtp")]
    mtp: bool,

    /// Don't load the draft head: plain decoding only.
    #[arg(long, overrides_with = "mtp")]
    no_mtp: bool,

    /// Reproducible output: the speculative draft policy prices rounds from
    /// a fixed cost table instead of measured round times, so a request's
    /// output depends only on its prompt, sampling settings and seed (plus
    /// --max-seq-len, --prefill-chunk, and the prefix it resumes from, see
    /// --no-prefix-cache). Requests without a seed use seed 0. Also
    /// `GROUT_INKLING_DETERMINISTIC=1`.
    #[arg(long, default_value_t = false)]
    deterministic: bool,

    /// Default sampling temperature when a request sets none (0 is greedy).
    /// The checkpoint's generation_config.json uses 1.0.
    #[arg(long, default_value_t = 1.0)]
    temperature: f32,

    /// Default top-p when a request sets none.
    #[arg(long, default_value_t = 1.0)]
    top_p: f32,

    /// Default top-k when a request sets none (0 disables).
    #[arg(long, default_value_t = 0)]
    top_k: usize,

    /// Default min-p when a request sets none (0 disables).
    #[arg(long, default_value_t = 0.0)]
    min_p: f32,

    /// Default thinking effort when a request sets none (none, minimal, low,
    /// medium, high, xhigh, max, or a number in [0, 0.99]). Unset leaves the
    /// template's default (0.9).
    #[arg(long)]
    reasoning_effort: Option<String>,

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
    /// loaded before the language engine so its memory is accounted for.
    #[arg(long, default_value_t = false)]
    image: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    let mut args = Args::parse();
    args.model = grout::hf_cache::resolve_model_arg(&args.model)?;
    let template = ChatTemplate::from_model_dir(&args.model)?;
    let tok_path = args.model.join("tokenizer.json");
    let tokenizer = Arc::new(
        Tokenizer::from_file(&tok_path).map_err(|e| anyhow!("failed to load {}: {e}", tok_path.display()))?,
    );
    let special = SpecialTokens::from_tokenizer(&tokenizer)?;
    let default_effort = args.reasoning_effort.as_deref().map(|e| match e.trim().parse::<f64>() {
        Ok(x) => serde_json::json!(x),
        Err(_) => serde_json::json!(e.trim()),
    });
    let default_sampling = SamplingParams {
        temperature: args.temperature,
        top_k: args.top_k,
        top_p: args.top_p,
        min_p: args.min_p,
        seed: None,
    };

    let jobs = worker::spawn(
        WorkerConfig {
            model_dir: args.model.clone(),
            max_seq: args.max_seq_len,
            prefill_chunk: args.prefill_chunk,
            kv_dtype: KvDtype::resolve(args.kv_dtype)?,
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
        model_id: args.model_name.clone(),
        max_seq: args.max_seq_len,
        default_effort,
        default_sampling,
        verbose: args.verbose,
        image_on: args.image,
    });
    let addr = format!("{}:{}", args.host, args.port);
    let listener = tokio::net::TcpListener::bind(&addr).await.with_context(|| format!("failed to bind {addr}"))?;
    eprintln!("grout-server: serving {} on http://{addr}/v1", args.model_name);
    axum::serve(listener, router(state))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
