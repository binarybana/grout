//! Qwen4 vision tower gate (agent V, PLAN_NEXT §F.1): grout's encoder
//! against the fp32 transformers dump of `scripts/qwen4_vision_reference.py`
//! (`vision.safetensors`): preprocessing (pixel values), the patch
//! embedding, every block's output and the merger features, as rel-L2
//! (`‖a − b‖ / ‖b‖`) and max |diff|.
//!
//! ```text
//! gpu-run -m "qwen4 vision check" -M 4 -- timeout 900 target/release/examples/qwen4_vision_check \
//!     --ref ../hf_models/qwen4_ref/vision_medium_emu --image ~/.cache/grout-q4/vision/imgs/medium.png
//! ```
//!
//! The encoder runs on the reference's own pixel values (so the block
//! numbers measure the encoder alone); `--image` additionally compares
//! grout's preprocessing of the file with them.

use anyhow::{Context, Result, ensure};
use clap::Parser;
use cutile::core::f16;
use cutile::cuda_core::Context as CuContext;
use grout::qwen4::vision::{self, ImageGrid, PATCH, PATCH_LEN, PreparedImage};
use grout::qwen4::vision_encoder::{OUT_HIDDEN, VisionEncoder};
use safetensors::SafeTensors;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "../hf_models/qwen4_35b_a3b_nvfp4")]
    model: PathBuf,
    /// Reference directory (holds `vision.safetensors`).
    #[arg(long = "ref")]
    reference: PathBuf,
    /// Image files, in the reference's order (`img0`, `img1`, ...).
    #[arg(long)]
    image: Vec<PathBuf>,
    #[arg(long, default_value_t = 1024)]
    max_tokens: usize,
    /// Print every block (else every 4th and the last).
    #[arg(long)]
    all: bool,
}

fn f32s(st: &SafeTensors, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
    let v = st.tensor(name).with_context(|| format!("reference has no `{name}`"))?;
    let d = v.data();
    let out = match v.dtype() {
        safetensors::Dtype::F32 => d.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
        safetensors::Dtype::I64 => d.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap()) as f32).collect(),
        o => anyhow::bail!("`{name}`: dtype {o:?}"),
    };
    Ok((out, v.shape().to_vec()))
}

fn rel(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut num, mut den, mut mx) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let d = x as f64 - y as f64;
        num += d * d;
        den += (y as f64) * (y as f64);
        mx = mx.max(d.abs());
    }
    ((num / den.max(1e-30)).sqrt(), mx)
}

fn main() -> Result<()> {
    let a = Args::parse();
    let bytes = std::fs::read(a.reference.join("vision.safetensors"))?;
    let st = SafeTensors::deserialize(&bytes)?;
    let stream = CuContext::new(0).map_err(|e| anyhow::anyhow!("{e:?}"))?.new_stream().map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let t0 = Instant::now();
    let enc = VisionEncoder::load(&a.model, &stream, a.max_tokens)?;
    eprintln!("vision tower loaded in {:.1}s ({:.2} GiB)", t0.elapsed().as_secs_f64(), VisionEncoder::bytes(a.max_tokens) as f64 / (1u64 << 30) as f64);
    let mut i = 0;
    while st.tensor(&format!("img{i}.grid_thw")).is_ok() {
        let (g, _) = f32s(&st, &format!("img{i}.grid_thw"))?;
        let grid = ImageGrid { gh: g[1] as usize, gw: g[2] as usize, hash: 0 };
        let (pix, shape) = f32s(&st, &format!("img{i}.pixel_values"))?;
        ensure!(shape == [grid.patches(), 2 * PATCH_LEN], "pixel_values shape {shape:?}");
        // [C, T, 16, 16] per patch, frames identical: take T = 0.
        let mut patches = vec![f16::ZERO; grid.patches() * PATCH_LEN];
        for p in 0..grid.patches() {
            for c in 0..3 {
                for j in 0..PATCH * PATCH {
                    patches[p * PATCH_LEN + c * PATCH * PATCH + j] = f16::from_f32(pix[p * 2 * PATCH_LEN + c * 2 * PATCH * PATCH + j]);
                }
            }
        }
        if let Some(path) = a.image.get(i) {
            let mine = vision::prepare_image(&std::fs::read(path)?, vision::MAX_PIXELS)?;
            ensure!(mine.grid.gh == grid.gh && mine.grid.gw == grid.gw, "grid {:?} vs reference {grid:?}", mine.grid);
            let x: Vec<f32> = mine.patches.iter().map(|v| v.to_f32()).collect();
            let y: Vec<f32> = patches.iter().map(|v| v.to_f32()).collect();
            let (r, m) = rel(&x, &y);
            let diff = x.iter().zip(&y).filter(|(p, q)| p != q).count();
            println!("img{i} preprocessing: rel-L2 {r:.3e}, max |diff| {m:.3e}, {diff} of {} values differ", x.len());
        }
        let img = PreparedImage { grid, patches };
        let t = Instant::now();
        let d = enc.encode_dump(&img)?;
        let dt = t.elapsed();
        let t = Instant::now();
        let again = enc.encode(&img)?;
        println!(
            "img{i}: grid {}x{} ({} patches, {} tokens), encode {:.1} ms (dump run {:.0} ms)",
            grid.gh,
            grid.gw,
            grid.patches(),
            grid.tokens(),
            t.elapsed().as_secs_f64() * 1e3,
            dt.as_secs_f64() * 1e3
        );
        ensure!(again == d.merger, "encode is not deterministic");
        let (e, _) = f32s(&st, &format!("img{i}.embed"))?;
        let (r, m) = rel(&d.embed, &e);
        println!("  embed     rel-L2 {r:.3e}  max {m:.3e}");
        for (b, out) in d.blocks.iter().enumerate() {
            let (rb, _) = f32s(&st, &format!("img{i}.block{b}"))?;
            let (r, m) = rel(out, &rb);
            if a.all || b % 4 == 0 || b + 1 == d.blocks.len() {
                println!("  block {b:2}  rel-L2 {r:.3e}  max {m:.3e}");
            }
        }
        let (rm, shape) = f32s(&st, &format!("img{i}.merger"))?;
        ensure!(shape == [grid.tokens(), OUT_HIDDEN]);
        let (r, m) = rel(&d.merger, &rm);
        let cos = {
            let (mut num, mut na, mut nb) = (0f64, 0f64, 0f64);
            for (&x, &y) in d.merger.iter().zip(&rm) {
                num += x as f64 * y as f64;
                na += x as f64 * x as f64;
                nb += y as f64 * y as f64;
            }
            num / (na.sqrt() * nb.sqrt())
        };
        println!("  merger    rel-L2 {r:.3e}  max {m:.3e}  cosine {cos:.6}");
        i += 1;
    }
    ensure!(i > 0, "no images in the reference");
    Ok(())
}
