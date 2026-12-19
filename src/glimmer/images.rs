//! Images of the server's prompts: decoding and checks before a job changes anything, the vision tower behind
//! [`ImageRows`]. Owner: BACKEND.

use super::backend::ImageRows;
use super::memplan::VisionBytes;
use super::vision::{self, ImageGrid, MAX_IMAGE_TOKENS, PreparedImage};
use super::vision_encoder::{OUT_HIDDEN, VisionEncoder};
use crate::qwen4::{memlog, nbytes};
use crate::server::glimmer_worker::{BadInput, PromptImage};
use anyhow::{Context as _, Result, anyhow, ensure};
use cutile::cuda_core::Stream;
use cutile::tensor::Tensor;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// Prompt tokens of an image, from its header alone.
pub fn tokens(bytes: &[u8]) -> Result<usize> {
    Ok(vision::probe_image(bytes, MAX_IMAGE_TOKENS)?.tokens())
}

/// What the encoder takes at most. `chunk`: the largest prefill chunk; the rows of one prefill call are those of the
/// images in a chunk, and an image that crosses its end comes along whole.
pub fn bytes(chunk: usize) -> VisionBytes {
    // Padding is to 64 patches, so the largest token count has the largest scratch, whatever the shape.
    let side = 2 * (MAX_IMAGE_TOKENS as f64).sqrt() as usize;
    let peak = VisionEncoder::peak_bytes(&ImageGrid { gh: side, gw: side, hash: 0 });
    VisionBytes { resident: VisionEncoder::WEIGHT_BYTES, peak: peak + nbytes::<f32>((chunk + MAX_IMAGE_TOKENS) * OUT_HIDDEN) }
}

/// The vision tower, loaded with the first image and kept.
pub struct Tower {
    dir: PathBuf,
    enc: Option<VisionEncoder>,
    /// Images of the running job that are decoded and not encoded yet.
    ready: Vec<(Arc<Vec<u8>>, PreparedImage)>,
}

/// Host memory for decoded images that wait for their turn, about 13 of the largest. What does not fit is decoded again.
const READY_BYTES: usize = 256 << 20;

/// Pixels of the new images of one request before they are resized: about 70 of 4K, or 6 s of decoding, which other
/// requests wait for. A picture of a few kilobytes can have 100 million.
pub const MAX_PIXELS: u64 = 600_000_000;

fn bad(i: usize, e: anyhow::Error) -> anyhow::Error {
    anyhow::Error::msg(BadInput(format!("image {} could not be decoded: {}", i + 1, e.root_cause())))
}

fn decode(bytes: &[u8]) -> Result<PreparedImage> {
    vision::prepare_image(bytes, MAX_IMAGE_TOKENS)
}

impl Tower {
    pub fn new(dir: PathBuf) -> Self {
        Self { dir, enc: None, ready: Vec::new() }
    }
}

impl ImageRows for Tower {
    fn prepare(&mut self, images: &[PromptImage], cancelled: &dyn Fn() -> bool) -> Result<()> {
        self.ready.clear();
        let pixels = images.iter().enumerate().map(|(i, img)| vision::input_pixels(&img.bytes).map_err(|e| bad(i, e))).sum::<Result<u64>>()?;
        if pixels > MAX_PIXELS {
            let (n, mp, max) = (images.len(), pixels / 1_000_000, MAX_PIXELS / 1_000_000);
            return Err(anyhow::Error::msg(BadInput(format!("{n} new images of {mp} megapixels; a request may add {max} together, send smaller ones"))));
        }
        let mut held = 0;
        // One at a time: a small file can be a picture of hundreds of megabytes before it is resized.
        for (i, img) in images.iter().enumerate() {
            if cancelled() {
                return Ok(());
            }
            let p = decode(&img.bytes).map_err(|e| bad(i, e))?;
            ensure!(p.grid.tokens() == img.tokens, "image of {} tokens has room for {}", p.grid.tokens(), img.tokens);
            held += std::mem::size_of_val(&p.patches[..]);
            if held <= READY_BYTES {
                self.ready.push((img.bytes.clone(), p));
            }
        }
        Ok(())
    }

    fn encode(&mut self, stream: &Arc<Stream>, images: &[PromptImage]) -> Result<Tensor<f32>> {
        let t0 = Instant::now();
        let mut load = String::new();
        if self.enc.is_none() {
            self.enc = Some(VisionEncoder::load(&self.dir, stream).context("vision tower")?);
            load = format!(" (tower loaded in {:.2} s)", t0.elapsed().as_secs_f64());
            memlog::mark("vision tower");
        }
        let enc = self.enc.as_ref().context("vision tower")?;
        let mut batch = Vec::with_capacity(images.len());
        for img in images {
            batch.push(match self.ready.iter().position(|(b, _)| Arc::ptr_eq(b, &img.bytes)) {
                Some(i) => self.ready.swap_remove(i).1,
                None => decode(&img.bytes)?,
            });
        }
        let rows = enc.encode_all(&batch)?;
        stream.synchronize().map_err(|e| anyhow!("stream sync: {e:?}"))?;
        let n: usize = images.iter().map(|i| i.tokens).sum();
        eprintln!("grout-server: encoded {} image(s), {n} tokens, in {:.2} s{load}", images.len(), t0.elapsed().as_secs_f64());
        Ok(rows)
    }

    fn release(&mut self) {
        self.ready.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// More pictures than fit the host budget: all are checked, the rest is decoded when its turn comes.
    #[test]
    fn decoded_images_are_bounded() {
        let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/glimmer/vision/max.png");
        let bytes = std::fs::read(file).unwrap();
        let n = tokens(&bytes).unwrap();
        let mut t = Tower::new("nowhere".into());
        let images: Vec<_> = (0..16).map(|i| PromptImage { start: i * n, tokens: n, bytes: Arc::new(bytes.clone()) }).collect();
        t.prepare(&images, &|| false).unwrap();
        let held: usize = t.ready.iter().map(|r| std::mem::size_of_val(&r.1.patches[..])).sum();
        assert!(t.ready.len() < 16 && held <= READY_BYTES && held > READY_BYTES / 2, "{} images, {held} bytes", t.ready.len());
        t.release();
        assert!(t.ready.is_empty());
        // Cancelled during the third.
        let n = std::cell::Cell::new(0);
        t.prepare(&images, &|| n.replace(n.get() + 1) >= 3).unwrap();
        assert_eq!(t.ready.len(), 3);
    }

    /// Small files of huge pictures: refused by their headers.
    #[test]
    fn pixels_of_a_request_are_bounded() {
        let mut png = Vec::new();
        image::DynamicImage::new_luma8(8000, 8000).write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
        let n = tokens(&png).unwrap();
        let images: Vec<_> = (0..10).map(|i| PromptImage { start: i * n, tokens: n, bytes: Arc::new(png.clone()) }).collect();
        let t0 = Instant::now();
        let e = Tower::new("nowhere".into()).prepare(&images, &|| false).unwrap_err();
        assert!(e.downcast_ref::<BadInput>().is_some_and(|b| b.0.contains("640 megapixels")), "{e}");
        assert!(t0.elapsed().as_millis() < 200, "{:?}", t0.elapsed());
        let t0 = Instant::now();
        Tower::new("nowhere".into()).prepare(&images[..9], &|| false).unwrap();
        println!("576 megapixels in {:?}", t0.elapsed());
    }

    /// No grid the server accepts needs more than the plan has.
    #[test]
    fn planned_for_the_largest_image() {
        let plan = bytes(1024);
        for (h, w) in [(1, 4096), (64, 64), (4096, 1), (100, 40), (3, 1365)] {
            let g = ImageGrid { gh: 2 * h, gw: 2 * w, hash: 0 };
            assert!(VisionEncoder::peak_bytes(&g) + nbytes::<f32>((1024 + 4096) * OUT_HIDDEN) <= plan.peak, "{h}x{w}");
        }
    }

    #[test]
    fn bad_images_are_the_clients_error() {
        let mut t = Tower::new("nowhere".into());
        let img = PromptImage { start: 0, tokens: 4, bytes: Arc::new(b"not an image".to_vec()) };
        assert!(t.prepare(&[img], &|| false).unwrap_err().downcast_ref::<BadInput>().is_some());
    }
}
