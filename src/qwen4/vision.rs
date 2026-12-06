//! Host-side image preprocessing for the Qwen4 vision tower (Qwen3-VL ViT,
//! RESEARCH §5.9; owner: vision agent V) and the M-RoPE positions of image
//! tokens.
//!
//! Mirrors transformers' `Qwen2VLImageProcessor` with the checkpoint's
//! `preprocessor_config.json` (patch 16, merge 2, temporal patch 2, mean /
//! std 0.5, `shortest_edge` 65536 / `longest_edge` 16777216 pixels):
//! - alpha is composited onto white (`convert_to_rgb`);
//! - `smart_resize` to multiples of 32 within [min, max] pixels (Python
//!   `round`, half to even), resampled with a Catmull-Rom (a = -0.5) filter,
//!   antialiased on downscale; transformers uses torchvision's antialiased
//!   bicubic, so only resized images differ (not bit-exact; images whose
//!   sides are already multiples of 32 and within the pixel range are
//!   exact);
//! - `(v - 127.5) / 127.5` per channel (the fused rescale + normalize);
//! - patches of 16 x 16 in 2 x 2-merge-block order (`patchify`): for each
//!   merged token (raster over the `gh/2 x gw/2` grid), its 4 patches
//!   (0,0), (0,1), (1,0), (1,1). A patch is `[3, 16, 16]` (channel-major):
//!   the processor's `[3, 2, 16, 16]` with the frame duplicated over the
//!   temporal patch, which the encoder folds into the weights.
//!
//! A `gh x gw` patch grid gives `gh/2 * gw/2` LM tokens (`<|image_pad|>`).

use anyhow::{Context, Result, bail, ensure};
use cutile::core::f16;

pub const PATCH: usize = 16;
pub const MERGE: usize = 2;
/// Resize granularity (`patch * merge`).
pub const FACTOR: usize = PATCH * MERGE;
pub const CHANNELS: usize = 3;
/// One patch's values after folding the temporal patch (`[3, 16, 16]`).
pub const PATCH_LEN: usize = CHANNELS * PATCH * PATCH;
/// Learned position grid side (`num_position_embeddings` = 48²).
pub const POS_SIDE: usize = 48;
/// Vision hidden size.
pub const VHIDDEN: usize = 1152;
/// Vision attention head dim (16 heads).
pub const VHEAD_DIM: usize = 72;
/// Rotary frequencies per axis (`head_dim / 4`).
pub const VROPE_FREQS: usize = VHEAD_DIM / 4;
/// Lanes of a rope table row: 2 x 18 frequencies padded to 64.
pub const VROPE_LANES: usize = 64;
/// Vision rope theta (`Qwen4MoeVisionConfig` default `rope_parameters`:
/// axial, theta 10000; not in config.json, RESEARCH §12.9, confirmed by the
/// reference run).
pub const VROPE_THETA: f32 = 10000.0;
/// `preprocessor_config.json` `size.shortest_edge` / `longest_edge`.
pub const MIN_PIXELS: usize = 65_536;
pub const MAX_PIXELS: usize = 16_777_216;
/// Token ids around and inside an image (`config.json`).
pub const VISION_START: u32 = 248_053;
pub const VISION_END: u32 = 248_054;
pub const IMAGE_PAD: u32 = 248_056;

/// An image's patch grid and identity, known from its header alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageGrid {
    /// Patch rows / columns (multiples of 2).
    pub gh: usize,
    pub gw: usize,
    /// Hash of the encoded bytes and the grid.
    pub hash: u64,
}

impl ImageGrid {
    /// LM token rows / columns (after the 2 x 2 merge).
    pub fn rows(&self) -> usize {
        self.gh / MERGE
    }
    pub fn cols(&self) -> usize {
        self.gw / MERGE
    }
    /// `<|image_pad|>` tokens.
    pub fn tokens(&self) -> usize {
        self.rows() * self.cols()
    }
    pub fn patches(&self) -> usize {
        self.gh * self.gw
    }
}

/// A preprocessed image: `[patches, PATCH_LEN]` f16 values in merge-block
/// order.
#[derive(Clone)]
pub struct PreparedImage {
    pub grid: ImageGrid,
    pub patches: Vec<f16>,
}

/// The largest pixel count for an image of at most `max_tokens` LM tokens.
pub fn max_pixels_for(max_tokens: usize) -> usize {
    (max_tokens * FACTOR * FACTOR).min(MAX_PIXELS)
}

/// Python 3 `round` (half to even) of a non-negative float.
fn py_round(x: f64) -> f64 {
    let f = x.floor();
    let d = x - f;
    if d > 0.5 || (d == 0.5 && f % 2.0 != 0.0) { f + 1.0 } else { f }
}

/// transformers `qwen2_vl.smart_resize` (h, w) → (h', w'), both multiples
/// of `factor`, `min_px <= h' w' <= max_px` (approximately), aspect kept.
pub fn smart_resize(h: usize, w: usize, factor: usize, min_px: usize, max_px: usize) -> Result<(usize, usize)> {
    ensure!(h > 0 && w > 0, "image has zero size ({w}x{h})");
    let (hf, wf, f) = (h as f64, w as f64, factor as f64);
    ensure!(hf.max(wf) / hf.min(wf) <= 200.0, "absolute aspect ratio must be at most 200, got {w}x{h}");
    let mut hb = py_round(hf / f) * f;
    let mut wb = py_round(wf / f) * f;
    if hb * wb > max_px as f64 {
        let beta = (hf * wf / max_px as f64).sqrt();
        hb = f.max((hf / beta / f).floor() * f);
        wb = f.max((wf / beta / f).floor() * f);
    } else if hb * wb < min_px as f64 {
        let beta = (min_px as f64 / (hf * wf)).sqrt();
        hb = (hf * beta / f).ceil() * f;
        wb = (wf * beta / f).ceil() * f;
    }
    Ok((hb as usize, wb as usize))
}

/// FNV-1a over the bytes and the grid (identical images compare equal
/// across processes and requests).
fn hash_image(bytes: &[u8], gh: usize, gw: usize) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes.iter().chain(&(gh as u64).to_le_bytes()).chain(&(gw as u64).to_le_bytes()) {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// The grid [`prepare_image`] would produce for `bytes` (header only).
pub fn probe_image(bytes: &[u8], max_pixels: usize) -> Result<ImageGrid> {
    ensure!(!bytes.is_empty(), "image bytes are empty");
    let (w, h) = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .context("failed to read image header")?
        .into_dimensions()
        .context("failed to read image dimensions")?;
    let (rh, rw) = smart_resize(h as usize, w as usize, FACTOR, MIN_PIXELS.min(max_pixels), max_pixels)?;
    let (gh, gw) = (rh / PATCH, rw / PATCH);
    Ok(ImageGrid { gh, gw, hash: hash_image(bytes, gh, gw) })
}

/// Decode, composite alpha on white, resize, normalize and patchify.
pub fn prepare_image(bytes: &[u8], max_pixels: usize) -> Result<PreparedImage> {
    ensure!(!bytes.is_empty(), "image bytes are empty");
    let img = image::load_from_memory(bytes).context("failed to decode image")?;
    let (w0, h0) = (img.width() as usize, img.height() as usize);
    let rgb: image::RgbImage = if img.color().has_alpha() {
        let rgba = img.to_rgba8();
        let mut out = image::RgbImage::new(rgba.width(), rgba.height());
        for (p, q) in rgba.pixels().zip(out.pixels_mut()) {
            // PIL alpha_composite onto opaque white: round(c·a/255 + 255·(1 − a/255)).
            let a = p[3] as u32;
            for c in 0..3 {
                q[c] = ((p[c] as u32 * a + 255 * (255 - a) + 127) / 255) as u8;
            }
        }
        out
    } else {
        img.to_rgb8()
    };
    let (rh, rw) = smart_resize(h0, w0, FACTOR, MIN_PIXELS.min(max_pixels), max_pixels)?;
    let rgb = if (rh, rw) != (h0, w0) {
        image::imageops::resize(&rgb, rw as u32, rh as u32, image::imageops::FilterType::CatmullRom)
    } else {
        rgb
    };
    let (gh, gw) = (rh / PATCH, rw / PATCH);
    if gh % MERGE != 0 || gw % MERGE != 0 {
        bail!("internal: grid {gh}x{gw} not a multiple of the merge size");
    }
    let mut patches = vec![f16::ZERO; gh * gw * PATCH_LEN];
    let mut p = 0;
    for (row, col) in patch_order(gh, gw) {
        let dst = &mut patches[p * PATCH_LEN..(p + 1) * PATCH_LEN];
        for c in 0..CHANNELS {
            for py in 0..PATCH {
                for px in 0..PATCH {
                    let v = rgb.get_pixel((col * PATCH + px) as u32, (row * PATCH + py) as u32)[c] as f32;
                    dst[(c * PATCH + py) * PATCH + px] = f16::from_f32((v - 127.5) / 127.5);
                }
            }
        }
        p += 1;
    }
    Ok(PreparedImage { grid: ImageGrid { gh, gw, hash: hash_image(bytes, gh, gw) }, patches })
}

/// Patch (row, col) of each sequence position: merge-block order.
pub fn patch_order(gh: usize, gw: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..gh / MERGE).flat_map(move |br| {
        (0..gw / MERGE).flat_map(move |bc| {
            (0..MERGE).flat_map(move |ir| (0..MERGE).map(move |ic| (br * MERGE + ir, bc * MERGE + ic)))
        })
    })
}

/// Bilinear taps (align_corners) of the 48 x 48 position table for patch
/// `(row, col)` of a `gh x gw` grid: `(index, weight)` in the order (h0,w0),
/// (h0,w1), (h1,w0), (h1,w1) (transformers
/// `get_vision_interpolation_indices_and_weights`, f32 arithmetic).
pub fn interp_taps(row: usize, col: usize, gh: usize, gw: usize) -> [(usize, f32); 4] {
    let axis = |i: usize, n: usize| -> [(usize, f32); 2] {
        let side = POS_SIDE as f32;
        let src = (i as f32 * (side - 1.0)) / (n.saturating_sub(1).max(1) as f32);
        let fl = src.floor();
        let mut out = [(0usize, 0f32); 2];
        for (o, slot) in out.iter_mut().enumerate() {
            let raw = fl as i64 + o as i64;
            let tap = raw.clamp(0, POS_SIDE as i64 - 1) as usize;
            let dist = (src - fl - o as f32).abs();
            *slot = (tap, (1.0 - dist).max(0.0));
        }
        out
    };
    let (h, w) = (axis(row, gh), axis(col, gw));
    [
        (h[0].0 * POS_SIDE + w[0].0, h[0].1 * w[0].1),
        (h[0].0 * POS_SIDE + w[1].0, h[0].1 * w[1].1),
        (h[1].0 * POS_SIDE + w[0].0, h[1].1 * w[0].1),
        (h[1].0 * POS_SIDE + w[1].0, h[1].1 * w[1].1),
    ]
}

/// Interpolated position embeddings `[patches, VHIDDEN]` (merge-block
/// order) from the `[2304, VHIDDEN]` f32 table.
pub fn pos_base(table: &[f32], gh: usize, gw: usize) -> Vec<f32> {
    assert_eq!(table.len(), POS_SIDE * POS_SIDE * VHIDDEN);
    let mut out = vec![0f32; gh * gw * VHIDDEN];
    for (p, (row, col)) in patch_order(gh, gw).enumerate() {
        let taps = interp_taps(row, col, gh, gw);
        let dst = &mut out[p * VHIDDEN..(p + 1) * VHIDDEN];
        for (d, o) in dst.iter_mut().enumerate() {
            let mut acc = 0f32;
            for &(i, wt) in &taps {
                acc += table[i * VHIDDEN + d] * wt;
            }
            *o = acc;
        }
    }
    out
}

/// Vision rotary inverse frequencies: `1 / theta^(2j / 36)`, j < 18.
pub fn vrope_inv_freq() -> [f32; VROPE_FREQS] {
    let half = (VHEAD_DIM / 2) as f32;
    std::array::from_fn(|j| 1.0 / VROPE_THETA.powf((2 * j) as f32 / half))
}

/// Per-patch cos / sin `[patches, 64]`: lanes 0..18 the row frequencies,
/// 18..36 the column frequencies (`Qwen4MoeVisionRotaryEmbedding`: angles
/// `[h·f, w·f]`, rotate-half pairs (i, i + 36)), lanes 36.. cos 1 / sin 0.
pub fn rope_tables(gh: usize, gw: usize) -> (Vec<f32>, Vec<f32>) {
    let inv = vrope_inv_freq();
    let n = gh * gw;
    let mut cos = vec![1f32; n * VROPE_LANES];
    let mut sin = vec![0f32; n * VROPE_LANES];
    for (p, (row, col)) in patch_order(gh, gw).enumerate() {
        for j in 0..VROPE_FREQS {
            for (k, pos) in [(j, row), (VROPE_FREQS + j, col)] {
                let a = pos as f32 * inv[j];
                cos[p * VROPE_LANES + k] = a.cos();
                sin[p * VROPE_LANES + k] = a.sin();
            }
        }
    }
    (cos, sin)
}

/// M-RoPE (T, H, W) positions of an image's LM tokens starting at rotary
/// position `start` (transformers `get_vision_position_ids` for an image:
/// T = start, H = start + row, W = start + col, raster order); the text
/// after it continues at `start + max(rows, cols)`.
pub fn image_positions(grid: &ImageGrid, start: i64) -> Vec<[i32; 3]> {
    let mut v = Vec::with_capacity(grid.tokens());
    for r in 0..grid.rows() {
        for c in 0..grid.cols() {
            v.push([start as i32, (start + r as i64) as i32, (start + c as i64) as i32]);
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_matches_python() {
        // Already aligned and in range: unchanged.
        assert_eq!(smart_resize(480, 640, 32, MIN_PIXELS, MAX_PIXELS).unwrap(), (480, 640));
        // Small image upscaled to >= 65536 pixels (203 x 117 -> 352 x 224).
        assert_eq!(smart_resize(117, 203, 32, MIN_PIXELS, MAX_PIXELS).unwrap(), (224, 352));
        // Half-to-even: 48/32 = 1.5 -> 2, 80/32 = 2.5 -> 2 (then upscaled by min pixels).
        assert_eq!(py_round(1.5), 2.0);
        assert_eq!(py_round(2.5), 2.0);
        // Over the cap: floor to the factor after scaling.
        let (h, w) = smart_resize(1080, 1920, 32, MIN_PIXELS, max_pixels_for(1024)).unwrap();
        assert!(h % 32 == 0 && w % 32 == 0 && h * w <= 1024 * 1024, "{h}x{w}");
    }

    #[test]
    fn merge_block_order() {
        let o: Vec<_> = patch_order(4, 4).take(8).collect();
        assert_eq!(o, vec![(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3)]);
    }

    #[test]
    fn interp_weights_sum_to_one() {
        for (gh, gw) in [(2, 2), (30, 40), (64, 96), (14, 6)] {
            for (r, c) in patch_order(gh, gw) {
                let s: f32 = interp_taps(r, c, gh, gw).iter().map(|t| t.1).sum();
                assert!((s - 1.0).abs() < 1e-5, "{gh}x{gw} ({r},{c}): {s}");
            }
        }
        // Corners map to the table corners exactly.
        assert_eq!(interp_taps(0, 0, 30, 40)[0], (0, 1.0));
        assert_eq!(interp_taps(29, 39, 30, 40)[0], (POS_SIDE * POS_SIDE - 1, 1.0));
    }

    #[test]
    fn image_position_ids() {
        let g = ImageGrid { gh: 4, gw: 6, hash: 0 };
        let p = image_positions(&g, 10);
        assert_eq!(p.len(), 6);
        assert_eq!(p[0], [10, 10, 10]);
        assert_eq!(p[4], [10, 11, 11]);
    }
}
