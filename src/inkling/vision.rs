//! Host-side image preprocessing for the Inkling-2 vision encoder.
//!
//! Pure CPU work (decode, checkerboard composite, optional downscale,
//! pad + normalize, patch extraction) plus the two host tables the encoder
//! needs (`pos_base`, `rope_tables`). Layout:
//!
//! - An image produces `rows = ceil(H/40)` x `cols = ceil(W/40)` language
//!   model tokens (`N = rows*cols`), in raster order.
//! - Each LM token is a 40x40 tile split into 4 patches of 20x20 px. Patch
//!   order is block-major: for each token in raster order, its 4 patches in
//!   order `(0,0), (0,1), (1,0), (1,1)` (in-row, in-col). Each patch is
//!   20*20*3 = 1200 values, flattened `(py, px, channel)`, channel fastest.
//! - Sequence layout: row 0 is the class token, rows `1..=P` are the patches
//!   in the order above. Total rows `S = 4N + 1`.
//! - `patches` holds the preprocessed f16 values: normalized to `2v/255 - 1`
//!   on the 0..255 scale, with the pad value `-1` on that scale becoming
//!   `2*(-1)/255 - 1 == -1.00784` (spec: src/inkling/TODO.md, History "Image input").

use anyhow::{Context, Result, bail, ensure};
use cutile::core::f16;

/// 40 px per LM token; 20 px per patch; 2x2 patches per token.
pub const TILE: usize = 40;
pub const PATCH: usize = 20;
pub const PATCHES_PER_TOKEN: usize = 4;
pub const CHANNELS: usize = 3;
pub const PATCH_LEN: usize = PATCH * PATCH * CHANNELS; // 1200
pub const GRID: usize = 32; // learned position grid side
pub const D: usize = 1024; // vision hidden size

/// Everything the encoder needs for one image.
pub struct PreparedImage {
    pub rows: usize,
    pub cols: usize,
    /// `[4*N, 1200]` in f16 (patch order above).
    pub patches: Vec<f16>,
    /// Hash of the original bytes + (rows, cols).
    pub hash: u64,
}

impl PreparedImage {
    pub fn num_tokens(&self) -> usize {
        self.rows * self.cols
    }
    pub fn num_patches(&self) -> usize {
        self.num_tokens() * PATCHES_PER_TOKEN
    }
    pub fn seq_len(&self) -> usize {
        self.num_patches() + 1
    }
}

/// A cheap deterministic 64-bit hash (FNV-1a) over the original bytes plus
/// the final grid, so identical images compare equal across processes.
fn hash_image(bytes: &[u8], rows: usize, cols: usize) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    for x in [rows as u64, cols as u64] {
        h ^= x;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// An image's LM-token grid and hash, known from its header alone: what the
/// prompt layout and the prefix cache need, without decoding the pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageGrid {
    pub rows: usize,
    pub cols: usize,
    pub hash: u64,
}

impl ImageGrid {
    pub fn num_tokens(&self) -> usize {
        self.rows * self.cols
    }
}

/// Reads the image header and returns the grid [`prepare_image`] would
/// produce for the same `bytes` and `max_tokens`.
pub fn probe_image(bytes: &[u8], max_tokens: usize) -> Result<ImageGrid> {
    if bytes.is_empty() {
        bail!("image bytes are empty");
    }
    let (w0, h0) = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .context("failed to read image header")?
        .into_dimensions()
        .context("failed to read image dimensions")?;
    ensure!(w0 > 0 && h0 > 0, "image has zero size ({w0}x{h0})");
    let (w, h) = target_size(w0 as usize, h0 as usize, max_tokens);
    let (rows, cols) = (h.div_ceil(TILE), w.div_ceil(TILE));
    Ok(ImageGrid { rows, cols, hash: hash_image(bytes, rows, cols) })
}

/// Decode `bytes`, composite alpha onto the 8-px checkerboard, downscale if
/// over the token cap, pad + normalize and extract the patches.
pub fn prepare_image(bytes: &[u8], max_tokens: usize) -> Result<PreparedImage> {
    if bytes.is_empty() {
        bail!("image bytes are empty");
    }
    let img = image::load_from_memory(bytes).context("failed to decode image")?;

    // Composite onto the 8-px checkerboard (integer math, exactly like the
    // reference). For opaque images this is a no-op: (c*255 + 127)/255 == c.
    let rgba = img.to_rgba8();
    let w0 = rgba.width() as usize;
    let h0 = rgba.height() as usize;
    let mut composited = image::RgbaImage::new(rgba.width(), rgba.height());
    for y in 0..h0 {
        for x in 0..w0 {
            let p = rgba.get_pixel(x as u32, y as u32);
            let a = p[3] as i32;
            let bg = if (y / 8 + x / 8) % 2 == 0 { 204 } else { 153 };
            let mut out = [0u8; 4];
            for c in 0..3usize {
                out[c] = ((p[c] as i32 * a + bg * (255 - a) + 127) / 255) as u8;
            }
            out[3] = 255;
            composited.put_pixel(x as u32, y as u32, image::Rgba(out));
        }
    }

    // Optional downscale to fit the token cap, keeping the aspect ratio.
    let (w1, h1) = target_size(w0, h0, max_tokens);
    let composited = if (w1, h1) != (w0, h0) {
        image::imageops::resize(
            &composited,
            w1 as u32,
            h1 as u32,
            image::imageops::FilterType::CatmullRom,
        )
    } else {
        composited
    };
    let w = composited.width() as usize;
    let h = composited.height() as usize;

    let rows = h.div_ceil(TILE);
    let cols = w.div_ceil(TILE);

    // Extract the 4 patches per LM token (block-major), normalized to
    // 2v/255 - 1; the pad (unwritten) region is -1 on the 0..255 scale.
    let num_patches = rows * cols * PATCHES_PER_TOKEN;
    let mut patches = vec![f16::from_f32(0.0); num_patches * PATCH_LEN];
    let mut p = 0usize;
    for tr in 0..rows {
        for tc in 0..cols {
            for (ir, ic) in [(0usize, 0usize), (0, 1), (1, 0), (1, 1)] {
                for py in 0..PATCH {
                    for px in 0..PATCH {
                        let y = tr * TILE + ir * PATCH + py;
                        let x = tc * TILE + ic * PATCH + px;
                        let dst = p * PATCH_LEN + (py * PATCH + px) * CHANNELS;
                        for c in 0..CHANNELS {
                            let v = if y < h && x < w {
                                2.0 * composited.get_pixel(x as u32, y as u32)[c] as f32 / 255.0 - 1.0
                            } else {
                                2.0 * -1.0 / 255.0 - 1.0
                            };
                            patches[dst + c] = f16::from_f32(v);
                        }
                    }
                }
                p += 1;
            }
        }
    }

    let hash = hash_image(bytes, rows, cols);
    Ok(PreparedImage { rows, cols, patches, hash })
}

/// Largest (w, h) with `ceil(h/40)*ceil(w/40) <= cap`, keeping the aspect
/// ratio (integer rounding). Exact when the image already fits.
fn target_size(w0: usize, h0: usize, cap: usize) -> (usize, usize) {
    let fit = |w: f64, h: f64| (h / TILE as f64).ceil() as usize * (w / TILE as f64).ceil() as usize <= cap;
    if fit(w0 as f64, h0 as f64) {
        return (w0, h0);
    }
    let mut lo = 0.0f64;
    let mut hi = 1.0f64;
    for _ in 0..60 {
        let mid = (lo + hi) / 2.0;
        if fit(w0 as f64 * mid, h0 as f64 * mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mut w1 = (w0 as f64 * lo).round().max(1.0) as usize;
    let mut h1 = (h0 as f64 * lo).round().max(1.0) as usize;
    // Rounding can push the grid over the cap; shrink until it fits.
    loop {
        let r = h1.div_ceil(TILE);
        let c = w1.div_ceil(TILE);
        if r * c <= cap {
            return (w1, h1);
        }
        if w1 > h1 {
            w1 = (w1 / 2).max(1);
        } else {
            h1 = (h1 / 2).max(1);
        }
    }
}

/// Bilinear-resampled position-embedding base: `[S, D]` where row 0 is the
/// class vector and rows `1..=P` are the per-patch position vectors from the
/// 32x32 grid. `pos_table` is the flattened `[1024, 1024]` f32
/// table (index `(htap*32 + wtap) * 1024 + d`); `cls` is the class vector
/// (class_embedding + cls_position_embedding).
/// Per-patch interpolation taps: for patch-grid coords
/// `(row, col)` on the `hp` x `wp` patch grid, returns the 4 `(index, weight)`
/// pairs of the bilinear resample of the 32x32 table. Taps are ordered
/// `(h0,w0), (h0,w1), (h1,w0), (h1,w1)` with weights `max(0, 1-|src-tap|)`.
pub fn interp_taps(row: usize, col: usize, hp: usize, wp: usize) -> Vec<(usize, f32)> {
    let src_h = (row as f32 + 0.5) * GRID as f32 / hp as f32 - 0.5;
    let src_w = (col as f32 + 0.5) * GRID as f32 / wp as f32 - 0.5;
    let fh = src_h.floor();
    let fw = src_w.floor();
    let mut taps = Vec::with_capacity(4);
    for off_h in 0..2usize {
        let th = (fh as i32 + off_h as i32).clamp(0, GRID as i32 - 1) as usize;
        let wh = (1.0 - (src_h - (fh + off_h as f32)).abs()).max(0.0);
        for off_w in 0..2usize {
            let tw = (fw as i32 + off_w as i32).clamp(0, GRID as i32 - 1) as usize;
            let ww = (1.0 - (src_w - (fw + off_w as f32)).abs()).max(0.0);
            taps.push((th * GRID + tw, wh * ww));
        }
    }
    taps
}

pub fn pos_base(pos_table: &[f32], cls: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(pos_table.len(), GRID * GRID * D);
    assert_eq!(cls.len(), D);
    let hp = 2 * rows;
    let wp = 2 * cols;
    let mut out = vec![0.0f32; (4 * rows * cols + 1) * D];
    out[0..D].copy_from_slice(cls);
    let mut idx = D; // row 1 is the first patch
    for tr in 0..rows {
        for tc in 0..cols {
            for ir in 0..2usize {
                for ic in 0..2usize {
                    let row = 2 * tr + ir;
                    let col = 2 * tc + ic;
                    for (ti, weight) in interp_taps(row, col, hp, wp) {
                        let src = ti * D;
                        for d in 0..D {
                            out[idx + d] += weight * pos_table[src + d];
                        }
                    }
                    idx += D;
                }
            }
        }
    }
    out
}

/// Per-row cos/sin for the axial 2D rope: `[S, 32]` each (one value per
/// interleaved channel pair). Pair `i < 16` uses angle `w * inv_freq[i]`,
/// `i >= 16` uses `h * inv_freq[i-16]`; the class row sits at (0, 0).
/// Patch rows use 1-indexed `(h, w)` = `(row+1, col+1)`.
pub fn rope_tables(rows: usize, cols: usize) -> (Vec<f32>, Vec<f32>) {
    let mut cos = vec![0.0f32; (4 * rows * cols + 1) * 32];
    let mut sin = vec![0.0f32; (4 * rows * cols + 1) * 32];
    let mut inv_freq = [0.0f32; 16];
    for j in 0..16usize {
        inv_freq[j] = 1.0f32 / (10000.0f32.powf(2.0 * j as f32 / 32.0));
    }
    // Row 0: class token at (0, 0) -> cos = 1, sin = 0.
    for i in 0..32 {
        cos[i] = 1.0;
        sin[i] = 0.0;
    }
    let mut idx = 32;
    for tr in 0..rows {
        for tc in 0..cols {
            for ir in 0..2usize {
                for ic in 0..2usize {
                    let h = (2 * tr + ir + 1) as f32;
                    let w = (2 * tc + ic + 1) as f32;
                    for p in 0..32usize {
                        let ang = if p < 16 {
                            w * inv_freq[p]
                        } else {
                            h * inv_freq[p - 16]
                        };
                        cos[idx + p] = ang.cos();
                        sin[idx + p] = ang.sin();
                    }
                    idx += 32;
                }
            }
        }
    }
    (cos, sin)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png_bytes(img: &image::RgbaImage) -> Vec<u8> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let tmp = std::env::temp_dir().join(format!(
            "vision_test_{}_{}.png",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        img.save(&tmp).unwrap();
        let data = std::fs::read(&tmp).unwrap();
        std::fs::remove_file(&tmp).ok();
        data
    }

    #[test]
    fn probe_matches_prepare() {
        // Fits as is, needs padding, and needs the downscale (90x50 tokens
        // over a 64-token cap).
        for (w, h, cap) in [(40, 40, 1024), (123, 57, 1024), (3600, 2000, 64)] {
            let data = png_bytes(&image::RgbaImage::new(w, h));
            let g = probe_image(&data, cap).unwrap();
            let p = prepare_image(&data, cap).unwrap();
            assert_eq!((g.rows, g.cols, g.hash), (p.rows, p.cols, p.hash), "{w}x{h} cap {cap}");
            assert!(g.num_tokens() <= cap);
        }
        assert!(probe_image(b"not an image", 1024).is_err());
    }

    #[test]
    fn patch_order_is_block_major() {
        // 40x40 synthetic image: channel r = y, g = x, b = 0.
        let mut img = image::RgbaImage::new(40, 40);
        for y in 0..40u32 {
            for x in 0..40u32 {
                img.put_pixel(x, y, image::Rgba([y as u8, x as u8, 0, 255]));
            }
        }
        let data = png_bytes(&img);
        let p = prepare_image(&data, 1024).unwrap();
        assert_eq!(p.rows, 1);
        assert_eq!(p.cols, 1);
        assert_eq!(p.num_patches(), 4);

        let layout = [(0usize, 0usize), (0, 1), (1, 0), (1, 1)];
        for (i, (ir, ic)) in layout.iter().enumerate() {
            let patch = &p.patches[i * PATCH_LEN..(i + 1) * PATCH_LEN];
            for py in 0..20usize {
                for px in 0..20usize {
                    let src_y = ir * 20 + py;
                    let src_x = ic * 20 + px;
                    let off = (py * 20 + px) * 3;
                    let rr = patch[off].to_f32();
                    let gg = patch[off + 1].to_f32();
                    let bb = patch[off + 2].to_f32();
                    let er = 2.0 * src_y as f32 / 255.0 - 1.0;
                    let eg = 2.0 * src_x as f32 / 255.0 - 1.0;
                    assert!((rr - er).abs() < 1e-3, "patch {i} ({ir},{ic}) y={src_y} x={src_x}: {rr} vs {er}");
                    assert!((gg - eg).abs() < 1e-3, "patch {i} ({ir},{ic}) y={src_y} x={src_x}: {gg} vs {eg}");
                    assert!((bb - (-1.0)).abs() < 1e-3, "patch {i} ({ir},{ic}) y={src_y} x={src_x}: {bb}");
                }
            }
        }
    }

    #[test]
    fn pad_value_is_minus_one_on_scale() {
        // 45x40: pads the second token column (rows=1, cols=2).
        let mut img = image::RgbaImage::new(45, 40);
        for y in 0..40u32 {
            for x in 0..45u32 {
                img.put_pixel(x, y, image::Rgba([10, 20, 30, 255]));
            }
        }
        let data = png_bytes(&img);
        let p = prepare_image(&data, 1024).unwrap();
        assert_eq!(p.rows, 1);
        assert_eq!(p.cols, 2);
        // Token 1 covers global x 40..79. Patch 0 (ir=0, ic=0) covers
        // rows 0..19, cols 40..59: global col 40 exists, col 45..59 are padded.
        let patch = &p.patches[4 * PATCH_LEN..5 * PATCH_LEN];
        let exp = 2.0 * (-1.0f32) / 255.0 - 1.0;
        let px_exp = 2.0 * 10.0 / 255.0 - 1.0;
        // (py=0, px=0) -> global (0, 40) exists
        let v = patch[0].to_f32();
        assert!((v - px_exp).abs() < 2e-3, "existing pixel: {v} vs {px_exp}");
        // (py=0, px=5) -> global (0, 45) padded
        let v = patch[(0 * 20 + 5) * 3].to_f32();
        assert!((v - exp).abs() < 2e-3, "padded pixel: {v} vs {exp}");
    }

    #[test]
    fn alpha_composites_on_checkerboard() {
        // 20x8 RGBA: left 10 px fully transparent, right 10 px opaque.
        let mut img = image::RgbaImage::new(20, 8);
        for y in 0..8u32 {
            for x in 0..20u32 {
                let a = if x < 10 { 0u8 } else { 255u8 };
                img.put_pixel(x, y, image::Rgba([100, 150, 200, a]));
            }
        }
        let data = png_bytes(&img);
        let p = prepare_image(&data, 1024).unwrap();
        assert_eq!(p.rows, 1);
        assert_eq!(p.cols, 1);
        // Transparent pixels equal the checkerboard value.
        let patch = &p.patches[0..PATCH_LEN];
        let exp_even = 2.0 * 204.0 / 255.0 - 1.0;
        let exp_odd = 2.0 * 153.0 / 255.0 - 1.0;
        let get = |row: usize, col: usize, ch: usize| patch[(row * 20 + col) * 3 + ch].to_f32();
        // Global pixel (0,0): row 0/8 = 0, col 0/8 = 0 -> even -> 204
        assert!((get(0, 0, 0) - exp_even).abs() < 2e-3, "even: {}", get(0, 0, 0));
        // Global pixel (0,8): col 8/8 = 1 -> odd -> 153
        assert!((get(0, 8, 0) - exp_odd).abs() < 2e-3, "odd: {}", get(0, 8, 0));
        // Opaque pixel (0,12) -> original value 150
        let exp_opaque = 2.0 * 150.0 / 255.0 - 1.0;
        assert!((get(0, 12, 1) - exp_opaque).abs() < 2e-3, "opaque: {}", get(0, 12, 1));
    }

    #[test]
    fn interp_weights_sum_to_one() {
        // Per-patch bilinear weights (all 4 taps incl. clamped ones)
        // sum to 1, for grid sizes both below and above 32 tokens.
        for (r, c) in [(1usize, 2usize), (3, 6), (12, 16), (3, 3), (5, 7)] {
            let hp = 2 * r;
            let wp = 2 * c;
            for tr in 0..r {
                for tc in 0..c {
                    for ir in 0..2usize {
                        for ic in 0..2usize {
                            let row = 2 * tr + ir;
                            let col = 2 * tc + ic;
                            let weight: f32 = interp_taps(row, col, hp, wp).iter().map(|&(_, w)| w).sum();
                            assert!((weight - 1.0).abs() < 1e-5, "({row},{col}) on {hp}x{wp}: weights sum {weight}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn interpolation_base_is_finite() {
        let pos_table: Vec<f32> = (0..(GRID * GRID * D)).map(|i| (i % 100) as f32 / 100.0).collect();
        let cls = vec![0.0f32; D];
        let base = pos_base(&pos_table, &cls, 3, 6);
        assert_eq!(base.len(), (4 * 3 * 6 + 1) * D);
        for v in &base {
            assert!(v.is_finite());
        }
    }

    #[test]
    #[ignore]
    fn golden_small_patches_positions_and_interp() {
        // Reads ~/.cache/grout/vision_ref/small.safetensors (see
        // scripts/inkling_vision_reference.py) and checks prepare_image,
        // rope_tables and interp_taps against the reference tensors.
        let golden_path = dirs_cache().join("small.safetensors");
        let bytes = std::fs::read(&golden_path).expect("golden file missing; run scripts/inkling_vision_reference.py");
        let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let pixel = st.tensor("pixel_values").unwrap();
        let grid = st.tensor("image_grid_thw").unwrap();
        let position_ids = st.tensor("position_ids").unwrap();
        let interp_indices = st.tensor("interp_indices").unwrap();
        let interp_weights = st.tensor("interp_weights").unwrap();

        assert_eq!(pixel.shape().to_vec(), vec![18, 40, 40, 3]);
        assert_eq!(grid.shape().to_vec(), vec![1, 3]);

        let data = std::fs::read(dirs_cache().join("small.png")).unwrap();
        let p = prepare_image(&data, 1024).unwrap();
        assert_eq!((p.rows, p.cols), (3, 6));
        assert_eq!(p.num_patches(), 72);

        // patches vs pixel_values (f16 tolerance)
        let px_f32 = float32_slice(pixel.data());
        for patch_i in 0..p.num_patches() {
            let t = patch_i / 4;
            let sub = patch_i % 4;
            let (ir, ic) = (sub / 2, sub % 2);
            for py in 0..20usize {
                for px in 0..20usize {
                    for c in 0..3usize {
                        let gold = px_f32[((t * 40 + (ir * 20 + py)) * 40 + (ic * 20 + px)) * 3 + c];
                        let mine = p.patches[patch_i * PATCH_LEN + (py * 20 + px) * 3 + c].to_f32();
                        assert!((gold - mine).abs() < 2e-3, "patch {patch_i} py={py} px={px} ch={c}: gold={gold} mine={mine}");
                    }
                }
            }
        }

        // rope tables vs golden position_ids
        let position_ids_i64 = int64_slice(position_ids.data());
        let (cos, sin) = rope_tables(3, 6);
        for i in 0..p.seq_len() {
            let (h, w) = (position_ids_i64[2 * i], position_ids_i64[2 * i + 1]);
            if i == 0 {
                assert_eq!((h, w), (0, 0));
            }
            for pair in 0..32usize {
                let ang = if pair < 16 {
                    w as f32 * (1.0f32 / (10000.0f32.powf(2.0 * pair as f32 / 32.0)))
                } else {
                    h as f32 * (1.0f32 / (10000.0f32.powf(2.0 * (pair - 16) as f32 / 32.0)))
                };
                let exp_cos = ang.cos();
                let exp_sin = ang.sin();
                assert!((cos[i * 32 + pair] - exp_cos).abs() < 2e-6, "row {i} pair {pair} cos");
                assert!((sin[i * 32 + pair] - exp_sin).abs() < 2e-6, "row {i} pair {pair} sin");
            }
        }

        // interp taps vs golden
        let hp = 2 * p.rows;
        let wp = 2 * p.cols;
        let idx_i32 = int32_slice(interp_indices.data());
        let w_f32 = float32_slice(interp_weights.data());
        for patch_i in 0..p.num_patches() {
            let t = patch_i / 4;
            let sub = patch_i % 4;
            let (ir, ic) = (sub / 2, sub % 2);
            let tr = t / p.cols;
            let tc = t % p.cols;
            let row = 2 * tr + ir;
            let col = 2 * tc + ic;
            let taps = interp_taps(row, col, hp, wp);
            for tap in 0..4usize {
                assert_eq!(idx_i32[patch_i * 4 + tap] as usize, taps[tap].0, "patch {patch_i} tap {tap} index");
                assert!((w_f32[patch_i * 4 + tap] - taps[tap].1).abs() < 2e-6, "patch {patch_i} tap {tap} weight");
            }
        }
    }

    fn dirs_cache() -> std::path::PathBuf {
        std::path::PathBuf::from(std::env::var("HOME").unwrap()).join(".cache/grout/vision_ref")
    }

    fn float32_slice(data: &[u8]) -> Vec<f32> {
        data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    fn int64_slice(data: &[u8]) -> Vec<i64> {
        data.chunks_exact(8).map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])).collect()
    }

    fn int32_slice(data: &[u8]) -> Vec<i32> {
        data.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    #[test]
    fn rope_tables_class_row_is_identity() {
        let (cos, sin) = rope_tables(1, 2);
        for i in 0..32 {
            assert!((cos[i] - 1.0).abs() < 1e-6);
            assert!(sin[i].abs() < 1e-6);
        }
    }
}
