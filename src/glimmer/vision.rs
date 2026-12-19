//! Host-side image preprocessing for the Muse-Glimmer-1.5 vision tower (owner: VISION).
//!
//! Mirrors `MuseGlimmerImageProcessor` (transformers 5.27.1) with the checkpoint's `processor_config.json`:
//! - EXIF orientation applied (`load_image`), alpha composited on white with Pillow's `alpha_composite` integer math;
//! - [`smart_resize`]: the 28 px cell grid closest in aspect ratio under the token cap, including CPython's set order on
//!   exact ties (every square image that is not a multiple of 28 has one);
//! - resize with **Pillow's** LANCZOS ([`resize_lanczos`], bit-exact). Training and Meta's runtime use Pillow; the
//!   torchvision path of transformers differs from it by at most 2 levels in < 0.5% of the values;
//! - `(v / 255 - 0.5) / 0.5`, held exactly: [`PreparedImage::patches`] stores `(2 v - 255) / 256`, which f16 represents
//!   exactly, and the encoder folds the remaining `256 / 255` into the patch-embedding weight;
//! - 14 x 14 patches `(channel, y, x)`; upstream duplicates the frame over a temporal axis of 2, which the encoder
//!   folds into the weight.
//!
//! JPEG is decoded by `zune-jpeg`, not libjpeg-turbo, so decoded pixels can differ by a few levels.
//!
//! Row order ([`WindowPlan`]): the tower attends inside windows of 32 x 32 patches or over the whole image, and both are
//! equivariant to the order of the rows, so rows are laid out window by window (upstream's order) and inside a window in
//! 2 x 2 merge blocks (upstream: raster). The four patches of a merged token are then consecutive and no device-side
//! permutation is needed except the final row scatter to raster token order. Every window but the last holds a multiple of
//! 64 patches, so window starts are attention-tile aligned.

use anyhow::{Context, Result, ensure};
use cutile::core::f16;
use image::ImageDecoder;
use rayon::prelude::*;

pub const PATCH: usize = 14;
pub const MERGE: usize = 2;
/// Pixels per merged token side.
pub const CELL: usize = PATCH * MERGE;
/// One patch's values after folding the temporal axis, `(channel, y, x)`.
pub const PATCH_LEN: usize = 3 * PATCH * PATCH;
/// Learned position table side, and the window side in patches.
pub const POS_SIDE: usize = 32;
pub const WINDOW: usize = 32;
/// Rotary frequencies per axis (`head_dim / 4`) and angles per patch.
pub const ROPE_FREQS: usize = 24;
pub const ROPE_LANES: usize = 2 * ROPE_FREQS;
const ROPE_THETA: f32 = 10000.0;
/// Row granularity of every tower buffer (the attention tile).
pub const ROW_ALIGN: usize = 64;
/// `processor_config.json` `max_image_tokens`.
pub const MAX_IMAGE_TOKENS: usize = 4096;
/// Larger images are refused before decoding (about 300 MB of RGB).
pub const MAX_INPUT_PIXELS: u64 = 100_000_000;
/// Largest decoded size in the file's own pixel format (100 megapixels of RGBA8, 50 of 16-bit RGBA). An EXIF rotation holds
/// two copies.
pub const MAX_DECODED_BYTES: u64 = 400_000_000;

/// `<|image_start|>`, `<|image_end|>` and the per-token placeholder `<|patch|>`. The chat template emits one `<|patch|>`
/// per image; the processor replaces it with `START PATCH*tokens END`.
pub const IMAGE_START: u32 = 200_080;
pub const IMAGE_END: u32 = 200_081;
pub const IMAGE_PATCH: u32 = 200_092;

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
    pub fn rows(&self) -> usize {
        self.gh / MERGE
    }
    pub fn cols(&self) -> usize {
        self.gw / MERGE
    }
    /// LM tokens (`<|patch|>` count).
    pub fn tokens(&self) -> usize {
        self.rows() * self.cols()
    }
    pub fn patches(&self) -> usize {
        self.gh * self.gw
    }
    /// [`ImageGrid::patches`] rounded up to [`ROW_ALIGN`].
    pub fn padded_patches(&self) -> usize {
        self.patches().next_multiple_of(ROW_ALIGN)
    }
}

/// A preprocessed image: `[padded_patches, PATCH_LEN]` values `(2 v - 255) / 256` in [`WindowPlan`] row order (pad rows 0).
#[derive(Clone)]
pub struct PreparedImage {
    pub grid: ImageGrid,
    pub patches: Vec<f16>,
}

// ---- Grid choice -----------------------------------------------------------

/// Python 3 `round` (half to even) of a non-negative float.
fn py_round(x: f64) -> f64 {
    let f = x.floor();
    let d = x - f;
    if d > 0.5 || (d == 0.5 && f % 2.0 != 0.0) { f + 1.0 } else { f }
}

/// CPython's hash of an `(int, int)` tuple of small non-negative ints (xxHash, 3.8+).
fn py_tuple_hash(t: (u64, u64)) -> u64 {
    const P1: u64 = 11400714785074694791;
    const P2: u64 = 14029467366897019727;
    const P5: u64 = 2870177450012600261;
    let mut acc = P5;
    for lane in [t.0, t.1] {
        acc = acc.wrapping_add(lane.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1);
    }
    acc = acc.wrapping_add(2 ^ (P5 ^ 3527539));
    if acc == u64::MAX { 1546275796 } else { acc }
}

/// Iteration order of a CPython set built by inserting `items` (at most 4: the 8-slot table never grows, and it is too
/// small for linear probes).
fn py_set_order(items: &[(u64, u64)]) -> Vec<(u64, u64)> {
    assert!(items.len() <= 4);
    let mut slots: [Option<(u64, u64)>; 8] = [None; 8];
    for &it in items {
        let h = py_tuple_hash(it);
        let (mut i, mut perturb) = (h as usize & 7, h);
        loop {
            match slots[i] {
                None => {
                    slots[i] = Some(it);
                    break;
                }
                Some(o) if o == it => break,
                Some(_) => {
                    perturb >>= 5;
                    i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb as usize)) & 7;
                }
            }
        }
    }
    slots.iter().flatten().copied().collect()
}

/// Upstream `smart_resize`: the merged-token grid (rows, cols) for an `h` x `w` image under `max_tokens`.
///
/// Deviation: upstream falls back to `1 x round(w)` (or the transpose) when no grid near the aspect ratio fits, which can
/// be far over the cap (1,000,000 x 1 pixels: 35,714 tokens). That is an error here.
pub fn smart_resize(h: usize, w: usize, max_tokens: usize) -> Result<(usize, usize)> {
    ensure!(h > 0 && w > 0, "image has zero size ({w}x{h})");
    ensure!(max_tokens > 0, "image token cap is zero");
    let (hf, wf, cap) = (h as f64, w as f64, max_tokens as f64);
    let (mut ih, mut iw) = (hf / CELL as f64, wf / CELL as f64);
    let ratio = iw / ih;
    if ih * iw > cap {
        ih = (cap / ratio).powf(0.5);
        iw = ih * ratio;
    }
    let (h2, w2) = ([ih.floor() as u64, ih.ceil() as u64], [iw.floor() as u64, iw.ceil() as u64]);
    let product: Vec<(u64, u64)> = h2.iter().flat_map(|&a| w2.iter().map(move |&b| (a, b))).collect();
    let mut best: Option<((u64, u64), f64)> = None;
    for (a, b) in py_set_order(&product) {
        if a < 1 || b < 1 || a * b > max_tokens as u64 {
            continue;
        }
        let d = (a as f64 / b as f64 - hf / wf).abs();
        if best.is_none_or(|(_, bd)| d < bd) {
            best = Some(((a, b), d));
        }
    }
    let (a, b) = best.map(|b| b.0).unwrap_or((py_round(ih).max(1.0) as u64, py_round(iw).max(1.0) as u64));
    ensure!(
        a.saturating_mul(b) <= max_tokens as u64,
        "image of {w}x{h} is too elongated: it would take {} tokens, the limit is {max_tokens}",
        a.saturating_mul(b)
    );
    Ok((a as usize, b as usize))
}

// ---- Resize ----------------------------------------------------------------

const PRECISION_BITS: u32 = 32 - 8 - 2;

struct Coeffs {
    ksize: usize,
    /// `(first input index, count)` per output index.
    bounds: Vec<(usize, usize)>,
    k: Vec<i32>,
}

/// Pillow `precompute_coeffs` + `normalize_coeffs_8bpc` for LANCZOS (a = 3).
fn lanczos_coeffs(n_in: usize, n_out: usize) -> Coeffs {
    fn sinc(x: f64) -> f64 {
        if x == 0.0 {
            return 1.0;
        }
        let x = x * std::f64::consts::PI;
        x.sin() / x
    }
    let scale = n_in as f64 / n_out as f64;
    let fscale = scale.max(1.0);
    let support = 3.0 * fscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let ss = 1.0 / fscale;
    let mut bounds = Vec::with_capacity(n_out);
    let mut k = vec![0i32; n_out * ksize];
    let mut row = vec![0f64; ksize];
    for i in 0..n_out {
        let center = (i as f64 + 0.5) * scale;
        let lo = ((center - support + 0.5) as i64).max(0) as usize;
        let hi = ((center + support + 0.5) as i64).min(n_in as i64) as usize;
        let n = hi - lo;
        let mut sum = 0.0;
        for (j, r) in row[..n].iter_mut().enumerate() {
            let x = ((j + lo) as f64 - center + 0.5) * ss;
            *r = if (-3.0..3.0).contains(&x) { sinc(x) * sinc(x / 3.0) } else { 0.0 };
            sum += *r;
        }
        for (o, r) in k[i * ksize..].iter_mut().zip(&row[..n]) {
            let v = if sum != 0.0 { r / sum } else { *r } * (1u32 << PRECISION_BITS) as f64;
            *o = if v < 0.0 { (v - 0.5) as i32 } else { (v + 0.5) as i32 };
        }
        bounds.push((lo, n));
    }
    Coeffs { ksize, bounds, k }
}

fn clip8(v: i32) -> u8 {
    (v >> PRECISION_BITS).clamp(0, 255) as u8
}

/// `PIL.Image.resize((w1, h1), LANCZOS)` of a tightly packed RGB8 image, bit-exact (horizontal pass first).
pub fn resize_lanczos(src: &[u8], w0: usize, h0: usize, w1: usize, h1: usize) -> Vec<u8> {
    assert_eq!(src.len(), w0 * h0 * 3);
    let half = 1i32 << (PRECISION_BITS - 1);
    let horizontal = (w1 != w0).then(|| {
        let c = lanczos_coeffs(w0, w1);
        let mut out = vec![0u8; w1 * h0 * 3];
        out.par_chunks_exact_mut(w1 * 3).zip(src.par_chunks_exact(w0 * 3)).for_each(|(dst, line)| {
            for (x, px) in dst.chunks_exact_mut(3).enumerate() {
                let (lo, n) = c.bounds[x];
                let mut s = [half; 3];
                for (p, &k) in line[lo * 3..(lo + n) * 3].chunks_exact(3).zip(&c.k[x * c.ksize..]) {
                    for ch in 0..3 {
                        s[ch] += p[ch] as i32 * k;
                    }
                }
                for ch in 0..3 {
                    px[ch] = clip8(s[ch]);
                }
            }
        });
        out
    });
    let mid: &[u8] = horizontal.as_deref().unwrap_or(src);
    if h1 == h0 {
        return horizontal.unwrap_or_else(|| src.to_vec());
    }
    let c = lanczos_coeffs(h0, h1);
    let stride = w1 * 3;
    let mut out = vec![0u8; stride * h1];
    out.par_chunks_exact_mut(stride).enumerate().for_each_init(
        || vec![0i32; stride],
        |acc, (y, dst)| {
            acc.fill(half);
            let (lo, n) = c.bounds[y];
            for (j, &k) in c.k[y * c.ksize..][..n].iter().enumerate() {
                for (a, &p) in acc.iter_mut().zip(&mid[(lo + j) * stride..][..stride]) {
                    *a += p as i32 * k;
                }
            }
            for (d, &a) in dst.iter_mut().zip(acc.iter()) {
                *d = clip8(a);
            }
        },
    );
    out
}

// ---- Decode ----------------------------------------------------------------

/// FNV-1a over the bytes and the grid (equal across processes).
fn hash_image(bytes: &[u8], gh: usize, gw: usize) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes.iter().chain(&(gh as u64).to_le_bytes()).chain(&(gw as u64).to_le_bytes()) {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Whether the first image of a JPEG file has its end-of-image marker. Segments are skipped by their length, so the markers of
/// an embedded thumbnail do not count; bytes after the marker do not matter.
fn jpeg_has_end(b: &[u8]) -> bool {
    let mut i = 2;
    while i + 1 < b.len() {
        match (b[i], b[i + 1]) {
            (0xFF, 0xD9) => return true,
            // Stuffed byte, TEM, restart markers, a second start marker: no length field.
            (0xFF, 0x00 | 0x01 | 0xD0..=0xD8) => i += 2,
            // Fill byte before a marker, or entropy-coded data.
            (0xFF, 0xFF) => i += 1,
            (0xFF, _) if i + 3 < b.len() => i += 2 + u16::from_be_bytes([b[i + 2], b[i + 3]]) as usize,
            _ => i += 1,
        }
    }
    false
}

fn open(bytes: &[u8]) -> Result<(impl ImageDecoder + '_, image::metadata::Orientation)> {
    ensure!(!bytes.is_empty(), "image bytes are empty");
    let reader =
        image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format().context("failed to read image header")?;
    // These decoders accept files that end early (JPEG: the rest is flat colour); Pillow refuses them.
    match reader.format() {
        Some(image::ImageFormat::Jpeg) => ensure!(jpeg_has_end(bytes), "JPEG file is truncated"),
        Some(image::ImageFormat::WebP) => {
            let riff = bytes.get(4..8).map_or(0, |s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as u64);
            ensure!(bytes.len() as u64 >= riff + 8, "WebP file is truncated");
        }
        _ => {}
    }
    let mut d = reader.into_decoder().context("failed to read image header")?;
    let (w, h) = d.dimensions();
    ensure!(w > 0 && h > 0, "image has zero size ({w}x{h})");
    ensure!(
        w as u64 * h as u64 <= MAX_INPUT_PIXELS,
        "image of {w}x{h} exceeds the input limit of {MAX_INPUT_PIXELS} pixels"
    );
    let size = d.total_bytes();
    ensure!(size <= MAX_DECODED_BYTES, "image of {w}x{h} decodes to {size} bytes, the limit is {MAX_DECODED_BYTES}");
    // Broken EXIF is ignored, as Pillow does.
    let o = d.orientation().unwrap_or(image::metadata::Orientation::NoTransforms);
    Ok((d, o))
}

fn swaps_axes(o: image::metadata::Orientation) -> bool {
    use image::metadata::Orientation::*;
    matches!(o, Rotate90 | Rotate270 | Rotate90FlipH | Rotate270FlipH)
}

/// Width times height as stored (header only).
pub fn input_pixels(bytes: &[u8]) -> Result<u64> {
    let (w, h) = open(bytes)?.0.dimensions();
    Ok(w as u64 * h as u64)
}

/// The grid [`prepare_image`] produces for `bytes` (header only, pixels are not decoded).
pub fn probe_image(bytes: &[u8], max_tokens: usize) -> Result<ImageGrid> {
    let (d, o) = open(bytes)?;
    let (w, h) = d.dimensions();
    let (w, h) = if swaps_axes(o) { (h, w) } else { (w, h) };
    let (r, c) = smart_resize(h as usize, w as usize, max_tokens)?;
    let (gh, gw) = (r * MERGE, c * MERGE);
    Ok(ImageGrid { gh, gw, hash: hash_image(bytes, gh, gw) })
}

/// Upright RGB8 pixels `(data, w, h)`: EXIF orientation applied, alpha composited on white.
///
/// JPEG pixels are close to libjpeg-turbo's (Pillow), not equal: on the 4:2:0 fixture `photo.jpg` at most 4 levels, mean
/// 0.23. Nearly all of it is chroma upsampling (zune-jpeg rounds after each direction, libjpeg once at the end); its IDCT
/// is off by one on 0.4% of luma. The tower amplifies even the luma part to a relative L2 of 0.13 in the embeddings (0.31
/// for all of it), so better upsampling alone does not help: only a bit-exact decoder would.
pub fn decode_rgb(bytes: &[u8]) -> Result<(Vec<u8>, usize, usize)> {
    let (d, o) = open(bytes)?;
    let mut img = image::DynamicImage::from_decoder(d).context("failed to decode image")?;
    img.apply_orientation(o);
    let (w, h) = (img.width() as usize, img.height() as usize);
    if !img.color().has_alpha() {
        return Ok((img.into_rgb8().into_raw(), w, h));
    }
    let rgba = img.into_rgba8().into_raw();
    let mut out = vec![0u8; w * h * 3];
    for (q, p) in out.chunks_exact_mut(3).zip(rgba.chunks_exact(4)) {
        // Pillow alpha_composite over opaque white: 7 extra bits, rounded division by 255.
        let a = p[3] as u32;
        let (c1, c2) = (a << 7, (255 - a) << 7);
        for ch in 0..3 {
            let t = p[ch] as u32 * c1 + 255 * c2 + (0x80 << 7);
            q[ch] = ((((t >> 8) + t) >> 8) >> 7) as u8;
        }
    }
    Ok((out, w, h))
}

/// The resized RGB8 image the tower sees, `[gh * 14, gw * 14, 3]`.
pub fn resized_rgb(bytes: &[u8], max_tokens: usize) -> Result<(Vec<u8>, ImageGrid)> {
    // The header alone decides whether the image is accepted: nothing is decoded before that.
    let grid = probe_image(bytes, max_tokens)?;
    let (gh, gw) = (grid.gh, grid.gw);
    let (rgb, w, h) = decode_rgb(bytes)?;
    let rgb = if (h, w) == (gh * PATCH, gw * PATCH) { rgb } else { resize_lanczos(&rgb, w, h, gw * PATCH, gh * PATCH) };
    Ok((rgb, grid))
}

/// Decode, resize and patchify.
pub fn prepare_image(bytes: &[u8], max_tokens: usize) -> Result<PreparedImage> {
    let (rgb, grid) = resized_rgb(bytes, max_tokens)?;
    Ok(PreparedImage { grid, patches: patchify(&rgb, &grid) })
}

/// [`PreparedImage::patches`] of a resized RGB8 image.
pub fn patchify(rgb: &[u8], grid: &ImageGrid) -> Vec<f16> {
    assert_eq!(rgb.len(), grid.patches() * PATCH * PATCH * 3);
    let lut: [f16; 256] = std::array::from_fn(|v| f16::from_f32((2.0 * v as f32 - 255.0) / 256.0));
    let order = patch_order(grid.gh, grid.gw);
    let stride = grid.gw * PATCH * 3;
    let mut out = vec![f16::ZERO; grid.padded_patches() * PATCH_LEN];
    out.par_chunks_exact_mut(PATCH_LEN).zip(order.par_iter()).for_each(|(dst, &(r, c))| {
        for y in 0..PATCH {
            let line = &rgb[(r * PATCH + y) * stride + c * PATCH * 3..][..PATCH * 3];
            for (x, px) in line.chunks_exact(3).enumerate() {
                for ch in 0..3 {
                    dst[(ch * PATCH + y) * PATCH + x] = lut[px[ch] as usize];
                }
            }
        }
    });
    out
}

/// Replaces each `<|patch|>` of a rendered prompt by `<|image_start|> <|patch|>*tokens <|image_end|>`
/// (`MuseGlimmerProcessor.replace_image_token`). Returns the ids and the index of every `<|patch|>` in them, i.e. the
/// positions of the rows of `VisionEncoder::encode_all` relative to the prompt.
pub fn expand_images(ids: &[u32], grids: &[ImageGrid]) -> Result<(Vec<u32>, Vec<usize>)> {
    let n = ids.iter().filter(|&&t| t == IMAGE_PATCH).count();
    ensure!(n == grids.len(), "{n} image placeholder(s) for {} image(s)", grids.len());
    let (mut out, mut positions, mut it) = (Vec::new(), Vec::new(), grids.iter());
    for &t in ids {
        if t != IMAGE_PATCH {
            out.push(t);
            continue;
        }
        let tokens = it.next().map_or(0, |g| g.tokens());
        out.push(IMAGE_START);
        positions.extend(out.len()..out.len() + tokens);
        out.extend(std::iter::repeat_n(IMAGE_PATCH, tokens));
        out.push(IMAGE_END);
    }
    Ok((out, positions))
}

// ---- Row order, windows, positions -----------------------------------------

/// Patch (row, col) of each tower row: windows in raster order, 2 x 2 merge blocks in raster order inside a window, and
/// raster order inside a block.
pub fn patch_order(gh: usize, gw: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::with_capacity(gh * gw);
    for wr in (0..gh).step_by(WINDOW) {
        for wc in (0..gw).step_by(WINDOW) {
            for r in (wr..(wr + WINDOW).min(gh)).step_by(MERGE) {
                for c in (wc..(wc + WINDOW).min(gw)).step_by(MERGE) {
                    v.extend([(r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)]);
                }
            }
        }
    }
    v
}

/// Per-image host tables of the tower. Rows beyond [`ImageGrid::patches`] are padding up to [`ROW_ALIGN`].
pub struct WindowPlan {
    /// Patch (row, col) per tower row (live rows only).
    pub order: Vec<(usize, usize)>,
    /// `[padded / 64, 3]`: per query tile the first key tile, one past the last key tile and one past the last key row,
    /// for window attention ...
    pub window: Vec<i32>,
    /// ... and for full attention.
    pub full: Vec<i32>,
    /// Raster token index of each group of four tower rows; pad tokens map to themselves.
    pub token_dst: Vec<i32>,
    /// `[padded, 4]` position-table rows and weights.
    pub tap_idx: Vec<i32>,
    pub tap_w: Vec<f32>,
    /// `[padded, 48]` rotary tables: 24 column angles, then 24 row angles.
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

/// Bilinear taps of one axis: 32 table cells over `n` patches, half-pixel centers, zero weight outside the table.
fn axis_taps(i: usize, n: usize) -> [(usize, f32); 2] {
    let side = POS_SIDE as f32;
    let src = (i as f32 + 0.5) * side / n as f32 - 0.5;
    let fl = src.floor();
    std::array::from_fn(|o| {
        let raw = fl as i64 + o as i64;
        let w = (1.0 - (src - fl - o as f32).abs()).max(0.0);
        let inside = (0..POS_SIDE as i64).contains(&raw);
        (raw.clamp(0, POS_SIDE as i64 - 1) as usize, if inside { w } else { 0.0 })
    })
}

/// Position-table rows and weights of patch `(row, col)`. 1.5 (`use_ij_pos_encoding`) reads the table at (row, col).
/// The order is taken from the config flag and the vendor's, transformers' and SGLang's code (checked numerically, see
/// `glimmer_vision_reference.py positions`); transcription-loss measurements do not support it (TODO.md).
pub fn pos_taps(row: usize, col: usize, gh: usize, gw: usize) -> [(usize, f32); 4] {
    let (h, w) = (axis_taps(row, gh), axis_taps(col, gw));
    std::array::from_fn(|t| {
        let (a, b) = (h[t / 2], w[t % 2]);
        (a.0 * POS_SIDE + b.0, a.1 * b.1)
    })
}

impl WindowPlan {
    pub fn new(grid: &ImageGrid) -> Self {
        let (gh, gw) = (grid.gh, grid.gw);
        let (p, pr) = (grid.patches(), grid.padded_patches());
        let order = patch_order(gh, gw);
        let tiles = pr / ROW_ALIGN;
        let mut window = Vec::with_capacity(tiles * 3);
        let mut start = 0;
        for wr in (0..gh).step_by(WINDOW) {
            for wc in (0..gw).step_by(WINDOW) {
                assert_eq!(start % ROW_ALIGN, 0, "window start not tile aligned");
                let end = start + (gh - wr).min(WINDOW) * (gw - wc).min(WINDOW);
                let (t0, t1) = (start / ROW_ALIGN, end.div_ceil(ROW_ALIGN));
                for _ in t0..t1 {
                    window.extend([t0 as i32, t1 as i32, end as i32]);
                }
                start = end;
            }
        }
        assert_eq!((start, window.len()), (p, tiles * 3));
        let full = [0, tiles as i32, p as i32].repeat(tiles);
        let mut token_dst: Vec<i32> = order.iter().step_by(4).map(|&(r, c)| (r / MERGE * (gw / MERGE) + c / MERGE) as i32).collect();
        token_dst.extend((p / 4..pr / 4).map(|i| i as i32));

        let inv: [f32; ROPE_FREQS] = std::array::from_fn(|j| 1.0 / ROPE_THETA.powf((2 * j) as f32 / (2 * ROPE_FREQS) as f32));
        let (mut tap_idx, mut tap_w) = (vec![0i32; pr * 4], vec![0f32; pr * 4]);
        let (mut cos, mut sin) = (vec![1f32; pr * ROPE_LANES], vec![0f32; pr * ROPE_LANES]);
        for (i, &(r, c)) in order.iter().enumerate() {
            for (t, (idx, w)) in pos_taps(r, c, gh, gw).into_iter().enumerate() {
                tap_idx[i * 4 + t] = idx as i32;
                tap_w[i * 4 + t] = w;
            }
            for (j, f) in inv.iter().enumerate() {
                // Positions start at 1; width first.
                for (lane, pos) in [(j, c + 1), (ROPE_FREQS + j, r + 1)] {
                    let a = pos as f32 * f;
                    cos[i * ROPE_LANES + lane] = a.cos();
                    sin[i * ROPE_LANES + lane] = a.sin();
                }
            }
        }
        Self { order, window, full, token_dst, tap_idx, tap_w, cos, sin }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_is_a_permutation_and_blocks_are_consecutive() {
        for (gh, gw) in [(2, 2), (32, 32), (24, 108), (102, 32), (118, 136), (34, 66), (6, 4)] {
            let g = ImageGrid { gh, gw, hash: 0 };
            let plan = WindowPlan::new(&g);
            let mut seen = vec![false; gh * gw];
            for &(r, c) in &plan.order {
                assert!(!std::mem::replace(&mut seen[r * gw + c], true));
            }
            assert!(seen.iter().all(|&s| s));
            for (b, &dst) in plan.order.chunks(4).zip(&plan.token_dst) {
                let (r, c) = b[0];
                assert_eq!(b, [(r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)]);
                assert_eq!(dst as usize, r / 2 * (gw / 2) + c / 2);
            }
            // Every key range covers exactly the rows of the query's window.
            for (q, &(r, c)) in plan.order.iter().enumerate() {
                let w = &plan.window[q / 64 * 3..][..3];
                for (k, &(kr, kc)) in plan.order.iter().enumerate() {
                    let same = (r / 32, c / 32) == (kr / 32, kc / 32);
                    let visible = k / 64 >= w[0] as usize && k / 64 < w[1] as usize && k < w[2] as usize;
                    assert_eq!(same, visible, "{gh}x{gw} q {q} k {k}");
                }
            }
        }
    }

    #[test]
    fn position_taps() {
        // A 32 x 32 grid reads the table exactly, rows as rows.
        for (r, c) in [(0, 0), (3, 17), (31, 31)] {
            assert_eq!(pos_taps(r, c, 32, 32)[0], (r * 32 + c, 1.0));
        }
        // A finer grid loses weight at the border instead of renormalizing (zeros padding).
        let s: f32 = pos_taps(0, 64, 128, 128).iter().map(|t| t.1).sum();
        assert!((s - 0.625).abs() < 1e-6, "{s}");
    }

    #[test]
    fn prompt_expansion() {
        let g = |r: usize, c: usize| ImageGrid { gh: 2 * r, gw: 2 * c, hash: 0 };
        let (ids, pos) = expand_images(&[7, IMAGE_PATCH, IMAGE_PATCH, 8], &[g(1, 2), g(1, 1)]).unwrap();
        assert_eq!(ids, [7, IMAGE_START, IMAGE_PATCH, IMAGE_PATCH, IMAGE_END, IMAGE_START, IMAGE_PATCH, IMAGE_END, 8]);
        assert_eq!(pos, [2, 3, 6]);
        assert!(expand_images(&[7], &[g(1, 1)]).is_err());
    }

    #[test]
    fn rejects_bad_input() {
        for b in [&b""[..], b"hello", b"\x89PNG\r\n\x1a\nnope"] {
            assert!(probe_image(b, 4096).is_err() && prepare_image(b, 4096).is_err());
        }
        assert!(smart_resize(0, 10, 4096).is_err());
    }
}
