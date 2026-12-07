//! Engine side of image input (PLAN_NEXT §F.1; owner: vision agent V): a
//! child module of `engine.rs`, so the engine only gains a field, a load
//! option and three calls (`vision_chunk` / `vision_inject` in
//! `forward_body`, `vision_reset` in `reset`).
//!
//! Protocol: the caller queues preprocessed images ([`Qwen4Engine::queue_images`];
//! kept across `reset`, Inkling's pending-image lesson) and feeds token ids
//! in which each image is a run of exactly `grid.tokens()` `<|image_pad|>`
//! ids ([`expand_image_pads`]). The first chunk that reaches a run's first
//! pad pops the next queued image, encodes it (`VisionEncoder`), and the
//! chunks covering the run overwrite those rows' embeddings (all 4 residual
//! streams) with its features; ids stay 248056, so PLE / engram hash the pad
//! id as transformers does.
//!
//! M-RoPE (transformers `get_rope_index`): an image starting at cache slot s
//! gets rotary (T, H, W) = (q, q + row, q + col) with q = s + delta (the text
//! position at s); text after it resumes at q + max(rows, cols). The engine
//! keeps `img_end` (slot after the last image) and `delta` (text rotary
//! position − slot past it) in `StepParams` words 18 / 19 and the (T, H, W)
//! of every slot below `img_end` in `QsaScratch::rope` (`qsa::mrope_posf`).
//! Text-only runs keep both words 0: the plain RoPE, bit for bit. Decode
//! after an image reads the words from the device `StepParams`, so the
//! captured graphs need nothing new. The MTP layer gets the same words
//! (`Mtp::mrope`).

use super::{Qwen4Engine, Resume};
use crate::qwen4::config::RESID;
use crate::qwen4::qsa::MROPE_AXES;
use crate::qwen4::vision::{IMAGE_PAD, ImageGrid, PreparedImage, image_positions};
use crate::qwen4::vision_encoder::{OUT_HIDDEN, VisionEncoder};
use crate::qwen4::dptr;
use anyhow::{Result, anyhow, bail, ensure};
use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// Default largest image in LM tokens (`--image-max-tokens`): 1024 tokens
/// = 1 Mpixel (1024 x 1024 after `smart_resize`).
pub const VISION_TOKENS_DEFAULT: usize = 1024;

/// An image in (or being fed into) the caches.
#[derive(Clone, Debug)]
pub struct ImageSpan {
    /// First cache slot of its pad run.
    pub start: usize,
    pub grid: ImageGrid,
    /// (`img_end`, `delta`) after it (a snapshot restore truncates to them).
    after: (usize, i64),
    /// Features `[tokens, 2048]` f32 until the chunks covering the run (and
    /// their MTP rows) are done.
    feat: Option<Arc<Vec<f32>>>,
}

/// A queued image: preprocessed, or the encoded file (decoded when its
/// run is fed, so an image the caches already hold is never decoded).
enum Source {
    Prepared(PreparedImage),
    Encoded(Arc<Vec<u8>>),
}

struct Queued {
    grid: ImageGrid,
    /// Slot of its pad run (`set_prompt_images`), or `None` (next run).
    start: Option<usize>,
    src: Source,
}

impl ImageSpan {
    pub fn end(&self) -> usize {
        self.start + self.grid.tokens()
    }
}

pub(super) struct VisionState {
    enc: VisionEncoder,
    pending: VecDeque<Queued>,
    /// The current prompt's images by run start (`set_prompt_images`), for
    /// the resume check.
    prompt: Vec<(usize, ImageGrid)>,
    spans: Vec<ImageSpan>,
    /// Slot after the last image (0 = none) and text rotary position −
    /// slot for slots `>= img_end`.
    img_end: usize,
    delta: i64,
    /// Encode wall time of the last image (ms).
    pub(super) last_encode_ms: f64,
}

pub(super) fn load(model_dir: &Path, stream: &Arc<cutile::cuda_core::Stream>, max_tokens: usize) -> Result<Option<VisionState>> {
    if max_tokens == 0 {
        return Ok(None);
    }
    let t0 = Instant::now();
    let enc = VisionEncoder::load(model_dir, stream, max_tokens)?;
    eprintln!(
        "qwen4: vision tower loaded in {:.1}s ({:.2} GiB incl. activations for {max_tokens}-token images)",
        t0.elapsed().as_secs_f64(),
        VisionEncoder::bytes(max_tokens) as f64 / (1u64 << 30) as f64
    );
    Ok(Some(VisionState {
        enc,
        pending: VecDeque::new(),
        prompt: Vec::new(),
        spans: Vec::new(),
        img_end: 0,
        delta: 0,
        last_encode_ms: 0.0,
    }))
}

/// Replaces each `<|image_pad|>` of `ids` by `grids[i].tokens()` pads (the
/// processor's expansion of a rendered image placeholder), in order.
pub fn expand_image_pads(ids: &[u32], grids: &[ImageGrid]) -> Result<Vec<u32>> {
    let n = ids.iter().filter(|&&t| t == IMAGE_PAD).count();
    ensure!(n == grids.len(), "prompt has {n} image placeholders for {} images", grids.len());
    let mut out = Vec::with_capacity(ids.len() + grids.iter().map(|g| g.tokens()).sum::<usize>());
    let mut g = grids.iter();
    for &t in ids {
        if t == IMAGE_PAD {
            let k = g.next().expect("counted above").tokens();
            out.extend(std::iter::repeat_n(IMAGE_PAD, k));
        } else {
            out.push(t);
        }
    }
    Ok(out)
}

/// Starts of the pad runs of `ids` with their lengths.
pub fn pad_runs(ids: &[u32]) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    let mut i = 0;
    while i < ids.len() {
        if ids[i] == IMAGE_PAD {
            let s = i;
            while i < ids.len() && ids[i] == IMAGE_PAD {
                i += 1;
            }
            v.push((s, i - s));
        } else {
            i += 1;
        }
    }
    v
}

impl Qwen4Engine {
    /// Whether the vision tower is loaded (`LoadOpts::vision_tokens > 0`).
    pub fn vision_enabled(&self) -> bool {
        self.vision.is_some()
    }

    /// Largest image (LM tokens) the encoder takes.
    pub fn vision_max_tokens(&self) -> Option<usize> {
        self.vision.as_ref().map(|v| v.enc.max_tokens())
    }

    /// Queues images for the next pad runs fed (in order). Survives
    /// `reset` (callers queue, then `generate*` resets and feeds).
    pub fn queue_images(&mut self, images: Vec<PreparedImage>) -> Result<()> {
        let v = self.vision.as_mut().ok_or_else(|| anyhow!("image input needs the vision tower (--image / server vision)"))?;
        for im in &images {
            ensure!(
                im.grid.tokens() <= v.enc.max_tokens(),
                "image of {} tokens exceeds the vision max of {}",
                im.grid.tokens(),
                v.enc.max_tokens()
            );
        }
        v.pending.extend(images.into_iter().map(|im| Queued { grid: im.grid, start: None, src: Source::Prepared(im) }));
        Ok(())
    }

    /// Compiles the encoder's kernels for every shape class an image can
    /// hit. Tensor shapes carry divisibility hints (up to 16) and patches =
    /// 4 x tokens, so the token count's class picks a JIT variant: a 7x11
    /// image after a warmup on 8x8 only stalled 1.7 s on its first encode.
    /// One synthetic image per class (1, 2, 4, 8, 16), encoder only.
    pub fn warm_vision_encoder(&mut self) -> Result<()> {
        use crate::qwen4::vision::{FACTOR, max_pixels_for, prepare_image};
        let Some(v) = self.vision.as_ref() else { return Ok(()) };
        let max = v.enc.max_tokens();
        for (rows, cols) in [(7usize, 11usize), (7, 10), (7, 12), (8, 9), (8, 8)] {
            if rows * cols > max {
                continue;
            }
            let (h, w) = ((rows * FACTOR) as u32, (cols * FACTOR) as u32);
            let mut png = Vec::new();
            image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(w, h, |x, y| image::Rgb([(x % 251) as u8, (y % 241) as u8, 90])))
                .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)?;
            let img = prepare_image(&png, max_pixels_for(max))?;
            ensure!(img.grid.tokens() == rows * cols, "warm image grid {}x{} != {rows}x{cols}", img.grid.rows(), img.grid.cols());
            v.enc.encode(&img)?;
        }
        Ok(())
    }

    /// Drops queued images not fed yet.
    pub fn clear_pending_images(&mut self) {
        if let Some(v) = self.vision.as_mut() {
            v.pending.clear();
            v.prompt.clear();
        }
    }

    /// The images of prompt `ids` (grid from the header + encoded file), in
    /// `<|image_pad|>` run order, replacing any queued ones. With
    /// [`Self::prefill_prompt`]: the resume point only keeps cached images
    /// that are the prompt's (same slot, bytes and grid) and never splits
    /// one, and the images before it are skipped (not decoded or encoded).
    pub fn set_prompt_images(&mut self, ids: &[u32], images: Vec<(ImageGrid, Arc<Vec<u8>>)>) -> Result<()> {
        let v = self.vision.as_mut().ok_or_else(|| anyhow!("image input needs the vision tower"))?;
        let runs = pad_runs(ids);
        ensure!(runs.len() == images.len(), "prompt has {} image placeholder runs for {} images", runs.len(), images.len());
        v.pending.clear();
        v.prompt.clear();
        for ((s, n), (g, bytes)) in runs.into_iter().zip(images) {
            ensure!(n == g.tokens(), "image at token {s}: {n} placeholders, its grid needs {}", g.tokens());
            ensure!(n <= v.enc.max_tokens(), "image of {n} tokens exceeds the vision max of {}", v.enc.max_tokens());
            v.prompt.push((s, g));
            v.pending.push_back(Queued { grid: g, start: Some(s), src: Source::Encoded(bytes) });
        }
        Ok(())
    }

    /// `resume` (token-level, `plan_resume`) limited by the images: cached
    /// images must be the prompt's at the same slot (`set_prompt_images`;
    /// unknown = different), the point must not fall inside an image, and a
    /// restore never lands inside one.
    pub(super) fn vision_clamp_resume(&self, ids: &[u32], resume: Resume, snaps: &[usize]) -> Resume {
        let Some(v) = self.vision.as_ref() else { return resume };
        if v.spans.is_empty() && v.prompt.is_empty() {
            return resume;
        }
        let lcp = self.history.iter().zip(ids).take_while(|(a, b)| a == b).count();
        let mut cap = lcp;
        for s in &v.spans {
            if s.start >= lcp {
                break;
            }
            let same = v.prompt.iter().any(|&(p, g)| p == s.start && g.hash == s.grid.hash && g.tokens() == s.grid.tokens());
            if !same || lcp < s.end() {
                cap = cap.min(s.start);
            }
        }
        // The prompt's own runs: never resume inside one.
        for &(p, g) in &v.prompt {
            if p < cap && cap < p + g.tokens() {
                cap = p;
            }
        }
        let inside = |q: usize| v.spans.iter().any(|s| s.start < q && q < s.end());
        if resume.cached() <= cap && !inside(resume.cached()) {
            return resume;
        }
        match snaps.iter().copied().filter(|&p| p > 0 && p <= cap && !inside(p)).max() {
            Some(p) => Resume::Restore(p),
            None => Resume::Reset,
        }
    }

    /// After the resume point `cached` is set: drops the queued images whose
    /// runs it already holds.
    pub(super) fn vision_skip_cached(&mut self, cached: usize) {
        if let Some(v) = self.vision.as_mut() {
            v.pending.retain(|q| q.start.is_none_or(|s| s >= cached));
        }
    }

    /// After a snapshot restore to `pos`: the images before it and the
    /// M-RoPE words as they were there. The table rows below `img_end` are
    /// still the restored history's (snapshots form a chain on the cached
    /// tokens; a reset drops them all).
    pub(super) fn vision_truncate(&mut self, pos: usize) {
        let Some(v) = self.vision.as_mut() else { return };
        v.spans.retain(|s| s.start < pos);
        if v.spans.last().is_some_and(|s| s.end() > pos) {
            eprintln!("qwen4: snapshot restore at {pos} inside an image; its remaining rows cannot be fed");
        }
        (v.img_end, v.delta) = v.spans.last().map_or((0, 0), |s| s.after);
        let (e, d) = (v.img_end, v.delta);
        self.set_mrope_words(e, d);
    }

    /// Images in the caches (slot order).
    pub fn image_spans(&self) -> &[ImageSpan] {
        self.vision.as_ref().map_or(&[], |v| &v.spans)
    }

    /// Encode time of the last image (ms).
    pub fn vision_last_encode_ms(&self) -> f64 {
        self.vision.as_ref().map_or(0.0, |v| v.last_encode_ms)
    }

    pub(super) fn vision_reset(&mut self) {
        if let Some(v) = self.vision.as_mut() {
            v.spans.clear();
            // `pending` / `prompt` stay: callers queue, then reset + feed.
            v.img_end = 0;
            v.delta = 0;
        }
        self.set_mrope_words(0, 0);
    }

    fn set_mrope_words(&mut self, img_end: usize, delta: i64) {
        self.step.host.img_end = img_end as i32;
        self.step.host.rope_delta = delta as i32;
        if let Some(st) = self.mtp.as_mut() {
            st.mtp.mrope = [img_end as i32, delta as i32];
        }
    }

    /// Before a chunk of `t` rows at `pos0` (ids in `host.ids`): starts the
    /// images whose pad runs begin in it (encode, rope table, words).
    pub(super) fn vision_chunk(&mut self, pos0: usize, t: usize) -> Result<()> {
        let ids: Vec<u32> = self.host.ids.as_slice()[..t].iter().map(|&i| i as u32).collect();
        if let Some(v) = self.vision.as_mut() {
            // Runs fed by earlier chunks (MTP rows included): drop their features.
            for s in v.spans.iter_mut().rev().take_while(|s| s.feat.is_some()) {
                if s.end() <= pos0 {
                    s.feat = None;
                }
            }
        }
        if self.vision.is_none() || !ids.contains(&IMAGE_PAD) {
            if let Some(v) = self.vision.as_ref() {
                // A run left incomplete by the previous chunk must go on.
                if let Some(s) = v.spans.last() {
                    ensure!(s.end() <= pos0, "image at slot {} ({} tokens) cut short at {pos0}", s.start, s.grid.tokens());
                }
            }
            return Ok(());
        }
        let v = self.vision.as_mut().expect("checked");
        let mut i = 0;
        // A run continuing from the previous chunk.
        if let Some(s) = v.spans.last() {
            if s.end() > pos0 {
                let left = s.end() - pos0;
                let k = ids.iter().take_while(|&&x| x == IMAGE_PAD).count();
                ensure!(k >= left.min(t), "image at slot {} cut short at {}", s.start, pos0 + k);
                i = left.min(t);
            }
        }
        let (mut img_end, mut delta) = (v.img_end, v.delta);
        let mut table: Vec<i32> = Vec::new();
        let mut table0 = img_end;
        while i < t {
            if ids[i] != IMAGE_PAD {
                i += 1;
                continue;
            }
            let start = pos0 + i;
            let q = v.pending.pop_front().ok_or_else(|| anyhow!("image placeholder at slot {start} without a queued image"))?;
            ensure!(q.start.is_none_or(|s| s == start), "queued image for slot {:?} met a placeholder run at {start}", q.start);
            let img = match q.src {
                Source::Prepared(im) => im,
                Source::Encoded(bytes) => {
                    let im = crate::qwen4::vision::prepare_image(&bytes, crate::qwen4::vision::max_pixels_for(v.enc.max_tokens()))?;
                    ensure!(im.grid == q.grid, "image decoded to grid {:?}, its header said {:?}", im.grid, q.grid);
                    im
                }
            };
            let n = img.grid.tokens();
            let k = ids[i..].iter().take_while(|&&x| x == IMAGE_PAD).count();
            ensure!(
                k == n || (k < n && i + k == t),
                "image at slot {start} has {k} placeholder tokens, its grid {}x{} needs {n}",
                img.grid.rows(),
                img.grid.cols()
            );
            let t0 = Instant::now();
            let feat = v.enc.encode(&img)?;
            v.last_encode_ms = t0.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "qwen4: image at slot {start} ({}x{} tokens) encoded in {:.1} ms",
                img.grid.rows(),
                img.grid.cols(),
                v.last_encode_ms
            );
            debug_assert_eq!(feat.len(), n * OUT_HIDDEN);
            // Text slots since the last image, then the image's (T, H, W).
            if table.is_empty() {
                table0 = img_end;
            }
            for s in img_end..start {
                let p = (s as i64 + delta) as i32;
                table.extend_from_slice(&[p, p, p, 0]);
            }
            let q = start as i64 + delta;
            for [pt, ph, pw] in image_positions(&img.grid, q) {
                table.extend_from_slice(&[pt, ph, pw, 0]);
            }
            img_end = start + n;
            delta = q + img.grid.rows().max(img.grid.cols()) as i64 - img_end as i64;
            v.spans.push(ImageSpan { start, grid: img.grid, after: (img_end, delta), feat: Some(Arc::new(feat)) });
            i += k;
        }
        if !table.is_empty() {
            ensure!(img_end <= self.max_seq, "image past max_seq");
            // SAFETY: the table holds MROPE_AXES + 4 * max_seq words
            // (`enable_mrope`); pageable source staged before return.
            unsafe {
                cutile::cuda_core::memcpy_htod_async(
                    dptr(&self.sc.qsa.rope) + ((MROPE_AXES + 4 * table0) * 4) as u64,
                    table.as_ptr(),
                    table.len(),
                    &self.stream,
                )
            }
            .map_err(|e| anyhow!("M-RoPE table H2D failed: {e:?}"))?;
            let v = self.vision.as_mut().expect("checked");
            (v.img_end, v.delta) = (img_end, delta);
            self.set_mrope_words(img_end, delta);
        }
        Ok(())
    }

    /// After `embed_rows` of a chunk at `pos0`: the image feature rows of
    /// the chunk into all 4 streams of `b.x[0]`.
    pub(super) fn vision_inject(&mut self, pos0: usize, t: usize) -> Result<()> {
        let Some(v) = self.vision.as_mut() else { return Ok(()) };
        let x = dptr(&self.b.x[0]);
        for s in v.spans.iter_mut().rev() {
            if s.end() <= pos0 {
                break;
            }
            let (a, b) = (s.start.max(pos0), s.end().min(pos0 + t));
            if a >= b {
                continue;
            }
            let feat = s.feat.as_ref().ok_or_else(|| anyhow!("image at slot {} has no features", s.start))?;
            for st in 0..4 {
                // SAFETY: rows a..b of the chunk lie inside `b.x[0]`
                // `[t_max, RESID]`; the source rows inside `feat`. Pageable
                // source: staged before return.
                unsafe {
                    copy_2d_h2d(
                        x + (((a - pos0) * RESID + st * OUT_HIDDEN) * 4) as u64,
                        RESID * 4,
                        feat[(a - s.start) * OUT_HIDDEN..].as_ptr() as *const u8,
                        OUT_HIDDEN * 4,
                        OUT_HIDDEN * 4,
                        b - a,
                        &self.stream,
                    )?
                };
            }
        }
        Ok(())
    }
}

/// The MTP rows of an extend at `r0` (`n` rows; row j pairs `H_{r0 + j}`
/// with token `r0 + j + 1`) whose next token is an image pad take that
/// pad's feature as their embedding input, as vLLM / SGLang feed the draft
/// layer the multimodal embeddings (TODO.md "V2"). Uploads those feature
/// rows into the same rows of `y` (`[t_max, 2048]` f32, unused between the
/// trunk's last layer and the MTP's `fc_embedding`) and returns the row
/// ranges (`Mtp::feat_rows`). `GROUT_QWEN4_MTP_IMAGE_FEAT=0`: the pad
/// embedding instead (the old behavior).
pub(super) fn mtp_feature_rows(
    v: Option<&mut VisionState>,
    stream: &Arc<cutile::cuda_core::Stream>,
    y: &cutile::tensor::Tensor<f32>,
    r0: usize,
    n: usize,
) -> Result<Vec<(usize, usize)>> {
    let Some(v) = v else { return Ok(Vec::new()) };
    if std::env::var("GROUT_QWEN4_MTP_IMAGE_FEAT").is_ok_and(|x| x == "0") {
        return Ok(Vec::new());
    }
    let (lo, hi) = (r0 + 1, r0 + 1 + n);
    let mut out = Vec::new();
    for s in v.spans.iter().rev() {
        if s.end() <= lo {
            break;
        }
        let (a, b) = (s.start.max(lo), s.end().min(hi));
        if a >= b {
            continue;
        }
        let feat = s.feat.as_ref().ok_or_else(|| anyhow!("image at slot {}: features dropped before its MTP rows", s.start))?;
        ensure!((b - lo) * OUT_HIDDEN <= y.shape().iter().map(|&d| d as usize).product::<usize>(), "mtp feature rows past y");
        // SAFETY: rows a - lo..b - lo of `y`, rows a - start..b - start of
        // `feat`; pageable source, staged before return.
        unsafe {
            cutile::cuda_core::memcpy_htod_async(
                dptr(y) + ((a - lo) * OUT_HIDDEN * 4) as u64,
                feat[(a - s.start) * OUT_HIDDEN..].as_ptr(),
                (b - a) * OUT_HIDDEN,
                stream,
            )
        }
        .map_err(|e| anyhow!("MTP feature rows H2D failed: {e:?}"))?;
        out.push((a - lo, b - lo));
    }
    Ok(out)
}

/// `height` rows of `width` bytes from pageable host memory (`spitch`
/// apart) to device memory (`dpitch` apart), stream-ordered.
///
/// SAFETY: both ranges valid; the source is staged before return.
unsafe fn copy_2d_h2d(
    dst: u64,
    dpitch: usize,
    src: *const u8,
    spitch: usize,
    width: usize,
    height: usize,
    stream: &cutile::cuda_core::Stream,
) -> Result<()> {
    use cudarc::driver::sys as cs;
    let p = cs::CUDA_MEMCPY2D {
        srcXInBytes: 0,
        srcY: 0,
        srcMemoryType: cs::CUmemorytype::CU_MEMORYTYPE_HOST,
        srcHost: src as *const std::ffi::c_void,
        srcDevice: 0,
        srcArray: std::ptr::null_mut(),
        srcPitch: spitch,
        dstXInBytes: 0,
        dstY: 0,
        dstMemoryType: cs::CUmemorytype::CU_MEMORYTYPE_DEVICE,
        dstHost: std::ptr::null_mut(),
        dstDevice: dst,
        dstArray: std::ptr::null_mut(),
        dstPitch: dpitch,
        WidthInBytes: width,
        Height: height,
    };
    let r = unsafe { cs::cuMemcpy2DAsync_v2(&p, stream.cu_stream() as cs::CUstream) };
    if r != cs::CUresult::CUDA_SUCCESS {
        bail!("image feature copy failed: {r:?}");
    }
    Ok(())
}
