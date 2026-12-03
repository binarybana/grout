//! Image handling for the server: data-URL parsing, preprocessing and the
//! expansion of the template's placeholder token into the image's LM tokens.
//!
//! The chat template emits ONE ` content` placeholder per image part; the
//! engine expands it into `rows * cols` copies (one per LM token). The
//! single-placeholder form is what the template renders and the golden
//! image check does by hand, so unifying it here is easy:
//! the expanded prompt is what the job feeds.

use base64::Engine;
use serde_json::Value as Json;

use crate::inkling::vision::{PreparedImage, prepare_image};
use crate::server::api::BadRequest;

/// The image placeholder token (` content`), the template's
/// `<|content_image_use_200054|>` id.
pub const IMAGE_TOKEN: u32 = 200054;

/// Max LM tokens one image contributes by default; the image is
/// downscaled to fit. pi's `inputLimits` raise its own side of the limit
/// (maxWidth/Height), so this is the server-side backstop. Override with
/// `GROUT_IMAGE_MAX_TOKENS`.
pub const MAX_IMAGE_TOKENS: usize = 1024;

/// The configured cap: `GROUT_IMAGE_MAX_TOKENS`, else [`MAX_IMAGE_TOKENS`].
pub fn max_image_tokens() -> usize {
    std::env::var("GROUT_IMAGE_MAX_TOKENS").ok().and_then(|v| v.parse().ok()).filter(|&n: &usize| n > 0).unwrap_or(MAX_IMAGE_TOKENS)
}

fn bad(msg: impl Into<String>) -> BadRequest {
    BadRequest(msg.into())
}

/// One image's plan for the job: the prepared image (CPU preprocessing,
/// done on the HTTP thread) plus where its expanded tokens landed in the
/// final ids.
pub struct ImagePlan {
    /// Position of the first expanded image token in the final ids.
    pub start: usize,
    /// The prepared image (rows/cols/hash + patches).
    pub prepared: PreparedImage,
}

impl ImagePlan {
    /// Expanded length in LM tokens (rows * cols).
    pub fn len(&self) -> usize {
        self.prepared.num_tokens()
    }
}

/// The expanded prompt and its per-image plans, aligned in placeholder
/// order.
pub struct ExpandedImages {
    pub ids: Vec<u32>,
    pub images: Vec<ImagePlan>,
}

/// Extracts one image's bytes from a content part. `part` must be an image
/// part; the URL is either `part.image_url` (string or `{"url": ...}`) or
/// `part.url` (string). Only `data:<mime>;base64,` URLs are supported.
fn image_url_of(part: &Json) -> Result<&str, BadRequest> {
    let ty = part.get("type").and_then(|t| t.as_str()).unwrap_or("");
    if !matches!(ty, "image_url" | "input_image" | "image") {
        return Err(bad(format!("content part type `{ty}` is not an image part")));
    }
    let img = part.get("image_url");
    let url = match img {
        Some(Json::String(s)) => Some(s.as_str()),
        Some(Json::Object(o)) => o.get("url").and_then(|u| u.as_str()),
        None => part.get("url").and_then(|u| u.as_str()),
        _ => None,
    };
    match url {
        Some(u) if !u.trim().is_empty() => Ok(u),
        _ => Err(bad("image part is missing its URL (`image_url` or `url`)")),
    }
}

/// Parses a `data:<mime>;base64,<payload>` URL. Anything else (including
/// http(s) URLs) is rejected with a 400 and a clear message.
pub fn parse_data_url(url: &str) -> Result<Vec<u8>, BadRequest> {
    let url = url.trim();
    let rest = url.strip_prefix("data:").ok_or_else(|| {
        bad(format!(
            "image URL must be a `data:<mime>;base64,...` URL (got `{url}`); http(s) URLs are not supported"
        ))
    })?;
    let Some((head, payload)) = rest.split_once(";base64,") else {
        return Err(bad("image URL must be `data:<mime>;base64,<data>` (base64 payload required)"));
    };
    if !head.starts_with("image/") {
        return Err(bad(format!("unsupported image MIME `{head}` (only image/* data URLs)")));
    }
    if payload.is_empty() {
        return Err(bad("image URL base64 payload is empty"));
    }
    base64::engine::general_purpose::STANDARD.decode(payload)
        .map_err(|e| bad(format!("image URL is not valid base64: {e}")))
}

/// Walks the messages in order and collects every image part's bytes.
/// Text parts are skipped; errors raise a 400.
pub fn collect_images(messages: &[Json]) -> Result<Vec<Vec<u8>>, BadRequest> {
    let mut out = Vec::new();
    for m in messages {
        let Some(parts) = m.get("content").and_then(|c| c.as_array()) else {
            continue;
        };
        for p in parts {
            let ty = p.get("type").and_then(|t| t.as_str()).unwrap_or("text");
            if !matches!(ty, "image_url" | "input_image" | "image") {
                continue;
            }
            let url = image_url_of(p)?;
            out.push(parse_data_url(url)?);
        }
    }
    Ok(out)
}

/// Preprocesses one image (downscale to fit `max_tokens`, pad, normalize).
/// The image is downscaled, so its token count can be smaller than the cap.
pub fn prepare(bytes: &[u8], max_tokens: usize) -> Result<PreparedImage, BadRequest> {
    prepare_image(bytes, max_tokens)
        .map_err(|e| bad(format!("image could not be prepared: {e:#}")))
}

/// Expands each `content` placeholder into `rows * cols` copies (one LM
/// token per LM token). The expanded ids and per-image plans are aligned:
/// `plans[i]` is the image for the i-th placeholder.
pub fn expand_images(ids: Vec<u32>, images: Vec<PreparedImage>) -> Result<ExpandedImages, BadRequest> {
    let placeholders: Vec<usize> = ids.iter().enumerate().filter_map(|(i, &t)| (t == IMAGE_TOKEN).then_some(i)).collect();
    if placeholders.len() != images.len() {
        return Err(bad(format!(
            "expected exactly one image placeholder per image ({} placeholder(s) for {} image(s))",
            placeholders.len(),
            images.len()
        )));
    }
    let total: usize = images.iter().map(|i| i.num_tokens()).sum();
    let mut expanded = Vec::with_capacity(ids.len().saturating_sub(placeholders.len()) + total);
    let mut plans = Vec::with_capacity(images.len());
    let mut prev = 0usize;
    for (pos, img) in placeholders.iter().zip(images) {
        expanded.extend_from_slice(&ids[prev..*pos]);
        let n = img.num_tokens();
        plans.push(ImagePlan { start: expanded.len(), prepared: img });
        expanded.extend(std::iter::repeat(IMAGE_TOKEN).take(n));
        prev = *pos + 1;
    }
    expanded.extend_from_slice(&ids[prev..]);
    Ok(ExpandedImages { ids: expanded, images: plans })
}

// --- tests ---

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inkling::vision::PreparedImage as PI;

    fn png_payload() -> (String, Vec<u8>) {
        let bytes = vec![0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
        let payload = base64::engine::general_purpose::STANDARD.encode(&bytes);
        (format!("data:image/png;base64,{payload}"), bytes)
    }

    #[test]
    fn data_url_parsing() {
        let (url, bytes) = png_payload();
        assert_eq!(parse_data_url(&url).unwrap(), bytes);
        assert!(parse_data_url("https://example.com/x.png").is_err());
        assert!(parse_data_url("data:text/html;base64,AAAA").is_err());
        assert!(parse_data_url("data:image/png;base64,").is_err());
        assert!(parse_data_url("data:image/png,AAAA").is_err());
        assert!(parse_data_url("data:image/png;base64,!!!").is_err());
    }

    #[test]
    fn collect_images_in_message_order() {
        let (url, bytes) = png_payload();
        let messages = vec![
            serde_json::json!({"role": "user", "content": [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": url}},
            ]}),
            serde_json::json!({"role": "user", "content": [
                {"type": "input_image", "image_url": url},
            ]}),
        ];
        let imgs = collect_images(&messages).unwrap();
        assert_eq!(imgs.len(), 2);
        assert_eq!(imgs[0], bytes);
        assert_eq!(imgs[1], bytes);

        let bad = vec![serde_json::json!({"role": "user", "content": [
            {"type": "image", "image_url": {"url": "https://x/y.png"}},
        ]})];
        assert!(collect_images(&bad).is_err());
    }

    fn make_prepared(rows: usize, cols: usize) -> PI {
        PI {
            rows,
            cols,
            patches: vec![cutile::core::f16::from_f32(0.0); rows * cols * 4 * 1200],
            hash: 42,
        }
    }

    #[test]
    fn expansion_records_start_and_len() {
        let imgs = vec![make_prepared(2, 3), make_prepared(1, 2)]; // 6 + 2 = 8 tokens
        let ids = vec![7u32, IMAGE_TOKEN, 11, IMAGE_TOKEN, 13];
        let out = expand_images(ids, imgs).unwrap();
        assert_eq!(
            out.ids,
            vec![7, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, 11, IMAGE_TOKEN, IMAGE_TOKEN, 13]
        );
        assert_eq!(out.images.len(), 2);
        assert_eq!(out.images[0].start, 1);
        assert_eq!(out.images[0].len(), 6);
        assert_eq!(out.images[1].start, 8);
        assert_eq!(out.images[1].len(), 2);
    }

    #[test]
    fn expansion_mismatch_errors() {
        let ids = vec![7u32, IMAGE_TOKEN, 8, IMAGE_TOKEN, 9];
        let err = expand_images(ids, vec![make_prepared(2, 3)]).err().unwrap();
        assert!(err.0.contains("placeholder"), "{err}");
        let ids = vec![7u32, IMAGE_TOKEN, 8, 9];
        let err = expand_images(ids, vec![make_prepared(2, 3), make_prepared(1, 2)]).err().unwrap();
        assert!(err.0.contains("placeholder"), "{err}");
    }
}
