//! Independent review of the Muse-Glimmer vision path (round 2, part two). Tests named `repro_*` fail on the reviewed
//! change on purpose: each states the behaviour the review asks for. Fixtures: `testdata/glimmer/vision_review`, made with
//! Pillow 12.3.0; `<file>.rgb` is Pillow's upright RGB (alpha on white), zlib compressed.

use anyhow::Result;
use cuda_core::CudaContext;
use cutile::cuda_core;
use flate2::{Compression, read::ZlibDecoder, write::ZlibEncoder};
use grout::glimmer::vision::{self, ImageGrid, MAX_IMAGE_TOKENS, PreparedImage};
use grout::glimmer::vision_encoder::VisionEncoder;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

const OUT: usize = 6656;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/glimmer/vision_review")
}

fn models() -> PathBuf {
    std::env::var_os("GROUT_HF_MODELS").map(PathBuf::from).unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../hf_models"))
}

fn crc32(parts: &[&[u8]]) -> u32 {
    let mut c = !0u32;
    for &b in parts.iter().copied().flatten() {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { c >> 1 ^ 0xEDB88320 } else { c >> 1 };
        }
    }
    !c
}

/// A PNG of `w` x `h` with all sample bytes `fill`; `rows` scan lines are present.
fn png(w: u32, h: u32, depth: u8, color: u8, line_bytes: usize, rows: usize, fill: u8) -> Vec<u8> {
    png_exif(w, h, depth, color, line_bytes, rows, fill, &[])
}

#[allow(clippy::too_many_arguments)]
fn png_exif(w: u32, h: u32, depth: u8, color: u8, line_bytes: usize, rows: usize, fill: u8, exif: &[u8]) -> Vec<u8> {
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut chunk = |t: &[u8], d: &[u8]| {
        out.extend((d.len() as u32).to_be_bytes());
        out.extend(t);
        out.extend(d);
        out.extend(crc32(&[t, d]).to_be_bytes());
    };
    let mut ihdr = [w.to_be_bytes(), h.to_be_bytes()].concat();
    ihdr.extend([depth, color, 0, 0, 0]);
    chunk(b"IHDR", &ihdr);
    if !exif.is_empty() {
        chunk(b"eXIf", exif);
    }
    let mut z = ZlibEncoder::new(Vec::new(), Compression::fast());
    let mut line = vec![fill; line_bytes + 1];
    line[0] = 0;
    for _ in 0..rows {
        z.write_all(&line).unwrap();
    }
    chunk(b"IDAT", &z.finish().unwrap());
    chunk(b"IEND", b"");
    out
}

/// Every aspect ratio an accepted image can have must respect the token cap the memory plan assumes.
#[test]
fn repro_token_cap_holds_for_extreme_aspect_ratios() {
    let mut bad = vec![];
    for (h, w) in [(1, 100_000_000), (100_000_000, 1), (1, 120_000), (28, 120_000), (10, 10_000_000), (1000, 100_000), (14, 60_000)] {
        for cap in [MAX_IMAGE_TOKENS, 64] {
            // Refusing the image respects the cap too.
            let Ok((r, c)) = vision::smart_resize(h, w, cap) else { continue };
            if r * c > cap {
                let g = ImageGrid { gh: 2 * r, gw: 2 * c, hash: 0 };
                let rgb = g.patches() * 588;
                bad.push(format!(
                    "{w}x{h}, cap {cap}: {} tokens; host {:.2} GB, device {:.2} GB",
                    r * c,
                    (rgb * 3) as f64 / 1e9,
                    (VisionEncoder::total_bytes(&[g]) - VisionEncoder::WEIGHT_BYTES) as f64 / 1e9
                ));
            }
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

/// The same through the header probe of a real file: a small file that every check accepts.
#[test]
fn repro_small_file_exceeds_the_token_cap() {
    let f = png(1_000_000, 1, 8, 0, 1_000_000, 1, 200);
    let g = vision::probe_image(&f, MAX_IMAGE_TOKENS);
    let t = g.as_ref().map(|g| g.tokens()).unwrap_or(0);
    println!("{} byte file: {t} tokens", f.len());
    assert!(t <= MAX_IMAGE_TOKENS, "{} byte file: {t} tokens, cap {MAX_IMAGE_TOKENS}", f.len());
}

/// Dense sweep of the sizes between: grid never over the cap unless the aspect ratio is beyond the cap itself.
#[test]
fn token_cap_holds_for_ordinary_aspect_ratios() {
    let mut x = 1u64;
    for _ in 0..300_000 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let (h, w) = ((x >> 40) as usize % 8000 + 1, (x >> 20) as usize % 8000 + 1);
        for cap in [4096, 1024, 100] {
            if h.max(w) / h.min(w) < cap / 4 {
                let (r, c) = vision::smart_resize(h, w, cap).unwrap();
                assert!(r > 0 && c > 0 && r * c <= cap, "{w}x{h} cap {cap}: {r}x{c}");
            }
        }
    }
}

fn status(key: &str) -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap();
    s.lines().find(|l| l.starts_with(key)).unwrap().split_whitespace().nth(1).unwrap().parse::<f64>().unwrap() / 1e6
}

/// Host memory of one accepted image. Run alone, one case per process (`BOMB=name`), under a memory cap.
#[test]
#[ignore = "allocates GBs; run alone under a memory cap with BOMB set"]
fn bomb_peak_memory() {
    let case = std::env::var("BOMB").unwrap();
    let f = match case.as_str() {
        "gray1" => png(10_000, 10_000, 1, 0, 1250, 10_000, 0x55),
        "rgb8" => png(10_000, 10_000, 8, 2, 30_000, 10_000, 9),
        "rgba16" => png(10_000, 10_000, 16, 6, 80_000, 10_000, 9),
        // EXIF orientation 6: the rotation holds two copies of the 8-byte pixels.
        "rgba16_exif6" => {
            let exif = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0";
            png_exif(10_000, 10_000, 16, 6, 80_000, 10_000, 9, exif)
        }
        "line" => png(100_000_000, 1, 1, 0, 12_500_000, 1, 0x55),
        "over" => png(10_001, 10_000, 8, 2, 30_003, 1, 9),
        "huge" => png(0x7fff_ffff, 0x7fff_ffff, 16, 6, 8, 1, 9),
        _ => panic!("unknown case"),
    };
    let base = status("VmHWM");
    let r = vision::decode_rgb(&f).map(|r| (r.1, r.2));
    println!("{case}: file {} bytes, decode_rgb {r:?}, peak {:.2} GB over {base:.2}", f.len(), status("VmHWM") - base);
}

/// Every odd format: the probe equals what is prepared, and the pixels are Pillow's.
#[test]
fn odd_formats_match_pillow() {
    let cases: serde_json::Value = serde_json::from_slice(&std::fs::read(fixtures().join("cases.json")).unwrap()).unwrap();
    let mut bad = vec![];
    for (name, v) in cases.as_object().unwrap() {
        let bytes = std::fs::read(fixtures().join(name)).unwrap();
        let mut want = vec![];
        ZlibDecoder::new(&std::fs::read(fixtures().join(format!("{name}.rgb"))).unwrap()[..]).read_to_end(&mut want).unwrap();
        for cap in [4096, 7, 1] {
            let g = vision::probe_image(&bytes, cap).unwrap();
            assert_eq!(vision::prepare_image(&bytes, cap).unwrap().grid, g, "{name} cap {cap}");
        }
        let (rgb, w, h) = vision::decode_rgb(&bytes).unwrap();
        let size = (w as u64, h as u64) == (v["w"].as_u64().unwrap(), v["h"].as_u64().unwrap());
        let d = rgb.iter().zip(&want).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        let mean = rgb.iter().zip(&want).map(|(a, b)| a.abs_diff(*b) as f64).sum::<f64>() / want.len() as f64;
        println!("{name:16} {:5} {w}x{h} size ok {size}, max diff {d}, mean {mean:.2}", v["mode"].as_str().unwrap());
        if name == "gray16.png" {
            // Pillow clips I;16 at 255 instead of scaling, so upstream sees a nearly white image. Scaling is the sane choice:
            // these samples are 257 x the 8-bit gray fixture's.
            let (g8, ..) = vision::decode_rgb(&std::fs::read(fixtures().join("gray_trns.png")).unwrap()).unwrap();
            let same = rgb.iter().zip(&g8).filter(|(a, b)| a == b).count();
            assert!(same * 100 > rgb.len() * 95, "{same} of {}", rgb.len());
            continue;
        }
        let lossy = name.ends_with(".jpg") || name == "lossy.webp";
        if !size || (if lossy { mean > 2.0 } else { d > 0 }) {
            bad.push(format!("{name}: {w}x{h}, max {d}, mean {mean:.2}"));
        }
    }
    assert!(bad.is_empty(), "differs from Pillow: {bad:#?}");
}

/// Truncated and bit-flipped files: an error or an image, never a panic; a prepared grid always equals the probe.
#[test]
fn damaged_files_never_panic() {
    let (mut ok, mut err, mut short) = (0, 0, std::collections::BTreeMap::<String, usize>::new());
    let mut x = 7u64;
    for e in std::fs::read_dir(fixtures()).unwrap() {
        let p = e.unwrap().path();
        let name = p.file_name().unwrap().to_str().unwrap().to_string();
        if name.ends_with(".rgb") || name.ends_with(".json") || name == "rgb16.png" {
            continue;
        }
        let full = std::fs::read(&p).unwrap();
        let mut check = |b: &[u8], cut: bool| {
            let (a, b) = (vision::probe_image(b, 64), vision::prepare_image(b, 64));
            match b {
                Ok(b) => {
                    assert_eq!(a.unwrap(), b.grid, "{name}");
                    ok += 1;
                    if cut {
                        *short.entry(name.rsplit('.').next().unwrap().into()).or_default() += 1;
                    }
                }
                Err(_) => err += 1,
            }
        };
        for i in 0..40 {
            check(&full[..full.len() * i / 40], true);
        }
        for _ in 0..150 {
            let mut b = full.clone();
            for _ in 0..3 {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let at = if x >> 63 == 0 { (x >> 33) as usize % 64.min(b.len()) } else { (x >> 33) as usize % b.len() };
                b[at] ^= 1 << (x >> 20 & 7);
            }
            check(&b, false);
        }
    }
    println!("{ok} decoded, {err} errors; truncated files accepted: {short:?}");
}

/// A JPEG cut in half is refused by Pillow ("image file is truncated"); here the missing part becomes flat colour and the
/// model describes it as if it were the picture.
#[test]
fn repro_truncated_jpeg_is_an_error() {
    for name in ["rgb444.jpg", "progressive.jpg", "cmyk.jpg"] {
        let full = std::fs::read(fixtures().join(name)).unwrap();
        for pct in [75, 50] {
            let r = vision::decode_rgb(&full[..full.len() * pct / 100]);
            assert!(r.is_err(), "{name} cut to {pct}% is accepted");
        }
    }
    let photo = std::fs::read(fixtures().join("../vision/photo.jpg")).unwrap();
    assert!(vision::prepare_image(&photo[..photo.len() / 2], 4096).is_err());
}

#[test]
fn zero_sizes_are_errors() {
    for (w, h) in [(0, 0), (0, 5), (5, 0)] {
        assert!(vision::probe_image(&png(w, h, 8, 2, 15, 5, 1), 4096).is_err());
    }
    assert!(vision::probe_image(&png(5, 5, 8, 2, 15, 5, 1), 0).is_err());
    let mut gif = std::fs::read(fixtures().join("static.gif")).unwrap();
    gif[6..10].fill(0);
    assert!(vision::prepare_image(&gif, 4096).is_err());
}

fn encoder() -> Result<(VisionEncoder, std::sync::Arc<cuda_core::CudaStream>)> {
    let s = CudaContext::new(0).map_err(|e| anyhow::anyhow!("{e:?}"))?.new_stream().map_err(|e| anyhow::anyhow!("{e:?}"))?;
    Ok((VisionEncoder::load(&models().join("muse_glimmer_1_5_nvfp4"), &s)?, s))
}

/// Writes the raw stages of `REVIEW_IMAGE` (comma list, reference pixels) to `REVIEW_OUT` for comparison with the dumps.
#[test]
#[ignore = "writes files for the analysis of the layer-49 error"]
fn export_stages() -> Result<()> {
    let (enc, _s) = encoder()?;
    let out = PathBuf::from(std::env::var("REVIEW_OUT")?);
    for name in std::env::var("REVIEW_IMAGE")?.split(',') {
        let b = std::fs::read(models().join(format!("muse_glimmer_ref/vision/{name}.safetensors")))?;
        let st = safetensors::SafeTensors::deserialize(&b)?;
        let g: Vec<usize> = st.tensor("grid")?.data().chunks(8).map(|c| i64::from_le_bytes(c.try_into().unwrap()) as usize).collect();
        let grid = ImageGrid { gh: g[0], gw: g[1], hash: 0 };
        let img = PreparedImage { grid, patches: vision::patchify(st.tensor("rgb")?.data(), &grid) };
        let (feat, d) = enc.encode_dump(&img)?;
        for (i, s) in d.stages.iter().enumerate().map(|(i, s)| (i.to_string(), s)).chain([("feat".into(), &feat)]) {
            std::fs::write(out.join(format!("{name}.{i}.f32")), s.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        }
    }
    Ok(())
}

/// Device memory returns after encodes, after an encode that fails, and after dropping the tower; a failed encode does not
/// disturb the next one.
#[test]
#[ignore = "GPU, real weights"]
fn memory_returns_after_encode_error_and_drop() -> Result<()> {
    let free = |s: &std::sync::Arc<cuda_core::CudaStream>| -> i64 {
        s.synchronize().unwrap();
        let o = std::process::Command::new("nvidia-smi").args(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]).output().unwrap();
        let me = std::process::id().to_string();
        String::from_utf8(o.stdout).unwrap().lines().filter_map(|l| l.split_once(", ")).find(|l| l.0 == me).map_or(0, |l| l.1.trim().parse().unwrap())
    };
    // cuTile frees on a worker thread, so a reading right after a drop can still hold the memory.
    let settled = |s: &_| {
        std::thread::sleep(std::time::Duration::from_millis(500));
        free(s)
    };
    let (enc, s) = encoder()?;
    let img = |n: &str| vision::prepare_image(&std::fs::read(fixtures().join("..").join("vision").join(n)).unwrap(), 4096).unwrap();
    let (a, b) = (img("wide.png"), img("square.png"));
    let want = enc.encode(&a)?;
    let mut broken = b.clone();
    broken.patches.truncate(64);
    let round = |n: usize| -> Result<i64> {
        for _ in 0..n {
            assert!(enc.encode_all(&[a.clone(), broken.clone()]).is_err());
            assert_eq!(enc.encode(&a)?, want, "encode after an error differs");
            enc.encode_all(&[a.clone(), b.clone(), a.clone()])?;
        }
        Ok(settled(&s))
    };
    let first = settled(&s);
    let loaded = round(1)?; // every kernel and allocation size of the loop seen once
    let after = round(12)?;
    let both = enc.encode_all(&[a.clone(), b.clone(), a.clone()])?;
    let host = enc.to_host(&both)?;
    let n = a.grid.tokens() * OUT;
    assert_eq!(&host[..n], &want[..]);
    assert_eq!(&host[host.len() - n..], &want[..]);
    assert_eq!(&host[n..host.len() - n], &enc.encode(&b)?[..]);
    drop((both, enc));
    let at_once = free(&s);
    let gone = settled(&s);
    let mut reloads = vec![];
    for _ in 0..3 {
        let enc = VisionEncoder::load(&models().join("muse_glimmer_1_5_nvfp4"), &s)?;
        assert_eq!(enc.encode(&a)?, want, "encode after a reload differs");
        drop(enc);
        reloads.push(settled(&s));
    }
    println!(
        "device MiB: after one encode {first}, after one round {loaded}, after 12 more (12 errors) {after}; tower dropped: \
         at once {at_once}, 0.5 s later {gone}; after three more loads and drops {reloads:?}"
    );
    assert!(after <= loaded + 2 && gone + 1600 <= loaded && reloads.iter().all(|&r| r <= gone + 2));
    Ok(())
}
