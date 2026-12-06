//! `qwen4::weights` against the checkpoint read on the host: every device
//! tensor of layers 0-3 (GDN, PLE, QSA) and of the head is copied back and
//! compared bit for bit with a host conversion of the safetensors bytes
//! (`quantize_q8_0`, `f16::from_f32`, +1 folding, lag-major convs, fused and
//! interleaved row layouts, NVFP4 expert assembly).
//!
//! ```text
//! gpu-run -m "qwen4 load_layer test" -M 8 -- <qwen4_load binary> --test-threads 1
//! # full model (~20 GiB VRAM; reports time and memory):
//! gpu-run -m "qwen4 full load" -M <avail-3> -- <qwen4_load binary> --ignored full_load --nocapture
//! ```

use anyhow::{Context, Result, anyhow};
use cutile::core::{bf16, f16};
use cutile::cuda_core::{Context as CuContext, Stream};
use cutile::tensor::Tensor;
use grout::inkling::weights::{Q8Weight, quantize_q8_0};
use grout::qwen4::config::*;
use grout::qwen4::weights::{self, HcWeights, Mixer};
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::SafeTensors;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const P: &str = "model.language_model";

fn model_dir() -> Option<PathBuf> {
    let d = PathBuf::from(
        std::env::var("GROUT_QWEN4_MODEL").unwrap_or_else(|_| "/home/jason/src/hf_models/qwen4_35b_a3b_nvfp4".into()),
    );
    if d.join("model.safetensors.index.json").exists() {
        Some(d)
    } else {
        eprintln!("skipping: no checkpoint at {}", d.display());
        None
    }
}

fn gpu() -> Option<Arc<Stream>> {
    match CuContext::device_count() {
        Ok(n) if n > 0 => Some(CuContext::new(0).ok()?.new_stream().ok()?),
        _ => {
            eprintln!("skipping: no CUDA device");
            None
        }
    }
}

/// Raw tensor bytes by name, from mmaps (independent of the loader).
struct Ck {
    maps: Vec<Mmap>,
    loc: HashMap<String, (usize, usize, usize)>,
}

impl Ck {
    fn open(dir: &Path) -> Result<Self> {
        let index: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("model.safetensors.index.json"))?)?;
        let mut files: Vec<String> =
            index["weight_map"].as_object().context("weight_map")?.values().map(|v| v.as_str().unwrap().into()).collect();
        files.sort();
        files.dedup();
        let mut maps = Vec::new();
        let mut loc = HashMap::new();
        for (i, f) in files.iter().enumerate() {
            let m = unsafe { Mmap::map(&std::fs::File::open(dir.join(f))?)? };
            {
                let st = SafeTensors::deserialize(&m)?;
                for (n, v) in st.tensors() {
                    let off = v.data().as_ptr() as usize - m.as_ptr() as usize;
                    loc.insert(n, (i, off, v.data().len()));
                }
            }
            maps.push(m);
        }
        Ok(Self { maps, loc })
    }

    fn bytes(&self, name: &str) -> &[u8] {
        let (i, off, len) = *self.loc.get(name).unwrap_or_else(|| panic!("no tensor {name}"));
        &self.maps[i][off..off + len]
    }

    fn f32(&self, name: &str) -> Vec<f32> {
        self.bytes(name).par_chunks_exact(2).map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32()).collect()
    }

    fn f32_scalar(&self, name: &str) -> f32 {
        f32::from_le_bytes(self.bytes(name)[..4].try_into().unwrap())
    }
}

fn d2h<T: cutile::DType>(s: &Arc<Stream>, t: &Tensor<T>) -> Result<Vec<u8>> {
    let n = t.shape().iter().map(|&d| d as usize).product::<usize>() * size_of::<T>();
    let mut host = vec![0u8; n];
    unsafe { cutile::cuda_core::memcpy_dtoh_async(host.as_mut_ptr(), t.device_pointer().cu_deviceptr(), n, s) }
        .map_err(|e| anyhow!("D2H: {e:?}"))?;
    s.synchronize().map_err(|e| anyhow!("sync: {e:?}"))?;
    Ok(host)
}

fn as_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| f16::from_f32(x).to_le_bytes()).collect()
}

/// Q8_0 of row-stacked parts (None = zero rows), as `(q bytes, s bytes)`.
fn host_q8(parts: &[Option<Vec<f32>>], rows_each: &[usize], cols: usize) -> (Vec<u8>, Vec<u8>) {
    let (mut q, mut s) = (Vec::new(), Vec::new());
    for (p, &rows) in parts.iter().zip(rows_each) {
        match p {
            Some(v) => {
                assert_eq!(v.len(), rows * cols);
                let (qq, ss) = quantize_q8_0(v, cols);
                q.extend(qq.iter().map(|&x| x as u8));
                s.extend(ss.iter().flat_map(|h| h.to_le_bytes()));
            }
            None => {
                q.extend(std::iter::repeat_n(0u8, rows * cols));
                s.extend(std::iter::repeat_n(0u8, rows * cols / 32 * 2));
            }
        }
    }
    (q, s)
}

fn check_q8(s: &Arc<Stream>, what: &str, w: &Q8Weight, want: (Vec<u8>, Vec<u8>)) -> Result<()> {
    let (q, sc) = (d2h(s, &w.q)?, d2h(s, &w.s)?);
    assert_eq!(q.len(), want.0.len(), "{what}: q size");
    assert!(q == want.0, "{what}: Q8_0 codes differ from host quantize_q8_0");
    assert!(sc == want.1, "{what}: Q8_0 scales differ from host quantize_q8_0");
    Ok(())
}

fn check_f32(s: &Arc<Stream>, what: &str, t: &Tensor<f32>, want: &[f32]) -> Result<()> {
    let got = as_f32(&d2h(s, t)?);
    assert!(got.len() == want.len() && got.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits()), "{what}: f32 differs");
    Ok(())
}

fn plus_one(v: Vec<f32>) -> Vec<f32> {
    v.into_iter().map(|x| x + 1.0).collect()
}

fn lag_major(w: &[f32], c: usize) -> Vec<f32> {
    let mut out = vec![0f32; 4 * c];
    for ch in 0..c {
        for l in 0..4 {
            out[l * c + ch] = w[ch * 4 + 3 - l];
        }
    }
    out
}

fn check_hc(s: &Arc<Stream>, ck: &Ck, pre: &str, w: &HcWeights, inject: bool) -> Result<()> {
    check_f32(s, &format!("{pre} hc_norm"), &w.norm, &plus_one(ck.f32(&format!("{pre}.hc_norm.weight"))))?;
    let down = Some(ck.f32(&format!("{pre}.input_mix_weight_down.weight")));
    let parts = if inject {
        vec![down, Some(ck.f32(&format!("{pre}.block_inject_weight.weight"))), None]
    } else {
        vec![down, None, None]
    };
    check_q8(s, &format!("{pre} down_inject"), &w.down_inject, host_q8(&parts, &[256, 4, 4], RESID))?;
    check_q8(s, &format!("{pre} up"), &w.up, host_q8(&[Some(ck.f32(&format!("{pre}.input_mix_weight_up.weight")))], &[RESID], HC_RANK))?;
    Ok(())
}

fn check_layer(s: &Arc<Stream>, ck: &Ck, cfg: &Qwen4Config, l: usize, w: &weights::LayerWeights) -> Result<()> {
    let lp = format!("{P}.layers.{l}");
    check_hc(s, ck, &format!("{lp}.attn_hyper_connection"), &w.attn_hc, true)?;
    check_hc(s, ck, &format!("{lp}.mlp_hyper_connection"), &w.mlp_hc, true)?;
    match &w.mixer {
        Mixer::Gdn(g) => {
            assert!(!cfg.is_qsa(l));
            let a = format!("{lp}.linear_attn");
            let parts: Vec<Option<Vec<f32>>> =
                ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"].iter().map(|n| Some(ck.f32(&format!("{a}.{n}.weight")))).collect();
            check_q8(s, "gdn proj", &g.proj, host_q8(&parts, &[GDN_QKV, GDN_Z, 32, 32], HIDDEN))?;
            check_q8(s, "gdn out_proj", &g.out_proj, host_q8(&[Some(ck.f32(&format!("{a}.out_proj.weight")))], &[HIDDEN], GDN_Z))?;
            check_f32(s, "gdn conv", &g.conv, &lag_major(&ck.f32(&format!("{a}.conv1d.weight")), GDN_QKV))?;
            check_f32(s, "A_log", &g.a_log, &ck.f32(&format!("{a}.A_log")))?;
            check_f32(s, "dt_bias", &g.dt_bias, &ck.f32(&format!("{a}.dt_bias")))?;
            check_f32(s, "gdn norm (plain)", &g.norm, &ck.f32(&format!("{a}.norm.weight")))?;
        }
        Mixer::Qsa(q) => {
            assert!(cfg.is_qsa(l));
            let a = format!("{lp}.self_attn");
            let parts: Vec<Option<Vec<f32>>> =
                ["q_proj", "k_proj", "v_proj"].iter().map(|n| Some(ck.f32(&format!("{a}.{n}.weight")))).collect();
            check_q8(s, "qsa proj", &q.proj, host_q8(&parts, &[8192, 512, 512], HIDDEN))?;
            check_q8(s, "o_proj", &q.o_proj, host_q8(&[Some(ck.f32(&format!("{a}.o_proj.weight")))], &[HIDDEN], 4096))?;
            assert!(d2h(s, &q.indexer)? == f16_bytes(&ck.f32(&format!("{a}.indexer.index_qk_proj.weight"))), "indexer f16");
            check_f32(s, "q_norm", &q.q_norm, &plus_one(ck.f32(&format!("{a}.q_norm.weight"))))?;
            check_f32(s, "k_norm", &q.k_norm, &plus_one(ck.f32(&format!("{a}.k_norm.weight"))))?;
            check_f32(s, "iq_norm", &q.iq_norm, &plus_one(ck.f32(&format!("{a}.indexer.q_layernorm.weight"))))?;
            check_f32(s, "ik_norm", &q.ik_norm, &plus_one(ck.f32(&format!("{a}.indexer.k_layernorm.weight"))))?;
        }
    }
    // MoE.
    let m = &w.moe;
    let mut router = ck.f32(&format!("{lp}.mlp.gate.weight"));
    router.extend(ck.f32(&format!("{lp}.mlp.shared_expert_gate.weight")));
    router.resize(ROUTER_ROWS * HIDDEN, 0.0);
    assert!(d2h(s, &m.router)? == f16_bytes(&router), "router f16");
    let (g, u) = (ck.f32(&format!("{lp}.mlp.shared_expert.gate_proj.weight")), ck.f32(&format!("{lp}.mlp.shared_expert.up_proj.weight")));
    let mut inter = Vec::with_capacity(2 * g.len());
    for i in 0..SHARED_INTER {
        inter.extend_from_slice(&g[i * HIDDEN..(i + 1) * HIDDEN]);
        inter.extend_from_slice(&u[i * HIDDEN..(i + 1) * HIDDEN]);
    }
    check_q8(s, "shared gate_up (interleaved)", &m.shared_gate_up, host_q8(&[Some(inter)], &[2 * SHARED_INTER], HIDDEN))?;
    check_q8(s, "shared down", &m.shared_down, host_q8(&[Some(ck.f32(&format!("{lp}.mlp.shared_expert.down_proj.weight")))], &[HIDDEN], SHARED_INTER))?;
    let ex = &m.experts;
    let (w13, s13, w2, s2) = (d2h(s, &ex.w13)?, d2h(s, &ex.s13)?, d2h(s, &ex.w2)?, d2h(s, &ex.s2)?);
    let (g13, g2) = (as_f32(&d2h(s, &ex.g13)?), as_f32(&d2h(s, &ex.g2)?));
    (0..NUM_EXPERTS).into_par_iter().for_each(|e| {
        let ep = format!("{lp}.mlp.experts.{e}");
        for (half, name) in ["gate_proj", "up_proj"].iter().enumerate() {
            let (wb, sb) = (ck.bytes(&format!("{ep}.{name}.weight")), ck.bytes(&format!("{ep}.{name}.weight_scale")));
            for i in 0..MOE_INTER {
                let r = e * 2 * MOE_INTER + 2 * i + half;
                assert_eq!(&w13[r * 1024..(r + 1) * 1024], &wb[i * 1024..(i + 1) * 1024], "w13 e{e} {name} row {i}");
                assert_eq!(&s13[r * 128..(r + 1) * 128], &sb[i * 128..(i + 1) * 128], "s13 e{e} {name} row {i}");
            }
            assert_eq!(g13[2 * e + half].to_bits(), ck.f32_scalar(&format!("{ep}.{name}.weight_scale_2")).to_bits());
        }
        let n2 = HIDDEN * MOE_INTER / 2;
        assert_eq!(&w2[e * n2..(e + 1) * n2], ck.bytes(&format!("{ep}.down_proj.weight")), "w2 e{e}");
        let n2s = HIDDEN * MOE_INTER / 16;
        assert_eq!(&s2[e * n2s..(e + 1) * n2s], ck.bytes(&format!("{ep}.down_proj.weight_scale")), "s2 e{e}");
        assert_eq!(g2[e].to_bits(), ck.f32_scalar(&format!("{ep}.down_proj.weight_scale_2")).to_bits());
    });
    // PLE.
    assert_eq!(w.ple.is_some(), l == PLE_LAYER);
    if let Some(p) = &w.ple {
        let pp = format!("{lp}.ple");
        assert!(d2h(s, &p.key)? == f16_bytes(&ck.f32(&format!("{pp}.key_proj.weight"))), "ple key f16");
        assert!(d2h(s, &p.value)? == f16_bytes(&ck.f32(&format!("{pp}.value_proj.weight"))), "ple value f16");
        for (t, n) in [(&p.norm_key, "norm_key"), (&p.norm_query, "norm_query"), (&p.norm_conv, "norm_conv")] {
            check_f32(s, n, t, &plus_one(ck.f32(&format!("{pp}.{n}.weight"))))?;
        }
        check_f32(s, "ple conv", &p.conv, &lag_major(&ck.f32(&format!("{pp}.conv1d.weight")), RESID))?;
    }
    Ok(())
}

#[test]
fn layers_0_to_3_match_host() -> Result<()> {
    let (Some(dir), Some(s)) = (model_dir(), gpu()) else { return Ok(()) };
    let cfg = Qwen4Config::from_model_dir(&dir)?;
    let ck = Ck::open(&dir)?;
    for l in 0..4 {
        let t0 = std::time::Instant::now();
        let w = weights::load_layer(&dir, &cfg, l, &s)?;
        let dt = t0.elapsed().as_secs_f64();
        check_layer(&s, &ck, &cfg, l, &w)?;
        eprintln!("layer {l}: loaded in {dt:.2}s, every tensor == host conversion");
    }
    Ok(())
}

#[test]
fn head_matches_host() -> Result<()> {
    let (Some(dir), Some(s)) = (model_dir(), gpu()) else { return Ok(()) };
    let cfg = Qwen4Config::from_model_dir(&dir)?;
    let ck = Ck::open(&dir)?;
    s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
    let free0 = device_free();
    let (embed, final_hc, lm_head) = weights::load_head(&dir, &cfg, &s)?;
    let used = free0 - device_free();
    let want = VOCAB * HIDDEN * 2 + VOCAB * (HIDDEN + HIDDEN / 16) + (1 << 20) * 10;
    eprintln!("head: VRAM used {:.3} GiB (weights ~{:.3})", used as f64 / (1u64 << 30) as f64, want as f64 / (1u64 << 30) as f64);
    // The upload scratch (1 GiB, the bf16 embedding) went back to the driver.
    assert!(used < want as u64 + (256 << 20), "load_head kept {used} bytes on the device");
    check_hc(&s, &ck, &format!("{P}.hyper_connection_mixer"), &final_hc, false)?;
    // Row blocks, so the host side stays small.
    let emb = d2h(&s, &embed)?;
    let (q, sc) = (d2h(&s, &lm_head.q)?, d2h(&s, &lm_head.s)?);
    const RB: usize = 16384;
    for r0 in (0..VOCAB).step_by(RB) {
        let r1 = (r0 + RB).min(VOCAB);
        let pick = |name: &str| -> Vec<f32> {
            ck.bytes(name)[r0 * HIDDEN * 2..r1 * HIDDEN * 2]
                .par_chunks_exact(2)
                .map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect()
        };
        let e = pick(&format!("{P}.embed_tokens.weight"));
        assert!(emb[r0 * HIDDEN * 2..r1 * HIDDEN * 2] == f16_bytes(&e)[..], "embed rows {r0}..{r1}");
        let (hq, hs) = quantize_q8_0(&pick("lm_head.weight"), HIDDEN);
        assert!(q[r0 * HIDDEN..r1 * HIDDEN].iter().zip(&hq).all(|(a, b)| *a == *b as u8), "lm_head q rows {r0}..{r1}");
        let hsb: Vec<u8> = hs.iter().flat_map(|h| h.to_le_bytes()).collect();
        assert!(sc[r0 * HIDDEN / 16..r1 * HIDDEN / 16] == hsb[..], "lm_head s rows {r0}..{r1}");
    }
    eprintln!("head: embed, final mixer, lm_head == host conversion");
    Ok(())
}

fn device_free() -> u64 {
    let (mut free, mut total) = (0usize, 0usize);
    unsafe { cutile::cuda_core::sys::cuMemGetInfo_v2(&mut free, &mut total) };
    free as u64
}

/// The whole model (~20 GiB): time, device bytes, VRAM used, host peak RSS.
#[test]
#[ignore]
fn full_load() -> Result<()> {
    let (Some(dir), Some(s)) = (model_dir(), gpu()) else { return Ok(()) };
    let cfg = Qwen4Config::from_model_dir(&dir)?;
    s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
    let free0 = device_free();
    let t0 = std::time::Instant::now();
    let w = weights::load(&dir, &cfg, &s)?;
    let dt = t0.elapsed().as_secs_f64();
    let free1 = device_free();
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let rss = std::fs::read_to_string("/proc/self/status")?
        .lines()
        .find(|l| l.starts_with("VmHWM"))
        .unwrap_or("")
        .to_string();
    eprintln!(
        "full load: {:.2}s, {:.2} GiB of weights, VRAM used {:.2} GiB (free {:.2} -> {:.2}), host {rss}",
        dt,
        gib(w.bytes as u64),
        gib(free0 - free1),
        gib(free0),
        gib(free1)
    );
    assert_eq!(w.layers.len(), LAYERS);
    assert_eq!(w.layers.iter().filter(|l| l.ple.is_some()).count(), 1);
    assert_eq!(w.layers.iter().filter(|l| matches!(l.mixer, Mixer::Qsa(_))).count(), 10);
    // Spot checks against the host: layer 39 experts' last g2 and the
    // final mixer norm.
    let ck = Ck::open(&dir)?;
    let g2 = as_f32(&d2h(&s, &w.layers[39].moe.experts.g2)?);
    assert_eq!(g2[255].to_bits(), ck.f32_scalar(&format!("{P}.layers.39.mlp.experts.255.down_proj.weight_scale_2")).to_bits());
    check_hc(&s, &ck, &format!("{P}.layers.39.mlp_hyper_connection"), &w.layers[39].mlp_hc, true)?;
    Ok(())
}
