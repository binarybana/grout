//! Autotuning of the Nemotron-Decision attention and glue cuTile kernels
//! (everything outside `src/dense_fp4.rs`) on the `cutile::tune` stack.
//!
//! Sites (see `src/nemotron_decision/tuned.rs`): `attn_f16` (non-causal f16
//! fmha), `attn_fp8`, `attn_fp8_quant` (Q, K/V quantizers), `attn_masked`
//! and `attn_fp8_masked` (block-masked, packed forwards), `glue_rope`
//! (`qkv_rope_pack`), `glue_embed` (`nemo_embed_bf16`).
//!
//! Sweep (one site, some buckets; run in short GPU holds, it resumes):
//!   gpu-run -m "tune" -M 8 -- target/release/examples/nemo_autotune_attn --site attn_f16 --t 128,256
//! Each bucket is a synthetic one-layer workload at the engine's shapes
//! (32 q / 8 kv heads, head dim 128; masked sites: a scenario name, see
//! `scenario`). Every candidate is first checked against the built-in
//! configuration's output: it must be bit-identical (all tunable params here
//! only re-tile rows or change compiler hints), otherwise it is recorded
//! Invalid. Candidates that break a launch invariant (`Site::valid`, e.g.
//! attention BN != 64) are measured for information only ("explore") and
//! never win. Trials append to `<log-dir>/<site>.<bucket>.trials.jsonl`
//! (cutile `TrialLog`, provenance-checked); a config whose JIT hung or
//! crashed the process is recorded Invalid on the next start.
//!
//! Emit (host only): picks per-bucket winners, coalesced so that one config
//! covers a run of buckets when it is within `--tol` (default 1%) of each
//! bucket's best (fewer JIT variants / graph regimes), prints the table and
//! writes `benchmarks/tuning/<arch>/nemo_<site>.json`:
//!   nemo_autotune_attn --emit --site attn_f16 [--pick 2048=bm=64,bn=64,lat=2,occ=2]
//!
//! Engine confirmation of a candidate: `GROUT_NEMO_TILE_ATTN_F16=bm=32,lat=3
//! nemo_run --mode native --bench ...` (env overrides apply at all lengths).

use anyhow::{Result, anyhow, bail};
use clap::Parser;
use cutile::api;
use cutile::core::{bf16, f16};
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext, value};
use cutile::cuda_core::{Context, Stream, f8e4m3fn, f8e8m0fnu};
use cutile::tensor::{IntoPartition, Reshape, Tensor};
use cutile::tile_kernel::{CompileOptions, TileKernel};
use cutile::tune::{Config, GridSearch, LogProvenance, Objective, ParamValue, Record, RecordEntry, Searcher, Trial, TrialLog, TrialState, Workspace, space_hash};
use grout::nemotron_decision::fmha_fp8::{self, Fp8Tiles, Qkv8};
use grout::nemotron_decision::fmha_masked::{self, DeviceMask, MaskPlan};
use grout::nemotron_decision::prompt::{Layout, MaskLayout};
use grout::nemotron_decision::tuned::{Params, Site, with_occ};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

const D: usize = 128;
const NH: usize = 32;
const NKV: usize = 8;
const HIDDEN: usize = 4096;

#[derive(Parser, Debug)]
struct Args {
    /// Site name (`attn_f16`, `attn_fp8`, `attn_fp8_quant`, `attn_masked`, `attn_fp8_masked`, `glue_rope`, `glue_embed`).
    #[arg(long)]
    site: String,
    /// Buckets: token counts, or scenario names for the masked sites.
    #[arg(long, default_value = "")]
    t: String,
    #[arg(long, default_value = "~/.cache/grout-nemo/zw/tuneattn")]
    log_dir: String,
    /// Write the record from the logs instead of sweeping.
    #[arg(long)]
    emit: bool,
    #[arg(long, default_value = "benchmarks/tuning")]
    out_dir: String,
    /// Coalescing tolerance (fraction of a bucket's best time).
    #[arg(long, default_value_t = 0.01)]
    tol: f64,
    /// Force a bucket's winner: `<bucket>=k=v,k=v` (repeatable).
    #[arg(long)]
    pick: Vec<String>,
    /// Target milliseconds per timing sample (batched launches).
    #[arg(long, default_value_t = 40.0)]
    sample_ms: f64,
    /// Timing samples per config (median reported).
    #[arg(long, default_value_t = 7)]
    samples: usize,
    /// Only these config ids (debug).
    #[arg(long)]
    only: Vec<String>,
}

fn expand(p: &str) -> PathBuf {
    match p.strip_prefix("~/") {
        Some(r) => Path::new(&std::env::var("HOME").unwrap_or_default()).join(r),
        None => PathBuf::from(p),
    }
}

fn cfg(params: &[(&str, i64)]) -> Config {
    Config::new(params.iter().map(|&(k, v)| (k.to_string(), ParamValue::Int(v))))
}

fn to_params(c: &Config) -> Params {
    Params(c.params.iter().filter_map(|(k, v)| if let ParamValue::Int(i) = v { Some((k.clone(), *i)) } else { None }).collect())
}

/// The candidate space of a site (includes the built-in config and the
/// informational "explore" points that break an invariant).
fn space(site: Site) -> Vec<Config> {
    let mut v = Vec::new();
    match site {
        Site::AttnF16 => {
            for bm in [16, 32, 64] {
                for lat in [1, 2, 3, 4] {
                    for occ in [1, 2, 3, 4] {
                        v.push(cfg(&[("bm", bm), ("bn", 64), ("lat", lat), ("occ", occ)]));
                    }
                }
            }
            for (bm, bn, occ) in [(128, 64, 1), (128, 64, 2), (64, 32, 2), (32, 32, 2), (64, 128, 1), (64, 128, 2)] {
                v.push(cfg(&[("bm", bm), ("bn", bn), ("lat", 2), ("occ", occ)]));
            }
        }
        Site::AttnFp8 => {
            for bm in [32, 64] {
                for lat in [1, 2, 3, 4] {
                    for occ in [1, 2, 3] {
                        v.push(cfg(&[("bm", bm), ("bn", 64), ("lat", lat), ("occ", occ)]));
                    }
                }
            }
            for (bm, bn, occ) in [(128, 64, 1), (128, 64, 2), (64, 128, 1), (64, 128, 2), (64, 32, 2)] {
                v.push(cfg(&[("bm", bm), ("bn", bn), ("lat", 2), ("occ", occ)]));
            }
        }
        Site::AttnFp8Quant => {
            for qbt in [32, 64, 128, 256] {
                for kvbt in [32, 64, 128, 256] {
                    v.push(cfg(&[("qbt", qbt), ("kvbt", kvbt)]));
                }
            }
        }
        Site::AttnMasked | Site::AttnFp8Masked => {
            for lat in [1, 2, 3, 4] {
                for occ in [1, 2, 3, 4] {
                    v.push(cfg(&[("lat", lat), ("occ", occ)]));
                }
            }
        }
        Site::GlueRope => {
            for br in [4, 8, 16, 32, 64] {
                v.push(cfg(&[("br", br)]));
            }
        }
        Site::GlueEmbed => {
            for bc in [256, 512, 1024, 2048, 4096] {
                v.push(cfg(&[("bc", bc)]));
            }
        }
    }
    v
}

// ---------------------------------------------------------------- fixtures

fn fill_f16(n: usize, seed: u64, a: f32) -> Vec<f16> {
    fill_f32(n, seed, a).into_iter().map(f16::from_f32).collect()
}

fn fill_f32(n: usize, seed: u64, a: f32) -> Vec<f32> {
    let mut v = vec![0f32; n];
    let threads = 16;
    let chunk = n.div_ceil(threads).max(1);
    std::thread::scope(|sc| {
        for (ci, part) in v.chunks_mut(chunk).enumerate() {
            sc.spawn(move || {
                for (i, x) in part.iter_mut().enumerate() {
                    let mut z = (seed ^ 0x9E37_79B9_7F4A_7C15).wrapping_add(((ci * chunk + i) as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                    z = (z ^ (z >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    z ^= z >> 31;
                    *x = ((z >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * a;
                }
            });
        }
    });
    v
}

fn up<T: cutile::DType + Send + Sync + 'static>(s: &Arc<Stream>, v: Vec<T>, shape: &[usize]) -> Result<Tensor<T>> {
    api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?.reshape(shape).map_err(|e| anyhow!("{e:?}"))
}

fn zeros_u8(s: &Arc<Stream>, n: usize) -> Result<Tensor<u8>> {
    Ok(api::zeros::<u8>(&[n.max(1)]).sync_on(s)?)
}

/// A contiguous `shape` view of `b`'s memory as `T`.
fn as_t<T: cutile::DType>(b: &Tensor<u8>, shape: &[usize]) -> Tensor<T> {
    let mut st = vec![1i32; shape.len()];
    for i in (0..shape.len() - 1).rev() {
        st[i] = st[i + 1] * shape[i + 1] as i32;
    }
    unsafe { Tensor::borrow_raw_parts(b.device_pointer().cu_deviceptr(), b.context().clone(), shape.iter().map(|&x| x as i32).collect(), st) }
}

fn bytes_of(s: &Arc<Stream>, b: &Tensor<u8>, n: usize) -> Result<Vec<u8>> {
    // Copy the first n bytes (the buffers are allocated as u8).
    let v: Vec<u8> = api::copy_device_to_host_vec(&Arc::new(unsafe { fmha_masked::alias(b) })).sync_on(s)?;
    Ok(v[..n].to_vec())
}

fn clear(s: &Arc<Stream>, b: &Tensor<u8>, n: usize) -> Result<()> {
    unsafe { cutile::cuda_core::memset_d8_async(b.device_pointer().cu_deviceptr(), 0xff, n, s) }.map_err(|e| anyhow!("memset: {e:?}"))?;
    Ok(())
}

/// Masked-site scenarios: (name, reads as (len, layout)). All lengths are
/// multiples of 64, so the block-diagonal batch is already tile-aligned.
fn scenario(name: &str) -> Result<Vec<(usize, Option<MaskLayout>)>> {
    // b<n>x<len>: n accuracy reads of len tokens; s<state>q<n>x<len>: one
    // read, state + n question blocks of len (state_sees_no_questions).
    if let Some(r) = name.strip_prefix('b') {
        let (n, len) = r.split_once('x').ok_or_else(|| anyhow!("scenario {name}"))?;
        let (n, len): (usize, usize) = (n.parse()?, len.parse()?);
        return Ok((0..n).map(|_| (len, None)).collect());
    }
    if let Some(r) = name.strip_prefix('s') {
        let (st, rest) = r.split_once('q').ok_or_else(|| anyhow!("scenario {name}"))?;
        let (n, len) = rest.split_once('x').ok_or_else(|| anyhow!("scenario {name}"))?;
        let (st, n, len): (usize, usize, usize) = (st.parse()?, n.parse()?, len.parse()?);
        let blocks = (0..n).map(|i| (st + i * len, st + (i + 1) * len)).collect();
        let lay = MaskLayout { decision_attention_layout: Layout::StateSeesNoQuestions, state_length: st, question_blocks: blocks, state_reads_questions: false };
        return Ok(vec![(st + n * len, Some(lay))]);
    }
    bail!("unknown scenario {name} (b<n>x<len> or s<state>q<n>x<len>)")
}

/// One bucket's device workload and output buffers.
struct Fixture {
    site: Site,
    t: usize,
    s: Arc<Stream>,
    bufs: Vec<Tensor<u8>>,
    /// Compared output: (buffer index, bytes).
    outs: Vec<(usize, usize)>,
    mask: Option<DeviceMask>,
    had: Option<Tensor<f16>>,
    ids: Option<Tensor<u32>>,
}

impl Fixture {
    fn new(site: Site, bucket: &str, s: &Arc<Stream>) -> Result<Self> {
        let masked = matches!(site, Site::AttnMasked | Site::AttnFp8Masked);
        let (t, plan) = if masked {
            let reads = scenario(bucket)?;
            let refs: Vec<(usize, Option<&MaskLayout>)> = reads.iter().map(|(l, m)| (*l, m.as_ref())).collect();
            let plan = MaskPlan::batched(&refs)?;
            (plan.t, Some(plan))
        } else {
            (bucket.parse::<usize>()?, None)
        };
        let mut f = Fixture { site, t, s: s.clone(), bufs: Vec::new(), outs: Vec::new(), mask: None, had: None, ids: None };
        let tp = t.next_multiple_of(128);
        let push = |f: &mut Fixture, data: Vec<u8>| f.bufs.push(data_tensor(s, data));
        fn data_tensor(s: &Arc<Stream>, d: Vec<u8>) -> Tensor<u8> {
            let n = d.len();
            api::copy_host_vec_to_device(&Arc::new(d)).sync_on(s).unwrap().reshape(&[n]).unwrap()
        }
        let f16b = |v: Vec<f16>| -> Vec<u8> { v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect() };
        let f32b = |v: Vec<f32>| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        match site {
            Site::AttnF16 | Site::AttnMasked | Site::AttnFp8 | Site::AttnFp8Quant | Site::AttnFp8Masked => {
                // 0 q, 1 k, 2 v (f16), 3 out [tp, NH, D] f16, 4.. fp8 operands.
                push(&mut f, f16b(fill_f16(t * NH * D, 1, 2.0)));
                push(&mut f, f16b(fill_f16(NKV * t * D, 2, 2.0)));
                push(&mut f, f16b(fill_f16(NKV * t * D, 3, 1.0)));
                f.bufs.push(zeros_u8(s, tp * NH * D * 2)?);
                if matches!(site, Site::AttnFp8 | Site::AttnFp8Quant | Site::AttnFp8Masked) {
                    for n in fmha_fp8::qkv8_bytes(t, NH, NKV) {
                        f.bufs.push(zeros_u8(s, n)?);
                    }
                    f.had = Some(up(s, fmha_fp8::hadamard(), &[D, D])?);
                }
                if site == Site::AttnFp8Quant {
                    let sz = fmha_fp8::qkv8_bytes(t, NH, NKV);
                    // Exact (unpadded) sizes of the six operands.
                    let exact = [t * NH * D, t * NH * fmha_fp8::DS, NKV * t * D, NKV * t * fmha_fp8::DS, NKV * t * D, NKV * t.div_ceil(32) * D];
                    for i in 0..6 {
                        assert!(exact[i] <= sz[i]);
                        f.outs.push((4 + i, exact[i]));
                    }
                } else {
                    f.outs.push((3, t * NH * D * 2));
                }
                if let Some(p) = &plan {
                    let ctx = ExecutionContext::new(s.clone());
                    f.mask = Some(DeviceMask::upload(&ctx, p)?);
                    s.synchronize()?;
                }
                if matches!(site, Site::AttnFp8 | Site::AttnFp8Masked) {
                    // Operands quantized once with the built-in blocks.
                    let ctx = ExecutionContext::new(s.clone());
                    let (q, k, v) = f.qkv();
                    let (q8, qs, k8, ks, v8, vs) = f.ops8();
                    let ops = Qkv8 { t: f.t, q8: &q8, qs: &qs, k8: &k8, ks: &ks, v8: &v8, vs: &vs, had: f.had.as_ref().unwrap(), rotate: true };
                    fmha_fp8::launch_quant_blocks(&ctx, &ops, &q, &k, &v, NH, NKV, 64, 64)?;
                    s.synchronize()?;
                }
            }
            Site::GlueRope => {
                // 0 qkv f32 [t, 6144], 1 cos, 2 sin [t, 64], 3 qs [t], 4 q [t, NH, D] f16, 5 k, 6 v [NKV, t, D] f16.
                push(&mut f, f32b(fill_f32(t * (NH + 2 * NKV) * D, 4, 3.0)));
                push(&mut f, f32b(fill_f32(t * 64, 5, 1.0)));
                push(&mut f, f32b(fill_f32(t * 64, 6, 1.0)));
                push(&mut f, f32b(fill_f32(t, 7, 0.1)));
                f.bufs.push(zeros_u8(s, t * NH * D * 2)?);
                f.bufs.push(zeros_u8(s, NKV * t * D * 2)?);
                f.bufs.push(zeros_u8(s, NKV * t * D * 2)?);
                f.outs = vec![(4, t * NH * D * 2), (5, NKV * t * D * 2), (6, NKV * t * D * 2)];
            }
            Site::GlueEmbed => {
                // 0 table bf16 [V, HIDDEN], 1 out f32 [t, HIDDEN]; ids separate.
                let vocab = 32768;
                let tb: Vec<u8> = fill_f32(vocab * HIDDEN, 8, 1.0).iter().flat_map(|x| bf16::from_f32(*x).to_bits().to_le_bytes()).collect();
                push(&mut f, tb);
                f.bufs.push(zeros_u8(s, t * HIDDEN * 4)?);
                let ids: Vec<u32> = fill_f32(t, 9, 1.0).iter().map(|x| ((x + 1.0) * 0.5 * (vocab - 1) as f32) as u32).collect();
                f.ids = Some(up(s, ids, &[t])?);
                f.outs = vec![(1, t * HIDDEN * 4)];
            }
        }
        s.synchronize()?;
        Ok(f)
    }

    fn qkv(&self) -> (Tensor<f16>, Tensor<f16>, Tensor<f16>) {
        let t = self.t;
        (as_t(&self.bufs[0], &[t, NH, D]), as_t(&self.bufs[1], &[NKV, t, D]), as_t(&self.bufs[2], &[NKV, t, D]))
    }

    #[allow(clippy::type_complexity)]
    fn ops8(&self) -> (Tensor<f8e4m3fn>, Tensor<f8e8m0fnu>, Tensor<f8e4m3fn>, Tensor<f8e8m0fnu>, Tensor<f8e4m3fn>, Tensor<f8e8m0fnu>) {
        let (t, ds) = (self.t, fmha_fp8::DS);
        (
            as_t(&self.bufs[4], &[t, NH, D]),
            as_t(&self.bufs[5], &[t, NH, ds]),
            as_t(&self.bufs[6], &[NKV, t, D]),
            as_t(&self.bufs[7], &[NKV, t, ds]),
            as_t(&self.bufs[8], &[NKV, t, D]),
            as_t(&self.bufs[9], &[NKV, t.div_ceil(32), D]),
        )
    }

    fn launch(&self, ctx: &ExecutionContext, p: &Params) -> Result<()> {
        let t = self.t;
        let scale = 1.0f32 / (D as f32).sqrt();
        match self.site {
            Site::AttnF16 => {
                let (q, k, v) = self.qkv();
                let (bm, bn) = (p.get("bm"), p.get("bn"));
                let tpb = t.next_multiple_of(bm);
                let att: Tensor<f16> = as_t(&self.bufs[3], &[tpb, NH, D]);
                let part = att.partition([bm, 1, D]).map([1, 1, 1], (tpb / bm * NH) as u32);
                let _ = unsafe {
                    grout::kernels::fmha_prefill_causal_mapped(value(part), value(&q), value(&k), value(&v), value(scale), value((NH / NKV) as i32), value(t as i32), value(0i32))
                        .generics(vec![
                            bm.to_string(),
                            bn.to_string(),
                            D.to_string(),
                            "0".into(),
                            ((t % bn == 0) as i32).to_string(),
                            p.get("lat").to_string(),
                            "1".into(),
                            "1".into(),
                            "1".into(),
                        ])
                        .compile_options(with_occ(CompileOptions::default(), p.get("occ")))
                        .execute(ctx)
                        .map_err(|e| anyhow!("f16 fmha: {e:?}"))?
                };
            }
            Site::AttnMasked => {
                let (q, k, v) = self.qkv();
                let m = self.mask.as_ref().unwrap();
                let out: Tensor<f16> = as_t(&self.bufs[3], &[m.t_pad, NH, D]);
                fmha_masked::launch_fmha_block_masked_lat_occ(ctx, &out, &q, &k, &v, m, NH, NKV, scale, p.get("lat"), p.get("occ"))?;
            }
            Site::AttnFp8 | Site::AttnFp8Masked | Site::AttnFp8Quant => {
                let (q8, qs, k8, ks, v8, vs) = self.ops8();
                let ops = Qkv8 { t: self.t, q8: &q8, qs: &qs, k8: &k8, ks: &ks, v8: &v8, vs: &vs, had: self.had.as_ref().unwrap(), rotate: true };
                match self.site {
                    Site::AttnFp8Quant => {
                        let (q, k, v) = self.qkv();
                        fmha_fp8::launch_quant_blocks(ctx, &ops, &q, &k, &v, NH, NKV, p.get("qbt"), p.get("kvbt"))?;
                    }
                    Site::AttnFp8 => {
                        let tl = Fp8Tiles { bm: p.get("bm"), bn: p.get("bn"), lat: p.get("lat"), occ: p.get("occ") };
                        let out: Tensor<f16> = as_t(&self.bufs[3], &[t.next_multiple_of(64), NH, D]);
                        fmha_fp8::launch_fmha_fp8_tiles(ctx, &out, &ops, NH, NKV, scale, tl)?;
                    }
                    _ => {
                        let m = self.mask.as_ref().unwrap();
                        let out: Tensor<f16> = as_t(&self.bufs[3], &[m.t_pad, NH, D]);
                        fmha_fp8::launch_fmha_fp8_masked_lat_occ(ctx, &out, &ops, m, NH, NKV, scale, p.get("lat"), p.get("occ"))?;
                    }
                }
            }
            Site::GlueRope => {
                let qkv: Tensor<f32> = as_t(&self.bufs[0], &[t, (NH + 2 * NKV) * D]);
                let cos: Tensor<f32> = as_t(&self.bufs[1], &[t, 64]);
                let sin: Tensor<f32> = as_t(&self.bufs[2], &[t, 64]);
                let qs: Tensor<f32> = as_t(&self.bufs[3], &[t]);
                let q: Tensor<f16> = as_t(&self.bufs[4], &[t, NH, D]);
                let k: Tensor<f16> = as_t(&self.bufs[5], &[NKV, t, D]);
                let v: Tensor<f16> = as_t(&self.bufs[6], &[NKV, t, D]);
                let br = p.get("br");
                let dt = grout::dense_fp4::unbounded_d_t(ctx, &qkv)?;
                unsafe {
                    grout::nemotron_decision::rope::qkv_rope_pack(&q, &k, &v, &qkv, &cos, &sin, &qs, 0i32, &dt, 0i32)
                        .generics(vec![br.to_string(), NH.to_string(), NKV.to_string()])
                        .grid((t.div_ceil(br) as u32, (NH + 2 * NKV) as u32, 1))
                        .execute(ctx)
                }
                .map_err(|e| anyhow!("rope: {e:?}"))?;
            }
            Site::GlueEmbed => {
                let table: Tensor<bf16> = as_t(&self.bufs[0], &[32768, HIDDEN]);
                let out: Tensor<f32> = as_t(&self.bufs[1], &[t, HIDDEN]);
                let bc = p.get("bc");
                let dt = grout::dense_fp4::unbounded_d_t(ctx, &out)?;
                unsafe {
                    grout::nemotron_decision::engine::nemo_embed_bf16(&out, self.ids.as_ref().unwrap(), &table, &dt)
                        .generics(vec![bc.to_string()])
                        .grid((t as u32, (HIDDEN / bc) as u32, 1))
                        .execute(ctx)
                }
                .map_err(|e| anyhow!("embed: {e:?}"))?;
            }
        }
        Ok(())
    }

    /// Runs `p` once on cleared outputs and returns the compared bytes.
    fn output(&self, p: &Params) -> Result<Vec<Vec<u8>>> {
        for &(i, n) in &self.outs {
            clear(&self.s, &self.bufs[i], n)?;
        }
        {
            let ctx = ExecutionContext::new(self.s.clone());
            self.launch(&ctx, p)?;
            self.s.synchronize()?;
        }
        self.outs.iter().map(|&(i, n)| bytes_of(&self.s, &self.bufs[i], n)).collect()
    }

    /// (median, min) ms per launch over `samples` batched samples.
    fn time(&self, p: &Params, sample_ms: f64, samples: usize) -> Result<(f64, f64)> {
        let one = {
            let ctx = ExecutionContext::new(self.s.clone());
            self.launch(&ctx, p)?;
            self.s.synchronize()?;
            let t0 = Instant::now();
            for _ in 0..3 {
                self.launch(&ctx, p)?;
            }
            self.s.synchronize()?;
            t0.elapsed().as_secs_f64() / 3.0
        };
        let batch = ((sample_ms * 1e-3 / one).ceil() as usize).clamp(1, 2000);
        let mut v = Vec::new();
        for _ in 0..samples {
            // A fresh context per sample (long-lived contexts accumulate leases).
            let ctx = ExecutionContext::new(self.s.clone());
            let t0 = Instant::now();
            for _ in 0..batch {
                self.launch(&ctx, p)?;
            }
            self.s.synchronize()?;
            v.push(t0.elapsed().as_secs_f64() * 1e3 / batch as f64);
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        Ok((v[v.len() / 2], v[0]))
    }
}

fn first_diff(a: &[Vec<u8>], b: &[Vec<u8>]) -> Option<String> {
    for (k, (x, y)) in a.iter().zip(b).enumerate() {
        if x != y {
            let n = x.iter().zip(y).filter(|(p, q)| p != q).count();
            return Some(format!("output {k}: {n} of {} bytes differ", x.len()));
        }
    }
    None
}

// ---------------------------------------------------------------- objective

struct Obj<'a> {
    fx: &'a Fixture,
    configs: Vec<Config>,
    reference: Vec<Vec<u8>>,
    log: TrialLog,
    inflight: PathBuf,
    sample_ms: f64,
    samples: usize,
}

impl Obj<'_> {
    fn measure_inner(&mut self, c: &Config) -> Result<Trial> {
        let p = to_params(c);
        let out = self.fx.output(&p)?;
        let diff = first_diff(&out, &self.reference);
        let (med, min) = self.fx.time(&p, self.sample_ms, self.samples)?;
        // Explore configs (invariant breakers) may legitimately change bits;
        // a legal config must not (it would need a KL gate and would break
        // the packed bit-identity): timed for information, never a winner.
        if let (Some(d), true) = (diff, self.fx.site.valid(&p)) {
            return Ok(Trial::invalid(&c.id, format!("not bit-identical to the built-in config ({d}); {med:.4} ms (min {min:.4})")));
        }
        Ok(Trial::measured(&c.id, med as f32, min as f32, self.samples))
    }
}

impl Objective for Obj<'_> {
    fn configs(&self) -> &[Config] {
        &self.configs
    }
    fn measure(&mut self, index: usize) -> Trial {
        let c = self.configs[index].clone();
        let _ = std::fs::write(&self.inflight, &c.id);
        let t0 = Instant::now();
        let trial = match self.measure_inner(&c) {
            Ok(t) => t,
            Err(e) => Trial::invalid(&c.id, format!("{e:#}")),
        };
        let _ = std::fs::remove_file(&self.inflight);
        match &trial.state {
            TrialState::Measured { median_ms, min_ms, .. } => {
                println!("  {:<40} {:>10.4} ms (min {:.4}){}  [{:.1}s]", c.id, median_ms, min_ms, if self.fx.site.valid(&to_params(&c)) { "" } else { "  explore" }, t0.elapsed().as_secs_f64())
            }
            TrialState::Invalid { reason } => println!("  {:<40} INVALID {reason}", c.id),
            _ => {}
        }
        self.log.append(&trial);
        trial
    }
    fn budget_remaining(&self) -> Option<Duration> {
        None
    }
}

fn workspace(site: Site, arch: &str) -> Workspace {
    Workspace {
        kernel: site.name().to_string(),
        source_hash: site.source_hash().to_string(),
        arch: arch.to_string(),
        tileiras_fingerprint: cutile::cutile_compiler::cuda_tile_runtime_utils::tileiras_fingerprint().to_string(),
        space_hash: Some(space_hash(&space(site))),
    }
}

fn log_path(dir: &Path, site: Site, bucket: &str) -> PathBuf {
    dir.join(format!("{}.{bucket}.trials.jsonl", site.name()))
}

fn sweep(args: &Args, site: Site, arch: &str) -> Result<()> {
    let dir = expand(&args.log_dir);
    std::fs::create_dir_all(&dir)?;
    let ws = workspace(site, arch);
    let prov = LogProvenance::from_workspace(&ws);
    let configs = space(site);
    let sh = ws.space_hash.clone().unwrap();
    let s = Context::new(0)?.new_stream()?;
    for bucket in args.t.split(',').filter(|x| !x.is_empty()) {
        let path = log_path(&dir, site, bucket);
        let mut log = TrialLog::open(Some(&path), site.name(), &sh, &prov).map_err(|e| anyhow!("{e:?}"))?;
        let inflight = path.with_extension("inflight");
        if let Ok(id) = std::fs::read_to_string(&inflight) {
            println!("[{bucket}] previous run died measuring {id}: recorded Invalid");
            log.append(&Trial::invalid(id.trim(), "process died (JIT hang / crash / timeout)"));
            let _ = std::fs::remove_file(&inflight);
        }
        let known = log.existing_trials();
        let done: std::collections::BTreeSet<String> = known.iter().map(|t| t.config_id.clone()).collect();
        let todo: Vec<Config> = configs.iter().filter(|c| !done.contains(&c.id) && (args.only.is_empty() || args.only.contains(&c.id))).cloned().collect();
        println!("[{} {bucket}] {} configs, {} already logged, {} to run", site.name(), configs.len(), done.len(), todo.len());
        if todo.is_empty() {
            continue;
        }
        let t0 = Instant::now();
        let fx = Fixture::new(site, bucket, &s)?;
        let builtin = site.builtin(fx.t);
        let reference = fx.output(&builtin)?;
        println!("  fixture t={} ready in {:.1}s", fx.t, t0.elapsed().as_secs_f64());
        let mut obj = Obj { fx: &fx, configs: todo, reference, log, inflight, sample_ms: args.sample_ms, samples: args.samples };
        let _ = GridSearch::new().search(&mut obj);
    }
    Ok(())
}

// ---------------------------------------------------------------- emit

/// The trials of a log (provenance-checked: a log of other kernel source or
/// another candidate space is refused).
fn load_trials(path: &Path, site: Site, arch: &str) -> Result<Vec<Trial>> {
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let ws = workspace(site, arch);
    let log = TrialLog::open(Some(path), site.name(), ws.space_hash.as_deref().unwrap(), &LogProvenance::from_workspace(&ws)).map_err(|e| anyhow!("{e:?}"))?;
    Ok(log.existing_trials())
}

fn bucket_key(b: &str) -> usize {
    b.parse().unwrap_or_else(|_| scenario(b).map(|r| r.iter().map(|x| x.0).sum()).unwrap_or(0))
}

fn emit(args: &Args, site: Site, arch: &str) -> Result<()> {
    let dir = expand(&args.log_dir);
    let configs = space(site);
    let mut buckets: Vec<String> = if args.t.is_empty() {
        let pre = format!("{}.", site.name());
        std::fs::read_dir(&dir)?
            .flatten()
            .filter_map(|e| e.file_name().into_string().ok())
            .filter_map(|n| n.strip_prefix(&pre).and_then(|r| r.strip_suffix(".trials.jsonl")).map(String::from))
            .collect()
    } else {
        args.t.split(',').filter(|x| !x.is_empty()).map(String::from).collect()
    };
    buckets.sort_by_key(|b| bucket_key(b));
    // ms[bucket][config id] (valid configs only; last measurement wins).
    let mut ms: Vec<BTreeMap<String, f32>> = Vec::new();
    for b in &buckets {
        let mut m = BTreeMap::new();
        for t in load_trials(&log_path(&dir, site, b), site, arch)? {
            let Some(c) = configs.iter().find(|c| c.id == t.config_id) else { continue };
            if !site.valid(&to_params(c)) {
                continue;
            }
            if let Some(v) = t.median_ms() {
                m.insert(t.config_id.clone(), v);
            }
        }
        ms.push(m);
    }
    let picks: BTreeMap<String, String> = args
        .pick
        .iter()
        .filter_map(|p| p.split_once('=').map(|(b, spec)| (b.to_string(), Params::parse(spec).map(|x| cfg_from(&x).id).unwrap_or_default())))
        .collect();
    let best = |i: usize| ms[i].iter().min_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(k, v)| (k.clone(), *v));
    let ok = |i: usize, id: &str| -> bool {
        match (ms[i].get(id), best(i)) {
            (Some(v), Some((_, b))) => (*v as f64) <= b as f64 * (1.0 + args.tol),
            _ => false,
        }
    };
    // Greedy coalescing: at each segment start pick the config that stays
    // within tol for the longest run (ties: the built-in, then the fastest).
    let mut chosen: Vec<Option<String>> = vec![None; buckets.len()];
    let mut i = 0;
    while i < buckets.len() {
        if ms[i].is_empty() {
            i += 1;
            continue;
        }
        if let Some(id) = picks.get(&buckets[i]) {
            chosen[i] = Some(id.clone());
            i += 1;
            continue;
        }
        let builtin_id = cfg_from(&site.builtin(bucket_key(&buckets[i]))).id;
        let mut cand: Vec<(usize, bool, f32, String)> = ms[i]
            .keys()
            .filter(|id| ok(i, id))
            .map(|id| {
                let mut run = 0;
                while i + run < buckets.len() && !picks.contains_key(&buckets[i + run]) && ok(i + run, id) {
                    run += 1;
                }
                (run, *id == builtin_id, ms[i][id], id.clone())
            })
            .collect();
        cand.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.partial_cmp(&b.2).unwrap()));
        let (run, _, _, id) = cand[0].clone();
        for c in chosen.iter_mut().skip(i).take(run) {
            *c = Some(id.clone());
        }
        i += run.max(1);
    }
    println!("| bucket | t | built-in ms | best | best ms | chosen | chosen ms | gain vs built-in |");
    println!("|---|---|---|---|---|---|---|---|");
    let mut entries: Vec<RecordEntry> = Vec::new();
    let mut prev: Option<String> = None;
    for (i, b) in buckets.iter().enumerate() {
        let Some(id) = &chosen[i] else { continue };
        let t = bucket_key(b);
        let bid = cfg_from(&site.builtin(t)).id;
        let bms = ms[i].get(&bid).copied();
        let (best_id, best_ms) = best(i).unwrap();
        let cms = ms[i].get(id).copied().unwrap_or(f32::NAN);
        println!(
            "| {b} | {t} | {} | {best_id} | {best_ms:.4} | {id} | {cms:.4} | {} |",
            bms.map_or("-".into(), |v| format!("{v:.4}")),
            bms.map_or("-".into(), |v| format!("{:+.1}%", (v as f64 / cms as f64 - 1.0) * 100.0))
        );
        if prev.as_deref() != Some(id.as_str()) {
            let c = configs.iter().find(|c| &c.id == id).cloned().ok_or_else(|| anyhow!("pick {id} is not in the {} space", site.name()))?;
            entries.push(RecordEntry { bucket: format!("t={t}"), config: c, median_ms: cms, samples: args.samples, l2_key: None });
            prev = Some(id.clone());
        }
    }
    let distinct: std::collections::BTreeSet<&String> = chosen.iter().flatten().collect();
    println!("{} distinct config(s) over {} bucket(s); {} record entries", distinct.len(), buckets.len(), entries.len());
    if entries.is_empty() {
        bail!("no measured buckets for {}", site.name());
    }
    let ws = workspace(site, arch);
    let mut record = Record::new(&ws);
    record.entries = entries;
    record.gate = Some("bit-identical-to-builtin-v1".into());
    let out = Path::new(&args.out_dir).join(arch);
    std::fs::create_dir_all(&out)?;
    let path = out.join(format!("{}.json", site.name()));
    record.save(&path).map_err(|e| anyhow!("{e:?}"))?;
    println!("saved {}", path.display());
    Ok(())
}

fn cfg_from(p: &Params) -> Config {
    Config::new(p.0.iter().map(|(k, v)| (k.clone(), ParamValue::Int(*v))))
}

fn main() -> Result<()> {
    grout::model::enable_jit_disk_cache();
    let args = Args::parse();
    let site = Site::from_name(&args.site).ok_or_else(|| anyhow!("unknown site {}", args.site))?;
    let arch = grout::model::device_arch(0);
    if args.emit { emit(&args, site, &arch) } else { sweep(&args, site, &arch) }
}
