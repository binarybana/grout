//! Shared by `glimmer_attn` and `glimmer_kv`: deterministic projections, a host f64 reference of the attention block,
//! and a small runner over `GlimmerKv` + `attention`.
#![allow(dead_code)]

use anyhow::{Result, anyhow};
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream, memcpy_dtoh_async, memcpy_htod_async};
use cutile::tensor::{Tensor, ToHostVec};
use grout::glimmer::attn::*;
use grout::glimmer::kv::*;
use grout::qwen4::{Alloc, D, StepBuf, dptr};
use rayon::prelude::*;
use std::ops::Range;
use std::sync::Arc;

/// The device, with the fast attention kernels: the tests compare them with the reference path.
pub fn gpu() -> Option<Arc<Stream>> {
    match Context::device_count() {
        Ok(n) if n > 0 => {
            if !grout::glimmer::weights::fast_path() {
                return None;
            }
            Some(Context::new(0).expect("CUDA context").new_stream().expect("CUDA stream"))
        }
        _ => {
            grout::glimmer::weights::skip("no CUDA device");
            None
        }
    }
}

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// The fused projection row of position `p` in `layer`: roughly normal values, with per-channel-group scales on K / V
/// so the NVFP4 block scales vary. `seed` distinguishes histories.
pub fn proj_row(seed: u64, layer: usize, p: usize) -> Vec<f32> {
    let base = mix(seed.wrapping_mul(0x9e3779b97f4a7c15) ^ ((layer as u64) << 40) ^ p as u64);
    (0..QKVG_ROWS)
        .map(|c| {
            let h = mix(base.wrapping_add((c as u64).wrapping_mul(0x9e3779b97f4a7c15)));
            let u = |s: u32| ((h >> s) & 0xffff) as f32 / 65536.0 - 0.5;
            let x = (u(0) + u(16) + u(32) + u(48)) * 1.73;
            if (Q_DIM..Q_DIM + 512).contains(&c) { x * [0.1, 1.0, 3.0, 0.5][(c / 16) % 4] } else { x }
        })
        .collect()
}

pub fn r16(x: f64) -> f64 {
    f16::from_f64(x).to_f64()
}

/// Positive e4m3 values `2^-9 ..= 448`, ascending, with their bytes.
fn e4m3(b: u8) -> f32 {
    let (e, m) = ((b >> 3) as i32, (b & 7) as f32);
    if e == 0 { m / 8.0 * 2f32.powi(-6) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) }
}

/// Host NVFP4 encode of one 16-channel group: (codes with sign bit 3, scale byte).
pub fn nvfp4_group(x: &[f32]) -> ([u8; 16], u8) {
    let amax = x.iter().fold(0.0f32, |a, v| a.max(v.abs()));
    let s = (amax / 6.0).clamp(2f32.powi(-9), 448.0);
    // Nearest, ties to the even byte.
    let byte = (1u8..=0x7e)
        .min_by(|&a, &b| {
            let (da, db) = ((e4m3(a) - s).abs(), (e4m3(b) - s).abs());
            da.total_cmp(&db).then((a & 1).cmp(&(b & 1)))
        })
        .unwrap();
    let sv = e4m3(byte);
    const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mut c = [0u8; 16];
    for (c, &v) in c.iter_mut().zip(x) {
        let a = v.abs() as f64 / sv as f64;
        let k = (0u8..8)
            .min_by(|&i, &j| {
                let (di, dj) = ((MAG[i as usize] as f64 - a).abs(), (MAG[j as usize] as f64 - a).abs());
                di.total_cmp(&dj).then((i & 1).cmp(&(j & 1)))
            })
            .unwrap();
        *c = k | if v.is_sign_negative() { 8 } else { 0 };
    }
    (c, byte)
}

pub fn nvfp4_value(code: u8, scale: u8) -> f64 {
    const MAG: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = MAG[(code & 7) as usize] * e4m3(scale) as f64;
    if code & 8 != 0 { -v } else { v }
}

fn norm(x: &[f32]) -> Vec<f64> {
    let ms = x.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / x.len() as f64;
    let r = 1.0 / (ms + 1e-5).sqrt();
    x.iter().map(|&v| v as f64 * r).collect()
}

fn rope(x: &mut [f64], p: usize, invf: &[f32]) {
    for i in 0..64 {
        let (s, c) = ((p as f32 * invf[i]) as f64).sin_cos();
        let (a, b) = (x[i], x[i + 64]);
        x[i] = a * c - b * s;
        x[i + 64] = b * c + a * s;
    }
}

/// K or V of one position as later queries read it.
pub struct HostRow {
    /// `[head][channel]`, exact f16.
    pub k: [Vec<f64>; 2],
    pub v: [Vec<f64>; 2],
    /// After an NVFP4 round trip.
    pub kq: [Vec<f64>; 2],
    pub vq: [Vec<f64>; 2],
}

pub struct HostRef {
    pub seed: u64,
    pub layer: usize,
    pub local: bool,
    pub rows: Vec<HostRow>,
    invf: [f32; 64],
}

impl HostRef {
    /// Reference caches of positions `0..n`. `k_f32`-level rounding is f32 as on the device.
    pub fn new(seed: u64, layer: usize, local: bool, n: usize) -> Self {
        let invf = rope_inv_freq();
        let q4 = |x: &[f64]| -> Vec<f64> {
            x.chunks(16)
                .flat_map(|g| {
                    let g: Vec<f32> = g.iter().map(|&v| v as f32).collect();
                    let (c, s) = nvfp4_group(&g);
                    c.map(|c| nvfp4_value(c, s))
                })
                .collect()
        };
        let rows = (0..n)
            .into_par_iter()
            .map(|p| {
                let r = proj_row(seed, layer, p);
                let k = [0, 1].map(|h| {
                    let mut k = norm(&r[Q_DIM + h * 128..][..128]);
                    if local {
                        rope(&mut k, p, &invf);
                    }
                    k
                });
                let v = [0, 1].map(|h| r[Q_DIM + 256 + h * 128..][..128].iter().map(|&x| x as f64).collect::<Vec<f64>>());
                let f = |x: &[Vec<f64>; 2]| [0, 1].map(|h| x[h].iter().map(|&x| r16(x)).collect::<Vec<f64>>());
                let q = |x: &[Vec<f64>; 2]| [0, 1].map(|h| q4(&x[h]));
                HostRow { k: f(&k), v: f(&v), kq: q(&k), vq: q(&v) }
            })
            .collect();
        Self { seed, layer, local, rows, invf }
    }

    /// The gated output row of position `p`. Keys `>= exact_from` are read exact, earlier ones quantized when `nv`.
    pub fn out(&self, p: usize, window: usize, nv: bool, exact_from: usize) -> Vec<f64> {
        let r = proj_row(self.seed, self.layer, p);
        let lo = if self.local { (p + 1).saturating_sub(window) } else { 0 };
        let mut out = vec![0.0; Q_DIM];
        out.par_chunks_mut(128).enumerate().for_each(|(h, o)| {
            let mut q = norm(&r[h * 128..][..128]);
            if self.local {
                rope(&mut q, p, &self.invf);
            }
            let q: Vec<f64> = q.into_iter().map(r16).collect();
            let kvh = h / 16;
            let pick = |j: usize| {
                let row = &self.rows[j];
                if nv && j < exact_from { (&row.kq[kvh], &row.vq[kvh]) } else { (&row.k[kvh], &row.v[kvh]) }
            };
            let s: Vec<f64> =
                (lo..=p).map(|j| pick(j).0.iter().zip(&q).map(|(a, b)| a * b).sum::<f64>() * 3.87 / 128f64.sqrt()).collect();
            let mx = s.iter().cloned().fold(f64::MIN, f64::max);
            let mut z = 0.0;
            for (i, s) in s.iter().enumerate() {
                let w = (s - mx).exp();
                z += w;
                for (o, v) in o.iter_mut().zip(pick(lo + i).1) {
                    *o += w * v;
                }
            }
            let gate = &r[Q_DIM + 512 + h * 128..][..128];
            for (o, &g) in o.iter_mut().zip(gate) {
                *o = *o / z / (1.0 + (-g as f64).exp());
            }
        });
        out
    }
}

pub fn rel_l2(got: &[f16], want: &[f64]) -> f64 {
    let (mut e, mut n) = (0.0, 0.0);
    for (g, w) in got.iter().zip(want) {
        e += (g.to_f64() - w).powi(2);
        n += w * w;
    }
    (e / n.max(1e-30)).sqrt()
}

/// Two layers (local, global) with their attention inputs generated on the host.
pub struct Rig {
    pub stream: Arc<Stream>,
    pub kv: GlimmerKv,
    pub sc: AttnScratch,
    pub x: Option<KvExpand>,
    pub step: StepBuf,
    proj: D<f32>,
    pub out: D<f16>,
    pub seed: u64,
    pub path: AttnPath,
}

pub fn cfg(max_seq: usize, t_max: usize, fmt: &str) -> KvConfig {
    let mut c = KvConfig::glimmer(max_seq, t_max).with_format(fmt).unwrap();
    c.kinds = vec![LayerKind::Local, LayerKind::Global];
    c
}

impl Rig {
    pub fn new(stream: &Arc<Stream>, c: KvConfig, seed: u64, path: AttnPath) -> Result<Self> {
        let r = c.t_max.next_multiple_of(ROW_PAD);
        let mut a = Alloc::new(stream);
        Ok(Self {
            stream: stream.clone(),
            sc: AttnScratch::new(stream, c.t_max)?,
            x: if c.expands() { Some(KvExpand::new(stream, c.max_seq, c.t_max, c.fp8_prefill())?) } else { None },
            kv: GlimmerKv::new(stream, c)?,
            step: StepBuf::new(stream)?,
            proj: a.zeros(&[r, QKVG_ROWS])?,
            out: a.zeros(&[r, Q_DIM])?,
            seed,
            path,
        })
    }

    /// Uploads the projections of `layer` for positions `ps` into the rig's `proj` (drained).
    pub fn load(&self, layer: usize, ps: Range<usize>) -> Result<()> {
        let rows: Vec<f32> = ps.into_par_iter().flat_map_iter(|p| proj_row(self.seed, layer, p)).collect();
        write(&self.stream, dptr(&self.proj), &rows)
    }

    /// Records one layer's attention into `ctx` (inputs loaded, block open).
    pub fn record(&self, ctx: &ExecutionContext, layer: usize, t: usize) -> Result<()> {
        attention(ctx, &self.step.dev, t, &self.kv, layer, &self.proj, &self.sc, self.x.as_ref(), &self.out, self.path)
    }

    pub fn out_rows(&self, t: usize) -> Result<Vec<Vec<f16>>> {
        Ok(read(&self.stream, dptr(&self.out), t * Q_DIM)?.chunks(Q_DIM).map(|c| c.to_vec()).collect())
    }

    /// One block of the next `t` positions through both layers, then `commit(keep)`. Returns `[layer][row]` outputs.
    pub fn block(&mut self, t: usize, keep: usize) -> Result<Vec<Vec<Vec<f16>>>> {
        let pos0 = self.kv.begin_block(t)?;
        self.step.set_chunk(&self.stream, pos0, t)?;
        let mut res = Vec::new();
        for layer in 0..self.kv.layers.len() {
            self.load(layer, pos0..pos0 + t)?;
            {
                let ctx = ExecutionContext::new(self.stream.clone());
                self.record(&ctx, layer, t)?;
                sync(&self.stream)?;
            }
            res.push(self.out_rows(t)?);
        }
        self.kv.commit(keep)?;
        Ok(res)
    }

    /// One committed block of the given projection rows through `layer` only.
    pub fn raw_block(&mut self, layer: usize, rows: &[f32]) -> Result<Vec<Vec<f16>>> {
        let t = rows.len() / QKVG_ROWS;
        let pos0 = self.kv.begin_block(t)?;
        self.step.set_chunk(&self.stream, pos0, t)?;
        write(&self.stream, dptr(&self.proj), rows)?;
        {
            let ctx = ExecutionContext::new(self.stream.clone());
            self.record(&ctx, layer, t)?;
            sync(&self.stream)?;
        }
        self.kv.commit(t)?;
        self.out_rows(t)
    }

    /// Commits positions `len..n` in chunks of at most `chunk`; returns every row's output.
    pub fn feed(&mut self, n: usize, chunk: usize) -> Result<Vec<Vec<Vec<f16>>>> {
        let mut res: Vec<Vec<Vec<f16>>> = vec![Vec::new(); self.kv.layers.len()];
        while self.kv.len() < n {
            let t = chunk.min(n - self.kv.len());
            for (a, b) in res.iter_mut().zip(self.block(t, t)?) {
                a.extend(b);
            }
        }
        Ok(res)
    }

    /// Raw bytes of the cache rows holding positions `ps` of `layer`, `[block][position]`.
    pub fn cache(&self, layer: usize, ps: Range<usize>) -> Result<Vec<Vec<u8>>> {
        let l = &self.kv.layers[layer];
        let mut res = Vec::new();
        for (base, rb) in tensors(l) {
            let all: Vec<u8> = read(&self.stream, base, KV_BLOCKS * l.rows * rb)?;
            for b in 0..KV_BLOCKS {
                for p in ps.clone() {
                    let r = b * l.rows + if l.kind == LayerKind::Local { p % l.rows } else { p };
                    res.push(all[r * rb..(r + 1) * rb].to_vec());
                }
            }
        }
        Ok(res)
    }

    /// Overwrites every cache row that holds no committed, still visible position: `pattern` picks NaN, +inf or the
    /// largest finite value.
    pub fn poison(&self, pattern: usize) -> Result<()> {
        let n = self.kv.len();
        for l in &self.kv.layers {
            let mut dead = vec![true; l.rows];
            let lo = if l.kind == LayerKind::Local { (n + 1).saturating_sub(self.kv.config().window) } else { 0 };
            (lo..n).for_each(|p| dead[if l.kind == LayerKind::Local { p % l.rows } else { p }] = false);
            for (i, (base, rb)) in tensors(l).into_iter().enumerate() {
                let mut all: Vec<u8> = read(&self.stream, base, KV_BLOCKS * l.rows * rb)?;
                let w: [u8; 2] = match (l.format, i) {
                    (KvFormat::F16, _) => [0x7e00u16, 0x7c00, 0xfbff][pattern % 3].to_le_bytes(),
                    (KvFormat::Nvfp4, 0) => [0xf7; 2],
                    _ => [[0x7f; 2], [0xff; 2], [0x7e; 2]][pattern % 3],
                };
                for (r, row) in all.chunks_mut(rb).enumerate() {
                    if dead[r % l.rows] {
                        row.chunks_mut(2).for_each(|c| c.copy_from_slice(&w[..c.len()]));
                    }
                }
                write(&self.stream, base, &all)?;
            }
        }
        Ok(())
    }
}

/// (device address, row bytes) of the tensors a layer really uses.
fn tensors(l: &LayerKv) -> Vec<(u64, usize)> {
    match l.format {
        KvFormat::F16 => vec![(dptr(&l.kv), 256)],
        KvFormat::Nvfp4 => vec![(dptr(&l.kv4), 64), (dptr(&l.kv4s), 8)],
    }
}

/// Zeroes every cache row of `layer` (NVFP4: code 0 at any scale is 0).
pub fn zero_cache(r: &Rig, layer: usize) -> Result<()> {
    let l = &r.kv.layers[layer];
    for (base, rb) in tensors(l) {
        // SAFETY: the whole live allocation.
        unsafe { cutile::cuda_core::memset_d8_async(base, 0, KV_BLOCKS * l.rows * rb, &r.stream) }.map_err(|e| anyhow!("{e:?}"))?;
    }
    sync(&r.stream)
}

pub fn sync(s: &Arc<Stream>) -> Result<()> {
    #[allow(unused_unsafe)]
    unsafe { s.synchronize() }.map_err(|e| anyhow!("{e:?}"))
}

pub fn read<T: Copy + Default>(s: &Arc<Stream>, src: u64, n: usize) -> Result<Vec<T>> {
    let mut v = vec![T::default(); n];
    // SAFETY: the caller passes `n` live elements; drained before returning.
    unsafe { memcpy_dtoh_async(v.as_mut_ptr(), src, n, s) }.map_err(|e| anyhow!("{e:?}"))?;
    sync(s)?;
    Ok(v)
}

pub fn write<T: Copy>(s: &Arc<Stream>, dst: u64, v: &[T]) -> Result<()> {
    // SAFETY: as `read`.
    unsafe { memcpy_htod_async(dst, v.as_ptr(), v.len(), s) }.map_err(|e| anyhow!("{e:?}"))?;
    sync(s)
}

pub fn host<T: cutile::DType + Send + Sync + Clone + 'static>(s: &Arc<Stream>, t: &Arc<Tensor<T>>) -> Result<Vec<T>> {
    Ok(t.clone().to_host_vec().sync_on(s)?)
}

pub fn bits(v: &[Vec<f16>]) -> Vec<Vec<u16>> {
    v.iter().map(|r| r.iter().map(|x| x.to_bits()).collect()).collect()
}
