//! The fused Viterbi search of the trellis quantizer: host side of `oxide-kernels/src/trellis_quant.rs`.
//!
//! Work comes in chunks of blocks that share one row of importance weights. Two chunks are in flight, so the host prepares
//! one (weights, candidate scales) and packs another while the GPU searches.

use super::dflash::allow_smem;
use super::trellis::{BLOCK_LEN, INV_SQRT_85, STEPS, ScaleMode, TrellisSpec, make_block_candidates, num_candidates};
use super::weights::{alloc, dptr};
use anyhow::{Result, anyhow, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::ExecutionContext;
use cutile::cuda_async::launch::AsyncKernelLaunchBuilder;
use cutile::cuda_core::{Event, Function, LaunchConfig, PinnedHostBuffer, Stream, memcpy_dtoh_async, memcpy_htod_async};
use cutile::tensor::Tensor;
use rayon::prelude::*;
use std::sync::Arc;

/// Problems (a block with one scale) per CTA of the search, `P` there.
const PROBLEMS: usize = 20;
/// Warps per CTA of the traceback.
const WARPS: usize = 4;

/// Results for the blocks of one chunk.
pub struct ChunkOut<'a> {
    /// `[blocks, 64]`.
    pub syms: &'a [u8],
    pub init: &'a [i32],
    pub scales: &'a [f16],
    /// `[blocks, 128]`, empty unless asked for.
    pub recon: &'a [f16],
    /// Per block: sums of `h w^2`, `h err^2` and `err^2`, and the largest `|err|`.
    pub stats: &'a [[f32; 4]],
}

/// Buffers of one chunk in flight.
struct Slot {
    /// `w [blocks, 128]`, `sqrt(85) / scale [problems]`, `scale [problems]`, `h [128]`.
    input: PinnedHostBuffer<f32>,
    dev_in: Tensor<f32>,
    /// `stats`, `init`, `scales`, `syms`, `recon`.
    output: PinnedHostBuffer<u8>,
    dev_out: Tensor<u8>,
    done: Event,
}

pub struct FusedViterbi {
    stream: Arc<Stream>,
    spec: TrellisSpec,
    free_init: bool,
    refine: bool,
    max_blocks: usize,
    problems: usize,
    /// Costs of the search, `[problems, kept steps, states]`.
    hist: Tensor<f32>,
    slots: [Slot; 2],
    search: Arc<Function>,
    trace: Arc<Function>,
}

fn cu<E: std::fmt::Debug>(what: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("trellis quantizer, {what}: {e:?}")
}

/// Byte offsets of the output arrays for up to `n` blocks, and the end.
fn out_offsets(n: usize) -> [usize; 6] {
    let mut at = [0; 6];
    for (i, len) in [16, 4, 2, STEPS, 2 * BLOCK_LEN].into_iter().enumerate() {
        at[i + 1] = (at[i] + len * n).next_multiple_of(16);
    }
    at
}

impl FusedViterbi {
    /// Whether there are kernels for `spec`, and the PTX.
    pub fn available(spec: TrellisSpec) -> bool {
        matches!((spec.l, spec.r), (14, 5) | (16, 6 | 7)) && crate::inkling::simt::ptx().is_some()
    }

    pub fn new(stream: Arc<Stream>, spec: TrellisSpec, free_init: bool, refine: bool, max_blocks: usize, max_cands: usize) -> Result<Self> {
        let problems = (max_blocks * max_cands).next_multiple_of(PROBLEMS);
        // As the kernels' STRIDE.
        let kept = if spec.r == 7 { STEPS } else { STEPS / 2 };
        let n_in = max_blocks * BLOCK_LEN + 2 * problems + BLOCK_LEN;
        let n_out = out_offsets(max_blocks)[5];
        let slot = || -> Result<Slot> {
            let c = stream.context();
            Ok(Slot {
                input: PinnedHostBuffer::zeroed(c, n_in).map_err(cu("pinned memory"))?,
                dev_in: alloc(&stream, &[n_in])?,
                output: PinnedHostBuffer::zeroed(c, n_out).map_err(cu("pinned memory"))?,
                dev_out: alloc(&stream, &[n_out])?,
                done: c.new_event_with_flags(None).map_err(cu("event"))?,
            })
        };
        let f = |k: &str| super::simt_gemv::function(&format!("tq_{k}_l{}_r{}", spec.l, spec.r));
        let (search, trace) = (f("viterbi")?, f("traceback")?);
        allow_smem(&search, 4 * (spec.states() * PROBLEMS) as u32)?;
        allow_smem(&trace, 4 * (spec.states() * WARPS) as u32)?;
        Ok(Self {
            hist: alloc(&stream, &[problems, kept, spec.states()])?,
            slots: [slot()?, slot()?],
            stream,
            spec,
            free_init,
            refine,
            max_blocks,
            problems,
            search,
            trace,
        })
    }

    /// Quantizes `chunks` chunks: chunk `i` is `blocks(i)` blocks with the importance weights `h(i)` (`[128]`, `None`: all
    /// equal), and `fill(i, b, dst)` writes its block `b`. `done(i, ..)` gets the results in order.
    #[allow(clippy::too_many_arguments)]
    pub fn run<'h>(
        &mut self,
        chunks: usize,
        blocks: &dyn Fn(usize) -> usize,
        h: &dyn Fn(usize) -> Option<&'h [f32]>,
        fill: &(dyn Fn(usize, usize, &mut [f32]) + Sync),
        mode: ScaleMode,
        c_max: f32,
        recon: bool,
        done: &mut dyn FnMut(usize, ChunkOut),
    ) -> Result<()> {
        for i in 0..chunks + 2 {
            if i >= 2 {
                self.finish(i - 2, blocks(i - 2), recon, done)?;
            }
            if i < chunks {
                self.submit(i, blocks(i), h(i), fill, mode, c_max, recon)?;
            }
        }
        Ok(())
    }

    fn finish(&mut self, i: usize, nb: usize, recon: bool, done: &mut dyn FnMut(usize, ChunkOut)) -> Result<()> {
        let s = &self.slots[i % 2];
        s.done.synchronize().map_err(cu("wait"))?;
        let at = out_offsets(nb);
        fn part<T>(b: &[u8], at: usize, n: usize) -> &[T] {
            let b = &b[at..at + n * size_of::<T>()];
            assert!(b.as_ptr().cast::<T>().is_aligned());
            // SAFETY: in bounds and aligned; plain numbers.
            unsafe { std::slice::from_raw_parts(b.as_ptr().cast(), n) }
        }
        let b = s.output.as_slice();
        done(
            i,
            ChunkOut {
                stats: part(b, at[0], nb),
                init: part(b, at[1], nb),
                scales: part(b, at[2], nb),
                syms: part(b, at[3], nb * STEPS),
                recon: part(b, at[4], if recon { nb * BLOCK_LEN } else { 0 }),
            },
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn submit(
        &mut self,
        i: usize,
        nb: usize,
        h: Option<&[f32]>,
        fill: &(dyn Fn(usize, usize, &mut [f32]) + Sync),
        mode: ScaleMode,
        c_max: f32,
        recon: bool,
    ) -> Result<()> {
        let nc = num_candidates(mode);
        let nq = (nb * nc).next_multiple_of(PROBLEMS);
        ensure!(nb > 0 && nb <= self.max_blocks && nq <= self.problems, "{nb} blocks with {nc} scales do not fit the quantizer");
        let s = &mut self.slots[i % 2];
        // Only ratios matter.
        let mut hv = [1.0f32; BLOCK_LEN];
        if let Some(h) = h {
            ensure!(h.len() == BLOCK_LEN && h.iter().all(|v| v.is_finite() && *v >= 0.0), "importance weights");
            let mean = h.iter().map(|&v| v as f64).sum::<f64>() / BLOCK_LEN as f64;
            if mean > 0.0 {
                hv = std::array::from_fn(|j| (h[j] as f64 / mean) as f32);
            }
        }
        let n_in = nb * BLOCK_LEN + 2 * nq + BLOCK_LEN;
        {
            let (w, rest) = s.input.as_mut_slice()[..n_in].split_at_mut(nb * BLOCK_LEN);
            let (inv, rest) = rest.split_at_mut(nq);
            let (scale, hd) = rest.split_at_mut(nq);
            hd.copy_from_slice(&hv);
            inv[nb * nc..].fill(0.0);
            scale[nb * nc..].fill(0.0);
            w.par_chunks_exact_mut(BLOCK_LEN)
                .zip(inv.par_chunks_exact_mut(nc))
                .zip(scale.par_chunks_exact_mut(nc))
                .enumerate()
                .with_min_len(64)
                .for_each(|(b, ((w, inv), scale))| {
                    fill(i, b, w);
                    make_block_candidates(w, &hv, mode, c_max, scale);
                    inv.iter_mut().zip(scale).for_each(|(v, s)| *v = 1.0 / (*s * INV_SQRT_85));
                });
        }
        let d = dptr(&s.dev_in);
        let (w, inv) = (d, d + 4 * (nb * BLOCK_LEN) as u64);
        let (scale, hd) = (inv + 4 * nq as u64, inv + 8 * nq as u64);
        let at = out_offsets(nb);
        let o = dptr(&s.dev_out);
        let p = |k: usize| o + at[k] as u64;
        let ctx = ExecutionContext::new(self.stream.clone());
        let states = self.spec.states();
        // SAFETY: the slot's buffers hold `nb` blocks, `hist` `nq` problems; nothing touches them before `done`, and launches
        // of both slots are ordered on one stream.
        unsafe {
            memcpy_htod_async(d, s.input.as_ptr(), n_in, &self.stream).map_err(cu("upload"))?;
            let mut k = AsyncKernelLaunchBuilder::new(self.search.clone());
            k.push_args((dptr(&self.hist), w, inv, hd, nb as u32, nc as u32, self.free_init as u32));
            k.set_launch_config(LaunchConfig {
                grid_dim: ((nq / PROBLEMS) as u32, 1, 1),
                block_dim: (states as u32 / 4, 1, 1),
                shared_mem_bytes: 4 * (states * PROBLEMS) as u32,
            });
            k.execute(&ctx).map_err(cu("search"))?;
            let mut k = AsyncKernelLaunchBuilder::new(self.trace.clone());
            k.push_args((p(3), p(1), p(2), if recon { p(4) } else { 0 }, p(0), dptr(&self.hist), w, inv, scale, hd));
            k.push_args((nb as u32, nc as u32, self.free_init as u32, self.refine as u32));
            k.set_launch_config(LaunchConfig {
                grid_dim: (nb.div_ceil(WARPS) as u32, 1, 1),
                block_dim: (32 * WARPS as u32, 1, 1),
                shared_mem_bytes: 4 * (states * WARPS) as u32,
            });
            k.execute(&ctx).map_err(cu("traceback"))?;
            memcpy_dtoh_async(s.output.as_mut_ptr(), o, at[if recon { 5 } else { 4 }], &self.stream).map_err(cu("download"))?;
        }
        s.done.record(&self.stream).map_err(cu("event"))?;
        Ok(())
    }
}

impl Drop for FusedViterbi {
    fn drop(&mut self) {
        // A failed run may leave launches behind that use the buffers.
        let _ = self.stream.synchronize();
    }
}
