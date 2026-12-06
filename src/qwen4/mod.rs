//! Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B`, RadixArk NVFP4; `model_type =
//! "qwen4_moe"`): a 40-layer hybrid MoE, 10 × [3 × (Gated DeltaNet → MoE),
//! 1 × (QSA sparse attention → MoE)], with 4-stream hyper-connections in
//! place of every norm and a hashed n-gram embedding (engram/PLE) at layer 1.
//! Design: `PLAN.md`; architecture: `RESEARCH.md`; status: `TODO.md`.
//!
//! Module owners (PLAN §4; agents edit only their own files, `mod.rs`,
//! `engine.rs` and the struct definitions in `weights.rs` belong to the lead):
//! - `config`  (E): config.json / generation_config.json, shape constants
//! - `weights` (lead structs, E loader): `*Weights`, `load`, `load_layer`
//! - `dense`   (E): `linear_q8` / `linear_f16` dispatch
//! - `engram`  (E): host n-gram hashing and FP8 row gather from the mmap
//! - `hc`, `ple` (D): hyper-connection mixer / inject, PLE block
//! - `gdn`     (A): Gated DeltaNet block and its recurrent state
//! - `qsa`     (B): Qwen Sparse Attention block, indexer, KV cache
//! - `moe`     (C): softmax top-8 router, NVFP4 experts, shared expert
//! - `engine`  (lead): `Qwen4Engine`, the forward loop, sampling hook
//!
//! Shared conventions (PLAN §4): single sequence; a chunk covers positions
//! `pos0..pos0 + t`, `t <= t_max` (2048); activation buffers have `t_max`
//! rows and rows `>= t` are junk. Residual `X` f32 `[T, RESID]`; block input
//! `m` f16 `[T, HIDDEN]`; block output `y` f32 `[T, HIDDEN]`; `inj` f32
//! `[T, HC]`. Every state read and written by one call is ping-ponged
//! (`[D<T>; 2]` + `cur`: read `cur`, write `cur ^ 1`, flip on success).
//! Lengths go to kernels as f32 (`hint_free`).

pub mod config;
pub mod dense;
pub mod engine;
pub mod engram;
pub mod gdn;
pub mod hc;
pub mod memlog;
pub mod moe;
pub mod ple;
pub mod qsa;
pub mod weights;

pub use engine::Qwen4Engine;

#[allow(unused_imports)]
pub(crate) use crate::inkling::engine::hint_free;
/// Q8_0 dense weight (int8 + f16 scale per 32 along K), shared with Inkling.
pub use crate::inkling::weights::Q8Weight;

use anyhow::{Result, anyhow};
use cutile::api;
use cutile::cuda_async::device_operation::DeviceOp;
use cutile::cuda_core::{DeviceCopy, Stream};
use cutile::tensor::{Reshape, Tensor};
use std::sync::Arc;

/// A device tensor shared between owners.
pub type D<T> = Arc<Tensor<T>>;

/// Stream-ordered allocator for scratch / state buffers that counts what it
/// allocated, so each `*Scratch::new` can check its own `bytes()`.
pub struct Alloc<'s> {
    pub stream: &'s Arc<Stream>,
    pub bytes: usize,
}

impl<'s> Alloc<'s> {
    pub fn new(stream: &'s Arc<Stream>) -> Self {
        Self { stream, bytes: 0 }
    }

    /// A zero-filled `shape` tensor (rank <= 4).
    pub fn zeros<T: cutile::DType + DeviceCopy>(&mut self, shape: &[usize]) -> Result<D<T>> {
        self.bytes += shape.iter().product::<usize>() * size_of::<T>();
        let t = api::zeros::<T>(shape)
            .sync_on(self.stream)
            .map_err(|e| anyhow!("device alloc of {shape:?} failed: {e:?}"))?;
        Ok(Arc::new(t))
    }

    /// A ping-pong pair of zero-filled `shape` tensors.
    pub fn pair<T: cutile::DType + DeviceCopy>(&mut self, shape: &[usize]) -> Result<[D<T>; 2]> {
        Ok([self.zeros(shape)?, self.zeros(shape)?])
    }

    /// A device copy of `host`, viewed as `shape`.
    pub fn upload<T: cutile::DType + DeviceCopy + Send + Sync + Clone + 'static>(
        &mut self,
        host: Vec<T>,
        shape: &[usize],
    ) -> Result<D<T>> {
        anyhow::ensure!(host.len() == shape.iter().product::<usize>(), "upload {shape:?} of {}", host.len());
        self.bytes += host.len() * size_of::<T>();
        let t = api::copy_host_vec_to_device(&Arc::new(host))
            .sync_on(self.stream)
            .map_err(|e| anyhow!("H2D copy failed: {e:?}"))?;
        Ok(Arc::new(t.reshape(shape).map_err(|e| anyhow!("reshape failed: {e:?}"))?))
    }
}

/// Bytes of `elems` values of `T` (for the `bytes()` functions).
pub const fn nbytes<T>(elems: usize) -> usize {
    elems * size_of::<T>()
}

pub fn dptr<T: cutile::DType>(t: &Tensor<T>) -> u64 {
    t.device_pointer().cu_deviceptr()
}

/// Zeroes all of `t` on `stream` (state resets).
pub fn zero<T: cutile::DType>(stream: &Arc<Stream>, t: &Tensor<T>) -> Result<()> {
    let bytes = t.shape().iter().map(|&d| d as usize).product::<usize>() * size_of::<T>();
    // SAFETY: `t` is a live allocation of `bytes` bytes; the caller keeps it
    // alive until the stream passes the memset.
    unsafe { cutile::cuda_core::memset_d8_async(dptr(t), 0, bytes, stream) }
        .map_err(|e| anyhow!("memset failed: {e:?}"))
}

/// Rows `row0..row0 + rows` of a row-major 2D tensor as a borrowed
/// `[rows, cols]` view (e.g. the last row of `X` for the final mixer).
///
/// SAFETY: the view must not outlive `t`'s allocation.
pub unsafe fn rows_view<T: cutile::DType>(t: &Tensor<T>, row0: usize, rows: usize) -> D<T> {
    let cols = t.shape()[1] as usize;
    debug_assert!(row0 + rows <= t.shape()[0] as usize);
    let ptr = dptr(t) + (row0 * cols * size_of::<T>()) as u64;
    let ctx = t.context().clone();
    Arc::new(unsafe { Tensor::borrow_raw_parts(ptr, ctx, vec![rows as i32, cols as i32], vec![cols as i32, 1]) })
}

/// `anyhow` error for a stub that a workstream has not implemented yet.
#[macro_export]
macro_rules! qwen4_todo {
    ($what:expr) => {
        anyhow::bail!(concat!("qwen4: ", $what, " unimplemented"))
    };
}
