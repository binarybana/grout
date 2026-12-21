//! Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B`, RadixArk NVFP4; `model_type =
//! "qwen4_moe"`): a 40-layer hybrid MoE, 10 × [3 × (Gated DeltaNet → MoE),
//! 1 × (QSA sparse attention → MoE)], with 4-stream hyper-connections in
//! place of every norm and a hashed n-gram embedding (engram/PLE) at layer 1.
//! Design: `plans/done/PLAN_QWEN4.md`; architecture: `RESEARCH.md`; status: `TODO.md`.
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
//! - `simt`    (K): cuda-oxide decode kernels (SIMT GEMVs, HC / MoE / inject fusion)
//! - `verify`  (lead call sites, M2 kernels): multi-row speculative verify dispatch
//! - `draft_policy` (lead): MTP draft depth per round
//!
//! Shared conventions (PLAN §4): single sequence; a chunk covers positions
//! `pos0..pos0 + t`, `t <= t_max` (2048); activation buffers have `t_max`
//! rows and rows `>= t` are junk. Residual `X` f32 `[T, RESID]`; block input
//! `m` f16 `[T, HIDDEN]`; block output `y` f32 `[T, HIDDEN]`; `inj` f32
//! `[T, HC]`. Every state read and written by one call is ping-ponged
//! (`[D<T>; 2]` + `cur`: read `cur`, write `cur ^ 1`, flip on success).
//! Lengths go to kernels as f32 (`hint_free`).

/// `q4pdl!(launcher)`: the launcher with programmatic dependent launch when
/// `GROUT_QWEN4_PDL` is on (default; `simt::flags().pdl`). Only for cuTile
/// kernels whose every activation / `StepParams` access is token-ordered
/// after their `gdc_wait_tko` (the PDL prologue; N.2).
macro_rules! q4pdl {
    ($l:expr) => {{
        let l = $l;
        // SAFETY: the kernel orders every predecessor-dependent access after
        // its `gdc_wait_tko`.
        #[allow(unused_unsafe)]
        let l = if crate::qwen4::simt::flags().pdl { unsafe { l.programmatic_dependent_launch() } } else { l };
        l
    }};
}

pub mod config;
pub mod dense;
pub mod draft_policy;
pub mod engine;
pub mod engram;
pub mod gdn;
pub mod hc;
pub mod memlog;
pub mod moe;
pub mod mtp;
pub mod ple;
pub mod qsa;
pub mod sample;
pub mod simt;
pub mod simt_verify;
pub mod sample_rows;
pub mod verify;
pub mod vision;
pub mod vision_encoder;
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

/// Per-step scalars in device memory (PLAN_NEXT §N.1.1), read by every
/// kernel that depends on the chunk's position or length, so a captured CUDA
/// graph does not bake them in and the device can advance them itself.
///
/// Layout: `SP_WORDS` i32 words (f32 fields are stored as their bits), one
/// `[SP_WORDS]` i32 device tensor per engine ([`StepBuf`]). Kernels take it
/// as `sp: &Tensor<i32, { [-1] }>` and read word `i` with a `[1]` partition
/// load. Words (`SP_*` constants are the indices):
///
/// | word | name | meaning |
/// |---:|---|---|
/// | 0 | `pos0` | first position of the step's rows (= tokens in the caches before it) |
/// | 1 | `t` | rows in the step (1 for decode, `k + 1` for a verify) |
/// | 2 | `count` | `pos0 + t` (tokens in the caches after the step) |
/// | 3 | `parity` | ping-pong `cur` of every state (read `cur`, write `cur ^ 1`); informational until slot rings: the engine captures one graph per parity |
/// | 4 | `gdn_slot` | Phase S: GDN state slot read by row 0 (slot ring; agent A) |
/// | 5 | `conv_len` | Phase S: valid rows of the position-indexed GDN conv ring |
/// | 6 | `ple_len` | Phase S: valid rows of the PLE `gvn` history ring |
/// | 7 | `qsa_tail` | Phase S: valid rows of the QSA `ik_tail` ring |
/// | 8 | `accepted` | Phase S: rows of the last verify accepted on the device (commit) |
/// | 9 | `token` | token chosen by the last step's device sampling (`-1` = none) |
/// | 10 | `seed_lo` | sampling seed, low 32 bits (noise = hash(seed, position, token)) |
/// | 11 | `seed_hi` | sampling seed, high 32 bits |
/// | 12 | `flags` | bit 0: sample (else argmax), bit 1: presence penalty on |
/// | 13 | `top_k` | top-k (≤ `SAMPLE_K_MAX`; 0 = `SAMPLE_K_MAX`) |
/// | 14 | `inv_temp` | f32 bits: 1 / temperature |
/// | 15 | `top_p` | f32 bits: nucleus mass (1 = off) |
/// | 16 | `min_p` | f32 bits: min-p (0 = off) |
/// | 17 | `presence` | f32 bits: presence penalty |
/// | 18 | `img_end` | M-RoPE (images): cache slots below this take their rotary (T, H, W) positions from `QsaScratch::rope`; 0 = none |
/// | 19 | `rope_delta` | M-RoPE: slots `>= img_end` are text at rotary position `slot + rope_delta` (≤ 0 after an image) |
/// | 20..32 | – | reserved |
///
/// The host writes the whole struct (stream-ordered, pageable source) before
/// every eager chunk; the decode graph's last kernel advances `pos0` /
/// `count` / `parity` by `t` on the device.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StepParams {
    pub pos0: i32,
    pub t: i32,
    pub count: i32,
    pub parity: i32,
    pub gdn_slot: i32,
    pub conv_len: i32,
    pub ple_len: i32,
    pub qsa_tail: i32,
    pub accepted: i32,
    pub token: i32,
    pub seed_lo: u32,
    pub seed_hi: u32,
    pub flags: u32,
    pub top_k: i32,
    pub inv_temp: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub presence: f32,
    pub img_end: i32,
    pub rope_delta: i32,
    pub reserved: [i32; SP_WORDS - 20],
}

pub const SP_WORDS: usize = 32;
pub const SP_POS0: usize = 0;
pub const SP_T: usize = 1;
pub const SP_COUNT: usize = 2;
pub const SP_PARITY: usize = 3;
pub const SP_GDN_SLOT: usize = 4;
pub const SP_CONV_LEN: usize = 5;
pub const SP_PLE_LEN: usize = 6;
pub const SP_QSA_TAIL: usize = 7;
pub const SP_ACCEPTED: usize = 8;
pub const SP_TOKEN: usize = 9;
pub const SP_SEED_LO: usize = 10;
pub const SP_SEED_HI: usize = 11;
pub const SP_FLAGS: usize = 12;
pub const SP_TOP_K: usize = 13;
pub const SP_INV_TEMP: usize = 14;
pub const SP_TOP_P: usize = 15;
pub const SP_MIN_P: usize = 16;
pub const SP_PRESENCE: usize = 17;
pub const SP_IMG_END: usize = 18;
pub const SP_ROPE_DELTA: usize = 19;
/// `flags` bits.
pub const SP_FLAG_SAMPLE: u32 = 1;
pub const SP_FLAG_PRESENCE: u32 = 2;
const _: () = assert!(size_of::<StepParams>() == SP_WORDS * 4);

impl StepParams {
    /// A chunk of `t` rows at `pos0` (sampling fields zero).
    pub fn chunk(pos0: usize, t: usize) -> Self {
        Self { pos0: pos0 as i32, t: t as i32, count: (pos0 + t) as i32, token: -1, ..Default::default() }
    }

    pub fn words(&self) -> [i32; SP_WORDS] {
        // SAFETY: repr(C), 32 four-byte fields, no padding (asserted above).
        unsafe { std::mem::transmute(*self) }
    }
}

/// The engine's device copy of [`StepParams`] and its host mirror (what
/// the device holds once the stream has passed the last upload and every
/// device-side advance the host mirrored).
pub struct StepBuf {
    /// `[SP_WORDS]` i32.
    pub dev: D<i32>,
    pub host: StepParams,
}

impl StepBuf {
    pub fn new(stream: &Arc<Stream>) -> Result<Self> {
        Ok(Self { dev: Alloc::new(stream).zeros(&[SP_WORDS])?, host: StepParams::chunk(0, 0) })
    }

    /// Uploads the host mirror.
    pub fn upload(&self, stream: &Arc<Stream>) -> Result<()> {
        self.set(stream, &self.host)
    }

    pub fn bytes() -> usize {
        nbytes::<i32>(SP_WORDS)
    }

    /// Stream-ordered upload of `p`. The source is pageable, so the copy
    /// stages it before returning (safe to call back to back; not inside a
    /// graph capture).
    pub fn set(&self, stream: &Arc<Stream>, p: &StepParams) -> Result<()> {
        let w = p.words();
        // SAFETY: `dev` holds SP_WORDS i32; pageable source staged by the driver.
        unsafe { cutile::cuda_core::memcpy_htod_async(dptr(&self.dev), w.as_ptr(), SP_WORDS, stream) }
            .map_err(|e| anyhow!("StepParams H2D failed: {e:?}"))
    }

    /// A new buffer holding `StepParams::chunk(pos0, t)` (tests, standalone
    /// block calls; keep it alive until the stream has passed its users).
    pub fn temp(stream: &Arc<Stream>, pos0: usize, t: usize) -> Result<Self> {
        let mut b = Self::new(stream)?;
        b.set_chunk(stream, pos0, t)?;
        Ok(b)
    }

    /// Sets `pos0`, `t`, `count` (and `token = -1`) in the mirror, keeping
    /// the other words (sampling), and uploads it.
    pub fn set_chunk(&mut self, stream: &Arc<Stream>, pos0: usize, t: usize) -> Result<()> {
        let h = &mut self.host;
        (h.pos0, h.t, h.count, h.token) = (pos0 as i32, t as i32, (pos0 + t) as i32, -1);
        self.upload(stream)
    }
}

/// `anyhow` error for a stub that a workstream has not implemented yet.
#[macro_export]
macro_rules! qwen4_todo {
    ($what:expr) => {
        anyhow::bail!(concat!("qwen4: ", $what, " unimplemented"))
    };
}
