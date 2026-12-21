//! Dense W4A16 NVFP4 projections for decode (1 row) and speculative verify
//! (2-16 rows), and the sandwich-norm glue around the residual.
//!
//! [`project`] computes `out[q, r] = epilogue(sum_j W[r, j] * x[q, j])` for
//! `q < nr` straight from the packed checkpoint weights. With the cuda-oxide
//! PTX it runs the tensor-core kernels of `oxide-kernels/src/glimmer.rs`;
//! without it (or with `GROUT_GLIMMER_SIMT=0`) the cuTile GEMV below, one CTA
//! per (row tile, activation row).
//!
//! # Numerical contract
//! SIMT, per output row `r` and activation row `q`:
//! 1. `a[j] = f16(e2m1(code) * 2^-14 * e4m3(scale) * 64)`: exact, no rounding;
//! 2. `acc += a[j] * x[j]` by `mma.sync.m16n8k16` (f16 in, f32 accumulate) in
//!    a fixed order of k: warp `i` of `W` takes the 128-value spans
//!    `i, i + W, ...`;
//! 3. the `W` partial sums added in warp order (f32);
//! 4. `y = acc * (weight_scale_2 * 256)`, rounded once;
//! 5. epilogue in f32: none, `silu(y_gate) * y_up` then one cast to f16, or
//!    `cap * tanh(y * mult / cap)`.
//!
//! `W` depends on the projection only ([`geometry`]), so a row has the same
//! bits for every `nr` in `1..=16` and every position in the block. The staged
//! path (`nvfp4_to_f16` + cuBLAS) rounds each fully scaled weight to f16 first
//! and is therefore close but not bit-equal; so is the cuTile fallback (which
//! is itself bit-identical across `nr`).
//!
//! # PDL
//! The kernels load weights before `griddepcontrol.wait` and everything else
//! after it, except [`glue`], which also loads `h` early.
#![allow(clippy::too_many_arguments)]
// The DSL needs a tile bound before a scalar `if` assigns it in both arms.
#![allow(unused_assignments)]

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Result, anyhow, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Function, f4e2m1fnx2, f8e4m3fn};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;

#[cutile::module]
pub mod glimmer_gemv_kernels {
    use cutile::core::*;

    /// `sum_j w[r, j] * s[r, j / 16] * x[q, j]` for the `BR` rows of tile
    /// `rt`: each 16-value block first, then its scale.
    fn row_dots<const BR: i32, const BK: i32, const BKP: i32, const BKS: i32>(
        x: &Tensor<f16, { [-1, -1] }>,
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s: &Tensor<f8e4m3fn, { [-1, -1] }>,
        rt: i32,
        q: i32,
        k_tiles: i32,
    ) -> Tile<f32, { [BR] }> {
        let wp = w.partition(const_shape![BR, BKP]);
        let sp = s.partition(const_shape![BR, BKS]);
        let xp = x.partition(const_shape![1, BK]);
        let mut acc: Tile<f32, { [BR, BKS] }> = constant(0.0f32, const_shape![BR, BKS]);
        for kk in 0i32..k_tiles {
            let packed: Tile<f4e2m1fnx2, { [BR, BKP] }> = wp.load_pipelined::<4>([rt, kk]);
            let codes: Tile<f4e2m1fn, { [BR, BK] }> = packed.unpack(const_shape![BR, BK]);
            let wv: Tile<f32, { [BR, BK] }> = convert_tile(codes);
            let sc8: Tile<f8e4m3fn, { [BR, BKS] }> = sp.load_pipelined::<4>([rt, kk]);
            let sc: Tile<f32, { [BR, BKS] }> = convert_tile(sc8);
            let x16: Tile<f16, { [1, BK] }> = xp.load([q, kk]);
            let xv: Tile<f32, { [1, BK] }> = convert_tile(x16);
            let p: Tile<f32, { [BR, BK] }> = wv * xv.broadcast(const_shape![BR, BK]);
            let p3: Tile<f32, { [BR, BKS, 16] }> = p.reshape(const_shape![BR, BKS, 16]);
            let blk: Tile<f32, { [BR, BKS] }> = reduce_sum(p3, 2i32);
            acc = acc + blk * sc;
        }
        let acc: Tile<f32, { [BR] }> = reduce_sum(acc, 1i32);
        acc
    }

    /// f32 `out[q, r] = y`, or with `SOFTCAP == 1` `cap * tanh(y * mult / cap)`.
    /// Grid: (m / BR, nr).
    #[cutile::entry(print_ir = false)]
    unsafe fn glimmer_w4_gemv<const BR: i32, const BK: i32, const BKP: i32, const BKS: i32, const SOFTCAP: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        x: &Tensor<f16, { [-1, -1] }>,
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s: &Tensor<f8e4m3fn, { [-1, -1] }>,
        g2: f32,
        mult: f32,
        cap: f32,
        k_tiles: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let acc: Tile<f32, { [BR] }> = row_dots::<BR, BK, BKP, BKS>(x, w, s, pid.0, pid.1, k_tiles);
        let mut y: Tile<f32, { [BR] }> = acc * broadcast_scalar(g2, const_shape![BR]);
        if SOFTCAP == 1 {
            let c: Tile<f32, { [BR] }> = broadcast_scalar(cap, const_shape![BR]);
            y = tanh(true_div(y * broadcast_scalar(mult, const_shape![BR]), c)) * c;
        }
        let mut op = unsafe { out.partition_full_mut(const_shape![1, BR]) };
        op.store(y.reshape(const_shape![1, BR]), [pid.1, pid.0]);
    }

    /// f16 `out[q, i] = silu(y[i]) * y[i + m / 2]`. Grid: (m / 2 / BR, nr).
    #[cutile::entry(print_ir = false)]
    unsafe fn glimmer_w4_swiglu<const BR: i32, const BK: i32, const BKP: i32, const BKS: i32>(
        out: &Tensor<f16, { [-1, -1] }>,
        x: &Tensor<f16, { [-1, -1] }>,
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        s: &Tensor<f8e4m3fn, { [-1, -1] }>,
        g2: f32,
        k_tiles: i32,
        up_tiles: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let gt: Tile<f32, { [BR] }> = broadcast_scalar(g2, const_shape![BR]);
        let g: Tile<f32, { [BR] }> = row_dots::<BR, BK, BKP, BKS>(x, w, s, pid.0, pid.1, k_tiles);
        let u: Tile<f32, { [BR] }> = row_dots::<BR, BK, BKP, BKS>(x, w, s, pid.0 + up_tiles, pid.1, k_tiles);
        let g: Tile<f32, { [BR] }> = g * gt;
        let u: Tile<f32, { [BR] }> = u * gt;
        let one: Tile<f32, { [BR] }> = constant(1.0f32, const_shape![BR]);
        let zero: Tile<f32, { [BR] }> = constant(0.0f32, const_shape![BR]);
        let sg: Tile<f32, { [BR] }> = true_div(g, one + exp(zero - g));
        let y: Tile<f16, { [BR] }> = convert_tile(sg * u);
        let mut op = unsafe { out.partition_full_mut(const_shape![1, BR]) };
        op.store(y.reshape(const_shape![1, BR]), [pid.1, pid.0]);
    }
}

pub use glimmer_gemv_kernels::{glimmer_w4_gemv, glimmer_w4_swiglu};

/// Most activation rows one launch takes.
pub const MAX_ROWS: usize = 16;

/// Whether the SIMT kernels run: the cuda-oxide PTX is available and
/// `GROUT_GLIMMER_SIMT` is not `0` / `off`.
pub fn simt_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let off = std::env::var("GROUT_GLIMMER_SIMT").is_ok_and(|v| matches!(v.trim(), "0" | "off" | "none"));
        !off && crate::inkling::simt::ptx().is_some()
    })
}

/// Whether [`project`] and [`glue`] honour their `pdl` argument: off unless
/// `GROUT_GLIMMER_SIMT_PDL=1`. Measured worth (chain of a step's kernels
/// without attention): -1% at 1 row, +1% at 16 rows. [`launch_raw`] does not
/// look at this.
pub fn pdl_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("GROUT_GLIMMER_SIMT_PDL").is_ok_and(|v| matches!(v.trim(), "1" | "on")))
}

fn functions() -> &'static Mutex<HashMap<String, Arc<Function>>> {
    static F: OnceLock<Mutex<HashMap<String, Arc<Function>>>> = OnceLock::new();
    F.get_or_init(Default::default)
}

/// Kernels looked up so far by [`function`] (tests).
pub fn functions_loaded() -> usize {
    functions().lock().unwrap().len()
}

/// A kernel of the cuda-oxide module by entry name (cached).
pub fn function(name: &str) -> Result<Arc<Function>> {
    let mut map = functions().lock().unwrap();
    if let Some(f) = map.get(name) {
        return Ok(f.clone());
    }
    let f = Arc::new(crate::inkling::simt_gemv::module()?.load_function(name).map_err(|e| anyhow!("{name}: {e:?}"))?);
    map.insert(name.to_string(), f.clone());
    Ok(f)
}

/// Launches a `glm_w4_*` / `glm_fma_*` kernel by name (microbenchmarks, tests).
///
/// # Safety
/// Device pointers valid for the shapes until the launch (or graph) is done.
pub unsafe fn launch_raw(
    ctx: &ExecutionContext,
    name: &str,
    out: u64,
    x: u64,
    w: u64,
    s: u64,
    g2: f32,
    m: usize,
    k: usize,
    nr: usize,
    p: (f32, f32),
    ctas: usize,
    warps: usize,
    pdl: bool,
) -> Result<()> {
    let f = function(name)?;
    unsafe {
        crate::inkling::simt_gemv::launch(ctx, &f, (ctas as u32, 1, 1), warps as u32 * 32, pdl, |b| {
            b.push_args((out, x, w, s, g2 * 256.0, m as u32, k as u32, nr as u32, p.0, p.1));
        })
    }
}

/// Launches a packed `3inst` trellis `glm_t3_*` kernel by name.
///
/// # Safety
/// Device pointers valid for the shapes until the launch (or graph) is done.
pub unsafe fn launch_trellis_raw(
    ctx: &ExecutionContext,
    name: &str,
    out: u64,
    x: u64,
    w: u64,
    m: usize,
    k: usize,
    nr: usize,
    ctas: usize,
    warps: usize,
    pdl: bool,
) -> Result<()> {
    let f = function(name)?;
    unsafe {
        crate::inkling::simt_gemv::launch(ctx, &f, (ctas as u32, 1, 1), warps as u32 * 32, pdl, |b| {
            b.push_args((out, x, w, m as u32, k as u32, nr as u32));
        })
    }
}

fn kerr<E: std::fmt::Debug>(name: &'static str) -> impl FnOnce(E) -> anyhow::Error {
    move |e| anyhow!("{name} failed: {e:?}")
}

fn dptr<T: cutile::DType>(t: &Tensor<T>) -> u64 {
    t.device_pointer().cu_deviceptr()
}

fn dims<T: cutile::DType>(t: &Tensor<T>) -> Result<(usize, usize)> {
    let d = t.shape();
    ensure!(d.len() == 2, "expected a 2-D tensor, got {d:?}");
    Ok((d[0] as usize, d[1] as usize))
}

/// One packed NVFP4 weight `[m, k]` with a single `weight_scale_2`.
#[derive(Clone, Copy)]
pub struct W4<'a> {
    /// `[m, k / 2]`, low nibble = even column.
    pub codes: &'a Tensor<f4e2m1fnx2>,
    /// `[m, k / 16]`.
    pub scales: &'a Tensor<f8e4m3fn>,
    pub g2: f32,
}

/// Where and how a projection's rows are written. Tensors have at least `nr`
/// rows; rows past `nr` are left alone.
#[derive(Clone, Copy)]
pub enum Out<'a> {
    /// f32 `[.., m]`.
    Plain(&'a Tensor<f32>),
    /// f16 `[.., m / 2]`: `silu(y[i]) * y[i + m / 2]` of a fused gate|up weight.
    SwiGlu(&'a Tensor<f16>),
    /// f32 `[.., m]`: `cap * tanh(y * mult / cap)`.
    Logits { out: &'a Tensor<f32>, mult: f32, cap: f32 },
}

/// A SIMT kernel's shape: `w` warps split K (fixes the bits), `nt` 8-column
/// tiles, `nb` 128-value spans in flight per warp and weight tile, `r` 16-row
/// weight tiles per warp, `warps` per CTA.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    pub w: usize,
    pub nt: usize,
    pub nb: usize,
    pub r: usize,
    pub warps: usize,
}

/// Which projection epilogue a kernel has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Plain,
    SwiGlu,
    Logits,
}

/// The measured choice (`glimmer_gemv_bench --pdl`, RTX 5090; table in
/// `TODO.md`). `w` must not depend on `nr`: it is what makes a verify row
/// equal a decode row. At 9-16 rows two weight tiles per CTA or warp share the
/// activations, which no longer fit L1.
pub fn geometry(kind: Kind, k: usize, nr: usize) -> Geometry {
    let g = |w, nt, nb, r, warps| Geometry { w, nt, nb, r, warps };
    match (kind, nr <= 8) {
        (Kind::SwiGlu, true) => g(8, 1, 2, 1, 8),
        (Kind::SwiGlu, false) => g(8, 2, 1, 2, 8),
        (Kind::Logits, true) => g(4, 1, 4, 1, 8),
        (Kind::Logits, false) => g(4, 2, 2, 1, 8),
        (Kind::Plain, true) => g(4, 1, 2, 1, if k > 8192 { 8 } else { 4 }),
        (Kind::Plain, false) => g(4, 2, 2, if k > 8192 { 2 } else { 1 }, 8),
    }
}

impl Geometry {
    /// Entry name of the kernel.
    pub fn name(&self, kind: Kind) -> String {
        let kind = match kind {
            Kind::Plain => "plain",
            Kind::SwiGlu => "swiglu",
            Kind::Logits => "logits",
        };
        let r = if self.r == 1 { String::new() } else { format!("_r{}", self.r) };
        format!("glm_w4_{kind}_w{}_n{}_b{}{r}", self.w, self.nt, self.nb)
    }

    /// CTAs for `m` weight rows.
    pub fn ctas(&self, m: usize) -> usize {
        m.div_ceil(16 * self.r * self.warps / self.w)
    }
}

/// `out[q, :] = epilogue(W x[q, :])` for `q < nr <= 16`; `x` is f16 `[.., k]`.
/// Asynchronous on `ctx`; may be captured in a graph. `pdl` launches with
/// programmatic dependent launch (SIMT only; the fallback ignores it).
pub fn project(ctx: &ExecutionContext, w: W4, x: &Tensor<f16>, nr: usize, out: Out, pdl: bool) -> Result<()> {
    project_with(ctx, w, x, nr, out, pdl, simt_on())
}

/// [`project`] with the path given (tests compare both).
pub fn project_with(ctx: &ExecutionContext, w: W4, x: &Tensor<f16>, nr: usize, out: Out, pdl: bool, simt: bool) -> Result<()> {
    let (m, kp) = dims(w.codes)?;
    let k = kp * 2;
    ensure!(dims(w.scales)? == (m, k / 16), "glimmer W4: scales {:?} for [{m}, {k}]", w.scales.shape());
    ensure!((1..=MAX_ROWS).contains(&nr), "glimmer W4: {nr} rows (1..={MAX_ROWS})");
    ensure!(k % 128 == 0 && m % 64 == 0, "glimmer W4: [{m}, {k}] not a multiple of [64, 128]");
    let (xr, xk) = dims(x)?;
    ensure!(xr >= nr && xk == k, "glimmer W4: x {:?} for {nr} rows of {k}", x.shape());
    let ((or, oc), want) = match out {
        Out::Plain(o) | Out::Logits { out: o, .. } => (dims(o)?, m),
        Out::SwiGlu(o) => (dims(o)?, m / 2),
    };
    ensure!(or >= nr && oc == want, "glimmer W4: out [{or}, {oc}] for {nr} rows of {want}");
    if simt {
        let (kind, op, p) = match out {
            Out::Plain(o) => (Kind::Plain, dptr(o), (0.0, 0.0)),
            Out::SwiGlu(o) => (Kind::SwiGlu, dptr(o), (0.0, 0.0)),
            Out::Logits { out: o, mult, cap } => (Kind::Logits, dptr(o), (mult, cap)),
        };
        let g = geometry(kind, k, nr);
        // SAFETY: shapes checked above; the caller keeps the tensors alive as
        // for any asynchronous launch on `ctx`.
        return unsafe {
            launch_raw(
                ctx, &g.name(kind), op, dptr(x), dptr(w.codes), dptr(w.scales), w.g2, m, k, nr, p, g.ctas(m), g.warps, pdl && pdl_on(),
            )
        };
    }
    const BR: usize = 32;
    const BK: usize = 128;
    let mut gens: Vec<String> = [BR, BK, BK / 2, BK / 16].iter().map(|v| v.to_string()).collect();
    let kt = (k / BK) as i32;
    match out {
        Out::SwiGlu(o) => {
            let rt = m / 2 / BR;
            unsafe {
                glimmer_w4_swiglu(o, x, w.codes, w.scales, w.g2, kt, rt as i32)
                    .generics(gens)
                    .grid((rt as u32, nr as u32, 1))
                    .execute(ctx)
            }
            .map(|_| ())
            .map_err(kerr("glimmer_w4_swiglu"))
        }
        Out::Plain(o) | Out::Logits { out: o, .. } => {
            let (soft, mult, cap) = match out {
                Out::Logits { mult, cap, .. } => (1, mult, cap),
                _ => (0, 1.0, 1.0),
            };
            gens.push(soft.to_string());
            unsafe {
                glimmer_w4_gemv(o, x, w.codes, w.scales, w.g2, mult, cap, kt)
                    .generics(gens)
                    .grid(((m / BR) as u32, nr as u32, 1))
                    .execute(ctx)
            }
            .map(|_| ())
            .map_err(kerr("glimmer_w4_gemv"))
        }
    }
}

/// Channels of the residual stream [`glue`] works on.
pub const GLUE_HID: usize = 6656;

/// Residual glue for rows `q < nr` in one launch (one CTA per row, so the
/// bits do not depend on `nr`). All f32 until the last cast:
/// - `residual = Some((y, w_post, eps_post))`:
///   `h[q] += y[q] * rsqrt(mean(y[q]^2) + eps_post) * w_post`, in place;
/// - then `u[q] = f16(h[q] * rsqrt(mean(h[q]^2) + eps_next) * w_next)`.
///
/// `w_*` are effective weights (`+1` already folded in; the final norm's as
/// stored). Use: post_attn + residual + pre_ff; post_ff + residual + next
/// layer's input norm (or the final norm); `None` for layer 0's input norm.
/// SIMT only ([`simt_on`]); the engine's cuTile norms are the fallback.
///
/// With `pdl`, `h` is read before `griddepcontrol.wait`: the kernel launched
/// immediately before must not write `h`.
pub fn glue(
    ctx: &ExecutionContext,
    h: &Tensor<f32>,
    u: &Tensor<f16>,
    residual: Option<(&Tensor<f32>, &Tensor<f32>, f32)>,
    w_next: &Tensor<f32>,
    eps_next: f32,
    nr: usize,
    pdl: bool,
) -> Result<()> {
    let rows = |d: (usize, usize)| d.0 >= nr && d.1 == GLUE_HID;
    ensure!(nr > 0 && rows(dims(h)?) && rows(dims(u)?), "glimmer glue: h {:?}, u {:?}, {nr} rows", h.shape(), u.shape());
    ensure!(w_next.size() == GLUE_HID, "glimmer glue: w_next {:?}", w_next.shape());
    let (y, wp, eps_post) = match residual {
        Some((y, wp, eps)) => {
            ensure!(rows(dims(y)?) && wp.size() == GLUE_HID, "glimmer glue: y {:?}, w_post {:?}", y.shape(), wp.shape());
            (dptr(y), dptr(wp), eps)
        }
        None => (0, 0, 0.0),
    };
    let f = function("glm_glue_k")?;
    // SAFETY: shapes checked above; see the PDL note.
    unsafe {
        crate::inkling::simt_gemv::launch(ctx, &f, (nr as u32, 1, 1), 832, pdl && pdl_on(), |b| {
            b.push_args((dptr(h), dptr(u), y, wp, dptr(w_next), eps_post, eps_next));
        })
    }
}

/// Loads the module and every kernel [`project`] / [`glue`] can launch, so a
/// first launch inside a graph capture does no loading. No-op without SIMT.
pub fn preload() -> Result<()> {
    if !simt_on() {
        return Ok(());
    }
    function("glm_glue_k")?;
    for (kind, k) in [(Kind::Plain, 6656), (Kind::Plain, 19968), (Kind::SwiGlu, 6656), (Kind::Logits, 6656)] {
        for nr in [1, MAX_ROWS] {
            function(&geometry(kind, k, nr).name(kind))?;
        }
    }
    Ok(())
}
