//! `grout::cuda_graph_cond`: one conditional CUDA graph routes every length
//! `t` to its regime's body (device-side router reading `d_t`).
//!
//! Bodies are captured through grout's normal cuTile `ExecutionContext` path
//! (a length-dependent cuTile kernel reading `d_t`) plus a memset, like the
//! Nemotron engine's forward bodies.
//!
//! Run: `gpu-run -m "cond graph tests" -M 6 -- cargo test --release --test cuda_graph_cond`
//! (or the built test binary).

use anyhow::{Result, anyhow};
use cutile::api;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, Stream};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;
use grout::cuda_graph_cond::{CondKind, ConditionalGraph, LenType, PlainGraph, regime_for};
use std::sync::Arc;

#[cutile::module]
mod cond_graph_test_kernels {
    use cutile::core::*;

    /// `out[j] = tag` for `j < t`, `-1` for `t <= j` (within the grid), `t = d_t[0]`.
    #[cutile::entry(print_ir = false)]
    unsafe fn cond_len_tag<const B: i32>(out: &Tensor<f32, { [-1] }>, d_t: &Tensor<i32, { [-1] }>, tag: f32) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let tt: Tile<i32, { [1] }> = d_t.partition(const_shape![1]).load([0i32]);
        let t: i32 = tile_to_scalar(tt.reshape(const_shape![]));
        let base: i32 = pid.0 * B;
        let base_t: Tile<i32, { [B] }> = base.broadcast(const_shape![B]);
        let offs: Tile<i32, { [B] }> = iota(const_shape![B]);
        let idx: Tile<i32, { [B] }> = base_t + offs;
        let t_t: Tile<i32, { [B] }> = t.broadcast(const_shape![B]);
        let valid: Tile<bool, { [B] }> = lt_tile(idx, t_t);
        let yes: Tile<f32, { [B] }> = tag.broadcast(const_shape![B]);
        let no: Tile<f32, { [B] }> = constant(-1.0f32, const_shape![B]);
        let v: Tile<f32, { [B] }> = select(valid, yes, no);
        let mut op = unsafe { out.partition_full_mut(const_shape![B]) };
        op.store(v, [pid.0]);
    }
}

const B: u32 = 64;
const BOUNDS: [u32; 7] = [128, 192, 256, 320, 512, 1024, 2048];
const N: usize = 2048;

fn stream() -> Option<Arc<Stream>> {
    match Context::device_count() {
        Ok(n) if n > 0 => Some(Context::new(0).ok()?.new_stream().ok()?),
        _ => None,
    }
}

fn dptr<T: cutile::DType>(t: &Tensor<T>) -> u64 {
    t.device_pointer().cu_deviceptr()
}

struct Bufs {
    out: Tensor<f32>,
    d_t: Tensor<i32>,
    d_tf: Tensor<f32>,
    /// One word per regime body: the body memsets byte value `i + 1` into it.
    mark: Tensor<u8>,
}

fn bufs(s: &Arc<Stream>) -> Result<Bufs> {
    Ok(Bufs {
        out: api::copy_host_vec_to_device(&Arc::new(vec![0f32; N])).sync_on(s)?,
        d_t: api::copy_host_vec_to_device(&Arc::new(vec![0i32; 1])).sync_on(s)?,
        d_tf: api::copy_host_vec_to_device(&Arc::new(vec![0f32; 1])).sync_on(s)?,
        mark: api::copy_host_vec_to_device(&Arc::new(vec![0u8; 4])).sync_on(s)?,
    })
}

/// Body of regime `i`: the length kernel over the regime's cap + a memset.
fn body(b: &Bufs, d_t: &Tensor<i32>, ctx: &ExecutionContext, i: usize) -> Result<()> {
    let cap = BOUNDS[i];
    unsafe { cond_graph_test_kernels::cond_len_tag(&b.out, d_t, (i + 1) as f32).generics(vec![B.to_string()]).grid((cap / B, 1, 1)).execute(ctx) }
        .map_err(|e| anyhow!("cond_len_tag: {e:?}"))?;
    unsafe { cutile::cuda_core::memset_d8_async(dptr(&b.mark), (i + 1) as u8, 4, ctx.get_cuda_stream()) }.map_err(|e| anyhow!("memset: {e:?}"))?;
    Ok(())
}

/// Expected `out` after a launch with `t` (out zeroed before).
fn expect(t: usize) -> (Vec<f32>, u8) {
    let mut v = vec![0f32; N];
    let Some(r) = regime_for(&BOUNDS, t) else { return (v, 0) };
    for (j, x) in v.iter_mut().enumerate().take(BOUNDS[r] as usize) {
        *x = if j < t { (r + 1) as f32 } else { -1.0 };
    }
    (v, (r + 1) as u8)
}

/// Writes `t`, zeroes the outputs, launches and reads back (one sync).
fn run_once(s: &Arc<Stream>, g: &ConditionalGraph, b: &Bufs, t: i64, f32_len: bool) -> Result<(Vec<f32>, u8)> {
    let mut out = vec![0f32; N];
    let mut mark = [0u8; 4];
    unsafe {
        if f32_len {
            let tf = t as f32;
            cutile::cuda_core::memcpy_htod_async(dptr(&b.d_tf), &tf, 1, s)?;
        } else {
            let ti = t as i32;
            cutile::cuda_core::memcpy_htod_async(dptr(&b.d_t), &ti, 1, s)?;
        }
        cutile::cuda_core::memset_d8_async(dptr(&b.out), 0, N * 4, s)?;
        cutile::cuda_core::memset_d8_async(dptr(&b.mark), 0, 4, s)?;
        g.launch(s)?;
        cutile::cuda_core::memcpy_dtoh_async(out.as_mut_ptr(), dptr(&b.out), N, s)?;
        cutile::cuda_core::memcpy_dtoh_async(mark.as_mut_ptr(), dptr(&b.mark), 4, s)?;
    }
    s.synchronize()?;
    assert!(mark.iter().all(|&m| m == mark[0]), "memset half-applied: {mark:?}");
    Ok((out, mark[0]))
}

fn check_all_lengths(kind: CondKind) -> Result<()> {
    let Some(s) = stream() else {
        eprintln!("no CUDA device; skipping");
        return Ok(());
    };
    let b = bufs(&s)?;
    let g = ConditionalGraph::build(&s, dptr(&b.d_t), LenType::I32, &BOUNDS, kind, |ctx, i| body(&b, &b.d_t, ctx, i))?;
    eprintln!("{kind:?}: top-level nodes {}, body nodes {:?}", g.node_count(), g.body_node_counts());
    assert_eq!(g.body_node_counts(), &[2; 7]);
    // Every length plus out-of-range ones; same executable graph throughout.
    for t in (0..=N as i64 + 1).chain([-5, 4096, i32::MAX as i64]) {
        let (got, mark) = run_once(&s, &g, &b, t, false)?;
        let (want, wmark) = expect(t.max(0) as usize);
        assert_eq!(mark, wmark, "{kind:?} t={t}: body marker");
        assert!(got == want, "{kind:?} t={t}: output differs (first diff at {:?})", got.iter().zip(&want).position(|(a, b)| a != b));
    }
    Ok(())
}

#[test]
fn switch_routes_every_length() -> Result<()> {
    check_all_lengths(CondKind::Switch)
}

#[test]
fn ifs_route_every_length() -> Result<()> {
    check_all_lengths(CondKind::Ifs)
}

/// f32 length word (cuTile kernels take lengths as f32): routing only.
#[test]
fn f32_length_word() -> Result<()> {
    let Some(s) = stream() else { return Ok(()) };
    let b = bufs(&s)?;
    // Bodies read the i32 word; route by the f32 one. Keep both equal.
    let g = ConditionalGraph::build(&s, dptr(&b.d_tf), LenType::F32, &BOUNDS, CondKind::Switch, |ctx, i| body(&b, &b.d_t, ctx, i))?;
    for t in [1i64, 127, 128, 129, 192, 193, 511, 512, 513, 1500, 2048, 2049] {
        let ti = t as i32;
        unsafe { cutile::cuda_core::memcpy_htod_async(dptr(&b.d_t), &ti, 1, &s)? };
        let (got, mark) = run_once(&s, &g, &b, t, true)?;
        let (want, wmark) = expect(t as usize);
        assert_eq!(mark, wmark, "t={t}");
        assert!(got == want, "t={t}");
    }
    Ok(())
}

/// Many launches with different lengths queued back to back (one sync at the
/// end): each launch sees the length written just before it.
#[test]
fn queued_relaunches_see_their_length() -> Result<()> {
    let Some(s) = stream() else { return Ok(()) };
    let b = bufs(&s)?;
    // Per-launch snapshot of `mark` + out[t-1] / out[t] taken inside the stream.
    let g = ConditionalGraph::build(&s, dptr(&b.d_t), LenType::I32, &BOUNDS, CondKind::Switch, |ctx, i| body(&b, &b.d_t, ctx, i))?;
    let ts: Vec<i32> = (0..64).map(|k| ((k * 997 + 13) % 2048 + 1) as i32).collect();
    let mut marks = vec![[0u8; 4]; ts.len()];
    let mut heads = vec![[0f32; 2]; ts.len()];
    unsafe {
        for (k, t) in ts.iter().enumerate() {
            cutile::cuda_core::memcpy_htod_async(dptr(&b.d_t), t, 1, &s)?;
            g.launch(&s)?;
            cutile::cuda_core::memcpy_dtoh_async(marks[k].as_mut_ptr(), dptr(&b.mark), 4, &s)?;
            let tt = *t as usize;
            cutile::cuda_core::memcpy_dtoh_async(heads[k].as_mut_ptr(), dptr(&b.out) + ((tt - 1) * 4) as u64, 2.min(N - tt + 1), &s)?;
        }
    }
    s.synchronize()?;
    for (k, &t) in ts.iter().enumerate() {
        let r = regime_for(&BOUNDS, t as usize).unwrap();
        assert_eq!(marks[k][0] as usize, r + 1, "launch {k} t={t}");
        assert_eq!(heads[k][0], (r + 1) as f32, "launch {k} t={t}: out[t-1]");
        if (t as usize) < BOUNDS[r] as usize {
            assert_eq!(heads[k][1], -1.0, "launch {k} t={t}: out[t]");
        }
    }
    Ok(())
}

/// The host-dispatched alternative gives the same result.
#[test]
fn plain_graph_matches() -> Result<()> {
    let Some(s) = stream() else { return Ok(()) };
    let b = bufs(&s)?;
    let gs: Vec<PlainGraph> = (0..BOUNDS.len()).map(|i| PlainGraph::capture(&s, |ctx| body(&b, &b.d_t, ctx, i))).collect::<Result<_>>()?;
    for t in [1usize, 128, 129, 300, 1025, 2048] {
        let r = regime_for(&BOUNDS, t).unwrap();
        let mut out = vec![0f32; N];
        unsafe {
            cutile::cuda_core::memcpy_htod_async(dptr(&b.d_t), &(t as i32), 1, &s)?;
            cutile::cuda_core::memset_d8_async(dptr(&b.out), 0, N * 4, &s)?;
            gs[r].launch(&s)?;
            cutile::cuda_core::memcpy_dtoh_async(out.as_mut_ptr(), dptr(&b.out), N, &s)?;
        }
        s.synchronize()?;
        assert!(out == expect(t).0, "t={t}");
    }
    Ok(())
}

#[test]
fn rejects_bad_bounds() {
    let Some(s) = stream() else { return };
    let b = bufs(&s).unwrap();
    for bad in [&[][..], &[0, 5][..], &[5, 5][..], &[1, 2, 3, 4, 5, 6, 7, 8, 9][..]] {
        assert!(ConditionalGraph::build(&s, dptr(&b.d_t), LenType::I32, bad, CondKind::Switch, |_, _| Ok(())).is_err(), "{bad:?}");
    }
}

#[test]
fn host_regime_rule() {
    let b = BOUNDS;
    assert_eq!(regime_for(&b, 0), None);
    assert_eq!(regime_for(&b, 1), Some(0));
    assert_eq!(regime_for(&b, 128), Some(0));
    assert_eq!(regime_for(&b, 129), Some(1));
    assert_eq!(regime_for(&b, 2048), Some(6));
    assert_eq!(regime_for(&b, 2049), None);
}
