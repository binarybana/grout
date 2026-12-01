//! Prefill dense-projection microbenchmark for Inkling-2-Mini: the Q8_0
//! weights dequantized to f16 (`q8_dequant`) then cuBLAS f16 x f16 -> f32
//! (what `dense` runs for long chunks) against the fused W8A16 tile GEMM
//! `gemm_w8a16` (Q8_0 tiles dequantized in registers, f32 accumulate), the
//! f32-accumulate tile GEMM on the dequantized weights, and `gemm_f16_hacc`
//! (f16 accumulate within each K step), at the
//! model's shapes and prefill chunk sizes. Launches are captured into a
//! CUDA graph. `BIAS=1` also prints each tile kernel's signed and rms error
//! against dequant + cuBLAS.
//!
//! ```text
//! cargo build --release --features benchmarks --bin inkling_dense_bench
//! gpu-run -m "dense bench" -M 8 -- ./target/release/inkling_dense_bench --rows 2048,4096
//! ```

use anyhow::{Result, anyhow, bail};
use clap::Parser;
use cutile::api;
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext};
use cutile::cuda_core::{Context, IntoResult, Stream, memcpy_dtoh_async, sys as cu_sys};
use cutile::tensor::Tensor;
use cutile::tile_kernel::TileKernel;
use grout::inkling::kernels::q8_dequant;
use dense_bench_kernels::{gemm_f16_hacc, gemm_f16_hacc_qkv, gemm_f16_tile, gemm_w8a16};

/// The experimental prefill GEMMs from the 2026-11-29 dense study (see
/// src/inkling/TODO.md, "Prefill dense GEMMs"). They live only in this bench:
/// none beat cuBLAS at its f32-accumulate peak without costing KL.
#[cutile::module]
mod dense_bench_kernels {
    use cutile::core::*;

    /// `[BN, BK]` weight tile `(rt, kk)` of a Q8_0 matrix dequantized to f16.
    fn q8_tile_f16<const BN: i32, const BK: i32, const BKS: i32, const LAT: i32>(
        w: &Tensor<i8, { [-1, -1] }>,
        s: &Tensor<f16, { [-1, -1] }>,
        rt: i32,
        kk: i32,
    ) -> Tile<f16, { [BN, BK] }> {
        let w8: Tile<i8, { [BN, BK] }> = w.partition(const_shape![BN, BK]).load_pipelined::<LAT>([rt, kk]);
        let wv: Tile<f16, { [BN, BK] }> = convert_tile(w8);
        let s16: Tile<f16, { [BN, BKS] }> = s.partition(const_shape![BN, BKS]).load_pipelined::<LAT>([rt, kk]);
        let sc3: Tile<f16, { [BN, BKS, 1] }> = s16.reshape(const_shape![BN, BKS, 1]);
        let w3: Tile<f16, { [BN, BKS, 32] }> = wv.reshape(const_shape![BN, BKS, 32]);
        let w3: Tile<f16, { [BN, BKS, 32] }> = w3 * sc3.broadcast(const_shape![BN, BKS, 32]);
        w3.reshape(const_shape![BN, BK])
    }

    /// Prefill W8A16 GEMM: `out[r, m] = sum_k x[r, k] * w[m, k] * s[m, k / 32]`
    /// for the BM-row token tile `x_tile + pid.0` of `x` (written to tile
    /// `out_tile + pid.0` of `out`) and the BN-row weight tile `pid.1`. The
    /// Q8_0 tile is dequantized to f16 in registers (the same f16 weights
    /// `q8_dequant` writes: int8 codes are exact in f16 and the product with
    /// the f16 scale rounds once) and multiplied on the tensor cores with f32
    /// accumulation. Out-of-range weight rows are masked on store.
    /// Benchmark only (`inkling_dense_bench`): bit-identical to dequant +
    /// cuBLAS but ~0.66x its speed at best (tileiras' in-register
    /// dequantization sits between the loads and the MMA), so `dense` keeps
    /// the separate `q8_dequant`. Grid: (token tiles, ceil(M / BN)).
    #[cutile::entry(print_ir = false)]
    unsafe fn gemm_w8a16<const BM: i32, const BN: i32, const BK: i32, const BKS: i32, const LAT: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        x: &Tensor<f16, { [-1, -1] }>,
        w: &Tensor<i8, { [-1, -1] }>,
        s: &Tensor<f16, { [-1, -1] }>,
        x_tile: i32,
        out_tile: i32,
        k_tiles: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let xp = x.partition(const_shape![BM, BK]);
        let mut acc: Tile<f32, { [BM, BN] }> = constant(0.0f32, const_shape![BM, BN]);
        for kk in 0i32..k_tiles {
            let wd16: Tile<f16, { [BN, BK] }> = q8_tile_f16::<BN, BK, BKS, LAT>(w, s, pid.1, kk);
            let x16: Tile<f16, { [BM, BK] }> = xp.load_pipelined::<LAT>([x_tile + pid.0, kk]);
            acc = mma(x16, wd16.transpose(), acc);
        }
        let mut op = unsafe { out.partition_full_mut(const_shape![BM, BN]) };
        op.store(acc, [out_tile + pid.0, pid.1]);
    }

    /// `gemm_w8a16` on f16 weights: the f32-accumulate tile GEMM's ceiling
    /// (`inkling_dense_bench`; ~200 TFLOP/s at best, below cuBLAS).
    #[cutile::entry(print_ir = false)]
    unsafe fn gemm_f16_tile<const BM: i32, const BN: i32, const BK: i32, const LAT: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        x: &Tensor<f16, { [-1, -1] }>,
        w: &Tensor<f16, { [-1, -1] }>,
        k_tiles: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let xp = x.partition(const_shape![BM, BK]);
        let wp = w.partition(const_shape![BN, BK]);
        let mut acc: Tile<f32, { [BM, BN] }> = constant(0.0f32, const_shape![BM, BN]);
        for kk in 0i32..k_tiles {
            let w16: Tile<f16, { [BN, BK] }> = wp.load_pipelined::<LAT>([pid.1, kk]);
            let x16: Tile<f16, { [BM, BK] }> = xp.load_pipelined::<LAT>([pid.0, kk]);
            acc = mma(x16, w16.transpose(), acc);
        }
        let mut op = unsafe { out.partition_full_mut(const_shape![BM, BN]) };
        op.store(acc, [pid.0, pid.1]);
    }

    /// `sum_kk x[xt, kk] . w[wt, kk]^T` (token tile `xt`, weight tile `wt`)
    /// over `k_tiles` BK steps, each
    /// step's `[BM, BN]` product accumulated in f16 on the tensor cores and
    /// then added to the f32 accumulator (see `gemm_f16_hacc`).
    fn hacc_tile<const BM: i32, const BN: i32, const BK: i32, const LAT: i32>(
        x: &Tensor<f16, { [-1, -1] }>,
        w: &Tensor<f16, { [-1, -1] }>,
        xt: i32,
        wt: i32,
        k_tiles: i32,
    ) -> Tile<f32, { [BM, BN] }> {
        let xp = x.partition(const_shape![BM, BK]);
        let wp = w.partition(const_shape![BN, BK]);
        let zero16: Tile<f16, { [BM, BN] }> = constant(f16::ZERO, const_shape![BM, BN]);
        let mut acc: Tile<f32, { [BM, BN] }> = constant(0.0f32, const_shape![BM, BN]);
        for kk in 0i32..k_tiles {
            let w16: Tile<f16, { [BN, BK] }> = wp.load_pipelined::<LAT>([wt, kk]);
            let x16: Tile<f16, { [BM, BK] }> = xp.load_pipelined::<LAT>([xt, kk]);
            let p16: Tile<f16, { [BM, BN] }> = mma(x16, w16.transpose(), zero16);
            let p: Tile<f32, { [BM, BN] }> = convert_tile(p16);
            acc = acc + p;
        }
        acc
    }

    /// Prefill dense GEMM on dequantized (f16) weights:
    /// `out[out_tile * BM + r, m] = sum_k x[x_tile * BM + r, k] * w[m, k]`,
    /// f32 out. Each BK-long partial sum is accumulated in f16 on the tensor
    /// cores (the f16-accumulate rate, 2x f32-accumulate on GeForce parts)
    /// and summed in f32 across steps. Weight rows past `w`'s extent are
    /// masked on store; token rows past the caller's count produce ignored
    /// rows. Grid: (token tiles, ceil(M / BN)).
    #[cutile::entry(print_ir = false)]
    unsafe fn gemm_f16_hacc<const BM: i32, const BN: i32, const BK: i32, const LAT: i32>(
        out: &Tensor<f32, { [-1, -1] }>,
        x: &Tensor<f16, { [-1, -1] }>,
        w: &Tensor<f16, { [-1, -1] }>,
        x_tile: i32,
        out_tile: i32,
        k_tiles: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let acc: Tile<f32, { [BM, BN] }> = hacc_tile::<BM, BN, BK, LAT>(x, w, x_tile + pid.0, pid.1, k_tiles);
        let mut op = unsafe { out.partition_full_mut(const_shape![BM, BN]) };
        op.store(acc, [out_tile + pid.0, pid.1]);
    }

    /// `gemm_f16_hacc` for the attention's query, key and value projections
    /// in one launch: weight tiles `[0, nq)` of the grid's second axis are
    /// `wq`'s (into `oq`, input token tile `xq_tile + pid.0`), the next `nk`
    /// `wk`'s (into `ok`, `xk_tile`), the rest `wv`'s (into `ov`, `xv_tile`).
    /// Output token tiles start at 0; `q0` must be 0: the query tile index
    /// `pid.1 + q0` is not the bare block id, so the bounds checker does not
    /// require the whole grid axis to fit `wq` (it proves the accesses in
    /// the kernel instead). `unchecked_accesses` would avoid that but costs
    /// ~17% here: tileiras loses the bounds facts. Grid: (token tiles,
    /// nq + nk + nv).
    #[cutile::entry(print_ir = false)]
    unsafe fn gemm_f16_hacc_qkv<const BM: i32, const BN: i32, const BK: i32, const LAT: i32>(
        oq: &Tensor<f32, { [-1, -1] }>,
        ok: &Tensor<f32, { [-1, -1] }>,
        ov: &Tensor<f32, { [-1, -1] }>,
        x: &Tensor<f16, { [-1, -1] }>,
        wq: &Tensor<f16, { [-1, -1] }>,
        wk: &Tensor<f16, { [-1, -1] }>,
        wv: &Tensor<f16, { [-1, -1] }>,
        xq_tile: i32,
        xk_tile: i32,
        xv_tile: i32,
        nq: i32,
        nk: i32,
        k_tiles: i32,
        q0: i32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        if pid.1 < nq {
            let wt: i32 = pid.1 + q0;
            let acc: Tile<f32, { [BM, BN] }> = hacc_tile::<BM, BN, BK, LAT>(x, wq, xq_tile + pid.0, wt, k_tiles);
            let mut op = unsafe { oq.partition_full_mut(const_shape![BM, BN]) };
            op.store(acc, [pid.0, wt]);
        } else if pid.1 < nq + nk {
            let wt: i32 = pid.1 - nq;
            let acc: Tile<f32, { [BM, BN] }> = hacc_tile::<BM, BN, BK, LAT>(x, wk, xk_tile + pid.0, wt, k_tiles);
            let mut op = unsafe { ok.partition_full_mut(const_shape![BM, BN]) };
            op.store(acc, [pid.0, wt]);
        } else {
            let wt: i32 = pid.1 - nq - nk;
            let acc: Tile<f32, { [BM, BN] }> = hacc_tile::<BM, BN, BK, LAT>(x, wv, xv_tile + pid.0, wt, k_tiles);
            let mut op = unsafe { ov.partition_full_mut(const_shape![BM, BN]) };
            op.store(acc, [pid.0, wt]);
        }
    }
}

use grout::inkling::weights::quantize_q8_0;
use std::sync::Arc;
use std::time::Instant;

#[path = "../../../src/cublas.rs"]
#[allow(dead_code)]
mod cublas;

#[derive(Parser, Debug)]
struct Args {
    /// `name:M:K` shapes (default: the model's prefill projections).
    #[arg(long, value_delimiter = ',')]
    shapes: Vec<String>,
    /// Token rows per GEMM (prefill chunk sizes).
    #[arg(long, value_delimiter = ',', default_value = "512,2048,4096")]
    rows: Vec<usize>,
    /// `BM:BN:BK:LAT[:h|f]` tile kernels: the fused W8A16 `gemm_w8a16` (no
    /// suffix), `gemm_f16_hacc` on the dequantized weights (`h`: f16
    /// accumulate within each BK step, what the engine trial (jj trynwpux)
    /// runs) or the f32-accumulate tile GEMM on them (`f`).
    #[arg(long, value_delimiter = ',', default_value = "64:128:64:3,128:64:64:3,128:128:32:3:f,128:128:64:4:h")]
    configs: Vec<String>,
    /// Instead: the attention's q/k/v projections with key/value sides of
    /// this many rows (1024 sliding, 1056 global) as three launches against
    /// the merged `gemm_f16_hacc_qkv` (and three cuBLAS calls).
    #[arg(long)]
    qkv: Option<usize>,
    /// Launches per captured graph.
    #[arg(long, default_value_t = 20)]
    iters: usize,
    /// Instead: short-chunk rows (`--rows`, e.g. 9..128) on the dequant-free
    /// `gemm_q8d_mma` variants (`simt_dense`) against `q8_dequant` + cuBLAS,
    /// with 8 weight copies rotated (one chunk reads each layer's weights
    /// once, so neither side may keep them in L2).
    #[arg(long)]
    q8d: bool,
}

type T<E> = Arc<Tensor<E>>;

fn dptr<E: cutile::DType>(t: &Tensor<E>) -> u64 {
    t.device_pointer().cu_deviceptr()
}

fn upload<E: cutile::DType + Send + Sync + Clone + 'static>(
    s: &Arc<Stream>,
    v: Vec<E>,
    shape: &[usize],
) -> Result<T<E>> {
    use cutile::tensor::Reshape;
    let t = api::copy_host_vec_to_device(&Arc::new(v)).sync_on(s)?;
    Ok(Arc::new(t.reshape(shape).map_err(|e| anyhow!("{e:?}"))?))
}

fn lcg(seed: u32, n: usize) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2654435761).wrapping_add(12345);
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            (x >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
}

fn download<E: cutile::DType + Default + Clone>(s: &Arc<Stream>, t: &Tensor<E>, n: usize) -> Result<Vec<E>> {
    let mut v = vec![E::default(); n];
    unsafe { memcpy_dtoh_async(v.as_mut_ptr(), dptr(t), n, s) }.map_err(|e| anyhow!("{e:?}"))?;
    s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
    Ok(v)
}

/// Captures `record` into a graph, replays it, and returns µs per launch.
fn time_graph(
    s: &Arc<Stream>,
    iters: usize,
    record: impl Fn(&ExecutionContext) -> Result<()>,
) -> Result<f64> {
    let ctx = ExecutionContext::new(s.clone());
    record(&ctx)?;
    s.synchronize().map_err(|e| anyhow!("{e:?}"))?;
    drop(ctx);
    let ctx = ExecutionContext::new(s.clone());
    unsafe {
        s.begin_capture(cu_sys::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_RELAXED)
            .map_err(|e| anyhow!("{e:?}"))?;
    }
    for _ in 0..iters {
        record(&ctx)?;
    }
    let graph = unsafe { s.end_capture() }.map_err(|e| anyhow!("{e:?}"))?;
    let mut exec = std::mem::MaybeUninit::<cu_sys::CUgraphExec>::uninit();
    unsafe { cu_sys::cuGraphInstantiateWithFlags(exec.as_mut_ptr(), graph, 0).result() }
        .map_err(|e| anyhow!("{e:?}"))?;
    let exec = unsafe { exec.assume_init() };
    let launch = || -> Result<()> {
        unsafe { cu_sys::cuGraphLaunch(exec, s.cu_stream()).result() }.map_err(|e| anyhow!("{e:?}"))?;
        s.synchronize().map_err(|e| anyhow!("{e:?}"))
    };
    launch()?;
    let reps = 5;
    let t0 = Instant::now();
    for _ in 0..reps {
        launch()?;
    }
    let us = t0.elapsed().as_secs_f64() * 1e6 / (reps * iters) as f64;
    unsafe {
        let _ = cu_sys::cuGraphExecDestroy(exec);
        let _ = cu_sys::cuGraphDestroy(graph);
    }
    drop(ctx);
    Ok(us)
}

fn main() -> Result<()> {
    let args = Args::parse();
    let shapes: Vec<(String, usize, usize)> = if args.shapes.is_empty() {
        vec![
            ("q_side".into(), 6552, 2304),
            ("kv_dyn".into(), 1056, 2304),
            ("kv_static".into(), 1024, 2304),
            ("qkv_dyn".into(), 8664, 2304),
            ("o_proj".into(), 2304, 3072),
        ]
    } else {
        args.shapes
            .iter()
            .map(|s| {
                let p: Vec<&str> = s.split(':').collect();
                if p.len() != 3 {
                    bail!("shape `{s}` is not name:M:K");
                }
                Ok((p[0].to_string(), p[1].parse()?, p[2].parse()?))
            })
            .collect::<Result<_>>()?
    };
    let configs: Vec<(usize, usize, usize, usize, u8)> = args
        .configs
        .iter()
        .map(|c| {
            let p: Vec<&str> = c.split(':').collect();
            if p.len() < 4 || p.len() > 5 {
                bail!("config `{c}` is not BM:BN:BK:LAT[:h]");
            }
            let mode = match p.get(4) {
                None => 0,
                Some(&"h") => 1,
                Some(&"f") => 2,
                Some(o) => bail!("config mode `{o}` is not h or f"),
            };
            Ok((p[0].parse()?, p[1].parse()?, p[2].parse()?, p[3].parse()?, mode))
        })
        .collect::<Result<_>>()?;

    let s = Context::new(0).map_err(|e| anyhow!("{e:?}"))?.new_stream().map_err(|e| anyhow!("{e:?}"))?;
    if let Some(kv) = args.qkv {
        return qkv_bench(&s, &args, kv);
    }
    if args.q8d {
        return q8d_bench(&s, &args, &shapes);
    }
    println!("| shape | M x K | rows | kernel | us | TFLOP/s | max rel err |");
    println!("| --- | --- | --: | --- | --: | --: | --: |");
    let max_rows = *args.rows.iter().max().unwrap_or(&4096);
    for (name, m, k) in &shapes {
        let (m, k) = (*m, *k);
        let wf: Vec<f32> = lcg(1, m * k).into_iter().map(|v| v * 0.05).collect();
        let (qh, sh) = quantize_q8_0(&wf, k);
        let q = upload(&s, qh, &[m, k])?;
        let sc = upload(&s, sh, &[m, k / 32])?;
        let wdq = upload(&s, vec![f16::ZERO; m * k], &[m, k])?;
        let x = upload(&s, lcg(2, max_rows * k).into_iter().map(f16::from_f32).collect(), &[max_rows, k])?;
        let out = upload(&s, vec![0f32; max_rows * m], &[max_rows, m])?;
        let dequant = |ctx: &ExecutionContext| -> Result<()> {
            unsafe {
                q8_dequant(&*wdq, &*q, &*sc)
                    .generics(vec!["64".into(), "128".into(), "4".into()])
                    .grid((m.div_ceil(64) as u32, (k / 128) as u32, 1))
                    .execute(ctx)
            }
            .map_err(|e| anyhow!("q8_dequant: {e:?}"))?;
            Ok(())
        };
        for &n in &args.rows {
            let flop = 2.0 * (m * k * n) as f64;
            let row = |kern: &str, us: f64, err: Option<f32>| {
                let e = err.map_or(String::new(), |e| format!("{e:.1e}"));
                println!("| {name} | {m} x {k} | {n} | {kern} | {us:.1} | {:.0} | {e} |", flop / us / 1e6);
            };
            let us = time_graph(&s, args.iters, dequant)?;
            println!("| {name} | {m} x {k} | {n} | q8_dequant | {us:.1} | | |");
            let cublas = |ctx: &ExecutionContext| unsafe {
                cublas::gemm_f16_f32out_raw(ctx, dptr(&wdq), dptr(&x), dptr(&out), m, n, k)
            };
            let us = time_graph(&s, args.iters, cublas)?;
            row("cuBLAS f16", us, None);
            let us = time_graph(&s, args.iters, |ctx| {
                dequant(ctx)?;
                cublas(ctx)
            })?;
            row("dequant + cuBLAS", us, None);
            let reference: Vec<f32> = download(&s, &out, n * m)?;
            let scale = reference.iter().map(|v| v.abs()).fold(0.0, f32::max).max(1e-6);
            let rel = |got: &[f32]| -> f32 {
                got.iter().zip(&reference).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) / scale
            };
            for &(bm, bn, bk, lat, mode) in &configs {
                if k % bk != 0 || bk % 32 != 0 || n % bm != 0 {
                    continue;
                }
                let gens = if mode >= 1 {
                    vec![bm.to_string(), bn.to_string(), bk.to_string(), lat.to_string()]
                } else {
                    vec![bm.to_string(), bn.to_string(), bk.to_string(), (bk / 32).to_string(), lat.to_string()]
                };
                let grid = ((n / bm) as u32, m.div_ceil(bn) as u32, 1);
                let kt = (k / bk) as i32;
                // Clear the output so a no-op kernel cannot pass.
                unsafe { cu_sys::cuMemsetD32_v2(dptr(&out), 0, (n * m) as _).result() }.map_err(|e| anyhow!("{e:?}"))?;
                let res = time_graph(&s, args.iters, |ctx| {
                    unsafe {
                        match mode {
                            1 => gemm_f16_hacc(&*out, &*x, &*wdq, 0i32, 0i32, kt).generics(gens.clone()).grid(grid).execute(ctx).map(|_| ()),
                            2 => gemm_f16_tile(&*out, &*x, &*wdq, kt).generics(gens.clone()).grid(grid).execute(ctx).map(|_| ()),
                            _ => gemm_w8a16(&*out, &*x, &*q, &*sc, 0i32, 0i32, kt).generics(gens.clone()).grid(grid).execute(ctx).map(|_| ()),
                        }
                    }
                    .map_err(|e| anyhow!("tile GEMM: {e:?}"))?;
                    Ok(())
                });
                let label = format!(
                    "{} {bm}x{bn}x{bk} lat{lat}",
                    ["w8a16 fused", "hacc (f16 weights, f16 acc per BK)", "tile f16 (f32 acc)"][mode as usize]
                );
                match res {
                    Ok(us) => {
                        let got: Vec<f32> = download(&s, &out, n * m)?;
                        row(&label, us, Some(rel(&got)));
                        if std::env::var("BIAS").is_ok() {
                            // Signed error along the reference's sign (a
                            // round-toward-zero accumulator shows as < 0) and
                            // its rms, both relative to the reference rms.
                            let rr = (reference.iter().map(|v| (v * v) as f64).sum::<f64>() / reference.len() as f64).sqrt();
                            let (mut sb, mut se) = (0f64, 0f64);
                            for (a, b) in got.iter().zip(&reference) {
                                let d = (a - b) as f64;
                                sb += d * b.signum() as f64;
                                se += d * d;
                            }
                            let nn = reference.len() as f64;
                            println!("    bias {:.2e} rms {:.2e} (of ref rms {rr:.3})", sb / nn / rr, (se / nn).sqrt() / rr);
                        }
                    }
                    Err(e) => println!("| {name} | {m} x {k} | {n} | {label} | failed: {e} | | |"),
                }
            }
        }
    }
    Ok(())
}

/// q/k/v projections from three row blocks of one input: cuBLAS x3, hacc x3
/// and the merged hacc launch (128x128x64, 4-deep), on dequantized weights.
fn qkv_bench(s: &Arc<Stream>, args: &Args, kv: usize) -> Result<()> {
    let (k, mq) = (2304usize, 6552usize);
    let bm: usize = std::env::var("QKV_BM").ok().and_then(|v| v.parse().ok()).unwrap_or(128);
    let (bn, bk) = (128usize, 64usize);
    let ms = [mq, kv, kv];
    let ws: Vec<T<f16>> = ms
        .iter()
        .enumerate()
        .map(|(i, &m)| upload(s, lcg(10 + i as u32, m * k).into_iter().map(|v| f16::from_f32(v * 0.05)).collect(), &[m, k]))
        .collect::<Result<_>>()?;
    println!("| q/k/v (kv {kv}) | rows | kernel | us | TFLOP/s |");
    println!("| --- | --: | --- | --: | --: |");
    // SHARED=1: all three read row block 0 (sliding layers without
    // message gates).
    let blk = |i: usize| if std::env::var("SHARED").is_ok() { 0 } else { i };
    for &n in &args.rows {
        let x = upload(s, lcg(2, 3 * n * k).into_iter().map(f16::from_f32).collect(), &[3 * n, k])?;
        let outs: Vec<T<f32>> = ms.iter().map(|&m| upload(s, vec![0f32; n * m], &[n, m])).collect::<Result<_>>()?;
        let flop = 2.0 * ((mq + 2 * kv) * k * n) as f64;
        let row = |kern: &str, us: f64| println!("| | {n} | {kern} | {us:.1} | {:.0} |", flop / us / 1e6);
        let gens = vec![bm.to_string(), bn.to_string(), bk.to_string(), "4".to_string()];
        let us = time_graph(s, args.iters, |ctx| {
            for i in 0..3 {
                unsafe {
                    cublas::gemm_f16_f32out_raw(ctx, dptr(&ws[i]), dptr(&x) + (blk(i) * n * k * 2) as u64, dptr(&outs[i]), ms[i], n, k)?;
                }
            }
            Ok(())
        })?;
        row("cuBLAS x3", us);
        let us = time_graph(s, args.iters, |ctx| {
            for i in 0..3 {
                unsafe {
                    gemm_f16_hacc(&*outs[i], &*x, &*ws[i], (blk(i) * n / bm) as i32, 0i32, (k / bk) as i32)
                        .generics(gens.clone())
                        .grid(((n / bm) as u32, ms[i].div_ceil(bn) as u32, 1))
                        .execute(ctx)
                }
                .map_err(|e| anyhow!("gemm_f16_hacc: {e:?}"))?;
            }
            Ok(())
        })?;
        row("hacc x3", us);
        let (nq, nk) = (mq.div_ceil(bn), kv.div_ceil(bn));
        let us = time_graph(s, args.iters, |ctx| {
            unsafe {
                gemm_f16_hacc_qkv(
                    &*outs[0], &*outs[1], &*outs[2], &*x, &*ws[0], &*ws[1], &*ws[2],
                    0i32, (blk(1) * n / bm) as i32, (blk(2) * n / bm) as i32, nq as i32, nk as i32, (k / bk) as i32, 0i32,
                )
                .generics(gens.clone())
                .grid(((n / bm) as u32, (nq + 2 * nk) as u32, 1))
                .execute(ctx)
            }
            .map_err(|e| anyhow!("gemm_f16_hacc_qkv: {e:?}"))?;
            Ok(())
        })?;
        row("hacc merged", us);
    }
    Ok(())
}

/// `--q8d`: see [`Args::q8d`].
fn q8d_bench(s: &Arc<Stream>, args: &Args, shapes: &[(String, usize, usize)]) -> Result<()> {
    use grout::inkling::simt_dense::{Q8d, gemm_q8d, q8d_choice};
    use std::cell::Cell;
    const COPIES: usize = 8;
    println!("| shape | M x K | rows | kernel | us | x vs dequant+cuBLAS | max rel err |");
    println!("| --- | --- | --: | --- | --: | --: | --: |");
    let max_rows = *args.rows.iter().max().unwrap_or(&128);
    for (name, m, k) in shapes {
        let (m, k) = (*m, *k);
        let wf: Vec<f32> = lcg(1, m * k).into_iter().map(|v| v * 0.05).collect();
        let (qh, sh) = quantize_q8_0(&wf, k);
        let mut qs = Vec::new();
        for _ in 0..COPIES {
            qs.push((upload(s, qh.clone(), &[m, k])?, upload(s, sh.clone(), &[m, k / 32])?));
        }
        let wdq = upload(s, vec![f16::ZERO; m * k], &[m, k])?;
        let x = upload(s, lcg(2, max_rows * k).into_iter().map(f16::from_f32).collect(), &[max_rows, k])?;
        let out = upload(s, vec![0f32; max_rows * m], &[max_rows, m])?;
        let it = Cell::new(0usize);
        let next = || {
            let i = it.get();
            it.set(i + 1);
            &qs[i % COPIES]
        };
        for &n in &args.rows {
            let reference = |ctx: &ExecutionContext| -> Result<()> {
                let (q, sc) = next();
                unsafe {
                    q8_dequant(&*wdq, &**q, &**sc)
                        .generics(vec!["64".into(), "128".into(), "4".into()])
                        .grid((m.div_ceil(64) as u32, (k / 128) as u32, 1))
                        .execute(ctx)
                }
                .map_err(|e| anyhow!("q8_dequant: {e:?}"))?;
                unsafe { cublas::gemm_f16_f32out_raw(ctx, dptr(&wdq), dptr(&x), dptr(&out), m, n, k) }
            };
            let base = time_graph(s, args.iters, reference)?;
            println!("| {name} | {m} x {k} | {n} | dequant + cuBLAS | {base:.1} | 1.00 | |");
            let want: Vec<f32> = download(s, &out, n * m)?;
            let scale = want.iter().map(|v| v.abs()).fold(0.0, f32::max).max(1e-6);
            let pick = q8d_choice(m, k, n);
            for v in Q8d::ALL {
                if n > 8 * v.nt as usize || (k / 32) % v.w as usize != 0 {
                    continue;
                }
                unsafe { cu_sys::cuMemsetD32_v2(dptr(&out), 0, (n * m) as _).result() }.map_err(|e| anyhow!("{e:?}"))?;
                let us = time_graph(s, args.iters, |ctx| {
                    let (q, sc) = next();
                    unsafe { gemm_q8d(ctx, v, dptr(&out), dptr(&x), dptr(q), dptr(sc), m, k, n, 0, 0, false) }
                })?;
                let got: Vec<f32> = download(s, &out, n * m)?;
                let err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) / scale;
                let mark = if pick == Some(v) { " (default)" } else { "" };
                println!("| {name} | {m} x {k} | {n} | {}{mark} | {us:.1} | {:.2} | {err:.1e} |", v.name(), base / us);
            }
        }
    }
    Ok(())
}
