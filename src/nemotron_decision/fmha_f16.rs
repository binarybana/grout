//! Non-causal f16 prefill attention for Nemotron-3.5-Decision with a
//! device-side key count (PLAN_ZERO_WARMUP_GRAPHS §2.2; owner: zero-warmup
//! core agent).
//!
//! The arithmetic of `crate::kernels::fmha_prefill_causal_mapped` with
//! `CAUSAL = 0` (BM = BN = 64, LAT = 2, occupancy 2: the engine's f16 path
//! before this change), with three differences that make one compiled
//! variant (and one captured CUDA graph) serve every length:
//! - `kv_len` is read from the device (`d_t[0]`), not a scalar argument
//!   (whose divisibility would be part of the cuTile JIT key);
//! - the key tail is always masked at run time (no `EVEN_K` generic): the
//!   last key tile, when partial, has its K / V rows past `kv_len` zeroed in
//!   registers before the MMAs, which is exactly what the out-of-bounds zero
//!   padding of an exact-length `[.., kv_len, ..]` view loaded, so the
//!   result is bit-identical to it (the views here are fixed-capacity, and
//!   the rows past `kv_len` hold stale data, possibly NaN);
//! - query tiles at or past `kv_len` exit at once (graph grids cover the
//!   regime's capacity).
//!
//! Q `[cap, NQ, 128]`, K / V `[NKV, cap, 128]` (any head stride), out
//! `[cap, NQ, 128]`; rows of `out` past `kv_len` (inside the last query
//! tile) hold garbage.

use anyhow::{Result, anyhow, ensure};
use cutile::core::f16;
use cutile::cuda_async::device_operation::{DeviceOp, ExecutionContext, value};
use cutile::tensor::Tensor;
use cutile::tile_kernel::{CompileOptions, TileKernel};

/// Query rows per CTA.
pub const FMHA_F16_BM: usize = 64;
/// Keys per inner-loop tile.
pub const FMHA_F16_BN: usize = 64;
/// K / V load pipeline depth.
pub const FMHA_F16_LAT: usize = 2;
/// `CompileOptions::occupancy` of the kernel.
pub const FMHA_F16_OCC: i32 = 2;

#[cutile::module]
pub mod nemo_fmha_f16_kernels {
    use cutile::core::*;

    /// See the module doc. `QEXIT = 1`: query tiles at or past `d_t[0]`
    /// skip all work; `ZTAIL = 1`: zero the K / V rows past `d_t[0]` of the
    /// last key tile in registers (else the caller guarantees they are zero,
    /// as `qkv_rope_pack` does up to the next multiple of 64). Output: a
    /// mapped `[BM, 1, D]` partition on the (q tiles, NQ, 1) grid.
    #[cutile::entry(print_ir=false,
                       unchecked_accesses=false,
                       optimization_hints = (
                         sm_100 = (occupancy=2, max_divisibility=16,),
                         sm_120 = (occupancy=2, max_divisibility=16,),
                       ))]
    fn nemo_fmha_f16<const BM: i32, const BN: i32, const D: i32, const LATENCY: i32, const QEXIT: i32, const ZTAIL: i32, const MAP_SHAPE: [i32; 3]>(
        mut out: MappedPartitionMut<f16, { [BM, 1, D] }, MAP_SHAPE>,
        q: &Tensor<f16, { [-1, -1, D] }>,
        k: &Tensor<f16, { [-1, -1, D] }>,
        v: &Tensor<f16, { [-1, -1, D] }>,
        d_t: &Tensor<i32, { [-1] }>,
        qk_scale: f32,
        query_group_size: i32,
    ) {
        let tt: Tile<i32, { [1] }> = d_t.partition(const_shape![1]).load([0i32]);
        let kv_len: i32 = tile_to_scalar(tt.reshape(const_shape![]));
        // Query tiles from `q_lim` on skip (never with QEXIT = 0).
        let q_lim: i32 = kv_len + (1i32 - QEXIT) * 1073741824i32;

        let two: Tile<f32, { [] }> = constant(2.0f32, const_shape![]);
        let log2: f32 = tile_to_scalar(log(two));
        let qk_scale_log2: f32 = qk_scale / log2;
        let qk_scale_tile: Tile<f32, { [BM, BN] }> = qk_scale_log2.broadcast(const_shape![BM, BN]);
        let qk_scale_col: Tile<f32, { [BM, 1] }> = qk_scale_log2.broadcast(const_shape![BM, 1]);

        let offs_n_1d: Tile<i32, { [BN] }> = iota(const_shape![BN]);
        let offs_n_tile: Tile<i32, { [BM, BN] }> = offs_n_1d.reshape(const_shape![1, BN]).broadcast(const_shape![BM, BN]);
        let kv_len_tile: Tile<i32, { [BM, BN] }> = kv_len.broadcast(const_shape![BM, BN]);
        let mask_false: Tile<f32, { [BM, BN] }> = constant(0.0f32, const_shape![BM, BN]) - constant(1.0e30f32, const_shape![BM, BN]);
        let max_mag: Tile<f32, { [BM, 1] }> = constant(1.0e30f32, const_shape![BM, 1]);
        let k_seqlen_tiles: i32 = kv_len / BN;

        let q_part: Partition<f16, { [BM, 1, D] }> = q.partition(const_shape![BM, 1, D]);
        let k_part = k.partition(const_shape![1, BN, D]);
        let v_part = v.partition(const_shape![1, BN, D]);
        let transpose: Array<{ [1, 0] }> = Array::<{ [1, 0] }> { dims: &[1i32, 0i32] };

        for index in out.iter_indices() {
            let [q_m_idx, q_head_idx, _d0] = index.coords();
            if q_m_idx * BM < q_lim {
                let kv_head_idx = q_head_idx / query_group_size;
                let mut m_i: Tile<f32, { [BM, 1] }> = constant(0.0f32, const_shape![BM, 1]) - max_mag;
                let mut l_i: Tile<f32, { [BM, 1] }> = constant(0.0f32, const_shape![BM, 1]);
                let mut acc: Tile<f32, { [BM, D] }> = constant(0.0f32, const_shape![BM, D]);

                let tq_raw: Tile<f16, { [BM, 1, D] }> = q_part.load([q_m_idx, q_head_idx, 0i32]);
                let tq: Tile<f16, { [BM, D] }> = tq_raw.reshape(const_shape![BM, D]);

                let mask_start: i32 = k_seqlen_tiles;
                let tc: i32 = ceil_div(kv_len, BN);

                for j in 0i32..tc {
                    let k_tile: Tile<f16, { [1, BN, D] }> = k_part.load_pipelined::<LATENCY>([kv_head_idx, j, 0i32]);
                    let k_tile: Tile<f16, { [BN, D] }> = k_tile.reshape(const_shape![BN, D]);
                    let mut k_use: Tile<f16, { [BN, D] }> = k_tile;
                    if ZTAIL == 1i32 && j >= mask_start {
                        let offs_k: Tile<i32, { [BN, D] }> = offs_n_1d.reshape(const_shape![BN, 1]).broadcast(const_shape![BN, D]);
                        let rows_k: Tile<i32, { [BN, D] }> = broadcast_scalar(j * BN, const_shape![BN, D]) + offs_k;
                        let valid: Tile<bool, { [BN, D] }> = lt_tile(rows_k, kv_len.broadcast(const_shape![BN, D]));
                        let z: Tile<f16, { [BN, D] }> = constant(f16::ZERO, const_shape![BN, D]);
                        k_use = select(valid, k_tile, z);
                    }
                    let k_trans: Tile<f16, { [D, BN] }> = permute(k_use, transpose);
                    let mut qk: Tile<f32, { [BM, BN] }> = constant(0.0f32, const_shape![BM, BN]);
                    qk = mma(tq, k_trans, qk);

                    // Key tail mask (the partial last tile only).
                    if j >= mask_start {
                        let offs_n: Tile<i32, { [BM, BN] }> = broadcast_scalar(j * BN, const_shape![BM, BN]) + offs_n_tile;
                        let mut mask: Tile<bool, { [BM, BN] }> = constant(true, const_shape![BM, BN]);
                        let lt_res: Tile<bool, { [BM, BN] }> = lt_tile(offs_n, kv_len_tile);
                        mask = mask & lt_res;
                        let mask_true: Tile<f32, { [BM, BN] }> = constant(0.0f32, const_shape![BM, BN]);
                        qk = qk + select(mask, mask_true, mask_false);
                    }

                    let qk_max: Tile<f32, { [BM] }> = reduce_max(qk, 1i32);
                    let qk_max_col: Tile<f32, { [BM, 1] }> = qk_max.reshape(const_shape![BM, 1]);
                    let qk_max_scaled: Tile<f32, { [BM, 1] }> = qk_max_col * qk_scale_col;
                    let m_ij: Tile<f32, { [BM, 1] }> = max_tile(m_i, qk_max_scaled);
                    let qk = qk * qk_scale_tile - m_ij.broadcast(const_shape![BM, BN]);
                    let p: Tile<f32, { [BM, BN] }> = exp2(qk, ftz::Disabled);

                    let l_ij: Tile<f32, { [BM] }> = reduce_sum(p, 1i32);
                    let l_ij: Tile<f32, { [BM, 1] }> = l_ij.reshape(const_shape![BM, 1]);
                    let alpha: Tile<f32, { [BM, 1] }> = exp2(m_i - m_ij, ftz::Disabled);
                    l_i = l_i * alpha + l_ij;
                    acc = acc * alpha.broadcast(const_shape![BM, D]);

                    let v_tile: Tile<f16, { [1, BN, D] }> = v_part.load_pipelined::<LATENCY>([kv_head_idx, j, 0i32]);
                    let p_f16: Tile<f16, { [BM, BN] }> = convert_tile(p);
                    let v_tile: Tile<f16, { [BN, D] }> = v_tile.reshape(const_shape![BN, D]);
                    let mut v_use: Tile<f16, { [BN, D] }> = v_tile;
                    if ZTAIL == 1i32 && j >= mask_start {
                        let offs_v: Tile<i32, { [BN, D] }> = offs_n_1d.reshape(const_shape![BN, 1]).broadcast(const_shape![BN, D]);
                        let rows_v: Tile<i32, { [BN, D] }> = broadcast_scalar(j * BN, const_shape![BN, D]) + offs_v;
                        let valid: Tile<bool, { [BN, D] }> = lt_tile(rows_v, kv_len.broadcast(const_shape![BN, D]));
                        let z: Tile<f16, { [BN, D] }> = constant(f16::ZERO, const_shape![BN, D]);
                        v_use = select(valid, v_tile, z);
                    }
                    acc = mma(p_f16, v_use, acc);
                    m_i = m_ij;
                }

                let eps: Tile<f32, { [BM, 1] }> = constant(1.0e-8f32, const_shape![BM, 1]);
                let l_safe: Tile<f32, { [BM, 1] }> = max_tile(l_i, eps);
                let acc_norm: Tile<f32, { [BM, D] }> = true_div(acc, l_safe.broadcast(const_shape![BM, D]));
                let out_tile: Tile<f16, { [BM, 1, D] }> = convert_tile(acc_norm.reshape(const_shape![BM, 1, D]));
                out.store(out_tile, index);
            }
        }
    }
}

pub use nemo_fmha_f16_kernels::nemo_fmha_f16;

/// Kernel variant flags `(QEXIT, ZTAIL)` of [`launch`] (see the kernel doc).
pub const FMHA_F16_FLAGS: (i32, i32) = (1, 0);

/// Launches [`nemo_fmha_f16`]: `q` `[cap, nq, 128]`, `out` `[>= grid_rows
/// rounded up to 64, nq, 128]`, `k` / `v` `[nkv, cap, 128]` views, `d_t` the
/// device key count (`<= cap`), grid over `grid_rows` query rows (`<= cap`;
/// tiles at or past `d_t[0]` skip). K / V rows from `d_t[0]` to the next
/// multiple of 64 must be zero where they are inside the views (the rope
/// pack writes them so); rows past the views load as zeros.
#[allow(clippy::too_many_arguments)]
pub fn launch(
    ctx: &ExecutionContext,
    out: &Tensor<f16>,
    q: &Tensor<f16>,
    k: &Tensor<f16>,
    v: &Tensor<f16>,
    d_t: &Tensor<i32>,
    grid_rows: usize,
    nq: usize,
    nkv: usize,
    qk_scale: f32,
) -> Result<()> {
    launch_flags(ctx, out, q, k, v, d_t, grid_rows, nq, nkv, qk_scale, FMHA_F16_FLAGS)
}

/// [`launch`] with explicit `(QEXIT, ZTAIL)` flags (benchmarks).
#[allow(clippy::too_many_arguments)]
pub fn launch_flags(
    ctx: &ExecutionContext,
    out: &Tensor<f16>,
    q: &Tensor<f16>,
    k: &Tensor<f16>,
    v: &Tensor<f16>,
    d_t: &Tensor<i32>,
    grid_rows: usize,
    nq: usize,
    nkv: usize,
    qk_scale: f32,
    flags: (i32, i32),
) -> Result<()> {
    use cutile::tensor::IntoPartition;
    let hd = super::engine::HEAD_DIM;
    let cap = q.shape()[0] as usize;
    ensure!(grid_rows > 0 && grid_rows <= cap, "nemo fmha f16: grid of {grid_rows} rows over a {cap}-row view");
    let orows = out.shape()[0] as usize;
    ensure!(orows >= grid_rows.next_multiple_of(FMHA_F16_BM), "nemo fmha f16: out rows {:?}", out.shape());
    ensure!(nq % nkv == 0, "nemo fmha f16: GQA {nq} / {nkv}");
    let ntb = (grid_rows.div_ceil(FMHA_F16_BM) * nq) as u32;
    let o = unsafe { Tensor::<f16>::borrow_raw_parts(out.device_pointer().cu_deviceptr(), out.context().clone(), out.shape().to_vec(), out.strides().to_vec()) };
    let part = o.partition([FMHA_F16_BM, 1, hd]).map([1, 1, 1], ntb);
    let dt = crate::dense_fp4::borrow_d_t(d_t);
    let _ = unsafe {
        nemo_fmha_f16(value(part), value(q), value(k), value(v), value(&dt), value(qk_scale), value((nq / nkv) as i32))
            .generics(vec![
                FMHA_F16_BM.to_string(),
                FMHA_F16_BN.to_string(),
                hd.to_string(),
                FMHA_F16_LAT.to_string(),
                flags.0.to_string(),
                flags.1.to_string(),
                "1".to_string(),
                "1".to_string(),
                "1".to_string(),
            ])
            .compile_options(CompileOptions::default().occupancy(FMHA_F16_OCC))
            .execute(ctx)
            .map_err(|e| anyhow!("nemo_fmha_f16 failed: {e:?}"))?
    };
    Ok(())
}
