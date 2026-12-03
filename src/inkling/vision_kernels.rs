//! Kernels for the vision encoder.
//!
//! Layout conventions (see `vision_encoder.rs`):
//! - One f32 slot buffer `x` holds the `[S, D]` stream (row 0 = class token,
//!   rows 1..=P = patches). Every kernel below reads/writes that buffer
//!   through the same mapped-partition shape `[1, D]`, one tile per row.
//! - The encoder allocates its buffers once for the largest image and passes
//!   each kernel exact-S views of them, so tensor shapes are the real ones.

#[cutile::module]
pub mod vision_kernels {
    use cutile::core::*;

    /// `out[0] = base[0]; out[i] = x[i] + base[i]` for i ≥ 1.
    ///
    /// `base` is the precomputed class vector (row 0) and the per-patch
    /// position-embedding sum (rows 1..=P). `x` is the patch-GEMM output on
    /// rows 1..=P; row 0 of `x` is never read.
    #[cutile::entry(
                     optimization_hints = (sm_100 = (max_divisibility=8,), sm_120 = (max_divisibility=8,)))]
    fn vision_add_rows_f32<const N: i32>(
        mut out: MappedPartitionMut<f32, { [1, N] }, { [1, 1] }>,
        x: &Tensor<f32, { [-1, N] }>,
        base: &Tensor<f32, { [-1, N] }>,
    ) {
        let tile = const_shape![1, N];
        let x_part = x.partition(tile);
        let base_part = base.partition(tile);
        for index in out.iter_indices() {
            let (row, _j) = index.components();
            let tb: Tile<f32, { [1, N] }> = base_part.load([row, 0i32]);
            let ty: Tile<f32, { [1, N] }> = if row == 0i32 {
                tb
            } else {
                let tx: Tile<f32, { [1, N] }> = x_part.load([row, 0i32]);
                tx + tb
            };
            out.store(ty, index);
        }
    }

    /// `x[i] = LayerNorm(x[i])` over the last axis, kept in f32 (the pre-LN
    /// of the backbone). Uses the checkpoint's `layer_norm_eps` as a runtime
    /// arg.
    #[cutile::entry(
                     optimization_hints = (sm_100 = (max_divisibility=8,), sm_120 = (max_divisibility=8,)))]
    fn vision_layernorm_inplace_f32<const N: i32>(
        mut out: MappedPartitionMut<f32, { [1, N] }, { [1, 1] }>,
        x: &Tensor<f32, { [-1, N] }>,
        w: &Tensor<f16, { [N] }>,
        b: &Tensor<f16, { [N] }>,
        eps: f32,
    ) {
        let tile = const_shape![1, N];
        let x_part = x.partition(tile);
        let w_part = w.partition(const_shape![N]);
        let b_part = b.partition(const_shape![N]);
        for index in out.iter_indices() {
            let (row, _j) = index.components();
            let tx: Tile<f32, { [1, N] }> = x_part.load([row, 0i32]);
            let tw: Tile<f32, { [1, N] }> = convert_tile(w_part.load([0i32]).reshape(tile));
            let tb: Tile<f32, { [1, N] }> = convert_tile(b_part.load([0i32]).reshape(tile));

            let n: f32 = convert_scalar(N);
            let mean: Tile<f32, { [1] }> = reduce_sum(tx, 1i32);
            let mean: Tile<f32, { [] }> = mean.reshape(const_shape![]);
            let mean: f32 = tile_to_scalar::<f32, f32>(mean);
            let mean: f32 = mean / n;

            let dx: Tile<f32, { [1, N] }> = tx - mean.broadcast(tile);
            let var: Tile<f32, { [1] }> = reduce_sum(dx * dx, 1i32);
            let var: Tile<f32, { [] }> = var.reshape(const_shape![]);
            let var: f32 = tile_to_scalar::<f32, f32>(var);
            let var: f32 = var / n;

            let inv: Tile<f32, { [] }> = rsqrt(scalar_to_tile(var + eps), ftz::Disabled);
            let inv: f32 = tile_to_scalar::<f32, f32>(inv);
            let inv: Tile<f32, { [1, N] }> = inv.broadcast(tile);

            let ty: Tile<f32, { [1, N] }> = dx * inv * tw + tb;
            out.store(ty, index);
        }
    }

    /// `out[i] = LayerNorm(x[i])` over the last axis, f16 out (the per-layer
    /// pre/post LayerNorms, which read the residual stream / the
    /// attention-or-MLP output as f32).
    #[cutile::entry(
                     optimization_hints = (sm_100 = (max_divisibility=8,), sm_120 = (max_divisibility=8,)))]
    fn vision_layernorm_f16<const N: i32>(
        mut out: MappedPartitionMut<f16, { [1, N] }, { [1, 1] }>,
        x: &Tensor<f32, { [-1, N] }>,
        w: &Tensor<f16, { [N] }>,
        b: &Tensor<f16, { [N] }>,
        eps: f32,
    ) {
        let tile = const_shape![1, N];
        let x_part = x.partition(tile);
        let w_part = w.partition(const_shape![N]);
        let b_part = b.partition(const_shape![N]);
        for index in out.iter_indices() {
            let (row, _j) = index.components();
            let tx: Tile<f32, { [1, N] }> = x_part.load([row, 0i32]);
            let tw: Tile<f32, { [1, N] }> = convert_tile(w_part.load([0i32]).reshape(tile));
            let tb: Tile<f32, { [1, N] }> = convert_tile(b_part.load([0i32]).reshape(tile));

            let n: f32 = convert_scalar(N);
            let mean: Tile<f32, { [1] }> = reduce_sum(tx, 1i32);
            let mean: Tile<f32, { [] }> = mean.reshape(const_shape![]);
            let mean: f32 = tile_to_scalar::<f32, f32>(mean);
            let mean: f32 = mean / n;

            let dx: Tile<f32, { [1, N] }> = tx - mean.broadcast(tile);
            let var: Tile<f32, { [1] }> = reduce_sum(dx * dx, 1i32);
            let var: Tile<f32, { [] }> = var.reshape(const_shape![]);
            let var: f32 = tile_to_scalar::<f32, f32>(var);
            let var: f32 = var / n;

            let inv: Tile<f32, { [] }> = rsqrt(scalar_to_tile(var + eps), ftz::Disabled);
            let inv: f32 = tile_to_scalar::<f32, f32>(inv);
            let inv: Tile<f32, { [1, N] }> = inv.broadcast(tile);

            let ty: Tile<f32, { [1, N] }> = dx * inv * tw + tb;
            let ty16: Tile<f16, { [1, N] }> = convert_tile(ty);
            out.store(ty16, index);
        }
    }

    /// Fused bias-add + axial rope for q/k (`rope == 1`) or plain bias-add
    /// for v (`rope == 0`). Reads the fused qkv GEMM output as a `[S, 48, D]`
    /// view (48 channel blocks: q 0..16, k 16..32, v 32..48); writes the
    /// output tensor in the exact layout `fmha_prefill_causal_mapped` reads:
    /// q is token-major `[S, 16, D]`, k/v are head-major `[16, S, D]`.
    #[cutile::entry(optimization_hints = (sm_100 = (max_divisibility=8,), sm_120 = (max_divisibility=8,)))]
    fn vision_rope_f16(
        mut out: MappedPartitionMut<f16, { [1, 1, 64] }, { [1, 1, 1] }>,
        qkv3d: &Tensor<f32, { [-1, 48, 64] }>,
        bias: &Tensor<f16, { [3072] }>, // 3 projections x 16 heads x 64 = 3072
        cos: &Tensor<f32, { [-1, 32] }>,
        sin: &Tensor<f32, { [-1, 32] }>,
        head_offset: i32,
        rope: i32,
    ) {
        let tile = const_shape![1, 1, 64];
        let half_tile = const_shape![1, 32];
        let pair_tile_1 = const_shape![1, 32, 1];
        let pair_tile_2d = const_shape![1, 32, 2];
        let flat_pair_tile = const_shape![1, 32];
        let qkv_part = qkv3d.partition(tile);
        let bias_part = bias.partition(const_shape![64]);
        let cos_part = cos.partition(half_tile);
        let sin_part = sin.partition(half_tile);
        for index in out.iter_indices() {
            let [a, b, _d0] = index.coords();
            // q: tile grid (S, 16, 1) -> (row, head) = (a, b).
            // k/v: tile grid (16, S, 1) -> (row, head) = (b, a).
            let row: i32 = if head_offset == 0i32 { a } else { b };
            let head: i32 = if head_offset == 0i32 { b } else { a };

            let x: Tile<f32, { [1, 1, 64] }> = qkv_part.load([row, head + head_offset, 0i32]);
            let bias_t: Tile<f32, { [1, 1, 64] }> = convert_tile(
                bias_part.load([head + head_offset]).reshape(tile),
            );
            let xb: Tile<f32, { [1, 1, 64] }> = x + bias_t;

            let y: Tile<f32, { [1, 1, 64] }> = if rope == 1i32 {
                let cos_t: Tile<f32, { [1, 32] }> = cos_part.load([row, 0i32]);
                let sin_t: Tile<f32, { [1, 32] }> = sin_part.load([row, 0i32]);

                let xp: Tile<f32, { [1, 32, 2] }> = xb.reshape(pair_tile_2d);
                let even_pair: Tile<f32, { [1, 32, 1] }> = extract(
                    xp,
                    [scalar_to_tile(0i32), scalar_to_tile(0i32), scalar_to_tile(0i32)],
                );
                let odd_pair: Tile<f32, { [1, 32, 1] }> = extract(
                    xp,
                    [scalar_to_tile(0i32), scalar_to_tile(0i32), scalar_to_tile(1i32)],
                );

                let even_flat: Tile<f32, { [1, 32] }> = even_pair.reshape(flat_pair_tile);
                let odd_flat: Tile<f32, { [1, 32] }> = odd_pair.reshape(flat_pair_tile);

                let y_even: Tile<f32, { [1, 32] }> = even_flat * cos_t - odd_flat * sin_t;
                let y_odd: Tile<f32, { [1, 32] }> = odd_flat * cos_t + even_flat * sin_t;

                let ye: Tile<f32, { [1, 32, 1] }> = y_even.reshape(pair_tile_1);
                let yo: Tile<f32, { [1, 32, 1] }> = y_odd.reshape(pair_tile_1);
                let y_pairs: Tile<f32, { [1, 32, 2] }> = cat(ye, yo, 2i32);
                y_pairs.reshape(tile)
            } else {
                xb
            };
            let y16: Tile<f16, { [1, 1, 64] }> = convert_tile(y);
            out.store(y16, index);
        }
    }

    /// `x += gamma * (o + bias)` on the residual stream. `o` is the f32 GEMM
    /// output (`[S, D]`), `gamma` is the scalar layer scale broadcast over the
    /// row (`lambda_1`/`lambda_2`), and `bias` is the f16 bias of the down
    /// projection.
    #[cutile::entry(
                     optimization_hints = (sm_100 = (max_divisibility=8,), sm_120 = (max_divisibility=8,)))]
    fn vision_residual_scale_add_f32<const N: i32>(
        mut out: MappedPartitionMut<f32, { [1, N] }, { [1, 1] }>,
        x: &Tensor<f32, { [-1, N] }>,
        o: &Tensor<f32, { [-1, N] }>,
        gamma: &Tensor<f32, { [N] }>,
        bias: &Tensor<f16, { [N] }>,
    ) {
        let tile = const_shape![1, N];
        let x_part = x.partition(tile);
        let o_part = o.partition(tile);
        let gamma_part = gamma.partition(const_shape![N]);
        let bias_part = bias.partition(const_shape![N]);
        for index in out.iter_indices() {
            let (row, _j) = index.components();
            let xt: Tile<f32, { [1, N] }> = x_part.load([row, 0i32]);
            let ot: Tile<f32, { [1, N] }> = o_part.load([row, 0i32]);
            let gt: Tile<f32, { [1, N] }> = gamma_part.load([0i32]).reshape(tile);
            let bt: Tile<f32, { [1, N] }> = convert_tile(bias_part.load([0i32]).reshape(tile));

            let y: Tile<f32, { [1, N] }> = (ot + bt) * gt;
            out.store(xt + y, index);
        }
    }

    /// Exact GELU: `0.5 * v * (1 + erf(v / sqrt(2)))` where `v` is the f32
    /// input plus the (optional, zero-filled) bias. Computed with the
    /// Abramowitz-Stegun 7.1.26 rational approximation of erf (max abs error
    /// 1.5e-7, far below the f16 rounding of the output). Writes f16.
    #[cutile::entry(
                     optimization_hints = (sm_100 = (max_divisibility=8,), sm_120 = (max_divisibility=8,)))]
    fn vision_bias_gelu_f16<const N: i32>(
        mut out: MappedPartitionMut<f16, { [1, N] }, { [1, 1] }>,
        x: &Tensor<f32, { [-1, N] }>,
        bias: &Tensor<f16, { [N] }>,
    ) {
        let tile = const_shape![1, N];
        let x_part = x.partition(tile);
        let bias_part = bias.partition(const_shape![N]);
        for index in out.iter_indices() {
            let (row, _j) = index.components();
            let xt: Tile<f32, { [1, N] }> = x_part.load([row, 0i32]);
            let bt: Tile<f32, { [1, N] }> = convert_tile(bias_part.load([0i32]).reshape(tile));
            let v: Tile<f32, { [1, N] }> = xt + bt;

            let one: Tile<f32, { [1, N] }> = 1.0f32.broadcast(tile);
            let half: Tile<f32, { [1, N] }> = 0.5f32.broadcast(tile);
            let zero: Tile<f32, { [1, N] }> = 0.0f32.broadcast(tile);
            let neg_one: Tile<f32, { [1, N] }> = (-1.0f32).broadcast(tile);

            let u: Tile<f32, { [1, N] }> = v * 0.7071067811865475f32.broadcast(tile);
            let ax: Tile<f32, { [1, N] }> = select(
                lt_tile(u, zero),
                neg_one * u,
                u,
            );
            let t: Tile<f32, { [1, N] }> = true_div(
                one,
                one + 0.3275911f32.broadcast(tile) * ax,
            );
            let poly: Tile<f32, { [1, N] }> = t * (
                0.254829592f32.broadcast(tile)
                    + t * ((-0.284496736f32).broadcast(tile)
                        + t * (
                            1.421413741f32.broadcast(tile)
                                + t * ((-1.453152027f32).broadcast(tile)
                                    + t * 1.061405429f32.broadcast(tile))))
            );
            let neg_ax2: Tile<f32, { [1, N] }> = neg_one * ax * ax;
            let erf_ax: Tile<f32, { [1, N] }> = one - poly * exp(neg_ax2);
            let sgn: Tile<f32, { [1, N] }> = select(
                lt_tile(u, zero),
                neg_one,
                one,
            );
            let erf_u: Tile<f32, { [1, N] }> = sgn * erf_ax;
            let y: Tile<f32, { [1, N] }> = half * v * (one + erf_u);
            let y16: Tile<f16, { [1, N] }> = convert_tile(y);
            out.store(y16, index);
        }
    }

    /// Row-wise f32 -> f16 conversion over rows `1..=P` of the stream,
    /// written as a dense `[P, N]` f16 tensor (the merger input).
    #[cutile::entry(
                     optimization_hints = (sm_100 = (max_divisibility=8,), sm_120 = (max_divisibility=8,)))]
    fn vision_f32_to_f16<const N: i32>(
        mut out: MappedPartitionMut<f16, { [1, N] }, { [1, 1] }>,
        x: &Tensor<f32, { [-1, N] }>,
    ) {
        let tile = const_shape![1, N];
        let x_part = x.partition(tile);
        for index in out.iter_indices() {
            let (row, _j) = index.components();
            let xt: Tile<f32, { [1, N] }> = x_part.load([row + 1i32, 0i32]);
            let xt16: Tile<f16, { [1, N] }> = convert_tile(xt);
            out.store(xt16, index);
        }
    }
}

pub use vision_kernels::{
    vision_add_rows_f32, vision_layernorm_inplace_f32, vision_layernorm_f16, vision_rope_f16,
    vision_residual_scale_add_f32, vision_bias_gelu_f16, vision_f32_to_f16,
};

// Also re-exported for the JIT prewarm: it maps module name -> (AST provider,
// source hash). These must match the `pub mod vision_kernels` above exactly.
pub use vision_kernels::{_SOURCE_HASH, __module_ast_self};
