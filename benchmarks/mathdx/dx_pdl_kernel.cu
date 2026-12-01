// Part of the 2026-11-30 MathDx study (src/inkling/TODO.md, "MathDx tile
// libraries and cuBLASDx"). Build (CUDA 13.5; MathDx headers from the
// `nvidia-mathdx` 25.6.0 wheel unzipped at $MX = .../nvidia/mathdx):
//   nvcc -O3 -std=c++17 --expt-relaxed-constexpr -gencode arch=compute_120a,code=sm_120a \
//        -I$MX/include -I$MX/external/cutlass/include <file>.cu -lcublasLt -lcublas -lcuda
// (dx_pdl_kernel.cu: -arch=sm_120 -ptx -o dx_pdl_kernel.ptx; run dx_pdl_host next to it.)
// cuBLASDx f16 GEMM kernel exported with C linkage for PTX loading:
// Y[M,N] = X[M,K] . W[N,K]^T, f16 in/out (f16 accumulate), PDL-aware.
#include <cublasdx.hpp>
using G = decltype(cublasdx::Size<64, 64, 64>() + cublasdx::Precision<__half, __half, __half>() +
                   cublasdx::Type<cublasdx::type::real>() + cublasdx::Function<cublasdx::function::MM>() +
                   cublasdx::Arrangement<cublasdx::row_major, cublasdx::col_major, cublasdx::row_major>() +
                   cublasdx::Block() + cublasdx::BlockDim<128>() + cublasdx::MaxAlignment() + cublasdx::SM<1200>());
extern "C" __global__ void __launch_bounds__(128) dx_gemm_pdl(const __half* X, const __half* W, __half* Y, int M, int N, int K) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  extern __shared__ __align__(128) char smem[];
  auto la = G::suggest_layout_smem_a(); auto lb = G::suggest_layout_smem_b();
  constexpr int sa = (int)(cublasdx::cosize(decltype(G::suggest_layout_smem_a().layout){}) * 2);
  __half* pa = reinterpret_cast<__half*>(smem); __half* pb = reinterpret_cast<__half*>(smem + sa);
  auto ta = cublasdx::make_tensor(pa, la); auto tb = cublasdx::make_tensor(pb, lb);
  int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
  auto part = G::suggest_partitioner(); auto acc = part.make_accumulator_fragment(); cublasdx::clear(acc);
  using al = cublasdx::alignment_of<G>;
  for (int k0 = 0; k0 < K; k0 += 64) {
    auto ga = cublasdx::make_tensor(X + (size_t)m0 * K + k0, G::get_layout_gmem_a(K));
    auto gb = cublasdx::make_tensor(W + (size_t)n0 * K + k0, G::get_layout_gmem_b(K));
    cublasdx::copy<G, al::a>(ga, ta); cublasdx::copy<G, al::b>(gb, tb); cublasdx::copy_wait();
    G().execute(ta, tb, acc);
    __syncthreads();
  }
  asm volatile("griddepcontrol.launch_dependents;");
  auto gc = cublasdx::make_tensor(Y + (size_t)m0 * N + n0, G::get_layout_gmem_c(N));
  cublasdx::copy_fragment<al::c>(acc, gc, part);
}
extern "C" __global__ void dx_smem_size(int* out) {
  out[0] = (int)(cublasdx::cosize(decltype(G::suggest_layout_smem_a().layout){}) * 2 + cublasdx::cosize(decltype(G::suggest_layout_smem_b().layout){}) * 2);
}
