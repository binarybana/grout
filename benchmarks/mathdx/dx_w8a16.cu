// Part of the 2026-11-30 MathDx study (src/inkling/TODO.md, "MathDx tile
// libraries and cuBLASDx"). Build (CUDA 13.5; MathDx headers from the
// `nvidia-mathdx` 25.6.0 wheel unzipped at $MX = .../nvidia/mathdx):
//   nvcc -O3 -std=c++17 --expt-relaxed-constexpr -gencode arch=compute_120a,code=sm_120a \
//        -I$MX/include -I$MX/external/cutlass/include <file>.cu -lcublasLt -lcublas -lcuda
// (dx_pdl_kernel.cu: -arch=sm_120 -ptx -o dx_pdl_kernel.ptx; run dx_pdl_host next to it.)
// Fused Q8_0 W8A16 GEMM with a cuBLASDx block GEMM (f16 x f16 -> f32), vs
// grout's path (q8_dequant to f16 + cublasGemmEx f16/f16 -> f32), on Inkling
// dense shapes at 64-2048 rows. out[n, m] (f32, row stride m) = x[n, k] (f16) . W^T,
// W = q[m, k] (int8) * s[m, k/32] (f16), as q8_dequant: f16(f32(q) * f32(s)).
// Weight copies rotate to defeat the 96 MB L2 (one chunk reads each layer's weights once).
#include <cublasdx.hpp>
#include <cublas_v2.h>
#include <cstdio>
#include <vector>
#include <cmath>
#include <cstring>
#define CK(x) do{cudaError_t e=(x); if(e){printf("cuda err %s line %d\n", cudaGetErrorString(e), __LINE__); exit(1);} }while(0)

template<int BM, int BN, int BK, int TH>
using GemmW = decltype(cublasdx::Size<BM, BN, BK>() + cublasdx::Precision<__half, __half, float>() +
                       cublasdx::Type<cublasdx::type::real>() + cublasdx::Function<cublasdx::function::MM>() +
                       cublasdx::Arrangement<cublasdx::row_major, cublasdx::col_major, cublasdx::row_major>() +
                       cublasdx::Block() + cublasdx::BlockDim<TH>() + cublasdx::MaxAlignment() + cublasdx::SM<1200>());

__device__ __forceinline__ void cp16(void* s, const void* g) {
  unsigned sa = (unsigned)__cvta_generic_to_shared(s);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sa), "l"(g));
}
__device__ __forceinline__ void cp4(void* s, const void* g) {
  unsigned sa = (unsigned)__cvta_generic_to_shared(s);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(sa), "l"(g));
}

template<class GEMM, int STAGES>
struct W8Layout {
  static constexpr int BM = cublasdx::size_of<GEMM>::m, BN = cublasdx::size_of<GEMM>::n, BK = cublasdx::size_of<GEMM>::k;
  static constexpr int sa = (int)(cublasdx::cosize(decltype(GEMM::suggest_layout_smem_a().layout){}) * 2);
  static constexpr int sbh = (int)(cublasdx::cosize(decltype(GEMM::suggest_layout_smem_b().layout){}) * 2);
  static constexpr int sq = BN * BK, ss = BN * (BK / 32) * 2;
  static constexpr int stage = ((sa + sq + ss + 127) / 128) * 128;
  static constexpr int bh_off = stage * STAGES;
  static constexpr int total0 = bh_off + ((sbh + 127) / 128) * 128;
  static constexpr int sc = BM * BN * 4;
  static constexpr int total = total0 > sc ? total0 : sc;
};

// grid: (ceil(m / BN), ceil(n / BM)); x must have ceil(n / BM) * BM readable rows.
template<class GEMM, int STAGES>
__launch_bounds__(GEMM::max_threads_per_block, 1)
__global__ void w8a16_kernel(const __half* __restrict__ x, const int8_t* __restrict__ q, const __half* __restrict__ s,
                             float* __restrict__ out, int n, int m, int k) {
  using L = W8Layout<GEMM, STAGES>;
  constexpr int BM = L::BM, BN = L::BN, BK = L::BK, TH = GEMM::max_threads_per_block;
  extern __shared__ __align__(128) char smem[];
  auto la = GEMM::suggest_layout_smem_a(); auto lb = GEMM::suggest_layout_smem_b();
  const int n0 = blockIdx.x * BN, m0 = blockIdx.y * BM, t = threadIdx.x;
  const int KT = k / BK;
  auto load = [&](int kt, int st) {
    char* base = smem + st * L::stage;
    __half* sa = reinterpret_cast<__half*>(base);
    int8_t* sq = reinterpret_cast<int8_t*>(base + L::sa);
    __half* ss = reinterpret_cast<__half*>(base + L::sa + L::sq);
    auto ta = cublasdx::make_tensor(sa, la);
    // A: BM x BK f16, 16-byte chunks along k
    for (int c = t; c < BM * BK / 8; c += TH) {
      int r = c / (BK / 8), kk = (c % (BK / 8)) * 8;
      cp16(&ta(r, kk), x + (size_t)(m0 + r) * k + kt * BK + kk);
    }
    for (int c = t; c < BN * BK / 16; c += TH) {
      int r = c / (BK / 16), kk = (c % (BK / 16)) * 16;
      int gr = min(n0 + r, m - 1);
      cp16(sq + r * BK + kk, q + (size_t)gr * k + kt * BK + kk);
    }
    for (int c = t; c < BN * (BK / 32) / 2; c += TH) {  // 2 scales (4 bytes) per copy
      int r = c / (BK / 64), j = (c % (BK / 64)) * 2;
      int gr = min(n0 + r, m - 1);
      cp4(ss + r * (BK / 32) + j, s + (size_t)gr * (k / 32) + kt * (BK / 32) + j);
    }
  };
  auto partitioner = GEMM::suggest_partitioner();
  auto acc = partitioner.make_accumulator_fragment();
  cublasdx::clear(acc);
  __half* bh = reinterpret_cast<__half*>(smem + L::bh_off);
  auto tb = cublasdx::make_tensor(bh, lb);
  for (int st = 0; st < STAGES - 1; st++) { if (st < KT) load(st, st); asm volatile("cp.async.commit_group;"); }
  for (int kt = 0; kt < KT; kt++) {
    asm volatile("cp.async.wait_group %0;" :: "n"(STAGES - 2));
    __syncthreads();
    int nk = kt + STAGES - 1;
    if (nk < KT) load(nk, nk % STAGES);
    asm volatile("cp.async.commit_group;");
    char* base = smem + (kt % STAGES) * L::stage;
    const int8_t* sq = reinterpret_cast<const int8_t*>(base + L::sa);
    const __half* ss = reinterpret_cast<const __half*>(base + L::sa + L::sq);
    // dequantize BN x BK int8 into the B tile: 8 values per step
    for (int c = t; c < BN * BK / 8; c += TH) {
      int r = c / (BK / 8), kk = (c % (BK / 8)) * 8;
      float sc = __half2float(ss[r * (BK / 32) + kk / 32]);
      int2 v = *reinterpret_cast<const int2*>(sq + r * BK + kk);
      const int8_t* b = reinterpret_cast<const int8_t*>(&v);
      __align__(16) __half h[8];
#pragma unroll
      for (int i = 0; i < 8; i++) h[i] = __float2half_rn((float)b[i] * sc);
      *reinterpret_cast<uint4*>(&tb(kk, r)) = *reinterpret_cast<uint4*>(h);
    }
    __syncthreads();
    auto ta = cublasdx::make_tensor(reinterpret_cast<__half*>(base), la);
    GEMM().execute(ta, tb, acc);
  }
  asm volatile("cp.async.wait_group 0;");
  __syncthreads();
  float* sc = reinterpret_cast<float*>(smem);
  auto tc = cublasdx::make_tensor(sc, GEMM::get_layout_smem_c());
  cublasdx::copy_fragment<cublasdx::alignment_of<GEMM>::c>(acc, tc, partitioner);
  __syncthreads();
  for (int c = t; c < BM * BN; c += TH) {
    int r = c / BN, j = c % BN;
    if (m0 + r < n && n0 + j < m) out[(size_t)(m0 + r) * m + n0 + j] = tc(r, j);
  }
}

__global__ void dequant_kernel(__half* w, const int8_t* q, const __half* s, int m, int k) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t tot = (size_t)m * k / 8;
  if (i >= tot) return;
  size_t e = i * 8; size_t r = e / k, c = e % k;
  float sc = __half2float(s[r * (k / 32) + c / 32]);
  int2 v = *reinterpret_cast<const int2*>(q + e);
  const int8_t* b = reinterpret_cast<const int8_t*>(&v);
  __align__(16) __half h[8];
  for (int j = 0; j < 8; j++) h[j] = __float2half_rn((float)b[j] * sc);
  *reinterpret_cast<uint4*>(w + e) = *reinterpret_cast<uint4*>(h);
}

struct Shape { const char* name; int m, k; };
constexpr int COPIES = 8;

template<int BM, int BN, int BK, int TH, int ST>
float run_fused(const __half* x, int8_t** q, __half** s, float* out, int n, int m, int k, int reps, bool timing) {
  using GEMM = GemmW<BM, BN, BK, TH>;
  using L = W8Layout<GEMM, ST>;
  auto kern = w8a16_kernel<GEMM, ST>;
  static bool init = false;
  if (!init) { CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, L::total)); init = true; }
  dim3 grid((m + BN - 1) / BN, (n + BM - 1) / BM);
  if (!timing) { kern<<<grid, GEMM::block_dim, L::total>>>(x, q[0], s[0], out, n, m, k); CK(cudaGetLastError()); return 0; }
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  cudaEventRecord(e0);
  for (int i = 0; i < reps; i++) kern<<<grid, GEMM::block_dim, L::total>>>(x, q[i % COPIES], s[i % COPIES], out, n, m, k);
  cudaEventRecord(e1); CK(cudaEventSynchronize(e1));
  float ms; cudaEventElapsedTime(&ms, e0, e1); return ms / reps;
}

int main(int argc, char** argv) {
  Shape shapes[] = {{"q_side", 6552, 2304}, {"o_proj", 2304, 3072}, {"kv1024", 1024, 2304}, {"kv1056", 1056, 2304}};
  int rows[] = {64, 128, 192, 256, 384, 512, 1024, 2048};
  cublasHandle_t h; cublasCreate(&h);
  const int NMAX = 2048, KMAX = 3072, MMAX = 6552;
  __half* x; float *out, *out2; __half* wdq;
  CK(cudaMalloc(&x, (size_t)(NMAX + 128) * KMAX * 2)); CK(cudaMalloc(&out, (size_t)NMAX * MMAX * 4)); CK(cudaMalloc(&out2, (size_t)NMAX * MMAX * 4));
  CK(cudaMalloc(&wdq, (size_t)MMAX * KMAX * 2));
  std::vector<__half> hx((size_t)(NMAX + 128) * KMAX);
  uint32_t r = 7; auto rnd = [&]() { r = r * 1664525u + 1013904223u; return (int)(r >> 8); };
  for (auto& v : hx) v = __float2half(((rnd() % 2001) - 1000) / 400.0f);
  CK(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
  for (auto& sh : shapes) {
    int m = sh.m, k = sh.k;
    int8_t* q[COPIES]; __half* s[COPIES];
    std::vector<int8_t> hq((size_t)m * k); std::vector<__half> hs((size_t)m * k / 32);
    for (auto& v : hq) v = (int8_t)((rnd() % 255) - 127);
    for (auto& v : hs) v = __float2half(((rnd() % 1000) + 1) / 1.0e5f);
    for (int c = 0; c < COPIES; c++) {
      CK(cudaMalloc(&q[c], hq.size())); CK(cudaMalloc(&s[c], hs.size() * 2));
      CK(cudaMemcpy(q[c], hq.data(), hq.size(), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(s[c], hs.data(), hs.size() * 2, cudaMemcpyHostToDevice));
    }
    for (int n : rows) {
      float alpha = 1, beta = 0;
      auto ref_call = [&](int i) {
        int tot = m * k / 8;
        dequant_kernel<<<(tot + 255) / 256, 256>>>(wdq, q[i % COPIES], s[i % COPIES], m, k);
        cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, wdq, CUDA_R_16F, k, x, CUDA_R_16F, k, &beta, out2, CUDA_R_32F, m,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
      };
      ref_call(0); CK(cudaDeviceSynchronize());
      int reps = 40;
      // timing: reference
      cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
      float ms_ref = 1e9, ms_gemm = 1e9;
      for (int rr = 0; rr < 2; rr++) {
        cudaEventRecord(e0); for (int i = 0; i < reps; i++) ref_call(i); cudaEventRecord(e1); CK(cudaEventSynchronize(e1));
        float ms; cudaEventElapsedTime(&ms, e0, e1); ms_ref = fminf(ms_ref, ms / reps);
        cudaEventRecord(e0);
        for (int i = 0; i < reps; i++)
          cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, wdq, CUDA_R_16F, k, x, CUDA_R_16F, k, &beta, out2, CUDA_R_32F, m,
                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        cudaEventRecord(e1); CK(cudaEventSynchronize(e1)); cudaEventElapsedTime(&ms, e0, e1); ms_gemm = fminf(ms_gemm, ms / reps);
      }
      ref_call(0); CK(cudaDeviceSynchronize());
      std::vector<float> want((size_t)n * m); CK(cudaMemcpy(want.data(), out2, want.size() * 4, cudaMemcpyDeviceToHost));
      double flop = 2.0 * n * m * k;
      printf("%-7s n=%4d  dequant+cublas %7.1f us (%5.1f TF)  cublas alone %7.1f us (%5.1f TF)\n", sh.name, n, ms_ref * 1e3,
             flop / (ms_ref * 1e-3) / 1e12, ms_gemm * 1e3, flop / (ms_gemm * 1e-3) / 1e12);
      auto check = [&](const char* tag, float ms) {
        std::vector<float> got((size_t)n * m); CK(cudaMemcpy(got.data(), out, got.size() * 4, cudaMemcpyDeviceToHost));
        double maxrel = 0, scale = 0; long diff = 0;
        for (size_t i = 0; i < got.size(); i++) scale = fmax(scale, fabs(want[i]));
        for (size_t i = 0; i < got.size(); i++) { double d = fabs(got[i] - want[i]); if (d > 0) diff++; maxrel = fmax(maxrel, d / scale); }
        printf("        %-22s %7.1f us (%5.1f TF)  x%.2f vs dequant+cublas   max|d|/max %.1e, %ld/%zu differ\n", tag, ms * 1e3,
               flop / (ms * 1e-3) / 1e12, ms_ref / ms, maxrel, diff, got.size());
      };
#define TRY(BM, BN, BK, TH, ST) { CK(cudaMemset(out, 0, (size_t)n * m * 4)); run_fused<BM, BN, BK, TH, ST>(x, q, s, out, n, m, k, reps, false); CK(cudaDeviceSynchronize()); \
        float ms = fminf(run_fused<BM, BN, BK, TH, ST>(x, q, s, out, n, m, k, reps, true), run_fused<BM, BN, BK, TH, ST>(x, q, s, out, n, m, k, reps, true)); \
        run_fused<BM, BN, BK, TH, ST>(x, q, s, out, n, m, k, reps, false); CK(cudaDeviceSynchronize()); \
        check("dx " #BM "x" #BN "x" #BK " t" #TH " s" #ST, ms); }
      TRY(64, 128, 64, 256, 3);
      TRY(128, 128, 64, 256, 3);
      TRY(64, 64, 64, 128, 4);
      TRY(128, 64, 64, 256, 3);
    }
    for (int c = 0; c < COPIES; c++) { cudaFree(q[c]); cudaFree(s[c]); }
  }
  return 0;
}
