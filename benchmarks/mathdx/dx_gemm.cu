// Part of the 2026-11-30 MathDx study (src/inkling/TODO.md, "MathDx tile
// libraries and cuBLASDx"). Build (CUDA 13.5; MathDx headers from the
// `nvidia-mathdx` 25.6.0 wheel unzipped at $MX = .../nvidia/mathdx):
//   nvcc -O3 -std=c++17 --expt-relaxed-constexpr -gencode arch=compute_120a,code=sm_120a \
//        -I$MX/include -I$MX/external/cutlass/include <file>.cu -lcublasLt -lcublas -lcuda
// (dx_pdl_kernel.cu: -arch=sm_120 -ptx -o dx_pdl_kernel.ptx; run dx_pdl_host next to it.)
// cuBLASDx (MathDx 25.06, cuBLASDx 0.4) block GEMMs on sm_120, in a plain
// pipelined GEMM kernel (one CTA = one BMxBN tile of C, K loop with
// double-buffered cp.async copies), vs cuBLASLt on the same shapes.
// C[M,N] = A[M,K] (row major) * B[K,N] (col major, i.e. B^T stored [N,K]).
#include <cublasdx.hpp>
#include <cublasLt.h>
#include <cuda_fp8.h>
#include <cstdio>
#include <vector>
#include <cmath>
#define CK(x) do{cudaError_t e=(x); if(e){printf("cuda err %s line %d\n", cudaGetErrorString(e), __LINE__); exit(1);} }while(0)
#define CL(x) do{cublasStatus_t e=(x); if(e){printf("cublas err %d line %d\n", (int)e, __LINE__); return -1;} }while(0)

template<class TA, class TC, int BM, int BN, int BK, int THREADS>
using GemmT = decltype(cublasdx::Size<BM, BN, BK>() + cublasdx::Precision<TA, TA, TC>() +
                       cublasdx::Type<cublasdx::type::real>() + cublasdx::Function<cublasdx::function::MM>() +
                       cublasdx::Arrangement<cublasdx::row_major, cublasdx::col_major, cublasdx::row_major>() +
                       cublasdx::Block() + cublasdx::BlockDim<THREADS>() + cublasdx::MaxAlignment() +
                       cublasdx::SM<1200>());

template<class GEMM, int STAGES>
__launch_bounds__(GEMM::max_threads_per_block, 1)
__global__ void dx_kernel(const typename GEMM::a_value_type* A, const typename GEMM::b_value_type* B,
                          typename GEMM::c_value_type* C, int M, int N, int K) {
  using TA = typename GEMM::a_value_type; using TB = typename GEMM::b_value_type;
  constexpr int BM = cublasdx::size_of<GEMM>::m, BN = cublasdx::size_of<GEMM>::n, BK = cublasdx::size_of<GEMM>::k;
  extern __shared__ __align__(128) char smem[];
  auto la = GEMM::suggest_layout_smem_a(); auto lb = GEMM::suggest_layout_smem_b();
  constexpr int sa_bytes = (int)(cublasdx::cosize(decltype(GEMM::suggest_layout_smem_a().layout){}) * sizeof(TA));
  constexpr int sb_bytes = (int)(cublasdx::cosize(decltype(GEMM::suggest_layout_smem_b().layout){}) * sizeof(TB));
  constexpr int stage_bytes = ((sa_bytes + sb_bytes + 127) / 128) * 128;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  auto partitioner = GEMM::suggest_partitioner();
  auto acc = partitioner.make_accumulator_fragment();
  cublasdx::clear(acc);
  using alignment = cublasdx::alignment_of<GEMM>;
  auto load = [&](int kt, int s) {
    TA* sa = reinterpret_cast<TA*>(smem + s * stage_bytes);
    TB* sb = reinterpret_cast<TB*>(smem + s * stage_bytes + sa_bytes);
    auto ga = cublasdx::make_tensor(A + (size_t)m0 * K + kt * BK, GEMM::get_layout_gmem_a(K));
    auto gb = cublasdx::make_tensor(B + (size_t)n0 * K + kt * BK, GEMM::get_layout_gmem_b(K));
    auto ta = cublasdx::make_tensor(sa, la); auto tb = cublasdx::make_tensor(sb, lb);
    cublasdx::copy<GEMM, alignment::a>(ga, ta);
    cublasdx::copy<GEMM, alignment::b>(gb, tb);
  };
  const int KT = K / BK;
  for (int s = 0; s < STAGES - 1 && s < KT; s++) { load(s, s); cute::cp_async_fence(); }
  for (int kt = 0; kt < KT; kt++) {
    cute::cp_async_wait<STAGES - 2>();
    __syncthreads();
    int nk = kt + STAGES - 1;
    if (nk < KT) load(nk, nk % STAGES);
    cute::cp_async_fence();
    int s = kt % STAGES;
    auto ta = cublasdx::make_tensor(reinterpret_cast<TA*>(smem + s * stage_bytes), la);
    auto tb = cublasdx::make_tensor(reinterpret_cast<TB*>(smem + s * stage_bytes + sa_bytes), lb);
    GEMM().execute(ta, tb, acc);
  }
  auto gc = cublasdx::make_tensor(C + (size_t)m0 * N + n0, GEMM::get_layout_gmem_c(N));
  cublasdx::copy_fragment<alignment::c>(acc, gc, partitioner);
}

template<class T> T from_f(float x);
template<> __half from_f<__half>(float x) { return __float2half(x); }
template<> int8_t from_f<int8_t>(float x) { return (int8_t)lrintf(x); }
template<> __nv_fp8_e4m3 from_f<__nv_fp8_e4m3>(float x) { return __nv_fp8_e4m3(x); }
template<class T> float to_f(T x) { return (float)x; }
template<> float to_f<__half>(__half x) { return __half2float(x); }
template<> float to_f<__nv_fp8_e4m3>(__nv_fp8_e4m3 x) { return float(x); }

template<class TA, class TC, int BM, int BN, int BK, int TH, int ST>
void bench(const char* name, int M, int N, int K, int reps) {
  using GEMM = GemmT<TA, TC, BM, BN, BK, TH>;
  using G = typename GEMM::a_value_type;
  constexpr int sa = (int)(cublasdx::cosize(decltype(GEMM::suggest_layout_smem_a().layout){}) * sizeof(TA));
  constexpr int sb = (int)(cublasdx::cosize(decltype(GEMM::suggest_layout_smem_b().layout){}) * sizeof(TA));
  constexpr int stage = ((sa + sb + 127) / 128) * 128;
  int smem = stage * ST;
  std::vector<TA> ha((size_t)M * K), hb((size_t)N * K);
  uint32_t r = 1;
  auto rnd = [&]() { r = r * 1664525u + 1013904223u; return (int)((r >> 24) % 7) - 3; };
  for (auto& x : ha) x = from_f<TA>((float)rnd());
  for (auto& x : hb) x = from_f<TA>((float)rnd());
  TA *da, *db; TC* dc;
  CK(cudaMalloc(&da, ha.size() * sizeof(TA))); CK(cudaMalloc(&db, hb.size() * sizeof(TA)));
  CK(cudaMalloc(&dc, (size_t)M * N * sizeof(TC)));
  CK(cudaMemcpy(da, ha.data(), ha.size() * sizeof(TA), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(db, hb.data(), hb.size() * sizeof(TA), cudaMemcpyHostToDevice));
  auto k = dx_kernel<GEMM, ST>;
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  dim3 grid(N / BN, M / BM);
  k<<<grid, GEMM::block_dim, smem>>>(da, db, dc, M, N, K); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  // check a few entries
  std::vector<TC> hc((size_t)M * N);
  CK(cudaMemcpy(hc.data(), dc, hc.size() * sizeof(TC), cudaMemcpyDeviceToHost));
  double maxerr = 0;
  for (int t = 0; t < 64; t++) {
    int i = (t * 977) % M, j = (t * 1231) % N; double ref = 0;
    for (int kk = 0; kk < K; kk++) ref += (double)to_f(ha[(size_t)i * K + kk]) * to_f(hb[(size_t)j * K + kk]);
    maxerr = fmax(maxerr, fabs(ref - (double)to_f(hc[(size_t)i * N + j])) / (1 + fabs(ref)));
  }
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  cudaEventRecord(e0);
  for (int i = 0; i < reps; i++) k<<<grid, GEMM::block_dim, smem>>>(da, db, dc, M, N, K);
  cudaEventRecord(e1); CK(cudaEventSynchronize(e1));
  float ms; cudaEventElapsedTime(&ms, e0, e1); ms /= reps;
  int regs = 0; cudaFuncAttributes fa; cudaFuncGetAttributes(&fa, k); regs = fa.numRegs;
  printf("dx %-10s %dx%dx%d tile %dx%dx%d th%d st%d smem%d regs%d: %8.1f TFLOP/s  (%.3f ms) relerr %.2e\n", name, M, N, K, BM, BN, BK, TH, ST,
         smem, regs, 2.0 * M * N * K / (ms * 1e-3) / 1e12, ms, maxerr);
  cudaFree(da); cudaFree(db); cudaFree(dc);
}

// cuBLASLt: D[M,N] row-major = A[M,K] row * B ; expressed col-major as D^T[N,M] = B^T[N,K] * A^T
int lt_bench(const char* name, cudaDataType_t ta, cudaDataType_t tc, cublasComputeType_t ct, cudaDataType_t st, int esz, int csz, int M, int N, int K, int reps) {
  cublasLtHandle_t h; CL(cublasLtCreate(&h));
  void *da, *db, *dc, *ws; size_t wsz = 64 << 20;
  CK(cudaMalloc(&da, (size_t)M * K * esz)); CK(cudaMalloc(&db, (size_t)N * K * esz)); CK(cudaMalloc(&dc, (size_t)M * N * csz)); CK(cudaMalloc(&ws, wsz));
  CK(cudaMemset(da, 0, (size_t)M * K * esz)); CK(cudaMemset(db, 0, (size_t)N * K * esz));
  cublasLtMatmulDesc_t op; CL(cublasLtMatmulDescCreate(&op, ct, st));
  cublasOperation_t T = CUBLAS_OP_T, Nn = CUBLAS_OP_N;
  CL(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &T, sizeof(T)));
  CL(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &Nn, sizeof(Nn)));
  cublasLtMatrixLayout_t la, lb, lc;
  CL(cublasLtMatrixLayoutCreate(&la, ta, K, N, K));   // B^T stored [N,K] row = col-major KxN, op T -> NxK
  CL(cublasLtMatrixLayoutCreate(&lb, ta, K, M, K));   // A stored [M,K] row = col-major KxM
  CL(cublasLtMatrixLayoutCreate(&lc, tc, N, M, N));
  cublasLtMatmulPreference_t pref; CL(cublasLtMatmulPreferenceCreate(&pref));
  CL(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof(wsz)));
  cublasLtMatmulHeuristicResult_t res[8]; int nres = 0;
  cublasStatus_t s = cublasLtMatmulAlgoGetHeuristic(h, op, la, lb, lc, lc, pref, 8, res, &nres);
  if (s || nres == 0) { printf("lt %-10s %dx%dx%d: no algo (status %d)\n", name, M, N, K, (int)s); return 0; }
  float alpha_f = 1, beta_f = 0; int32_t alpha_i = 1, beta_i = 0; __half alpha_h = __float2half(1.f), beta_h = __float2half(0.f);
  const void* al = (st == CUDA_R_32I) ? (void*)&alpha_i : (st == CUDA_R_16F) ? (void*)&alpha_h : (void*)&alpha_f;
  const void* be = (st == CUDA_R_32I) ? (void*)&beta_i : (st == CUDA_R_16F) ? (void*)&beta_h : (void*)&beta_f;
  float best = 1e9;
  for (int a = 0; a < nres; a++) {
    if (cublasLtMatmul(h, op, al, db, la, da, lb, be, dc, lc, dc, lc, &res[a].algo, ws, wsz, 0)) continue;
    CK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < reps; i++) cublasLtMatmul(h, op, al, db, la, da, lb, be, dc, lc, dc, lc, &res[a].algo, ws, wsz, 0);
    cudaEventRecord(e1); CK(cudaEventSynchronize(e1));
    float ms; cudaEventElapsedTime(&ms, e0, e1); ms /= reps; if (ms < best) best = ms;
  }
  printf("lt %-10s %dx%dx%d: %8.1f TFLOP/s (%.3f ms, best of %d algos)\n", name, M, N, K, 2.0 * M * N * K / (best * 1e-3) / 1e12, best, nres);
  cudaFree(da); cudaFree(db); cudaFree(dc); cudaFree(ws); cublasLtDestroy(h);
  return 0;
}

int main(int argc, char** argv) {
  int M = 4096, N = 4096, K = 4096, R = 20;
  lt_bench("f16->f32", CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_32F, CUDA_R_32F, 2, 2, M, N, K, R);
  lt_bench("f16->f16", CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_16F, CUDA_R_16F, 2, 2, M, N, K, R);
  lt_bench("s8->s32", CUDA_R_8I, CUDA_R_32I, CUBLAS_COMPUTE_32I, CUDA_R_32I, 1, 4, M, N, K, R);
  lt_bench("e4m3->f32", CUDA_R_8F_E4M3, CUDA_R_16F, CUBLAS_COMPUTE_32F, CUDA_R_32F, 1, 2, M, N, K, R);
  bench<__half, float, 128, 128, 32, 256, 3>("f16->f32", M, N, K, R);
  bench<__half, float, 128, 128, 64, 256, 3>("f16->f32", M, N, K, R);
  bench<__half, __half, 128, 128, 64, 256, 3>("f16->f16", M, N, K, R);
  bench<int8_t, int32_t, 128, 128, 64, 256, 3>("s8->s32", M, N, K, R);
  bench<int8_t, int32_t, 128, 128, 128, 256, 3>("s8->s32", M, N, K, R);
  bench<__nv_fp8_e4m3, float, 128, 128, 64, 256, 3>("e4m3->f32", M, N, K, R);
  bench<__nv_fp8_e4m3, float, 128, 128, 128, 256, 3>("e4m3->f32", M, N, K, R);
  bench<__nv_fp8_e4m3, __half, 128, 128, 128, 256, 3>("e4m3->f16", M, N, K, R);
  return 0;
}
