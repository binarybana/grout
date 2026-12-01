// Part of the 2026-11-30 MathDx study (src/inkling/TODO.md, "MathDx tile
// libraries and cuBLASDx"). Build (CUDA 13.5; MathDx headers from the
// `nvidia-mathdx` 25.6.0 wheel unzipped at $MX = .../nvidia/mathdx):
//   nvcc -O3 -std=c++17 --expt-relaxed-constexpr -gencode arch=compute_120a,code=sm_120a \
//        -I$MX/include -I$MX/external/cutlass/include <file>.cu -lcublasLt -lcublas -lcuda
// (dx_pdl_kernel.cu: -arch=sm_120 -ptx -o dx_pdl_kernel.ptx; run dx_pdl_host next to it.)
// Loads dx_pdl_kernel.ptx with the driver API (as grout loads its PTX), runs
// Y1 = X.W^T then Y2 = Y1.W^T with the second launch PDL, captured in a CUDA
// graph and replayed; checks exact results (small integers).
#include <cuda.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <vector>
#include <fstream>
#include <sstream>
#define D(x) do{CUresult r=(x); if(r){const char* s; cuGetErrorString(r,&s); printf("CU err %s line %d\n", s, __LINE__); return 1;}}while(0)
int main() {
  D(cuInit(0)); CUdevice dev; D(cuDeviceGet(&dev, 0)); CUcontext ctx; D(cuDevicePrimaryCtxRetain(&ctx, dev)); D(cuCtxSetCurrent(ctx));
  std::ifstream f("dx_pdl_kernel.ptx"); std::stringstream ss; ss << f.rdbuf(); std::string ptx = ss.str();
  CUmodule mod; D(cuModuleLoadData(&mod, ptx.c_str()));
  CUfunction fg, fs; D(cuModuleGetFunction(&fg, mod, "dx_gemm_pdl")); D(cuModuleGetFunction(&fs, mod, "dx_smem_size"));
  const int M = 256, N = 256, K = 256;
  CUdeviceptr x, w, y1, y2, sz;
  D(cuMemAlloc(&x, M * K * 2)); D(cuMemAlloc(&w, N * K * 2)); D(cuMemAlloc(&y1, M * N * 2)); D(cuMemAlloc(&y2, M * N * 2)); D(cuMemAlloc(&sz, 4));
  std::vector<__half> hx(M * K), hw(N * K);
  std::vector<float> fx(M * K), fw(N * K);
  for (int i = 0; i < M * K; i++) { fx[i] = (float)((i * 7) % 3 - 1); hx[i] = __float2half(fx[i]); }
  for (int i = 0; i < N * K; i++) { fw[i] = (i % 17 == (i / K) % 17) ? 1.f : 0.f; hw[i] = __float2half(fw[i]); }
  D(cuMemcpyHtoD(x, hx.data(), M * K * 2)); D(cuMemcpyHtoD(w, hw.data(), N * K * 2));
  void* sargs[] = {&sz}; D(cuLaunchKernel(fs, 1, 1, 1, 1, 1, 1, 0, 0, sargs, 0)); int smem; D(cuMemcpyDtoH(&smem, sz, 4));
  D(cuFuncSetAttribute(fg, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem));
  CUstream st; D(cuStreamCreate(&st, CU_STREAM_NON_BLOCKING));
  int m = M, n = N, k = K;
  auto launch = [&](CUdeviceptr a, CUdeviceptr out, bool pdl) -> CUresult {
    void* args[] = {&a, &w, &out, &m, &n, &k};
    CUlaunchConfig cfg = {}; cfg.gridDimX = N / 64; cfg.gridDimY = M / 64; cfg.gridDimZ = 1;
    cfg.blockDimX = 128; cfg.blockDimY = 1; cfg.blockDimZ = 1; cfg.sharedMemBytes = smem; cfg.hStream = st;
    CUlaunchAttribute at[1]; at[0].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION; at[0].value.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = pdl ? at : nullptr; cfg.numAttrs = pdl ? 1 : 0;
    return cuLaunchKernelEx(&cfg, fg, args, nullptr);
  };
  D(cuStreamBeginCapture(st, CU_STREAM_CAPTURE_MODE_RELAXED));
  D(launch(x, y1, false)); D(launch(y1, y2, true));
  CUgraph g; D(cuStreamEndCapture(st, &g));
  size_t nn = 0; D(cuGraphGetNodes(g, nullptr, &nn));
  CUgraphExec ge; D(cuGraphInstantiate(&ge, g, 0));
  for (int r = 0; r < 10; r++) D(cuGraphLaunch(ge, st));
  D(cuStreamSynchronize(st));
  std::vector<__half> h2(M * N); D(cuMemcpyDtoH(h2.data(), y2, M * N * 2));
  // host ref
  std::vector<float> r1(M * N), r2(M * N);
  for (int i = 0; i < M; i++) for (int j = 0; j < N; j++) { float s = 0; for (int kk = 0; kk < K; kk++) s += fx[i * K + kk] * fw[j * K + kk]; r1[i * N + j] = s; }
  for (int i = 0; i < M; i++) for (int j = 0; j < N; j++) { float s = 0; for (int kk = 0; kk < K; kk++) s += r1[i * K + kk] * fw[j * K + kk]; r2[i * N + j] = s; }
  int bad = 0; for (int i = 0; i < M * N; i++) if (__half2float(h2[i]) != r2[i]) bad++;
  printf("PTX-loaded cuBLASDx GEMM, 2 launches (2nd PDL) in a CUDA graph (%zu nodes), 10 replays: %d/%d mismatches -> %s\n", nn, bad, M * N, bad ? "FAIL" : "PASS");
  return 0;
}
