// Part of the 2026-11-30 MathDx study (src/inkling/TODO.md, "MathDx tile
// libraries and cuBLASDx"). Build (CUDA 13.5; MathDx headers from the
// `nvidia-mathdx` 25.6.0 wheel unzipped at $MX = .../nvidia/mathdx):
//   nvcc -O3 -std=c++17 --expt-relaxed-constexpr -gencode arch=compute_120a,code=sm_120a \
//        -I$MX/include -I$MX/external/cutlass/include <file>.cu -lcublasLt -lcublas -lcuda
// (dx_pdl_kernel.cu: -arch=sm_120 -ptx -o dx_pdl_kernel.ptx; run dx_pdl_host next to it.)
// Peak mma.sync throughput per instruction kind on this GPU (register-only loop).
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t e=(x); if(e){printf("err %s line %d\n", cudaGetErrorString(e), __LINE__); exit(1);} }while(0)
constexpr int CH = 8;  // independent accumulator chains per warp
constexpr int IT = 4096;

#define KERNEL(name, ACCT, NACC, ASM, ...) \
__global__ void name(float* out, uint32_t seed) { \
  uint32_t a0 = seed ^ threadIdx.x, a1 = a0*3, a2 = a0*5, a3 = a0*7, b0 = a0*11, b1 = a0*13; \
  uint32_t sa = 0x7f7f7f7f ^ (seed & 1), sb = 0x7f7f7f7f; \
  ACCT c[CH][NACC]; \
  for (int i=0;i<CH;i++) for (int j=0;j<NACC;j++) c[i][j]=0; \
  for (int it=0; it<IT; it++) { \
    _Pragma("unroll") for (int i=0;i<CH;i++) { asm volatile(ASM : __VA_ARGS__); } \
  } \
  float s=0; for (int i=0;i<CH;i++) for (int j=0;j<NACC;j++) s += (float)c[i][j]; \
  if (s == 1234.5f) out[threadIdx.x] = s; \
}

// f16 x f16 -> f32, m16n8k16
KERNEL(k_f16_f32, float, 4,
 "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};",
 "+f"(c[i][0]),"+f"(c[i][1]),"+f"(c[i][2]),"+f"(c[i][3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1))
// f16 x f16 -> f16
KERNEL(k_f16_f16, uint32_t, 2,
 "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};",
 "+r"(c[i][0]),"+r"(c[i][1]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1))
// bf16 -> f32
KERNEL(k_bf16_f32, float, 4,
 "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};",
 "+f"(c[i][0]),"+f"(c[i][1]),"+f"(c[i][2]),"+f"(c[i][3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1))
// s8 x s8 -> s32, m16n8k32
KERNEL(k_s8_s32, int, 4,
 "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};",
 "+r"(c[i][0]),"+r"(c[i][1]),"+r"(c[i][2]),"+r"(c[i][3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1))
// e4m3 x e4m3 -> f32, m16n8k32
KERNEL(k_e4m3_f32, float, 4,
 "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};",
 "+f"(c[i][0]),"+f"(c[i][1]),"+f"(c[i][2]),"+f"(c[i][3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1))
// e4m3 x e4m3 -> f16, m16n8k32
KERNEL(k_e4m3_f16, uint32_t, 2,
 "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};",
 "+r"(c[i][0]),"+r"(c[i][1]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1))
// kind::f8f6f4 e4m3 -> f32 (sm_120a)
KERNEL(k_f8f6f4_f32, float, 4,
 "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};",
 "+f"(c[i][0]),"+f"(c[i][1]),"+f"(c[i][2]),"+f"(c[i][3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1))
// MXFP8: kind::mxf8f6f4 block_scale e4m3 x e4m3, ue8m0 scales, m16n8k32
KERNEL(k_mxf8_f32, float, 4,
 "{ .reg .b16 bid, tid; mov.b16 bid, 0; mov.b16 tid, 0;\n"
 "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{bid,tid},%11,{bid,tid}; }",
 "+f"(c[i][0]),"+f"(c[i][1]),"+f"(c[i][2]),"+f"(c[i][3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sa),"r"(sb))
// NVFP4: kind::mxf4nvf4 block_scale scale_vec::4X e2m1, ue4m3 scales, m16n8k64
KERNEL(k_nvf4_f32, float, 4,
 "{ .reg .b16 bid, tid; mov.b16 bid, 0; mov.b16 tid, 0;\n"
 "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{bid,tid},%11,{bid,tid}; }",
 "+f"(c[i][0]),"+f"(c[i][1]),"+f"(c[i][2]),"+f"(c[i][3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sa),"r"(sb))

template <typename K> void run(const char* name, K k, double flop_per_mma) {
  float* out; CK(cudaMalloc(&out, 4096));
  int blocks = 170 * 8, threads = 128;
  k<<<blocks, threads>>>(out, 1); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  cudaEventRecord(e0);
  for (int r=0;r<3;r++) k<<<blocks, threads>>>(out, r);
  cudaEventRecord(e1); CK(cudaEventSynchronize(e1));
  float ms; cudaEventElapsedTime(&ms, e0, e1);
  double mmas = 3.0 * blocks * (threads/32) * (double)IT * CH;
  printf("%-14s %8.1f TFLOP/s (dense)\n", name, mmas * flop_per_mma / (ms*1e-3) / 1e12);
  cudaFree(out);
}
int main() {
  run("f16->f32",  k_f16_f32,  2.0*16*8*16);
  run("f16->f16",  k_f16_f16,  2.0*16*8*16);
  run("bf16->f32", k_bf16_f32, 2.0*16*8*16);
  run("s8->s32",   k_s8_s32,   2.0*16*8*32);
  run("e4m3->f32", k_e4m3_f32, 2.0*16*8*32);
  run("e4m3->f16", k_e4m3_f16, 2.0*16*8*32);
  run("f8f6f4 e4m3->f32", k_f8f6f4_f32, 2.0*16*8*32);
  run("mxf8 ->f32",  k_mxf8_f32, 2.0*16*8*32);
  run("nvf4 ->f32",  k_nvf4_f32, 2.0*16*8*64);
}
