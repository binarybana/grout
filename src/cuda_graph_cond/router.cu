// Router kernel of `grout::cuda_graph_cond::ConditionalGraph` (one thread).
//
// Reads the length `t` from a 1-word device buffer and sets the graph's
// conditional handle(s) to the index of the first regime whose upper bound
// is >= t (bounds ascending). t < 1 or t > every bound selects no body.
//
// Regenerate router.ptx (committed; the driver JIT-compiles it at load, the
// `cudaGraphSetConditional` builtin is resolved by the driver, no
// libcudadevrt link needed):
//   nvcc -arch=compute_75 -ptx router.cu -o router.ptx
//   sed -i 's/^\.version .*/.version 8.4/' router.ptx   # load on CUDA >= 12.4 drivers
#include <cuda_runtime.h>

#define MAX_REGIMES 8

struct RouterParams {
    unsigned long long handles[MAX_REGIMES];
    unsigned int bounds[MAX_REGIMES];
    unsigned int n;       // regimes in use (<= MAX_REGIMES)
    unsigned int is_f32;  // d_t holds an f32 (else i32)
    unsigned int mode;    // 0: one SWITCH handle (handles[0] = r); 1: one IF handle per regime (handles[i] = i == r)
    unsigned int pad;
};

extern "C" __global__ void grout_cond_router(const void* d_t, RouterParams p) {
    int t = p.is_f32 ? (int)(*(const float*)d_t) : *(const int*)d_t;
    unsigned int r = p.n;
    // Fully unrolled (static indices keep the params out of local memory).
#pragma unroll
    for (int i = MAX_REGIMES - 1; i >= 0; --i) {
        if (t >= 1 && (unsigned int)i < p.n && (unsigned int)t <= p.bounds[i]) r = i;
    }
    if (p.mode == 0) {
        cudaGraphSetConditional(p.handles[0], r);
    } else {
#pragma unroll
        for (int i = 0; i < MAX_REGIMES; ++i) {
            if ((unsigned int)i < p.n) cudaGraphSetConditional(p.handles[i], (unsigned int)i == r ? 1u : 0u);
        }
    }
}
