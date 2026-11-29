// PTX-generation wrapper for upstream ExLlamaV3's regular GEMM kernel
// (exl3_gemm_kernel.cuh) at commit 8c593e4e5c88da76a4aaf8f1b1838bb7c1fce4e0,
// MIT licensed. Device code is unmodified; taking the address of each
// instantiation forces nvcc to emit it. The mangled entry names are read from
// the generated PTX into the Rust launch table.
//
// exllama.rs only needs decode (m == 1) shapes, so shapes 1..4 are
// instantiated. These cover the bitrates the vendored GEMV does not: integer
// 5/6 bpw and the half-integer 1.5/2.5/3.5 rates (mul1 codebook). Output is
// fp32, residual-free GEMM (exact dequant), matching the CPU path.
//
// Template args: bits, half_k, c_fp32, cb, TILESIZE_M, TILESIZE_K,
// TILESIZE_N, SH_STAGES, FRAG_STAGES.

#include <cuda_fp16.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#include "exllamav3_ext/util.h"
#include "exllamav3_ext/util.cuh"
#include "exllamav3_ext/quant/exl3_gemm_kernel.cuh"

#define EXLLAMA_GEMM_INSTANCES(M, K, N, SH, FR)                          \
    p = (void*) exl3_gemm_kernel<5, false, true, 2, M, K, N, SH, FR>;    \
    p = (void*) exl3_gemm_kernel<6, false, true, 2, M, K, N, SH, FR>;    \
    p = (void*) exl3_gemm_kernel<1, true, true, 2, M, K, N, SH, FR>;     \
    p = (void*) exl3_gemm_kernel<2, true, true, 2, M, K, N, SH, FR>;     \
    p = (void*) exl3_gemm_kernel<3, true, true, 2, M, K, N, SH, FR>;     \
    /* fp16-output variants (experimental EXLLAMA_PACKED_F16 path) */    \
    p = (void*) exl3_gemm_kernel<5, false, false, 2, M, K, N, SH, FR>;   \
    p = (void*) exl3_gemm_kernel<6, false, false, 2, M, K, N, SH, FR>;   \
    p = (void*) exl3_gemm_kernel<1, true, false, 2, M, K, N, SH, FR>;    \
    p = (void*) exl3_gemm_kernel<2, true, false, 2, M, K, N, SH, FR>;    \
    p = (void*) exl3_gemm_kernel<3, true, false, 2, M, K, N, SH, FR>;

__device__ void* all_gemm_instances()
{
    void* p = nullptr;
    EXLLAMA_GEMM_INSTANCES(16, 16, 128, 6, 5)
    EXLLAMA_GEMM_INSTANCES(16, 32, 128, 4, 3)
    EXLLAMA_GEMM_INSTANCES(16, 32, 256, 4, 3)
    EXLLAMA_GEMM_INSTANCES(16, 16, 512, 4, 3)
    return p;
}
