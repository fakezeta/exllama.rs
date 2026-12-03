// PTX-generation wrapper for the upstream ExLlamaV3 small-m GEMV kernel.
//
// The kernel itself comes from
//   exllamav3/exllamav3_ext/quant/exl3_gemv_kernel.cuh
// at commit 8c593e4e5c88da76a4aaf8f1b1838bb7c1fce4e0, with the clearly marked
// exllama.rs local patches (8 bpw register extractor, COOP switch). This file
// only instantiates the template variants used by exllama.rs and is compiled
// once with nvcc to produce the committed PTX.
//
// Template arguments (see the kernel header):
//   bits, c_fp32, cb, MMODE, CFG, SMEM_STAGE, HALF, BOUND, COOP
//
// CFG = 0 ("narrow"): 512 threads, 32 output columns per block.
// CFG = 1 ("wide"):   256 threads, 64 output columns per block; upstream's
//                     heuristic selects it for large-n/small-k shapes.
// MMODE = 0 is the m == 1 decode fast path.
// SMEM_STAGE = false resolves trellis windows with in-warp shuffles.
// HALF = false covers the integer bitrates; 8 bpw uses the local register-only
// 8-bit extractor and COOP = false (no grid barriers).

#include "exllamav3_ext/util.cuh"
#include "exllamav3_ext/quant/exl3_gemv_kernel.cuh"

#ifdef EXLLAMA_GEMV_HALF_OUTPUT
// The cooperative epilogue also supports half storage. 8 bpw keeps the
// existing float intermediate because its output Hadamard is a separate op.
template __global__ void exl3_gemv_kernel<4, false, 0, 0, 0, false, false, true, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<4, false, 1, 0, 0, false, false, true, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<4, false, 2, 0, 0, false, false, true, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<2, false, 1, 0, 0, false, false, true, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<2, false, 2, 0, 0, false, false, true, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<3, false, 1, 0, 0, false, false, true, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<3, false, 2, 0, 0, false, false, true, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<4, false, 0, 0, 1, false, false, true, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<4, false, 1, 0, 1, false, false, true, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<4, false, 2, 0, 1, false, false, true, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<2, false, 1, 0, 1, false, false, true, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<2, false, 2, 0, 1, false, false, true, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<3, false, 1, 0, 1, false, false, true, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<3, false, 2, 0, 1, false, false, true, true>(EXL3_GEMM_ARGS);
#else
// CFG 0 (narrow), all supported bitrates/codebooks.
template __global__ void exl3_gemv_kernel<4, true, 0, 0, 0, false, false, true, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<4, true, 1, 0, 0, false, false, true, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<4, true, 2, 0, 0, false, false, true, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<2, true, 1, 0, 0, false, false, true, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<2, true, 2, 0, 0, false, false, true, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<3, true, 1, 0, 0, false, false, true, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<3, true, 2, 0, 0, false, false, true, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<8, true, 0, 0, 0, false, false, true, false>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<8, true, 1, 0, 0, false, false, true, false>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<8, true, 2, 0, 0, false, false, true, false>(EXL3_GEMM_ARGS);

// CFG 1 (wide), the same variants for large-n shapes.
template __global__ void exl3_gemv_kernel<4, true, 0, 0, 1, false, false, true, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<4, true, 1, 0, 1, false, false, true, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<4, true, 2, 0, 1, false, false, true, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<2, true, 1, 0, 1, false, false, true, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<2, true, 2, 0, 1, false, false, true, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<3, true, 1, 0, 1, false, false, true, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<3, true, 2, 0, 1, false, false, true, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<8, true, 0, 0, 1, false, false, true, false>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<8, true, 1, 0, 1, false, false, true, false>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<8, true, 2, 0, 1, false, false, true, false>(EXL3_GEMM_ARGS);
#endif
