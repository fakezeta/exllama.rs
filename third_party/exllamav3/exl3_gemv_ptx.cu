// PTX-generation wrapper for the upstream ExLlamaV3 small-m GEMV kernel.
//
// The kernel itself is used verbatim from
//   exllamav3/exllamav3_ext/quant/exl3_gemv_kernel.cuh
// at commit 8c593e4e5c88da76a4aaf8f1b1838bb7c1fce4e0. No device code is
// modified here; this file only instantiates the template variants used by
// exllama.rs and is compiled once with nvcc to produce the committed PTX.
//
// Template arguments (see the kernel header):
//   bits, c_fp32, cb, MMODE, CFG, SMEM_STAGE, HALF, BOUND
//
// CFG = 0 is the "narrow" 512-thread / 32-column-per-block configuration.
// BOUND = true generates the two-blocks-per-SM instance so a cooperative grid
// with up to 2 * SM_count blocks is always co-resident.
// MMODE = 0 is the m == 1 decode fast path.
// SMEM_STAGE = false resolves trellis windows with in-warp shuffles.
// HALF = false covers the integer bitrates. 8 bpw is an exllama.rs extension
// of the upstream kernel using a register-only 8-bit window extractor.

#include "exllamav3_ext/util.cuh"
#include "exllamav3_ext/quant/exl3_gemv_kernel.cuh"

// 4 bpw: all three codebooks.
template __global__ void exl3_gemv_kernel<4, true, 0, 0, 0, false, false, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<4, true, 1, 0, 0, false, false, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<4, true, 2, 0, 0, false, false, true>(EXL3_GEMM_ARGS);

// 2 bpw: mul1 and mcg (3inst is not a valid 2 bpw codebook upstream).
template __global__ void exl3_gemv_kernel<2, true, 1, 0, 0, false, false, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<2, true, 2, 0, 0, false, false, true>(EXL3_GEMM_ARGS);

// 3 bpw: mul1 and mcg.
template __global__ void exl3_gemv_kernel<3, true, 1, 0, 0, false, false, true>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<3, true, 2, 0, 0, false, false, true>(EXL3_GEMM_ARGS);

// 8 bpw (exllama.rs extension): register-only dq8_regs_8bits, no SMEM staging,
// no cooperative grid barriers (the caller runs the two Hadamard stages).
template __global__ void exl3_gemv_kernel<8, true, 0, 0, 0, false, false, true, false>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<8, true, 1, 0, 0, false, false, true, false>(EXL3_GEMM_ARGS);
template __global__ void exl3_gemv_kernel<8, true, 2, 0, 0, false, false, true, false>(EXL3_GEMM_ARGS);

