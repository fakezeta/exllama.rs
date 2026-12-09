// PTX wrapper for the vendored ExLlamaV3 GEMM, MIT licensed.
// Shapes 1..4 use upstream's 16-row tiles. Keep this module separate from
// the 32-row prompt prefill and eager single-token decode modules.
#include <cuda_fp16.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#include "exllamav3_ext/util.h"
#include "exllamav3_ext/util.cuh"
#include "exllamav3_ext/quant/exl3_gemm_kernel.cuh"

#define VERIFY(bits, half_k, cb, shape) \
    exl3_gemm_kernel<bits, half_k, true, cb, EXL3_GEMM_SHAPE_##shape>
#define INTEGER_RATES(cb, s) \
    VERIFY(1, false, cb, s), VERIFY(2, false, cb, s), \
    VERIFY(3, false, cb, s), VERIFY(4, false, cb, s), \
    VERIFY(5, false, cb, s), VERIFY(6, false, cb, s), \
    VERIFY(7, false, cb, s), VERIFY(8, false, cb, s)
#define SHAPE(s) \
    INTEGER_RATES(0, s), INTEGER_RATES(1, s), INTEGER_RATES(2, s), \
    VERIFY(1, true, 2, s), VERIFY(2, true, 2, s), VERIFY(3, true, 2, s)

__device__ fp_exl3_gemm_kernel verify_instances[] = {
    SHAPE(1), SHAPE(2), SHAPE(3), SHAPE(4),
};
