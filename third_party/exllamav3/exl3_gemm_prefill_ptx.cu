// PTX wrapper for the vendored ExLlamaV3 GEMM, MIT licensed.
// Use upstream shape 5: one 32-row tile per full prompt chunk. Each decoded
// B fragment is shared across the rows. Decode uses its own PTX module.
#include <cuda_fp16.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#include "exllamav3_ext/util.h"
#include "exllamav3_ext/util.cuh"
#include "exllamav3_ext/quant/exl3_gemm_kernel.cuh"

#define PREFILL(bits, half_k, cb) \
    exl3_gemm_kernel<bits, half_k, true, cb, EXL3_GEMM_SHAPE_5>
#define INTEGER_RATES(cb) \
    PREFILL(1, false, cb), PREFILL(2, false, cb), \
    PREFILL(3, false, cb), PREFILL(4, false, cb), \
    PREFILL(5, false, cb), PREFILL(6, false, cb), \
    PREFILL(7, false, cb), PREFILL(8, false, cb)

// Taking the addresses forces nvcc to emit the corresponding entry points.
__device__ fp_exl3_gemm_kernel prefill_instances[] = {
    INTEGER_RATES(0), INTEGER_RATES(1), INTEGER_RATES(2),
    PREFILL(1, true, 2), PREFILL(2, true, 2), PREFILL(3, true, 2),
};
