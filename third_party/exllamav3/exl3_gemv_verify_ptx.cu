// SPDX-License-Identifier: MIT
// Upstream ExLlamaV3 QTIP GEMV, instantiated for packed verification.
// See LICENSE and README.md in this directory.
#include "exllamav3_ext/util.cuh"
#include "exllamav3_ext/quant/exl3_gemv_kernel.cuh"

#define VERIFY(K, CB, M, CFG, SMEM, HALF, BOUND) \
    template __global__ void exl3_gemv_kernel<K, true, CB, M, CFG, SMEM, HALF, BOUND>(EXL3_GEMM_ARGS);
#define HALF_MODE(K, M, S) VERIFY(K, 2, M, 0, S, true, true) VERIFY(K, 2, M, 1, S, true, true)
#define HALF_RATE(K) HALF_MODE(K, 0, false) HALF_MODE(K, 1, false) HALF_MODE(K, 0, true) HALF_MODE(K, 1, true)
HALF_RATE(1)
HALF_RATE(2)
HALF_RATE(3)

#define INTEGER_MODE(K, CB, M, S) \
    VERIFY(K, CB, M, 0, S, false, true) VERIFY(K, CB, M, 0, S, false, false) \
    VERIFY(K, CB, M, 1, S, false, false)
#define INTEGER_RATE(K, CB, S) INTEGER_MODE(K, CB, 0, S) INTEGER_MODE(K, CB, 1, S)
INTEGER_RATE(4, 0, false)
INTEGER_RATE(4, 1, false)
INTEGER_RATE(4, 2, false)
INTEGER_RATE(2, 1, false)
INTEGER_RATE(2, 2, false)
INTEGER_RATE(2, 1, true)
INTEGER_RATE(2, 2, true)
INTEGER_RATE(3, 1, false)
INTEGER_RATE(3, 2, false)
INTEGER_RATE(3, 1, true)
INTEGER_RATE(3, 2, true)
