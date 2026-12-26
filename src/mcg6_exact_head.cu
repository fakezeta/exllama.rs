// Serial-FMA specialization of the existing EXL3 MCG head fallback. Each output column performs its 2048 FMAs in the generic
// fallback's K order. Defaults are the checked-in sm_80 PTX configuration.
#include <cuda_runtime.h>
#include <stdint.h>

#ifndef MCG_EXACT_COLUMNS
#define MCG_EXACT_COLUMNS 1
#endif
#ifndef MCG_EXACT_UNROLL
#define MCG_EXACT_UNROLL 16
#endif
#ifndef MCG_EXACT_SHUFFLE
#define MCG_EXACT_SHUFFLE 0
#endif
static_assert(!MCG_EXACT_SHUFFLE || MCG_EXACT_COLUMNS == 1);
static_assert(MCG_EXACT_COLUMNS == 1 || MCG_EXACT_COLUMNS == 2 || MCG_EXACT_COLUMNS == 4);

extern "C" __global__ void mcg6_exact_head_dot(
    const uint32_t* __restrict__ words,
    const float* __restrict__ x,
    const float* __restrict__ lut,
    float* __restrict__ out) {
    constexpr unsigned N = 248320, TN = 15520, NW = 48;
    unsigned j = (blockIdx.x * blockDim.x + threadIdx.x) * MCG_EXACT_COLUMNS;
    if (j >= N) return;
    float acc[MCG_EXACT_COLUMNS] = {};
    for (unsigned tk = 0; tk < 128; ++tk) {
#if MCG_EXACT_SHUFFLE
        const uint32_t* source = words + (tk * TN + (j >> 4)) * NW;
        unsigned lane = j & 15;
        uint32_t v0 = __ldg(source + lane);
        uint32_t v1 = __ldg(source + lane + 16);
        uint32_t v2 = __ldg(source + lane + 32);
#endif
        #pragma unroll MCG_EXACT_UNROLL
        for (unsigned r = 0; r < 16; ++r) {
            float xr = __ldg(x + tk * 16 + r);
            #pragma unroll
            for (unsigned q = 0; q < MCG_EXACT_COLUMNS; ++q) {
                unsigned col = j + q, c = col & 15, tn = col >> 4;
                const uint32_t* tile = words + (tk * TN + tn) * NW;
                unsigned i = ((((c & 7) << 2) | ((r & 7) >> 1)) << 3)
                           + (r & 1) + ((r & 8) >> 2) + ((c & 8) >> 1);
                int bit = int(6 * (i + 1)) - 16;
                if (bit < 0) bit += 1536;
                unsigned wi = unsigned(bit) >> 5, off = unsigned(bit) & 31;
#if MCG_EXACT_SHUFFLE
                unsigned wi1 = wi == 47 ? 0 : wi + 1;
                uint32_t a0 = __shfl_sync(0xffffffff, v0, wi & 15, 16);
                uint32_t a1 = __shfl_sync(0xffffffff, v1, wi & 15, 16);
                uint32_t a2 = __shfl_sync(0xffffffff, v2, wi & 15, 16);
                uint32_t b0 = __shfl_sync(0xffffffff, v0, wi1 & 15, 16);
                uint32_t b1 = __shfl_sync(0xffffffff, v1, wi1 & 15, 16);
                uint32_t b2 = __shfl_sync(0xffffffff, v2, wi1 & 15, 16);
                uint32_t w0 = wi < 16 ? a0 : wi < 32 ? a1 : a2;
                uint32_t w1 = wi1 < 16 ? b0 : wi1 < 32 ? b1 : b2;
#else
                uint32_t w0 = __ldg(tile + wi);
                uint32_t w1 = __ldg(tile + (wi == 47 ? 0 : wi + 1));
#endif
                unsigned shift = 48 - off;
                uint32_t idx = (shift > 31 ? w0 >> (shift - 32)
                                           : __funnelshift_r(w1, w0, shift)) & 65535;
                acc[q] = __fmaf_rn(__ldg(lut + idx), xr, acc[q]);
            }
        }
    }
    #pragma unroll
    for (unsigned q = 0; q < MCG_EXACT_COLUMNS; ++q) out[j + q] = acc[q];
}
