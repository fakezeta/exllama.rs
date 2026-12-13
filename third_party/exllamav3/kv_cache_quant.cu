// SPDX-License-Identifier: MIT
// Quantization algorithm adapted from Turboderp's q_cache_kernels.cuh at
// 8c593e4e5c88da76a4aaf8f1b1838bb7c1fce4e0. See LICENSE.
// This row-store adapter uses one warp per group, no paging or companding.
#include <cuda_fp16.h>
#include <stdint.h>

namespace {
constexpr unsigned full = 0xffffffffu;
constexpr float r32 = 0.17677669529663688110f;

__device__ float h32(float x, unsigned lane) {
    #pragma unroll
    for (unsigned step = 1; step < 32; step <<= 1) {
        float peer = __shfl_xor_sync(full, x, step);
        x = (lane & step) ? peer - x : x + peer;
    }
    return x;
}
}

// Storage is one allocation: all group payload words, then all half scales.
// g0 is a cache group offset; f16_offset is a contiguous source view offset.
extern "C" __global__ void kv_quant_write(
    uint32_t* cache, const half* src, uint64_t scale_base, uint64_t g0,
    uint64_t f16_offset, unsigned groups, unsigned bits
) {
    unsigned g = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (g >= groups) return; // warp-uniform
    unsigned lane = threadIdx.x % 32;
    float x = h32(__half2float(src[f16_offset + uint64_t(g) * 32 + lane]), lane) * r32;
    float scale = fabsf(x) + 1e-10f;
    #pragma unroll
    for (unsigned step = 1; step < 32; step <<= 1)
        scale = fmaxf(scale, __shfl_xor_sync(full, scale, step));
    unsigned mid = 1u << (bits - 1);
    int code = __float2int_rd(fmaf(x * __fdiv_rn(1.0f, scale), float(mid), float(mid)));
    code = max(0, min(code, int(2 * mid - 1)));

    uint64_t group = g0 + g;
    uint32_t* words = cache + group * bits;
    unsigned rem = bits, base = 0;
    #pragma unroll
    for (unsigned width = 8; width != 0; width >>= 1) {
        if (!(bits & width)) continue;
        rem -= width;
        unsigned field = lane * width;
        unsigned lanes_per_word = 32 / width;
        uint32_t word = ((unsigned(code) >> rem) & ((1u << width) - 1)) << (field % 32);
        // OR within the aligned power-of-two lane segments of one word.
        for (unsigned step = lanes_per_word / 2; step; step >>= 1)
            word |= __shfl_xor_sync(full, word, step);
        if (field % 32 == 0) words[base + field / 32] = word;
        base += width;
    }
    if (!lane) reinterpret_cast<half*>(cache + scale_base)[group] = __float2half_rn(scale);
}

extern "C" __global__ void kv_quant_stage(
    const uint32_t* cache, half* dst, uint64_t scale_base, uint64_t g0,
    uint64_t f16_offset, unsigned groups, unsigned bits
) {
    unsigned g = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (g >= groups) return;
    unsigned lane = threadIdx.x % 32;
    uint64_t group = g0 + g;
    const uint32_t* words = cache + group * bits;
    unsigned code = 0, base = 0;
    #pragma unroll
    for (unsigned width = 8; width != 0; width >>= 1) {
        if (!(bits & width)) continue;
        unsigned field = lane * width;
        unsigned value = words[base + field / 32] >> (field % 32);
        code = (code << width) | (value & ((1u << width) - 1));
        base += width;
    }
    unsigned mid = 1u << (bits - 1);
    float s = __half2float(reinterpret_cast<const half*>(cache + scale_base)[group]) * r32;
    float x = (float(code) - (float(mid) - 0.5f)) * (s / float(mid));
    dst[f16_offset + uint64_t(g) * 32 + lane] = __float2half_rn(h32(x, lane));
}
