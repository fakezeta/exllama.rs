// Extracted from MIT-licensed ExLlamaV3 exl3_gemv_fp32.cu
// revision 01194eba7a506a160ec9e05c8e172f2361a0b519, SHA-256
// 69af015e7e6fb0e30d1659ac5f9464096e57c4238ae62781d932a661d1d55797.
// Local adapter: K=4/mul1, M=1; ksplit=1 or explicit split workspace.
// Launch 128 threads; shared bytes = ceil(K/128/ksplit)*512 + 1024.
#include <cuda_fp16.h>
#include <stdint.h>
#include <stddef.h>
#include "exllamav3_ext/ptx.cuh"

namespace upstream_fp32 {
constexpr float R_SCALE = 0.088388347648f;      // 1/sqrt(128)

// Exact mul1 (cb == 2) constants matching codebook.cuh:
//   w = k_inv * (1024 + byte_sum) + k_bias
//     = K_INV * (byte_sum - 510) + K_RESID
// IEEE-754 FP32 bit-hack: 0x4B000000u = 2^23 = 8388608.0f (ULP = 1.0f).
// dp4a.u32.u32(w * MUL1_M, 0x01010101u, 0x4B000000u) produces exact float(8388608 + byte_sum)
// with ZERO I2F; subtracting 8389118.0f on the 32-wide FP32 pipe gives exact float(byte_sum - 510).
constexpr uint32_t MUL1_M  = 0x83DCD12Du;
constexpr uint32_t MAGIC_U = 0x4B000000u;
constexpr float    MAGIC_F = 8389118.0f;
constexpr float    K_INV   = 0.00676727294921875f;  // __ushort_as_half(0x1eee)
constexpr float    K_RESID = -0.0018157958984375f;  // __ushort_as_half(0xc931) + 1534.0f * K_INV

__device__ __forceinline__ uint32_t dp4a_uu(uint32_t a, uint32_t b, uint32_t c)
{
    uint32_t d;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ float mul1_w_fp32(uint32_t w)
{
    uint32_t fb = dp4a_uu(w * MUL1_M, 0x01010101u, MAGIC_U);
    return __uint_as_float(fb) - MAGIC_F;
}

__device__ __forceinline__ void shuffle_had_f4x32(float& v0, float& v1, float& v2, float& v3, int lane)
{
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1)
    {
        float o0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        float o1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        float o2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        float o3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        bool neg = (lane & mask) != 0;
        v0 = neg ? (o0 - v0) : (v0 + o0);
        v1 = neg ? (o1 - v1) : (v1 + o1);
        v2 = neg ? (o2 - v2) : (v2 + o2);
        v3 = neg ? (o3 - v3) : (v3 + o3);
    }
}

__device__ __forceinline__ void had128_reg(float& v0, float& v1, float& v2, float& v3, int lane)
{
    float s0 = v0 + v1, d0 = v0 - v1;
    float s1 = v2 + v3, d1 = v2 - v3;
    float h0 = s0 + s1, h1 = d0 + d1;
    float h2 = s0 - s1, h3 = d0 - d1;
    shuffle_had_f4x32(h0, h1, h2, h3, lane);
    v0 = h0 * R_SCALE;
    v1 = h1 * R_SCALE;
    v2 = h2 * R_SCALE;
    v3 = h3 * R_SCALE;
}

template <int SHIFT>
__device__ __forceinline__ void ext8_k1_imm
(
    uint32_t a, uint32_t b,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
    uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7
)
{
    uint32_t v;
    if constexpr (SHIFT == 0) v = b;
    else v = __funnelshift_r(b, a, SHIFT);
    w7 = v & 0xffffu;
    BFE16_IMM(w6, v, 1);
    BFE16_IMM(w5, v, 2);
    BFE16_IMM(w4, v, 3);
    BFE16_IMM(w3, v, 4);
    BFE16_IMM(w2, v, 5);
    BFE16_IMM(w1, v, 6);
    BFE16_IMM(w0, v, 7);
}

template <int SHIFT16>
__device__ __forceinline__ void ext8_k2_imm
(
    uint32_t a, uint32_t b,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
    uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7
)
{
    uint32_t v;
    if constexpr (SHIFT16) FSHF_IMM(v, b, a, 16);
    else v = b;
    w7 = v & 0xffffu;
    BFE16_IMM(w6, v, 2);
    BFE16_IMM(w5, v, 4);
    BFE16_IMM(w4, v, 6);
    BFE16_IMM(w3, v, 8);
    BFE16_IMM(w2, v, 10);
    BFE16_IMM(w1, v, 12);
    BFE16_IMM(w0, v, 14);
}

template <int S2>
__device__ __forceinline__ void ext8_k3_imm
(
    uint32_t a, uint32_t b,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
    uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7
)
{
    uint32_t t_hi, t_lo;
    if constexpr (S2 == 0) t_hi = b;
    else t_hi = __funnelshift_r(b, a, S2);
    if constexpr (S2 + 12 >= 32) t_lo = a >> (S2 + 12 - 32);
    else t_lo = __funnelshift_r(b, a, S2 + 12);
    w7 = t_hi & 0xffffu;
    BFE16_IMM(w6, t_hi, 3);
    BFE16_IMM(w5, t_hi, 6);
    BFE16_IMM(w4, t_hi, 9);
    w3 = t_lo & 0xffffu;
    BFE16_IMM(w2, t_lo, 3);
    BFE16_IMM(w1, t_lo, 6);
    BFE16_IMM(w0, t_lo, 9);
}

__device__ __forceinline__ void ext8_k4_imm
(
    uint32_t a, uint32_t b,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
    uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7
)
{
    uint32_t s;
    FSHF_IMM(s, b, a, 20);
    w7 = b & 0xffffu;
    BFE16_IMM(w6, b, 4);
    BFE16_IMM(w5, b, 8);
    BFE16_IMM(w4, b, 12);
    BFE16_IMM(w3, b, 16);
    w2 = s & 0xffffu;
    BFE16_IMM(w1, s, 4);
    BFE16_IMM(w0, s, 8);
}

__device__ __forceinline__ void accum8_fp32
(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    uint32_t w4, uint32_t w5, uint32_t w6, uint32_t w7,
    float a0, float a1, float a2, float a3,
    float& fa0, float& fa1
)
{
    fa0 = fmaf(a0, mul1_w_fp32(w0), fa0);
    fa0 = fmaf(a1, mul1_w_fp32(w1), fa0);
    fa0 = fmaf(a2, mul1_w_fp32(w2), fa0);
    fa0 = fmaf(a3, mul1_w_fp32(w3), fa0);
    fa1 = fmaf(a0, mul1_w_fp32(w4), fa1);
    fa1 = fmaf(a1, mul1_w_fp32(w5), fa1);
    fa1 = fmaf(a2, mul1_w_fp32(w6), fa1);
    fa1 = fmaf(a3, mul1_w_fp32(w7), fa1);
}

template <int bits>
__device__ __forceinline__ void gemv_4tile_accum
(
    const uint32_t* __restrict__ B32,
    size_t row_stride,
    const float* __restrict__ sh_ah,
    float* __restrict__ sh_red,
    int kb0,
    int nrows,
    int nb128,
    int warp,
    int lane
)
{
    constexpr int TWORDS = 8 * bits;
    const int wn = warp & 1;
    const int wk = warp >> 1;
    const int mid = nrows >> 1;
    const int r_begin = wk ? mid : 0;
    const int r_end   = wk ? nrows : mid;

    const int tile_base = nb128 * 8 + wn * 4;
    const uint32_t* bp = B32 + (size_t) (kb0 + r_begin) * row_stride + (size_t) tile_base * TWORDS;
    const int prev_lane = (lane & 24) | ((lane + 7) & 7);

    float fa0 = 0.0f, fa1 = 0.0f;

    if constexpr (bits == 1)
    {
        const uint32_t* bp1 = bp + lane;
        uint32_t r0 = r_begin < r_end ? __ldcs(bp1) : 0u;
        uint32_t r1 = (r_begin + 1) < r_end ? __ldcs(bp1 + row_stride) : 0u;
        for (int r = r_begin; r < r_end; ++r)
        {
            uint32_t r2 = (r + 2) < r_end ? __ldcs(bp1 + (size_t) (r - r_begin + 2) * row_stride) : 0u;
            uint32_t prev = __shfl_sync(0xffffffffu, r0, prev_lane);
            const float4* af4 = (const float4*) (sh_ah + (r << 4));
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
            {
                float4 p0 = af4[0], p2 = af4[2];
                ext8_k1_imm<24>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p0.x, p0.y, p2.x, p2.y, fa0, fa1);
                ext8_k1_imm<16>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p0.z, p0.w, p2.z, p2.w, fa0, fa1);
            }
            {
                float4 p1 = af4[1], p3 = af4[3];
                ext8_k1_imm<8>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p1.x, p1.y, p3.x, p3.y, fa0, fa1);
                ext8_k1_imm<0>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p1.z, p1.w, p3.z, p3.w, fa0, fa1);
            }
            r0 = r1; r1 = r2;
        }
    }
    else if constexpr (bits == 2)
    {
        const uint2* bp2 = (const uint2*) bp + lane;
        const size_t stride2 = row_stride >> 1;
        uint2 r0 = r_begin < r_end ? __ldcs(bp2) : make_uint2(0u, 0u);
        uint2 r1 = (r_begin + 1) < r_end ? __ldcs(bp2 + stride2) : make_uint2(0u, 0u);
        for (int r = r_begin; r < r_end; ++r)
        {
            uint2 r2 = (r + 2) < r_end ? __ldcs(bp2 + (size_t) (r - r_begin + 2) * stride2) : make_uint2(0u, 0u);
            uint32_t prev = __shfl_sync(0xffffffffu, r0.y, prev_lane);
            const float4* af4 = (const float4*) (sh_ah + (r << 4));
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
            {
                float4 p0 = af4[0], p2 = af4[2];
                ext8_k2_imm<1>(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p0.x, p0.y, p2.x, p2.y, fa0, fa1);
                ext8_k2_imm<0>(r0.x, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p0.z, p0.w, p2.z, p2.w, fa0, fa1);
            }
            {
                float4 p1 = af4[1], p3 = af4[3];
                ext8_k2_imm<1>(r0.x, r0.y, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p1.x, p1.y, p3.x, p3.y, fa0, fa1);
                ext8_k2_imm<0>(r0.y, r0.y, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p1.z, p1.w, p3.z, p3.w, fa0, fa1);
            }
            r0 = r1; r1 = r2;
        }
    }
    else if constexpr (bits == 3)
    {
        auto ld3 = [&] (int i, uint32_t& a, uint32_t& b, uint32_t& c)
        {
            const uint32_t* p = bp + (size_t) i * row_stride + 3 * lane;
            a = __ldcs(p);
            b = __ldcs(p + 1);
            c = __ldcs(p + 2);
        };
        uint32_t a0 = 0, b0 = 0, c0 = 0, a1 = 0, b1 = 0, c1 = 0;
        if (r_begin < r_end) ld3(0, a0, b0, c0);
        if (r_begin + 1 < r_end) ld3(1, a1, b1, c1);
        for (int r = r_begin; r < r_end; ++r)
        {
            uint32_t a2 = 0, b2 = 0, c2 = 0;
            if (r + 2 < r_end) ld3(r - r_begin + 2, a2, b2, c2);
            uint32_t prev = __shfl_sync(0xffffffffu, c0, prev_lane);
            const float4* af4 = (const float4*) (sh_ah + (r << 4));
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
            {
                float4 p0 = af4[0], p2 = af4[2];
                ext8_k3_imm<8>(prev, a0, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p0.x, p0.y, p2.x, p2.y, fa0, fa1);
                ext8_k3_imm<16>(a0, b0, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p0.z, p0.w, p2.z, p2.w, fa0, fa1);
            }
            {
                float4 p1 = af4[1], p3 = af4[3];
                ext8_k3_imm<24>(b0, c0, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p1.x, p1.y, p3.x, p3.y, fa0, fa1);
                ext8_k3_imm<0>(b0, c0, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p1.z, p1.w, p3.z, p3.w, fa0, fa1);
            }
            a0 = a1; b0 = b1; c0 = c1; a1 = a2; b1 = b2; c1 = c2;
        }
    }
    else  // bits == 4
    {
        const uint4* bp4 = (const uint4*) bp + lane;
        const size_t stride4 = row_stride >> 2;
        uint4 r0 = r_begin < r_end ? __ldcs(bp4) : make_uint4(0u, 0u, 0u, 0u);
        uint4 r1 = (r_begin + 1) < r_end ? __ldcs(bp4 + stride4) : make_uint4(0u, 0u, 0u, 0u);
        for (int r = r_begin; r < r_end; ++r)
        {
            uint4 r2 = (r + 2) < r_end ? __ldcs(bp4 + (size_t) (r - r_begin + 2) * stride4) : make_uint4(0u, 0u, 0u, 0u);
            uint32_t prev = __shfl_sync(0xffffffffu, r0.w, prev_lane);
            const float4* af4 = (const float4*) (sh_ah + (r << 4));
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
            {
                float4 p0 = af4[0], p2 = af4[2];
                ext8_k4_imm(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p0.x, p0.y, p2.x, p2.y, fa0, fa1);
                ext8_k4_imm(r0.x, r0.y, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p0.z, p0.w, p2.z, p2.w, fa0, fa1);
            }
            {
                float4 p1 = af4[1], p3 = af4[3];
                ext8_k4_imm(r0.y, r0.z, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p1.x, p1.y, p3.x, p3.y, fa0, fa1);
                ext8_k4_imm(r0.z, r0.w, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p1.z, p1.w, p3.z, p3.w, fa0, fa1);
            }
            r0 = r1; r1 = r2;
        }
    }

    const int col0 = wn * 64 + (lane >> 3) * 16 + (lane & 7);
    sh_red[wk * 128 + col0]     = fa0;
    sh_red[wk * 128 + col0 + 8] = fa1;
}

// Block-local input rotation of nchunks 128-element chunks starting at chunk kc0 into sh_ah,
// returning the block-wide sum of rotated activations via sh_wsum[0..3].
// When H_valid > 0, elements >= H_valid are zero-padded.
__device__ __forceinline__ float stage_input_had
(
    const half* __restrict__ A,
    const half* __restrict__ suh,
    float* __restrict__ sh_ah,
    float* __restrict__ sh_wsum,
    int kc0,
    int nchunks,
    int H_valid,
    int warp,
    int lane
)
{
    float local_sum = 0.0f;
    for (int ch = warp; ch < nchunks; ch += 4)
    {
        const int base = (kc0 + ch) * 128 + (lane << 2);
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (H_valid == 0 || base + 3 < H_valid)
        {
            const uint2 av = *(const uint2*) (A + base);
            const half2 a0 = *reinterpret_cast<const half2*>(&av.x);
            const half2 a1 = *reinterpret_cast<const half2*>(&av.y);
            v0 = __low2float(a0); v1 = __high2float(a0);
            v2 = __low2float(a1); v3 = __high2float(a1);
        }
        else
        {
            if (base + 0 < H_valid) v0 = __half2float(A[base + 0]);
            if (base + 1 < H_valid) v1 = __half2float(A[base + 1]);
            if (base + 2 < H_valid) v2 = __half2float(A[base + 2]);
        }
        const uint2 sv = *(const uint2*) (suh + base);
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
        v0 *= __low2float(s0); v1 *= __high2float(s0);
        v2 *= __low2float(s1); v3 *= __high2float(s1);
        had128_reg(v0, v1, v2, v3, lane);
        local_sum += v0 + v1 + v2 + v3;
        *(float4*) (sh_ah + (ch << 7) + (lane << 2)) = make_float4(v0, v1, v2, v3);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, o);
    if (lane == 0) sh_wsum[warp] = local_sum;
    __syncthreads();
    float total_sum = sh_wsum[0] + sh_wsum[1] + sh_wsum[2] + sh_wsum[3];
    __syncthreads();
    return total_sum;
}

template <bool c_fp32>
__device__ __forceinline__ void store_had128_out
(
    const float* __restrict__ sh_vals,
    const half* __restrict__ svh,
    void* __restrict__ C,
    int base,
    int lane
)
{
    float4 v = *(const float4*) (sh_vals + lane * 4);
    had128_reg(v.x, v.y, v.z, v.w, lane);
    const uint2 sv = *(const uint2*) (svh + base);
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    v.x *= __low2float(s0); v.y *= __high2float(s0);
    v.z *= __low2float(s1); v.w *= __high2float(s1);
    if constexpr (c_fp32)
    {
        *(float4*) (((float*) C) + base) = v;
    }
    else
    {
        half2 h0 = __floats2half2_rn(v.x, v.y);
        half2 h1 = __floats2half2_rn(v.z, v.w);
        uint2 u;
        u.x = *reinterpret_cast<uint32_t*>(&h0);
        u.y = *reinterpret_cast<uint32_t*>(&h1);
        *(uint2*) (((half*) C) + base) = u;
    }
}


template <bool out_f32>
__device__ __forceinline__ void run(const half* A, const uint16_t* B, void* C,
                                     const half* suh, const half* svh, int size_k, int size_n) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nb128 = blockIdx.x;
    const int kchunks = size_k >> 7;
    extern __shared__ uint32_t smem[];
    float* sh_ah = (float*) smem;
    float* sh_extra = (float*) (smem + kchunks * 128);
    const float sum_a = stage_input_had(A, suh, sh_ah, sh_extra, 0, kchunks, 0, warp, lane);
    const size_t row_stride = (size_t) (size_n >> 4) * 32;
    gemv_4tile_accum<4>((const uint32_t*) B, row_stride, sh_ah, sh_extra, 0, kchunks << 3, nb128, warp, lane);
    __syncthreads();
    const float val = fmaf(K_INV, sh_extra[tid] + sh_extra[128 + tid], K_RESID * sum_a);
    sh_ah[tid] = val;
    __syncthreads();
    if (warp == 0) store_had128_out<out_f32>(sh_ah, svh, C, nb128 * 128 + lane * 4, lane);
}
// Adapted from the ksplit>1 branch of upstream exl3_gemv_fp32_kernel.
// The caller initializes the 8192 counters to zero before every launch.
template <bool out_f32>
__device__ __forceinline__ void run_split(const half* A, const uint16_t* B, void* C,
                                          const half* suh, const half* svh, int* ws,
                                          int size_k, int size_n, int ksplit) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nb128_total = size_n >> 7;
    const int slice = blockIdx.x / nb128_total;
    const int nb128 = blockIdx.x % nb128_total;
    const int kchunks = size_k >> 7;
    const int kc0 = (kchunks * slice) / ksplit;
    const int kc1 = (kchunks * (slice + 1)) / ksplit;
    const int nchunks = kc1 - kc0;
    if (nchunks <= 0) return;
    const int max_kc = (kchunks + ksplit - 1) / ksplit;
    extern __shared__ uint32_t smem[];
    float* sh_ah = (float*) smem;
    float* sh_extra = (float*) (smem + max_kc * 128);
    const float sum_a = stage_input_had(A, suh, sh_ah, sh_extra, kc0, nchunks, 0, warp, lane);
    const size_t row_stride = (size_t) (size_n >> 4) * 32;
    gemv_4tile_accum<4>((const uint32_t*) B, row_stride, sh_ah, sh_extra, kc0 << 3, nchunks << 3, nb128, warp, lane);
    __syncthreads();
    const float val = fmaf(K_INV, sh_extra[tid] + sh_extra[128 + tid], K_RESID * sum_a);
    int* counters = ws;
    float* partials = (float*) (ws + 8192);
    partials[(size_t) slice * size_n + nb128 * 128 + tid] = val;
    __threadfence();
    __syncthreads();
    if (tid == 0) ((int*) sh_ah)[0] = (atomicAdd(&counters[nb128], 1) == ksplit - 1) ? 1 : 0;
    __syncthreads();
    const int is_last = ((int*) sh_ah)[0];
    __syncthreads();
    if (is_last) {
        float value = 0.0f;
        const int col = nb128 * 128 + tid;
        for (int sl = 0; sl < ksplit; ++sl)
            value += __ldcg(partials + (size_t) sl * size_n + col);
        sh_ah[tid] = value;
        __syncthreads();
        if (warp == 0) {
            store_had128_out<out_f32>(sh_ah, svh, C, nb128 * 128 + lane * 4, lane);
            if (lane == 0) counters[nb128] = 0;
        }
    }
}
} // namespace upstream_fp32
extern "C" __global__ void exllama_upstream_fp32_gemv4_f16(const half* a, const uint16_t* b, void* c, const half* suh, const half* svh, int k, int n) { upstream_fp32::run<false>(a,b,c,suh,svh,k,n); }
extern "C" __global__ void exllama_upstream_fp32_gemv4_f32(const half* a, const uint16_t* b, void* c, const half* suh, const half* svh, int k, int n) { upstream_fp32::run<true>(a,b,c,suh,svh,k,n); }
extern "C" __global__ void exllama_upstream_fp32_gemv4_split_f16(const half* a, const uint16_t* b, void* c, const half* suh, const half* svh, int* ws, int k, int n, int split) { upstream_fp32::run_split<false>(a,b,c,suh,svh,ws,k,n,split); }
extern "C" __global__ void exllama_upstream_fp32_gemv4_split_f32(const half* a, const uint16_t* b, void* c, const half* suh, const half* svh, int* ws, int k, int n, int split) { upstream_fp32::run_split<true>(a,b,c,suh,svh,ws,k,n,split); }
