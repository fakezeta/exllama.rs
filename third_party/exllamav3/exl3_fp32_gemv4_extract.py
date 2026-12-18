#!/usr/bin/env python3
"""Reproduce the standalone 4-bpw device-source extraction; development only.

Usage: python exl3_fp32_gemv4_extract.py UPSTREAM_CU OUTPUT_CU
"""
import hashlib
from pathlib import Path
import sys

if len(sys.argv) != 3:
    raise SystemExit('usage: exl3_fp32_gemv4_extract.py UPSTREAM_CU OUTPUT_CU')
source = Path(sys.argv[1]).read_bytes()
expected = '69af015e7e6fb0e30d1659ac5f9464096e57c4238ae62781d932a661d1d55797'
if hashlib.sha256(source).hexdigest() != expected:
    raise SystemExit('unexpected upstream source hash')
s = source.decode('utf-8')
def take(start, end):
    return s[s.index(start):s.index(end)]
head = '''// Extracted from MIT-licensed ExLlamaV3 exl3_gemv_fp32.cu
// revision 01194eba7a506a160ec9e05c8e172f2361a0b519, SHA-256
// 69af015e7e6fb0e30d1659ac5f9464096e57c4238ae62781d932a661d1d55797.
// Local adapter: K=4/mul1, M=1; ksplit=1 or explicit split workspace.
// Launch 128 threads; shared bytes = ceil(K/128/ksplit)*512 + 1024.
#include <cuda_fp16.h>
#include <stdint.h>
#include <stddef.h>
#include "exllamav3_ext/ptx.cuh"

namespace upstream_fp32 {
'''
constants = take('constexpr float R_SCALE', '// ---------------------------------------------------------------------------------------------------------\n// K in {5')
helpers = take('template <int SHIFT>\n__device__ __forceinline__ void ext8_k1_imm',
               'template <int M>\n__device__ __forceinline__ void stage_input_had_m')
store = take('template <bool c_fp32>\n__device__ __forceinline__ void store_had128_out',
             '// Fused output Hadamard')
wrapper = '''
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
'''
Path(sys.argv[2]).write_text(head + constants + helpers + store + wrapper, encoding='utf-8', newline='\n')
