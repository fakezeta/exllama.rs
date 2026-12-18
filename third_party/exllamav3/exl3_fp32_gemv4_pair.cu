// Experimental adapter of exl3_mgemm_fp32_kernel<bits=4,c_fp32,FUSE_CONV=false>
// from MIT-licensed ExLlamaV3 revision 01194eba7a506a160ec9e05c8e172f2361a0b519,
// exl3_gemv_fp32.cu SHA256 69af015e7e6fb0e30d1659ac5f9464096e57c4238ae62781d932a661d1d55797.
// This narrows the upstream pointer-list interface to exactly two same-shaped
// matrices and one shared input. No gate activation or residual is fused.
#include "exl3_fp32_gemv4.cu"

namespace upstream_fp32 {
template <bool out_f32>
__device__ __forceinline__ void run_pair(
    const half* a, const uint16_t* b0, const uint16_t* b1,
    void* c0, void* c1, const half* su0, const half* su1,
    const half* sv0, const half* sv1, int* ws, int size_k, int size_n, int ksplit)
{
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int chunks_per_matrix = size_n >> 7;
    const int total_chunks = 2 * chunks_per_matrix;
    const int slice = blockIdx.x / total_chunks;
    const int g_chunk = blockIdx.x % total_chunks;
    const int matrix = g_chunk / chunks_per_matrix;
    const int chunk = g_chunk % chunks_per_matrix;
    const uint16_t* b = matrix ? b1 : b0;
    const half* su = matrix ? su1 : su0;
    const half* sv = matrix ? sv1 : sv0;
    void* c = matrix ? c1 : c0;
    const int kchunks = size_k >> 7;
    const int kc0 = (kchunks * slice) / ksplit;
    const int kc1 = (kchunks * (slice + 1)) / ksplit;
    const int count = kc1 - kc0;
    if (count <= 0) return;
    const int max_kc = (kchunks + ksplit - 1) / ksplit;
    extern __shared__ uint32_t smem[];
    float* sh_ah = (float*) smem;
    float* sh_extra = (float*) (smem + max_kc * 128);
    const float sum_a = stage_input_had(a, su, sh_ah, sh_extra, kc0, count, 0, warp, lane);
    const size_t row_stride = (size_t) (size_n >> 4) * 32;
    gemv_4tile_accum<4>((const uint32_t*) b, row_stride, sh_ah, sh_extra, kc0 << 3, count << 3, chunk, warp, lane);
    __syncthreads();
    const float value = fmaf(K_INV, sh_extra[tid] + sh_extra[128 + tid], K_RESID * sum_a);
    if (ksplit == 1) {
        sh_ah[tid] = value;
        __syncthreads();
        if (warp == 0) store_had128_out<out_f32>(sh_ah, sv, c, chunk * 128 + lane * 4, lane);
        return;
    }
    int* counters = ws;
    float* partials = (float*) (ws + 8192);
    const size_t total_n = (size_t) 2 * size_n;
    const int col = g_chunk * 128 + tid;
    partials[(size_t) slice * total_n + col] = value;
    __threadfence();
    __syncthreads();
    if (tid == 0) ((int*) sh_ah)[0] = (atomicAdd(&counters[g_chunk], 1) == ksplit - 1);
    __syncthreads();
    const int is_last = ((int*) sh_ah)[0];
    __syncthreads();
    if (is_last) {
        float value_sum = 0.0f;
        for (int sl = 0; sl < ksplit; ++sl)
            value_sum += __ldcg(partials + (size_t) sl * total_n + col);
        sh_ah[tid] = value_sum;
        __syncthreads();
        if (warp == 0) store_had128_out<out_f32>(sh_ah, sv, c, chunk * 128 + lane * 4, lane);
        if (tid == 0) counters[g_chunk] = 0;
    }
}
}
extern "C" __global__ void exllama_upstream_fp32_gemv4_pair_f16(const half* a, const uint16_t* b0, const uint16_t* b1, void* c0, void* c1, const half* su0, const half* su1, const half* sv0, const half* sv1, int* ws, int k, int n, int split) { upstream_fp32::run_pair<false>(a,b0,b1,c0,c1,su0,su1,sv0,sv1,ws,k,n,split); }
extern "C" __global__ void exllama_upstream_fp32_gemv4_pair_f32(const half* a, const uint16_t* b0, const uint16_t* b1, void* c0, void* c1, const half* su0, const half* su1, const half* sv0, const half* sv1, int* ws, int k, int n, int split) { upstream_fp32::run_pair<true>(a,b0,b1,c0,c1,su0,su1,sv0,sv1,ws,k,n,split); }
