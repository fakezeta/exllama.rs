// Derived from ExLlamaV3 exllamav3/exllamav3_ext/gdn.cu at 896a4f1.
// Copyright ExLlamaV3 contributors; see LICENSE in this directory.
// Upstream scan body and storage helpers; standalone C ABI below.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
using bfloat16 = __nv_bfloat16;
#define SUBK 4

// Recurrent-state storage element: fp32, or fp16 for a half-size pool. The scan computes in fp32
// (each thread's slice lives in registers for the whole pass) and converts on the one load and the
// one store per pass, so fp16 storage rounds once per pass, not once per token
template <typename TS> __device__ __forceinline__ float state_ld(const TS* p) { return *p; }
template <> __device__ __forceinline__ float state_ld<__half>(const __half* p) { return __half2float(*p); }
template <typename TS> __device__ __forceinline__ void state_st(TS* p, float v) { *p = v; }
template <> __device__ __forceinline__ void state_st<__half>(__half* p, float v) { *p = __float2half_rn(v); }

// Per-block operands of one scan: the batch row's inputs, the state rows and the output
struct ScanOperands
{
    const bfloat16* qkv;
    const float* g;
    const bfloat16* beta;
    void* read_state;       // state read by the first token (TS elements, see state_ld)
    void* final_state;      // state written by every token and read by all but the first
    bfloat16* out;          // nullptr: discard the attention output (replay)
    const float* D;
    int steps;
    int tstride;            // staged token rows between consecutive tokens (replay); 1 otherwise
};

template <int V_SPLIT, bool CHANNELWISE, typename TS>
__device__ __forceinline__ void scan_body_128
(
    ScanOperands op,
    const int num_k_heads,
    const int num_v_heads,
    const float scale
)
{
    constexpr int HEAD_DIM = 128;
    constexpr int V_CHUNK_DIM = HEAD_DIM / V_SPLIT;
    constexpr int BTS = HEAD_DIM / SUBK;
    constexpr size_t HEAD_STATE_SIZE = HEAD_DIM * HEAD_DIM;

    int group = num_v_heads / num_k_heads;
    const bfloat16* mixed_qkv = op.qkv;
    const float* g = op.g;
    const bfloat16* beta = op.beta;
    bfloat16* core_attn_out = op.out;

    int t = threadIdx.x;
    int bt = threadIdx.y;
    int lane = t % 32;
    int warp = t / 32;
    int head = blockIdx.y;
    int k_head = head / group;
    int v_chunk = blockIdx.z;
    int v_start = v_chunk * V_CHUNK_DIM;

    __shared__ float sh_red[2][HEAD_DIM / 32];
    __shared__ float sh_k[HEAD_DIM];
    __shared__ float sh_q[HEAD_DIM];
    // Per-k-slice partials, reduced in a fixed order by the consumer (see the generic kernel)
    __shared__ float sh_dot1[SUBK][V_CHUNK_DIM];
    __shared__ float sh_dot2[SUBK][V_CHUNK_DIM];
    __shared__ float sh_g[CHANNELWISE ? HEAD_DIM : 1];

    // Each thread owns one v column over BTS k rows of its head's state and nothing else reads them
    // during the scan, so the slice stays in registers across tokens: read once from read_state,
    // written once to final_state
    float st[BTS];
    const size_t st_offset = head * HEAD_STATE_SIZE + v_start + t + bt * BTS * HEAD_DIM;
    if (t < V_CHUNK_DIM)
    {
        const TS* rs = (const TS*) op.read_state + st_offset;
        #pragma unroll
        for (int e = 0; e < BTS; ++e) st[e] = state_ld(rs + e * HEAD_DIM);
    }

    for (int s = 0; s < op.steps; ++s)
    {
        const bfloat16* gl_q = mixed_qkv + k_head * HEAD_DIM;
        const bfloat16* gl_k = mixed_qkv + (num_k_heads + k_head) * HEAD_DIM;
        const bfloat16* gl_v = mixed_qkv + (2 * num_k_heads * HEAD_DIM) + head * HEAD_DIM + v_start;

        if constexpr (V_SPLIT == 4)
        {
            // Block is (32, 4) = 128 threads = 4 warps (warp id = bt, lane = t).
            // All 4 warps cooperate to load & L2-normalize the 128 Q/K elements with identical
            // reduction order to the 512-thread path, eliminating 384 idle threads & 75% reg waste.
            const int qk_idx = bt * V_CHUNK_DIM + t;
            float q = __bfloat162float(gl_q[qk_idx]);
            float k = __bfloat162float(gl_k[qk_idx]);

            float sumq = q * q;
            float sumk = k * k;
            #pragma unroll
            for (int offset = 16; offset > 0; offset /= 2)
            {
                sumq += __shfl_xor_sync(0xffffffff, sumq, offset);
                sumk += __shfl_xor_sync(0xffffffff, sumk, offset);
            }
            if (t == 0)
            {
                sh_red[0][bt] = sumq;
                sh_red[1][bt] = sumk;
            }
            __syncthreads();

            sumq = t < HEAD_DIM / 32 ? sh_red[0][t] : 0.0f;
            sumk = t < HEAD_DIM / 32 ? sh_red[1][t] : 0.0f;
            #pragma unroll
            for (int offset = 16; offset > 0; offset /= 2)
            {
                sumq += __shfl_xor_sync(0xffffffff, sumq, offset);
                sumk += __shfl_xor_sync(0xffffffff, sumk, offset);
            }

            q = q * rsqrtf(sumq + 1e-6f);
            k = k * rsqrtf(sumk + 1e-6f);
            sh_k[qk_idx] = k;
            sh_q[qk_idx] = q;
            if constexpr (CHANNELWISE)
                sh_g[qk_idx] = __expf(g[head * HEAD_DIM + qk_idx]);
        }
        else
        {
            float q = __bfloat162float(gl_q[t]);
            float k = __bfloat162float(gl_k[t]);

            float sumq = q * q;
            float sumk = k * k;
            #pragma unroll
            for(int offset = 16; offset > 0; offset /= 2)
            {
                sumq += __shfl_xor_sync(0xffffffff, sumq, offset);
                sumk += __shfl_xor_sync(0xffffffff, sumk, offset);
            }
            if (lane == 0)
            {
                sh_red[0][warp] = sumq;
                sh_red[1][warp] = sumk;
            }
            __syncthreads();

            sumq = lane < HEAD_DIM / 32 ? sh_red[0][lane] : 0.0f;
            sumk = lane < HEAD_DIM / 32 ? sh_red[1][lane] : 0.0f;
            #pragma unroll
            for(int offset = 16; offset > 0; offset /= 2)
            {
                sumq += __shfl_xor_sync(0xffffffff, sumq, offset);
                sumk += __shfl_xor_sync(0xffffffff, sumk, offset);
            }

            q = q * rsqrtf(sumq + 1e-6f);
            k = k * rsqrtf(sumk + 1e-6f);
            sh_k[t] = k;
            sh_q[t] = q;
            if constexpr (CHANNELWISE)
                sh_g[t] = __expf(g[head * HEAD_DIM + t]);
        }

        __syncthreads();

        if (t < V_CHUNK_DIM)
        {
            float sum = 0.0f;
            float* sh_k_rd = sh_k + bt * BTS;
            float* sh_g_rd = sh_g + bt * BTS;

            #pragma unroll
            for (int e = 0; e < BTS; ++e)
            {
                if constexpr (CHANNELWISE)
                    // Decay folded per k-channel: kv_mem reads the decayed state
                    sum = sum + sh_k_rd[e] * sh_g_rd[e] * st[e];
                else
                    sum = sum + sh_k_rd[e] * st[e];
            }
            sh_dot1[bt][t] = sum;
        }
        __syncthreads();

        if (t < V_CHUNK_DIM)
        {
            float g_h = CHANNELWISE ? 1.0f : __expf(g[head]);
            float beta_h = __bfloat162float(beta[head]);
            // CHANNELWISE: sh_dot1 already read the decayed state, no head-wide factor
            float dot1 = 0.0f;
            #pragma unroll
            for (int s = 0; s < SUBK; ++s) dot1 += sh_dot1[s][t];
            float v = __bfloat162float(gl_v[t]) - dot1 * g_h;
            float v_out = 0.0f;
            float* sh_k_rd = sh_k + bt * BTS;
            float* sh_g_rd = sh_g + bt * BTS;
            float* sh_q_rd = sh_q + bt * BTS;

            #pragma unroll
            for (int e = 0; e < BTS; ++e)
            {
                float state = st[e];
                state = state * (CHANNELWISE ? sh_g_rd[e] : g_h) + sh_k_rd[e] * v * beta_h;
                st[e] = state;
                v_out = v_out + sh_q_rd[e] * state;
            }
            sh_dot2[bt][t] = v_out;
        }
        __syncthreads();

        if (t < V_CHUNK_DIM && bt == 0 && core_attn_out)
        {
            bfloat16* out = core_attn_out + head * HEAD_DIM + v_start;
            float v_out = 0.0f;
            #pragma unroll
            for (int s = 0; s < SUBK; ++s) v_out += sh_dot2[s][t];
            out[t] = __float2bfloat16_rz(v_out * scale);
        }

        mixed_qkv +=        (size_t) op.tstride * (2 * HEAD_DIM * num_k_heads + HEAD_DIM * num_v_heads);
        g +=                (size_t) op.tstride * num_v_heads * (CHANNELWISE ? HEAD_DIM : 1);
        beta +=             (size_t) op.tstride * num_v_heads;
        if (core_attn_out) core_attn_out += num_v_heads * HEAD_DIM;
    }

    if (t < V_CHUNK_DIM && op.steps > 0)
    {
        TS* rs = (TS*) op.final_state + st_offset;
        #pragma unroll
        for (int e = 0; e < BTS; ++e) state_st(rs + e * HEAD_DIM, st[e]);
    }
}

extern "C" __global__ __launch_bounds__(128) void exllama_gdn_half_128(
    const bfloat16* qkv, const float* g, const bfloat16* beta,
    const __half* state, __half* next, bfloat16* out,
    int num_k_heads, int num_v_heads, int steps)
{
    ScanOperands op{qkv, g, beta, const_cast<__half*>(state), next, out, nullptr, steps, 1};
    scan_body_128<4, false, __half>(op, num_k_heads, num_v_heads, 0.08838834764831845f);
}

// Fused accepted-prefix replay: S' = decay*S + key (x) delta per update,
// keeping each thread's state slice in FP32 registers across updates and
// rounding once on write-back, as in upstream's replay scan.
extern "C" __global__ __launch_bounds__(128) void exllama_gdn_half_replay(
    const float* decays, const float* keys, const float* deltas,
    __half* state, int num_k_heads, int num_v_heads, int steps)
{
    constexpr int HEAD_DIM = 128;
    constexpr int V_SPLIT = 4;
    constexpr int V_CHUNK_DIM = HEAD_DIM / V_SPLIT;
    constexpr int BTS = HEAD_DIM / SUBK;
    const int t = threadIdx.x;
    const int bt = threadIdx.y;
    const int head = blockIdx.y;
    const int v_start = blockIdx.z * V_CHUNK_DIM;
    if (t >= V_CHUNK_DIM) return;
    const int v = v_start + t;
    float st[BTS];
    const size_t base = (size_t) head * HEAD_DIM * HEAD_DIM + v;
    #pragma unroll
    for (int e = 0; e < BTS; ++e) {
        st[e] = __half2float(state[base + (size_t)(bt * BTS + e) * HEAD_DIM]);
    }
    for (int u = 0; u < steps; ++u) {
        const float decay = decays[(size_t) u * num_v_heads + head];
        const size_t kbase = (size_t) u * num_v_heads * HEAD_DIM + (size_t) head * HEAD_DIM;
        const float delta = deltas[(size_t) u * num_v_heads * HEAD_DIM + (size_t) head * HEAD_DIM + v];
        #pragma unroll
        for (int e = 0; e < BTS; ++e) {
            const int k = bt * BTS + e;
            st[e] = st[e] * decay + keys[kbase + k] * delta;
        }
    }
    #pragma unroll
    for (int e = 0; e < BTS; ++e) {
        state[base + (size_t)(bt * BTS + e) * HEAD_DIM] = __float2half_rn(st[e]);
    }
}

// Slot-indexed scan across independent requests. The server supplies a
// pointer table because decoder leases do not share a recurrent-state arena.
extern "C" __global__ __launch_bounds__(128) void exllama_gdn_half_batch(
    const bfloat16* qkv, const float* g, const bfloat16* beta,
    const __half* pool, const int* slots, bfloat16* out,
    int num_k_heads, int num_v_heads)
{
    const size_t row = blockIdx.x;
    const int slot = slots[row];
    ScanOperands op{
        qkv + row * (2 * num_k_heads + num_v_heads) * 128,
        g + row * num_v_heads,
        beta + row * num_v_heads,
        const_cast<__half*>(pool + (size_t) slot * num_v_heads * 128 * 128),
        const_cast<__half*>(pool + (size_t) slot * num_v_heads * 128 * 128),
        out + row * num_v_heads * 128, nullptr, 1, 1
    };
    scan_body_128<4, false, __half>(op, num_k_heads, num_v_heads, 0.08838834764831845f);
}

// Single-token, bias-free adaptation of upstream conv1d_update_kernel.
// This server keeps a row-major circular history of K-1 rows, not
// upstream's channel-major shifted window with an extra row.
__device__ __forceinline__ void conv_single(
    const bfloat16* ring, const bfloat16* x, const bfloat16* weight,
    bfloat16* next, bfloat16* out, int dim, int hist, int pos)
{
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    float acc = 0.0f;
    for (int j = 0; j < hist; ++j) {
        const int row = (pos + j) % hist;
        const size_t idx = (size_t) row * dim + d;
        const bfloat16 old = ring[idx];
        acc = fmaf(__bfloat162float(weight[(size_t) d * (hist + 1) + j]),
                   __bfloat162float(old), acc);
        if (j == 0) next[idx] = x[d];
        else if (ring != next) next[idx] = old;
    }
    acc = fmaf(__bfloat162float(weight[(size_t) d * (hist + 1) + hist]),
               __bfloat162float(x[d]), acc);
    acc *= 1.0f / (1.0f + __expf(-acc));
    out[d] = __float2bfloat16_rn(acc);
}

extern "C" __global__ void exllama_gdn_bf16_conv(
    const bfloat16* ring, const bfloat16* x, const bfloat16* weight,
    bfloat16* next, bfloat16* out, int dim, int hist, int pos)
{
    conv_single(ring, x, weight, next, out, dim, hist, pos);
}

extern "C" __global__ void exllama_gdn_bf16_conv_graph(
    bfloat16* ring, const bfloat16* x, const bfloat16* weight,
    const unsigned int* position, bfloat16* out, int dim, int hist)
{
    conv_single(ring, x, weight, ring, out, dim, hist, *position % hist);
}

extern "C" __global__ __launch_bounds__(128) void exllama_gdn_half_graph(
    const bfloat16* qkv, const float* g, const bfloat16* beta,
    __half* state, bfloat16* out, int num_k_heads, int num_v_heads)
{
    // Each thread owns and writes back its own state elements only.
    ScanOperands op{qkv, g, beta, state, state, out, nullptr, 1, 1};
    scan_body_128<4, false, __half>(op, num_k_heads, num_v_heads, 0.08838834764831845f);
}
