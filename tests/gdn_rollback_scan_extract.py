#!/usr/bin/env python3
"""Generate a test-only checkpoint-emitting copy of the vendored GDN scan.

Usage: python tests/gdn_rollback_scan_extract.py OUTPUT.cu
The generated source includes the vendored implementation and the standalone
synthetic test driver. It is not linked into the server or its normal build.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
source = (ROOT / 'third_party/exllamav3/gdn_half.cu').read_text(encoding='utf-8')
start = source.index('template <int V_SPLIT, bool CHANNELWISE, typename TS>\n__device__ __forceinline__ void scan_body_128')
end = source.index('\nextern "C" __global__ __launch_bounds__(128) void exllama_gdn_half_128', start)
body = source[start:end].replace('scan_body_128', 'test_scan_body_128').replace('ScanOperands op', 'TestOperands op').replace('template <int V_SPLIT, bool CHANNELWISE, typename TS>', 'template <int V_SPLIT, bool CHANNELWISE, typename TS, bool BETA_F32, bool OUTPUT_F32, bool STATE_F32>')

def replace_once(old, new):
    global body
    if body.count(old) != 1:
        raise ValueError(f'expected one matching upstream fragment: {old!r}')
    body = body.replace(old, new)

replace_once('            sh_k[qk_idx] = k;\n            sh_q[qk_idx] = q;', '''            sh_k[qk_idx] = k;
            if (v_chunk == 0)
                op.keys[(size_t)s * num_v_heads * HEAD_DIM + head * HEAD_DIM + qk_idx] = k;
            sh_q[qk_idx] = q;''')
replace_once('''        TS* rs = (TS*) op.final_state + st_offset;
        #pragma unroll
        for (int e = 0; e < BTS; ++e) state_st(rs + e * HEAD_DIM, st[e]);''', '''        if constexpr (STATE_F32) {
            float* rs = op.state_f32 + st_offset;
            #pragma unroll
            for (int e = 0; e < BTS; ++e) rs[e * HEAD_DIM] = st[e];
        } else {
            TS* rs = (TS*) op.final_state + st_offset;
            #pragma unroll
            for (int e = 0; e < BTS; ++e) state_st(rs + e * HEAD_DIM, st[e]);
        }''')
replace_once('            float beta_h = __bfloat162float(beta[head]);', '            float beta_h = BETA_F32 ? op.beta_f32[(size_t)s * num_v_heads + head] : __bfloat162float(beta[head]);')
replace_once('            out[t] = __float2bfloat16_rz(v_out * scale);', '''            if constexpr (OUTPUT_F32)
                op.out_f32[(size_t)s * num_v_heads * HEAD_DIM + head * HEAD_DIM + v_start + t] = v_out * scale;
            else
                out[t] = __float2bfloat16_rz(v_out * scale);''')
replace_once('            float v_out = 0.0f;\n            float* sh_k_rd', '''            float v_out = 0.0f;
            if (bt == 0) {
                if (v_chunk == 0 && t == 0) op.decays[(size_t)s * num_v_heads + head] = g_h;
                op.deltas[(size_t)s * num_v_heads * HEAD_DIM + head * HEAD_DIM + v_start + t] = v * beta_h;
            }
            float* sh_k_rd''')
header = '''// Test-only, generated from third_party/exllamav3/gdn_half.cu.
// Copyright ExLlamaV3 contributors; see third_party/exllamav3/LICENSE.
#include "../third_party/exllamav3/gdn_half.cu"
struct TestOperands : ScanOperands { float* decays; float* keys; float* deltas; const float* beta_f32; float* out_f32; float* state_f32; };
'''
entry = '''
extern "C" __global__ __launch_bounds__(128) void test_gdn_checkpoint_scan(
    const bfloat16* qkv, const float* g, const bfloat16* beta,
    const __half* state, __half* next, bfloat16* out,
    float* decays, float* keys, float* deltas,
    int num_k_heads, int num_v_heads, int steps)
{
    TestOperands op{{qkv, g, beta, const_cast<__half*>(state), next, out, nullptr, steps, 1}, decays, keys, deltas, nullptr, nullptr, nullptr};
    test_scan_body_128<4, false, __half, false, false, false>(op, num_k_heads, num_v_heads, 0.08838834764831845f);
}
#define TEST_VARIANT(NAME, B32, O32) \\
extern "C" __global__ __launch_bounds__(128) void NAME( \\
    const bfloat16* qkv, const float* g, const bfloat16* beta, \\
    const __half* state, __half* next, bfloat16* out, \\
    float* decays, float* keys, float* deltas, int nkh, int nvh, int steps, \\
    const float* beta_f32, float* out_f32) { \\
    TestOperands op{{qkv,g,beta,const_cast<__half*>(state),next,out,nullptr,steps,1},decays,keys,deltas,beta_f32,out_f32,nullptr}; \\
    test_scan_body_128<4,false,__half,B32,O32,false>(op,nkh,nvh,0.08838834764831845f); \\
}
TEST_VARIANT(test_gdn_beta_f32, true, false)
TEST_VARIANT(test_gdn_output_f32, false, true)
TEST_VARIANT(test_gdn_both_f32, true, true)
extern "C" __global__ __launch_bounds__(128) void test_gdn_both_f32_state(
    const bfloat16* qkv,const float* g,const bfloat16* beta,const __half* state,
    __half* next,bfloat16* out,float* decays,float* keys,float* deltas,
    int nkh,int nvh,int steps,const float* beta_f32,float* out_f32,float* state_f32) {
    TestOperands op{{qkv,g,beta,const_cast<__half*>(state),next,out,nullptr,steps,1},decays,keys,deltas,beta_f32,out_f32,state_f32};
    test_scan_body_128<4,false,__half,true,true,true>(op,nkh,nvh,0.08838834764831845f);
}
#include "gdn_rollback_scan_driver.cuh"
'''
if len(sys.argv) != 2:
    raise SystemExit(__doc__)
Path(sys.argv[1]).write_text(header + body + entry, encoding='utf-8')
