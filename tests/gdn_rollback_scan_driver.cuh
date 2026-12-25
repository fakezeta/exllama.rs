// Standalone test driver included by gdn_rollback_scan_extract.py output.
// This diagnostic is not linked into the Rust server.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); std::exit(2); \
} } while (0)

template <typename T> T* device_alloc(size_t count) {
    T* p = nullptr;
    CHECK(cudaMalloc((void**)&p, count * sizeof(T)));
    return p;
}
template <typename T> void upload(T* dst, const std::vector<T>& src) {
    CHECK(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
}
std::vector<float> read_half(const __half* src, size_t count) {
    std::vector<__half> v(count);
    CHECK(cudaMemcpy(v.data(), src, count * sizeof(__half), cudaMemcpyDeviceToHost));
    std::vector<float> result(count);
    for (size_t i = 0; i < count; ++i) result[i] = __half2float(v[i]);
    return result;
}
std::vector<float> read_bfloat(const bfloat16* src, size_t count) {
    std::vector<bfloat16> v(count);
    CHECK(cudaMemcpy(v.data(), src, count * sizeof(bfloat16), cudaMemcpyDeviceToHost));
    std::vector<float> result(count);
    for (size_t i = 0; i < count; ++i) result[i] = __bfloat162float(v[i]);
    return result;
}
float max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) std::abort();
    float result = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            std::fprintf(stderr, "non-finite element at %zu\n", i);
            std::exit(3);
        }
        result = std::max(result, std::abs(a[i] - b[i]));
    }
    return result;
}
void require_close(const char* label, float value, float limit) {
    if (!std::isfinite(value) || value > limit) {
        std::fprintf(stderr, "%s: max=%g exceeds %g\n", label, value, limit);
        std::exit(4);
    }
}

int main() {
    constexpr int nkh = 2, nvh = 4, dim = 128, max_rows = 4;
    constexpr int width = (2 * nkh + nvh) * dim;
    constexpr size_t state_len = nvh * dim * dim;
    constexpr size_t operand_len = max_rows * nvh * dim;
    // Predetermined absolute tolerances. Candidate-vs-current scan is
    // separately tested from candidate replay vs its own prefix oracle.
    constexpr float state_tolerance = 0.001f, output_tolerance = 0.001f;
    std::vector<__half> initial(state_len);
    std::vector<bfloat16> qkv((max_rows + 1) * width), beta((max_rows + 1) * nvh);
    std::vector<float> g((max_rows + 1) * nvh);
    for (size_t i = 0; i < initial.size(); ++i)
        initial[i] = __float2half_rn(((int)(i * 23 % 127) - 63) * 0.0007f);
    for (size_t i = 0; i < qkv.size(); ++i)
        qkv[i] = __float2bfloat16_rn(((int)(i * 17 % 127) - 63) * 0.004f);
    for (size_t i = 0; i < g.size(); ++i) {
        g[i] = -0.02f - (float)i * 0.013f;
        beta[i] = __float2bfloat16_rn(0.17f + (float)i * 0.031f);
    }
    auto d_initial = device_alloc<__half>(state_len);
    auto d_qkv = device_alloc<bfloat16>(qkv.size());
    auto d_g = device_alloc<float>(g.size());
    auto d_beta = device_alloc<bfloat16>(beta.size());
    auto d_final = device_alloc<__half>(state_len);
    auto d_reference = device_alloc<__half>(state_len);
    auto d_replay = device_alloc<__half>(state_len);
    auto d_continuation = device_alloc<__half>(state_len);
    auto d_other_continuation = device_alloc<__half>(state_len);
    auto d_out = device_alloc<bfloat16>(max_rows * nvh * dim);
    auto d_ref_out = device_alloc<bfloat16>(max_rows * nvh * dim);
    auto d_out2 = device_alloc<bfloat16>(nvh * dim);
    auto decays = device_alloc<float>(max_rows * nvh);
    auto keys = device_alloc<float>(operand_len);
    auto deltas = device_alloc<float>(operand_len);
    auto tmp_decays = device_alloc<float>(max_rows * nvh);
    auto tmp_keys = device_alloc<float>(operand_len);
    auto tmp_deltas = device_alloc<float>(operand_len);
    upload(d_initial, initial); upload(d_qkv, qkv); upload(d_g, g); upload(d_beta, beta);
    const dim3 grid(1, nvh, 4), block(32, 4, 1);
    int checks = 0;
    for (int rows = 2; rows <= max_rows; ++rows) {
        test_gdn_checkpoint_scan<<<grid, block>>>(d_qkv,d_g,d_beta,d_initial,d_final,d_out,decays,keys,deltas,nkh,nvh,rows);
        exllama_gdn_half_128<<<grid, block>>>(d_qkv,d_g,d_beta,d_initial,d_reference,d_ref_out,nkh,nvh,rows);
        CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
        float forward_state = max_diff(read_half(d_final,state_len), read_half(d_reference,state_len));
        float forward_output = max_diff(read_bfloat(d_out,rows*nvh*dim), read_bfloat(d_ref_out,rows*nvh*dim));
        require_close("candidate vs existing scan state", forward_state, state_tolerance);
        require_close("candidate vs existing scan output", forward_output, output_tolerance);
        std::printf("FORWARD rows=%d state_max=%.9g output_max=%.9g\n", rows, forward_state, forward_output);
        for (int prefix = 0; prefix <= rows; ++prefix) {
            CHECK(cudaMemcpy(d_replay,d_initial,state_len*sizeof(__half),cudaMemcpyDeviceToDevice));
            if (prefix > 0) {
                exllama_gdn_half_replay<<<grid,block>>>(decays,keys,deltas,d_replay,nkh,nvh,prefix);
                test_gdn_checkpoint_scan<<<grid,block>>>(d_qkv,d_g,d_beta,d_initial,d_reference,d_ref_out,tmp_decays,tmp_keys,tmp_deltas,nkh,nvh,prefix);
            } else {
                CHECK(cudaMemcpy(d_reference,d_initial,state_len*sizeof(__half),cudaMemcpyDeviceToDevice));
            }
            CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
            float rollback = max_diff(read_half(d_replay,state_len),read_half(d_reference,state_len));
            require_close("candidate prefix replay", rollback, state_tolerance);
            // Feed a distinct replacement after every rejected suffix. Both
            // continuations start at the identical logical prefix boundary.
            float cont_state = 0, cont_out = 0;
            if (prefix < rows) {
                test_gdn_checkpoint_scan<<<grid,block>>>(d_qkv+max_rows*width,d_g+max_rows*nvh,d_beta+max_rows*nvh,d_reference,d_continuation,d_ref_out,tmp_decays,tmp_keys,tmp_deltas,nkh,nvh,1);
                test_gdn_checkpoint_scan<<<grid,block>>>(d_qkv+max_rows*width,d_g+max_rows*nvh,d_beta+max_rows*nvh,d_replay,d_other_continuation,d_out2,tmp_decays,tmp_keys,tmp_deltas,nkh,nvh,1);
                CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
                cont_state = max_diff(read_half(d_continuation,state_len),read_half(d_other_continuation,state_len));
                cont_out = max_diff(read_bfloat(d_ref_out,nvh*dim),read_bfloat(d_out2,nvh*dim));
                require_close("replacement state", cont_state, state_tolerance);
                require_close("replacement output", cont_out, output_tolerance);
            }
            std::printf("PREFIX rows=%d keep=%d state_max=%.9g continuation_state_max=%.9g continuation_output_max=%.9g\n", rows,prefix,rollback,cont_state,cont_out);
            ++checks;
        }
    }
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaFree(d_initial)); CHECK(cudaFree(d_qkv)); CHECK(cudaFree(d_g)); CHECK(cudaFree(d_beta));
    CHECK(cudaFree(d_final)); CHECK(cudaFree(d_reference)); CHECK(cudaFree(d_replay));
    CHECK(cudaFree(d_continuation)); CHECK(cudaFree(d_other_continuation)); CHECK(cudaFree(d_out));
    CHECK(cudaFree(d_ref_out)); CHECK(cudaFree(d_out2)); CHECK(cudaFree(decays)); CHECK(cudaFree(keys));
    CHECK(cudaFree(deltas)); CHECK(cudaFree(tmp_decays)); CHECK(cudaFree(tmp_keys)); CHECK(cudaFree(tmp_deltas));
    std::printf("GDN_CHECKPOINT_PROTOTYPE_COMPLETE widths=3 prefixes=%d\n", checks);
    return checks == 12 ? 0 : 5;
}
