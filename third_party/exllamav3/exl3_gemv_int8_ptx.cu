// PTX-generation wrapper for the upstream ExLlamaV3 fused INT8-activation
// GEMV (mul1 codebook only). Device code is unmodified from
//   exllamav3/exllamav3_ext/quant/exl3_gemv_int8_kernel.cuh
// at commit 8c593e4e5c88da76a4aaf8f1b1838bb7c1fce4e0. Taking the address of
// each instance forces nvcc to emit it; the mangled PTX entry names are read
// from the generated PTX into the Rust launch table.
//
// Template args: bits, c_fp32, residual, HALF (HALF => bits + 0.5 bpw).
// The kernel quantizes activations to int8 on the fly and uses dp4a against
// the procedural mul1 codebook -- no requantized weights are stored.
//
// The per-slice-scale ("sq") instances are a regular (non-cooperative)
// launch, so unlike the coop instances they can run on vocab-sized linears
// (lm_head, n = 248320) where cooperative residency is impossible. M = 1,
// fp32 output and residual mode match the coop instance's accuracy setting.

#include "exllamav3_ext/util.h"
#include "exllamav3_ext/util.cuh"
#include "exllamav3_ext/quant/exl3_gemv_int8_kernel.cuh"

__device__ void* all_int8_gemv_instances()
{
    void* p = nullptr;
    p = (void*) exl3_gemv_int8_coop_kernel<1, true, true, true>;
    p = (void*) exl3_gemv_int8_coop_kernel<2, true, true, true>;
    p = (void*) exl3_gemv_int8_coop_kernel<3, true, true, true>;
    p = (void*) exl3_gemv_int8_coop_kernel<2, true, true, false>;
    p = (void*) exl3_gemv_int8_coop_kernel<3, true, true, false>;
    p = (void*) exl3_gemv_int8_coop_kernel<4, true, true, false>;
    p = (void*) exl3_gemv_int8_coop_kernel<5, true, true, false>;
    p = (void*) exl3_gemv_int8_coop_kernel<6, true, true, false>;
    p = (void*) exl3_gemv_int8_coop_kernel<7, true, true, false>;
    p = (void*) exl3_gemv_int8_coop_kernel<8, true, true, false>;
    return p;
}

__device__ void* all_int8_sq_instances()
{
    void* p = nullptr;
    // Half-integer rates: 1.5 / 2.5 / 3.5 bpw.
    p = (void*) exl3_gemv_int8_sq_kernel<1, 1, true, true, true>;
    p = (void*) exl3_gemv_int8_sq_kernel<2, 1, true, true, true>;
    p = (void*) exl3_gemv_int8_sq_kernel<3, 1, true, true, true>;
    // Integer rates (upstream's sq selector covers K = 1..6).
    p = (void*) exl3_gemv_int8_sq_kernel<1, 1, true, true, false>;
    p = (void*) exl3_gemv_int8_sq_kernel<2, 1, true, true, false>;
    p = (void*) exl3_gemv_int8_sq_kernel<3, 1, true, true, false>;
    p = (void*) exl3_gemv_int8_sq_kernel<4, 1, true, true, false>;
    p = (void*) exl3_gemv_int8_sq_kernel<5, 1, true, true, false>;
    p = (void*) exl3_gemv_int8_sq_kernel<6, 1, true, true, false>;
    return p;
}
