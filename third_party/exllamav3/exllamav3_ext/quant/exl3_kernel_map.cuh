// Trimmed from upstream exllamav3/exllamav3_ext/quant/exl3_kernel_map.cuh
// (MIT, Turboderp). The GEMV kernel only needs the shared launch signature;
// the host-side shape table, instance lists and smem accounting are for the
// PyTorch extension and are not used by exllama.rs.
#pragma once

#define EXL3_GEMM_ARGS \
    const half* __restrict__  A, \
    const uint16_t* __restrict__ B, \
    void* __restrict__ C, \
    const int size_m, \
    const int size_k, \
    const int size_n, \
    int* __restrict__ locks, \
    const half* __restrict__ suh, \
    half* __restrict__ A_had, \
    const half* __restrict__ svh
