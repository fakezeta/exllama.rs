// Trimmed from upstream exllamav3/exllamav3_ext/util.cuh (MIT, Turboderp).
// Only the fp16 bit-cast unions used by codebook.cuh / the GEMV kernel are
// kept; the PyTorch-specific host helpers are deliberately omitted.
#pragma once

#include <cuda_fp16.h>
#include <stdint.h>

#define CEIL_DIVIDE(x, size) (((x) + (size) - 1) / (size))

typedef struct __align__(8) half4
{
    half2 x;
    half2 y;
    __device__ half4() = default;
    __device__ half4(half2 x_, half2 y_) :
        x(x_), y(y_) {}
    __device__ half4(half h0, half h1, half h2, half h3) :
        x(__halves2half2(h0, h1)), y(__halves2half2(h2, h3)) {}
}
half4;

union half2_uint32
{
    uint32_t as_uint32;
    half2 as_half2;
    __device__ half2_uint32(uint32_t val) : as_uint32(val) {}
    __device__ half2_uint32(half2 val) : as_half2(val) {}
    __device__ half2_uint32() : as_uint32(0) {}
};

union half_uint16
{
    uint16_t as_uint16;
    half as_half;
    __device__ half_uint16(uint16_t val) : as_uint16(val) {}
    __device__ half_uint16(half val) : as_half(val) {}
    __device__ half_uint16() : as_uint16(0) {}
};
