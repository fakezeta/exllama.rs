#!/usr/bin/env python3
"""Opt-in CUDA oracle for the model-free long-K GEMV diagnostic.

Requires the pinned upstream ExLlamaV3 development environment. The fixture
matches `cuda_upstream_fp32_gemv4_long_k_matches_host` exactly. Set
EXL3_FP32_GEMV=1 before launching Python to request upstream's FP32 kernel.
"""
import argparse
import json
from pathlib import Path
import torch
from exllamav3.ext import exllamav3_ext as ext


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    k, n = 17408, 128
    seed, mask = 0x123456789ABCDEF0, (1 << 64) - 1
    words = []
    for _ in range((k // 16) * (n // 16) * 64 // 2):
        seed ^= (seed << 13) & mask
        seed ^= seed >> 7
        seed ^= (seed << 17) & mask
        seed &= mask
        words.append(seed & 0xFFFFFFFF)
    tr = torch.tensor(words, dtype=torch.int64).to(torch.int32).view(torch.int16).reshape(k // 16, n // 16, 64).cuda()
    x = torch.tensor([((i % 31) - 15) / 32 for i in range(k)], dtype=torch.float16, device="cuda").reshape(1, k)
    suh = torch.tensor([1 if i % 2 == 0 else -1 for i in range(k)], dtype=torch.float16, device="cuda")
    svh = torch.tensor([-1 if i % 3 == 0 else 1 for i in range(n)], dtype=torch.float16, device="cuda")
    temp = torch.empty_like(x)
    output = torch.empty((1, n), dtype=torch.float32, device="cuda")
    ext.exl3_gemm(x, tr, output, suh, temp, svh, 0, False, True, 0)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as profile:
        dispatch = ext.exl3_gemm(x, tr, output, suh, temp, svh, 0, False, True, 0)
        torch.cuda.synchronize()
    names = [event.key for event in profile.key_averages()]
    if not any("exl3_gemv_fp32_kernel" in name for name in names):
        raise RuntimeError(f"upstream FP32 kernel did not dispatch: {names}")
    args.output.write_text(json.dumps({"dispatch": int(dispatch), "kernel_names": names, "output": output.cpu().flatten().tolist()}), encoding="utf-8")
    print("ORACLE_OK dispatch=", int(dispatch), "kernels=", names, flush=True)


if __name__ == "__main__":
    main()
