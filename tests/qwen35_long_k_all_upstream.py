#!/usr/bin/env python3
"""Pinned-upstream oracle for every eligible real 27B long-K down projection.

Development only; requires torch, safetensors, the pinned upstream extension,
and EXL3_FP32_GEMV=1. Loads one projection at a time; no model download.
"""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import torch
from safetensors import safe_open
from exllamav3.ext import exllamav3_ext as ext


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if os.environ.get("EXL3_FP32_GEMV") != "1" or os.environ.get("EXL3_INT8_GEMV") not in (None, "0"):
        raise ValueError("requires EXL3_FP32_GEMV=1 and INT8 disabled")
    results = []
    with ExitStack() as stack, torch.inference_mode():
        shards = [stack.enter_context(safe_open(str(path), framework="pt", device="cpu"))
                  for path in sorted(args.checkpoint.glob("*.safetensors"))]
        if not shards:
            raise ValueError("no checkpoint shards")
        tensors = {key: shard for shard in shards for key in shard.keys()}
        x = torch.tensor([((i * 13) % 31 - 15) / 32 for i in range(17408)], dtype=torch.float16, device="cuda").reshape(1, -1)
        temp = torch.empty_like(x)
        for layer in range(64):
            name = f"layers.{layer}.mlp.down_proj"
            prefix = "model.language_model." + name
            if prefix + ".mul1" not in tensors or prefix + ".trellis" not in tensors:
                continue
            if tensors[prefix + ".trellis"].get_slice(prefix + ".trellis").get_shape() != [1088, 320, 64]:
                continue
            def load(suffix):
                key = prefix + suffix
                return tensors[key].get_tensor(key).cuda().contiguous()
            trellis, suh, svh = (load(suffix) for suffix in (".trellis", ".suh", ".svh"))
            if suh.numel() != 17408 or svh.numel() != 5120:
                raise ValueError(f"unexpected scale geometry {name}")
            output = torch.empty((1, 5120), dtype=torch.float16, device="cuda")
            dispatch = ext.exl3_gemm(x, trellis, output, suh, temp, svh, 0, False, True, 0)
            if int(dispatch) != 0:
                raise ValueError(f"unexpected dispatch {name}: {dispatch}")
            torch.cuda.synchronize()
            if not results:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as profile:
                    ext.exl3_gemm(x, trellis, output, suh, temp, svh, 0, False, True, 0)
                    torch.cuda.synchronize()
                names = [event.key for event in profile.key_averages()]
                if not any("exl3_gemv_fp32_kernel" in name for name in names):
                    raise RuntimeError(f"upstream FP32 kernel did not dispatch: {names}")
            results.append({"name": name, "output": output.float().cpu().flatten().tolist()})
            print("UPSTREAM_LONG_K", name, flush=True)
            del trellis, suh, svh, output
        if len(results) != 37:
            raise ValueError(f"expected 37 projections, got {len(results)}")
    args.output.write_text(json.dumps({"k": 17408, "n": 5120, "results": results}), encoding="utf-8")
    print("UPSTREAM_LONG_K_OK count=37", flush=True)


if __name__ == "__main__":
    main()
