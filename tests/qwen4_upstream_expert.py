#!/usr/bin/env python3
"""Opt-in upstream CUDA projection oracle for a pinned Qwen4 expert.

Usage: python tests/qwen4_upstream_expert.py CHECKPOINT OUTPUT_JSON
"""
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open
from exllamav3.ext import exllamav3_ext as ext

if len(sys.argv) != 3:
    raise SystemExit("usage: qwen4_upstream_expert.py CHECKPOINT OUTPUT_JSON")
root, output = Path(sys.argv[1]), Path(sys.argv[2])
prefix = "model.language_model.layers.0.mlp.experts.0.down_proj"
with safe_open(root / "model-00001-of-00002.safetensors", framework="pt", device="cpu") as shard:
    trellis, suh, svh = (shard.get_tensor(prefix + suffix).cuda().contiguous()
                         for suffix in (".trellis", ".suh", ".svh"))
x_cpu = torch.tensor([((i * 13) % 31 - 15) / 32 for i in range(512)], dtype=torch.float16)
x = x_cpu.cuda().reshape(1, -1)
y = torch.empty((1, 2048), dtype=torch.float16, device="cuda")
tmp = torch.empty_like(x)
shape = ext.exl3_gemm(x, trellis, y, suh, tmp, svh, 0, False, True, 0)
torch.cuda.synchronize()
output.write_text(json.dumps({"prefix": prefix, "input": x_cpu.float().tolist(),
                              "output": y.float().cpu().reshape(-1).tolist(),
                              "kernel_shape": int(shape)}, allow_nan=False))
print("FIXTURE_COMPLETE", output, "kernel_shape", shape, flush=True)
