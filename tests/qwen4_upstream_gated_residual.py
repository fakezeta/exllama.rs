#!/usr/bin/env python3
"""Generate synthetic Qwen4 gated-residual oracle using pinned upstream _mix_ref.

Usage: python tests/qwen4_upstream_gated_residual.py OUTPUT_JSON
"""
import json
import sys
import torch
from exllamav3.modules.hyperconnections import GatedResidual

if len(sys.argv) != 2:
    raise SystemExit('usage: qwen4_upstream_gated_residual.py OUTPUT_JSON')
h, d, rank = 4, 8, 3
seq = lambda n, mul, mod, scale: torch.tensor([((i * mul) % mod - mod // 2) / scale for i in range(n)], dtype=torch.float16)
streams = seq(h*d, 7, 37, 16).float().reshape(1,1,h,d)
norm = seq(h*d, 11, 23, 64).float().reshape(h,d) + 1
down = seq(rank*h*d, 13, 31, 64).reshape(rank,h*d)
up = seq(h*d*rank, 19, 29, 64).reshape(h*d,rank)
inject = seq(h*h*d, 5, 41, 64).reshape(h,h*d)
obj = object.__new__(GatedResidual)
obj.hc_mult, obj.hidden_size, obj.rms_eps, obj.use_combine = h, d, 1e-5, True
obj.norm_w, obj.down_h, obj.up_h, obj.inject_h = norm, down, up, inject
post, mixed = obj._mix_ref(streams)
with open(sys.argv[1], 'w') as f:
    json.dump({'h':h, 'd':d, 'rank':rank, 'eps':1e-5,
               'streams':streams.flatten().tolist(), 'norm':norm.flatten().tolist(),
               'down':down.float().flatten().tolist(), 'up':up.float().flatten().tolist(),
               'inject':inject.float().flatten().tolist(), 'post':post.flatten().tolist(),
               'mixed':mixed.flatten().tolist()}, f, allow_nan=False)
print('FIXTURE_COMPLETE', sys.argv[1], flush=True)
