#!/usr/bin/env python3
"""Opt-in upstream CUDA projection oracle with the traced FP16 input.

Usage: python qwen35_upstream_projection.py CHECKPOINT STAGE_JSON OUTPUT_JSON
"""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import torch
from safetensors import safe_open
from exllamav3.ext import exllamav3_ext as ext

if len(sys.argv) != 4:
    raise SystemExit('usage: qwen35_upstream_projection.py CHECKPOINT STAGE_JSON OUTPUT_JSON')
root, source, output = map(Path, sys.argv[1:])
fixture = json.loads(source.read_text())
input_values = dict(fixture['stage_trace'])['layer 0 qkv input']
prefix = 'model.language_model.layers.0.linear_attn.in_proj_qkv'
with ExitStack() as stack:
    shards = [stack.enter_context(safe_open(path, framework='pt', device='cpu')) for path in sorted(root.glob('*.safetensors'))]
    tensor_map = {key: shard for shard in shards for key in shard.keys()}
    def load(suffix):
        key = prefix + suffix
        return tensor_map[key].get_tensor(key).cuda().contiguous()
    tr, suh, svh = (load(s) for s in ('.trellis', '.suh', '.svh'))
    cb = 'mul1' if prefix+'.mul1' in tensor_map else 'mcg' if prefix+'.mcg' in tensor_map else '3inst'
    x_cpu = torch.tensor(input_values,dtype=torch.float16)
    x = x_cpu.cuda().reshape(1,-1)
    temp = torch.empty_like(x)
    y = torch.empty((1,svh.numel()),dtype=torch.float16,device='cuda')
    yf = torch.empty((1,svh.numel()),dtype=torch.float32,device='cuda')
    shape = ext.exl3_gemm(x,tr,y,suh,temp,svh,0,cb=='mcg',cb=='mul1',0)
    shape_f32 = ext.exl3_gemm(x,tr,yf,suh,temp,svh,0,cb=='mcg',cb=='mul1',0)
    torch.cuda.synchronize()
    if os.environ.get('MATCHED_PROFILE') == '1':
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
            ext.exl3_gemm(x,tr,y,suh,temp,svh,0,cb=='mcg',cb=='mul1',0)
            torch.cuda.synchronize()
        for event in prof.key_averages():
            print('PROFILE_KERNEL', event.key, flush=True)
    data = {'prefix':prefix,'input':x_cpu.float().tolist(), 'output':y.float().cpu().reshape(-1).tolist(),
            'output_f32':yf.cpu().reshape(-1).tolist(), 'trellis_shape':list(tr.shape),
            'codebook':cb,'kernel_shape':int(shape),'kernel_shape_f32':int(shape_f32),
            'compute_capability':list(torch.cuda.get_device_capability()),
            'EXL3_FP32_GEMV':os.environ.get('EXL3_FP32_GEMV'),
            'EXL3_INT8_GEMV':os.environ.get('EXL3_INT8_GEMV')}
output.write_text(json.dumps(data,allow_nan=False))
print('FIXTURE_COMPLETE',output,'trellis',data['trellis_shape'],'codebook',cb,'kernel',shape,flush=True)
