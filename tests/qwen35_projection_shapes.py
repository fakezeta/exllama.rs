#!/usr/bin/env python3
"""Opt-in upstream CUDA projection-shape experiment with identical inputs.

Usage: python qwen35_projection_shapes.py CHECKPOINT OUTPUT_JSON
Companion: ignored Rust `cuda_real_projection_shape_benchmark`. This is a
small set of real weights, not a weighted model or serving benchmark. It times
both a reused output and a freshly allocated output with the same direct ext
call; scratch is reused in both. Rust allocates outputs per call. Event spans
can include host-submission and allocator effects, not just device kernels.
"""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import torch
from safetensors import safe_open
from exllamav3.ext import exllamav3_ext as ext

if len(sys.argv) != 3:
    raise SystemExit('usage: qwen35_projection_shapes.py CHECKPOINT OUTPUT_JSON')
root, output = map(Path, sys.argv[1:])
names = ['layers.20.mlp.gate_proj','layers.20.mlp.up_proj','layers.0.linear_attn.in_proj_qkv',
         'layers.0.linear_attn.out_proj','layers.10.mlp.down_proj']
results = []
with ExitStack() as stack, torch.inference_mode():
    shards = [stack.enter_context(safe_open(str(path),framework='pt',device='cpu')) for path in sorted(root.glob('*.safetensors'))]
    tensor_map = {key:shard for shard in shards for key in shard.keys()}
    for name in names:
        prefix = 'model.language_model.' + name
        def load(suffix):
            key=prefix+suffix
            return tensor_map[key].get_tensor(key).cuda().contiguous()
        trellis,suh,svh = (load(s) for s in ('.trellis','.suh','.svh'))
        cb = 'mul1' if prefix+'.mul1' in tensor_map else 'mcg' if prefix+'.mcg' in tensor_map else '3inst'
        k, n = suh.numel(), svh.numel()
        x = torch.tensor([((i*13)%31-15)/32 for i in range(k)],dtype=torch.float16,device='cuda').reshape(1,-1)
        temp=torch.empty_like(x)
        reusable=torch.empty((1,n),dtype=torch.float16,device='cuda')
        def run(allocate):
            y = torch.empty_like(reusable) if allocate else reusable
            dispatch = ext.exl3_gemm(x,trellis,y,suh,temp,svh,0,cb=='mcg',cb=='mul1',0)
            return dispatch,y
        for _ in range(8):
            run(False); run(True)
        torch.cuda.synchronize()
        timings=[[],[]]
        for rep in range(5):
            for allocate in (rep % 2, 1 - rep % 2):
                begin,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                begin.record()
                for _ in range(32): run(allocate)
                end.record(); end.synchronize()
                timings[allocate].append(begin.elapsed_time(end)*1000/32)
        for t in timings: t.sort()
        dispatch,y = run(False)
        _,allocated = run(True)
        torch.cuda.synchronize()
        if not torch.equal(y,allocated):
            raise RuntimeError(f'{name}: reused and freshly allocated output differ')
        print('SHAPE_BENCH',name,k,n,'words',trellis.shape[-1],'cb',cb,
              'reuse_us',timings[0][2], 'allocate_us',timings[1][2],flush=True)
        results.append({'name':name,'k':k,'n':n,'words':trellis.shape[-1], 'codebook':cb,
                        'timings_us':timings[0], 'allocated_timings_us':timings[1],
                        'output':y.float().cpu().reshape(-1).tolist(), 'dispatch':int(dispatch)})
        del trellis,suh,svh,x,temp,y,allocated,reusable
        torch.cuda.empty_cache()
output.write_text(json.dumps({'results':results,'overrides':{k:os.environ[k] for k in ('EXL3_FP32_GEMV','EXL3_INT8_GEMV') if k in os.environ}},allow_nan=False))
