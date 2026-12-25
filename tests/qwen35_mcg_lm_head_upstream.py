#!/usr/bin/env python3
"""Opt-in 2B MCG output-head oracle using pinned upstream EXL3 GEMM.

Usage: python qwen35_mcg_lm_head_upstream.py CHECKPOINT OUTPUT_JSON
Event spans are hot-weight diagnostic timings, not matched serving benchmarks.
"""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import torch
from safetensors import safe_open
from exllamav3.ext import exllamav3_ext as ext

if len(sys.argv) != 3:
    raise SystemExit(__doc__)
root, output = map(Path, sys.argv[1:])
if output.exists():
    raise ValueError('output already exists')
with ExitStack() as stack, torch.inference_mode():
    shards = [stack.enter_context(safe_open(str(path), framework='pt', device='cpu')) for path in sorted(root.glob('*.safetensors'))]
    tensor_map = {key: shard for shard in shards for key in shard.keys()}
    if 'lm_head.mcg' not in tensor_map:
        raise ValueError('expected MCG head')
    def load(suffix):
        key = 'lm_head.' + suffix
        return tensor_map[key].get_tensor(key).cuda().contiguous()
    trellis, suh, svh = (load(s) for s in ('trellis', 'suh', 'svh'))
    k, n = suh.numel(), svh.numel()
    if (k, n, trellis.shape[-1]) != (2048, 248320, 96):
        raise ValueError(f'unexpected head geometry: {k} {n} {trellis.shape}')
    x = torch.tensor([((i*13)%31-15)/32 for i in range(k)],dtype=torch.float16,device='cuda').reshape(1,-1)
    scratch = torch.empty_like(x)
    def run(dtype):
        y = torch.empty((1,n),dtype=dtype,device='cuda')
        dispatch = int(ext.exl3_gemm(x,trellis,y,suh,scratch,svh,0,True,False,0))
        return dispatch,y
    for _ in range(4):
        run(torch.float16); run(torch.float32)
    torch.cuda.synchronize()
    timings = [[],[]]
    for rep in range(5):
        for mode in (rep % 2,1 - rep % 2):
            begin,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            begin.record()
            for _ in range(8): run((torch.float16,torch.float32)[mode])
            end.record(); end.synchronize()
            timings[mode].append(begin.elapsed_time(end)*1000/8)
    dispatch16,y16=run(torch.float16)
    dispatch32,y32=run(torch.float32)
    torch.cuda.synchronize()
    if not torch.isfinite(y16).all().item() or not torch.isfinite(y32).all().item():
        raise ValueError('non-finite output')
    data={'k':k,'n':n,'bits':6,'codebook':'mcg','dispatch_f16':dispatch16,'dispatch_f32':dispatch32,
          'times_f16_us':timings[0],'times_f32_us':timings[1],
          'output_f16':y16.float().cpu().reshape(-1).tolist(), 'output_f32':y32.cpu().reshape(-1).tolist()}
    output.write_text(json.dumps(data,allow_nan=False),encoding='utf-8')
    print(f'MCG_HEAD_UPSTREAM_COMPLETE n={n} dispatch16={dispatch16} dispatch32={dispatch32}',flush=True)
