#!/usr/bin/env python3
"""Capture upstream QTIP kernel activity for real 2B MCG projections.

Usage: python qwen35_mcg_dispatch_trace.py CHECKPOINT OUTPUT_DIRECTORY
Requires the pinned upstream ExLlamaV3 extension and torch profiler. This is a
launch-identification diagnostic, not a performance benchmark.
"""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open
from exllamav3.ext import exllamav3_ext as ext

if len(sys.argv) != 3:
    raise SystemExit(__doc__)
root, output = map(Path, sys.argv[1:])
output.mkdir(parents=True, exist_ok=False)
names = ['layers.20.mlp.gate_proj', 'layers.0.linear_attn.in_proj_qkv',
         'layers.0.linear_attn.out_proj', 'layers.10.mlp.down_proj']
results = []
with ExitStack() as stack, torch.inference_mode():
    shards = [stack.enter_context(safe_open(str(path), framework='pt', device='cpu'))
              for path in sorted(root.glob('*.safetensors'))]
    tensor_map = {key: shard for shard in shards for key in shard.keys()}
    for index, name in enumerate(names):
        prefix = 'model.language_model.' + name
        if prefix + '.mcg' not in tensor_map:
            raise ValueError(f'{name}: expected MCG')
        def load(suffix):
            key = prefix + suffix
            return tensor_map[key].get_tensor(key).cuda().contiguous()
        trellis, suh, svh = (load(s) for s in ('.trellis', '.suh', '.svh'))
        k, n = suh.numel(), svh.numel()
        x = torch.tensor([((i * 13) % 31 - 15) / 32 for i in range(k)],
                         dtype=torch.float16, device='cuda').reshape(1, -1)
        scratch = torch.empty_like(x)
        y = torch.empty((1, n), dtype=torch.float16, device='cuda')
        def run():
            return int(ext.exl3_gemm(x, trellis, y, suh, scratch, svh, 0, True, False, 0))
        for _ in range(8):
            if run() != 90:
                raise RuntimeError(f'{name}: expected upstream QTIP dispatch 90')
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            dispatch = run()
            torch.cuda.synchronize()
        trace = output / f'trace-{index}.json'
        prof.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text(encoding='utf-8'))['traceEvents']
        kernels = [e for e in events if e.get('cat') == 'kernel' and 'exl3_gemv' in e.get('name', '').lower()]
        if dispatch != 90 or len(kernels) != 1:
            raise RuntimeError(f'{name}: dispatch={dispatch}, captured kernels={len(kernels)}')
        kernel = kernels[0]
        results.append({'name': name, 'k': k, 'n': n, 'dispatch': dispatch,
                        'kernel': kernel['name'], 'args': kernel.get('args', {})})
        print(f"DISPATCH_TRACE name={name} k={k} n={n} dispatch={dispatch} kernel={kernel['name']} args={kernel.get('args', {})}", flush=True)
        del trellis, suh, svh, x, scratch, y
        torch.cuda.empty_cache()
extension = Path(ext.__file__)
(output / 'summary.json').write_text(json.dumps({'extension_path': str(extension),
    'extension_sha256': hashlib.sha256(extension.read_bytes()).hexdigest(),
    'results': results}, indent=2), encoding='utf-8')
print('MCG_DISPATCH_TRACE_COMPLETE shapes=4', flush=True)
