#!/usr/bin/env python3
"""Compare captured real decoder head inputs with pinned upstream EXL3.

Usage: python qwen35_mcg_head_capture_oracle.py CHECKPOINT CAPTURE_DIR OUTPUT_JSON
Development-only; never required for building or serving.
"""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open
from exllamav3.ext import exllamav3_ext as ext

if len(sys.argv) != 4:
    raise SystemExit(__doc__)
root, captures, output = map(Path, sys.argv[1:])
if output.exists():
    raise ValueError('output already exists')
files=sorted(captures.glob('*.safetensors'))
if len(files) != 6:
    raise ValueError('expected six captured head inputs')
with ExitStack() as stack, torch.inference_mode():
    shards=[stack.enter_context(safe_open(str(path),framework='pt',device='cpu')) for path in sorted(root.glob('*.safetensors'))]
    tensor_map={key:shard for shard in shards for key in shard.keys()}
    if 'lm_head.mcg' not in tensor_map:
        raise ValueError('expected MCG head')
    def load(suffix):
        key='lm_head.'+suffix
        return tensor_map[key].get_tensor(key).cuda().contiguous()
    trellis,suh,svh=(load(s) for s in ('trellis','suh','svh'))
    if (suh.numel(),svh.numel(),trellis.shape[-1]) != (2048,248320,96):
        raise ValueError('unexpected head shape')
    results=[]
    for file in files:
        with safe_open(str(file),framework='pt',device='cpu') as capture:
            x=capture.get_tensor('input').cuda().reshape(1,-1).contiguous()
            fallback=capture.get_tensor('fallback').reshape(-1).float()
            candidate=capture.get_tensor('candidate').reshape(-1).float()
        if x.dtype != torch.float16 or x.numel()!=2048 or fallback.numel()!=248320 or candidate.numel()!=248320:
            raise ValueError('invalid capture geometry')
        scratch=torch.empty_like(x)
        y16=torch.empty((1,248320),device='cuda',dtype=torch.float16)
        y32=torch.empty((1,248320),device='cuda',dtype=torch.float32)
        d16=int(ext.exl3_gemm(x,trellis,y16,suh,scratch,svh,0,True,False,0))
        d32=int(ext.exl3_gemm(x,trellis,y32,suh,scratch,svh,0,True,False,0))
        torch.cuda.synchronize()
        reference16=y16.float().cpu().reshape(-1)
        reference32=y32.cpu().reshape(-1)
        if not all(torch.isfinite(t).all().item() for t in (fallback,candidate,reference16,reference32)):
            raise ValueError('non-finite output')
        def metrics(a,b):
            d=a-b
            return {'max_abs':d.abs().max().item(),'rms':d.square().mean().sqrt().item(),
                    'different':int(torch.count_nonzero(d).item()),
                    'argmax_a':int(a.argmax().item()),'argmax_b':int(b.argmax().item())}
        row={'capture':file.name,'dispatch16':d16,'dispatch32':d32,
             'fallback_vs_upstream_f16':metrics(fallback,reference16),
             'candidate_vs_upstream_f16':metrics(candidate,reference16),
             'candidate_vs_upstream_f32_rounded':metrics(candidate,reference32.half().float())}
        results.append(row)
        print(json.dumps(row),flush=True)
    extension=Path(ext.__file__)
    output.write_text(json.dumps({'model':str(root),'extension_sha256':hashlib.sha256(extension.read_bytes()).hexdigest(),'results':results},indent=2,allow_nan=False),encoding='utf-8')
print('MCG_HEAD_CAPTURE_ORACLE_COMPLETE samples=6',flush=True)
