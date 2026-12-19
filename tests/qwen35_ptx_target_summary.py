#!/usr/bin/env python3
"""Summarize sm_80 vs sm_120 GEMV-only PTX serving and real-shape A/B.

Usage: python qwen35_ptx_target_summary.py SERVING_DIR ARTIFACT_DIR
Only the two GEMV PTX modules differ. Timings are end-to-end single-request
serving or CUDA-event spans over fixed, repeatedly used projection weights.
"""
import json
from pathlib import Path
import re
import statistics
import sys
if len(sys.argv)!=3:raise SystemExit('usage: qwen35_ptx_target_summary.py SERVING_DIR ARTIFACT_DIR')
serving,artifacts=map(Path,sys.argv[1:])
def load(p):return json.loads(p.read_text())
def rates(path,n):
    text=path.with_suffix('.log').read_text(encoding='utf-8',errors='replace')
    items=[float(x) for x in re.findall(r'\[done\].*?\(([\d.]+) tok/s\)',text)]
    if len(items)!=n+1:raise ValueError(f'{path}: wrong request count')
    return items[1:]
def mismatches(a,b):
    if len(a)!=len(b):raise ValueError('request count mismatch')
    result=[]
    for i,(x,y) in enumerate(zip(a,b)):
        x,y=x['ids'],y['ids']
        if x!=y:result.append((i,next((j for j,(u,v) in enumerate(zip(x,y)) if u!=v),None),len(x),len(y)))
    return result
for model in ('2B','27B'):
    print('MODEL',model)
    all_rates=[[],[]]
    for rep in (0,1):
        p=serving/f'{model}-ptx-sm80-{rep}.json';q=serving/f'{model}-ptx-sm120-{rep}.json'
        a,b=load(p),load(q);ar,br=rates(p,len(a['results'])),rates(q,len(b['results']))
        all_rates[0]+=ar;all_rates[1]+=br
        print(' SERVE',rep,f'sm80_mean={statistics.mean(ar):.3f}',f'sm120_mean={statistics.mean(br):.3f}',
              f'change_pct={(statistics.mean(br)/statistics.mean(ar)-1)*100:.2f}',
              'gpu_peak_mib',a['peak_mib'],b['peak_mib'],'mismatches',mismatches(a['results'],b['results']))
        a,b=(load(artifacts/arch/f'shape-{model.lower()}-{rep}.json') for arch in ('sm_80','sm_120'))
        if len(a['results'])!=len(b['results']):raise ValueError('shape count mismatch')
        for x,y in zip(a['results'],b['results']):
            if (x['name'],x['k'],x['n'],x['words'],x['codebook'])!=(y['name'],y['k'],y['n'],y['words'],y['codebook']):raise ValueError('geometry mismatch')
            if len(x['output'])!=len(y['output']):raise ValueError('output size mismatch')
            diff=max(abs(u-v) for u,v in zip(x['output'],y['output']))
            print(' SHAPE',rep,x['name'],f'sm80_us={statistics.median(x["timings_us"]):.3f}',
                  f'sm120_us={statistics.median(y["timings_us"]):.3f}','max_abs',diff)
    print(' OVERALL',f'sm80_mean={statistics.mean(all_rates[0]):.3f}',f'sm120_mean={statistics.mean(all_rates[1]):.3f}',
          f'change_pct={(statistics.mean(all_rates[1])/statistics.mean(all_rates[0])-1)*100:.2f}')
    for arch in ('sm80','sm120'):
        a,b=(load(serving/f'{model}-ptx-{arch}-{rep}.json') for rep in (0,1))
        print(' '+arch.upper()+'_REPEAT_MISMATCHES',mismatches(a['results'],b['results']))
