#!/usr/bin/env python3
"""Summarize four-way single/concurrent serving and pinned-upstream decoder A/B.

Usage: python qwen35_four_way_summary.py SINGLE_DIR CONCURRENT_DIR DIRECT_DIR
Four serving modes are baseline, cpu-embed, pair and combined; two repeats are
required. Single runs include three requests after warmup. Concurrent results
are aggregate request-wall rates, not decode rates. Direct rates include full
logit readback and cannot be compared to serving. Memory is sampled process or
whole-device usage, not allocator high-water memory. Generation differences
are against the same-repeat baseline; a length mismatch is reported separately.
"""
import json
import math
from pathlib import Path
import re
import statistics
import sys
if len(sys.argv)!=4:raise SystemExit('usage: qwen35_four_way_summary.py SINGLE_DIR CONCURRENT_DIR DIRECT_DIR')
single,concurrent,direct=map(Path,sys.argv[1:])
modes=('baseline','cpu-embed','pair','combined')
def load(path):return json.loads(path.read_text())
def rates(path,n):
    text=path.with_suffix('.log').read_text(encoding='utf-8',errors='replace')
    done=[float(x) for x in re.findall(r'\[done\].*?\(([\d.]+) tok/s\)',text)]
    prefill=[float(x) for x in re.findall(r'\[prompt\].*?\(([\d.]+) tok/s\)',text)]
    loads=[float(x) for x in re.findall(r'\[load\] Model loaded in ([\d.]+)s',text)]
    if len(done)!=n+1 or len(prefill)!=n+1 or len(loads)!=1:
        raise ValueError(f'{path}: wrong request/load count {len(done)}/{len(prefill)}/{len(loads)}')
    return done[1:],prefill[1:],loads[0]
def compare(a,b):
    if len(a)!=len(b):raise ValueError('request count mismatch')
    errors=[]
    for i,(x,y) in enumerate(zip(a,b)):
        x,y=x['ids'],y['ids']
        if x!=y:
            index=next((j for j,(u,v) in enumerate(zip(x,y)) if u!=v),None)
            errors.append((i,index,len(x),len(y)))
    return errors
def mib(v):return round(v/1048576,1)
for model in ('2B','27B'):
    print('\nMODEL',model)
    first=load(single/f'{model}-baseline-0.json')
    second=load(single/f'{model}-baseline-1.json')
    print(' BASELINE_REPEAT_MISMATCHES',compare(first['results'],second['results']))
    for mode in modes:
        ds=[];ps=[];loads=[];peaks=[];host_ws=[];host_private=[];mismatches=[]
        for rep in (0,1):
            path=single/f'{model}-{mode}-{rep}.json'; row=load(path)
            base=load(single/f'{model}-baseline-{rep}.json')
            d,p,l=rates(path,len(row['results']));ds+=d;ps+=p;loads.append(l);peaks.append(row['peak_mib'])
            h=row['host_sampled_peak'];host_ws.append(mib(h['working_set']));host_private.append(mib(h['private']))
            mismatches.extend((rep,*e) for e in compare(base['results'],row['results']))
        print(' SINGLE',mode,f'decode_mean={statistics.mean(ds):.3f}',f'decode_range={min(ds):.2f}-{max(ds):.2f}',
              f'prefill_mean={statistics.mean(ps):.2f}',f'prefill_range={min(ps):.1f}-{max(ps):.1f}',
              'load_s',loads,'gpu_peak_mib',peaks,'host_peak_ws_mib',host_ws,'host_peak_private_mib',host_private,'mismatches',mismatches)
    for mode in modes:
        agg=[];peaks=[];retained=[];host=[];mismatches=[]
        for rep in (0,1):
            row=load(concurrent/f'{model}-{mode}-{rep}.json');base=load(concurrent/f'{model}-baseline-{rep}.json')
            agg.append(row['tokens_per_second']);peaks.append(row['peak_mib']);retained.append(row['retained_mib'])
            host.append(None if row['host_after_requests'] is None else mib(row['host_after_requests']['working_set']))
            mismatches.extend((rep,*e) for e in compare(base['results'],row['results']))
        print(' CONCURRENT',mode,'aggregate_tps',*[round(x,3) for x in agg],'peak_mib',peaks,'retained_mib',retained,
              'host_after_ws_mib',host,'mismatches',mismatches)
    ref=load(direct/f'{model}-upstream-0.json')
    for mode in ('upstream','rust-eager','rust-cpu-embed','rust-paired','rust-combined'):
        row=load(direct/f'{model}-{mode}-0.json');meta=load(direct/f'{model}-{mode}-0.meta.json')
        if row['prompt']!=ref['prompt'] or row['probe_index']!=ref['probe_index'] or len(row['ids'])!=len(ref['ids']):raise ValueError('direct fixture mismatch')
        mismatches=[i for i,(a,b) in enumerate(zip(ref['ids'],row['ids'])) if a!=b]
        a,b=ref['probe_logits'],row['probe_logits']
        if not a or len(a)!=len(b):raise ValueError('direct logits missing/mismatched')
        diff=[x-y for x,y in zip(a,b)]
        if not all(map(math.isfinite,diff)):raise ValueError('nonfinite logits')
        times=row['step_seconds'][8:]
        print(' DIRECT',mode,'id_mismatch_indices',mismatches,'logit_max',round(max(map(abs,diff)),6),
              'logit_rms',round(math.sqrt(sum(x*x for x in diff)/len(diff)),6),
              f'last56_tok_s={len(times)/sum(times):.3f}','peak_mib',meta['sampled_peak_mib'])
