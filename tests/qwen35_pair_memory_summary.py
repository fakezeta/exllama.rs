#!/usr/bin/env python3
"""Summarize optional test-only CUDA default-mempool snapshots.

Usage: python qwen35_pair_memory_summary.py DIRECTORY
Reads pair-memory-{import-0,import-1,pair-0,pair-1,import-control,pair-control}.json.
Snapshots follow logits readback (which synchronizes); allocator high marks may
include model load/prefill, and this single-runner test does not characterize
concurrent serving or device memory outside the CUDA default pool.
"""
import json
from pathlib import Path
import sys
if len(sys.argv)!=2: raise SystemExit('usage: qwen35_pair_memory_summary.py DIRECTORY')
root=Path(sys.argv[1])
names=['import-0','import-1','pair-0','pair-1','import-control','pair-control']
cases={n:json.loads((root/f'pair-memory-{n}.json').read_text()) for n in names}
for name,case in cases.items():
    expected=cases['pair-control' if name.startswith('pair') else 'import-control']
    diff=next((i for i,(a,b) in enumerate(zip(case['ids'],expected['ids'])) if a!=b),None)
    print(name,'ids_equal_control',case['ids']==expected['ids'],'first_difference',diff,f'decode_s={case["decode_s"]:.3f}')
    for row in case['memory_snapshots']:
        result=row['result']
        if 'Err' in result:
            print(' step',row['step'],'ERROR',result['Err']); continue
        s=result['Ok']
        print(' step',row['step'],*(f'{key}={s[key]/1048576:.3f}MiB' for key in
            ('pool_used_bytes','pool_used_high_bytes','pool_reserved_bytes','pool_reserved_high_bytes','free_bytes')),
            'release_threshold_bytes',s['pool_release_threshold'])
print('pair_vs_import_control_ids_equal',cases['pair-control']['ids']==cases['import-control']['ids'])
