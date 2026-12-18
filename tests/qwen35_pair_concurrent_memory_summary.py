#!/usr/bin/env python3
"""Summarize synchronized two-runner CUDA default-pool diagnostics.

Usage: python qwen35_pair_concurrent_memory_summary.py DIRECTORY
Each snapshot follows both runners' logits readback and includes all prior
load/prefill history in pool high-water marks. This is not the HTTP workload.
"""
import json
from pathlib import Path
import sys
if len(sys.argv)!=2: raise SystemExit('usage: qwen35_pair_concurrent_memory_summary.py DIRECTORY')
root=Path(sys.argv[1])
names=['import-0','import-1','pair-0','pair-1']
cases={n:json.loads((root/f'pair-concurrent-memory-{n}.json').read_text()) for n in names}
reference=cases['import-0']['ids']
for name,case in cases.items():
    print(name,'ids_equal_import_0',case['ids']==reference)
    for lane,(a,b) in enumerate(zip(case['ids'],reference)):
        diff=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None)
        print(' lane',lane,'length',len(a),'first_difference',diff)
    for row in case['memory_snapshots']:
        result=row['result']
        if 'Err' in result:
            print(' step',row['step'],'ERROR',result['Err']); continue
        s=result['Ok']
        print(' step',row['step'],*(f'{key}={s[key]/1048576:.3f}MiB' for key in
            ('pool_used_bytes','pool_used_high_bytes','pool_reserved_bytes','pool_reserved_high_bytes','free_bytes')),
            'release_threshold_bytes',s['pool_release_threshold'])
