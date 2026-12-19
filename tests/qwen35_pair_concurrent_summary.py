#!/usr/bin/env python3
"""Compare paired and independent-GEMV concurrent serving artifacts."""
import json
from pathlib import Path
import sys

if len(sys.argv)!=2:
    raise SystemExit('usage: qwen35_pair_concurrent_summary.py DIRECTORY')
root=Path(sys.argv[1])
for base in sorted([*root.glob('*-import-s4-*.json'),*root.glob('*-gpu-embed-*.json')]):
    other=root/(base.name.replace('-import-','-pair-',1) if '-import-' in base.name else base.name.replace('-gpu-embed-','-cpu-embed-',1))
    a,b=(json.loads(p.read_text()) for p in (base,other))
    if len(a['results'])!=len(b['results']): raise ValueError('mismatched request count')
    print(base.stem,f'control_tps={a["tokens_per_second"]:.3f}',f'experiment_tps={b["tokens_per_second"]:.3f}',
          f'change_pct={(b["tokens_per_second"]/a["tokens_per_second"]-1)*100:.2f}',
          'peak_mib',a['peak_mib'],b['peak_mib'], 'retained_mib',a.get('retained_mib'),b.get('retained_mib'),
          'host_after_mib',*[None if x.get('host_after_requests') is None else {k:round(v/1048576,1) for k,v in x['host_after_requests'].items()} for x in (a,b)])
    for i,(x,y) in enumerate(zip(a['results'],b['results'])):
        first=next((j for j,(u,v) in enumerate(zip(x['ids'],y['ids'])) if u!=v),None)
        print('  prompt',i,'ids_equal',x['ids']==y['ids'],'first_difference',first,
              'lengths',len(x['ids']),len(y['ids']),f'seconds={x["seconds"]:.3f}/{y["seconds"]:.3f}')
