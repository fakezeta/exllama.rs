#!/usr/bin/env python3
"""Compare paired and independent-GEMV concurrent serving artifacts."""
import json
from pathlib import Path
import sys

if len(sys.argv)!=2:
    raise SystemExit('usage: qwen35_pair_concurrent_summary.py DIRECTORY')
root=Path(sys.argv[1])
for base in sorted(root.glob('*-import-s4-*.json')):
    other=root/base.name.replace('-import-','-pair-',1)
    a,b=(json.loads(p.read_text()) for p in (base,other))
    if len(a['results'])!=len(b['results']): raise ValueError('mismatched request count')
    print(base.stem,f'import_tps={a["tokens_per_second"]:.3f}',f'pair_tps={b["tokens_per_second"]:.3f}',
          f'change_pct={(b["tokens_per_second"]/a["tokens_per_second"]-1)*100:.2f}',
          'peak_mib',a['peak_mib'],b['peak_mib'], 'retained_mib',a.get('retained_mib'),b.get('retained_mib'))
    for i,(x,y) in enumerate(zip(a['results'],b['results'])):
        first=next((j for j,(u,v) in enumerate(zip(x['ids'],y['ids'])) if u!=v),None)
        print('  prompt',i,'ids_equal',x['ids']==y['ids'],'first_difference',first,
              'lengths',len(x['ids']),len(y['ids']),f'seconds={x["seconds"]:.3f}/{y["seconds"]:.3f}')
