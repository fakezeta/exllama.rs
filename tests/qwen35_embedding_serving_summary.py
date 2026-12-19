#!/usr/bin/env python3
"""Summarize matched CPU-vs-GPU embedding serving A/Bs."""
import json
from pathlib import Path
import re
import statistics
import sys
if len(sys.argv)!=2: raise SystemExit('usage: qwen35_embedding_serving_summary.py DIRECTORY')
root=Path(sys.argv[1])
for base in sorted(root.glob('*-baseline-*.json')):
    other=root/base.name.replace('-baseline-','-cpu-embed-',1)
    a,b=(json.loads(p.read_text()) for p in (base,other))
    if len(a['results'])!=len(b['results']):raise ValueError('prompt count differs')
    def rates(path,n):
        text=path.with_suffix('.log').read_text(encoding='utf-8',errors='replace')
        values=[float(x) for x in re.findall(r'\[done\].*?\(([\d.]+) tok/s\)',text)]
        if len(values)!=n+1:raise ValueError(f'{path}: wrong request count')
        return values[1:]
    ar,br=rates(base,len(a['results'])),rates(other,len(b['results']))
    def memory(row):
        d=row.get('host_sampled_peak')
        return None if d is None else {k:round(v/1048576,1) for k,v in d.items()}
    print(base.stem,f'gpu_mean={statistics.mean(ar):.3f}',f'cpu_mean={statistics.mean(br):.3f}',
          f'change_pct={(statistics.mean(br)/statistics.mean(ar)-1)*100:.2f}',
          'gpu_peak_mib',a['peak_mib'],b['peak_mib'],'host_sampled_peak_mib',memory(a),memory(b))
    for i,(x,y) in enumerate(zip(a['results'],b['results'])):
        x,y=x['ids'],y['ids']; first=next((j for j,(u,v) in enumerate(zip(x,y)) if u!=v),None)
        print('  prompt',i,'ids_equal',x==y,'first_difference',first,'lengths',len(x),len(y),
              f'gpu_tps={ar[i]:.2f}',f'cpu_tps={br[i]:.2f}')
