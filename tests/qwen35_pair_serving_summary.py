#!/usr/bin/env python3
"""Summarize paired-vs-independent serving A/B artifacts.

Usage: python qwen35_pair_serving_summary.py DIRECTORY
Each matched model/split/repeat compares identical prompt sequences; rates
exclude the warmup request. Sampled VRAM is not an allocator high-water mark.
"""
import json
from pathlib import Path
import re
import statistics
import sys

if len(sys.argv)!=2:
    raise SystemExit('usage: qwen35_pair_serving_summary.py DIRECTORY')
root=Path(sys.argv[1])
for base in sorted(root.glob('*-import-s*-*.json')):
    pair=root / base.name.replace('-import-s','-pair-s',1)
    if not pair.exists():
        raise ValueError(f'missing {pair}')
    a,b=(json.loads(p.read_text()) for p in (base,pair))
    if len(a['results'])!=len(b['results']):
        raise ValueError('prompt count differs')
    def rates(path, count):
        text=path.with_suffix('.log').read_text(encoding='utf-8',errors='replace')
        matches=[float(s) for s in re.findall(r'\[done\].*?\(([\d.]+) tok/s\)',text)]
        if len(matches)!=count+1:
            raise ValueError(f'{path}: expected warmup and {count} completed requests, got {len(matches)}')
        return matches[1:]
    ar,br=rates(base,len(a['results'])),rates(pair,len(b['results']))
    print(base.stem, f'import_mean={statistics.mean(ar):.3f}',f'pair_mean={statistics.mean(br):.3f}',
          f'change_pct={(statistics.mean(br)/statistics.mean(ar)-1)*100:.2f}',
          'peak_mib',a['peak_mib'],b['peak_mib'])
    for i,(x,y) in enumerate(zip(a['results'],b['results'])):
        x,y=x['ids'],y['ids']
        first=next((j for j,(u,v) in enumerate(zip(x,y)) if u!=v),None)
        print('  prompt',i,'ids_equal',x==y,'first_difference',first,'lengths',len(x),len(y),
              f'import_tps={ar[i]:.2f}',f'pair_tps={br[i]:.2f}')
