#!/usr/bin/env python3
"""Compare opt-in full-logit teacher-forced serving divergence probes."""
import json
import math
from pathlib import Path
import sys

if len(sys.argv) != 3:
    raise SystemExit('usage: qwen35_compare_serving_probe.py BASELINE_JSON IMPORT_JSON')
a, b = [json.loads(Path(path).read_text()) for path in sys.argv[1:]]
for key in ('prompt', 'continuation', 'target'):
    if a[key] != b[key]:
        raise ValueError(f'{key} mismatch')
x, y = a['logits'], b['logits']
if len(x) != len(y):
    raise ValueError('vocabulary mismatch')
d = [u-v for u,v in zip(x,y)]
print('vocab',len(x),'max_abs',max(map(abs,d)),'rms',math.sqrt(sum(v*v for v in d)/len(d)))
for name, vals in [('baseline',x),('import',y)]:
    top = sorted(range(len(vals)),key=vals.__getitem__,reverse=True)[:5]
    print(name,'top',[(i,vals[i]) for i in top], 'margin',vals[top[0]]-vals[top[1]])
