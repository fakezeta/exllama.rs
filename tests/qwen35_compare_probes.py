#!/usr/bin/env python3
"""Summarize optional full-logit probes from qwen35_matched_ab.py output."""
import json
import math
from pathlib import Path
import sys

if len(sys.argv) != 2:
    raise SystemExit('usage: qwen35_compare_probes.py MATCHED_OUTPUT_DIR')
root = Path(sys.argv[1])
names = ('upstream', 'upstream-no-bc', 'rust-eager', 'rust-graph')
records = {name: json.loads(path.read_text()) for name in names
           if (path := root / f'27B-{name}-0.json').exists()}
reference = records['upstream']['probe_logits']
if not reference:
    raise SystemExit('probe logits missing; set MATCHED_LOGITS_INDEX')
for name, record in records.items():
    a = record['probe_logits']
    if len(a) != len(reference) or record['prompt'] != records['upstream']['prompt'] or record['probe_index'] != records['upstream']['probe_index']:
        raise ValueError(f'{name}: incompatible fixture')
    differences = [x - y for x, y in zip(a, reference)]
    top = sorted(range(len(a)), key=lambda i: a[i], reverse=True)[:5]
    print(name, 'index', record['probe_index'], 'vocab', len(a),
          'top', [(i, a[i]) for i in top], 'margin', a[top[0]]-a[top[1]],
          'max_abs', max(map(abs, differences)),
          'rms', math.sqrt(sum(x*x for x in differences)/len(differences)))
