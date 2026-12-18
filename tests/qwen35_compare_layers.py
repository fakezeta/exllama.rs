#!/usr/bin/env python3
"""Compare opt-in layer traces against a pinned upstream trace and untraced logits.

Usage: python qwen35_compare_layers.py TRACE_DIR UNTRACED_DIR
Tracing upstream patches block forwards and disables residual deferral; always
check its effect on logits before treating layer differences as representative.
"""
import json
import math
import struct
from pathlib import Path
import sys

if len(sys.argv) != 3:
    raise SystemExit('usage: qwen35_compare_layers.py TRACE_DIR UNTRACED_DIR')
trace_dir, plain_dir = map(Path, sys.argv[1:])
names = ('upstream', 'upstream-no-bc', 'rust-eager')
records = {name: json.loads((trace_dir / f'27B-{name}-0.json').read_text()) for name in names}
plain = {name: json.loads((plain_dir / f'27B-{name}-0.json').read_text()) for name in names}
def diff(a,b):
    if len(a) != len(b):
        raise ValueError(f'vector lengths {len(a)} != {len(b)}')
    differences = [x-y for x,y in zip(a,b)]
    return max(map(abs,differences)), math.sqrt(sum(x*x for x in differences)/len(differences))
for name in names:
    print(name, 'trace_count', len(records[name]['layer_trace']),
          'trace_vs_plain_logits(max,rms)', diff(records[name]['probe_logits'],plain[name]['probe_logits']),
          'trace_ids_equal', records[name]['ids']==plain[name]['ids'])
for name in names[1:]:
    upstream = dict(records['upstream'].get('stage_trace') or [])
    candidate = dict(records[name].get('stage_trace') or [])
    if upstream and candidate:
        print('\nstages', name)
        for label in upstream.keys() & candidate.keys():
            mx, rms = diff(upstream[label], candidate[label])
            print(label, f'max={mx:.8g} rms={rms:.8g}')
            if label == 'layer 0 qkv input' and name == 'rust-eager':
                rounded = [struct.unpack('<e', struct.pack('<e', x))[0] for x in candidate[label]]
                mx, rms = diff(upstream[label], rounded)
                print(label, 'Rust rounded to FP16', f'max={mx:.8g} rms={rms:.8g}')
reference = records['upstream']['layer_trace']
for name in names[1:]:
    rows = records[name]['layer_trace']
    if len(rows) != len(reference):
        raise ValueError(f'{name}: trace count mismatch')
    print('\n',name)
    for i, ((label,a),(other,b)) in enumerate(zip(reference,rows)):
        if label != other:
            raise ValueError(f'labels differ at {i}: {label} vs {other}')
        mx,rms = diff(a,b)
        print('embedding' if i == 0 else f'layer {i-1:02}',f'max={mx:.8g} rms={rms:.8g}')
