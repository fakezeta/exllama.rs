#!/usr/bin/env python3
"""Compare opt-in layer-0 GDN stages with the upstream BC-off path.

Usage: python qwen35_compare_gdn.py TRACE_DIR UNTRACED_DIR
The trace forces upstream's separate QKV/Z projections for one step. Inspect
its effect on full logits before attributing any stage difference.
"""
import json
import math
import struct
from pathlib import Path
import sys

if len(sys.argv) != 3:
    raise SystemExit('usage: qwen35_compare_gdn.py TRACE_DIR UNTRACED_DIR')
trace_dir, plain_dir = map(Path, sys.argv[1:])
names = ('upstream-no-bc', 'rust-eager')
trace = {n: json.loads((trace_dir / f'27B-{n}-0.json').read_text()) for n in names}
plain = {n: json.loads((plain_dir / f'27B-{n}-0.json').read_text()) for n in names}
def diff(a,b):
    if len(a) != len(b):
        raise ValueError(f'vector lengths {len(a)} != {len(b)}')
    ds = [x-y for x,y in zip(a,b)]
    return max(map(abs,ds)), math.sqrt(sum(x*x for x in ds)/len(ds))
for n in names:
    print(n, 'trace_vs_plain_logits', diff(trace[n]['probe_logits'],plain[n]['probe_logits']),
          'ids_equal', trace[n]['ids'] == plain[n]['ids'])
a,b = (dict(trace[n]['stage_trace']) for n in names)
for label in sorted(a.keys() & b.keys()):
    mx,rms = diff(a[label],b[label])
    print(label, f'max={mx:.9g}', f'rms={rms:.9g}')
    if label == 'layer 0 qkv output':
        rounded = [struct.unpack('<e', struct.pack('<e', x))[0] for x in b[label]]
        mx, rms = diff(a[label], rounded)
        print(label, 'Rust rounded to FP16', f'max={mx:.9g}', f'rms={rms:.9g}')
    if label == 'layer 0 beta gate':
        def bf16(x):
            bits = struct.unpack('<I', struct.pack('<f', x))[0]
            bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
            return struct.unpack('<f', struct.pack('<I', bits))[0]
        rounded = [bf16(x) for x in b[label]]
        mx, rms = diff(a[label], rounded)
        print(label, 'Rust rounded to BF16', f'max={mx:.9g}', f'rms={rms:.9g}')
