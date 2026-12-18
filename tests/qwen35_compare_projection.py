#!/usr/bin/env python3
"""Compare a real QKV projection against a float64 dot of f32-dequantized weights.

Usage: python qwen35_compare_projection.py UPSTREAM_JSON RUST_JSON REFERENCE_JSON
This is not a full-float64 dequantization or whole-model reference.
"""
import json
import math
import struct
from pathlib import Path
import sys

if len(sys.argv) != 4:
    raise SystemExit('usage: qwen35_compare_projection.py UPSTREAM_JSON RUST_JSON REFERENCE_JSON')
upstream, rust, reference = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
target = reference['output']
rounded_rust_f32 = [struct.unpack('<e', struct.pack('<e', value))[0] for value in rust['f32']]
outputs = [('upstream-f16',upstream['output']),('rust-f16',rust['f16']),('rust-f32',rust['f32']),('rust-f32-rounded-f16',rounded_rust_f32)]
if 'output_f32' in upstream:
    outputs.append(('upstream-f32',upstream['output_f32']))
for name, values in outputs:
    if len(values) != len(target):
        raise ValueError(f'{name} output length mismatch')
    delta = [a-b for a,b in zip(values,target)]
    max_abs=max(map(abs,delta))
    rms=math.sqrt(sum(x*x for x in delta)/len(delta))
    print(name, f'count={len(values)} max_abs={max_abs:.9g} rms={rms:.9g}')
delta = [a-b for a,b in zip(rust['f16'],rounded_rust_f32)]
print('rust-f16-vs-rounded-f32', f'changed={sum(x != 0 for x in delta)}',
      f'max_abs={max(map(abs,delta)):.9g}', f'rms={math.sqrt(sum(x*x for x in delta)/len(delta)):.9g}')
if 'output_f32' in upstream:
    rounded = [struct.unpack('<e', struct.pack('<e', x))[0] for x in upstream['output_f32']]
    delta = [a-b for a,b in zip(upstream['output'],rounded)]
    print('upstream-f16-vs-rounded-f32', f'changed={sum(x != 0 for x in delta)}',
          f'max_abs={max(map(abs,delta)):.9g}', f'rms={math.sqrt(sum(x*x for x in delta)/len(delta)):.9g}')
