#!/usr/bin/env python3
"""Compare a real QKV projection against a float64 dot of f32-dequantized weights.

Usage: python qwen35_compare_projection.py UPSTREAM_JSON RUST_JSON REFERENCE_JSON
This is not a full-float64 dequantization or whole-model reference.
"""
import json
import math
from pathlib import Path
import sys

if len(sys.argv) != 4:
    raise SystemExit('usage: qwen35_compare_projection.py UPSTREAM_JSON RUST_JSON REFERENCE_JSON')
upstream, rust, reference = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
target = reference['output']
for name, values in [('upstream-f16',upstream['output']),('rust-f16',rust['f16']),('rust-f32',rust['f32'])]:
    if len(values) != len(target):
        raise ValueError(f'{name} output length mismatch')
    delta = [a-b for a,b in zip(values,target)]
    max_abs=max(map(abs,delta))
    rms=math.sqrt(sum(x*x for x in delta)/len(delta))
    print(name, f'count={len(values)} max_abs={max_abs:.9g} rms={rms:.9g}')
