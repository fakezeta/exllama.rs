#!/usr/bin/env python3
"""Compare opt-in paired GEMV outputs with pinned upstream real weights.

Usage: python qwen35_pair_projection_parity.py UPSTREAM_JSON PAIR_JSON
The upstream file is produced by qwen35_projection_shapes.py. The pair file is
produced by cuda_real_gate_up_pair_benchmark with MATCHED_PAIR_OUTPUT set.
Fixed FP16 inputs; this is projection parity, not decoder/greedy parity.
"""
import json
import math
from pathlib import Path
import sys

if len(sys.argv) != 3:
    raise SystemExit('usage: qwen35_pair_projection_parity.py UPSTREAM_JSON PAIR_JSON')
upstream={r['name']:r for r in json.loads(Path(sys.argv[1]).read_text())['results']}
pair=json.loads(Path(sys.argv[2]).read_text())['results']
if len(pair)!=6 or {(r['name'],r['split']) for r in pair}!={(name,split) for name in ('layers.20.mlp.gate_proj','layers.20.mlp.up_proj') for split in (1,4,8)}:
    raise ValueError('incomplete paired projection results')
for row in pair:
    ref=upstream[row['name']]
    if (row['k'],row['n'],row['words'],len(row['output'])) != (ref['k'],ref['n'],ref['words'],len(ref['output'])) or ref['codebook']!='mul1':
        raise ValueError(f'{row["name"]}: mismatched geometry/codebook')
    errors=[a-b for a,b in zip(row['output'],ref['output'])]
    if not all(math.isfinite(x) for x in errors):
        raise ValueError('nonfinite output')
    maxerr=max(map(abs,errors))
    rms=math.sqrt(sum(x*x for x in errors)/len(errors))
    a=max(range(len(row['output'])),key=row['output'].__getitem__)
    b=max(range(len(ref['output'])),key=ref['output'].__getitem__)
    print(row['name'], 'split',row['split'],f'max={maxerr:.7g}',f'rms={rms:.7g}','argmax_equal',a==b)
    if maxerr>0.02:
        raise ValueError(f'projection error {maxerr} exceeds 0.02')
