#!/usr/bin/env python3
"""Compare CUDA-event timings and output drift for fixed real projection shapes.

Usage: python qwen35_projection_shapes_summary.py UPSTREAM_JSON RUST_JSON...
One weight per shape; fixed repeated weights can benefit from cache residency.
Upstream records reused and (when present) newly allocated outputs, but reuses
scratch; Rust allocates output and split scratch. Event spans are not kernel-only
and the two implementations do not have matched workspace lifetimes.
"""
import json
import math
from pathlib import Path
import statistics
import sys

if len(sys.argv) < 3:
    raise SystemExit('usage: qwen35_projection_shapes_summary.py UPSTREAM_JSON RUST_JSON...')
reference=json.loads(Path(sys.argv[1]).read_text())
rows={row['name']:row for row in reference['results']}
baseline={row['name']:row for row in json.loads(Path(sys.argv[2]).read_text())['results']}
for file in sys.argv[2:]:
    data=json.loads(Path(file).read_text())
    print('CASE',Path(file).name)
    for row in data['results']:
        upstream=rows[row['name']]
        if (row['k'],row['n'],row['words'],len(row['output'])) != (upstream['k'],upstream['n'],upstream['words'],len(upstream['output'])):
            raise ValueError(f'{row["name"]}: mismatched geometry')
        d=[a-b for a,b in zip(row['output'],upstream['output'])]
        ia=max(range(len(row['output'])),key=row['output'].__getitem__)
        ib=max(range(len(upstream['output'])),key=upstream['output'].__getitem__)
        print(row['name'],f'{row["k"]}x{row["n"]}',f'words={row["words"]}',
              f'upstream_reuse_us={statistics.median(upstream["timings_us"]):.3f}',
              f'upstream_alloc_us={statistics.median(upstream["allocated_timings_us"]):.3f}' if 'allocated_timings_us' in upstream else 'upstream_alloc_us=unmeasured',
              f'rust_us={statistics.median(row["timings_us"]):.3f}',
              f'max={max(map(abs,d)):.7g}',f'rms={math.sqrt(sum(x*x for x in d)/len(d)):.7g}',
              'argmax_equal',ia==ib, 'baseline_output_equal',row['output']==baseline[row['name']]['output'],
              'import_eligible', row['codebook']==2 and row['words']==64 and 128 <= row['k'] <= 8192 and row['k']%128==0 and row['n']%128==0)
