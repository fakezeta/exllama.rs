#!/usr/bin/env python3
"""Summarize synchronized diagnostic decode stage timings and overhead.

Usage: python qwen35_profile_summary.py PROFILE_DIR UNPROFILED_DIR
This is host wall time with per-component CUDA synchronization, not GPU-only
kernel time. Rust includes norms/residuals where upstream wrappers do not.
"""
import json
from pathlib import Path
import sys

if len(sys.argv) != 3:
    raise SystemExit('usage: qwen35_profile_summary.py PROFILE_DIR UNPROFILED_DIR')
profiled, plain = map(Path, sys.argv[1:])
for model in ('2B', '27B'):
    for mode in ('upstream', 'rust-eager'):
        name = f'{model}-{mode}-0.json'
        a, b = [json.loads((root / name).read_text()) for root in (profiled, plain)]
        if a['prompt'] != b['prompt'] or len(a['step_seconds']) != 64 or len(b['step_seconds']) != 64:
            raise ValueError(f'{name}: incompatible inputs or lengths')
        prof_ms = sum(a['step_seconds'][8:]) * 1000 / 56
        plain_ms = sum(b['step_seconds'][8:]) * 1000 / 56
        print(model, mode, f'profile_ms/token={prof_ms:.4f}', f'plain_ms/token={plain_ms:.4f}',
              f'overhead={(prof_ms/plain_ms-1)*100:.1f}%', 'ids_equal', a['ids'] == b['ids'])
        stats = a['decode_profile']
        entries = stats.items() if isinstance(stats, dict) else ((v[0],v[1:]) for v in stats)
        for phase, (count, seconds) in entries:
            print(' ', phase, 'calls', count, f'ms/token={seconds*1000/56:.4f}')
