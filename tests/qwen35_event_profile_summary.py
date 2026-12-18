#!/usr/bin/env python3
"""Summarize matched per-component CUDA-event diagnostics.

Usage: python qwen35_event_profile_summary.py PROFILE_DIR CONTROL_DIR
Per-component event spans may include GPU idle time waiting for host launches.
Both paths include norms, but residual operations are fused/deferred differently;
this is not a kernel-only profiler.
"""
import json
import math
from pathlib import Path
import sys

if len(sys.argv) != 3:
    raise SystemExit('usage: qwen35_event_profile_summary.py PROFILE_DIR CONTROL_DIR')
profiled, control = map(Path, sys.argv[1:])
for model in ('2B', '27B'):
    for mode in ('upstream', 'rust-eager'):
        for repeat in range(2):
            name = f'{model}-{mode}-{repeat}.json'
            if not (profiled / name).exists() and not (control / name).exists():
                continue
            a, b = [json.loads((root / name).read_text()) for root in (profiled, control)]
            if a['prompt'] != b['prompt'] or a['probe_index'] != b['probe_index'] or len(a['probe_logits']) != len(b['probe_logits']):
                raise ValueError(f'{name}: incompatible fixture')
            differences = [x-y for x,y in zip(a['probe_logits'],b['probe_logits'])]
            rms = math.sqrt(sum(x*x for x in differences)/len(differences))
            prof_ms = sum(a['step_seconds'][8:])*1000/56
            plain_ms = sum(b['step_seconds'][8:])*1000/56
            print(model, mode, repeat, f'profile_ms={prof_ms:.4f}',f'control_ms={plain_ms:.4f}',
                  f'overhead={(prof_ms/plain_ms-1)*100:.2f}%', 'ids_equal',a['ids']==b['ids'],
                  f'logit_max={max(map(abs,differences)):.8g}',f'logit_rms={rms:.8g}')
            stats = a['decode_event_profile']
            entries = stats.items() if isinstance(stats, dict) else ((v[0],v[1:]) for v in stats)
            for phase, (count, milliseconds) in entries:
                print(' ', phase, 'calls',count, f'event_ms/token={milliseconds/56:.4f}')
