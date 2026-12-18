#!/usr/bin/env python3
"""Summarize eight-token upstream CUDA kernel activity traces.

Usage: python qwen35_kernel_profile_summary.py TRACE_DIR CONTROL_DIR
Kernel durations are sums of activity records and can overlap; profiling can
perturb execution and timing. Categories are name-based, not call-site based.
"""
from collections import defaultdict
import json
from pathlib import Path
import sys

if len(sys.argv) != 3:
    raise SystemExit('usage: qwen35_kernel_profile_summary.py TRACE_DIR CONTROL_DIR')
trace, control = map(Path, sys.argv[1:])
def category(name):
    n = name.lower()
    if 'memcpy' in n or 'memset' in n:
        return 'memory operations'
    if 'exl3_' in n or 'gemm' in n or 'gemv' in n:
        return 'projection kernels'
    if 'recurrent_gated_delta' in n or 'gated_delta_rule' in n:
        return 'gdn recurrence'
    if 'conv1d' in n:
        return 'gdn convolution'
    if 'attn' in n or 'attention' in n or 'flash' in n:
        return 'attention kernels'
    if 'norm' in n:
        return 'normalization'
    return 'other'
for model in ('2B', '27B'):
    name = f'{model}-upstream-0.json'
    a,b = [json.loads((root/name).read_text()) for root in (trace,control)]
    if a['prompt'] != b['prompt'] or a['probe_index'] != b['probe_index']:
        raise ValueError(f'{name}: workload mismatch')
    if not a['kernel_summary_us']:
        raise ValueError(f'{name}: profiler captured no CUDA activity')
    groups = defaultdict(lambda: [0,0.0])
    for kernel, count, microseconds in a['kernel_summary_us']:
        row = groups[category(kernel)]
        row[0] += count
        row[1] += microseconds
    prof_ms = sum(a['step_seconds'][8:16])*1000/8
    control_ms = sum(b['step_seconds'][8:16])*1000/8
    print(model, 'profiled_ms/token', round(prof_ms,4), 'control_ms/token',round(control_ms,4),
          'ids_equal', a['ids']==b['ids'], 'probe_logits_equal', a['probe_logits']==b['probe_logits'])
    for group,(count,us) in sorted(groups.items(), key=lambda item:item[1][1], reverse=True):
        print(' ',group,'calls',count,'summed_ms/token',round(us/8000,4))
    print('  top_kernels',[(name,count,round(us/8000,4)) for name,count,us in a['kernel_summary_us'][:5]])
