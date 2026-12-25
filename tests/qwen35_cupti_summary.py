#!/usr/bin/env python3
"""Summarize matched eight-step CUPTI traces and unprofiled decode controls.

Counts are activity records, not end-to-end costs. Kernel/API durations may
overlap or be nested; allocation records do not measure peak retained VRAM.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics


def load_trace(path):
    kernels = defaultdict(lambda: [0, 0])
    apis = defaultdict(lambda: [0, 0])
    memory = Counter()
    summary = None
    with path.open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            parts = line.rstrip('\n').split('\t')
            if parts[0] == 'kernel' and len(parts) == 10:
                start, end = int(parts[1]), int(parts[2])
                if end < start or not start:
                    raise ValueError(f'{path}:{number}: invalid kernel timestamps')
                row = kernels[parts[9]]
                row[0] += 1
                row[1] += end - start
            elif parts[0] == 'api' and len(parts) == 5:
                start, end = int(parts[1]), int(parts[2])
                if end < start or not start:
                    raise ValueError(f'{path}:{number}: invalid API timestamps')
                row = apis[(parts[3], parts[4])]
                row[0] += 1
                row[1] += end - start
            elif parts[0] == 'memory' and len(parts) == 6:
                memory[(int(parts[2]), int(parts[3]), int(parts[5]))] += 1
            elif parts[0] == 'summary' and parts == ['summary', 'dropped', '0', 'callback_error', '0']:
                if summary is not None:
                    raise ValueError(f'{path}: duplicate summary')
                summary = parts
            else:
                raise ValueError(f'{path}:{number}: unexpected record {parts[:2]}')
    if summary is None or not kernels or not apis:
        raise ValueError(f'{path}: no kernels/APIs or incomplete trace')
    return kernels, apis, memory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    for mode in ('upstream', 'rust'):
        profile = json.loads((args.root / f'{mode}-profile.json').read_text(encoding='utf-8'))
        control = json.loads((args.root / f'{mode}-control.json').read_text(encoding='utf-8'))
        if profile['prompt'] != control['prompt'] or len(profile['step_seconds']) != 64 or len(control['step_seconds']) != 64:
            raise ValueError('workload mismatch')
        if profile['recurrent_dtype'] != 'f16' or control['recurrent_dtype'] != 'f16':
            raise ValueError('unexpected recurrent precision')
        if profile['probe_index'] != control['probe_index'] or profile['probe_logits'] is None or control['probe_logits'] is None:
            raise ValueError('missing matched full-logit probe')
        logits_a, logits_b = profile['probe_logits'], control['probe_logits']
        if len(logits_a) != len(logits_b):
            raise ValueError('logit length mismatch')
        if not all(math.isfinite(x) for x in logits_a + logits_b):
            raise ValueError('non-finite logits')
        differences = [abs(a-b) for a,b in zip(logits_a, logits_b)]
        kernels, apis, memory = load_trace(args.root / f'{mode}-profile.tsv')
        prof_ms = statistics.mean(profile['step_seconds'][8:16]) * 1000
        ctrl_ms = statistics.mean(control['step_seconds'][8:16]) * 1000
        print(f'{mode}: profile_ms_per_token={prof_ms:.3f} control_ms_per_token={ctrl_ms:.3f} '
              f'ids_equal={profile["ids"] == control["ids"]} logits_max_abs={max(differences):.9g}')
        print(f'  kernel_records={sum(v[0] for v in kernels.values())} api_records={sum(v[0] for v in apis.values())} memory_records={sum(memory.values())} (8 steps)')
        print('  top_api_counts:', [(key, value[0]) for key, value in sorted(apis.items(), key=lambda p:p[1][0], reverse=True)[:12]])
        print('  top_kernel_summed_us:', [(name, value[0], round(value[1]/1000, 1)) for name, value in sorted(kernels.items(), key=lambda p:p[1][1], reverse=True)[:10]])
        print('  memory_operation_kind_async:', sorted(memory.items()))


if __name__ == '__main__':
    main()
