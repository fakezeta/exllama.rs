#!/usr/bin/env python3
"""Compare target-forward layer traces from two divergence-probe captures.

Usage: python qwen35_compare_trace_probes.py STABLE.json FLIPPED.json
Both captures must have been produced with MATCHED_PROBE_TRACE=1. The first
differing block output localizes where the two numerical paths separate; it
does not by itself identify the responsible kernel.
"""
import json
import math
from pathlib import Path
import sys


def compare_vector(label, left, right):
    if len(left) != len(right):
        raise ValueError(f'{label}: vector lengths {len(left)} != {len(right)}')
    differences = [a - b for a, b in zip(left, right)]
    changed = [i for i, value in enumerate(differences) if value != 0]
    maximum = max(map(abs, differences), default=0.0)
    rms = math.sqrt(sum(value * value for value in differences) / len(differences)) if differences else 0.0
    first = changed[0] if changed else None
    print(f'{label} changed={len(changed)}/{len(left)} max={maximum:.9g} rms={rms:.9g} first={first}')
    return bool(changed), first


def main():
    if len(sys.argv) != 3:
        raise SystemExit('usage: qwen35_compare_trace_probes.py STABLE.json FLIPPED.json')
    left_path, right_path = map(Path, sys.argv[1:])
    left = json.loads(left_path.read_text())
    right = json.loads(right_path.read_text())
    for key in ('prompt', 'target', 'result_index', 'prompt_index'):
        if left.get(key) != right.get(key):
            raise ValueError(f'{key} differs between captures')
    if not left.get('trace_target') or not right.get('trace_target'):
        raise ValueError('both captures must have trace_target=true')
    for name, value in (('left', left), ('right', right)):
        print(f"{name} sampled_token={value.get('sampled_token')} "
              f"sampled_logprob={value.get('sampled_logprob')}")
    left_rows = left.get('layer_trace')
    right_rows = right.get('layer_trace')
    if not left_rows or not right_rows:
        raise ValueError('missing layer_trace; rerun with MATCHED_PROBE_TRACE=1')
    if len(left_rows) != len(right_rows):
        raise ValueError('layer trace row counts differ')
    first_difference = None
    for index, (left_row, right_row) in enumerate(zip(left_rows, right_rows)):
        left_label, left_vector = left_row
        right_label, right_vector = right_row
        if left_label != right_label:
            raise ValueError(f'layer labels differ at row {index}: {left_label} vs {right_label}')
        label = 'embedding' if index == 0 else f'layer {index - 1:02} block output'
        changed, first = compare_vector(label, left_vector, right_vector)
        if changed and first_difference is None:
            first_difference = (label, first)
    for label in sorted(set(dict(left.get('stage_trace') or [])).intersection(dict(right.get('stage_trace') or []))):
        compare_vector(f'stage {label}', dict(left['stage_trace'])[label], dict(right['stage_trace'])[label])
    print(f'FIRST_DIFFERENCE={first_difference}')


if __name__ == '__main__':
    main()
