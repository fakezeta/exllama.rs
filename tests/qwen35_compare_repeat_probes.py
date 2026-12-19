#!/usr/bin/env python3
"""Compare full-logit captures from repeated Qwen3.5 divergence probes."""
import json
from pathlib import Path
import sys


def argmax(values):
    best = 0
    for index in range(1, len(values)):
        if values[index] > values[best]:
            best = index
    return best


def main():
    root = Path(sys.argv[1])
    groups = {}
    for path in sorted(root.glob('*.json')):
        value = json.loads(path.read_text())
        if 'logits' not in value or 'prompt_index' not in value:
            continue
        key = (value['prompt_index'], value['target'])
        groups.setdefault(key, []).append((path, value))
    if not groups:
        raise SystemExit(f'no full-logit probes in {root}')
    for key, items in sorted(groups.items()):
        reference_path, reference = items[0]
        ref_logits = reference['logits']
        print(f'PROBE prompt={key[0]} target={key[1]} reference={reference_path.name} '
              f'captures={len(items)} vocab={len(ref_logits)}')
        print(f'  reference_argmax={argmax(ref_logits)} top={sorted(enumerate(ref_logits), key=lambda x: x[1], reverse=True)[:5]}')
        for path, value in items[1:]:
            logits = value['logits']
            if len(logits) != len(ref_logits):
                raise SystemExit(f'vocab mismatch: {path}')
            differing = [i for i, (a, b) in enumerate(zip(ref_logits, logits)) if a != b]
            max_abs = max((abs(a - b) for a, b in zip(ref_logits, logits)), default=0.0)
            mean_abs = (sum(abs(a - b) for a, b in zip(ref_logits, logits)) / len(logits)) if logits else 0.0
            print(f'  COMPARE {path.name} differing={len(differing)} max_abs={max_abs:.9g} '
                  f'mean_abs={mean_abs:.9g} argmax={argmax(logits)}')
            if differing:
                print(f'    first_difference={differing[0]} reference={ref_logits[differing[0]]} other={logits[differing[0]]}')
            if argmax(logits) != argmax(ref_logits):
                print(f'    other_top={sorted(enumerate(logits), key=lambda x: x[1], reverse=True)[:5]}')


if __name__ == '__main__':
    main()
