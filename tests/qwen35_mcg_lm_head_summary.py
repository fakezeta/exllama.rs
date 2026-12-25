#!/usr/bin/env python3
"""Summarize paired 2B MCG head diagnostic output and event spans."""
import argparse
import json
import math
from pathlib import Path
import statistics


def compare(a, b):
    if len(a) != len(b) or not a or not all(math.isfinite(x) for x in a + b):
        raise ValueError('invalid outputs')
    d = [x-y for x,y in zip(a,b)]
    return {'max_abs':max(map(abs,d)), 'rms':math.sqrt(sum(x*x for x in d)/len(d)),
            'different':sum(x != y for x,y in zip(a,b)),
            'argmax_a':max(range(len(a)),key=a.__getitem__), 'argmax_b':max(range(len(b)),key=b.__getitem__)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--repeats',type=int,default=2)
    args=parser.parse_args()
    for i in range(args.repeats):
        u=json.loads((args.root/f'upstream-{i}.json').read_text(encoding='utf-8'))
        r=json.loads((args.root/f'rust-{i}.json').read_text(encoding='utf-8'))
        if (u['k'],u['n'],u['bits'],u['codebook']) != (r['k'],r['n'],r['bits'],'mcg') or r['codebook'] != 1:
            raise ValueError('head geometry mismatch')
        print(f"RUN {i} upstream_dispatch_f16={u['dispatch_f16']} upstream_dispatch_f32={u['dispatch_f32']} "
              f"upstream_f16_us={statistics.median(u['times_f16_us']):.3f} upstream_f32_us={statistics.median(u['times_f32_us']):.3f} "
              f"rust_fallback_us={statistics.median(r['fallback_times_us']):.3f} rust_candidate_us={statistics.median(r['candidate_times_us']):.3f}")
        for name,a,b in [('fallback:upstream_f16',r['fallback'],u['output_f16']),
                         ('candidate:upstream_f16',r['candidate'],u['output_f16']),
                         ('candidate:fallback',r['candidate'],r['fallback'])]:
            print(' ',name,compare(a,b))


if __name__ == '__main__':
    main()
