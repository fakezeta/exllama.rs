#!/usr/bin/env python3
"""Summarize test-only 2B MCG-head matched teacher-forced decode A/B."""
import argparse
import json
import math
from pathlib import Path
import re
import statistics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--repeats',type=int,default=2)
    args=parser.parse_args()
    rates={'rust-eager':[],'rust-mcg-head-probe':[]}
    for i in range(args.repeats):
        rows={}
        for mode in rates:
            stem=args.root/f'2B-{mode}-{i}'
            row=json.loads(stem.with_suffix('.json').read_text(encoding='utf-8'))
            meta=json.loads(stem.with_suffix('.meta.json').read_text(encoding='utf-8'))
            log=stem.with_suffix('.log').read_text(encoding='utf-8',errors='replace')
            dispatch=re.search(r'MCG_HEAD_TEST_DISPATCH calls=(\d+)',log)
            if meta['status'] != 0 or '1 passed' not in log or len(row['step_seconds']) != 64 or row['recurrent_dtype'] != 'f16':
                raise ValueError(f'{stem}: invalid run')
            if (dispatch is not None) != (mode=='rust-mcg-head-probe') or (dispatch and int(dispatch.group(1)) < 64):
                raise ValueError(f'{stem}: candidate dispatch mismatch')
            if row['probe_index'] != 6 or not row['probe_logits']:
                raise ValueError(f'{stem}: missing full logits')
            rate=56/sum(row['step_seconds'][8:])
            rates[mode].append(rate)
            print(f"RUN {i} {mode} last56_tps={rate:.3f} sampled_peak_mib={meta['sampled_peak_mib']} calls={None if not dispatch else dispatch.group(1)}")
            rows[mode]=row
        a,b=rows['rust-eager'],rows['rust-mcg-head-probe']
        if a['prompt'] != b['prompt'] or len(a['ids']) != 64 or len(b['ids']) != 64:
            raise ValueError('workload mismatch')
        logits_a,logits_b=a['probe_logits'],b['probe_logits']
        if len(logits_a) != len(logits_b) or not all(math.isfinite(x) for x in logits_a+logits_b):
            raise ValueError('invalid logits')
        delta=[x-y for x,y in zip(logits_a,logits_b)]
        mismatch=[j for j,(x,y) in enumerate(zip(a['ids'],b['ids'])) if x != y]
        print(f"COMPARE {i} argmax_mismatch_indices={mismatch} logits_max_abs={max(map(abs,delta)):.9g} logits_rms={math.sqrt(sum(x*x for x in delta)/len(delta)):.9g} logits_unequal={sum(x!=y for x,y in zip(logits_a,logits_b))}")
    a,b=statistics.mean(rates['rust-eager']),statistics.mean(rates['rust-mcg-head-probe'])
    print(f'MEAN baseline={a:.3f} candidate={b:.3f} relative_change_pct={(b/a-1)*100:.2f}')


if __name__ == '__main__':
    main()
