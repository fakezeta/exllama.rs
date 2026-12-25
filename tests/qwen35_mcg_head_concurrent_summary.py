#!/usr/bin/env python3
"""Summarize independent two-request MCG-head serving A/B."""
import argparse
import json
from pathlib import Path
import statistics
from qwen35_mtp_combo_summary import mismatches


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--repeats',type=int,default=2)
    args=parser.parse_args()
    rates={'baseline':[],'mcg-head':[]}
    for i in range(args.repeats):
        rows={}
        for mode in rates:
            stem=args.root/f'2B-{mode}-{i}'
            data=json.loads(stem.with_suffix('.json').read_text(encoding='utf-8'))
            log=stem.with_suffix('.log').read_text(encoding='utf-8',errors='replace')
            dispatched='experimental MCG 6-bpw output-head GEMM dispatched' in log
            if len(data['results'])!=2 or data['grouped_requested'] or dispatched != (mode=='mcg-head'):
                raise ValueError(f'{stem}: invalid concurrency or dispatch')
            if 'experimental MCG output-head GEMM failed' in log or data['tokens_per_second'] <= 0:
                raise ValueError(f'{stem}: fallback or invalid rate')
            rows[mode]=data; rates[mode].append(data['tokens_per_second'])
            print(f"RUN {i} {mode} aggregate_tps={data['tokens_per_second']:.3f} "
                  f"peak_mib={data['peak_mib']} retained_mib={data['retained_mib']}")
        print(f"COMPARE {i} mismatches={mismatches(rows['baseline']['results'],rows['mcg-head']['results'])}")
    a,b=statistics.mean(rates['baseline']),statistics.mean(rates['mcg-head'])
    print(f'MEAN baseline={a:.3f} candidate={b:.3f} ratio={b/a:.4f}')


if __name__ == '__main__':
    main()
