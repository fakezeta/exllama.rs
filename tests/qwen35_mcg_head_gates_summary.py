#!/usr/bin/env python3
"""Summarize long-context and grouped-decode MCG-head screening gates."""
import argparse
import json
from pathlib import Path
import re
import statistics
from qwen35_mtp_combo_summary import mismatches


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--repeats',type=int,default=2)
    args=parser.parse_args()
    for gate in ('long','grouped'):
        rates={'baseline':[],'mcg-head':[]}
        for i in range(args.repeats):
            rows={}
            for mode in rates:
                stem=args.root/gate/f'2B-{mode}-{i}'
                data=json.loads(stem.with_suffix('.json').read_text(encoding='utf-8'))
                log=stem.with_suffix('.log').read_text(encoding='utf-8',errors='replace')
                dispatch='experimental MCG 6-bpw output-head GEMM dispatched' in log
                if dispatch != (mode=='mcg-head') or 'experimental MCG output-head GEMM failed' in log:
                    raise ValueError(f'{stem}: unexpected dispatch')
                if gate=='long':
                    timings=[float(x) for x in re.findall(r'\[done\].*?\(([\d.]+) tok/s\)',log)]
                    if len(data['results'])!=1 or len(timings)!=2 or data['mtp'] or data['results'][0]['usage']['prompt_tokens']<1000:
                        raise ValueError(f'{stem}: invalid long workload')
                    rate=timings[1]
                else:
                    if len(data['results'])!=2 or not data['grouped_requested'] or '[batch] completed grouped decode lanes=2' not in log:
                        raise ValueError(f'{stem}: grouped decode not confirmed')
                    rate=data['tokens_per_second']
                rows[mode]=data; rates[mode].append(rate)
                print(f"RUN {gate} {i} {mode} tps={rate:.3f} sampled_gpu_peak_mib={data['peak_mib']}")
            print(f"COMPARE {gate} {i} mismatches={mismatches(rows['baseline']['results'],rows['mcg-head']['results'])}")
        a,b=statistics.mean(rates['baseline']),statistics.mean(rates['mcg-head'])
        print(f'MEAN {gate} baseline={a:.3f} candidate={b:.3f} ratio={b/a:.4f}')


if __name__ == '__main__':
    main()
