#!/usr/bin/env python3
"""Summarize opt-in MCG-head serving A/B, validating actual dispatch."""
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
    captured={mode:[] for mode in ('baseline','mcg-head')}
    rates={mode:[] for mode in captured}
    for i in range(args.repeats):
        for mode in captured:
            stem=args.root/f'2B-{mode}-{i}'
            data=json.loads(stem.with_suffix('.json').read_text(encoding='utf-8'))
            log=stem.with_suffix('.log').read_text(encoding='utf-8',errors='replace')
            timings=[float(x) for x in re.findall(r'\[done\].*?\(([\d.]+) tok/s\)',log)]
            dispatched='experimental MCG 6-bpw output-head GEMM dispatched' in log
            if len(data['results'])!=3 or len(timings)!=4 or data['mtp'] or dispatched != (mode=='mcg-head'):
                raise ValueError(f'{stem}: invalid workload or dispatch')
            if 'experimental MCG output-head GEMM failed' in log:
                raise ValueError(f'{stem}: candidate fell back')
            if not data['memory_samples'] or data['host_sampled_peak'] is None:
                raise ValueError(f'{stem}: missing sampled memory')
            captured[mode].append(data['results']); rates[mode].extend(timings[1:])
            peak=data['host_sampled_peak']
            print(f"RUN {i} {mode} rates={timings[1:]} gpu_peak_mib={data['peak_mib']} "
                  f"host_working_mib={peak['working_set']/1048576:.1f} host_private_mib={peak['private']/1048576:.1f}")
        print(f"COMPARE {i} mismatches={mismatches(captured['baseline'][i],captured['mcg-head'][i])}")
    a,b=statistics.mean(rates['baseline']),statistics.mean(rates['mcg-head'])
    print(f'MEAN baseline={a:.3f} candidate={b:.3f} ratio={b/a:.4f}')


if __name__ == '__main__':
    main()
