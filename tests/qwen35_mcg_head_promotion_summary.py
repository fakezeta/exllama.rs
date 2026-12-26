#!/usr/bin/env python3
"""Summarize multi-prompt MCG-head serving A/B without masking ID drift."""
import argparse
import json
from pathlib import Path
import re
import statistics


def first_difference(a, b, temperature=0):
    left, right = a['ids'], b['ids']
    if left == right:
        return None if a['reason'] == b['reason'] else {'kind':'finish_reason', 'baseline':a['reason'], 'candidate':b['reason']}
    index = next((i for i, (x, y) in enumerate(zip(left, right)) if x != y), min(len(left), len(right)))
    if index >= min(len(left), len(right)):
        return {'index':index, 'kind':'length', 'lengths':[len(left),len(right)]}
    entry = a['logprobs'][index]
    top = entry['top_logprobs']
    runner = next((x for x in top if x['token_id'] == right[index]), None)
    lead = None if runner is None else entry['logprob'] - runner['logprob']
    return {'index':index, 'baseline_id':left[index], 'candidate_id':right[index],
            'baseline_logprob_lead':lead, 'kind':'sampling' if temperature else 'unknown' if lead is None else 'near' if lead <= 0.05 else 'separated'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--repeats',type=int,default=2)
    p.add_argument('--prompts',type=int,default=12)
    p.add_argument('--candidate',choices=('mcg-head','exact-head'),default='mcg-head')
    args=p.parse_args()
    rates={'baseline':[],args.candidate:[]}
    for i in range(args.repeats):
        rows={}
        for mode in rates:
            stem=args.root/f'2B-{mode}-{i}'
            data=json.loads(stem.with_suffix('.json').read_text(encoding='utf-8'))
            log=stem.with_suffix('.log').read_text(encoding='utf-8',errors='replace')
            durations=[float(x) for x in re.findall(r'\[done\].*?\(([\d.]+) tok/s\)',log)]
            marker=('experimental MCG 6-bpw output-head GEMM dispatched' if args.candidate=='mcg-head'
                    else 'MCG exact output-head dispatched') in log
            if len(data['results']) != args.prompts or len(durations) != args.prompts+1 or data['mtp'] or marker != (mode==args.candidate):
                raise ValueError(f'{stem}: invalid workload or dispatch')
            if ('experimental MCG output-head GEMM failed' in log or 'MCG exact output-head failed' in log or not data['memory_samples']):
                raise ValueError(f'{stem}: fallback or missing memory')
            rates[mode].extend(durations[1:]); rows[mode]=data
            print(f"RUN {i} {mode} mean_tps={statistics.mean(durations[1:]):.3f} gpu_peak_mib={data['peak_mib']} "
                  f"host_private_mib={data['host_sampled_peak']['private']/1048576:.1f}")
        temperature=rows['baseline'].get('temperature',0)
        if temperature != rows[args.candidate].get('temperature',0):
            raise ValueError('mismatched temperatures')
        diffs=[(j,d) for j,(a,b) in enumerate(zip(rows['baseline']['results'],rows[args.candidate]['results'])) if (d:=first_difference(a,b,temperature)) is not None]
        print(f'COMPARE {i} mismatch_count={len(diffs)} details={diffs}')
    a,b=statistics.mean(rates['baseline']),statistics.mean(rates[args.candidate])
    print(f'MEAN baseline={a:.3f} candidate={b:.3f} ratio={b/a:.4f}')


if __name__ == '__main__':
    main()
