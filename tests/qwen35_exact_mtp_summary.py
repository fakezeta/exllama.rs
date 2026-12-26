#!/usr/bin/env python3
"""Summarize exact-head A/B on an explicitly identified MTP checkpoint."""
import argparse
import json
from pathlib import Path
import re
import statistics


def first_differences(a,b):
    if len(a)!=len(b):
        raise ValueError('request counts differ')
    out=[]
    for i,(x,y) in enumerate(zip(a,b)):
        left,right=x['ids'],y['ids']
        if left!=right:
            index=next((j for j,(u,v) in enumerate(zip(left,right)) if u!=v),min(len(left),len(right)))
            out.append((i,'ids',index))
        elif x['reason']!=y['reason']:
            out.append((i,'reason',None))
        elif x['logprobs']!=y['logprobs']:
            entries=zip(x['logprobs'],y['logprobs'])
            index=next((j for j,(u,v) in enumerate(entries) if u!=v),min(len(x['logprobs']),len(y['logprobs'])))
            out.append((i,'logprobs',index))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--repeats',type=int,default=2)
    p.add_argument('--prompts',type=int,default=12)
    args=p.parse_args()
    rates={'baseline':[],'exact-head':[]}
    for i in range(args.repeats):
        rows={}
        for mode in rates:
            stem=args.root/f'2B-{mode}-{i}'
            data=json.loads(stem.with_suffix('.json').read_text(encoding='utf-8'))
            log=stem.with_suffix('.log').read_text(encoding='utf-8',errors='replace')
            timings=[float(x) for x in re.findall(r'\[done\].*?\(([\d.]+) tok/s\)',log)]
            stats=[tuple(map(int,x)) for x in re.findall(r'\[mtp\] accepted (\d+)/(\d+) draft tokens, (\d+) target batches, (\d+) cooldown steps',log)]
            dispatch='MCG exact output-head dispatched' in log
            if (not data['mtp'] or data['mtp_verification']!='packed' or data['mtp_wddm_bypass']
                or len(data['results'])!=args.prompts or len(timings)!=args.prompts+1 or len(stats)!=args.prompts+1
                or '[init] MTP enabled on GPU' not in log or 'packed verification admitted' not in log
                or 'packed verification deferred' in log or 'WDDM protection disabled' in log
                or dispatch != (mode=='exact-head') or 'MCG exact output-head failed' in log
                or any(proposed<=0 or batches<=0 for _,proposed,batches,_ in stats)
                or not data['memory_samples']):
                raise ValueError(f'{stem}: MTP workload or dispatch was not confirmed')
            rates[mode].extend(timings[1:]); rows[mode]=data
            accepted=sum(s[0] for s in stats[1:]); proposed=sum(s[1] for s in stats[1:]); batches=sum(s[2] for s in stats[1:])
            print(f"RUN {i} {mode} mean_tps={statistics.mean(timings[1:]):.3f} gpu_peak_mib={data['peak_mib']} "
                  f'accepted={accepted}/{proposed} target_batches={batches}')
        if rows['baseline'].get('temperature')!=rows['exact-head'].get('temperature'):
            raise ValueError('mismatched temperature')
        diff=first_differences(rows['baseline']['results'],rows['exact-head']['results'])
        print(f'COMPARE {i} differences={diff}')
    a,b=statistics.mean(rates['baseline']),statistics.mean(rates['exact-head'])
    print(f'MEAN baseline={a:.3f} candidate={b:.3f} ratio={b/a:.4f}')


if __name__ == '__main__':
    main()
