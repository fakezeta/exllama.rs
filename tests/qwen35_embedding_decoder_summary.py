#!/usr/bin/env python3
"""Summarize matched eager decoder CPU-vs-GPU embedding diagnostics."""
import json
import math
from pathlib import Path
import sys
if len(sys.argv)!=2: raise SystemExit('usage: qwen35_embedding_decoder_summary.py DIRECTORY')
root=Path(sys.argv[1])
for model in ('2B','27B'):
    for rep in (0,1):
        def load(mode):return json.loads((root/f'{model}-{mode}-{rep}.json').read_text())
        def meta(mode):return json.loads((root/f'{model}-{mode}-{rep}.meta.json').read_text())
        a,b=load('rust-eager'),load('rust-cpu-embed')
        if a['prompt']!=b['prompt'] or a['probe_index']!=b['probe_index'] or len(a['ids'])!=len(b['ids']):raise ValueError('incompatible fixture')
        diff=[x-y for x,y in zip(a['probe_logits'],b['probe_logits'])]
        if not diff or len(a['probe_logits'])!=len(b['probe_logits']):raise ValueError('missing/mismatched logits')
        mismatch=[i for i,(x,y) in enumerate(zip(a['ids'],b['ids'])) if x!=y]
        def rate(record):return len(record['step_seconds'][8:])/sum(record['step_seconds'][8:])
        def pool(record):
            snapshots=record['memory_snapshots']
            if not snapshots:return None
            return snapshots[-1]['result']
        print(model,rep,'mismatch_indices',mismatch,'max_logit',max(map(abs,diff)),
              'rms_logit',math.sqrt(sum(x*x for x in diff)/len(diff)),
              f'last56_tok_s={rate(a):.3f}/{rate(b):.3f}',
              f'prefill_s={a["prefill_s"]:.4f}/{b["prefill_s"]:.4f}',
              'peak_mib',meta('rust-eager')['sampled_peak_mib'],meta('rust-cpu-embed')['sampled_peak_mib'])
        for name,record in [('gpu',a),('cpu',b)]:
            p=pool(record)
            if p is not None:
                if 'Err' in p: print(' ',name,'pool_error',p['Err'])
                else:
                    p=p['Ok']
                    print(' ',name,'pool_used_mib',round(p['pool_used_bytes']/1048576,2),
                          'pool_reserved_mib',round(p['pool_reserved_bytes']/1048576,2),
                          'pool_used_high_mib',round(p['pool_used_high_bytes']/1048576,2))
