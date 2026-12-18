#!/usr/bin/env python3
"""Compare paired/unpaired Rust decoders against pinned upstream fixed tokens.

Usage: python qwen35_pair_decoder_summary.py PAIRED_DIR UNPAIRED_DIR
Inputs are qwen35_matched_ab.py artifacts with MATCHED_LOGITS_INDEX=6,
upstream+rust-upstream4 modes in PAIRED_DIR and rust-upstream4 in UNPAIRED_DIR.
Timing includes full-logit readback and is diagnostic, not serving throughput.
"""
import json
import math
from pathlib import Path
import sys
if len(sys.argv)!=3: raise SystemExit('usage: qwen35_pair_decoder_summary.py PAIRED_DIR UNPAIRED_DIR')
paired,unpaired=map(Path,sys.argv[1:])
def load(root,model,mode,rep): return json.loads((root/f'{model}-{mode}-{rep}.json').read_text())
def compare(name,ref,got):
    if ref['prompt']!=got['prompt'] or ref['probe_index']!=got['probe_index']:
        raise ValueError(f'{name}: incompatible input/probe')
    if len(ref['ids'])!=len(got['ids']): raise ValueError('prediction count mismatch')
    ids=[i for i,(a,b) in enumerate(zip(ref['ids'],got['ids'])) if a!=b]
    a,b=ref['probe_logits'],got['probe_logits']
    if not a or len(a)!=len(b): raise ValueError('full logits missing/mismatched')
    diff=[x-y for x,y in zip(b,a)]
    if not all(math.isfinite(x) for x in diff): raise ValueError('nonfinite logits')
    order=sorted(range(len(b)),key=b.__getitem__,reverse=True)
    t=got['step_seconds'][8:]
    print(name,'id_mismatch_count',len(ids),'indices',ids,'logit_max',max(map(abs,diff)),
          'logit_rms',math.sqrt(sum(x*x for x in diff)/len(diff)),
          'top2',order[:2],'margin',b[order[0]]-b[order[1]],
          f'last56_tok_s={len(t)/sum(t):.3f}')
for model in ('2B','27B'):
    upstream=load(paired,model,'upstream',0)
    compare(model+' upstream-repeat',upstream,load(paired,model,'upstream',1))
    for rep in (0,1):
        p=load(paired,model,'rust-upstream4',rep); u=load(unpaired,model,'rust-upstream4',rep)
        compare(f'{model} pair-{rep} vs upstream',upstream,p)
        compare(f'{model} unpaired-{rep} vs upstream',upstream,u)
        compare(f'{model} pair-{rep} vs unpaired-{rep}',u,p)
