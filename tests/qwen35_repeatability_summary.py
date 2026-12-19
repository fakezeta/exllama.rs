#!/usr/bin/env python3
"""Separate within-process and fresh-process 27B serving variation.

Usage: python qwen35_repeatability_summary.py ARTIFACT_DIR PROMPT_COUNT
Reads 27B-baseline-[0-9].json written by qwen35_import_serving_ab.py with
MATCHED_REQUEST_REPEATS > 1. Results are ordered by request repeat, then prompt.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

if len(sys.argv) not in (2,3):
    raise SystemExit('usage: qwen35_repeatability_summary.py ARTIFACT_DIR [PROMPT_COUNT]')
root=Path(sys.argv[1]);stride=int(sys.argv[2]) if len(sys.argv)==3 else 1
if stride<1:raise SystemExit('PROMPT_COUNT must be positive')
paths=sorted(root.glob('27B-baseline-[0-9].json'))
if not paths:raise SystemExit('no baseline JSON artifacts')
records=[]
for path in paths:
    data=json.loads(path.read_text());rows=data['results']
    if len(rows)%stride:raise ValueError(f'{path}: result count is not divisible by prompt count')
    records.append((path,rows))
    print('PROCESS',path.name,'requests',len(rows))
    for prompt in range(stride):
        selected=rows[prompt::stride]
        ids=[tuple(row['ids']) for row in selected]
        entries=[json.dumps(row['logprobs'],separators=(',',':'),sort_keys=True) for row in selected]
        print(' prompt',prompt,'within_process_unique_ids',len(set(ids)),
              'unique_logprob_entries',len(set(entries)))
for prompt in range(stride):
    selected=[(path,rows[prompt::stride]) for path,rows in records]
    flat=[(path,i,row) for path,rows in selected for i,row in enumerate(rows)]
    ids=[tuple(row['ids']) for _,_,row in flat]
    entries=[json.dumps(row['logprobs'],separators=(',',':'),sort_keys=True) for _,_,row in flat]
    digests=[hashlib.sha256(json.dumps(row,separators=(',',':')).encode()).hexdigest()[:12] for row in ids]
    print('PROMPT',prompt,'fresh_process_runs',len(flat),'unique_ids',len(set(ids)),
          'unique_logprob_entries',len(set(entries)),'completion_digest_counts',dict(Counter(digests)))
    first=flat[0][2]
    for path,i,row in flat[1:]:
        if row['ids']==first['ids']:continue
        common=min(len(first['ids']),len(row['ids']))
        pos=next((j for j in range(common) if first['ids'][j]!=row['ids'][j]),common)
        print(' first_difference',path.name,'request_repeat',i,'position',pos,
              'lengths',len(first['ids']),len(row['ids']))
        for label,item in [('first',first),('different',row)]:
            if pos<len(item['logprobs']):
                print('  ',label,item['logprobs'][pos])
        break
