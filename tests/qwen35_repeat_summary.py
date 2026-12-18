#!/usr/bin/env python3
"""Summarize repeated serving completions without making a parity claim."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

if len(sys.argv) not in (2, 3):
    raise SystemExit('usage: qwen35_repeat_summary.py ARTIFACT_DIRECTORY [PROMPT_COUNT]')
root = Path(sys.argv[1])
stride = int(sys.argv[2]) if len(sys.argv) == 3 else 1
if stride < 1:
    raise SystemExit('PROMPT_COUNT must be positive')
for mode in ('baseline', 'import-s4'):
    global_counts = [Counter() for _ in range(stride)]
    global_rows = [[] for _ in range(stride)]
    for path in sorted(root.glob(f'27B-{mode}-[0-9].json')):
        data = json.loads(path.read_text())
        rows = data['results']
        digests = [hashlib.sha256(json.dumps(row['ids'], separators=(',',':')).encode()).hexdigest()[:12] for row in rows]
        for i, digest in enumerate(digests):
            global_counts[i % stride][digest] += 1
            global_rows[i % stride].append((digest, rows[i]))
        details = []
        for row in rows:
            if len(row['logprobs']) > 37:
                item = row['logprobs'][37]
                details.append((item['token_id'], [(x['token_id'],x['logprob']) for x in item['top_logprobs'][:2]]))
        by_prompt = [dict(Counter(digests[i::stride])) for i in range(stride)]
        print(mode, path.name, 'digests-by-prompt', by_prompt, 'position37', details if stride == 1 else 'omitted')
    print(mode, 'all-by-prompt', [dict(c) for c in global_counts])
    for prompt, rows in enumerate(global_rows):
        if not rows:
            continue
        first_digest, first = rows[0]
        for digest, row in rows[1:]:
            if digest == first_digest:
                continue
            pos = next((i for i, (a, b) in enumerate(zip(first['ids'], row['ids'])) if a != b), None)
            if pos is None:
                print(mode, 'prompt', prompt, 'different lengths', len(first['ids']), len(row['ids']))
                break
            print(mode, 'prompt', prompt, 'first_difference', pos,
                  'a', first['logprobs'][pos]['top_logprobs'][:2],
                  'b', row['logprobs'][pos]['top_logprobs'][:2])
            break
