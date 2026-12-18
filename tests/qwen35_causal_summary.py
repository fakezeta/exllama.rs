#!/usr/bin/env python3
"""Summarize the 27B layer-injection causal experiments (development only).

Usage: python qwen35_causal_summary.py ARTIFACT_ROOT
See IMPROVEMENT_PLAN.md for workload, controls, and limitations.
"""
import json
from pathlib import Path
import sys

if len(sys.argv) != 2:
    raise SystemExit('usage: qwen35_causal_summary.py ARTIFACT_ROOT')
root = Path(sys.argv[1])
cases = [
    ('upstream identity', 'causal2-control', 'upstream'),
    ('upstream self-injection', 'causal2-upstream-inject-self', 'upstream'),
    ('upstream gets Rust block 0', 'causal2-upstream-inject-rust', 'upstream'),
    ('upstream gets Rust attention 0', 'causal2-rust-attn', 'upstream'),
    ('upstream gets Rust MLP 0', 'causal2-rust-mlp', 'upstream'),
    ('Rust gets upstream block 0', 'causal2-rust-inject-upstream', 'rust-eager'),
    ('FP32 upstream identity', 'causal-f32head-identity', 'upstream'),
    ('FP32 upstream gets Rust block 0', 'causal-f32head-rust', 'upstream'),
    ('FP32 upstream gets Rust through block 26', 'causal-layer27-rust', 'upstream'),
    ('FP32 upstream also gets Rust attention 27', 'causal-layer27-rust-next-attn', 'upstream'),
    ('FP32 upstream also gets Rust MLP 27', 'causal-layer27-rust-next-mlp', 'upstream'),
]
for label, directory, mode in cases:
    for path in sorted((root / directory).glob(f'27B-{mode}-[0-9].json')):
        data = json.loads(path.read_text())
        logits = data['probe_logits']
        print(label, path.name, 'dtype', data.get('upstream_logits_dtypes', ['Rust F32']),
              'id', data['ids'][6], 'score198', logits[198], 'score9419', logits[9419],
              'margin(9419-198)', logits[9419] - logits[198])
