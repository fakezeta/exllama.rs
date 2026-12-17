#!/usr/bin/env python3
"""Generate synthetic Qwen4 PLE row oracle with the pinned upstream codec.

Usage: python tests/qwen4_upstream_ngram.py OUTPUT_JSON
"""
import json
import sys
import torch
from exllamav3.modules.quant.exl3_lib.ngram_codec import dequant_rows, mul1_codebook

if len(sys.argv) not in (2, 3):
    raise SystemExit("usage: qwen4_upstream_ngram.py OUTPUT_JSON [CHECKPOINT]")
if len(sys.argv) == 3:
    from pathlib import Path
    from safetensors import safe_open
    key = 'model.language_model.layers.1.ple.ple_embedding.ngram_embedding'
    with safe_open(Path(sys.argv[2]) / 'ngram_embedding.safetensors', framework='pt', device='cpu') as shard:
        words = shard.get_slice(key + '.shard_0.trellis')[0:1].view(torch.uint16).flatten().tolist()
        bias = shard.get_tensor(key + '.head_bias')[0].float().tolist()
else:
    words = [0x3800] + [((i * 7919) ^ (i << 9) ^ 0xA507) & 0xFFFF for i in range(32)]
    bias = [((i % 17) - 8) / 64 for i in range(128)]
packed = torch.tensor(words, dtype=torch.uint16).view(torch.int16).reshape(1, -1)
y = dequant_rows(packed, 4, mul1_codebook('cpu'), bias=torch.tensor([bias])).reshape(-1)
with open(sys.argv[1], 'w') as f:
    json.dump({'bits': 4, 'words': words, 'bias': bias, 'output': y.tolist()}, f, allow_nan=False)
print('FIXTURE_COMPLETE', sys.argv[1])
