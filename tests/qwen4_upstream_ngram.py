#!/usr/bin/env python3
"""Generate synthetic Qwen4 PLE row oracle with the pinned upstream codec.

Usage: python tests/qwen4_upstream_ngram.py OUTPUT_JSON
"""
import json
import sys
import torch
from exllamav3.modules.quant.exl3_lib.ngram_codec import dequant_rows, mul1_codebook

if len(sys.argv) != 2:
    raise SystemExit("usage: qwen4_upstream_ngram.py OUTPUT_JSON")
words = [0x3800] + [((i * 7919) ^ (i << 9) ^ 0xA507) & 0xFFFF for i in range(32)]
bias = [((i % 17) - 8) / 64 for i in range(128)]
packed = torch.tensor(words, dtype=torch.uint16).view(torch.int16).reshape(1, -1)
y = dequant_rows(packed, 4, mul1_codebook('cpu'), bias=torch.tensor([bias])).reshape(-1)
with open(sys.argv[1], 'w') as f:
    json.dump({'bits': 4, 'words': words, 'bias': bias, 'output': y.tolist()}, f, allow_nan=False)
print('FIXTURE_COMPLETE', sys.argv[1])
