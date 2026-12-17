#!/usr/bin/env python3
"""Generate real Qwen4 PLE lookup oracle with pinned upstream PyTorch code.

Usage: python tests/qwen4_upstream_ngram_lookup.py CHECKPOINT OUTPUT_JSON
"""
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open
from exllamav3.modules.ngram_embedding import NGramEmbedding
from exllamav3.modules.quant.exl3_lib.ngram_codec import dequant_rows, mul1_codebook

if len(sys.argv) != 3:
    raise SystemExit('usage: qwen4_upstream_ngram_lookup.py CHECKPOINT OUTPUT_JSON')
key = 'model.language_model.layers.1.ple.ple_embedding.ngram_embedding'
ids = [9419, 11, 0, 1814]
eos = 0  # Synthetic boundary to exercise segmentation, not a model config claim.
with safe_open(Path(sys.argv[1]) / 'ngram_embedding.safetensors', framework='pt', device='cpu') as shard:
    obj = object.__new__(NGramEmbedding)
    obj.boundary_id = obj.eos_token_id = eos
    obj.ngram_size = 3
    obj.heads_per_ngram = 8
    obj.layer_multipliers = shard.get_tensor(key + '.layer_multipliers')
    obj.head_vocab_sizes = shard.get_tensor(key + '.head_vocab_sizes')
    obj.head_offsets = shard.get_tensor(key + '.head_offsets')
    rows = obj.compute_ngram_ids(torch.tensor([ids]), len(ids))[0]
    bias = shard.get_tensor(key + '.head_bias').float()
    count = 0
    boundaries = []
    for i in range(128):
        part = shard.get_slice(f'{key}.shard_{i}.trellis')
        length = part.get_shape()[0]
        boundaries.append((count, count + length, part))
        count += length
    packed = []
    for row in rows.flatten().tolist():
        start, _, part = next((lo, hi, part) for lo, hi, part in boundaries if lo <= row < hi)
        packed.append(part[row-start:row-start+1])
    packed = torch.cat(packed)
    gathered_bias = bias.repeat(len(ids), 1)
    output = dequant_rows(packed, 4, mul1_codebook('cpu'), bias=gathered_bias)
    output = output.reshape(len(ids), -1).tolist()
with open(sys.argv[2], 'w') as f:
    json.dump({'ids': ids, 'eos': eos, 'rows': rows.tolist(), 'output': output}, f, allow_nan=False)
print('FIXTURE_COMPLETE', sys.argv[2], flush=True)
