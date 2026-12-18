#!/usr/bin/env python3
"""Matched fixed-token direct decode benchmark, pinned ExLlamaV3 + CUDA only.

Usage: python qwen35_upstream_decode_bench.py CHECKPOINT OUTPUT_JSON
Run alongside the Rust `cuda_matched_decode_benchmark` opt-in test. Both use
FP16 recurrent state/KV, 1024 cache tokens, identical teacher-forced token
IDs and host argmax, synchronizing and transferring full logits every step.
"""
import json
import sys
import time
import torch
from exllamav3 import Model, Cache
from exllamav3.architecture.qwen3_5 import Qwen3_5VLBaseConfig, Qwen3_5VLModel

if len(sys.argv) != 3:
    raise SystemExit('usage: qwen35_upstream_decode_bench.py CHECKPOINT OUTPUT_JSON')
path, out = sys.argv[1:]
# Text-only benchmark: avoid requiring a vision preprocessor for these
# text-only converted shards, while keeping upstream's VL text key prefix.
class TextOnlyQwen35Config(Qwen3_5VLBaseConfig):
    arch_string = 'Qwen3_5ForConditionalGeneration'
config = TextOnlyQwen35Config(path, text_model=Qwen3_5VLModel)
model = Model.from_config(config)
cache = Cache(model, max_num_tokens=1024, max_batch_size=1, recurrent_dtype=torch.float16)
model.load(progressbar=False, max_chunk_size=256)
prompt = [9419, 11, 1814, 0, 198, 64, 65, 66] * 4
params = {'attn_mode': 'flash_attn', 'cache': cache, 'past_len': 0, 'batch_shape': (1, 1024)}
torch.cuda.synchronize()
start = time.perf_counter()
with torch.inference_mode():
    model.prefill(input_ids=torch.tensor([prompt[:-1]], dtype=torch.long), params=params)
    states = params.get('recurrent_states')
    def step(token, pos):
        p = {'attn_mode':'flash_attn', 'cache':cache, 'past_len':pos,
             'batch_shape':(1,1024), 'recurrent_states':states}
        return model.forward(input_ids=torch.tensor([[token]],dtype=torch.long),params=p).float().cpu().reshape(-1)
    logits = step(prompt[-1],len(prompt)-1)
    token = int(logits.argmax())
    prefill_s = time.perf_counter() - start
    start = time.perf_counter()
    ids=[]
    step_seconds=[]
    for i in range(64):
        step_start = time.perf_counter()
        ids.append(token)
        logits = step(prompt[i % 8],len(prompt)+i)
        token = int(logits.argmax())
        step_seconds.append(time.perf_counter() - step_start)
    elapsed = time.perf_counter() - start
if states:
    for state in states:
        state.free()
with open(out,'w') as f:
    json.dump({'prompt':prompt,'ids':ids,'prefill_s':prefill_s,'decode_s':elapsed,'decode_tokens':64,'step_seconds':step_seconds}, f)
print(f'MATCHED_DECODE elapsed={elapsed:.6f} tok_per_s={64/elapsed:.3f}',flush=True)
