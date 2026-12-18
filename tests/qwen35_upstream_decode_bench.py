#!/usr/bin/env python3
"""Matched fixed-token direct decode benchmark, pinned ExLlamaV3 + CUDA only.

Usage: python qwen35_upstream_decode_bench.py CHECKPOINT OUTPUT_JSON
Run alongside the Rust `cuda_matched_decode_benchmark` opt-in test. Both use
FP16 recurrent state/KV, 1024 cache tokens, identical teacher-forced token
IDs and host argmax, synchronizing and transferring full logits every step.
"""
import json
import os
import re
import sys
import time
import torch
import exllamav3.modules.gated_delta_net as upstream_gdn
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
recurrent_dtype = os.environ.get('MATCHED_RECURRENT_DTYPE', 'f16')
if recurrent_dtype not in ('f16', 'f32'):
    raise SystemExit('invalid MATCHED_RECURRENT_DTYPE')
cache = Cache(model, max_num_tokens=1024, max_batch_size=1,
              recurrent_dtype=torch.float16 if recurrent_dtype == 'f16' else torch.float32)
model.load(progressbar=False, max_chunk_size=256)
prompt = [9419, 11, 1814, 0, 198, 64, 65, 66] * 4
params = {'attn_mode': 'flash_attn', 'cache': cache, 'past_len': 0, 'batch_shape': (1, 1024)}
torch.cuda.synchronize()
start = time.perf_counter()
with torch.inference_mode():
    model.prefill(input_ids=torch.tensor([prompt[:-1]], dtype=torch.long), params=params)
    states = params.get('recurrent_states')
    observed_dtypes = set()
    trace_index = int(os.environ['MATCHED_LAYER_TRACE_INDEX']) if 'MATCHED_LAYER_TRACE_INDEX' in os.environ else None
    if trace_index is not None and not 1 <= trace_index <= 64:
        raise ValueError('MATCHED_LAYER_TRACE_INDEX must be 1..=64')
    layer_trace = []
    stage_trace = []
    def step(token, pos, trace=False):
        p = {'attn_mode':'flash_attn', 'cache':cache, 'past_len':pos,
             'batch_shape':(1,1024), 'recurrent_states':states}
        patched = []
        restore_multi = None
        restore_gdn = None
        if trace:
            # Upstream sees per-instance forward patches and disables deferred
            # residual fusion for these blocks; compare traced logits as well.
            for module in model.modules:
                match = re.fullmatch(r'model\.language_model\.layers\.(\d+)', module.key or '')
                if not match:
                    continue
                index = int(match.group(1))
                original = module.forward
                def wrapper(x, params, original=original, index=index):
                    if index == 0:
                        layer_trace.append(('embedding', x.detach().float().cpu().reshape(-1).tolist()))
                    output = original(x, params)
                    layer_trace.append(('block output', output.detach().float().cpu().reshape(-1).tolist()))
                    return output
                module.forward = wrapper
                patched.append(module)
                if index == 0:
                    for component, label, capture_input in (
                        (module.attn_norm, 'layer 0 qkv input', False),
                        (module.attn, 'layer 0 attention output', False),
                        (module.mlp, 'layer 0 mlp input', True),
                        (module.mlp, 'layer 0 mlp output', False),
                    ):
                        # Wrap MLP once and capture both input and output below.
                        if label == 'layer 0 mlp output':
                            continue
                        component_forward = component.forward
                        def component_wrapper(x, *args, original=component_forward, label=label, capture_input=capture_input, **kwargs):
                            if capture_input:
                                stage_trace.append((label, x.detach().float().cpu().reshape(-1).tolist()))
                            result = original(x, *args, **kwargs)
                            out_label = 'layer 0 mlp output' if capture_input else label
                            stage_trace.append((out_label, result.detach().float().cpu().reshape(-1).tolist()))
                            return result
                        component.forward = component_wrapper
                        patched.append(component)
                    if os.environ.get('MATCHED_GDN_TRACE') == '1':
                        attn = module.attn
                        if attn.bc_split:
                            raise ValueError('MATCHED_GDN_TRACE requires EXL3_BC_GDN=0')
                        # Force separately observable projections for this one step.
                        restore_multi = (attn, getattr(attn, 'multi_qkvz', None))
                        attn.multi_qkvz = None
                        for component, label in ((attn.qkv_proj, 'layer 0 qkv output'),
                                                 (attn.z_proj, 'layer 0 z projection'),
                                                 (attn.b_proj, 'layer 0 b projection'),
                                                 (attn.a_proj, 'layer 0 a projection')):
                            original = component.forward
                            def projection_wrapper(x, *args, original=original, label=label, **kwargs):
                                result = original(x, *args, **kwargs)
                                stage_trace.append((label, result.detach().float().cpu().reshape(-1).tolist()))
                                return result
                            component.forward = projection_wrapper
                            patched.append(component)
                        original_conv = upstream_gdn.causal_conv1d_update
                        original_scan = upstream_gdn.gated_delta_rule_fn
                        restore_gdn = (original_conv, original_scan)
                        def conv_wrapper(*args, **kwargs):
                            result = original_conv(*args, **kwargs)
                            if not any(label == 'layer 0 conv output' for label, _ in stage_trace):
                                stage_trace.append(('layer 0 conv output', result.detach().float().cpu().reshape(-1).tolist()))
                            return result
                        def scan_wrapper(*args, **kwargs):
                            capture = not any(label == 'layer 0 recurrence output' for label, _ in stage_trace)
                            if capture:
                                for key, label in (('g', 'layer 0 decay gate'), ('beta', 'layer 0 beta gate')):
                                    stage_trace.append((label, kwargs[key].detach().float().cpu().reshape(-1).tolist()))
                            result = original_scan(*args, **kwargs)
                            if capture:
                                stage_trace.append(('layer 0 recurrence output', result.detach().float().cpu().reshape(-1).tolist()))
                            return result
                        upstream_gdn.causal_conv1d_update = conv_wrapper
                        upstream_gdn.gated_delta_rule_fn = scan_wrapper
        try:
            logits = model.forward(input_ids=torch.tensor([[token]],dtype=torch.long),params=p)
        finally:
            for module in patched:
                del module.forward
            if restore_multi is not None:
                restore_multi[0].multi_qkvz = restore_multi[1]
            if restore_gdn is not None:
                upstream_gdn.causal_conv1d_update, upstream_gdn.gated_delta_rule_fn = restore_gdn
        observed_dtypes.add(str(logits.dtype))
        return logits.float().cpu().reshape(-1)
    logits = step(prompt[-1],len(prompt)-1)
    probe_index = int(os.environ['MATCHED_LOGITS_INDEX']) if 'MATCHED_LOGITS_INDEX' in os.environ else None
    probe_logits = logits.tolist() if probe_index == 0 else None
    token = int(logits.argmax())
    prefill_s = time.perf_counter() - start
    start = time.perf_counter()
    ids=[]
    step_seconds=[]
    for i in range(64):
        step_start = time.perf_counter()
        ids.append(token)
        logits = step(prompt[i % 8],len(prompt)+i, trace=trace_index == i + 1)
        if probe_index == i + 1:
            probe_logits = logits.tolist()
        token = int(logits.argmax())
        step_seconds.append(time.perf_counter() - step_start)
    elapsed = time.perf_counter() - start
if states:
    for state in states:
        state.free()
with open(out,'w') as f:
    json.dump({'prompt':prompt,'ids':ids,'prefill_s':prefill_s,'decode_s':elapsed,'decode_tokens':64,'step_seconds':step_seconds,'probe_index':probe_index,'probe_logits':probe_logits,'upstream_logits_dtypes':sorted(observed_dtypes),'recurrent_dtype':recurrent_dtype,'layer_trace_index':trace_index,'layer_trace':layer_trace if trace_index is not None else None,'stage_trace':stage_trace if trace_index is not None else None}, f)
print(f'MATCHED_DECODE elapsed={elapsed:.6f} tok_per_s={64/elapsed:.3f}',flush=True)
