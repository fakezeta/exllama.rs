#!/usr/bin/env python3
"""Matched fixed-token direct decode benchmark, pinned ExLlamaV3 + CUDA only.

Usage: python qwen35_upstream_decode_bench.py CHECKPOINT OUTPUT_JSON
Run alongside the Rust `cuda_matched_decode_benchmark` opt-in test. Both use
FP16 recurrent state/KV, 1024 cache tokens, identical teacher-forced token
IDs and host argmax, synchronizing and transferring full logits every step.
"""
import ctypes
import json
import os
from pathlib import Path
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
if os.environ.get('MATCHED_UPSTREAM_LOGITS_F32') == '1':
    head = model.modules[model.logit_layer_idx]
    if not hasattr(head.inner, 'default_out_dtype'):
        raise ValueError('head does not support diagnostic FP32 logits')
    head.inner.default_out_dtype = torch.float32
prompt = [9419, 11, 1814, 0, 198, 64, 65, 66] * 4
profile = os.environ.get('MATCHED_DECODE_PROFILE') == '1'
event_profile = os.environ.get('MATCHED_GPU_EVENT_PROFILE') == '1'
kernel_trace = os.environ.get('MATCHED_KERNEL_TRACE') == '1'
cupti_dll = os.environ.get('MATCHED_CUPTI_DLL')
cupti = None
if cupti_dll:
    cupti_output = Path(os.environ['MATCHED_CUPTI_OUTPUT'])
    if cupti_output.exists():
        raise ValueError('CUPTI output already exists')
    if os.name == 'nt':
        # Python's DLL loader does not reliably search PATH for dependencies.
        cupti_dependency_dir = os.add_dll_directory(os.environ['MATCHED_CUPTI_DEPENDENCIES'])
    cupti = ctypes.CDLL(cupti_dll)
    cupti.cupti_probe_start.argtypes = [ctypes.c_char_p]
    cupti.cupti_probe_start.restype = ctypes.c_int
    cupti.cupti_probe_stop.argtypes = []
    cupti.cupti_probe_stop.restype = ctypes.c_int
if sum((profile, event_profile, kernel_trace, cupti is not None)) > 1:
    raise ValueError('choose one profiler')
if (profile or event_profile or kernel_trace or cupti is not None) and (os.environ.get('MATCHED_LAYER_TRACE_INDEX') or os.environ.get('MATCHED_INJECT_MODE')):
    raise ValueError('profile cannot be combined with tracing or injection')
profile_active = [False]
profile_stats = {'gdn':[0,0.0], 'attention':[0,0.0], 'mlp':[0,0.0]}
event_stats = {'gdn':[0,0.0], 'attention':[0,0.0], 'mlp':[0,0.0]}
pending_events = []
profile_patched = []
if profile or event_profile:
    for block in model.modules:
        if not re.fullmatch(r'model\.language_model\.layers\.(\d+)', block.key or ''):
            continue
        attention_phase = 'gdn' if type(block.attn).__name__ == 'GatedDeltaNet' else 'attention'
        components = [(block.attn, attention_phase), (block.mlp, 'mlp')]
        if event_profile:
            # Include the upstream pre-attention and post-attention norms so
            # boundaries are closer to Rust's grouped spans. Residual adds
            # may still be deferred/fused differently.
            if block.attn_norm is not None:
                components.append((block.attn_norm, attention_phase))
            if block.mlp_norm is not None:
                components.append((block.mlp_norm, 'mlp'))
        for component, phase in components:
            original = component.forward
            def profile_wrapper(x, *args, original=original, phase=phase, **kwargs):
                if not profile_active[0]:
                    return original(x, *args, **kwargs)
                if event_profile:
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    result = original(x, *args, **kwargs)
                    end.record()
                    pending_events.append((phase, start, end))
                    return result
                torch.cuda.synchronize()
                t = time.perf_counter()
                result = original(x, *args, **kwargs)
                torch.cuda.synchronize()
                profile_stats[phase][0] += 1
                profile_stats[phase][1] += time.perf_counter() - t
                return result
            component.forward = profile_wrapper
            profile_patched.append(component)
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
    inject_mode = os.environ.get('MATCHED_INJECT_MODE')
    inject_layer = int(os.environ.get('MATCHED_INJECT_LAYER', '0'))
    inject_index = int(os.environ.get('MATCHED_INJECT_INDEX', '6'))
    injection = None
    if inject_mode:
        valid_modes = ('identity', 'rust', 'rust-attn', 'rust-mlp', 'rust-both',
                       'rust-next-attn', 'rust-next-mlp', 'rust-next-both',
                       'gdn-control', 'gdn-bc-control', 'gdn-multi-control', 'gdn-qkv', 'gdn-conv', 'gdn-recurrence')
        if inject_mode not in valid_modes:
            raise ValueError('unsupported MATCHED_INJECT_MODE')
        if inject_mode not in ('identity', 'gdn-control', 'gdn-bc-control', 'gdn-multi-control'):
            recorded = json.loads(Path(os.environ['MATCHED_INJECT_SOURCE']).read_text())
            if recorded['layer_trace_index'] != inject_index or recorded['prompt'] != prompt or recorded['recurrent_dtype'] != recurrent_dtype:
                raise ValueError('injection trace workload or precision mismatch')
            if inject_mode == 'rust' or inject_mode.startswith('rust-next-'):
                trace_rows = recorded['layer_trace']
                if trace_rows[inject_layer + 1][0] != 'block output':
                    raise ValueError('injection source is not a block output')
                if inject_mode.startswith('rust-next-'):
                    if recorded['stage_layer'] != inject_layer + 1:
                        raise ValueError('next-stage trace layer mismatch')
                    stages = dict(recorded['stage_trace'])
                    injection = {'block': trace_rows[inject_layer + 1][1],
                                 'attn': stages['selected attention output'],
                                 'mlp': stages['selected mlp output']}
                else:
                    injection = trace_rows[inject_layer + 1][1]
            else:
                if inject_layer != 0:
                    raise ValueError('component injection is implemented only for layer 0')
                stages = dict(recorded['stage_trace'])
                if inject_mode.startswith('gdn-'):
                    injection = stages
                else:
                    injection = {'attn': stages['layer 0 attention output'], 'mlp': stages['layer 0 mlp output']}
    def step(token, pos, trace=False, inject=False):
        p = {'attn_mode':'flash_attn', 'cache':cache, 'past_len':pos,
             'batch_shape':(1,1024), 'recurrent_states':states}
        patched = []
        restore_multi = None
        restore_gdn = None
        restore_inject_gdn = None
        restore_inject_functions = None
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
        if inject:
            selected = [m for m in model.modules if m.key == f'model.language_model.layers.{inject_layer}']
            if len(selected) != 1:
                raise ValueError('injection block not found or duplicated')
            component = selected[0]
            original = component.forward
            def injection_wrapper(x, params):
                result = original(x, params)
                if inject_mode != 'rust' and not inject_mode.startswith('rust-next-'):
                    return result
                values = injection['block'] if inject_mode.startswith('rust-next-') else injection
                replacement = torch.tensor(values, dtype=result.dtype, device=result.device)
                if replacement.numel() != result.numel():
                    raise ValueError('injection shape mismatch')
                return replacement.reshape(result.shape)
            component.forward = injection_wrapper
            patched.append(component)
            if inject_mode in ('rust-attn', 'rust-mlp', 'rust-both'):
                for key in ('attn', 'mlp'):
                    if inject_mode != 'rust-both' and inject_mode != 'rust-' + key:
                        continue
                    submodule = getattr(component, key)
                    original_submodule = submodule.forward
                    def replacement_wrapper(x, *args, original=original_submodule, key=key, **kwargs):
                        result = original(x, *args, **kwargs)
                        replacement = torch.tensor(injection[key], dtype=result.dtype, device=result.device)
                        if replacement.numel() != result.numel():
                            raise ValueError('component injection shape mismatch')
                        return replacement.reshape(result.shape)
                    submodule.forward = replacement_wrapper
                    patched.append(submodule)
            if inject_mode.startswith('rust-next-'):
                next_blocks = [m for m in model.modules if m.key == f'model.language_model.layers.{inject_layer + 1}']
                if len(next_blocks) != 1:
                    raise ValueError('next block not found or duplicated')
                for key in ('attn', 'mlp'):
                    if inject_mode != 'rust-next-both' and inject_mode != 'rust-next-' + key:
                        continue
                    submodule = getattr(next_blocks[0], key)
                    original_submodule = submodule.forward
                    def next_wrapper(x, *args, original=original_submodule, key=key, **kwargs):
                        result = original(x, *args, **kwargs)
                        replacement = torch.tensor(injection[key], dtype=result.dtype, device=result.device)
                        if replacement.numel() != result.numel():
                            raise ValueError('next-component injection shape mismatch')
                        return replacement.reshape(result.shape)
                    submodule.forward = next_wrapper
                    patched.append(submodule)
            if inject_mode.startswith('gdn-'):
                if inject_layer != 0:
                    raise ValueError('GDN injection is implemented only for layer 0')
                gdn = component.attn
                restore_inject_gdn = (gdn, gdn.bc_split, getattr(gdn, 'multi_qkvz', None))
                if inject_mode != 'gdn-multi-control':
                    gdn.bc_split = False
                if inject_mode != 'gdn-bc-control':
                    gdn.multi_qkvz = None
                if inject_mode == 'gdn-qkv':
                    submodule = gdn.qkv_proj
                    original_submodule = submodule.forward
                    def qkv_wrapper(x, *args, **kwargs):
                        result = original_submodule(x, *args, **kwargs)
                        replacement = torch.tensor(injection['layer 0 qkv output'], dtype=result.dtype, device=result.device)
                        return replacement.reshape(result.shape)
                    submodule.forward = qkv_wrapper
                    patched.append(submodule)
                if inject_mode in ('gdn-conv', 'gdn-recurrence'):
                    old_conv = upstream_gdn.causal_conv1d_update
                    old_scan = upstream_gdn.gated_delta_rule_fn
                    restore_inject_functions = (old_conv, old_scan)
                    injected = [False]
                    def conv_inject(*args, **kwargs):
                        result = old_conv(*args, **kwargs)
                        if inject_mode == 'gdn-conv' and not injected[0]:
                            injected[0] = True
                            return torch.tensor(injection['layer 0 conv output'], dtype=result.dtype, device=result.device).reshape(result.shape)
                        return result
                    def scan_inject(*args, **kwargs):
                        result = old_scan(*args, **kwargs)
                        if inject_mode == 'gdn-recurrence' and not injected[0]:
                            injected[0] = True
                            return torch.tensor(injection['layer 0 recurrence output'], dtype=result.dtype, device=result.device).reshape(result.shape)
                        return result
                    upstream_gdn.causal_conv1d_update = conv_inject
                    upstream_gdn.gated_delta_rule_fn = scan_inject
        try:
            logits = model.forward(input_ids=torch.tensor([[token]],dtype=torch.long),params=p)
        finally:
            for module in patched:
                del module.forward
            if restore_multi is not None:
                restore_multi[0].multi_qkvz = restore_multi[1]
            if restore_gdn is not None:
                upstream_gdn.causal_conv1d_update, upstream_gdn.gated_delta_rule_fn = restore_gdn
            if restore_inject_functions is not None:
                upstream_gdn.causal_conv1d_update, upstream_gdn.gated_delta_rule_fn = restore_inject_functions
            if restore_inject_gdn is not None:
                restore_inject_gdn[0].bc_split = restore_inject_gdn[1]
                restore_inject_gdn[0].multi_qkvz = restore_inject_gdn[2]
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
    kernel_profiler = None
    kernel_summary = None
    for i in range(64):
        if cupti is not None and i == 8:
            if cupti.cupti_probe_start(os.fsencode(cupti_output)) != 0:
                raise RuntimeError('CUPTI start failed')
        if kernel_trace and i == 8:
            kernel_profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
            kernel_profiler.start()
        if (profile or event_profile) and i == 8:
            profile_active[0] = True
        step_start = time.perf_counter()
        ids.append(token)
        logits = step(prompt[i % 8],len(prompt)+i, trace=trace_index == i + 1,
                      inject=inject_mode is not None and inject_index == i + 1)
        if probe_index == i + 1:
            probe_logits = logits.tolist()
        token = int(logits.argmax())
        if event_profile:
            # The full-logit .cpu() above has synchronized this token.
            for phase, begin, end in pending_events:
                event_stats[phase][0] += 1
                event_stats[phase][1] += begin.elapsed_time(end)
            pending_events.clear()
        step_seconds.append(time.perf_counter() - step_start)
        if cupti is not None and i == 15:
            if cupti.cupti_probe_stop() != 0:
                raise RuntimeError('CUPTI stop or record collection failed')
        if kernel_trace and i == 15:
            kernel_profiler.stop()
            summary = {}
            for event in kernel_profiler.events():
                if str(event.device_type).endswith('CUDA'):
                    row = summary.setdefault(event.name, [0, 0.0])
                    row[0] += 1
                    row[1] += event.time_range.elapsed_us()
            kernel_summary = sorted(((name,count,us) for name,(count,us) in summary.items()), key=lambda x:x[2], reverse=True)
    elapsed = time.perf_counter() - start
for component in profile_patched:
    del component.forward
if states:
    for state in states:
        state.free()
with open(out,'w') as f:
    json.dump({'prompt':prompt,'ids':ids,'prefill_s':prefill_s,'decode_s':elapsed,'decode_tokens':64,'step_seconds':step_seconds,'probe_index':probe_index,'probe_logits':probe_logits,'upstream_logits_dtypes':sorted(observed_dtypes),'recurrent_dtype':recurrent_dtype,'layer_trace_index':trace_index,'layer_trace':layer_trace if trace_index is not None else None,'stage_trace':stage_trace if trace_index is not None else None,'injection_mode':inject_mode,'injection_layer':inject_layer if inject_mode else None,'decode_profile':profile_stats if profile else None,'decode_event_profile':event_stats if event_profile else None,'kernel_summary_us':kernel_summary}, f)
print(f'MATCHED_DECODE elapsed={elapsed:.6f} tok_per_s={64/elapsed:.3f}',flush=True)
