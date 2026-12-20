#!/usr/bin/env python3
"""Opt-in single-lane serving A/B of upstream 4-bpw FP32 GEMV on Windows CUDA.

Set G5A_MODEL_2B and G5A_MODEL_27B, run from the CUDA scratch source tree;
MATCHED_OUTPUT selects the artifact directory. The server must already be built.
"""
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import urllib.request

out = Path(os.environ.get('MATCHED_OUTPUT', '../upstream-gemv4-serving'))
out.mkdir(parents=True, exist_ok=True)
models = {'2B': os.environ['G5A_MODEL_2B'], '27B': os.environ['G5A_MODEL_27B']}
url = 'http://127.0.0.1:18092'

class ProcessMemory(ctypes.Structure):
    _fields_ = [('cb',wintypes.DWORD),('faults',wintypes.DWORD)] + [(n,ctypes.c_size_t) for n in (
        'peak_working_set','working_set','peak_paged_pool','paged_pool','peak_nonpaged_pool',
        'nonpaged_pool','pagefile','peak_pagefile','private')]

def host_memory(process):
    if process is None or process.poll() is not None or os.name != 'nt': return None
    info=ProcessMemory(); info.cb=ctypes.sizeof(info)
    get=ctypes.windll.psapi.GetProcessMemoryInfo
    get.argtypes=[wintypes.HANDLE,ctypes.c_void_p,wintypes.DWORD]; get.restype=wintypes.BOOL
    if not get(wintypes.HANDLE(int(process._handle)),ctypes.byref(info),info.cb): return None
    return {'working_set':info.working_set,'private':info.private,'peak_working_set':info.peak_working_set}

def req(path, body=None):
    payload = None if body is None else json.dumps(body).encode()
    return json.load(urllib.request.urlopen(urllib.request.Request(url + path, payload, {'Content-Type':'application/json'}), timeout=600))

def chat(prompt, n):
    response = req('/v1/chat/completions', {'messages':[{'role':'user','content':prompt}], 'max_tokens':n,
                   'temperature':0, 'seed':42, 'enable_thinking':False, 'logprobs':True,
                   'top_logprobs':int(os.environ.get('MATCHED_TOP_LOGPROBS', '1'))})
    entries = response['choices'][0]['logprobs']['content']
    return {'usage':response['usage'], 'reason':response['choices'][0]['finish_reason'],
            'ids':[v['token_id'] for v in entries], 'logprobs':entries}

prompts = ['List the integers from one to one hundred, spelled out in English, with a comma between them.',
           'Explain how a bicycle works, describing the roles of its components.',
           'Describe the history of lighthouses and how their design changed.']
selected = set(os.environ.get('MATCHED_MODELS', '2B,27B').split(','))
prompt_indices = [int(i) for i in os.environ.get('MATCHED_PROMPTS', '0,1,2').split(',')]
repeats = int(os.environ.get('MATCHED_REPEATS', '2'))
request_repeats = int(os.environ.get('MATCHED_REQUEST_REPEATS', '1'))
tokens = int(os.environ.get('MATCHED_TOKENS', '64'))
mtp = os.environ.get('MATCHED_MTP') == '1'
mtp_verification = os.environ.get('MATCHED_MTP_VERIFY', 'packed')
if mtp_verification not in ('packed', 'eager'):
    raise SystemExit('MATCHED_MTP_VERIFY must be packed or eager')
splits = [int(i) for i in os.environ.get('MATCHED_IMPORT_SPLITS', '1').split(',')]
if selected - models.keys() or repeats < 1 or request_repeats < 1 or not 1 <= tokens <= 512 or any(i < 0 or i >= len(prompts) for i in prompt_indices) or any(i < 1 or i > 16 for i in splits) or len(set(splits)) != len(splits):
    raise SystemExit('invalid MATCHED_MODELS, MATCHED_PROMPTS, or MATCHED_REPEATS')
for model, path in models.items():
    if model not in selected:
        continue
    pair_ab = os.environ.get('MATCHED_PAIR_AB') == '1'
    embedding_ab = os.environ.get('MATCHED_EMBEDDING_AB') == '1'
    four_way = os.environ.get('MATCHED_FOUR_WAY') == '1'
    ptx_arch_ab = os.environ.get('MATCHED_PTX_ARCH_AB') == '1'
    baseline_only = os.environ.get('MATCHED_BASELINE_ONLY') == '1'
    grid_ab = os.environ.get('MATCHED_FIXED_GRID_AB') == '1'
    long_k_ab = os.environ.get('MATCHED_LONG_K_AB') == '1'
    long_pair_ab = os.environ.get('MATCHED_LONG_PAIR_AB') == '1'
    long_pair_embed_ab = os.environ.get('MATCHED_LONG_PAIR_EMBED_AB') == '1'
    mtp_cpu_only = os.environ.get('MATCHED_MTP_CPU_ONLY') == '1'
    if mtp_cpu_only and not (mtp and long_pair_embed_ab): raise SystemExit('MATCHED_MTP_CPU_ONLY requires MTP and long-pair embedding A/B')
    if sum((pair_ab,embedding_ab,four_way,ptx_arch_ab,baseline_only,grid_ab,long_k_ab,long_pair_ab,long_pair_embed_ab)) > 1: raise SystemExit('choose one A/B')
    modes = (['cpu-embed','long-pair-cpu-s4'] if mtp_cpu_only else
             ['baseline','cpu-embed','long-pair-s4','long-pair-cpu-s4'] if long_pair_embed_ab else
             ['baseline','import-s4','pair-s4','long-k-s4','long-pair-s4'] if long_pair_ab else
             ['baseline','import-s4','long-k-s4'] if long_k_ab else
             ['baseline','grid-32','grid-36'] if grid_ab else
             ['baseline'] if baseline_only else
             ['ptx-sm80','ptx-sm120'] if ptx_arch_ab else
             ['baseline','cpu-embed','pair','combined'] if four_way else
             ['baseline','cpu-embed'] if embedding_ab else
             sum(([f'import-s{split}', f'pair-s{split}'] for split in splits), [])
             if pair_ab else ['baseline'] + ['import' if split == 1 else f'import-s{split}' for split in splits])
    for repeat in range(repeats):
        for mode in (modes if repeat % 2 == 0 else list(reversed(modes))):
            name = f'{model}-{mode}-{repeat}'
            env = dict(os.environ, EXLLAMA_CUDA_GRAPH='0',
                       EXLLAMA_PACKED_FP16_ACTIVATIONS=os.environ.get('MATCHED_RUST_ACTIVATIONS', '0'),
                       EXLLAMA_BATCHED_PREFILL='1')
            env.pop('EXLLAMA_UPSTREAM_FP32_GEMV', None)
            env.pop('EXLLAMA_UPSTREAM_FP32_GEMV_KSPLIT', None)
            env.pop('EXLLAMA_UPSTREAM_PAIR_GEMV', None)
            env.pop('EXLLAMA_UPSTREAM_FP32_GEMV_LONG_K', None)
            env.pop('EXLLAMA_GPU_EMBEDDING_CPU', None)
            env.pop('EXLLAMA_GEMM_5120X1024_GRID', None)
            if mtp:
                verification = '1' if mtp_verification == 'packed' else '0'
                env.update(EXLLAMA_DEBUG='1', EXLLAMA_MTP_BATCHED_VERIFY=verification,
                           EXLLAMA_MTP_PACKED_VERIFY=verification, EXLLAMA_MTP_VERIFY_GRAPH='0',
                           EXLLAMA_MTP_VERIFY_TARGET_GRAPH='0')
            if grid_ab and mode.startswith('grid-'):
                env['EXLLAMA_GEMM_5120X1024_GRID'] = mode.split('-')[1]
            if four_way or ptx_arch_ab or baseline_only or grid_ab or long_k_ab or long_pair_ab or long_pair_embed_ab:
                for key in ('EXLLAMA_PACKED_EXACT','EXLLAMA_PACKED_INT8','EXLLAMA_PACKED_F16',
                            'EXLLAMA_PACKED_DP4A','EXLLAMA_DISABLE_FUSED'):
                    env.pop(key,None)
            if mode in ('cpu-embed','combined','long-pair-cpu-s4'):
                env['EXLLAMA_GPU_EMBEDDING_CPU'] = '1'
            if mode not in ('baseline','cpu-embed','ptx-sm80','ptx-sm120','grid-32','grid-36'):
                env['EXLLAMA_UPSTREAM_FP32_GEMV'] = '1'
                env['EXLLAMA_UPSTREAM_FP32_GEMV_KSPLIT'] = ('4' if mode in ('pair','combined') else
                    '1' if mode == 'import' else mode.split('-s', 1)[1])
                if mode.startswith('pair') or mode in ('combined','long-pair-s4','long-pair-cpu-s4'):
                    env['EXLLAMA_UPSTREAM_PAIR_GEMV'] = '1'
                if mode in ('long-k-s4','long-pair-s4','long-pair-cpu-s4'):
                    env['EXLLAMA_UPSTREAM_FP32_GEMV_LONG_K'] = '1'
            peak = [0]
            host_peak = {'working_set':0,'private':0}
            p = None
            stop = threading.Event()
            def monitor():
                while not stop.is_set():
                    try:
                        value = subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'], text=True, timeout=5)
                        peak[0] = max(peak[0], int(value.strip().splitlines()[0]))
                    except Exception:
                        pass
                    if embedding_ab or four_way or ptx_arch_ab or long_pair_embed_ab:
                        info=host_memory(p)
                        if info:
                            for key in host_peak: host_peak[key]=max(host_peak[key],info[key])
                    stop.wait(.25)
            thread = threading.Thread(target=monitor)
            thread.start()
            print('START',name,flush=True)
            try:
                with (out / (name+'.log')).open('wb') as log:
                    executable = (str(Path(os.environ['MATCHED_PTX_ROOT']) / ('sm_80' if mode=='ptx-sm80' else 'sm_120') / 'exllama-server.exe')
                                  if ptx_arch_ab else r'target\release\exllama-server.exe')
                    command = [executable,'--host','127.0.0.1','--port','18092',
                               '--model',path,'--gpu-weight-mode','packed','--recurrent-state-dtype','fp16',
                               '--instances','1','--context-size','1024','--prefill-batch-size','32','--max-tokens',str(tokens)]
                    if mtp:
                        command += ['--mtp','--draft-tokens','3']
                    p = subprocess.Popen(command, stdout=log,stderr=log,env=env)
                    try:
                        for _ in range(300):
                            if p.poll() is not None:
                                raise RuntimeError(f'server exited {p.returncode}')
                            try:
                                req('/v1/models')
                                break
                            except OSError:
                                time.sleep(1)
                        else:
                            raise RuntimeError('server not ready')
                        warm = chat('Name twelve animals in a comma-separated list.',16)
                        if mtp:
                            startup = (out / (name+'.log')).read_text(encoding='utf-8',errors='replace')
                            if '[init] MTP enabled on GPU' not in startup or '[mtp] accepted ' not in startup:
                                raise RuntimeError(f'{name}: GPU MTP drafting was not confirmed in warmup')
                        results = [chat(prompts[i],tokens) for _ in range(request_repeats) for i in prompt_indices]
                        current_host = host_memory(p) if embedding_ab or four_way or ptx_arch_ab or long_pair_embed_ab else None
                        (out / (name+'.json')).write_text(json.dumps({'model':path, 'mtp':mtp,
                            'mtp_verification':mtp_verification if mtp else None,
                            'warm':warm, 'results':results,'peak_mib':peak[0],
                            'host_sampled_peak':host_peak if embedding_ab or four_way or ptx_arch_ab or long_pair_embed_ab else None,'host_after_requests':current_host}))
                    finally:
                        p.terminate()
                        p.wait(timeout=30)
            finally:
                stop.set()
                thread.join()
            print('FINISH',name,'peak_mib',peak[0],flush=True)
print('DONE',flush=True)
